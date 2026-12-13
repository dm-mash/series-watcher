"""Разбор фразы: модель, правила и запасной путь."""

from __future__ import annotations

import pytest

from series_watcher.config import Config
from series_watcher.llm import LLMClient
from series_watcher.nlu import (
    _plain_query,
    ADD_SHOW,
    CONFIDENCE_FLOOR,
    DIGEST,
    DOWNLOAD,
    LIST,
    MARK_WATCHED,
    RECOMMEND,
    UNKNOWN,
    UNSUBSCRIBE,
    WHAT_NEW,
    WHERE_TO_WATCH,
    buttons_for,
    parse,
    rules,
)

from test_llm import FakeLLM, reply


def client(fake: FakeLLM, sleeps: list[float]) -> LLMClient:
    config = Config.from_env(
        env_file=None,
        environ={"LLM_BASE_URL": "https://llm.example/v1", "LLM_MODEL": "model-1"},
    )
    return LLMClient(config, transport=fake.transport(), sleep=sleeps.append)


def intent_json(**fields) -> str:
    payload = {
        "intent": UNKNOWN,
        "confidence": 0.9,
        "show": "",
        "season": None,
        "number": None,
        **fields,
    }
    return reply(__import__("json").dumps(payload, ensure_ascii=False))


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("что нового?", WHAT_NEW),
        ("что вышло за неделю", WHAT_NEW),
        ("дайджест на неделю", DIGEST),
        ("где смотреть Severance", WHERE_TO_WATCH),
        ("где его стримят", WHERE_TO_WATCH),
        ("перестань следить за Severance", UNSUBSCRIBE),
        ("удали сериал Dark Angel", UNSUBSCRIBE),
        ("отметь 2 сезон 5 серию", MARK_WATCHED),
        ("посоветуй похожие на Severance", RECOMMEND),
        ("добавь The Office", ADD_SHOW),
        ("привет, как дела", UNKNOWN),
        ("", UNKNOWN),
    ],
)
def test_rules_cover_the_intents(phrase, expected):
    assert rules(phrase).name == expected


def test_rules_pick_up_show_and_episode_numbers():
    intent = rules("добавь Severance")
    assert (intent.show, intent.season, intent.number) == ("Severance", None, None)

    watched = rules("отметь 2 сезон 5 серию")
    assert (watched.season, watched.number) == (2, 5)


def test_rules_do_not_invent_a_show_name():
    assert rules("что нового").show is None
    assert rules("дайджест").show is None


def test_model_intent_wins_when_confident(sleeps):
    fake = FakeLLM(
        intent_json(intent=WHERE_TO_WATCH, confidence=0.95, show="Безупречный Вес")
    )
    intent = parse("ну там же на кинопоиске", client=client(fake, sleeps))

    assert (intent.name, intent.show, intent.confidence) == (
        WHERE_TO_WATCH,
        "Безупречный Вес",
        0.95,
    )


def test_confident_model_cannot_lose_the_episode_code(sleeps):
    """Модель на «найди раздачи для MobLand S02E04» отвечает уверенно, но код
    серии теряет. Правила на таких деталях точнее, поэтому код и «сколько штук»
    берём из текста всегда, поверх ответа модели."""
    fake = FakeLLM(intent_json(intent=DOWNLOAD, confidence=0.99, show="MobLand"))
    intent = parse("найди раздачи для MobLand S02E04", client=client(fake, sleeps))

    assert intent.name == DOWNLOAD
    assert "S02E04" in (intent.show or "")
    assert (intent.season, intent.number) == (2, 4)


def test_rescan_phrase_asks_to_search_again():
    """«Переискать» — это download, но с явным «не верь сохранённому»."""
    intent = rules("переискать раздачи Severance S04E01")

    assert intent.name == DOWNLOAD
    assert intent.force is True
    assert rules("найди раздачи ещё раз Severance S04E01").force is True
    assert rules("найди раздачи для Severance S04E01").force is False


def test_confident_model_cannot_lose_the_count(sleeps):
    """То же с числом: «посоветуй штук 5» — это limit 5, а не None."""
    fake = FakeLLM(intent_json(intent=RECOMMEND, confidence=0.9))
    intent = parse("посоветуй штук 5", client=client(fake, sleeps))

    assert intent.name == RECOMMEND
    assert intent.limit == 5


def test_uncertain_model_falls_back_to_rules(sleeps):
    fake = FakeLLM(intent_json(intent=DIGEST, confidence=0.2))
    intent = parse("ну как там с сериалами", client=client(fake, sleeps))

    assert intent.name == UNKNOWN
    assert intent.reason == "нет маркеров"


def test_broken_model_answer_falls_back_to_rules(sleeps):
    fake = FakeLLM(reply("не знаю"))
    assert parse("что нового", client=client(fake, sleeps)).name == WHAT_NEW


def test_unknown_intent_from_model_is_not_trusted(sleeps):
    fake = FakeLLM(intent_json(intent="погода", confidence=1.0))
    intent = parse("добавь Severance", client=client(fake, sleeps))

    assert intent.name == ADD_SHOW
    assert intent.reason == "rules"


def test_without_model_rules_work(sleeps):
    intent = parse("добавь Severance", client=client(FakeLLM(), sleeps))

    assert intent.name == ADD_SHOW
    assert intent.reason == "rules"


def test_schema_is_sent_with_every_request(sleeps):
    from series_watcher.nlu import SCHEMA

    fake = FakeLLM(intent_json(intent=DIGEST))
    parse("ну как там", client=client(fake, sleeps))

    sent = fake.requests[0]["response_format"]["json_schema"]
    assert sent["name"] == "intent"
    assert sent["schema"] == SCHEMA
    assert "what_new" in sent["schema"]["properties"]["intent"]["enum"]


def test_buttons_are_offered_when_unsure():
    assert buttons_for(rules("привет"))
    assert buttons_for(rules("посоветуй")) == (
        (("Что нового", "Что нового"), ("Сводка", "Сводка"), ("Порекомендуй", "Порекомендуй")),
    )


def test_confidence_floor_is_respected():
    assert rules("что нового").confident is True
    assert rules("привет").confident is False
    assert CONFIDENCE_FLOOR == 0.6

def test_start_command_is_understood():
    assert rules("/start").name == WHAT_NEW
    assert parse("старт").name == WHAT_NEW


@pytest.mark.parametrize(
    "phrase",
    ["список", "а просто список отслеживаемых покажи", "что я отслеживаю", "какие сериалы"],
)
def test_list_request_is_not_digest(phrase):
    """«Покажи список» — это list, а не ближайший по смыслу digest."""
    assert rules(phrase).name == LIST


def test_digest_is_still_digest():
    assert rules("сводка").name == DIGEST
    assert rules("дайджест на неделю").name == DIGEST


def test_prompt_tells_the_model_when_to_say_unknown():
    from series_watcher.nlu import SYSTEM_PROMPT

    assert "list" in SYSTEM_PROMPT
    assert "unknown" in SYSTEM_PROMPT
    assert "подставлять соседнее намерение хуже" in SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("phrase", "limit"),
    [
        ("порекомендуй похожее на slow horses, штук 5", 5),
        ("дай топ-3", 3),
        ("посоветуй 2 штуки", 2),
        ("посоветуй что-нибудь", None),
    ],
)
def test_count_is_parsed_from_the_phrase(phrase, limit):
    assert rules(phrase).limit == limit


def test_absurd_count_is_ignored():
    assert rules("посоветуй 100 штук").limit is None


def test_count_does_not_swallow_the_title():
    intent = rules("порекомендуй похожее на slow horses, штук 5")
    assert intent.show == "slow horses"
    assert intent.limit == 5


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("где скачать S02E05", "download"),
        ("найди раздачу для slow horses s02e05", "download"),
        ("что нового", "what_new"),
    ],
)
def test_download_intent_is_recognised(phrase, expected):
    assert rules(phrase).name == expected


def test_download_intent_keeps_the_show_name():
    assert rules("скачать серию Slow Horses S02E05").show == "Slow Horses S02E05"


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("найди раздачи для MobLand S02E04", "MobLand S02E04"),
        ("найди раздачу для MobLand S02E04", "MobLand S02E04"),
        ("найди раздачу MobLand S02E04", "MobLand S02E04"),
        ("найди раздачи для MobLand", "MobLand"),
        ("где скачать S02E05", "S02E05"),
    ],
)
def test_download_phrase_keeps_the_show_and_the_code(phrase, expected):
    """Род. падеж «раздачи для» — тоже раздачи, а «для» не часть названия."""
    assert rules(phrase).show == expected


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("найди раздачу фильма Дюна", "Дюна"),
        ("скачай фильм Дюна", "Дюна"),
        ("поищи торрент Дюна", "Дюна"),
        ("торрент Дюна", "Дюна"),
    ],
)
def test_free_torrent_phrase_keeps_only_the_title(phrase, expected):
    """Слова «фильм», «торрент», «раздача» — о виде находки, а не о названии."""
    intent = rules(phrase)

    assert intent.name == DOWNLOAD
    assert intent.show == expected


def test_confident_model_cannot_lose_the_named_strategy(sleeps):
    """«посоветуй моделью» — слово в тексте, а не мнение модели о нём."""
    fake = FakeLLM(intent_json(intent=RECOMMEND, confidence=0.99))
    intent = parse("посоветуй моделью", client=client(fake, sleeps))

    assert intent.strategy == "model"


def test_count_is_not_read_as_a_mood(sleeps):
    """«штук 5» — про количество; уводить подбор в модель на этом нельзя."""
    fake = FakeLLM(intent_json(intent=RECOMMEND, confidence=0.95))
    intent = parse("посоветуй штук 5", client=client(fake, sleeps))

    assert intent.limit == 5
    assert intent.mood is None


def test_empty_model_slot_does_not_throw_away_the_text(sleeps):
    """Пустой слот модели — не повод спросить «какой сериал?».

    Человек написал описание; выбрасывать его и требовать названия — значит
    заставить его повторить то же самое другими словами.
    """
    fake = FakeLLM(intent_json(intent=ADD_SHOW, confidence=0.9, show=""))
    intent = parse("добавь сериал про офис, где людей разделяют на части", client=client(fake, sleeps))

    assert intent.name == ADD_SHOW
    assert intent.show == "про офис, где людей разделяют на части"


def test_plain_title_survives_the_fallback():
    assert rules("добавь Severance").show == "Severance"


def test_fallback_does_not_invent_a_query_for_list_intents():
    """У «что нового» и «дайджеста» запроса нет, и придумывать его нельзя."""
    assert _plain_query("что нового", WHAT_NEW) is None
    assert _plain_query("дайджест", DIGEST) is None
    assert _plain_query("посоветуй", RECOMMEND) is None
