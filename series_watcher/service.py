"""Сервис: что делает бот и CLI поверх базы и источников.

Пока есть добавление сериала и список отслеживаемого. Опрос расписания и
уведомления добавляются следующим этапом, дедупликация там опирается на
`(show_id, season, number)`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from typing import Sequence

from .catalog import describe_title, explain, one_liner, pick_show, short_summary
from .llm import LLMError
from .config import Config
from .db import (
    NOT_INTERESTED,
    TELEGRAM_CHANNEL,
    Database,
    Episode,
    Show,
    TorrentRow,
    TrackedShow,
    normalize_name,
    tracked_shows,
    utcnow,
)
from .strategies import Recommendation, Request, StrategyError, get as get_strategy
from .nlu import (
    ABOUT,
    ADD_SHOW,
    DIGEST,
    LIST,
    MARK_WATCHED,
    RECOMMEND,
    DOWNLOAD,
    UNSUBSCRIBE,
    WHAT_NEW,
    WHERE_TO_WATCH,
    Intent,
    buttons_for,
)
from .finders import EpisodeFinder, FinderError, FinderUnavailable, TorrentHit, prune_magnet
from urllib.parse import quote, unquote

from .notify import Notifier, esc, footer, footer_credit
from .sources import SourceAnswer, SourceSet
from .models import ShowRecord
from .schedule import ScheduleError, ScheduleSource

#: Канал один: сервис рассчитан на одного пользователя в Telegram.
NOTIFY_CHANNEL = TELEGRAM_CHANNEL

#: Сколько серий ищем за один запуск: поиск — это скрейпинг трекеров, и двадцать
#: запросов подряд подрядят уводить опрос с расписанием.
MAX_TORRENT_SEARCHES_PER_RUN = 3

#: Сколько рекомендаций показывать, если не сказано иное.
DEFAULT_RECOMMEND_LIMIT = 5


@dataclass(frozen=True)
class Candidate:
    """Сериал, найденный поиском: ещё не отслеживается."""

    show: ShowRecord
    score: float = 0.0

    @property
    def label(self) -> str:
        meta = ", ".join(
            part for part in (self.show.kind, self.show.status, self.show.network) if part
        )
        return f"{self.show.title} ({meta})" if meta else self.show.title


@dataclass(frozen=True)
class AddResult:
    status: str  # added | exists | needs_choice | not_found
    show: Show | None = None
    candidates: tuple[Candidate, ...] = ()
    episodes: int = 0
    message: str = ""


@dataclass(frozen=True)
class DueEpisode:
    """Эпизод, который уже вышел и о котором ещё не сообщали."""

    show: Show
    episode: Episode


@dataclass(frozen=True)
class ShowPoll:
    show: Show
    episodes_total: int
    new_episodes: int
    updated_episodes: int
    without_time: int
    error: str | None = None


@dataclass(frozen=True)
class PollReport:
    checked_at: datetime
    shows: tuple[ShowPoll, ...]
    due: tuple[DueEpisode, ...]

    @property
    def failed(self) -> tuple[ShowPoll, ...]:
        return tuple(item for item in self.shows if item.error)

    @property
    def new_episodes(self) -> int:
        return sum(item.new_episodes for item in self.shows)


@dataclass(frozen=True)
class TorrentSearch:
    """Итог одного поиска: что нашли и почему ничего не отправили."""

    episode: Episode | None = None
    show: Show | None = None
    hits: tuple[TorrentHit, ...] = ()
    stored: int = 0
    detail: str = ""

    @property
    def found(self) -> bool:
        return bool(self.hits)


@dataclass(frozen=True)
class TorrentQuery:
    """Итог поиска по произвольному запросу: фильм, игра, что угодно.

    У такой находки нет серии, поэтому в таблицу `torrents` она не попадает:
    там ключ — эпизод. Магнеты дозапрашиваются сразу для показа.
    """

    query: str
    hits: tuple[TorrentHit, ...] = ()
    detail: str = ""

    @property
    def found(self) -> bool:
        return bool(self.hits)


@dataclass(frozen=True)
class RunReport:
    """Что сделал `run`: отправлено, отложено, не отправлено."""

    polled: PollReport
    sent: int = 0
    deferred: int = 0
    skipped: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    #: Что нашлось по раздачам: пусто, если поиск выключен или нечего искать.
    torrents: tuple[TorrentSearch, ...] = ()

    @property
    def quiet(self) -> bool:
        return self.deferred > 0

    @property
    def found_torrents(self) -> int:
        return sum(1 for item in self.torrents if item.found)


@dataclass(frozen=True)
class Reply:
    """Ответ разговорному слою: текст и кнопки, когда разбор неуверенный."""

    text: str
    #: Ряды кнопок, кнопка — пара (подпись, callback). Ряд из одной кнопки:
    #: `((подпись, callback),)`. Писать просто пару нельзя: она неотличима от
    #: ряда из двух кнопок-подписей, и Telegram получает лишнюю кнопку.
    buttons: tuple[tuple[tuple[str, str], ...], ...] = ()
    #: Текст собран с HTML-разметкой. Бот отправляет его как разметку, терминал
    #: печатает как есть — там теги видны были бы мусором.
    html: bool = False


@dataclass
class SeriesWatcher:
    config: Config
    db: Database
    source: ScheduleSource
    notifier: Notifier | None = None
    sources: SourceSet | None = None
    finder: EpisodeFinder | None = None  # тот же приём: протокол, а не конкретный трекер
    llm: object | None = None  # LLMClient | None; тип не импортируем, чтобы не было цикла
    #: Что дал последний `_store`: сколько эпизодов добавил и обновил.
    _last_counts: tuple[int, int] = (0, 0)

    def add_show(self, query: str, *, pick: int | None = None, limit: int = 7) -> AddResult:
        """Найти сериал в TVmaze и завести его в списке.

        Название совпало — добавляем сразу. Иначе возвращаем кандидатов, чтобы
        выбор сделал человек: поиск TVmaze идёт по подстроке, и «office» находит
        и «The Office», и «Offices».
        """
        needle = normalize_name(query)
        if not needle:
            return AddResult(status="not_found", message="Пустой запрос")

        candidates = tuple(Candidate(show=record, score=0.0) for record in self.source.search(query)[:limit])
        if not candidates:
            return self._add_by_description(query, needle, limit)

        exact = next((item for item in candidates if normalize_name(item.show.title) == needle), None)
        chosen: ShowRecord | None
        if exact is not None:
            chosen = exact.show
        elif pick is not None:
            if pick < 1 or pick > len(candidates):
                return AddResult(
                    status="needs_choice",
                    candidates=candidates,
                    message=f"Нет варианта №{pick}, их {len(candidates)}",
                )
            chosen = candidates[pick - 1].show
        elif len(candidates) == 1:
            chosen = candidates[0].show
        else:
            guessed = pick_show(
                query, [item.show for item in candidates], llm=self.llm  # type: ignore[arg-type]
            )
            if guessed is not None:
                return self._store(guessed)
            return AddResult(
                status="needs_choice",
                candidates=candidates,
                message=f"Под «{query}» нашлось несколько сериалов, уточните выбор",
            )

        return self._store(chosen)

    def _add_by_description(self, query: str, needle: str, limit: int) -> AddResult:
        """Поиск провалился: пробуем понять описание и искать уже по названию."""
        if needle not in query.casefold():
            return AddResult(status="not_found", message=f"По запросу «{query}» ничего нет")
        title = describe_title(query, llm=self.llm)  # type: ignore[arg-type]
        if not title:
            hint = ""
            if not getattr(self.llm, "configured", False):
                hint = " Похоже на описание: без модели (LLM_BASE_URL, LLM_MODEL) назвать сериал не по чему."
            return AddResult(
                status="not_found", message=f"По запросу «{query}» ничего нет.{hint}"
            )
        found = list(self.source.search(title))
        if not found:
            return AddResult(
                status="not_found",
                message=f"По описанию «{query}» нашёл «{title}», но в каталоге его нет",
            )
        candidates = tuple(Candidate(show=record, score=0.0) for record in found[:limit])
        chosen = pick_show(
            title, [item.show for item in candidates], llm=self.llm  # type: ignore[arg-type]
        )
        if chosen is None:
            chosen = candidates[0].show
        result = self._store(chosen)
        if result.status == "added":
            result = AddResult(
                status=result.status,
                show=result.show,
                candidates=result.candidates,
                episodes=result.episodes,
                message=f"нашёл по описанию: {chosen.title}. {result.message}",
            )
        return result

    def add_show_by_key(self, external_id: str | int) -> AddResult:
        """Добавить по ключу источника: «44933» или «tvmaze:44933»."""
        return self._store(self.source.get_show(str(external_id)))

    #: Историческое имя: ботам, кнопкам и привычке удобнее.
    add_show_by_id = add_show_by_key

    def refresh_show(self, external_id: str | int) -> AddResult:
        """Перечитать сериал и его эпизоды из источника."""
        stored = self.db.get_by_identifier(self.source.name, external_id)
        if stored is None:
            return AddResult(
                status="not_found", message=f"Сериал {external_id} не отслеживается"
            )
        return self._store(self.source.get_show(str(stored.key.external_id)))

    def remove_show(self, external_id: str | int) -> bool:
        stored = self.db.get_by_identifier(self.source.name, external_id)
        if stored is None:
            return False
        self.db.remove_show(stored.id)
        return True

    def list_shows(self, *, now: datetime | None = None) -> list[TrackedShow]:
        return tracked_shows(self.db, now=now)

    def poll(
        self,
        *,
        now: datetime | None = None,
        lookback_hours: float | None = None,
        channel: str = NOTIFY_CHANNEL,
    ) -> PollReport:
        """Опросить расписание и собрать, что положено сообщить.

        Список эпизодов каждый раз берётся без кэша: у `/shows/{id}/episodes`
        нет поля `updated`, и единственный способ узнать о переносе эфира —
        спросить. Лимит запросов держит RateLimiter, а не этот код.
        """
        moment = now if now is not None else utcnow()
        hours = self.config.notify_lookback_hours if lookback_hours is None else lookback_hours
        since = moment - timedelta(hours=hours) if hours > 0 else None

        polls: list[ShowPoll] = []
        for show in self.db.list_shows():
            polls.append(self._poll_show(show))

        known = {show.id: show for show in self.db.list_shows()}
        due = tuple(
            DueEpisode(show=known[row_id], episode=episode)
            for row_id, episode in self.db.due_episodes(
                now=moment, since=since, channel=channel
            )
            if row_id in known
        )
        return PollReport(checked_at=moment, shows=tuple(polls), due=due)

    def run(
        self,
        *,
        now: datetime | None = None,
        lookback_hours: float | None = None,
        dry_run: bool = False,
    ) -> RunReport:
        """Опросить расписание и разослать всё, что положено.

        Отправка идёт по одному сообщению на эпизод: упавшее сообщение не должно
        утаскивать за собой остальные. Отметка ставится только после успеха.
        """
        report = self.poll(now=now, lookback_hours=lookback_hours)
        moment = report.checked_at
        if not report.due:
            return RunReport(polled=report, torrents=self._hunt(dry_run=dry_run, now=moment))

        notifier = self.notifier
        if notifier is None:
            return RunReport(
                polled=report,
                skipped=tuple("нет отправителя" for _ in report.due),
                torrents=self._hunt(dry_run=dry_run, now=moment),
            )

        quiet = notifier.is_quiet(report.checked_at)
        if quiet and not dry_run:
            return RunReport(polled=report, deferred=len(report.due))

        sent = 0
        skipped: list[str] = []
        failed: list[str] = []
        for item in report.due:
            message = self.episode_message(item)
            if dry_run:
                skipped.append(message)
                continue
            result = notifier.send_episode(item.episode.id, message)
            if result.sent:
                sent += 1
            elif result.detail == "уже отправлено":
                continue
            elif not notifier.configured:
                skipped.append(result.detail)
            else:
                failed.append(f"{item.show.name} {item.episode.code}: {result.detail}")
        return RunReport(
            polled=report,
            sent=sent,
            deferred=len(report.due) if quiet else 0,
            skipped=tuple(skipped),
            failed=tuple(failed),
            torrents=self._hunt(dry_run=dry_run, now=moment),
        )

    def _hunt(self, *, dry_run: bool, now: datetime | None = None) -> tuple[TorrentSearch, ...]:
        """Поиск раздач после опроса, но тихо: сбой здесь не должен ломать отчёт."""
        if not self.config.torrent_search_enabled or self.finder is None:
            return ()
        try:
            return tuple(self.hunt_torrents(now=now, dry_run=dry_run))
        except Exception:  # noqa: BLE001 - поиск раздач не должен ронять опрос
            return ()

    def digest(
        self, *, days: int = 7, now: datetime | None = None, recommend: bool = False
    ) -> str:
        """Сводка по дням: сегодня, завтра, потом по дням недели.

        Группируем именно по дням: вопрос «когда что выходит» — про календарь, а
        не про сериалы. Список по сериалам отвечал на другой вопрос и терялся
        среди строк. С `recommend=True` добавляется подбор — так дайджест раз в
        неделю отвечает и на «что бы посмотреть».
        """
        moment = now if now is not None else utcnow()
        horizon = moment + timedelta(days=days)
        rows = self.db.upcoming_episodes(since=moment, until=horizon)
        by_day: dict[str, list[str]] = {}
        for show, episode in rows:
            day = episode.aired_at.astimezone(self.config.tz).date().isoformat()
            name = f" «{esc(episode.name)}»" if episode.name else ""
            by_day.setdefault(day, []).append(
                f"• <b>{esc(show.name)}</b> — <code>{esc(episode.code)}</code>{name}"
            )
        lines = [f"<b>{_plural_days(days)}</b>", ""]
        if by_day:
            today = moment.astimezone(self.config.tz).date()
            for day in sorted(by_day):
                lines.append(f"<b>{_day_heading(day, today)}</b>")
                lines.extend(by_day[day])
                lines.append("")
        else:
            # Подбор ниже всё равно нужен: «что бы посмотреть» не зависит от того,
            # есть ли что-то в расписании.
            lines.append("пусто: расписание пустое или сериалов нет")
            lines.append("")
        if recommend:
            items = self.recommend(limit=3)
            lines.append("<b>Что бы посмотреть</b>")
            if not items:
                lines.append("подходящего не нашлось")
            for item in items:
                lines.append(f"• <b>{esc(item.show.title)}</b> — <code>{esc(item.line_detail())}</code>")
                if item.show.url:
                    lines.append(f'  <a href="{esc(item.show.url)}">страница на TVmaze</a>')
                blurb = one_liner(item.show.title, item.show.summary, llm=self.llm)  # type: ignore[arg-type]
                if blurb:
                    lines.append("  " + esc(blurb))
                lines.append("  " + esc(self._why(item)))
        while lines and not lines[-1]:
            lines.pop()
        return footer_credit(lines)

    def where_to_watch(self, show: Show, *, limit: int = 3) -> SourceAnswer:
        if self.sources is None:
            return SourceAnswer()
        answer = self.sources.where_to_watch(show, limit=limit)
        if answer.offers:
            return answer
        return SourceAnswer(offers=(), source=None, unavailable=answer.unavailable)

    def where_lines(self, show: Show, *, limit: int = 3) -> list[str]:
        """Ответ на «где смотреть» с готовым советом, если ссылки ещё нет."""
        answer = self.where_to_watch(show, limit=limit)
        if answer.offers:
            return answer.lines(limit)
        return answer.lines(limit, hint=add_link_hint(show.key.external_id))

    def episode_message(self, item: DueEpisode) -> str:
        episode = item.episode
        lines = [
            f"{item.show.name} — {episode.code}"
            + (f" «{episode.name}»" if episode.name else ""),
            f"Вышел {_when(episode.aired_at, self.config)} ({self.config.tz_name})",
        ]
        brief = self.episode_brief(item.episode)
        if brief:
            lines.append(brief)
        if item.show.url:
            lines.append(item.show.url)
        lines.extend(self.where_lines(item.show))
        return footer(lines)

    def search_torrents(
        self, item: DueEpisode, *, dry_run: bool = False, now: datetime | None = None
    ) -> TorrentSearch:
        """Искать раздачу одной серии и, если нашлось, сказать об этом один раз.

        Повторные попытки допустимы: раздача могла появиться или «ожить» позже.
        Но не чаще, чем `torrent_retry_hours`, и не дольше `torrent_retry_days`
        после эфира — иначе трекеры заметят и перестанут отвечать.
        """
        show, episode = item.show, item.episode
        finder = self.finder
        if finder is None:
            return TorrentSearch(detail="поиск раздач не настроен")
        if not finder.available():
            return TorrentSearch(detail="поиск раздач не установлен: pip install torrent-search-mcp")
        try:
            hits = list(
                finder.search(show.name, episode.season, episode.number, limit=self.config.torrent_show_limit)
            )
        except (FinderUnavailable, FinderError) as exc:
            return TorrentSearch(detail=str(exc))

        if now is not None:
            self.db.mark_torrent_search(episode.id, hits=len(hits), at=now)
        else:
            self.db.mark_torrent_search(episode.id, hits=len(hits))
        alive = [hit for hit in hits if hit.alive]
        if not alive:
            return TorrentSearch(episode=episode, show=show, detail="пока ничего живого")

        alive = self._with_magnets(alive[: self.config.torrent_show_limit])
        stored = self.db.save_torrents(episode.id, alive)
        message = self.torrent_message(show, episode)
        if dry_run:
            return TorrentSearch(episode=episode, show=show, hits=alive, stored=stored, detail="пробный запуск")

        notifier = self.notifier
        if notifier is None:
            return TorrentSearch(episode=episode, show=show, hits=alive, stored=stored, detail="нет отправителя")
        result = notifier.send_episode(episode.id, message, kind="torrent", html=True)
        return TorrentSearch(
            episode=episode, show=show, hits=alive, stored=stored, detail="" if result.sent else result.detail
        )

    def search_any_torrents(self, query: str, *, limit: int | None = None) -> TorrentQuery:
        """Найти раздачи по произвольному запросу, без привязки к сериалу.

        Так ищут фильм, игру или что-то ещё, чего нет в списке отслеживаемого.
        Найденное не сохраняем: у находки нет серии, а значит и ключа, по
        которому её можно было бы показать повторно.
        """
        text = _clean_torrent_query(query)
        if not text or _is_generic_torrent_query(text):
            return TorrentQuery(query=query, detail="нужен запрос")

        finder = self.finder
        if finder is None:
            return TorrentQuery(query=text, detail="поиск раздач не настроен")
        if not finder.available():
            return TorrentQuery(
                query=text, detail="поиск раздач не установлен: pip install torrent-search-mcp"
            )

        count = self.config.torrent_show_limit if limit is None else max(1, limit)
        try:
            hits = list(finder.search_query(text, limit=count))
        except (FinderUnavailable, FinderError) as exc:
            return TorrentQuery(query=text, detail=str(exc))

        alive = [hit for hit in hits if hit.alive]
        if not alive:
            return TorrentQuery(query=text, detail="пока ничего живого")
        alive = self._with_magnets(alive[:count])
        return TorrentQuery(query=text, hits=tuple(alive))

    def query_torrent_message(self, result: TorrentQuery) -> str:
        """Человеческий текст находок по произвольному запросу."""
        lines = self._torrent_block(
            f"Раздачи по запросу «{result.query}»", _torrent_rows(result.hits)
        )
        lines.append("Скачивание — на ваше усмотрение и под вашу ответственность.")
        # Атрибуции TVmaze нет: здесь только трекеры и запрос человека.
        return plain(lines)

    def hunt_torrents(
        self, *, now: datetime | None = None, dry_run: bool = False
    ) -> list[TorrentSearch]:
        """Обойти серии, вышедшие недавно, и поискать раздачи — один раз на серию.

        Сначала самые свежие серии. Ограничение на число попыток за один запуск
        держит время прогона в узде: поиск — это скрейпинг.
        """
        if self.finder is None or not self.config.torrent_search_enabled:
            return []
        checked = now or datetime.now(timezone.utc)
        pending = self.db.episodes_to_search(
            now=checked,
            channel=TELEGRAM_CHANNEL,
            retry_hours=self.config.torrent_retry_hours,
            retry_days=self.config.torrent_retry_days,
        )
        results: list[TorrentSearch] = []
        for show_id, episode in pending[:MAX_TORRENT_SEARCHES_PER_RUN]:
            show = self.db.get_show(show_id)
            if show is None:
                continue
            results.append(
                self.search_torrents(DueEpisode(show=show, episode=episode), dry_run=dry_run, now=checked)
            )
        return results

    def torrent_message(self, show: Show, episode: Episode) -> str:
        """Человеческий текст находки: что нашли, где смотреть, куда качать.

        Напоминание об ответственности обязательно: что с этим делать — решение
        человека, а трекеры отдают раздачи третьих рук, без каких-либо гарантий.
        """
        rows = self.db.torrents_for(episode.id, limit=self.config.torrent_show_limit)
        lines = self._torrent_lines(show, episode, rows)
        lines.append("Скачивание — на ваше усмотрение и под вашу ответственность.")
        # Атрибуции TVmaze здесь нет: в этом ответе нет данных TVmaze — ни описания,
        # ни расписания, ни каталога. Раздачи и магнеты пришли с трекеров, а код
        # серии человек назвал сам в запросе.
        return plain(lines)

    def _fill_missing_magnets(self, rows, *, episode_id: int):
        """Дописать магнеты к сохранённым раздачам, где их ещё нет.

        Раздачи могли попасть в базу до того, как магнеты научились тянуть, или
        трекер не отдал их в прошлый раз. Спрашиваем один раз и дописываем в базу.
        """
        finder = self.finder
        if finder is None:
            return rows
        filled = []
        for row in rows:
            if row.magnet:
                filled.append(row)
                continue
            try:
                magnet = finder.magnet(row.external_id)
            except (FinderUnavailable, FinderError):
                magnet = None
            if magnet:
                self.db.set_torrent_magnet(episode_id, row, magnet)
                row = replace(row, magnet=magnet)
            filled.append(row)
        return filled

    def _with_magnets(self, hits: list[TorrentHit]) -> list[TorrentHit]:
        """Дописать магнеты к тем раздачам, что показываем.

        Магнет тянут отдельным запросом и только для показа: держать его на
        каждой находке незачем, а трекеры по умолчанию прячут ссылки. Не сработало
        — не беда, покажем страницу на трекере.
        """
        finder = self.finder
        if finder is None:
            return hits
        enriched: list[TorrentHit] = []
        for hit in hits:
            try:
                magnet = finder.magnet(hit.torrent_id)
            except (FinderUnavailable, FinderError):
                magnet = None
            enriched.append(replace(hit, magnet=magnet) if magnet else hit)
        return enriched

    def _torrent_lines(self, show: Show, episode: Episode, rows) -> list[str]:
        """Раздачи серии списком: название с фактами, под ним — куда нажать."""
        return self._torrent_block(f"Раздачи нашлись: {show.name} — {episode.code}", rows)

    def _torrent_block(self, title: str, rows) -> list[str]:
        """Раздачи списком: название с фактами, под ним — куда нажать.

        Ссылка на трекер и магнет идут двумя отдельными строками: в Telegram
        длинная ссылка не должна мешать читать название.
        """
        lines = [f"<b>{esc(title)}</b>", ""]
        for row in rows:
            facts = []
            if row.size:
                facts.append(row.size)
            if row.seeders:
                facts.append(f"сидов {row.seeders}")
            suffix = f" <i>({esc(', '.join(facts))})</i>" if facts else ""
            lines.append(f"• <b>{esc(row.filename)}</b>{suffix}")
            if row.url:
                lines.append(f'  <a href="{esc(row.url)}">{esc(row.source)}</a>')
            if row.magnet:
                # Не ссылка: Telegram умеет кликабельными делать только http,
                # https и tg — магнет он молча покажет как обычный текст.
                # Поэтому моноширинным текстом: его удобно выделить и скопировать.
                lines.append(f"  <code>{esc(prune_magnet(row.magnet))}</code>")
        return lines

    def episode_brief(self, episode: Episode) -> str | None:
        """Короткое описание эпизока на русском. Считается один раз и лежит в базе."""
        # Смотрим в базу, а не в переданный объект: копия эпизода могла устареть
        # ещё до того, как текст сжали.
        stored = self.db.get_summary_ru(episode.id)
        if stored:
            return stored
        text = short_summary(episode.summary, llm=self.llm)  # type: ignore[arg-type]
        if text:
            self.db.set_summary_ru(episode.id, text)
        return text

    def handle(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        """Исполнить разобранное намерение и вернуть ответ."""
        handlers = {
            WHAT_NEW: self._answer_what_new,
            DIGEST: self._answer_digest,
            LIST: self._answer_list,
            ABOUT: self._answer_about,
            WHERE_TO_WATCH: self._answer_where_to_watch,
            ADD_SHOW: self._answer_add_show,
            UNSUBSCRIBE: self._answer_unsubscribe,
            MARK_WATCHED: self._answer_mark_watched,
            RECOMMEND: self._answer_recommend,
            DOWNLOAD: self._answer_where_torrent,
        }
        handler = handlers.get(intent.name)
        if handler is None:
            return Reply(
                text=plain(["Не понял, что нужно. Напишите проще, например «что нового»."]),
                buttons=buttons_for(intent),
            )
        return handler(intent, now=now)

    def _answer_what_new(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        report = self.poll(now=now)
        if not report.due:
            return Reply(text=plain(["Пока ничего нового не вышло."]))
        lines = ["Что вышло:"]
        for item in report.due:
            title = f" «{item.episode.name}»" if item.episode.name else ""
            lines.append(
                f"{item.show.name} — {item.episode.code}{title} — "
                f"{_when(item.episode.aired_at, self.config)}"
            )
        if len(report.due) == 1:
            lines.extend(self.where_lines(report.due[0].show))
        return Reply(text=footer(lines))

    def _answer_digest(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        return Reply(text=self.digest(days=7, now=now), html=True)

    def _answer_list(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        """Отслеживаемые сериалы и ближайший эфир по каждому."""
        items = self.list_shows(now=now)
        if not items:
            return Reply(text=plain(["Список отслеживаемых пуст."]))
        lines = [f"<b>Отслеживаю {len(items)}:</b>", ""]
        for item in items:
            if item.next_episode and item.next_episode.aired_at:
                title = f" «{item.next_episode.name}»" if item.next_episode.name else ""
                when = f"{item.next_episode.code}{title} — {_when(item.next_episode.aired_at, self.config)}"
            else:
                when = "следующий эпизод не запланирован"
            lines.append(f"• <b>{esc(item.show.name)}</b> — {esc(when)}")
        lines.append("")
        lines.append("Сводка по дням: «дайджест».")
        return Reply(text=footer_credit(lines), html=True)

    def _answer_where_to_watch(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        if intent.show:
            found = self.db.find_shows(intent.show)
            if not found:
                return Reply(text=footer([f"«{intent.show}» не отслеживается."]))
            shows = found
        else:
            shows = self.db.list_shows()
        if not shows:
            return Reply(text=plain(["Список отслеживаемых пуст."]))

        # Название здесь — эхо запроса самого пользователя, а ссылки — из нашего
        # файла: данных TVmaze в ответе нет, подпись не приписываем.
        lines: list[str] = []
        for show in shows:
            lines.append(show.name)
            for line in self.where_lines(show):
                lines.append("  " + line)
        return Reply(text=plain(lines))

    def _answer_add_show(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        if not intent.show:
            return Reply(text=plain(["Какой сериал добавить?"]))
        try:
            result = self.add_show(intent.show)
        except LLMError as exc:
            return Reply(text=plain([f"Модель не ответила: {exc}", "Попробуйте ещё раз."]))
        if result.status == "not_found":
            return Reply(text=footer([f"По запросу «{intent.show}» ничего нет."]))
        if result.status == "needs_choice":
            lines = [result.message]
            buttons = []
            for number, candidate in enumerate(result.candidates, start=1):
                lines.append(f"{number}. {candidate.label}")
                buttons.append(
                    ((f"{number}. {candidate.show.title}", f"add {candidate.show.external_id}"),)
                )
            return Reply(text=footer(lines), buttons=tuple(buttons))
        assert result.show is not None
        verb = "Уже отслеживается" if result.status == "exists" else "Добавлен"
        return Reply(text=footer([f"{verb}: {result.show.name}", result.show.url or ""]))

    def _answer_unsubscribe(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        if not intent.show:
            return Reply(text=plain(["Какой сериал перестать отслеживать?"]))
        found = self.db.find_shows(intent.show)
        if not found:
            return Reply(text=footer([f"«{intent.show}» не отслеживается."]))
        names = []
        for show in found:
            self.db.remove_show(show.id)
            names.append(show.name)
        return Reply(text=footer([f"Больше не отслеживаю: {', '.join(names)}"]))

    def _answer_mark_watched(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        shows = self.db.find_shows(intent.show) if intent.show else self.db.list_shows()
        if not shows:
            return Reply(text=plain(["Нечего отмечать: список пуст."]))
        target = shows[0]
        episodes = self.db.list_episodes(target.id)
        candidates = _episodes_for(episodes, intent.season, intent.number)
        if not candidates and intent.number is not None:
            # У сериалов вроде «Beyond the Gates» сезон — это год, и его не назовут.
            candidates = _episodes_for(episodes, None, intent.number)
        if not candidates:
            return Reply(text=footer([f"Не нашёл такой эпизод у «{target.name}»."]))
        for episode in candidates:
            self.db.mark_watched(episode.id)
        names = ", ".join(f"{item.code}" for item in candidates)
        return Reply(text=footer([f"Отметил просмотренным: {target.name} — {names}"]))

    def recommend(
        self,
        *,
        limit: int = 5,
        min_rating: float | None = None,
        focus: Show | None = None,
        strategy: str | None = None,
        mood: str | None = None,
    ) -> list[Recommendation]:
        """Подбор по всему списку или по названному сериалу.

        `mood` — пожелание словами: его понимает только модельная стратегия,
        правила его проигнорируют.
        """
        if not self.db.list_shows():
            return []
        request = Request(
            config=self.config,
            db=self.db,
            source=self.source,
            limit=limit,
            focus=focus,
            llm=self.llm,
            mood=mood,
            **({"min_rating": min_rating} if min_rating is not None else {}),
        )
        return list(get_strategy(strategy).candidates(request))

    def cold_start(self, *, limit: int = 3, strategy: str | None = None) -> list[Recommendation]:
        """Первый запуск: пустого списка не должно быть причиной молчать."""
        request = Request(
            config=self.config, db=self.db, source=self.source, limit=limit, llm=self.llm
        )
        return list(get_strategy(strategy).cold_start(request, limit=limit))

    def reject(self, external_id: str | int, kind: str) -> bool:
        """Отказ от кандидата: он ещё не отслеживается, поэтому ищем по имени."""
        show = self.db.get_by_identifier(self.source.name, external_id)
        return self.db.reject(
            external_id, kind, source=self.source.name, title=show.name if show else None
        )

    def cold_start_reply(self) -> Reply:
        """Первый запуск: пустого списка не должно быть причиной молчать."""
        items = self.cold_start()
        if not items:
            return Reply(text=plain(["В расписании ничего подходящего не нашлось. Добавьте сериал по названию."]))
        lines = ["Список отслеживаемых пока пуст. Вот что идёт в эфире:"]
        buttons = []
        for item in items:
            lines.append(f"{item.line()} — {item.show.url or ''}".rstrip(" —"))
            lines.append("  " + "; ".join(item.reasons))
            buttons.append(
                ((f"Отслеживать: {item.show.title}", f"add {item.show.external_id}"),)
            )
        lines.append("Или напишите название сериала — добавлю.")
        return Reply(text=footer(lines), buttons=tuple(buttons))

    def repick_by_callback(self, payload: str) -> Reply:
        """Кнопка «подобрать по-другому»: тот же вопрос, другой способ.

        Пожелание и ориентир приезжают вместе с кнопкой — иначе переключение
        отвечало бы на другой вопрос, а не на тот, который задали.
        """
        parts = payload.removeprefix("pick ").split("|")
        if len(parts) != 4 or parts[0] not in {"crew", "model"}:
            return Reply(text=plain(["Кнопка устарела, напишите запрос текстом."]))
        strategy, mood, show_name, limit = parts
        intent = Intent(
            name=RECOMMEND,
            confidence=1.0,
            show=unquote(show_name) or None,
            limit=int(limit) if limit.isdigit() else None,
            mood=unquote(mood) or None,
            strategy=strategy,
        )
        return self._answer_recommend(intent)

    def add_by_callback(self, payload: str) -> Reply:
        """Кнопки: `add <id>` добавляет, `reject <id>` — отказ от рекомендации."""
        parts = payload.split()
        if len(parts) != 2 or not parts[1].isdigit() or parts[0] not in {"add", "reject"}:
            return Reply(text=plain(["Кнопка устарела, напишите запрос текстом."]))
        if parts[0] == "reject":
            if not self.reject(int(parts[1]), NOT_INTERESTED):
                return Reply(text=plain(["Этот сериал и так не предлагаю."]))
            return Reply(text=plain(["Запомнил: больше не предлагаю."]))
        try:
            result = self.add_show_by_id(int(parts[1]))
        except ScheduleError as exc:
            return Reply(text=footer([f"Не получилось добавить: {exc}"]))
        if result.show is None:
            return Reply(text=plain(["Не получилось добавить сериал."]))
        verb = "Уже отслеживается" if result.status == "exists" else "Добавлен"
        return Reply(text=footer([f"{verb}: {result.show.name}", result.show.url or ""]))

    _EPISODE_CODE_IN_TEXT = re.compile(r"s(\d{1,4})e(\d{1,3})", re.I)

    def _answer_where_torrent(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        """«Где скачать S02E05»: раздачи серии или произвольный запрос.

        Явная просьба — она же единственная: пауза между фоновыми попытками её
        не касается. Нашли — показываем и запоминаем, чтобы фон больше не
        навязывался за эту серию. Названное не из списка (фильм, игра, чужой
        сериал) ищем по названию: трекеры знают не только то, что мы отслеживаем.
        """
        finder = self.finder
        if finder is None or not finder.available():
            return Reply(text=plain(["Поиск раздач не установлен: pip install torrent-search-mcp"]))

        text = intent.show or ""
        match = self._EPISODE_CODE_IN_TEXT.search(text)
        raw_name = re.sub(
            r"^для\s+", "", self._EPISODE_CODE_IN_TEXT.sub(" ", text).strip(" ,;-–"), flags=re.I
        )
        name = _clean_torrent_query(raw_name)
        found = self.db.find_shows(name) if name else []
        if not found:
            if name and not _is_generic_torrent_query(name):
                return self._answer_free_torrent(name, limit=intent.limit)
            tracked = self.db.list_shows()
            if not tracked:
                return Reply(
                    text=plain(["Назовите сериал и серию — или фильм, который искать."])
                )
            first = tracked[0].name
            return Reply(
                text=plain([f"Назовите сериал и серию, например «где скачать {first} S01E02»."])
            )
        show = found[0]

        if match is None:
            episode = self.db.next_episode(
                show.id, after=datetime.now(timezone.utc) - timedelta(days=self.config.torrent_retry_days)
            )
            if episode is None or episode.aired_at is None:
                return Reply(text=plain([f"У «{show.name}» недавно ничего не выходило."]))
        else:
            season, number = int(match.group(1)), int(match.group(2))
            episode = next(
                (
                    item
                    for item in self.db.list_episodes(show.id)
                    if item.season == season and item.number == number
                ),
                None,
            )
            if episode is None:
                return Reply(text=plain([f"В расписании «{show.name}» нет серии S{season:02d}E{number:02d}."]))

        return self._torrent_reply(show, episode, force=intent.force, now=now)

    def _torrent_reply(
        self, show: Show, episode: Episode, *, force: bool = False, now: datetime | None = None
    ) -> Reply:
        """Показать сохранённое или сходить в трекеры. `force` — только сходить.

        «Переискать» выбрасывает прежние находки до поиска: иначе старая ошибка
        («Strike» нашёл «Strike Back») осталась бы в ответе рядом с новыми.
        """
        finder = self.finder
        if force:
            # Сначала убеждаемся, что искать есть чем: иначе «переискать» стёрло
            # бы рабочие находки и вернуло «поиск не установлен».
            if finder is None or not finder.available():
                return Reply(
                    text=plain(["Поиск раздач не установлен: pip install torrent-search-mcp"])
                )
            self.db.forget_torrents(episode.id)
        stored = self.db.torrents_for(episode.id, limit=self.config.torrent_show_limit)
        if stored:
            stored = self._fill_missing_magnets(stored, episode_id=episode.id)
            return self._torrent_answer(show, episode, stored)

        if finder is None or not finder.available():
            return Reply(text=plain(["Поиск раздач не установлен: pip install torrent-search-mcp"]))
        try:
            hits = [
                hit
                for hit in finder.search(
                    show.name, episode.season, episode.number, limit=self.config.torrent_show_limit
                )
                if hit.alive
            ]
        except (FinderUnavailable, FinderError) as exc:
            return Reply(text=plain([f"Поиск не удался: {exc}"]))
        checked = now or datetime.now(timezone.utc)
        self.db.mark_torrent_search(episode.id, hits=len(hits), at=checked)
        if not hits:
            return Reply(
                text=plain([f"Живых раздач для «{show.name}» {episode.code} пока нет."]),
                buttons=self._rescan_buttons(episode),
            )
        hits = self._with_magnets(hits[: self.config.torrent_show_limit])
        self.db.save_torrents(episode.id, hits)
        return self._torrent_answer(
            show,
            episode,
            self.db.torrents_for(episode.id, limit=self.config.torrent_show_limit),
        )

    def _torrent_answer(self, show: Show, episode: Episode, rows) -> Reply:
        """Раздачи серии с кнопкой «переискать»: из базы ответ всегда можно обновить."""
        return Reply(
            text=plain(self._torrent_lines(show, episode, rows)),
            html=True,
            buttons=self._rescan_buttons(episode),
        )

    @staticmethod
    def _rescan_buttons(episode: Episode) -> tuple[tuple[tuple[str, str], ...], ...]:
        return (((f"Переискать: {episode.code}", f"rescan {episode.id}"),),)

    def rescan_by_callback(self, payload: str) -> Reply:
        """Кнопка «Переискать»: выбросить сохранённое и спросить трекеры заново."""
        parts = payload.split()
        if len(parts) != 2 or parts[0] != "rescan" or not parts[1].isdigit():
            return Reply(text=plain(["Кнопка устарела, напишите запрос текстом."]))
        episode = self.db.get_episode(int(parts[1]))
        show = self.db.get_show(episode.show_id) if episode is not None else None
        if episode is None or show is None:
            return Reply(text=plain(["Этой серии уже нет в расписании."]))
        return self._torrent_reply(show, episode, force=True)

    def _answer_free_torrent(self, query: str, *, limit: int | None = None) -> Reply:
        """Раздачи по названию: фильм, игра, сериал не из списка."""
        result = self.search_any_torrents(query, limit=limit)
        if not result.hits:
            if result.detail and result.detail != "пока ничего живого":
                return Reply(text=plain([f"Поиск не удался: {result.detail}"]))
            return Reply(text=plain([f"Живых раздач по запросу «{query}» пока нет."]))
        return Reply(text=self.query_torrent_message(result), html=True)

    def _answer_recommend(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        if not self.db.list_shows():
            return self.cold_start_reply()
        focus = self._focus_show(intent.show)
        asked = intent.limit or DEFAULT_RECOMMEND_LIMIT
        mood = intent.mood
        # Порядок: названная стратегия важнее пожелания. «посоветуй штук 5
        # моделью» — это модель, а не «просто посоветуй». Пожелание словами
        # тоже уводит в модель: правила «лёгкое на вечер» не понимают.
        chosen = intent.strategy or ("model" if mood else None)
        try:
            items = self.recommend(limit=asked, focus=focus, mood=mood, strategy=chosen)
        except StrategyError as exc:
            return Reply(text=plain([str(exc), "Подбор по авторству и жанрам: «посоветуй»."]))
        if focus is not None and not items:
            return Reply(text=plain([f"Похожего на «{focus.name}» не нашлось."]))
        if not items:
            return Reply(text=plain(["Подходящих сериалов не нашлось."]))
        title = f"Похожее на «{esc(focus.name)}»:" if focus is not None else "Похожее на ваш список:"
        if mood and chosen != "model":
            # Пожелание — это язык модели. Переключившись на правила, человек
            # получит подбор по авторству, и молчать об этом было бы враньём.
            title += f" <i>(пожелание «{esc(mood)}» правила не учитывают)</i>"
        if len(items) < asked:
            title += f" <i>(просили {asked}, нашлось {len(items)})</i>"
        title = f"<b>{title}</b>"
        lines: list[str] = []
        buttons = []
        for item in items:
            lines.append(f"• <b>{esc(item.show.title)}</b> — <code>{esc(item.line_detail())}</code>")
            if item.show.url:
                lines.append(f'  <a href="{esc(item.show.url)}">страница на TVmaze</a>')
            blurb = one_liner(item.show.title, item.show.summary, llm=self.llm)  # type: ignore[arg-type]
            if blurb:
                lines.append("  " + esc(blurb))
            lines.append("  " + esc(self._why(item)))
            buttons.append(
                ((f"Отслеживать: {item.show.title}", f"add {item.show.external_id}"),)
            )
            buttons.append(
                ((f"Не интересно: {item.show.title}", f"reject {item.show.external_id}"),)
            )
        switch = self._strategy_hint(chosen, focus, intent)
        if switch is not None:
            buttons.append((switch,))
        return Reply(text=footer_credit([title, ""] + lines), buttons=tuple(buttons), html=True)

    @staticmethod
    @staticmethod
    def _strategy_hint(chosen: str | None, focus, intent: Intent) -> tuple[str, str] | None:
        """Кнопка переключения подбора — с сохранением всего вопроса.

        Контекст едет в самой кнопке, а не в тексте реплики: фразой «посоветуй
        по авторству» терялись пожелание и количество.

        При заданном пожелании кнопки нет вовсе: правила пожелание не понимают,
        и переключение увело бы человека в заведомо другой ответ. Лучше не
        предлагать, а объяснить, если спросит прямо.
        """
        if intent.mood and chosen == "model":
            return None
        tail = f" на «{focus.name}»" if focus is not None else ""
        target = "crew" if chosen == "model" else "model"
        label = "Подобрать по авторству" if target == "crew" else "Подобрать моделью"
        payload = "|".join(
            [
                target,
                quote(intent.mood or "", safe=""),
                quote(focus.name if focus is not None else "", safe=""),
                str(intent.limit or ""),
            ]
        )
        return (f"{label}{tail}", f"pick {payload}")

    def _answer_about(self, intent: Intent, *, now: datetime | None = None) -> Reply:
        """«Что за сериал X»: карточка из каталога, а не из нашего списка."""
        if not intent.show:
            return Reply(text=plain(["О каком сериале рассказать?"]))
        tracked = self.db.find_shows(intent.show)
        try:
            external_id = tracked[0].key.external_id if tracked else self._search_id(intent.show)
        except LLMError as exc:
            return Reply(text=plain([f"Модель не ответила: {exc}", "Попробуйте ещё раз."]))
        if external_id is None:
            return Reply(
                text=plain(
                    [f"«{intent.show}» не нашёл ни в списке, ни в каталоге — даже по описанию."]
                )
            )
        payload = self.source.get_show(external_id)

        lines = [f"{payload.title} ({', '.join(payload.genres) or payload.kind or 'сериал'})"]
        if payload.status:
            lines.append(
                "Статус: " + payload.status + (f", канал {payload.network}" if payload.network else "")
            )
        if payload.rating is not None:
            lines.append(f"Рейтинг TVmaze: {payload.rating}")
        blurb = one_liner(payload.title, payload.summary, llm=self.llm)  # type: ignore[arg-type]
        if blurb:
            lines.append(blurb)

        if tracked:
            item = next((it for it in self.list_shows(now=now) if it.show.id == tracked[0].id), None)
            if item and item.next_episode and item.next_episode.aired_at:
                lines.append(
                    f"Следующий эпизод: {_when(item.next_episode.aired_at, self.config)}"
                )
            lines.extend(self.where_lines(tracked[0]))
        else:
            lines.append("Ещё не отслеживается.")
        if payload.url:
            lines.append(payload.url)

        buttons = (
            () if tracked else (((f"Отслеживать: {payload.title}", f"add {payload.external_id}"),),)
        )
        return Reply(text=footer(lines), buttons=buttons)

    def _search_id(self, query: str) -> str | None:
        """Каталог источника: сначала как название, потом как описание.

        Человек спрашивает «что за сериал, где людям режут память» — и это
        описание, а не название. Без второй попытки такой вопрос всегда
        заканчивался бы «не нашёл».
        """
        found = self._search_by_name(query)
        if found:
            return found
        title = describe_title(query, llm=self.llm)  # type: ignore[arg-type]
        if not title or title.upper().startswith("НЕТ") or normalize_name(title) == normalize_name(query):
            return None
        return self._search_by_name(title)

    def _search_by_name(self, query: str) -> str | None:
        """Точное совпадение по названию, иначе лучшее из выдачи."""
        try:
            found = list(self.source.search(query))
        except ScheduleError:
            return None
        if not found:
            return None
        needle = normalize_name(query)
        exact = next((item for item in found if normalize_name(item.title) == needle), None)
        return (exact or found[0]).external_id

    def _focus_show(self, name: str | None) -> Show | None:
        """Сериал, названный в запросе: «похожие на Slow Horses»."""
        if not name:
            return None
        found = self.db.find_shows(name)
        return found[0] if found else None

    def blurb(self, item: Recommendation) -> str | None:
        """Кратко о самом сериале — показывают и бот, и CLI."""
        return one_liner(item.show.title, item.show.summary, llm=self.llm)  # type: ignore[arg-type]

    def why(self, item: Recommendation) -> str:
        """Одна строка «почему» — её показывают и бот, и CLI."""
        return self._why(item)

    def _why(self, item: Recommendation) -> str:
        """Одна строка «почему»: словами модели, а без неё — фактами из API."""
        prose = explain(item.show.title, item.reasons, llm=self.llm)  # type: ignore[arg-type]
        return prose or "; ".join(item.reasons)

    def _poll_show(self, show: Show) -> ShowPoll:
        """Перечитать один сериал: один сериал упал — остальные проверяем дальше."""
        try:
            result = self._store(self._fetch(show, fresh=True), fresh=True)
        except ScheduleError as exc:
            return ShowPoll(
                show=show,
                episodes_total=self.db.count_episodes(show.id),
                new_episodes=0,
                updated_episodes=0,
                without_time=self.db.count_episodes_without_time(show.id),
                error=str(exc),
            )
        stored = result.show or show
        added, updated = self._last_counts
        return ShowPoll(
            show=stored,
            episodes_total=self.db.count_episodes(stored.id),
            new_episodes=added,
            updated_episodes=updated,
            without_time=self.db.count_episodes_without_time(stored.id),
        )

    def _store(self, record, *, fresh: bool = False) -> AddResult:
        """Положить карточку и её эпизоды в базу."""
        known = self.db.get_by_identifier(self.source.name, record.external_id) is not None
        stored = self.db.upsert_show(self.source.name, record)
        episodes = list(self.source.get_episodes(record.external_id, fresh=fresh))
        added, updated = self.db.upsert_episodes(stored.id, episodes)
        self._last_counts = (added, updated)
        message = f"эпизодов в базе: {len(episodes)} (новых {added}, обновлено {updated})"
        status = "exists" if known else "added"
        return AddResult(status=status, show=stored, episodes=len(episodes), message=message)

    def _fetch(self, show: Show, *, fresh: bool = False):
        """Карточка сериала из источника по его ключу."""
        return self.source.get_show(show.key.external_id, fresh=fresh)


#: Слова о виде раздачи и о повторном поиске, а не о названии.
_TORRENT_KIND = re.compile(
    r"^(?:для\s+)?(?:сериал\w*|фильм\w*|шоу|торрент\w*|раздач\w*|"
    r"переискать|переищи|перепроверь|обнови|заново|ещё\s+раз)\s+",
    re.I,
)
_TORRENT_GENERIC = {
    "сериал",
    "сериалы",
    "фильм",
    "фильмы",
    "шоу",
    "торрент",
    "торренты",
    "раздача",
    "раздачи",
    "раздачу",
}


def _clean_torrent_query(text: str) -> str:
    """Убрать из запроса слова о виде раздачи, оставив название."""
    value = " ".join((text or "").split()).strip(" ,.;:!?«»\"'")
    while value:
        cleaned = _TORRENT_KIND.sub("", value).strip(" ,.;:!?«»\"'")
        if cleaned == value:
            break
        value = cleaned
    return value


def _is_generic_torrent_query(value: str) -> bool:
    """«Найди фильм» — это ещё не запрос: названия в нём нет."""
    return normalize_name(value) in _TORRENT_GENERIC


def _torrent_rows(hits: Sequence[TorrentHit]) -> list[TorrentRow]:
    """Находки поиска в том же виде, в каком их показывает база."""
    return [
        TorrentRow(
            source=hit.source,
            external_id=hit.torrent_id,
            filename=hit.filename,
            size=hit.size,
            seeders=hit.seeders,
            leechers=hit.leechers,
            url=hit.page_url,
            magnet=hit.magnet,
        )
        for hit in hits
    ]


def plain(lines: Sequence[str]) -> str:
    """Служебный ответ: данных TVmaze в нём нет, подпись не приписываем."""
    return "\n".join(line for line in lines if line)


def add_link_hint(tvmaze_id: int) -> str:
    """Готовая команда вместо тупика: добавить ссылку на этот сериал."""
    return f"series-watcher where --add {tvmaze_id} --url <ссылка>"


def _when(value: datetime | None, config: Config) -> str:
    if value is None:
        return "время неизвестно"
    return value.astimezone(config.tz).strftime("%d.%m.%Y %H:%M")


def _episodes_for(episodes: Sequence[Episode], season: int | None, number: int | None) -> list[Episode]:
    return [
        episode
        for episode in episodes
        if (season is None or episode.season == season)
        and (number is None or episode.number == number)
    ]


_MONTHS = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)

_WEEKDAYS = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)


def _day_heading(day: str, today: date) -> str:
    """«Сегодня», «Завтра», а дальше — день недели с датой.

    Месяцы свои, а не через `strftime`: локаль в контейнере английская, и в
    русском ответе вылез бы «October».
    """
    if day == today.isoformat():
        return "Сегодня"
    if day == (today + timedelta(days=1)).isoformat():
        return "Завтра"
    when = date.fromisoformat(day)
    return f"{_WEEKDAYS[when.weekday()].capitalize()}, {when.day} {_MONTHS[when.month - 1]}"


def _plural_days(days: int) -> str:
    """«Ближайшие 1 день», «2 дня», «5 дней» — по-русски это три формы."""
    if days % 10 == 1 and days % 100 != 11:
        word = "день"
    elif 2 <= days % 10 <= 4 and not 12 <= days % 100 <= 14:
        word = "дня"
    else:
        word = "дней"
    return f"Ближайшие {days} {word}"
