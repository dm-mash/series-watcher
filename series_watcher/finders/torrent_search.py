"""Поиск раздач через torrent-search-mcp: apibay, 1337x, EZTV, SubsPlease и другие.

Пакет ставится отдельно (`pip install torrent-search-mcp`), и импортируется
лениво: без него сервис работает как обычно, просто не ищет раздачи. Ключей не
нужно — трекеры публичные.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Sequence

from .base import FinderError, FinderUnavailable, TorrentHit, prune_magnet

#: Из-за чего отсекаем находки: они не про серию, а мусор в выдаче трекера.
_NOISE = re.compile(r"\b(software|game|dlc|repack|fitgirl|bundle|cracked|keygen)\b", re.I)
_EPISODE_CODE = re.compile(r"(?:^|[^0-9])s?(\d{1,2})[ex](\d{1,3})(?:[^0-9]|$)", re.I)
#: Код серии в начале названия файла: за ним проверяем соседство с названием сериала.
_EPISODE_AT_START = re.compile(r"s?(\d{1,4})[ex](\d{1,3})(?:[^0-9]|$)", re.I)
#: Служебные слова не мешают сравнению: «The Office» и «Office» — один сериал.
_STOP_WORDS = frozenset({"the", "a", "an", "and"})
#: Уточнение версии между названием и кодом: «The.Office.US.S02E05».
_QUALIFIERS = frozenset({"us", "uk", "au", "ca", "nz", "ie"})
_YEAR = re.compile(r"(?:19|20)\d{2}")
#: Апостроф трекеры то ставят, то нет: «Bob's Burgers» и «Bobs.Burgers».
_APOSTROPHE = re.compile(r"['’`]")
#: Какие трекеры оставляем: YTS и FitGirl — это фильмы и игры, нам не нужно.
DEFAULT_EXCLUDE = "yts.mx,fitgirl-repacks.site"


class TorrentSearchFinder:
    """Поиск раздач через библиотеку `torrent_search`."""

    name = "torrent"
    description = "раздачи с apibay, 1337x, EZTV, SubsPlease, Nyaa"

    def __init__(self, *, limit: int = 20, exclude_sources: str = DEFAULT_EXCLUDE) -> None:
        self._limit = limit
        self._exclude_sources = exclude_sources

    def available(self) -> bool:
        return _import_api() is not None

    def search(self, show: str, season: int, number: int, *, limit: int = 5) -> Sequence[TorrentHit]:
        api = _import_api()
        if api is None:
            raise FinderUnavailable("поиск раздач не установлен: pip install torrent-search-mcp")
        query = f"{show} s{season:02d}e{number:02d}".lower()
        found = self._ask(api, query)

        hits: list[TorrentHit] = []
        seen: set[str] = set()
        for item in found:
            hit = _to_hit(item)
            if hit is None or not _fits(hit, season, number, show=show):
                continue
            key = hit.filename.lower()
            if key in seen:
                continue
            seen.add(key)
            hits.append(hit)
        # Сиды решают всё: без них раздача мёртвая, с ними — живая.
        hits.sort(key=lambda hit: -hit.seeders)
        return hits[:limit]

    def search_query(self, query: str, *, limit: int = 5) -> Sequence[TorrentHit]:
        """Раздачи по произвольному запросу: серию здесь не ищем и не проверяем.

        Отсев «не та серия» и «игра/репак» относится к эпизодам. Для фильма,
        игры или другого файла он был бы враньём: человек сам назвал, что ищет.
        """
        api = _import_api()
        if api is None:
            raise FinderUnavailable("поиск раздач не установлен: pip install torrent-search-mcp")
        text = " ".join((query or "").split()).lower()
        if not text:
            return ()
        found = self._ask(api, text)

        hits: list[TorrentHit] = []
        seen: set[str] = set()
        for item in found:
            hit = _to_hit(item, noise=False)
            if hit is None:
                continue
            key = hit.filename.lower()
            if key in seen:
                continue
            seen.add(key)
            hits.append(hit)
        hits.sort(key=lambda hit: -hit.seeders)
        return hits[:limit]

    def _ask(self, api: Any, query: str) -> Any:
        try:
            return asyncio.run(api.search_torrents(query, max_items=self._limit))
        except Exception as exc:  # noqa: BLE001 - трекер мог упасть как угодно
            raise FinderError(f"поиск не удался: {exc}") from exc

    def magnet(self, torrent_id: str) -> str | None:
        api = _import_api()
        if api is None:
            raise FinderUnavailable("поиск раздач не установлен: pip install torrent-search-mcp")
        try:
            magnet = asyncio.run(api.get_torrent(torrent_id))
        except Exception as exc:  # noqa: BLE001
            raise FinderError(f"магнит не отдался: {exc}") from exc
        return prune_magnet(magnet)


def _import_api() -> Any | None:
    """Ленивый импорт: без пакета сервис просто не ищет, а не падает."""
    try:
        from torrent_search import torrent_search_api
    except Exception:  # noqa: BLE001 - ImportError и любой сбой зависимостей
        return None
    return torrent_search_api


def _to_hit(item: Any, *, noise: bool = True) -> TorrentHit | None:
    name = (getattr(item, "filename", "") or "").strip()
    if not name or (noise and _NOISE.search(name)):
        return None
    return TorrentHit(
        torrent_id=str(getattr(item, "id", "") or ""),
        filename=name,
        source=str(getattr(item, "source", "") or "?"),
        seeders=int(getattr(item, "seeders", 0) or 0),
        leechers=int(getattr(item, "leechers", 0) or 0),
        size=getattr(item, "size", None),
        page_url=getattr(item, "page_url", None),
    )


def _fits(hit: TorrentHit, season: int, number: int, *, show: str | None = None) -> bool:
    """Название обязано содержать именно нашу серию и быть про наш сериал.

    Код сравниваем как числа: у трекеров «S2E5» и «S02E05» — одно и то же. А вот
    пакеты («S04E01-06») отсекаем: серия там входит, но человек просил одиночную.
    `show` отсекает чужой сериал с тем же кодом: «Strike Back S02E05» — не «Strike».
    """
    for match in _EPISODE_CODE.finditer(hit.filename):
        try:
            if int(match.group(1)) != season or int(match.group(2)) != number:
                continue
        except ValueError:  # pragma: no cover - регулярное выражение даёт цифры
            continue
        if _is_pack(hit.filename):
            return False
        return show is None or _matches_show(hit.filename, show, season, number)
    return False


def _matches_show(filename: str, show: str, season: int, number: int) -> bool:
    """Название сериала стоит в файле и сразу за ним — код нашей серии.

    Соседство обязательно: «Strike Back S02E05» содержит «Strike», но это другой
    сериал. Между названием и кодом допускаем только год: так пишут
    «Show.2022.S02E05». Статьи при сравнении выбрасываем, точки и подчёркивания
    для трекеров — те же пробелы.
    """
    wanted = _title_words(show)
    if not wanted:
        return True
    words = _words(filename)
    size = len(wanted)
    for start in range(len(words) - size + 1):
        if words[start : start + size] != wanted:
            continue
        tail = words[start + size :]
        if tail and (_YEAR.fullmatch(tail[0]) or tail[0] in _QUALIFIERS):
            tail = tail[1:]
        if not tail:
            continue
        code = _EPISODE_AT_START.match(tail[0])
        if code and int(code.group(1)) == season and int(code.group(2)) == number:
            return True
    return False


def _title_words(name: str) -> tuple[str, ...]:
    """Слова названия без статей и уточнений в скобках: «Doctor Who (2005)»."""
    return _words(re.sub(r"\([^)]*\)", " ", name or ""))


def _words(text: str) -> tuple[str, ...]:
    """Слова для сравнения: без регистра и апострофов, без служебных слов."""
    text = _APOSTROPHE.sub("", text.casefold())
    return tuple(word for word in re.findall(r"\w+", text) if word not in _STOP_WORDS)


def _is_pack(filename: str) -> bool:
    """Пакет вида `S04E01-06`: серия входит, но это не она одна."""
    return bool(re.search(r"[ex]\d{1,3}\s*[-–]\s*\d{1,3}", filename, re.I))


def build(**_kwargs: Any) -> TorrentSearchFinder:
    """Сборка поиска из настроек — как `schedule.build_source`."""
    from ..config import Config

    config = Config.from_env()
    return TorrentSearchFinder(
        limit=config.torrent_search_limit,
        exclude_sources=config.torrent_exclude_sources or DEFAULT_EXCLUDE,
    )