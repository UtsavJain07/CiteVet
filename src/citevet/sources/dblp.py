"""DBLP client: search of the computer-science bibliography.

Since late 2026 DBLP answers scripted clients with HTTP 202 and an HTML bot-check page instead of
JSON. The HTTP layer turns that into :class:`citevet.errors.SourceUnavailable` and stops asking
DBLP for the rest of the run. DBLP is not a core source, so no verdict depends on it.

In the JSON layout, ``author`` is an object for a single author and a list otherwise, ``ee`` and
``venue`` may also be lists, titles end with a period, and homonymous authors carry a
four-digit suffix such as ``Jian Sun 0001``.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from citevet.errors import SourceError
from citevet.ids import arxiv_id_from_doi, find_arxiv_id, normalize_doi
from citevet.models import Author, Work, WorkType
from citevet.net.types import HttpResponse
from citevet.sources.base import SearchQuery, Source
from citevet.text import collapse_ws, split_display_name, strip_markup

logger = logging.getLogger(__name__)

NAME = "dblp"
SEARCH_URL = "https://dblp.org/search/publ/api"
MAX_QUERY_CHARS = 300

PUBLICATION_TYPES: dict[str, WorkType] = {
    "Journal Articles": WorkType.ARTICLE,
    "Conference and Workshop Papers": WorkType.PROCEEDINGS,
    "Informal and Other Publications": WorkType.OTHER,
    "Informal Publications": WorkType.OTHER,
    "Books and Theses": WorkType.BOOK,
    "Parts in Books or Collections": WorkType.CHAPTER,
    "Editorship": WorkType.BOOK,
    "Reference Works": WorkType.CHAPTER,
    "Data and Artifacts": WorkType.DATASET,
    "Withdrawn Items": WorkType.OTHER,
}
"""DBLP publication types and the work type each one means.

Preprint servers and theses are recognised from the venue and record key, not from this table.
"""

PREPRINT_VENUES = frozenset(
    {"CoRR", "IACR Cryptol. ePrint Arch.", "Electron. Colloquium Comput. Complex."}
)
"""DBLP venue names of preprint servers."""

_THESIS_KEY_PREFIXES = ("phd/", "ms/")
_DISAMBIGUATION_RE = re.compile(r"\s+\d{4}$")


def parse_work(info: Any) -> Work | None:
    """Normalise one hit's ``info`` object; ``None`` when it has no key or title."""
    if not isinstance(info, dict):
        raise SourceError(NAME, "unexpected response shape")
    key = _text(info.get("key"))
    title = _title(info.get("title"))
    if key is None or title is None:
        return None
    venue = _first_text(info.get("venue"))
    volume = _text(info.get("volume"))
    link = _first_text(info.get("ee"))
    doi_text = _text(info.get("doi"))
    doi = normalize_doi(doi_text) if doi_text else None
    corr = venue == "CoRR" or key.startswith("journals/corr/")
    preprint = corr or venue in PREPRINT_VENUES
    if volume is not None and volume.lower().startswith("abs/"):
        volume = None
    year = _year(info.get("year"))
    return Work(
        source=NAME,
        id=key,
        url=link or _text(info.get("url")),
        title=title,
        authors=_authors(info.get("authors")),
        year=year,
        years=[year] if year is not None else [],
        venue=venue,
        publisher=_text(info.get("publisher")),
        volume=volume,
        issue=_text(info.get("number")),
        pages=_text(info.get("pages")),
        doi=doi,
        arxiv_id=_corr_arxiv_id(info, doi, link) if corr else None,
        type=WorkType.PREPRINT if preprint else work_type(info.get("type"), key),
    )


def parse_search(payload: Any) -> list[Work]:
    """The records in a ``/search/publ/api`` JSON response, in DBLP's order."""
    result = payload.get("result") if isinstance(payload, dict) else None
    if not isinstance(result, dict) or not isinstance(result.get("hits"), dict):
        raise SourceError(NAME, "unexpected response shape")
    code = _object(result.get("status")).get("@code")
    if code is not None and str(code) != "200":
        raise SourceError(NAME, f"search failed with status {code}")
    hits = result["hits"].get("hit", [])
    if isinstance(hits, dict):
        hits = [hits]
    if not isinstance(hits, list):
        raise SourceError(NAME, "unexpected response shape")
    works: list[Work] = []
    for hit in hits:
        work = parse_work(hit.get("info") if isinstance(hit, dict) else None)
        if work is not None:
            works.append(work)
    return works


def work_type(type_name: Any, key: str = "") -> WorkType:
    """The work type for a DBLP publication type; theses are told apart by their key."""
    if key.startswith(_THESIS_KEY_PREFIXES):
        return WorkType.THESIS
    if not isinstance(type_name, str):
        return WorkType.OTHER
    return PUBLICATION_TYPES.get(type_name, WorkType.OTHER)


class DblpSource(Source):
    """DBLP: title search over computer-science venues."""

    name = NAME
    core = False
    supports_search = True

    async def search(self, query: SearchQuery, *, limit: int = 5) -> list[Work]:
        """Up to ``limit`` records matching the title (or the raw reference)."""
        text = _clip(query.title or query.raw, MAX_QUERY_CHARS)
        if not text or limit < 1:
            return []
        response = await self.http.get(
            NAME,
            SEARCH_URL,
            params={"q": text, "format": "json", "h": limit},
            accept=(200,),
            kind="search",
        )
        return parse_search(_json(response))[:limit]


def _json(response: HttpResponse) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError(NAME, "unexpected response shape") from exc


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> str | None:
    """A non-empty, whitespace-collapsed string, or ``None``."""
    if isinstance(value, str):
        return collapse_ws(value) or None
    return None


def _first_text(value: Any) -> str | None:
    """The value itself, or the first string of a list."""
    if isinstance(value, list):
        return next((text for text in (_text(item) for item in value) if text), None)
    return _text(value)


def _title(value: Any) -> str | None:
    """The title without the period DBLP ends every title with."""
    text = _text(value)
    if text is None:
        return None
    text = strip_markup(text)
    if text.endswith(".") and not text.endswith(".."):
        text = text[:-1].rstrip()
    return text or None


def _year(value: Any) -> int | None:
    text = _text(value)
    if text is not None and len(text) == 4 and text.isdigit():
        return int(text)
    return None


def _corr_arxiv_id(info: dict[str, Any], doi: str | None, link: str | None) -> str | None:
    """The arXiv identifier of a CoRR record.

    CoRR records hold it as the volume (``abs/1512.03385``); newer ones also carry the arXiv DOI.
    """
    return (
        find_arxiv_id(_text(info.get("volume")) or "")
        or (arxiv_id_from_doi(doi) if doi else None)
        or find_arxiv_id(link or "")
    )


def _authors(value: Any) -> list[Author]:
    entries = _object(value).get("author")
    if isinstance(entries, dict | str):
        entries = [entries]
    if not isinstance(entries, list):
        return []
    authors: list[Author] = []
    for entry in entries:
        name = _text(entry.get("text")) if isinstance(entry, dict) else _text(entry)
        author = split_display_name(_DISAMBIGUATION_RE.sub("", name)) if name else None
        if author is not None:
            authors.append(author)
    return authors


def _clip(text: str, limit: int) -> str:
    """Collapse whitespace and cut ``text`` to at most ``limit`` characters at a word boundary."""
    text = collapse_ws(text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    return cut[:space] if space > limit // 2 else cut
