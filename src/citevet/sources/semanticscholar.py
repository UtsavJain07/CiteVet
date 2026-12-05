"""Semantic Scholar Academic Graph client: closest-title match and DOI lookup.

Without an API key, requests share Semantic Scholar's public pool, which often answers 429; the
HTTP layer backs off and retries. A configured key is sent in the ``x-api-key`` header only.
Both endpoints answer 404 when they hold no matching paper.
"""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote

from citevet.errors import SourceError
from citevet.ids import normalize_arxiv_id, normalize_doi
from citevet.models import Author, Work, WorkType
from citevet.net.types import HttpResponse
from citevet.sources.base import SearchQuery, Source
from citevet.text import collapse_ws, split_display_name, strip_markup

logger = logging.getLogger(__name__)

NAME = "semanticscholar"
BASE_URL = "https://api.semanticscholar.org/graph/v1"
PAPER_PAGE_URL = "https://www.semanticscholar.org/paper/"
FIELDS = (
    "title,authors,year,venue,publicationVenue,externalIds,publicationTypes,journal,"
    "citationCount,publicationDate"
)
MAX_QUERY_CHARS = 300

PUBLICATION_TYPES: dict[str, WorkType] = {
    "JournalArticle": WorkType.ARTICLE,
    "Review": WorkType.ARTICLE,
    "Editorial": WorkType.ARTICLE,
    "LettersAndComments": WorkType.ARTICLE,
    "CaseReport": WorkType.ARTICLE,
    "ClinicalTrial": WorkType.ARTICLE,
    "MetaAnalysis": WorkType.ARTICLE,
    "Study": WorkType.ARTICLE,
    "Conference": WorkType.PROCEEDINGS,
    "Book": WorkType.BOOK,
    "BookSection": WorkType.CHAPTER,
    "Dataset": WorkType.DATASET,
    "News": WorkType.OTHER,
}
"""Semantic Scholar ``publicationTypes`` values and the work type each one means."""

# A record often carries several types; conference papers, for instance, are usually tagged
# both JournalArticle and Conference. The most specific type wins.
_TYPE_PRECEDENCE: tuple[WorkType, ...] = (
    WorkType.BOOK,
    WorkType.CHAPTER,
    WorkType.DATASET,
    WorkType.PROCEEDINGS,
    WorkType.ARTICLE,
)
_ARXIV_VENUES = frozenset({"arxiv", "arxiv.org", "corr"})
_HYPHENS_RE = re.compile(r"[\-\u2010-\u2015]")  # ASCII hyphen and Unicode dashes


def parse_work(data: Any) -> Work | None:
    """Normalise one Semantic Scholar paper object.

    Returns ``None`` for a paper without an id or title. Raises :class:`SourceError` when
    ``data`` is not a JSON object.
    """
    if not isinstance(data, dict):
        raise SourceError(NAME, "unexpected response shape")
    paper_id = _text(data.get("paperId"))
    raw_title = _text(data.get("title"))
    title = strip_markup(raw_title) if raw_title else None
    if not paper_id or not title:
        return None

    external = _object(data.get("externalIds"))
    doi_text = _text(external.get("DOI"))
    arxiv_text = _text(external.get("ArXiv"))
    arxiv_id = normalize_arxiv_id(arxiv_text) if arxiv_text else None

    journal = _object(data.get("journal"))
    names = _venue_names(data, journal)
    proper = [name for name in names if not _is_arxiv_venue(name)]
    # Papers first posted on arXiv often list "ArXiv" as their journal even after publication,
    # so arXiv only counts as the venue when nothing else is known.
    venue = proper[0] if proper else (names[0] if names else None)
    preprint = not proper and (arxiv_id is not None or bool(names))

    year = _year_value(data.get("year"))
    date_year = _date_year(data.get("publicationDate"))
    return Work(
        source=NAME,
        id=paper_id,
        url=PAPER_PAGE_URL + paper_id,
        title=title,
        authors=_authors(data.get("authors")),
        year=year if year is not None else date_year,
        years=sorted({value for value in (year, date_year) if value is not None}),
        venue=venue,
        volume=_journal_volume(journal),
        pages=None if _from_arxiv(journal) else _text(journal.get("pages")),
        doi=normalize_doi(doi_text) if doi_text else None,
        arxiv_id=arxiv_id,
        type=WorkType.PREPRINT if preprint else work_type(data.get("publicationTypes")),
        cited_by=_int_value(data.get("citationCount")),
    )


def parse_match(payload: Any) -> list[Work]:
    """The papers in a ``/paper/search/match`` response (the endpoint returns at most one)."""
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise SourceError(NAME, "unexpected response shape")
    works: list[Work] = []
    for item in payload["data"]:
        work = parse_work(item)
        if work is not None:
            works.append(work)
    return works


def work_type(publication_types: Any) -> WorkType:
    """The work type for a ``publicationTypes`` list; ``OTHER`` when none is known."""
    if not isinstance(publication_types, list):
        return WorkType.OTHER
    mapped = {
        PUBLICATION_TYPES.get(value, WorkType.OTHER)
        for value in publication_types
        if isinstance(value, str)
    }
    return next((kind for kind in _TYPE_PRECEDENCE if kind in mapped), WorkType.OTHER)


def match_query(query: SearchQuery) -> str:
    """The text sent to the title-match endpoint: the title, else the start of the raw string."""
    text = query.title or query.raw
    # Semantic Scholar's search documentation warns that hyphenated terms find nothing, so
    # "Pre-training" is sent as "Pre training".
    return _clip(_HYPHENS_RE.sub(" ", text), MAX_QUERY_CHARS)


class SemanticScholarSource(Source):
    """Semantic Scholar: the closest title match for a reference, and lookups by DOI."""

    name = NAME
    supports_doi = True
    supports_search = True

    async def search(self, query: SearchQuery, *, limit: int = 5) -> list[Work]:
        """The paper whose title best matches the reference, if Semantic Scholar has one."""
        text = match_query(query)
        if not text or limit < 1:
            return []
        response = await self.http.get(
            NAME,
            f"{BASE_URL}/paper/search/match",
            params={"query": text, "fields": FIELDS},
            headers=self._headers(),
            accept=(200, 404),
            kind="search",
        )
        if response.status == 404:
            return []
        return parse_match(_json(response))[:limit]

    async def by_doi(self, doi: str) -> Work | None:
        """The paper Semantic Scholar holds for ``doi``, or ``None``."""
        normalized = normalize_doi(doi)
        if normalized is None:
            logger.debug("not looking up %r: not a DOI", doi)
            return None
        response = await self.http.get(
            NAME,
            f"{BASE_URL}/paper/DOI:{quote(normalized, safe='/')}",
            params={"fields": FIELDS},
            headers=self._headers(),
            accept=(200, 404),
        )
        if response.status == 404:
            return None
        return parse_work(_json(response))

    def _headers(self) -> dict[str, str]:
        key = self.settings.semantic_scholar_api_key
        return {"x-api-key": key.get_secret_value()} if key is not None else {}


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


def _int_value(value: Any) -> int | None:
    """An integer that is not a bool, or ``None``."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _year_value(value: Any) -> int | None:
    year = _int_value(value)
    return year if year is not None and 1000 <= year <= 9999 else None


def _date_year(value: Any) -> int | None:
    """The year of an ISO date such as ``2018-06-01``."""
    if isinstance(value, str) and len(value) >= 4 and value[:4].isdigit():
        return int(value[:4])
    return None


def _authors(value: Any) -> list[Author]:
    authors: list[Author] = []
    if not isinstance(value, list):
        return authors
    for item in value:
        name = _text(item.get("name")) if isinstance(item, dict) else None
        author = split_display_name(name) if name else None
        if author is not None:
            authors.append(author)
    return authors


def _venue_names(data: dict[str, Any], journal: dict[str, Any]) -> list[str]:
    """Candidate venue names in order of preference: journal, venue, publication venue."""
    candidates = (
        journal.get("name"),
        data.get("venue"),
        _object(data.get("publicationVenue")).get("name"),
    )
    return [name for name in (_text(value) for value in candidates) if name]


def _is_arxiv_venue(name: str) -> bool:
    lowered = name.lower()
    return lowered in _ARXIV_VENUES or lowered.startswith("arxiv")


def _from_arxiv(journal: dict[str, Any]) -> bool:
    name = _text(journal.get("name"))
    return name is not None and _is_arxiv_venue(name)


def _journal_volume(journal: dict[str, Any]) -> str | None:
    """The journal volume; arXiv placeholders such as ``abs/1607.06450`` are not volumes."""
    volume = _text(journal.get("volume"))
    if volume is None or _from_arxiv(journal) or volume.lower().startswith("abs/"):
        return None
    return volume


def _clip(text: str, limit: int) -> str:
    """Collapse whitespace and cut ``text`` to at most ``limit`` characters at a word boundary."""
    text = collapse_ws(text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    return cut[:space] if space > limit // 2 else cut
