"""OpenAlex: DOI lookups and title search over the OpenAlex works API.

OpenAlex merges Crossref, DataCite, PubMed, arXiv and repository records into one catalogue that
also covers conference papers without a DOI. Single-work lookups are free. Searches draw on a
daily budget that resets at midnight UTC: about 100 searches a day without an API key, shared by
everyone behind the same IP address, and about 1,000 with a free key.

A reference printed without a title but with its volume, first page and year (``A. K. Geim,
Science 324, 1530 (2009).``) is looked up by those numbers with a filter, which costs a tenth of
a search and finds the work itself rather than works that share its words (see
:func:`coordinates_params`).

Once the daily budget is spent, only the requests that draw on it (searches and filters) stop:
autocomplete and single-work lookups cost nothing and go on answering for the rest of the run.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from rapidfuzz import fuzz

from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.ids import arxiv_id_from_doi, find_arxiv_id, normalize_arxiv_id, normalize_doi
from citevet.models import Author, Work, WorkType
from citevet.net.types import Fetcher, HttpResponse, ParamValue, RequestKind
from citevet.sources.base import SearchQuery, Source
from citevet.text import collapse_ws, split_display_name, strip_markup

logger = logging.getLogger(__name__)

SOURCE = "openalex"
BASE_URL = "https://api.openalex.org"
SELECT = ",".join(
    (
        "id",
        "doi",
        "display_name",
        "authorships",
        "publication_year",
        "publication_date",
        "primary_location",
        "type",
        "ids",
        "cited_by_count",
        "is_retracted",
        "locations",
        "biblio",
    )
)
"""Top-level fields requested for searches and lookups; full records are many times larger."""
QUERY_LIMIT = 300
"""Longest search text sent, in characters."""
MAX_PER_PAGE = 200
BUDGET_REASON = "daily budget used up"

TYPE_MAP: dict[str, WorkType] = {
    "article": WorkType.ARTICLE,
    "review": WorkType.ARTICLE,
    "letter": WorkType.ARTICLE,
    "editorial": WorkType.ARTICLE,
    "book-review": WorkType.ARTICLE,
    "data-paper": WorkType.ARTICLE,
    "software-paper": WorkType.ARTICLE,
    "conference-paper": WorkType.PROCEEDINGS,
    "conference-abstract": WorkType.PROCEEDINGS,
    "preprint": WorkType.PREPRINT,
    "book": WorkType.BOOK,
    "book-chapter": WorkType.CHAPTER,
    "reference-entry": WorkType.CHAPTER,
    "dissertation": WorkType.THESIS,
    "report": WorkType.REPORT,
    "dataset": WorkType.DATASET,
    "software": WorkType.SOFTWARE,
}
"""OpenAlex work types. Errata, retraction notices, paratext, peer reviews, standards,
registrations and supplementary material map to OTHER, as does anything unknown."""

_PUNCTUATION_RE = re.compile(r"[^\w\s]|_")
_LEADING_YEAR_RE = re.compile(r"^\s*(\d{4})")


def _clip(text: str, limit: int) -> str:
    """Shorten ``text`` to at most ``limit`` characters, cutting at a space when one is near."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    return cut[:space] if space > limit // 2 else cut


def search_text(text: str) -> str:
    """``text`` prepared for an OpenAlex search: no punctuation, lower case, at most 300 characters.

    Lower case matters because OpenAlex reads upper-case AND, OR and NOT as boolean operators, and
    many older titles are written in capitals.
    """
    return _clip(collapse_ws(_PUNCTUATION_RE.sub(" ", text)).lower(), QUERY_LIMIT)


def search_params(query: SearchQuery, limit: int) -> dict[str, ParamValue] | None:
    """Query parameters for one search, or ``None`` when there is nothing to search for.

    A known title is searched in titles only (``search.title``). Otherwise the whole reference
    string goes to ``search``, which OpenAlex matches against titles, abstracts and full texts.
    """
    if limit < 1:
        return None
    params: dict[str, ParamValue] = {"per_page": min(limit, MAX_PER_PAGE), "select": SELECT}
    title = search_text(query.title) if query.title else ""
    if title:
        params["search.title"] = title
        return params
    raw = search_text(query.raw)
    if not raw:
        return None
    params["search"] = raw
    return params


_FILTER_VOLUME_RE = re.compile(r"\d{1,6}")
_FILTER_PAGE_RE = re.compile(r"[A-Za-z]{0,2}\d{1,7}[a-z]?")


def coordinates_params(query: SearchQuery, limit: int) -> dict[str, ParamValue] | None:
    """Query parameters that look a work up by its volume, first page and year, or ``None``.

    Only for a query without a title that has all three (see
    :attr:`~citevet.sources.base.SearchQuery.located`), and values that cannot break OpenAlex's
    filter syntax. Works published a year before or after the cited one count too.
    """
    if limit < 1 or not query.located or query.year is None:
        return None
    volume = (query.volume or "").strip()
    page = (query.first_page or "").strip()
    if not _FILTER_VOLUME_RE.fullmatch(volume) or not _FILTER_PAGE_RE.fullmatch(page):
        return None
    years = f"{query.year - 1}-{query.year + 1}"
    return {
        "filter": f"biblio.volume:{volume},biblio.first_page:{page},publication_year:{years}",
        "per_page": min(limit, MAX_PER_PAGE),
        "select": SELECT,
    }


AUTOCOMPLETE_FETCH = 3
"""Suggestions fetched as full records per search."""
METERED_RESERVE = 300.0
"""Daily-budget credits the metered title search leaves alone. Below this, a title that
autocomplete can't place counts as not found instead of spending the rest of the budget."""
AUTOCOMPLETE_SIMILARITY = 70.0
"""Least title similarity (0-100) for a suggestion to be fetched."""
_AUTOCOMPLETE_LIMIT = 200
_WORK_ID_RE = re.compile(r"(?:https://openalex\.org/)?(W\d+)$")


def autocomplete_text(title: str) -> str:
    """``title`` prepared for autocomplete: lower case, single spaces, at most 200 characters.

    Punctuation stays: autocomplete tokenises it itself, and dropping an apostrophe ("can t")
    loses matches.
    """
    return _clip(collapse_ws(title).lower(), _AUTOCOMPLETE_LIMIT)


def similar_suggestions(payload: Any, title: str) -> list[str]:
    """Work ids (``W123``) of autocomplete suggestions whose titles resemble ``title``, most
    similar first."""
    cited = search_text(title)
    scored: list[tuple[float, int, str]] = []
    for position, entry in enumerate(_entries(_mapping(payload).get("results"))):
        match = _WORK_ID_RE.search(str(entry.get("id") or ""))
        name = entry.get("display_name")
        if match is None or not isinstance(name, str):
            continue
        score = fuzz.token_sort_ratio(cited, search_text(strip_markup(name)))
        if score >= AUTOCOMPLETE_SIMILARITY:
            scored.append((-score, position, match.group(1)))
    return [work_id for _, _, work_id in sorted(scored)]


def budget_exhausted(response: HttpResponse) -> bool:
    """Whether a 429 response means the daily budget is spent, not a per-second limit.

    OpenAlex names the limit in the body's ``reason`` (``daily_budget``, ``requests_per_second``
    and others). Without a reason, an ``X-RateLimit-Remaining`` of zero or less means the same.
    """
    try:
        body = response.json()
    except ValueError:
        body = None
    reason = body.get("reason") if isinstance(body, Mapping) else None
    if isinstance(reason, str):
        return reason == "daily_budget"
    remaining = response.headers.get("x-ratelimit-remaining")
    if remaining is None:
        return False
    try:
        return float(remaining) <= 0
    except ValueError:
        return False


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return strip_markup(value) or None


def _plain(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return collapse_ws(value) or None
    return None


def _count(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _year(value: Any) -> int | None:
    """A plausible year from ``2017`` or ``"2017-06-12"``."""
    if isinstance(value, str):
        match = _LEADING_YEAR_RE.match(value)
        value = int(match.group(1)) if match else None
    if isinstance(value, int) and not isinstance(value, bool) and 1000 <= value <= 2100:
        return value
    return None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _entries(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, Mapping)]


def _work_id(value: Any) -> str | None:
    """``https://openalex.org/W2626778328`` → ``W2626778328``."""
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().rstrip("/").rsplit("/", 1)[-1] or None


def _authors(value: Any) -> list[Author]:
    authors: list[Author] = []
    for authorship in _entries(value):
        name = _text(_mapping(authorship.get("author")).get("display_name"))
        name = name or _text(authorship.get("raw_author_name"))
        author = split_display_name(name) if name else None
        if author is not None:
            authors.append(author)
    return authors


def _pages(biblio: Mapping[str, Any]) -> str | None:
    first = _plain(biblio.get("first_page"))
    last = _plain(biblio.get("last_page"))
    if first and last and last != first:
        return f"{first}-{last}"
    return first


def _arxiv_from_url(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return normalize_arxiv_id(value) or find_arxiv_id(value)


def _arxiv_id(item: Mapping[str, Any], doi: str | None) -> str | None:
    """The arXiv id from ``ids.arxiv``, an arXiv DOI, or a location hosted on arxiv.org."""
    found = _arxiv_from_url(_mapping(item.get("ids")).get("arxiv"))
    if found:
        return found
    if doi:
        found = arxiv_id_from_doi(doi)
        if found:
            return found
    for location in _entries(item.get("locations")):
        location_doi = location.get("doi")
        normalized = normalize_doi(location_doi) if isinstance(location_doi, str) else None
        found = arxiv_id_from_doi(normalized) if normalized else None
        if found:
            return found
        for key in ("landing_page_url", "pdf_url"):
            url = location.get(key)
            # Only arxiv.org links: other hosts use "abs/<number>" paths that look like arXiv ids.
            if isinstance(url, str) and "arxiv.org/" in url.lower():
                found = _arxiv_from_url(url)
                if found:
                    return found
    return None


def _work_type(kind: Any, source: Mapping[str, Any]) -> WorkType:
    if not isinstance(kind, str):
        return WorkType.OTHER
    if kind == "article" and source.get("type") == "conference":
        # Works not yet retyped as conference-paper still show up as articles in a conference.
        return WorkType.PROCEEDINGS
    return TYPE_MAP.get(kind, WorkType.OTHER)


def parse_work(item: Mapping[str, Any]) -> Work | None:
    """Turn one OpenAlex work (a lookup body or a search result) into a :class:`Work`.

    Returns ``None`` when the record has no id or no title.
    """
    work_id = _work_id(item.get("id"))
    title = _text(item.get("display_name")) or _text(item.get("title"))
    if not work_id or not title:
        return None
    raw_doi = item.get("doi")
    doi = normalize_doi(raw_doi) if isinstance(raw_doi, str) else None
    primary = _mapping(item.get("primary_location"))
    source = _mapping(primary.get("source"))
    publication_year = _year(item.get("publication_year"))
    date_year = _year(item.get("publication_date"))
    years = sorted({year for year in (publication_year, date_year) if year is not None})
    biblio = _mapping(item.get("biblio"))
    return Work(
        source=SOURCE,
        id=work_id,
        url=f"https://openalex.org/{work_id}",
        title=title,
        authors=_authors(item.get("authorships")),
        year=publication_year or date_year,
        years=years,
        venue=_text(source.get("display_name")) or _text(primary.get("raw_source_name")),
        publisher=_text(source.get("host_organization_name")),
        volume=_plain(biblio.get("volume")),
        issue=_plain(biblio.get("issue")),
        pages=_pages(biblio),
        doi=doi,
        arxiv_id=_arxiv_id(item, doi),
        type=_work_type(item.get("type"), source),
        is_retracted=item.get("is_retracted") is True,
        cited_by=_count(item.get("cited_by_count")),
    )


def parse_lookup(payload: Any) -> Work | None:
    """Parse the decoded body of ``GET /works/doi:{doi}``."""
    if not isinstance(payload, Mapping):
        raise SourceError(SOURCE, "unexpected response shape")
    return parse_work(payload)


def parse_search(payload: Any) -> list[Work]:
    """Parse the decoded body of ``GET /works?search...``, keeping OpenAlex's order."""
    results = payload.get("results") if isinstance(payload, Mapping) else None
    if not isinstance(results, list):
        raise SourceError(SOURCE, "unexpected response shape")
    works: list[Work] = []
    for result in results:
        work = parse_work(result) if isinstance(result, Mapping) else None
        if work is not None:
            works.append(work)
    return works


def _decode(response: HttpResponse) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError(SOURCE, "unexpected response shape") from exc


class OpenAlexSource(Source):
    """Looks up DOIs and searches titles in OpenAlex."""

    name = SOURCE
    core = True
    supports_doi = True
    supports_search = True

    def __init__(self, http: Fetcher, settings: Settings) -> None:
        super().__init__(http, settings)
        self.remaining_budget: float | None = None
        """Credits left today, from the last fresh response's ``X-RateLimit-Remaining``."""
        self.metered_exhausted = False
        """Whether a search or filter was refused for a spent daily budget. No more are sent in
        this run; autocomplete and single-work lookups, which cost nothing, still are."""

    async def by_doi(self, doi: str) -> Work | None:
        normalized = normalize_doi(doi)
        if normalized is None:
            logger.debug("not a DOI, skipping the OpenAlex lookup: %r", doi)
            return None
        response = await self._get(
            "openalex.lookup", f"{BASE_URL}/works/doi:{quote(normalized)}", {"select": SELECT}
        )
        if response.status == 404:
            return None
        return parse_lookup(_decode(response))

    async def search(self, query: SearchQuery, *, limit: int = 5) -> list[Work]:
        """Candidates for ``query``, best first.

        A title is first looked up through autocomplete, whose candidates are then fetched as
        full records: neither request counts against the daily budget. Only when autocomplete
        offers nothing resembling the title does the metered title search run; with the budget
        low or spent, autocomplete's answer stands and nothing is found. A reference without a
        title that gives its volume, first page and year is looked up by those instead
        (:func:`coordinates_params`).

        Raises :class:`SourceUnavailable` for a filter or a search of the whole string that the
        spent budget prevents: OpenAlex has not answered those.
        """
        if limit < 1:
            return []
        params = coordinates_params(query, limit)
        autocompleted = False
        if params is None and query.title:
            found = await self._autocomplete_matches(query.title, limit)
            if found:
                return found
            autocompleted = bool(autocomplete_text(query.title))
            if self.remaining_budget is not None and self.remaining_budget < METERED_RESERVE:
                logger.debug(
                    "OpenAlex budget low (%s credits); skipping the title search",
                    self.remaining_budget,
                )
                return []
        if params is None:
            params = search_params(query, limit)
        if params is None:
            return []
        works = await self._metered_works(params, limit)
        if works is not None:
            return works
        if autocompleted:
            # Autocomplete has answered for the title; the search would only have looked further.
            return []
        raise SourceUnavailable(SOURCE, BUDGET_REASON)

    async def _metered_works(
        self, params: Mapping[str, ParamValue], limit: int
    ) -> list[Work] | None:
        """The records of a search or filter, which draw on the daily budget; ``None`` when the
        budget is spent, now or earlier in the run."""
        if self.metered_exhausted:
            return None
        response = await self._send("openalex.search", f"{BASE_URL}/works", params, "search")
        if response.status == 429:
            self.metered_exhausted = True
            logger.warning("OpenAlex's daily budget is spent: no more searches in this run")
            return None
        if response.status == 404:
            return []
        return parse_search(_decode(response))[:limit]

    async def _autocomplete_matches(self, title: str, limit: int) -> list[Work]:
        """Full records of the autocomplete suggestions whose titles resemble ``title``."""
        text = autocomplete_text(title)
        if not text:
            return []
        response = await self._get(
            "openalex.autocomplete", f"{BASE_URL}/autocomplete/works", {"q": text}, kind="search"
        )
        if response.status == 404:
            return []
        ids = similar_suggestions(_decode(response), title)[: min(limit, AUTOCOMPLETE_FETCH)]
        works: list[Work] = []
        for work_id in ids:
            reply = await self._get(
                "openalex.lookup", f"{BASE_URL}/works/{work_id}", {"select": SELECT}
            )
            if reply.status == 404:
                continue
            work = parse_lookup(_decode(reply))
            if work is not None:
                works.append(work)
        return works

    async def _get(
        self,
        bucket: str,
        url: str,
        params: Mapping[str, ParamValue],
        *,
        kind: RequestKind = "lookup",
    ) -> HttpResponse:
        """GET a free endpoint (a lookup or autocomplete) with the API key.

        These cost nothing from the daily budget, so a refusal for a spent budget means OpenAlex
        cannot be used at all: it is marked unavailable and :class:`SourceUnavailable` raised.
        """
        response = await self._send(bucket, url, params, kind)
        if response.status == 429:
            self.http.mark_unavailable(SOURCE, BUDGET_REASON)
            raise SourceUnavailable(SOURCE, BUDGET_REASON)
        return response

    async def _send(
        self, bucket: str, url: str, params: Mapping[str, ParamValue], kind: RequestKind
    ) -> HttpResponse:
        """GET with the API key. A 429 for a spent daily budget comes back as it is."""
        full_params = {**params, **self._credentials()}
        response = await self.http.get(
            bucket, url, params=full_params, accept=(200, 404, 429), kind=kind
        )
        self._note_budget(response)
        if response.status != 429 or budget_exhausted(response):
            return response
        # A per-second limit or a busy moment: ask again without accepting 429, so the HTTP layer
        # applies its usual Retry-After handling and backoff.
        logger.debug("OpenAlex rate limit hit; retrying through the HTTP layer")
        return await self.http.get(bucket, url, params=full_params, accept=(200, 404), kind=kind)

    def _note_budget(self, response: HttpResponse) -> None:
        value = response.headers.get("x-ratelimit-remaining")
        if value is None or response.from_cache:
            return
        try:
            self.remaining_budget = float(value)
        except ValueError:
            return

    def _credentials(self) -> dict[str, ParamValue]:
        """The API key when configured. OpenAlex ignores ``mailto``, so no address is sent."""
        key = self.settings.openalex_api_key
        return {"api_key": key.get_secret_value()} if key is not None else {}
