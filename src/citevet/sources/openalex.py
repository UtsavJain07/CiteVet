"""OpenAlex: DOI lookups and title search over the OpenAlex works API.

OpenAlex merges Crossref, DataCite, PubMed, arXiv and repository records into one catalogue that
also covers conference papers without a DOI. Single-work lookups are free. Searches draw on a
daily budget that resets at midnight UTC: about 100 searches a day without an API key, shared by
everyone behind the same IP address, and about 1,000 with a free key.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from citevet.errors import SourceError, SourceUnavailable
from citevet.ids import arxiv_id_from_doi, find_arxiv_id, normalize_arxiv_id, normalize_doi
from citevet.models import Author, Work, WorkType
from citevet.net.types import HttpResponse, ParamValue, RequestKind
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
        params = search_params(query, limit)
        if params is None:
            return []
        response = await self._get("openalex.search", f"{BASE_URL}/works", params, kind="search")
        if response.status == 404:
            return []
        return parse_search(_decode(response))[:limit]

    async def _get(
        self,
        bucket: str,
        url: str,
        params: Mapping[str, ParamValue],
        *,
        kind: RequestKind = "lookup",
    ) -> HttpResponse:
        """GET with the API key, turning a spent daily budget into :class:`SourceUnavailable`."""
        full_params = {**params, **self._credentials()}
        response = await self.http.get(
            bucket, url, params=full_params, accept=(200, 404, 429), kind=kind
        )
        if response.status != 429:
            return response
        if budget_exhausted(response):
            self.http.mark_unavailable(SOURCE, BUDGET_REASON)
            raise SourceUnavailable(SOURCE, BUDGET_REASON)
        # A per-second limit or a busy moment: ask again without accepting 429, so the HTTP layer
        # applies its usual Retry-After handling and backoff.
        logger.debug("OpenAlex rate limit hit; retrying through the HTTP layer")
        return await self.http.get(bucket, url, params=full_params, accept=(200, 404), kind=kind)

    def _credentials(self) -> dict[str, ParamValue]:
        """The API key when configured. OpenAlex ignores ``mailto``, so no address is sent."""
        key = self.settings.openalex_api_key
        return {"api_key": key.get_secret_value()} if key is not None else {}
