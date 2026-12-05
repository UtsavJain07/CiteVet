"""Crossref: DOI lookups and bibliographic search over the Crossref REST API.

Crossref registers DOIs for most journal articles, conference papers, books and chapters. A lookup
fetches one record by DOI. A search sends the whole reference string to Crossref's
``query.bibliographic`` matcher, which weighs title, authors, venue and year together, and parses
the top hits.

A reference printed without a title (``J. Aasi et al., Classical Quantum Gravity 32, 074001
(2015).``) gives that matcher little to weigh beyond the journal's name, which many articles
share. It is searched by field instead: the first author's family name and the journal, among
works published within a year of the cited one (see :func:`field_search_params`).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from citevet.errors import SourceError
from citevet.ids import normalize_doi, normalize_isbn
from citevet.models import Author, Work, WorkType
from citevet.net.types import HttpResponse, ParamValue
from citevet.sources.base import SearchQuery, Source
from citevet.text import collapse_ws, split_display_name, strip_markup

logger = logging.getLogger(__name__)

SOURCE = "crossref"
BASE_URL = "https://api.crossref.org"
QUERY_LIMIT = 1000
"""Longest ``query.bibliographic`` value sent, in characters."""
MAX_ROWS = 1000
"""Crossref's cap on ``rows``."""
FIELD_SEARCH_ROWS = 10
"""Records requested by a field search: its hits are the first author's works in a three-year
window, ranked by how well their journal matches, so the cited one is often not the first."""

FIELDS: tuple[str, ...] = (
    "DOI",
    "type",
    "title",
    "subtitle",
    "author",
    "container-title",
    "short-container-title",
    "publisher",
    "volume",
    "issue",
    "page",
    "article-number",
    "ISBN",
    "issued",
    "published",
    "published-print",
    "published-online",
    "posted",
    "updated-by",
    "update-to",
    "relation",
    "is-referenced-by-count",
)
"""Every field :func:`parse_work` reads.

Searches request exactly these with ``select``. Crossref accepts all of them there, including
``updated-by`` and ``relation``, so a search result carries the same retraction and preprint links
as a single-record lookup and :meth:`CrossrefSource.details` has nothing to add.
"""

DATE_FIELDS: tuple[str, ...] = (
    "issued",
    "published",
    "published-print",
    "published-online",
    "posted",
)
"""Dates that say when the work appeared, in the order a citation picks its year from.

``created`` and ``deposited`` record when the metadata was registered, often years later, so they
are never used.
"""

TYPE_MAP: dict[str, WorkType] = {
    "journal-article": WorkType.ARTICLE,
    "proceedings-article": WorkType.PROCEEDINGS,
    "posted-content": WorkType.PREPRINT,
    "book": WorkType.BOOK,
    "monograph": WorkType.BOOK,
    "edited-book": WorkType.BOOK,
    "reference-book": WorkType.BOOK,
    "book-chapter": WorkType.CHAPTER,
    "book-section": WorkType.CHAPTER,
    "book-part": WorkType.CHAPTER,
    "reference-entry": WorkType.CHAPTER,
    "dissertation": WorkType.THESIS,
    "report": WorkType.REPORT,
    "report-component": WorkType.REPORT,
    "dataset": WorkType.DATASET,
    "database": WorkType.DATASET,
}
"""Crossref work types; anything else (journal issues, peer reviews, standards...) is OTHER."""

RETRACTION_TYPES = frozenset({"retraction", "withdrawal", "removal"})
"""``updated-by`` types meaning the work itself was taken back. Corrections, errata and
expressions of concern leave the work standing, so they do not count."""

_RETRACTED_TITLE_RE = re.compile(r"^RETRACTED\b")
"""The marker some publishers (Elsevier, Springer) put at the start of a retracted article's
title. Only the upper-case form counts: "Retracted: <title>" is how some retraction notices are
titled, and a notice is not the retracted work."""

_SERIES_RE = re.compile(
    r"^(?:lecture notes\b"
    r"|communications in computer and information science"
    r"|advances in intelligent systems and computing"
    r"|studies in computational intelligence"
    r"|smart innovation, systems and technologies"
    r"|ifip advances in information and communication technology"
    r"|springer proceedings in\b"
    r"|frontiers in artificial intelligence and applications"
    r"|studies in health technology and informatics"
    r"|methods in molecular biology"
    r"|advances in experimental medicine and biology)",
    re.IGNORECASE,
)
"""Book series that Crossref lists next to the volume title in ``container-title``. Springer
puts the series first (``["Lecture Notes in Computer Science", "Medical Image Computing ...
- MICCAI 2015"]``), but citations name the volume."""

_LEFTOVER_TAG_RE = re.compile(
    r"</?(?:b|i|u|em|strong|sup|sub|sc|scp|span|p|br|italic|bold|inline-formula|math|mml:[a-z]+)"
    r"\b[^<>]{0,200}>",
    re.IGNORECASE,
)


def _text(value: Any) -> str | None:
    """A string field with markup removed, or ``None`` when absent or empty."""
    if not isinstance(value, str):
        return None
    text = strip_markup(value)
    if _LEFTOVER_TAG_RE.search(text):
        # Some deposits escape their markup twice ("&lt;b&gt;Title&lt;/b&gt;"), so the first pass
        # only decodes the entities and a second one removes the tags they turn into.
        text = strip_markup(text)
    return text or None


def _first_text(value: Any) -> str | None:
    """The first non-empty entry of a Crossref list field such as ``title``."""
    if isinstance(value, str):
        return _text(value)
    if isinstance(value, list):
        for entry in value:
            text = _text(entry)
            if text:
                return text
    return None


def _plain(value: Any) -> str | None:
    """Volume, issue and page values, which Crossref sends as strings or occasionally numbers."""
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


def _plausible_year(value: Any) -> int | None:
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if isinstance(value, int) and not isinstance(value, bool) and 1000 <= value <= 2100:
        return value
    return None


def _date_year(value: Any) -> int | None:
    """The year of a Crossref date such as ``{"date-parts": [[2015, 5, 27]]}``."""
    if not isinstance(value, Mapping):
        return None
    parts = value.get("date-parts")
    if not isinstance(parts, list) or not parts:
        return None
    first = parts[0]
    if not isinstance(first, list) or not first:
        return None
    return _plausible_year(first[0])


def _author(entry: Mapping[str, Any]) -> Author | None:
    family = _text(entry.get("family"))
    given = _text(entry.get("given"))
    if family:
        return Author(family=family, given=given)
    name = _text(entry.get("name"))
    if name:
        # Crossref sends organisations ("The ENCODE Project Consortium") as a bare name.
        return Author(family=name)
    if given:
        return split_display_name(given)
    return None


def _authors(value: Any) -> list[Author]:
    authors: list[Author] = []
    if not isinstance(value, list):
        return authors
    for entry in value:
        if isinstance(entry, Mapping):
            author = _author(entry)
            if author is not None:
                authors.append(author)
    return authors


def _venue(item: Mapping[str, Any]) -> str | None:
    """The journal, proceedings or book title, preferring a volume title over its series."""
    container = item.get("container-title")
    titles = [text for text in map(_text, container) if text] if isinstance(container, list) else []
    for title in titles:
        if not _SERIES_RE.match(title):
            return title
    if titles:
        return titles[0]
    return _first_text(item.get("short-container-title"))


def _isbns(value: Any) -> list[str]:
    isbns: list[str] = []
    if not isinstance(value, list):
        return isbns
    for entry in value:
        isbn = normalize_isbn(entry) if isinstance(entry, str) else None
        if isbn and isbn not in isbns:
            isbns.append(isbn)
    return isbns


def _update_type(update: Any) -> str:
    if not isinstance(update, Mapping):
        return ""
    kind = update.get("type")
    return kind.strip().lower().replace("-", "_") if isinstance(kind, str) else ""


def _is_retracted(item: Mapping[str, Any], title: str) -> bool:
    updated_by = item.get("updated-by")
    if isinstance(updated_by, list) and any(
        _update_type(update) in RETRACTION_TYPES for update in updated_by
    ):
        return True
    # A record that updates another one is a notice; its title describes the work it retracts.
    is_notice = bool(item.get("update-to"))
    return bool(_RETRACTED_TITLE_RE.match(title)) and not is_notice


def _preprint_of(relation: Any) -> str | None:
    """The DOI of the version of record, from ``relation.is-preprint-of``."""
    if not isinstance(relation, Mapping):
        return None
    targets = relation.get("is-preprint-of")
    if not isinstance(targets, list):
        return None
    for target in targets:
        if not isinstance(target, Mapping):
            continue
        id_type = target.get("id-type")
        value = target.get("id")
        if isinstance(id_type, str) and id_type.lower() == "doi" and isinstance(value, str):
            doi = normalize_doi(value)
            if doi:
                return doi
    return None


def parse_work(item: Mapping[str, Any]) -> Work | None:
    """Turn one Crossref work (a lookup's ``message`` or a search item) into a :class:`Work`.

    Returns ``None`` for records without a DOI or a title, such as some journal-issue records.
    """
    raw_doi = item.get("DOI")
    doi = normalize_doi(raw_doi) if isinstance(raw_doi, str) else None
    title = _first_text(item.get("title"))
    if not doi or not title:
        return None
    dated = [_date_year(item.get(field)) for field in DATE_FIELDS]
    years = sorted({year for year in dated if year is not None})
    year = next((year for year in dated if year is not None), None)
    kind = item.get("type")
    return Work(
        source=SOURCE,
        id=doi,
        url=f"https://doi.org/{doi}",
        title=title,
        subtitle=_first_text(item.get("subtitle")),
        authors=_authors(item.get("author")),
        year=year,
        years=years,
        venue=_venue(item),
        publisher=_text(item.get("publisher")),
        volume=_plain(item.get("volume")),
        issue=_plain(item.get("issue")),
        pages=_plain(item.get("page")) or _plain(item.get("article-number")),
        doi=doi,
        isbns=_isbns(item.get("ISBN")),
        type=TYPE_MAP.get(kind, WorkType.OTHER) if isinstance(kind, str) else WorkType.OTHER,
        is_retracted=_is_retracted(item, title),
        published_doi=_preprint_of(item.get("relation")),
        cited_by=_count(item.get("is-referenced-by-count")),
    )


def _message(payload: Any) -> Mapping[str, Any]:
    message = payload.get("message") if isinstance(payload, Mapping) else None
    if not isinstance(message, Mapping):
        raise SourceError(SOURCE, "unexpected response shape")
    return message


def parse_lookup(payload: Any) -> Work | None:
    """Parse the decoded body of ``GET /works/{doi}``."""
    return parse_work(_message(payload))


def parse_search(payload: Any) -> list[Work]:
    """Parse the decoded body of ``GET /works?query...``, keeping Crossref's order."""
    items = _message(payload).get("items")
    if not isinstance(items, list):
        raise SourceError(SOURCE, "unexpected response shape")
    works: list[Work] = []
    for item in items:
        work = parse_work(item) if isinstance(item, Mapping) else None
        if work is not None:
            works.append(work)
    return works


def _decode(response: HttpResponse) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError(SOURCE, "unexpected response shape") from exc


def _clip(text: str, limit: int) -> str:
    """Shorten ``text`` to at most ``limit`` characters, cutting at a space when one is near."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    return cut[:space] if space > limit // 2 else cut


# Words that journal abbreviations shorten, spelled out for ``query.container-title``, which
# matches whole words: "Phys. Rev. D" finds nothing under "Physical Review D". An abbreviation
# with two readings gets both.
_CONTAINER_WORDS: dict[str, str] = {
    "acad": "academy",
    "adv": "advances",
    "am": "american",
    "ann": "annals annalen",
    "annu": "annual",
    "appl": "applied",
    "astron": "astronomy astronomical",
    "astrophys": "astrophysics astrophysical",
    "biol": "biology biological",
    "chem": "chemistry chemical",
    "class": "classical",
    "commun": "communications",
    "comput": "computational computer computing",
    "condens": "condensed",
    "cosmol": "cosmology",
    "eur": "european",
    "exp": "experimental",
    "gen": "general",
    "geophys": "geophysics geophysical",
    "grav": "gravity",
    "gravit": "gravitation",
    "instrum": "instruments instrumentation",
    "int": "international",
    "j": "journal",
    "jpn": "japan japanese",
    "lett": "letters",
    "mater": "materials",
    "math": "mathematics mathematical",
    "mech": "mechanics",
    "med": "medicine medical",
    "mod": "modern",
    "mol": "molecular",
    "mon": "monthly",
    "nat": "nature natural",
    "natl": "national",
    "not": "notices",
    "nucl": "nuclear",
    "opt": "optics optical",
    "phys": "physics physical",
    "proc": "proceedings",
    "prog": "progress",
    "r": "royal",
    "relativ": "relativity",
    "rep": "reports",
    "res": "research",
    "rev": "review reviews",
    "sci": "science sciences",
    "soc": "society",
    "sov": "soviet",
    "stat": "statistics statistical",
    "theor": "theoretical",
    "trans": "transactions",
}
_CONTAINER_WORD_RE = re.compile(r"[^\W\d_]+|\d+")


def container_query(venue: str) -> str:
    """``venue`` in words for ``query.container-title``, abbreviations spelled out:
    ``"Phys. Rev. D"`` → ``"physics physical review reviews d"``."""
    words = _CONTAINER_WORD_RE.findall(venue.lower())
    return " ".join(_CONTAINER_WORDS.get(word, word) for word in words)


def field_search_params(query: SearchQuery) -> dict[str, ParamValue] | None:
    """Field queries for a reference without a title, or ``None`` when ``query`` is not one.

    The first author's family name goes to ``query.author`` and the venue, its abbreviations
    spelled out (:func:`container_query`), to ``query.container-title``; only works published
    within a year of the cited one count. ``J. Aasi et al., Classical Quantum Gravity 32, 074001
    (2015)`` becomes author "Aasi", container "classical quantum gravity", 2014 to 2016. Needs
    no title, and a first author, a year and a venue.
    """
    if query.title or not query.authors or query.year is None or not query.venue:
        return None
    family = _clip(collapse_ws(query.authors[0]), QUERY_LIMIT)
    venue = _clip(container_query(query.venue), QUERY_LIMIT)
    if not family or not venue:
        return None
    return {
        "query.author": family,
        "query.container-title": venue,
        "filter": f"from-pub-date:{query.year - 1},until-pub-date:{query.year + 1}",
        "rows": FIELD_SEARCH_ROWS,
        "select": ",".join(FIELDS),
    }


def _locates(work: Work, query: SearchQuery) -> bool:
    """Whether ``work`` has the volume and first page (or article number) ``query`` cites."""
    if not (query.volume and query.first_page and work.volume and work.pages):
        return False
    return _number(work.volume) == _number(query.volume) and _number(
        _PAGE_SPLIT_RE.split(work.pages.strip(), maxsplit=1)[0]
    ) == _number(query.first_page)


_PAGE_SPLIT_RE = re.compile(r"\s*[-–—−‐‑]{1,2}\s*")


def _number(value: str) -> str:
    """A volume or page without leading zeros or case: ``"074001"`` → ``"74001"``."""
    text = value.strip().lower()
    prefix = text.rstrip("0123456789")
    if prefix == text:
        return text
    digits = text[len(prefix) :]
    return f"{prefix}{int(digits)}" if digits.isdigit() else text


class CrossrefSource(Source):
    """Looks up DOIs and searches reference strings in Crossref."""

    name = SOURCE
    core = True
    supports_doi = True
    supports_search = True

    async def by_doi(self, doi: str) -> Work | None:
        normalized = normalize_doi(doi)
        if normalized is None:
            logger.debug("not a DOI, skipping the Crossref lookup: %r", doi)
            return None
        response = await self.http.get(
            "crossref.lookup",
            f"{BASE_URL}/works/{quote(normalized)}",
            params=self._contact(),
            accept=(200, 404),
        )
        if response.status == 404:
            return None
        return parse_lookup(_decode(response))

    async def search(self, query: SearchQuery, *, limit: int = 5) -> list[Work]:
        """Candidates for ``query``, best first.

        A reference without a title is first searched by field (:func:`field_search_params`),
        which returns up to :data:`FIELD_SEARCH_ROWS` records. When that finds nothing, or none
        of its records has the volume and first page the reference cites, the reference string
        goes to ``query.bibliographic`` as for any other reference, and its records follow.
        """
        if limit < 1:
            return []
        fields = field_search_params(query)
        found: list[Work] = []
        if fields is not None:
            found = await self._search({**fields, **self._contact()})
            if any(_locates(work, query) for work in found) or (
                found and not (query.volume and query.first_page)
            ):
                return found
        text = _clip(collapse_ws(query.raw), QUERY_LIMIT)
        if not text:
            return found
        params: dict[str, ParamValue] = {
            "query.bibliographic": text,
            "rows": min(limit, MAX_ROWS),
            "select": ",".join(FIELDS),
            **self._contact(),
        }
        works = (await self._search(params))[:limit]
        known = {work.doi for work in works}
        return works + [work for work in found if work.doi not in known]

    async def _search(self, params: dict[str, ParamValue]) -> list[Work]:
        response = await self.http.get(
            "crossref.search",
            f"{BASE_URL}/works",
            params=params,
            accept=(200, 404),
            kind="search",
        )
        if response.status == 404:
            return []
        works = parse_search(_decode(response))
        logger.debug("Crossref search returned %d usable records", len(works))
        return works

    def _contact(self) -> dict[str, ParamValue]:
        """``mailto`` for Crossref's polite pool, sent only when the user configured an address."""
        email = self.settings.contact_email
        return {"mailto": email} if email else {}
