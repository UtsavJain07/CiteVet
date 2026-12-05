"""DataCite: metadata for DOIs that Crossref does not register.

DataCite registers DOIs for arXiv papers (``10.48550/arXiv.*``), Zenodo and figshare deposits,
datasets, software, and many theses and reports. Only DOI lookups are used: references without a
DOI are rarely DataCite records, and the core sources cover searching.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from citevet.errors import SourceError
from citevet.ids import arxiv_id_from_doi, normalize_arxiv_id, normalize_doi, normalize_isbn
from citevet.models import Author, Work, WorkType
from citevet.net.types import HttpResponse
from citevet.sources.base import Source
from citevet.text import collapse_ws, split_display_name, strip_markup

logger = logging.getLogger(__name__)

SOURCE = "datacite"
BASE_URL = "https://api.datacite.org"

TYPE_MAP: dict[str, WorkType] = {
    "Preprint": WorkType.PREPRINT,
    "JournalArticle": WorkType.ARTICLE,
    "DataPaper": WorkType.ARTICLE,
    "ConferencePaper": WorkType.PROCEEDINGS,
    "ConferenceProceeding": WorkType.PROCEEDINGS,
    "Book": WorkType.BOOK,
    "BookChapter": WorkType.CHAPTER,
    "Dissertation": WorkType.THESIS,
    "Report": WorkType.REPORT,
    "Dataset": WorkType.DATASET,
    "Software": WorkType.SOFTWARE,
    "ComputationalNotebook": WorkType.SOFTWARE,
}
"""``types.resourceTypeGeneral`` values; anything else ("Text", "Image", "Other"...) is OTHER.
arXiv records are always preprints, whatever they declare (older ones say "Text")."""

DATE_TYPES = frozenset({"Issued", "Available", "Submitted", "Accepted", "Copyrighted", "Created"})
"""Dates that say when the work was made or appeared. ``Updated`` is left out because it tracks
metadata changes: arXiv adds one per version, sometimes a decade after the paper appeared."""

VERSION_RELATIONS = frozenset({"IsVersionOf", "IsPreviousVersionOf", "IsIdenticalTo"})
"""Relations under which arXiv records the DOI of the published version, for example
``10.48550/arXiv.hep-th/9711200 IsVersionOf 10.1023/a:1026654312961``."""

_LEADING_YEAR_RE = re.compile(r"^\s*(\d{4})")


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


def _year(value: Any) -> int | None:
    """A plausible year from ``2017``, ``"2017"``, ``"2017-06-12T17:57:34Z"`` or ``"2001/2003"``."""
    if isinstance(value, str):
        match = _LEADING_YEAR_RE.match(value)
        value = int(match.group(1)) if match else None
    if isinstance(value, int) and not isinstance(value, bool) and 1000 <= value <= 2100:
        return value
    return None


def _entries(value: Any) -> list[Mapping[str, Any]]:
    """The mappings in a DataCite list field, skipping anything malformed."""
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, Mapping)]


def _titles(value: Any) -> tuple[str | None, str | None]:
    """The main title and the subtitle from ``titles``."""
    main: str | None = None
    fallback: str | None = None
    subtitle: str | None = None
    for entry in _entries(value):
        text = _text(entry.get("title"))
        if not text:
            continue
        kind = entry.get("titleType")
        if kind == "Subtitle":
            subtitle = subtitle or text
        elif not kind:
            main = main or text
        else:
            # AlternativeTitle, TranslatedTitle or Other: used only when no plain title exists.
            fallback = fallback or text
    return main or fallback, subtitle


def _creator(entry: Mapping[str, Any]) -> Author | None:
    family = _text(entry.get("familyName"))
    if family:
        return Author(family=family, given=_text(entry.get("givenName")))
    name = _text(entry.get("name"))
    if not name:
        return None
    if entry.get("nameType") == "Organizational":
        return Author(family=name)
    # Personal names without parts are usually written "Family, Given".
    return split_display_name(name)


def _creators(value: Any) -> list[Author]:
    authors: list[Author] = []
    for entry in _entries(value):
        author = _creator(entry)
        if author is not None:
            authors.append(author)
    return authors


def _publisher(value: Any) -> str | None:
    """``publisher`` is a plain string, or ``{"name": ...}`` in newer API responses."""
    if isinstance(value, Mapping):
        return _text(value.get("name"))
    return _text(value)


def _pages(container: Mapping[str, Any]) -> str | None:
    first = _plain(container.get("firstPage"))
    last = _plain(container.get("lastPage"))
    if first and last and last != first:
        return f"{first}-{last}"
    return first


def _identifiers(value: Any, kind: str) -> list[str]:
    """Alternate identifiers of one type, such as ``arXiv`` or ``ISBN``."""
    found: list[str] = []
    for entry in _entries(value):
        identifier_type = entry.get("identifierType")
        identifier = entry.get("identifier")
        if (
            isinstance(identifier_type, str)
            and identifier_type.lower() == kind.lower()
            and isinstance(identifier, str)
        ):
            found.append(identifier)
    return found


def _isbns(value: Any) -> list[str]:
    isbns: list[str] = []
    for raw in _identifiers(value, "ISBN"):
        isbn = normalize_isbn(raw)
        if isbn and isbn not in isbns:
            isbns.append(isbn)
    return isbns


def _arxiv_id(doi: str, identifiers: Any) -> str | None:
    from_doi = arxiv_id_from_doi(doi)
    if from_doi:
        return from_doi
    for raw in _identifiers(identifiers, "arXiv"):
        arxiv_id = normalize_arxiv_id(raw)
        if arxiv_id:
            return arxiv_id
    return None


def _published_doi(related: Any, doi: str) -> str | None:
    """The journal DOI an arXiv record points to, if the authors gave arXiv one."""
    for entry in _entries(related):
        identifier_type = entry.get("relatedIdentifierType")
        if not isinstance(identifier_type, str) or identifier_type.upper() != "DOI":
            continue
        relation = entry.get("relationType")
        if not isinstance(relation, str) or relation not in VERSION_RELATIONS:
            continue
        value = entry.get("relatedIdentifier")
        target = normalize_doi(value) if isinstance(value, str) else None
        if target and target != doi and arxiv_id_from_doi(target) is None:
            return target
    return None


def _date_years(value: Any) -> tuple[list[int], int | None]:
    """Years of the dates in :data:`DATE_TYPES`, and the year of the ``Issued`` date."""
    years: list[int] = []
    issued: int | None = None
    for entry in _entries(value):
        kind = entry.get("dateType")
        if not isinstance(kind, str) or kind not in DATE_TYPES:
            continue
        year = _year(entry.get("date"))
        if year is None:
            continue
        years.append(year)
        if kind == "Issued" and issued is None:
            issued = year
    return years, issued


def parse_work(resource: Mapping[str, Any]) -> Work | None:
    """Turn one DataCite ``dois`` resource (``{"id", "type", "attributes"}``) into a Work.

    Returns ``None`` when the record has no DOI or no title.
    """
    attributes = resource.get("attributes")
    if not isinstance(attributes, Mapping):
        return None
    raw_doi = attributes.get("doi") or resource.get("id")
    doi = normalize_doi(raw_doi) if isinstance(raw_doi, str) else None
    title, subtitle = _titles(attributes.get("titles"))
    if not doi or not title:
        return None

    publication_year = _year(attributes.get("publicationYear"))
    date_years, issued = _date_years(attributes.get("dates"))
    known = {*date_years, publication_year} if publication_year else set(date_years)
    years = sorted(known)
    year = publication_year or issued or (years[0] if years else None)

    is_arxiv = arxiv_id_from_doi(doi) is not None
    container = attributes.get("container")
    container = container if isinstance(container, Mapping) else {}
    types = attributes.get("types")
    general = types.get("resourceTypeGeneral") if isinstance(types, Mapping) else None
    if is_arxiv:
        work_type = WorkType.PREPRINT
    elif isinstance(general, str):
        work_type = TYPE_MAP.get(general, WorkType.OTHER)
    else:
        work_type = WorkType.OTHER

    return Work(
        source=SOURCE,
        id=doi,
        url=f"https://doi.org/{doi}",
        title=title,
        subtitle=subtitle,
        authors=_creators(attributes.get("creators")),
        year=year,
        years=years,
        venue=_text(container.get("title")) or ("arXiv" if is_arxiv else None),
        publisher=_publisher(attributes.get("publisher")),
        volume=_plain(container.get("volume")),
        issue=_plain(container.get("issue")),
        pages=_pages(container),
        doi=doi,
        arxiv_id=_arxiv_id(doi, attributes.get("identifiers")),
        isbns=_isbns(attributes.get("identifiers")),
        type=work_type,
        published_doi=_published_doi(attributes.get("relatedIdentifiers"), doi)
        if is_arxiv
        else None,
    )


def parse_lookup(payload: Any) -> Work | None:
    """Parse the decoded body of ``GET /dois/{doi}``."""
    resource = payload.get("data") if isinstance(payload, Mapping) else None
    if not isinstance(resource, Mapping):
        raise SourceError(SOURCE, "unexpected response shape")
    return parse_work(resource)


def _decode(response: HttpResponse) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError(SOURCE, "unexpected response shape") from exc


class DataCiteSource(Source):
    """Looks up DOIs registered with DataCite."""

    name = SOURCE
    core = False
    supports_doi = True

    async def by_doi(self, doi: str) -> Work | None:
        normalized = normalize_doi(doi)
        if normalized is None:
            logger.debug("not a DOI, skipping the DataCite lookup: %r", doi)
            return None
        response = await self.http.get(
            "datacite", f"{BASE_URL}/dois/{quote(normalized)}", accept=(200, 404)
        )
        if response.status == 404:
            return None
        return parse_lookup(_decode(response))
