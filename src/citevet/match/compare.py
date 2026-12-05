"""Field-by-field comparison of a citation with the record accepted as the cited work.

Every difference becomes an :class:`~citevet.models.Issue`. A difference is major only when the
evidence leaves no innocent reading: an unregistered DOI, a DOI whose record is another work, a
first author the record does not list, two unrelated well-known venues. Differences that
ordinary citation habits explain (reprints and editions, preprint and published years,
conference and journal versions, abbreviated venues, a slightly different title) are minor or
not reported at all.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from citevet.ids import arxiv_doi, arxiv_id_from_doi, arxiv_year
from citevet.match.authors import (
    compare_authors,
    families_in_record,
    is_organisation,
    is_truncation_marker,
    same_author,
    same_family,
)
from citevet.match.normalize import fold, normalize_text
from citevet.match.rank import cites_preprint, is_preprint
from citevet.match.score import (
    DEFAULT,
    is_book_like,
    reference_title_similarity,
    title_similarity,
    verify,
)
from citevet.match.venues import (
    VenueRelation,
    canonical_venue,
    compare_venues,
    is_preprint_venue,
    venue_kind,
)
from citevet.models import Author, FieldName, Issue, Reference, Severity, Work, WorkType
from citevet.text import truncate

# Some sources cap long author lists, so a cited name missing from a record with this many
# authors may simply have been cut off.
_LONG_AUTHOR_LIST = 100
# Preprint and published versions of one paper, or a conference paper and its journal
# extension, usually appear within these many years of each other.
_VERSION_YEARS = 5
_EXTENSION_YEARS = 3

_CONFERENCE_ENTRY_TYPES = frozenset({"inproceedings", "conference", "proceedings"})
_PAGE_PREFIX_RE = re.compile(r"^(?:pp?\.?|pages?)\s*")
_PAGE_SEPARATOR_RE = re.compile(r"\s*(?:-+|[–—‒−‐‑]|\bto\b)\s*")
_VOLUME_PREFIX_RE = re.compile(r"^(?:vol(?:ume)?|v)\b\s*")
_NAMES_SHOWN = 3


@dataclass(frozen=True, slots=True)
class DoiCheck:
    """What is known about the cited DOI besides the matched record."""

    cited: str
    registered: bool | None = None
    """Whether doi.org knows the DOI; ``None`` when it was not asked or did not answer."""
    resolved_to: Work | None = None
    """The record the DOI resolves to, when it could be fetched."""


@dataclass(frozen=True, slots=True)
class ArxivCheck:
    """What is known about the cited arXiv id besides the matched record."""

    cited: str
    resolved_to: Work | None = None
    """The arXiv record for the id, when it could be fetched."""
    exists: bool | None = None
    """Whether arXiv knows the id; ``None`` when it was not asked or did not answer."""


def compare(
    ref: Reference,
    work: Work,
    *,
    versions: Sequence[Work] = (),
    doi_check: DoiCheck | None = None,
    arxiv_check: ArxivCheck | None = None,
) -> list[Issue]:
    """Every difference between ``ref`` and the matched record ``work``, identifiers first.

    ``versions`` are other records of the same work (the preprint, the conference version):
    their years, venues and identifiers count as agreeing with the citation.
    """
    return [
        *_doi_issues(ref, work, versions, doi_check),
        *_arxiv_issues(ref, work, versions, arxiv_check),
        *_title_issues(ref, work),
        *_author_issues(ref, work),
        *_year_issues(ref, work, versions),
        *_venue_issues(ref, work, versions),
        *_number_issues(ref, work),
    ]


def _issue(
    field: FieldName,
    severity: Severity,
    message: str,
    cited: str | int | None = None,
    found: str | int | None = None,
) -> Issue:
    return Issue(
        field=field,
        severity=severity,
        message=message,
        cited=None if cited is None else str(cited),
        found=None if found is None else str(found),
    )


# --- identifiers --------------------------------------------------------------------------------


def _record_arxiv_ids(work: Work) -> set[str]:
    ids = {work.arxiv_id} | {
        arxiv_id_from_doi(doi) for doi in (work.doi, work.published_doi) if doi
    }
    return {value for value in ids if value}


def _known_arxiv_ids(work: Work, versions: Sequence[Work]) -> set[str]:
    ids = _record_arxiv_ids(work)
    for version in versions:
        ids |= _record_arxiv_ids(version)
    return ids


def _known_dois(work: Work, versions: Sequence[Work]) -> set[str]:
    dois: set[str] = set()
    for record in (work, *versions):
        dois.update(doi.lower() for doi in (record.doi, record.published_doi) if doi)
    dois.update(arxiv_doi(arxiv_id) for arxiv_id in _known_arxiv_ids(work, versions))
    return dois


def _same_work(ref: Reference, work: Work, other: Work) -> bool:
    """Whether ``other`` (what a cited identifier resolves to) is a version of the cited work."""
    if _known_dois(work, ()) & _known_dois(other, ()):
        return True
    if verify(ref, other, via_identifier=True).accepted:
        return True
    title = work.full_title or work.title
    return (
        title is not None
        and title_similarity(title, other) >= DEFAULT.exact_title
        and bool(work.authors)
        and bool(other.authors)
        and same_author(work.authors[0], other.authors[0])
    )


def _describe(work: Work) -> str:
    return truncate(work.full_title or work.title or work.id, 80)


def _doi_issues(
    ref: Reference, work: Work, versions: Sequence[Work], check: DoiCheck | None
) -> list[Issue]:
    cited = ref.doi
    if not cited or cited.lower() in _known_dois(work, versions):
        return []
    if check is not None and check.registered is False:
        return [_issue(FieldName.DOI, Severity.MAJOR, f"DOI {cited} is not registered", cited)]
    other = check.resolved_to if check is not None else None
    if other is not None:
        if _same_work(ref, work, other):
            return []
        message = f"DOI {cited} belongs to another work: {_describe(other)}"
        return [_issue(FieldName.DOI, Severity.MAJOR, message, cited, other.doi)]
    if not work.doi:
        return []
    message = f"DOI differs from the record's ({work.doi})"
    # A preprint and its published version carry different DOIs; when the record is one and
    # the cited DOI may be the other, the difference proves nothing.
    cited_preprint_doi = arxiv_id_from_doi(cited) is not None
    other_version = is_preprint(work) != cited_preprint_doi and not (
        cited_preprint_doi and _known_arxiv_ids(work, versions)
    )
    if other_version:
        return [_issue(FieldName.DOI, Severity.MINOR, message, cited, work.doi)]
    # The cited DOI was looked up but gave no record (the lookup failed, or the DOI is registered
    # with another agency), so nothing shows that it names another work rather than another
    # version of this one.
    if check is not None and check.resolved_to is None and check.registered is not False:
        message += "; the cited DOI's record couldn't be read, so it may belong to another version"
        return [_issue(FieldName.DOI, Severity.MINOR, message, cited, work.doi)]
    return [_issue(FieldName.DOI, Severity.MAJOR, message, cited, work.doi)]


def _arxiv_issues(
    ref: Reference, work: Work, versions: Sequence[Work], check: ArxivCheck | None
) -> list[Issue]:
    cited = ref.arxiv_id
    if not cited or cited.lower() in _known_arxiv_ids(work, versions):
        return []
    if check is not None and check.exists is False:
        return [
            _issue(FieldName.ARXIV_ID, Severity.MAJOR, f"arXiv id {cited} does not exist", cited)
        ]
    other = check.resolved_to if check is not None else None
    if other is not None:
        if _same_work(ref, work, other):
            return []
        message = f"arXiv id {cited} belongs to another work: {_describe(other)}"
        return [_issue(FieldName.ARXIV_ID, Severity.MAJOR, message, cited, other.arxiv_id)]
    recorded = work.arxiv_id or (arxiv_id_from_doi(work.doi) if work.doi else None)
    if not recorded:
        return []
    message = f"arXiv id differs from the record's ({recorded})"
    return [_issue(FieldName.ARXIV_ID, Severity.MAJOR, message, cited, recorded)]


# --- title and authors --------------------------------------------------------------------------


def _title_issues(ref: Reference, work: Work) -> list[Issue]:
    if not ref.title:
        return []
    score = reference_title_similarity(ref, work)
    if score >= DEFAULT.exact_title:
        return []
    found = work.full_title or work.title
    # Below the identifier threshold the record was accepted only because the cited DOI or
    # arXiv id points at it, so the cited title belongs to something else. Book titles vary
    # too much between editions and catalogues for that to be conclusive.
    if score < DEFAULT.identifier_title and not is_book_like(ref, work):
        return [
            _issue(
                FieldName.TITLE, Severity.MAJOR, "Title does not match the record", ref.title, found
            )
        ]
    return [_issue(FieldName.TITLE, Severity.MINOR, "Title differs slightly", ref.title, found)]


def _names(authors: Sequence[Author]) -> str:
    shown = ", ".join(str(author) for author in authors[:_NAMES_SHOWN])
    hidden = len(authors) - _NAMES_SHOWN
    return f"{shown} and {hidden} more" if hidden > 0 else shown


def _group_only(authors: Sequence[Author]) -> bool:
    """A short author list without given names: organisations ("OpenAI") or bare surnames."""
    return len(authors) <= 3 and all(not author.given for author in authors)


def _other_script(author: Author) -> bool:
    """Whether the name is written, at least in part, in a script other than the Latin one
    (Cyrillic, Greek, Chinese...)."""
    return any(
        char.isalpha() and not (char.isascii() or unicodedata.name(char, "").startswith("LATIN"))
        for char in str(author)
    )


def _author_issues(ref: Reference, work: Work) -> list[Issue]:
    comparison = compare_authors(ref.authors, work.authors, cited_truncated=ref.authors_truncated)
    if comparison.cited == 0 or comparison.found == 0:
        return []
    people = [author for author in ref.authors if not is_truncation_marker(author)]
    first = people[0]
    record_names = _names(work.authors)
    # A record that writes names in another script than the citation ("Пустовойт, В. И." for
    # "V. I. Pustovoit") cannot be compared letter by letter, so it contradicts no cited name;
    # neither can a record that lists only groups or bare names.
    other_script = any(map(_other_script, work.authors)) and not any(map(_other_script, people))
    uncomparable = (_group_only(work.authors) and not _group_only(people)) or other_script
    unmatched = list(comparison.unmatched_cited)
    family_found = families_in_record(unmatched, work.authors)
    issues: list[Issue] = []
    if (
        unmatched
        and comparison.first_position == 0
        and _appended_to_complete_match(people, unmatched, comparison.found)
    ):
        # Every record author is matched and the extra names come after them: the record lists
        # fewer people (or the citation adds contributors), whatever the extra names look like.
        message = f"Not in the record's author list: {_names(unmatched)}"
        return [_issue(FieldName.AUTHORS, Severity.MINOR, message, _names(unmatched), record_names)]
    others = list(zip(unmatched, family_found, strict=True))
    first_renamed = comparison.first_position is None and family_found[0]
    renamed = [author for author, known in others[1:] if known] if first_renamed else []
    if not first_renamed:
        renamed = [
            author
            for author, known in (others[1:] if comparison.first_position is None else others)
            if known
        ]
    if first_renamed and renamed:
        # Several people under the right family names but the wrong given names is how invented
        # author lists look; one such difference is more often a nickname or a typo.
        conflicting = [first, *renamed]
        message = f"Given names differ from the record for {_names(conflicting)}"
        issues.append(
            _issue(FieldName.AUTHORS, Severity.MAJOR, message, _names(conflicting), record_names)
        )
    elif comparison.first_position is None:
        issues.append(_first_author_issue(first, family_found[0], work, uncomparable))
    elif comparison.first_position > 0:
        message = (
            f"Author order differs: {first} is author {comparison.first_position + 1} in the record"
        )
        issues.append(_issue(FieldName.AUTHORS, Severity.MINOR, message, str(first), record_names))
    if renamed and not first_renamed:
        severity = Severity.MAJOR if len(renamed) >= 2 else Severity.MINOR
        message = f"Given names differ for {_names(renamed)}"
        issues.append(_issue(FieldName.AUTHORS, severity, message, _names(renamed), record_names))
    rest = others[1:] if comparison.first_position is None else others
    absent = [author for author, known in rest if not known]
    if absent:
        conclusive = (len(absent) >= 2 or comparison.cited <= 3) and not uncomparable
        severity = (
            Severity.MAJOR
            if conclusive and comparison.found < _LONG_AUTHOR_LIST
            else Severity.MINOR
        )
        message = f"Not in the record's author list: {_names(absent)}"
        issues.append(_issue(FieldName.AUTHORS, severity, message, _names(absent), record_names))
    # A group author ("ATLAS Collaboration") stands for every member the record lists.
    truncated = ref.authors_truncated or len(people) < len(ref.authors)
    if (
        not truncated
        and comparison.found > comparison.cited
        and not any(map(is_organisation, people))
    ):
        message = (
            f"The citation lists {comparison.cited} of the record's {comparison.found} authors"
        )
        issues.append(
            _issue(FieldName.AUTHORS, Severity.MINOR, message, comparison.cited, comparison.found)
        )
    return issues


def _appended_to_complete_match(
    people: Sequence[Author], absent: Sequence[Author], found: int
) -> bool:
    """Whether every record author was matched and the cited names missing from the record are
    exactly the last ones cited: the shape of a record that lists fewer people (a truncated or
    incomplete record, or a citation that also lists contributors), not of a wrong author list.

    Compared as a multiset of the list's tail, because such lists often repeat a name that also
    appears among the authors.
    """
    if not absent or len(absent) >= len(people):
        return False
    matched = len(people) - len(absent)
    tail = people[matched:]
    return matched >= found and Counter(tail) == Counter(absent)


def _first_author_issue(first: Author, family_found: bool, work: Work, uncomparable: bool) -> Issue:
    record_names = _names(work.authors)
    if family_found:
        namesake = next(author for author in work.authors if same_family(first, author))
        message = f"First author's given name differs: cited {first}, record {namesake}"
        return _issue(FieldName.AUTHORS, Severity.MINOR, message, str(first), str(namesake))
    message = f"First author {first} is not in the record's author list"
    # Group authors ("ATLAS Collaboration") are often replaced by individual names in records,
    # and a record listing only organisations or bare names, or names in another script, cannot
    # contradict a person.
    severity = Severity.MINOR if uncomparable or is_organisation(first) else Severity.MAJOR
    return _issue(FieldName.AUTHORS, severity, message, str(first), record_names)


# --- year and venue -----------------------------------------------------------------------------


def _years_pool(ref: Reference, work: Work, versions: Sequence[Work]) -> set[int]:
    years: set[int] = set()
    for record in (work, *versions):
        years.update(record.years)
        if record.year is not None:
            years.add(record.year)
    arxiv_ids = {ref.arxiv_id} | _known_arxiv_ids(work, versions)
    years.update(year for value in arxiv_ids if value and (year := arxiv_year(value)))
    return years


def _kind(venue: str | None, *, conference: bool, journal: bool) -> str | None:
    kind = venue_kind(venue)
    if kind in ("conference", "journal"):
        return kind
    if conference:
        return "conference"
    if journal:
        return "journal"
    return None


def _conference_and_journal(ref: Reference, work: Work, record_year: int) -> bool:
    """Whether the record looks like the journal version of a cited conference paper, or the
    conference version of a cited journal paper: same title, journal published later."""
    if ref.year is None:
        return False
    cited_kind = _kind(
        ref.venue,
        conference=ref.entry_type in _CONFERENCE_ENTRY_TYPES,
        journal=ref.entry_type == "article",
    )
    record_kind = _kind(
        work.venue,
        conference=work.type is WorkType.PROCEEDINGS,
        journal=work.type is WorkType.ARTICLE,
    )
    if {cited_kind, record_kind} != {"conference", "journal"}:
        return False
    if reference_title_similarity(ref, work) < DEFAULT.exact_title:
        return False
    lag = record_year - ref.year if cited_kind == "conference" else ref.year - record_year
    return 0 <= lag <= _EXTENSION_YEARS


def _year_explanation(ref: Reference, work: Work, cited_year: int, record_year: int) -> str | None:
    """Why a cited year two or more years from the record's may still be right."""
    if is_book_like(ref, work):
        return "books are often reprinted"
    if abs(record_year - cited_year) <= _VERSION_YEARS:
        cites_earlier_preprint = (
            cites_preprint(ref) or ref.arxiv_id is not None
        ) and record_year > cited_year
        cites_later_publication = is_preprint(work) and record_year < cited_year
        if cites_earlier_preprint or cites_later_publication or work.published_doi:
            return "preprint and published versions differ"
    if _conference_and_journal(ref, work, record_year):
        return "conference and journal versions differ"
    return None


def _year_issues(ref: Reference, work: Work, versions: Sequence[Work]) -> list[Issue]:
    if ref.year is None:
        return []
    cited_year = ref.year
    pool = _years_pool(ref, work, versions)
    if not pool:
        return []
    closest = min(pool, key=lambda year: (abs(year - cited_year), year))
    gap = abs(closest - cited_year)
    if gap == 0:
        return []
    message = f"Year differs: cited {cited_year}, record {closest}"
    if gap == 1:
        return [_issue(FieldName.YEAR, Severity.MINOR, message, cited_year, closest)]
    explanation = _year_explanation(ref, work, cited_year, closest)
    if explanation:
        return [
            _issue(
                FieldName.YEAR, Severity.MINOR, f"{message} ({explanation})", cited_year, closest
            )
        ]
    return [_issue(FieldName.YEAR, Severity.MAJOR, message, cited_year, closest)]


def _closest_year(ref: Reference, work: Work) -> int | None:
    years = set(work.years) | ({work.year} if work.year is not None else set())
    if not years or ref.year is None:
        return None
    cited_year = ref.year
    return min(years, key=lambda year: (abs(year - cited_year), year))


def _venue_issues(ref: Reference, work: Work, versions: Sequence[Work]) -> list[Issue]:
    if not ref.venue or not work.venue:
        return []
    if is_preprint_venue(ref.venue) or is_preprint_venue(work.venue):
        return []
    relation = compare_venues(ref.venue, work.venue)
    if relation in (VenueRelation.SAME, VenueRelation.ALIAS, VenueRelation.UNKNOWN):
        return []
    agreeing = (VenueRelation.SAME, VenueRelation.ALIAS)
    if any(compare_venues(ref.venue, version.venue) in agreeing for version in versions):
        return []
    cited_name = canonical_venue(ref.venue) or truncate(ref.venue, 60)
    found_name = canonical_venue(work.venue) or truncate(work.venue, 60)
    message = f"Venue differs: cited {cited_name}, record {found_name}"
    if relation is VenueRelation.DIFFERENT_KNOWN:
        record_year = _closest_year(ref, work)
        if record_year is not None and _conference_and_journal(ref, work, record_year):
            message += " (conference and journal versions differ)"
        else:
            return [_issue(FieldName.VENUE, Severity.MAJOR, message, ref.venue, work.venue)]
    return [_issue(FieldName.VENUE, Severity.MINOR, message, ref.venue, work.venue)]


# --- volume and pages ---------------------------------------------------------------------------


def _volume_key(value: str) -> str:
    text = _VOLUME_PREFIX_RE.sub("", normalize_text(value))
    numbers = re.findall(r"\d+", text)
    return str(int(numbers[0])) if numbers else text


def _page_range(value: str) -> tuple[str, str | None]:
    text = _PAGE_PREFIX_RE.sub("", fold(value).strip())
    parts = [part.strip(" .,;:") for part in _PAGE_SEPARATOR_RE.split(text, maxsplit=1)]
    start = parts[0]
    end = parts[1] if len(parts) > 1 and parts[1] else None
    if start.isdecimal():
        start = str(int(start))
        # "123-30" is a common short form of "123-130".
        if end and end.isdecimal() and len(end) < len(start):
            end = start[: len(start) - len(end)] + end
    if end and end.isdecimal():
        end = str(int(end))
    return start, end


def _same_pages(a: str, b: str) -> bool:
    start_a, end_a = _page_range(a)
    start_b, end_b = _page_range(b)
    # A citation that gives only the first page agrees with the full range.
    return start_a == start_b and (end_a is None or end_b is None or end_a == end_b)


def _number_issues(ref: Reference, work: Work) -> list[Issue]:
    issues: list[Issue] = []
    if ref.volume and work.volume and _volume_key(ref.volume) != _volume_key(work.volume):
        message = f"Volume differs: cited {ref.volume}, record {work.volume}"
        issues.append(_issue(FieldName.VOLUME, Severity.MINOR, message, ref.volume, work.volume))
    if ref.pages and work.pages and not _same_pages(ref.pages, work.pages):
        message = f"Pages differ: cited {ref.pages}, record {work.pages}"
        issues.append(_issue(FieldName.PAGES, Severity.MINOR, message, ref.pages, work.pages))
    return issues
