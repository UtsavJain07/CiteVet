"""Citing sentences from the body of a PDF.

The body is the text outside the reference lists that
:func:`~citevet.extract.sections.find_references` finds, without running heads, page numbers
and footnote marks. Lines are joined into running text (a word hyphenated across lines is
rejoined), and headings and blank lines separate paragraphs.

Numeric markers (``[3]``, ``[3, 5]``, ``[3–5]``, ``[3-5, 8]``) and alphabetic labels
(``[Vas17]``) are matched by their number or label to the entries of the reference list that
follows them, as printed in front of each entry; a supplement with a list of its own is matched
to that list. Author-year markers (``(Vaswani et al., 2017)``, ``Vaswani et al. (2017)``,
``(Smith 2020; Doe and Roe 2019a)``) are matched to the references by the family name of the
first author and the year: the year's letter, the second author or "et al." decide between
references that share both. A marker that fits no reference, or more than one, is dropped and
counted. Superscript numbers cannot be told apart from other digits in extracted text and are
not read.
"""

from __future__ import annotations

import bisect
import functools
import logging
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from citevet.claims.sentences import excerpt, split_sentences
from citevet.claims.types import Citation, PdfCitations
from citevet.extract.pdf import DEFAULT_TIMEOUT, extract_pages
from citevet.extract.rules import parse_reference
from citevet.extract.sections import (
    Line,
    MarkerKind,
    ReferenceSection,
    _read_lines,
    find_references,
    is_heading,
    marker_kind,
    parse_marker,
)
from citevet.extract.split import split_entries
from citevet.match.authors import same_family, surname_in_text
from citevet.models import Author, Location, Reference

__all__ = ["citations_from_pages", "citations_from_pdf"]

logger = logging.getLogger(__name__)

_Style = Literal["numeric", "label", "author_year"]
_MAX_RANGE = 50
"""Longest range of numbers read from one marker such as ``[3–12]``."""
_NAME_CHARS = 60
"""Characters at the start of a printed reference searched for a family name, when the
reference's authors could not be read."""

# --- Patterns -------------------------------------------------------------------------------------

_NUMBER = r"\d{1,3}"
_NUMERIC_RE = re.compile(
    rf"\[\s*({_NUMBER}(?:\s*[-–—]\s*{_NUMBER})?(?:\s*[,;]\s*{_NUMBER}(?:\s*[-–—]\s*{_NUMBER})?)*)"
    r"\s*\]"
)
_RANGE_RE = re.compile(rf"({_NUMBER})(?:\s*[-–—]\s*({_NUMBER}))?")
_LABEL = r"[A-Z][A-Za-z+\-]{0,11}\d{2,4}[a-z]?"
_LABELS_RE = re.compile(rf"\[\s*({_LABEL}(?:\s*[,;]\s*{_LABEL})*)\s*\]")

_UPPER = "A-ZÀ-ÖØ-ÞĀ-ſ"
_PARTICLE = r"(?:van|von|der|den|de|del|della|di|da|dos|du|la|le|ter|ten|zu|bin|al|el)"
# A family name of up to five parts ("Lloyd-Webber", "O'Neil", "Bueno-de-Mesquita"). Each part
# after the first starts with its hyphen or apostrophe, so a part can match in one way only, and
# their number is capped: a long hyphenated word ("Ab-Ab-...-Ab") costs linear time, not
# exponential. A one-letter first part is allowed only before an apostrophe and a capital
# ("O'Neil", "D'Amico").
_SURNAME = (
    rf"(?:{_PARTICLE}\s+){{0,3}}[{_UPPER}](?:['’](?=[{_UPPER}]))?[^\W\d_]+"
    rf"(?:[-'’][^\W\d_]+){{0,4}}"
)
# Names listed before the last one ("Smith, Jones and Lee"): capped, so that a long run of
# comma-separated capitalised words is scanned in linear time, not again from every name in it.
_MAX_LISTED = 10
_NAMES = (
    rf"(?P<first>{_SURNAME})"
    rf"(?:(?P<etal>\s+et\s+al\.?)"
    rf"|(?:\s*,\s*{_SURNAME}){{0,{_MAX_LISTED}}}\s*,?\s+(?:and|&)\s+(?P<last>{_SURNAME})"
    rf"|\s*&\s*(?P<amp>{_SURNAME}))?"
)
_YEAR = r"(?:1[6-9]\d\d|20\d\d)"
_YEARS = rf"{_YEAR}[a-z]?(?:\s*,\s*(?:{_YEAR}[a-z]?|[a-z])(?![\w.]))*"
_YEAR_RE = re.compile(rf"({_YEAR})([a-z]?)")
# Smith (2020), Vaswani et al. (2017a, 2018), Doe and Roe [2019]
_NARRATIVE_RE = re.compile(
    rf"(?<![\w.])(?:{_NAMES})\s*[(\[]\s*(?P<years>{_YEARS})\s*(?:[,;][^()\[\]]{{0,40}})?[)\]]"
)
_GROUP_RE = re.compile(r"[(\[]([^()\[\]]{4,300})[)\]]")
_HAS_YEAR_RE = re.compile(rf"\b{_YEAR}[a-z]?\b")
# One name-year item of a parenthetical citation: "see Smith et al., 2017, p. 3".
_ITEM_RE = re.compile(rf"(?<![\w.])(?:{_NAMES}),?\s+(?P<years>{_YEARS})(?:\s*,[^;]*)?$")
# Capitalised words that come before a year in parentheses without being authors.
_NOT_NAMES = frozenset(
    {
        "Algorithm",
        "Appendix",
        "Chapter",
        "Conference",
        "Eq",
        "Equation",
        "Fig",
        "Figure",
        "Proceedings",
        "Release",
        "Section",
        "Table",
        "Version",
        "Workshop",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    }
)
_FIRST_AUTHOR_END_RE = re.compile(r",|\band\b|&|\(")
_HEADING_RE = re.compile(
    rf"(?:\d{{1,2}}(?:\.\d{{1,2}}){{0,3}}\.?|[A-Z]\.?|[IVX]{{1,5}}\.)\s+[{_UPPER}][^.!?:]{{0,60}}"
)
_UNNUMBERED_HEADINGS = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "related work",
        "method",
        "methods",
        "results",
        "discussion",
        "conclusion",
        "conclusions",
        "acknowledgements",
        "acknowledgments",
    }
)


# --- Public API -----------------------------------------------------------------------------------


def citations_from_pdf(
    path: str | os.PathLike[str],
    references: Sequence[Reference],
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> PdfCitations:
    """The citations in the body of the PDF at ``path``, matched to ``references``.

    ``references`` are the entries read from the same PDF (see
    :func:`~citevet.extract.pdf.references_from_pdf`), with or without their fields parsed.
    Raises :class:`~citevet.errors.InputError` as
    :func:`~citevet.extract.pdf.extract_pages` does.
    """
    pages = extract_pages(path, timeout=timeout)
    return citations_from_pages(pages, references, file=Path(path).name)


def citations_from_pages(
    pages: Sequence[str], references: Sequence[Reference], *, file: str | None = None
) -> PdfCitations:
    """The citations in the body of a document whose pages hold ``pages``, matched to
    ``references``.

    Numbers and labels are matched to references through the markers printed in front of the
    entries, which works when ``references`` were read from these pages; otherwise numbers fall
    back to the order of ``references``. Author-year markers need the references' authors and
    years, which are read from each printed reference when they are missing. ``file`` names
    the document in each citation's location.
    """
    if not references:
        return PdfCitations()
    name = Path(file).name if file else None
    section = find_references(pages)
    parts: list[ReferenceSection] = (
        (list(section.parts) or [section]) if section is not None else []
    )
    warnings: list[str] = []
    lists = _lists(parts, references, warnings)
    result = PdfCitations(warnings=warnings)
    people = _People(references)
    for body in _bodies(pages, section, parts):
        reference_list = lists[body.part] if body.part < len(lists) else _List("author_year", {})
        found = _markers(body.text, reference_list, people)
        result.markers += found.markers
        result.ambiguous += found.ambiguous
        result.unmatched += found.unmatched
        result.citations += _citations(body, found.cites, name)
    if result.citations:
        first = lists[0].style if lists else "author_year"
        result.style = "author_year" if first == "author_year" else "numeric"
    logger.debug(
        "%s: %d citation(s) from %d marker(s); %d ambiguous, %d unmatched",
        name,
        len(result.citations),
        result.markers,
        result.ambiguous,
        result.unmatched,
    )
    return result


# --- Reference lists ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _List:
    """How the text cites one reference list, and its entries by printed number or label."""

    style: _Style
    labels: dict[str, int]
    """``Reference.index`` of each entry, by the number or label printed in front of it."""


def _lists(
    parts: Sequence[ReferenceSection], references: Sequence[Reference], warnings: list[str]
) -> list[_List]:
    """One :class:`_List` per reference list found."""
    by_text: dict[str, int] = {}
    for ref in references:
        by_text.setdefault(ref.raw, ref.index)
    lists: list[_List] = []
    for part in parts:
        kind = (
            (marker_kind(part.lines) or _first_marker_kind(part))
            if part.style == "numbered"
            else None
        )
        if kind is None:
            lists.append(_List("author_year", {}))
            continue
        labels: dict[str, int] = {}
        for entry in split_entries(part):
            index = by_text.get(entry.text)
            if entry.marker is not None and index is not None:
                labels.setdefault(entry.marker, index)
        if not labels and len(parts) == 1 and kind != "label":
            # The references were not read from these pages: number them in order.
            labels = {str(position): ref.index for position, ref in enumerate(references, 1)}
            warnings.append(
                "Numbered citations were matched to the references by their order in the list."
            )
        lists.append(_List("label" if kind == "label" else "numeric", labels))
    return lists


def _first_marker_kind(part: ReferenceSection) -> MarkerKind | None:
    """The marker kind of the first entry of a numbered list that does not start at 1."""
    for line in part.lines:
        if line.text.strip():
            marker = parse_marker(line.text)
            return marker.kind if marker is not None else None
    return None


@dataclass(frozen=True, slots=True)
class _Person:
    index: int
    authors: tuple[Author, ...]
    truncated: bool
    year: int | None
    raw: str


class _People:
    """The first authors and years of the references, read from the printed entry when the
    reference does not hold them. They are read on first use: numbered lists never need them."""

    def __init__(self, references: Sequence[Reference]) -> None:
        self._references = references

    @functools.cached_property
    def entries(self) -> list[_Person]:
        return [_person(ref) for ref in self._references]

    def first_author_known(self, surname: str) -> bool:
        return any(_first_author_fits(entry, surname) for entry in self.entries)

    def resolve(self, cited: _Cited) -> int | Literal["ambiguous"] | None:
        """The index of the reference ``cited`` points to, ``"ambiguous"`` when several fit,
        None when none does."""
        candidates = [
            entry
            for entry in self.entries
            if _year_fits(entry, cited.year) and _first_author_fits(entry, cited.surname)
        ]
        candidates = _narrowed(candidates, cited)
        if len(candidates) > 1 and cited.letter:
            candidates = _by_letter(candidates, cited)
        if len(candidates) == 1:
            entry = candidates[0]
            return None if cited.letter and _letter_conflicts(entry, cited) else entry.index
        return "ambiguous" if candidates else None


def _person(ref: Reference) -> _Person:
    authors = tuple(ref.authors)
    year = ref.year
    truncated = ref.authors_truncated
    if not authors or year is None:
        parsed = parse_reference(ref.raw)
        authors = authors or parsed.authors
        year = year if year is not None else parsed.year
        truncated = truncated or parsed.authors_truncated
    return _Person(ref.index, authors, truncated, year, ref.raw)


@functools.lru_cache(maxsize=4096)
def _author(surname: str) -> Author:
    return Author(family=surname)


def _first_author_fits(entry: _Person, surname: str) -> bool:
    if entry.authors:
        return same_family(_author(surname), entry.authors[0])
    # The first author's part of the printed entry: "Smith, J.", "J. Smith and ...",
    # "Delrez L. et al., 2022".
    head = _FIRST_AUTHOR_END_RE.split(entry.raw[:_NAME_CHARS], maxsplit=1)[0]
    return surname_in_text(_author(surname), head)


def _year_fits(entry: _Person, year: int) -> bool:
    if entry.year is not None:
        return entry.year == year
    return re.search(rf"\b{year}[a-z]?\b", entry.raw) is not None


def _narrowed(candidates: list[_Person], cited: _Cited) -> list[_Person]:
    """``candidates`` narrowed by the second author, or by "et al." or a lone name, when that
    leaves any."""
    if len(candidates) <= 1:
        return candidates
    second = cited.second
    if second is not None:
        narrowed = [entry for entry in candidates if _second_author_fits(entry, second)]
    elif cited.etal:
        narrowed = [entry for entry in candidates if len(entry.authors) >= 3 or entry.truncated]
    else:
        narrowed = [entry for entry in candidates if len(entry.authors) == 1]
    return narrowed or candidates


def _second_author_fits(entry: _Person, surname: str) -> bool:
    if len(entry.authors) > 1:
        return same_family(_author(surname), entry.authors[1])
    return surname_in_text(_author(surname), entry.raw[: _NAME_CHARS * 2])


def _by_letter(candidates: list[_Person], cited: _Cited) -> list[_Person]:
    """The candidate the year's letter picks: the one printing that letter after the year,
    else the one in that position among the candidates, as styles assign letters in list
    order."""
    marked = [entry for entry in candidates if f"{cited.year}{cited.letter}" in entry.raw]
    if len(marked) == 1:
        return marked
    position = ord(cited.letter or "a") - ord("a")
    ordered = sorted(candidates, key=lambda entry: entry.index)
    return [ordered[position]] if position < len(ordered) else []


def _letter_conflicts(entry: _Person, cited: _Cited) -> bool:
    """Whether the reference prints its year with another letter than the citation does."""
    letters = set(re.findall(rf"\b{cited.year}([a-z])\b", entry.raw))
    return bool(letters) and cited.letter not in letters


# --- The body text --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Body:
    """Running text of the body that cites one reference list, and the page of each line."""

    text: str
    starts: list[int]
    pages: list[int | None]
    part: int

    def page_at(self, offset: int) -> int | None:
        index = bisect.bisect_right(self.starts, offset) - 1
        return self.pages[index] if index >= 0 else None


def _bodies(
    pages: Sequence[str], section: ReferenceSection | None, parts: Sequence[ReferenceSection]
) -> list[_Body]:
    """The body text: before the first reference list (citing it), between lists (citing the
    next), and after the last one (citing it)."""
    read = _read_lines(pages)
    lines, furniture = read.lines, read.furniture
    if section is None:
        return [_join(lines, range(len(lines)), furniture, 0)]
    spans = _list_spans(lines, parts)
    if spans is None:
        # The lists could not be placed line by line: read the pages before the first one.
        before = [i for i, line in enumerate(lines) if (line.page or 0) < section.first_page]
        return [_join(lines, before, furniture, 0)]
    bodies: list[_Body] = []
    start = 0
    for part, (first, last) in enumerate(spans):
        stop = first
        heading = _heading_before(lines, first, furniture)
        if heading is not None and heading >= start:
            stop = heading
        bodies.append(_join(lines, range(start, stop), furniture, part))
        start = last + 1
    bodies.append(_join(lines, range(start, len(lines)), furniture, len(spans) - 1))
    return [body for body in bodies if body.text]


def _list_spans(
    lines: Sequence[Line], parts: Sequence[ReferenceSection]
) -> list[tuple[int, int]] | None:
    """The first and last line index of each reference list, found by walking the lists' lines
    through ``lines`` in order. None when a line cannot be found."""
    spans: list[tuple[int, int]] = []
    pointer = 0
    for part in parts:
        first: int | None = None
        for line in part.lines:
            if not line.text:
                continue
            found = _find_line(lines, pointer, line)
            if found is None:
                return None
            first = found if first is None else first
            pointer = found + 1
        if first is not None:
            spans.append((first, pointer - 1))
    return spans or None


def _find_line(lines: Sequence[Line], start: int, target: Line) -> int | None:
    for index in range(start, len(lines)):
        line = lines[index]
        if line.page != target.page:
            if (line.page or 0) > (target.page or 0):
                return None
            continue
        # A heading that shares its line with the first entry is cut off in the list.
        if line.text == target.text or line.text.endswith(target.text):
            return index
    return None


def _heading_before(lines: Sequence[Line], index: int, furniture: set[int]) -> int | None:
    """Index of the reference heading just above line ``index``, if there is one."""
    position = index - 1
    while position >= 0 and (not lines[position].text or position in furniture):
        position -= 1
    return position if position >= 0 and is_heading(lines[position].text) else None


def _is_heading(text: str) -> bool:
    """Whether a line is a section heading ("2 Related Work", "Introduction"): short, and set
    in title case after a section number, or a common unnumbered heading."""
    if len(text) > 70:
        return False
    if text.casefold().rstrip(".") in _UNNUMBERED_HEADINGS or is_heading(text):
        return True
    if not _HEADING_RE.fullmatch(text):
        return False
    number, *rest = text.split()
    words = [word for word in rest if word[0].isalpha()]
    capitalised = sum(1 for word in words if word[0].isupper())
    if len(number) == 1 and number.isalpha():
        # An appendix letter ("A Proofs"), not a line opening with the article "A".
        return 0 < len(words) <= 5 and capitalised == len(words)
    return 0 < len(words) <= 8 and capitalised * 2 > len(words)


def _join(lines: Sequence[Line], indexes: Iterable[int], skip: set[int], part: int) -> _Body:
    """Running text of ``lines[index]`` for each index not in ``skip``."""
    chunks: list[str] = []
    starts: list[int] = []
    pages: list[int | None] = []
    length = 0

    def append(piece: str) -> None:
        nonlocal length
        chunks.append(piece)
        length += len(piece)

    def paragraph() -> None:
        if chunks and not chunks[-1].endswith("\n\n"):
            append("\n\n")

    for index in indexes:
        if index in skip:
            continue
        text = lines[index].text
        if not text:
            paragraph()
            continue
        heading = _is_heading(text)
        if heading:
            paragraph()
        elif chunks and not chunks[-1].endswith("\n"):
            last = chunks[-1]
            if len(last) > 1 and last.endswith("-") and last[-2].isalpha() and text[0].islower():
                chunks[-1] = last[:-1]  # a word broken across lines
                length -= 1
            else:
                append(" ")
        starts.append(length)
        pages.append(lines[index].page)
        append(text)
        if heading:
            paragraph()
    return _Body("".join(chunks).strip(), starts, pages, part)


# --- Markers --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Cited:
    """One name-year citation: ``Smith and Jones 2020a``."""

    surname: str
    second: str | None
    etal: bool
    year: int
    letter: str | None


@dataclass(frozen=True, slots=True)
class _Cite:
    start: int
    end: int
    indexes: list[int]


@dataclass(slots=True)
class _Found:
    cites: list[_Cite]
    markers: int = 0
    ambiguous: int = 0
    unmatched: int = 0


def _markers(text: str, reference_list: _List, people: _People) -> _Found:
    found = _Found([])
    if reference_list.style == "numeric":
        _numeric(text, reference_list.labels, found)
    elif reference_list.style == "label":
        _alphabetic(text, reference_list.labels, found)
    else:
        _author_year(text, people, found)
    found.cites.sort(key=lambda cite: cite.start)
    return found


def _numeric(text: str, labels: dict[str, int], found: _Found) -> None:
    for match in _NUMERIC_RE.finditer(text):
        numbers = _numbers(match.group(1))
        if numbers is None:
            continue
        indexes: list[int] = []
        for number in numbers:
            index = labels.get(str(number))
            if index is None:
                found.unmatched += 1
            elif index not in indexes:
                indexes.append(index)
        found.markers += len(numbers)
        if indexes:
            found.cites.append(_Cite(match.start(), match.end(), indexes))


def _numbers(content: str) -> list[int] | None:
    """The numbers of a marker such as ``3-5, 8``; None if it cannot be a citation (a zero,
    a backwards or overlong range: an interval such as ``[0, 1]``)."""
    numbers: list[int] = []
    for piece in re.split(r"[,;]", content):
        match = _RANGE_RE.fullmatch(piece.strip())
        if match is None:
            return None
        first = int(match.group(1))
        last = int(match.group(2) or first)
        if first == 0 or last < first or last - first > _MAX_RANGE:
            return None
        numbers.extend(range(first, last + 1))
    return numbers


def _alphabetic(text: str, labels: dict[str, int], found: _Found) -> None:
    for match in _LABELS_RE.finditer(text):
        items = [item.strip() for item in re.split(r"[,;]", match.group(1))]
        known = [labels[item] for item in items if item in labels]
        if not known:
            continue  # bracketed words that are not labels of this list
        found.markers += len(items)
        found.unmatched += len(items) - len(known)
        found.cites.append(_Cite(match.start(), match.end(), list(dict.fromkeys(known))))


def _author_year(text: str, people: _People, found: _Found) -> None:
    """Narrative citations (``Smith et al. (2020)``) first, then parenthetical ones
    (``(Smith et al., 2020; Doe 2019)``) outside them. Capitalised words that are no first
    author of any reference ("Table (2019)", "BERT (2019)") are not taken for citations."""
    taken: list[tuple[int, int]] = []
    for match in _NARRATIVE_RE.finditer(text):
        cited = _cited(match)
        if not _citation_of_known_author(cited, people, found):
            continue
        taken.append((match.start(), match.end()))
        resolved = _resolve_all(cited, people, found)
        if resolved:
            found.cites.append(_Cite(match.start(), match.end(), resolved))
    for match in _GROUP_RE.finditer(text):
        if any(start <= match.start() < end for start, end in taken):
            continue
        content = match.group(1)
        if not _HAS_YEAR_RE.search(content):
            continue
        indexes: list[int] = []
        for item in content.split(";"):
            item_match = _ITEM_RE.search(item.strip())
            if item_match is None:
                continue
            cited = _cited(item_match)
            if not _citation_of_known_author(cited, people, found):
                continue
            for index in _resolve_all(cited, people, found):
                if index not in indexes:
                    indexes.append(index)
        if indexes:
            found.cites.append(_Cite(match.start(), match.end(), indexes))


def _citation_of_known_author(cited: list[_Cited], people: _People, found: _Found) -> bool:
    """Whether ``cited`` names the first author of some reference. A citation that names an
    unknown author with "et al." or a second author is still a citation, of a work missing
    from the list: it is counted as unmatched. A lone unknown name before a year is not taken
    for a citation at all ("Table (2019)", "BERT (2019)")."""
    if not cited:
        return False
    if people.first_author_known(cited[0].surname):
        return True
    if cited[0].etal or cited[0].second is not None:
        found.markers += len(cited)
        found.unmatched += len(cited)
    return False


def _cited(match: re.Match[str]) -> list[_Cited]:
    """The name-year citations of a marker: one per year (``Smith 2019, 2020a, b``)."""
    surname = " ".join(match.group("first").split())
    if surname in _NOT_NAMES:
        return []
    second = match.group("last") or match.group("amp")
    etal = match.group("etal") is not None
    cited: list[_Cited] = []
    year: int | None = None
    for piece in re.split(r"\s*,\s*", match.group("years")):
        year_match = _YEAR_RE.fullmatch(piece)
        if year_match is not None:
            year = int(year_match.group(1))
            letter = year_match.group(2) or None
        elif year is not None and len(piece) == 1:
            letter = piece
        else:
            continue
        cited.append(_Cited(surname, second, etal, year, letter))
    return cited


def _resolve_all(cited: list[_Cited], people: _People, found: _Found) -> list[int]:
    indexes: list[int] = []
    for item in cited:
        found.markers += 1
        resolved = people.resolve(item)
        if resolved == "ambiguous":
            found.ambiguous += 1
        elif resolved is None:
            found.unmatched += 1
        elif resolved not in indexes:
            indexes.append(resolved)
    return indexes


# --- Citations ------------------------------------------------------------------------------------


def _citations(body: _Body, cites: Sequence[_Cite], file: str | None) -> list[Citation]:
    if not cites:
        return []
    spans = split_sentences(body.text)
    starts = [span.start for span in spans]
    citations: list[Citation] = []
    for cite in cites:
        index = bisect.bisect_right(starts, cite.start) - 1
        if index < 0 or cite.start >= spans[index].end:
            continue
        span = spans[index]
        marker = (cite.start - span.start, min(cite.end, span.end) - span.start)
        sentence, marker = excerpt(span.text, marker)
        citations.append(
            Citation(
                sentence=sentence,
                ref_indexes=cite.indexes,
                marker=body.text[cite.start : cite.end],
                marker_span=marker,
                location=Location(file=file, page=body.page_at(cite.start)),
            )
        )
    return citations
