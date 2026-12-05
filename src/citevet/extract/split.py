"""Splitting a reference list into entries, and entries into references.

Numbered lists split at their markers (``[n]``, ``n.``, ``(n)``, ``n)`` or a label such as
``[Vas17]``), which must follow on from the previous number so that a volume or page number
at the start of a wrapped line is not taken for one. Author-year lists split where a line opens
with an author list right after a line that can close an entry, as long as the entry so far
holds a year, and where a line opens with the dash that repeats the previous entry's authors
("———. 1999."); a blank line or, in pasted text, the indentation also separates entries.
Astronomy styles end an entry with its volume and page and no full stop, or with no mark at
all, and print the year straight after the authors ("Bate M. R., Burkert A., 1997, MNRAS,
288, 1060"); there an entry also opens with surnames and initials before the year.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from citevet.extract.sections import (
    Line,
    Marker,
    MarkerKind,
    ReferenceSection,
    ends_entry,
    ends_with_connector,
    entry_complete,
    marker_kind,
    parse_marker,
    starts_author_entry,
    starts_with_authors_and_year,
    starts_with_repeated_authors,
    starts_with_surname_and_initials,
)
from citevet.ids import (
    arxiv_id_from_doi,
    find_arxiv_id,
    find_doi,
    find_isbn,
    normalize_arxiv_id,
)
from citevet.models import Location, Reference

LONG_ENTRY_CHARS = 1500
"""Entries longer than this are reported: the list has probably run into the text after it."""
LONG_ENTRY_FACTOR = 3.0
"""Entries this many times longer than the median entry of their list are reported too: one has
probably swallowed the next."""
LONG_ENTRY_MIN_CHARS = 500
"""Entries shorter than this are never reported, however short the others: styles that leave
out titles print most entries in a line and a long author list in several."""
_MIN_ENTRIES_FOR_MEDIAN = 5


@dataclass(frozen=True, slots=True)
class RawEntry:
    """The printed text of one reference, its lines joined and its marker removed."""

    text: str
    page: int | None
    """1-based page on which the entry starts, for PDFs."""
    marker: str | None = None
    """The entry's number or label in a numbered list: ``"12"`` for ``[12]``."""
    line: int | None = None
    """1-based first line, for pasted text."""
    end_line: int | None = None
    """1-based last line, for pasted text."""


def split_entries(section: ReferenceSection) -> list[RawEntry]:
    """The entries of a reference list.

    A section that holds several lists (its :attr:`~ReferenceSection.parts`) is split list by
    list, each in its own style; an entry printed word for word in an earlier list is left out
    of the later ones, while repeats within one list are kept.
    """
    if not section.parts:
        return _split_list(section)
    entries: list[RawEntry] = []
    seen: set[str] = set()
    for part in section.parts:
        found = _split_list(part)
        entries += [entry for entry in found if entry.text not in seen]
        seen.update(entry.text for entry in found)
    return entries


def _split_list(section: ReferenceSection) -> list[RawEntry]:
    lines = list(section.lines)
    if section.style == "numbered":
        kind = marker_kind(lines) or _first_marker_kind(lines)
        if kind is not None:
            return split_numbered(lines, kind)
    return split_author_year(lines)


def _first_marker_kind(lines: Sequence[Line]) -> MarkerKind | None:
    """The marker kind of the first line, for a list that does not start at 1."""
    for line in lines:
        if line.text.strip():
            marker = parse_marker(line.text)
            return marker.kind if marker is not None else None
    return None


_RECENT_CHARS = LONG_ENTRY_CHARS // 2
"""Characters of an entry so far that :attr:`_Joiner.recent` holds at least."""
_END_CHARS = 300
"""Characters at the end of an entry so far that decide whether it can end there: more than a
year, page range or identifier takes."""


@dataclass(slots=True)
class _Draft:
    first: Line
    marker: str | None
    parts: list[str] = field(default_factory=list)
    last_line: int | None = None
    joined: _Joiner = field(default_factory=lambda: _Joiner(keep=_RECENT_CHARS))

    def __post_init__(self) -> None:
        for part in self.parts:
            self.joined.add_line(part)

    def add(self, line: Line) -> None:
        self.parts.append(line.text)
        self.last_line = line.line
        self.joined.add_line(line.text)

    def finish(self) -> RawEntry | None:
        text = self.joined.text()
        if not any(ch.isalpha() for ch in text):
            return None
        end = self.last_line if self.last_line is not None else self.first.line
        return RawEntry(text, self.first.page, self.marker, self.first.line, end)


def split_numbered(lines: Sequence[Line], kind: MarkerKind) -> list[RawEntry]:
    """Entries of a list whose entries start with markers of ``kind``.

    Lines before the first marker belong to no entry and are dropped.
    """
    drafts: list[_Draft] = []
    expected: int | None = None
    for line in lines:
        marker = parse_marker(line.text)
        if marker is not None and marker.kind == kind and follows_on(marker, expected):
            drafts.append(_Draft(line, marker.label, [marker.rest], line.line))
            if marker.number is not None:
                expected = marker.number + 1
        elif drafts and line.text.strip():
            drafts[-1].add(line)
    return _finished(drafts)


def follows_on(marker: Marker, expected: int | None) -> bool:
    """Whether a marker can be the next one: equal to the expected number, or a little past it
    when entries are missing."""
    if marker.number is None or expected is None:
        return True
    return expected <= marker.number <= expected + 3


def split_author_year(lines: Sequence[Line]) -> list[RawEntry]:
    """Entries of a list without markers, such as APA, Chicago or natbib author-year lists."""
    drafts: list[_Draft] = []
    after_blank = False
    layout = _indent_layout(lines)
    for line in lines:
        if not line.text.strip():
            after_blank = True
            continue
        if not drafts or after_blank or _opens_entry(line.text, drafts[-1], layout):
            drafts.append(_Draft(line, None, [line.text], line.line))
        else:
            drafts[-1].add(line)
        after_blank = False
    return _finished(drafts)


def _opens_entry(text: str, current: _Draft, layout: tuple[str, int] | None) -> bool:
    """Whether ``text`` opens a new entry after the entry so far, ``current``.

    By its indentation, when the list has a layout. Otherwise with the dash that repeats the
    previous entry's authors; or, once the entry so far is complete (see
    :func:`~citevet.extract.sections.entry_complete`), with an author list after a line that can
    close an entry. Astronomy styles end some entries without a full stop, volume or page
    ("Ph.D. Thesis, University of Washington"), so an entry also opens with surnames and initials
    followed by the year, or with a surname and initials after a line that does not end with a
    comma or a word such as "and", "in" or "eds".
    """
    if layout is not None:
        mode, base = layout
        indent = _indent(text)
        return indent <= base if mode == "hanging" else indent > base
    if starts_with_repeated_authors(text):
        return True
    so_far = current.joined.recent
    end = so_far[-_END_CHARS:]
    opens = (
        starts_with_authors_and_year(text)
        or (starts_author_entry(text) and ends_entry(end))
        or (starts_with_surname_and_initials(text) and not ends_with_connector(end))
    )
    return opens and entry_complete(so_far)


def _indent(text: str) -> int:
    expanded = text.expandtabs(4)
    return len(expanded) - len(expanded.lstrip())


def _indent_layout(lines: Sequence[Line]) -> tuple[str, int] | None:
    """How indentation separates entries, if it does.

    ``("hanging", base)``: an entry's first line sits at ``base`` and the rest are indented.
    ``("first_line", base)``: the first line is indented and the rest sit at ``base``.
    Text read from a PDF carries no indentation, so this applies to pasted lists only.
    """
    indents = [_indent(line.text) for line in lines if line.text.strip()]
    if len(indents) < 2:
        return None
    base = min(indents)
    deeper = sum(1 for indent in indents if indent >= base + 2)
    if not deeper or deeper == len(indents):
        return None
    if indents[0] == base:
        return ("hanging", base)
    return ("first_line", base)


def _finished(drafts: Iterable[_Draft]) -> list[RawEntry]:
    return [entry for draft in drafts if (entry := draft.finish()) is not None]


# --- Joining lines -------------------------------------------------------------------------------

_IDENTIFIER_RE = re.compile(r"https?://|www\.|doi:|doi\.org/|10\.\d{4,9}/|arxiv[:.]", re.I)
_BREAK_CHARS = frozenset("/.-_~=?&#%+:")
# Words that follow a link without continuing it.
_AFTER_LINK = frozenset(
    {"accessed", "retrieved", "last", "visited", "available", "online", "url", "in", "and"}
)


def join_lines(lines: Iterable[str]) -> str:
    """One string from the lines of an entry.

    A word hyphenated across lines is rejoined ("Trans-" + "formers"); a hyphen that belongs
    to the word is kept ("COVID-" + "19", "state-of-the-" + "art"), as is a page range
    ("1914-" + "1925"); a link or DOI broken after one of its separators is joined without a
    space ("10.1109/CVPR." + "2016.90").

    The time taken grows in proportion to the length of the text.
    """
    joiner = _Joiner()
    for raw in lines:
        joiner.add_line(raw)
    return joiner.text()


_JOINT_SPAN = 16
"""Characters before a joint in which a link or DOI prefix that runs across it can start."""


class _Joiner:
    """Joins the lines of an entry one by one, keeping only what decides each joint: the last
    two characters of the text and, of its last word, the length, whether it holds a link or
    DOI prefix, and whether a hyphen comes before its last character.

    With ``keep``, :attr:`recent` holds the text joined so far: all of it up to twice ``keep``
    characters, at least the last ``keep`` beyond that.
    """

    __slots__ = ("chunks", "keep", "recent", "tail", "word_hyphen", "word_length", "word_link")

    def __init__(self, keep: int = 0) -> None:
        self.chunks: list[str] = []
        self.keep = keep
        self.recent = ""
        self.tail = ""
        self.word_length = 0
        self.word_link = False
        self.word_hyphen = False

    def text(self) -> str:
        return "".join(self.chunks)

    def add_line(self, raw: str) -> None:
        piece = " ".join(raw.split())
        if piece:
            self.add(piece)

    def add(self, piece: str) -> None:
        """Add a non-empty line, its spaces already normalised."""
        joint = self._joint(piece) if self.chunks else 1
        if joint < 0:
            # The hyphen of a word broken across lines.
            self.chunks[-1] = self.chunks[-1][:-1]
            self.tail = self.tail[:-1]
            self.recent = self.recent[:-1]
            self.word_length -= 1
        elif joint > 0 and self.chunks:
            self.chunks.append(" ")
            self.tail += " "
            self.recent += " " if self.keep else ""
        self.chunks.append(piece)
        if self.keep:
            self.recent += piece
            if len(self.recent) > 2 * self.keep:
                self.recent = self.recent[-self.keep :]
        if joint > 0 or " " in piece:
            word = piece.rsplit(" ", 1)[-1]
            self.word_length = len(word)
            self.word_link = _IDENTIFIER_RE.search(word) is not None
            self.word_hyphen = "-" in word[:-1]
        else:
            # The last word goes on: ``before`` is its end so far.
            before = self.tail[-min(self.word_length, _JOINT_SPAN) :]
            self.word_link = self.word_link or _IDENTIFIER_RE.search(before + piece) is not None
            self.word_hyphen = self.word_hyphen or before.endswith("-") or "-" in piece[:-1]
            self.word_length += len(piece)
        self.tail = (self.tail + piece)[-_JOINT_SPAN:]

    def _joint(self, right: str) -> int:
        """How ``right`` joins the text: ``-1`` in place of its final hyphen, ``0`` directly,
        ``1`` after a space."""
        end = self.tail[-1]
        if end in _BREAK_CHARS and self.word_link and _continues_link(self.tail, right):
            return 0
        long_word = self.word_length > 1
        if end in "-–—" and long_word and self.tail[-2].isdigit() and right[0].isdigit():
            return 0  # a page range: "1914-" + "1925"
        if end == "-" and long_word and self.tail[-2].isalpha():
            return -1 if right[0].islower() and not self.word_hyphen else 0
        return 1


def _continues_link(last: str, right: str) -> bool:
    first = right.split(" ", 1)[0]
    if first.strip(".,;:()[]").casefold() in _AFTER_LINK:
        return False
    if last.endswith("."):
        # After a full stop a capitalised word starts a sentence; "2016.90" or "CVPR" goes on.
        return first[0].isdigit() or first[0].islower() or not any(ch.islower() for ch in first)
    return True


# --- References -----------------------------------------------------------------------------------

_ISBN_MENTION_RE = re.compile(r"\bISBN", re.IGNORECASE)
# Physics styles print arXiv ids in brackets without naming arXiv: "[1807.06209]",
# "[hep-ph/0404175]".
_BRACKETED_ARXIV_RE = re.compile(
    r"\[((?:\d{4}\.\d{4,5}|[a-z]+(?:-[a-z]+)*(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?)\]"
)


def make_reference(entry: RawEntry, index: int, *, file: str | None = None) -> Reference:
    """A :class:`Reference` for the ``index``-th (0-based) entry, with the identifiers its text
    contains. An ISBN is read only where the text says "ISBN", as other ten-digit numbers can
    pass the ISBN checksum by chance."""
    raw = entry.text
    doi = find_doi(raw)
    arxiv_id = find_arxiv_id(raw) or (arxiv_id_from_doi(doi) if doi else None)
    if arxiv_id is None and (bracketed := _BRACKETED_ARXIV_RE.search(raw)):
        arxiv_id = normalize_arxiv_id(bracketed.group(1))
    isbn = find_isbn(raw) if _ISBN_MENTION_RE.search(raw) else None
    location = Location(
        file=Path(file).name if file else None,
        line=entry.line,
        end_line=entry.end_line,
        page=entry.page,
    )
    return Reference(
        id=f"ref-{index + 1}",
        index=index,
        raw=raw,
        doi=doi,
        arxiv_id=arxiv_id,
        isbn=isbn,
        location=location,
    )


def to_references(entries: Sequence[RawEntry], *, file: str | None = None) -> list[Reference]:
    """References for ``entries``, numbered ``ref-1``, ``ref-2``... in order."""
    return [make_reference(entry, index, file=file) for index, entry in enumerate(entries)]


def long_entry_warnings(references: Sequence[Reference]) -> list[str]:
    """Warnings for entries so long that the list has probably run into the text after it, and
    for entries so much longer than the others (see :data:`LONG_ENTRY_FACTOR`) that they
    probably hold the next entry too."""
    lengths = [len(ref.raw) for ref in references]
    median = statistics.median(lengths) if len(lengths) >= _MIN_ENTRIES_FOR_MEDIAN else None
    warnings: list[str] = []
    for ref, length in zip(references, lengths, strict=True):
        if length > LONG_ENTRY_CHARS:
            warnings.append(
                f"{ref.id} is {length:,} characters long; the reference list may run into the "
                "text that follows it."
            )
        elif median and length >= LONG_ENTRY_MIN_CHARS and length > LONG_ENTRY_FACTOR * median:
            warnings.append(
                f"{ref.id} is {length:,} characters long, {length / median:.0f} times the "
                "median entry; it may hold more than one reference."
            )
    return warnings
