"""Reading references from a pasted list.

:func:`split_text` accepts the forms people paste: numbered items (``[1]``, ``1.``, ``(1)``,
``1)``), bulleted items, paragraphs separated by blank lines, one reference per line, or a
list copied from a PDF with entries wrapped over several lines, which is split at the
indentation or where an author list begins (see :func:`citevet.extract.split.split_author_year`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from citevet.extract.pdf import clean_text
from citevet.extract.sections import (
    Line,
    MarkerKind,
    ends_entry,
    has_year,
    is_heading,
    parse_marker,
    starts_author_entry,
)
from citevet.extract.split import (
    RawEntry,
    follows_on,
    join_lines,
    long_entry_warnings,
    split_author_year,
    split_numbered,
    to_references,
)
from citevet.ids import find_arxiv_id, find_doi
from citevet.models import Reference

_LINE_BREAK_RE = re.compile(r"\r\n|[\r\v\f\x85  ]")
_BULLET_RE = re.compile(r"\s*[•◦▪‣·*\-–—]\s+(.*)")
_MIN_WHOLE_CHARS = 25


def split_text(text: str) -> list[str]:
    """The references in a pasted list, one string each, with markers and bullets removed."""
    return [entry.text for entry in split_text_entries(text)]


def split_text_entries(text: str) -> list[RawEntry]:
    """Like :func:`split_text`, keeping the 1-based lines each reference spans."""
    lines = _without_heading(_read_lines(text))
    content = [line for line in lines if line.text.strip()]
    if not content:
        return []
    kind = _marker_kind(content)
    if kind is not None:
        return split_numbered(lines, kind)
    if _BULLET_RE.fullmatch(content[0].text) and len(content) > 1:
        return _split_bullets(lines)
    paragraphs = _paragraphs(lines)
    if len(paragraphs) > 1:
        return [entry for paragraph in paragraphs for entry in _split_paragraph(paragraph)]
    block = paragraphs[0]
    if len(block) > 1 and all(_standalone(line.text) for line in block):
        return [_entry([line]) for line in block]
    return split_author_year(block)


def references_from_text(
    text: str, *, file: str | None = None
) -> tuple[list[Reference], list[str]]:
    """The references in a pasted list, and warnings about reading them.

    ``file`` names the source (only its file name is kept) in each reference's location.
    """
    name = Path(file).name if file else None
    references = to_references(split_text_entries(text), file=name)
    warnings = [] if references else [f"No references found in {name or 'the text'}."]
    return references, warnings + long_entry_warnings(references)


def _read_lines(text: str) -> list[Line]:
    """Cleaned lines that keep their indentation, which can tell entries apart."""
    lines: list[Line] = []
    for number, raw in enumerate(_LINE_BREAK_RE.sub("\n", text).split("\n"), start=1):
        expanded = raw.expandtabs(4)
        body = clean_text(expanded)
        indent = len(expanded) - len(expanded.lstrip()) if body else 0
        lines.append(Line(" " * indent + body, line=number))
    return lines


def _without_heading(lines: list[Line]) -> list[Line]:
    for position, line in enumerate(lines):
        if line.text.strip():
            return lines[position + 1 :] if is_heading(line.text) else lines
    return lines


def _marker_kind(content: Sequence[Line]) -> MarkerKind | None:
    """The kind of marker the list is numbered with: the first line must carry one, and most
    markers of that kind must follow on from the one before (a wrapped line may start with a
    number of its own)."""
    first = parse_marker(content[0].text)
    if first is None:
        return None
    markers = [
        marker
        for line in content
        if (marker := parse_marker(line.text)) is not None and marker.kind == first.kind
    ]
    in_sequence = 0
    expected: int | None = None
    for marker in markers:
        if follows_on(marker, expected):
            in_sequence += 1
            expected = marker.number + 1 if marker.number is not None else None
    return first.kind if in_sequence >= 2 and in_sequence >= 0.6 * len(markers) else None


def _split_bullets(lines: Sequence[Line]) -> list[RawEntry]:
    groups: list[list[Line]] = []
    for line in lines:
        match = _BULLET_RE.fullmatch(line.text)
        if match:
            groups.append([Line(match.group(1), line=line.line)])
        elif line.text.strip() and groups:
            groups[-1].append(line)
    return [_entry(group) for group in groups]


def _paragraphs(lines: Sequence[Line]) -> list[list[Line]]:
    paragraphs: list[list[Line]] = [[]]
    for line in lines:
        if line.text.strip():
            paragraphs[-1].append(line)
        elif paragraphs[-1]:
            paragraphs.append([])
    return [paragraph for paragraph in paragraphs if paragraph]


def _split_paragraph(lines: Sequence[Line]) -> list[RawEntry]:
    """A paragraph is one reference, unless each of its lines is a reference of its own."""
    if len(lines) > 1 and all(_standalone(line.text) for line in lines):
        return [_entry([line]) for line in lines]
    return [_entry(lines)]


def _standalone(text: str) -> bool:
    """Whether a line looks like a whole reference: long enough with a year or an identifier,
    or opening with authors and closing like an entry."""
    stripped = text.strip()
    if starts_author_entry(stripped) and ends_entry(stripped):
        return True
    if len(stripped) < _MIN_WHOLE_CHARS or len(stripped.split()) < 4:
        return False
    return has_year(stripped) or bool(find_doi(stripped) or find_arxiv_id(stripped))


def _entry(lines: Sequence[Line]) -> RawEntry:
    text = join_lines(line.text for line in lines)
    return RawEntry(text, None, None, lines[0].line, lines[-1].line)
