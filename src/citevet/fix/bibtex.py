"""Editing the fields of one BibTeX entry in place.

:func:`rewrite_entry` changes field values inside an entry's source text and leaves every
other character alone, so the layout people chose for their file survives the edit:
indentation, aligned ``=`` signs, braces or quotes, a comma after the last field or none,
CRLF line endings, and values wrapped over several lines (a new value is wrapped the same way).
A field the entry lacks is added before the closing brace in the entry's own style.

Values given to :func:`rewrite_entry` are BibTeX text: :func:`format_authors` and
:func:`latex_escape` turn plain Unicode into it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from citevet.extract.latex import matching_brace
from citevet.match.authors import is_truncation_marker
from citevet.models import Author
from citevet.text import collapse_ws

__all__ = [
    "EntryLayout",
    "FieldSpan",
    "Initials",
    "PartKind",
    "ValuePart",
    "cited_initials",
    "format_authors",
    "format_name",
    "latex_escape",
    "parse_entry",
    "rewrite_entry",
    "splice",
    "split_lines",
]

_HEAD_RE = re.compile(r"@\s*(?P<type>[A-Za-z][\w-]*)\s*(?P<open>[{(])")
_WORD_RE = re.compile(r"[^\s\"#%'(),={}]+")
_FIELD_RE = re.compile(r"(?P<name>[^\s\"#%'(),={}]+)\s*=")
_KEY_RES = {"}": re.compile(r"[^,\s}]*"), ")": re.compile(r"[^,\s)]*")}
_NUMBER_RE = re.compile(r"[0-9]+")
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")
_INDENT_RE = re.compile(r"[ \t]*")
_AND_RE = re.compile(r"^and$", re.IGNORECASE)

_LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
# Fields holding name lists, whose wrapped values break between names rather than words.
_NAME_FIELDS = frozenset({"author", "editor"})
# A wrapped value never gets narrower than this, however far right its first line starts.
_MIN_WRAP_WIDTH = 30


class PartKind(StrEnum):
    """What one piece of a field value is."""

    BRACED = "braced"
    """``{...}``"""
    QUOTED = "quoted"
    """``"..."``"""
    NUMBER = "number"
    """A bare number such as ``2015``."""
    MACRO = "macro"
    """The name of an ``@string`` or a month macro such as ``jan``."""


@dataclass(frozen=True, slots=True)
class ValuePart:
    """One piece of a value; pieces are joined with ``#`` in the source."""

    kind: PartKind
    text: str
    """As written, delimiters included."""


@dataclass(frozen=True, slots=True)
class FieldSpan:
    """Where one ``name = value`` assignment sits in an entry's text (0-based indices)."""

    name: str
    """As written, in its original case."""
    start: int
    """The first character of the name."""
    equals: int
    """The ``=`` sign."""
    value_start: int
    value_end: int
    """Just past the value's last character."""
    parts: tuple[ValuePart, ...]
    comma: int | None
    """The comma after the value, when there is one."""

    @property
    def macros(self) -> tuple[str, ...]:
        """Names of the ``@string`` (or month) macros the value refers to."""
        return tuple(part.text for part in self.parts if part.kind is PartKind.MACRO)

    @property
    def literal(self) -> str | None:
        """The value without its delimiters when it is a single braced, quoted or numeric
        piece; ``None`` for macros and ``#`` concatenations."""
        if len(self.parts) != 1:
            return None
        part = self.parts[0]
        if part.kind is PartKind.NUMBER:
            return part.text
        if part.kind in (PartKind.BRACED, PartKind.QUOTED):
            return part.text[1:-1]
        return None


@dataclass(frozen=True, slots=True)
class EntryLayout:
    """The structure of one entry: its type, key and fields, with positions in its text."""

    entry_type: str
    key: str
    key_end: int
    """Just past the key (the position after the opening brace when there is no key)."""
    key_comma: int | None
    """The comma after the key, when there is one."""
    close: int
    """The closing ``}`` (or ``)``) of the entry."""
    fields: tuple[FieldSpan, ...]

    def field(self, name: str) -> FieldSpan | None:
        """The first assignment of ``name`` (compared in lower case), if any."""
        wanted = name.lower()
        return next((span for span in self.fields if span.name.lower() == wanted), None)


@dataclass(frozen=True, slots=True)
class Initials:
    """How a bibliography writes given names as initials: ``A. J.``, ``A.J.``, ``A J`` or
    ``AJ``."""

    dots: bool = True
    spaces: bool = True


@dataclass(frozen=True, slots=True)
class _Style:
    """How an entry lays out its fields, read from the fields it already has."""

    newline: str
    indent: str | None
    """Leading whitespace of field lines; ``None`` when fields share lines (a one-line entry)."""
    equals_column: int | None
    """The column of aligned ``=`` signs, when the entry aligns them."""
    before_equals: str
    after_equals: str
    delimiter: str
    """``{`` or ``"``."""
    name_case: str
    """``lower``, ``upper`` or ``title``."""
    trailing_comma: bool


# --- reading an entry ----------------------------------------------------------------------------


def parse_entry(raw: str) -> EntryLayout | None:
    """The layout of the entry that starts at ``raw[0]`` (an ``@``), or ``None`` when it is not
    well formed: no head, a value whose brace or quote is never closed, stray text between
    fields, or no closing brace.

    Text after the closing brace is ignored. ``%`` starts a comment that runs to the end of the
    line when it stands between fields, as CiteVet's reader treats it; inside a value it is text.
    A field written without the comma that should follow it is accepted, like a reader would.
    """
    head = _HEAD_RE.match(raw)
    if head is None:
        return None
    closer = "}" if head.group("open") == "{" else ")"
    key_start = _skip_space(raw, head.end())
    if _FIELD_RE.match(raw, key_start):
        key, key_end, key_comma, position = "", head.end(), None, head.end()
    else:
        key_match = _KEY_RES[closer].match(raw, key_start)
        key_end = key_match.end() if key_match else key_start
        key = raw[key_start:key_end]
        position = _skip_space(raw, key_end)
        key_comma = position if raw.startswith(",", position) else None
        if key_comma is None and not raw.startswith(closer, position):
            return None
        if key_comma is not None:
            position += 1
    fields: list[FieldSpan] = []
    while True:
        position = _skip_gap(raw, position)
        if position >= len(raw):
            return None
        if raw[position] == closer:
            break
        span = _read_field(raw, position)
        if span is None:
            return None
        fields.append(span)
        position = span.value_end
    return EntryLayout(
        entry_type=head.group("type"),
        key=key,
        key_end=key_end,
        key_comma=key_comma,
        close=position,
        fields=tuple(fields),
    )


def _read_field(raw: str, position: int) -> FieldSpan | None:
    assignment = _FIELD_RE.match(raw, position)
    if assignment is None:
        return None
    value_start = _skip_space(raw, assignment.end())
    scanned = _read_value(raw, value_start)
    if scanned is None:
        return None
    parts, value_end = scanned
    return FieldSpan(
        name=assignment.group("name"),
        start=position,
        equals=assignment.end() - 1,
        value_start=value_start,
        value_end=value_end,
        parts=parts,
        comma=_comma_after(raw, value_end),
    )


def _read_value(raw: str, position: int) -> tuple[tuple[ValuePart, ...], int] | None:
    """The pieces of the value at ``position`` and where it ends, ``#`` joins included."""
    parts: list[ValuePart] = []
    while True:
        position = _skip_space(raw, position)
        if position >= len(raw):
            return None
        char = raw[position]
        if char == "{":
            close = matching_brace(raw, position)
            kind = PartKind.BRACED
        elif char == '"':
            close = _closing_quote(raw, position)
            kind = PartKind.QUOTED
        else:
            word = _WORD_RE.match(raw, position)
            if word is None:
                return None
            close = word.end() - 1
            kind = PartKind.NUMBER if _NUMBER_RE.fullmatch(word.group()) else PartKind.MACRO
        if close < 0:
            return None
        parts.append(ValuePart(kind, raw[position : close + 1]))
        position = close + 1
        following = _skip_space(raw, position)
        if following < len(raw) and raw[following] == "#":
            position = following + 1
            continue
        return tuple(parts), position


def _closing_quote(raw: str, start: int) -> int:
    """Index of the ``"`` closing the one at ``start``; quotes inside braces do not count."""
    depth = 0
    index = start + 1
    while index < len(raw):
        char = raw[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return -1
        elif char == '"' and depth == 0:
            return index
        index += 1
    return -1


def _skip_space(raw: str, position: int) -> int:
    while position < len(raw) and raw[position].isspace():
        position += 1
    return position


def _skip_gap(raw: str, position: int) -> int:
    """Past the whitespace, commas and ``%`` comments at ``position``."""
    while position < len(raw):
        char = raw[position]
        if char.isspace() or char == ",":
            position += 1
        elif char == "%":
            position = _line_end(raw, position)
        else:
            break
    return position


def _comma_after(raw: str, position: int) -> int | None:
    """The first comma in the gap after a value, or ``None`` when the gap has none."""
    while position < len(raw):
        char = raw[position]
        if char == ",":
            return position
        if char == "%":
            position = _line_end(raw, position)
        elif char.isspace():
            position += 1
        else:
            return None
    return None


def _line_end(text: str, position: int) -> int:
    """The index of the line break at or after ``position``, or the end of ``text``."""
    match = _NEWLINE_RE.search(text, position)
    return match.start() if match else len(text)


def _line_start(text: str, position: int) -> int:
    return max(text.rfind("\n", 0, position), text.rfind("\r", 0, position)) + 1


def split_lines(text: str) -> list[str]:
    """``text`` cut into lines that keep their line breaks (``\\r\\n``, ``\\r`` or ``\\n``).

    Unlike :meth:`str.splitlines`, form feeds and Unicode line separators stay inside their
    line: BibTeX readers and diff tools do not treat them as line breaks either.
    """
    return _LINE_RE.findall(text)


# --- the entry's own style -----------------------------------------------------------------------


def _style(raw: str, layout: EntryLayout) -> _Style:
    newline_match = _NEWLINE_RE.search(raw)
    newline = newline_match.group() if newline_match else "\n"
    own_line = [span for span in layout.fields if _starts_line(raw, span.start)]
    last = layout.fields[-1] if layout.fields else None
    indent: str | None = None
    if last is not None and _starts_line(raw, last.start):
        indent = _most_common([raw[_line_start(raw, s.start) : s.start] for s in own_line], "")
    before = _most_common([_space_before_equals(raw, span) for span in layout.fields], " ")
    after = _most_common([raw[span.equals + 1 : span.value_start] for span in layout.fields], " ")
    return _Style(
        newline=newline,
        indent=indent,
        equals_column=_aligned_column(raw, own_line),
        before_equals=before if "\n" not in before and "\r" not in before else " ",
        after_equals=after if "\n" not in after and "\r" not in after else " ",
        delimiter=_delimiter(layout.fields),
        name_case=_name_case([span.name for span in layout.fields]),
        trailing_comma=last is not None and last.comma is not None,
    )


def _space_before_equals(raw: str, span: FieldSpan) -> str:
    """The whitespace between a field's name and its ``=`` sign."""
    return raw[span.start + len(span.name) : span.equals]


def _starts_line(raw: str, position: int) -> bool:
    line_start = _line_start(raw, position)
    return line_start > 0 and not raw[line_start:position].strip()


def _most_common(values: Sequence[str], default: str) -> str:
    return Counter(values).most_common(1)[0][0] if values else default


def _aligned_column(raw: str, own_line: Sequence[FieldSpan]) -> int | None:
    """The column most ``=`` signs share, when names of different lengths line up at it."""
    columns = [(span.equals - _line_start(raw, span.start), len(span.name)) for span in own_line]
    if len(columns) < 2:
        return None
    column, count = Counter(col for col, _ in columns).most_common(1)[0]
    lengths = {length for col, length in columns if col == column}
    return column if len(lengths) >= 2 and count * 2 > len(columns) else None


def _delimiter(fields: Sequence[FieldSpan]) -> str:
    kinds = Counter(span.parts[0].kind for span in fields if len(span.parts) == 1)
    return '"' if kinds[PartKind.QUOTED] > kinds[PartKind.BRACED] else "{"


def _name_case(names: Sequence[str]) -> str:
    lettered = [name for name in names if any(char.isalpha() for char in name)]
    if lettered and all(name.isupper() for name in lettered):
        return "upper"
    if lettered and all(name[:1].isupper() and name[1:] == name[1:].lower() for name in lettered):
        return "title"
    return "lower"


def _cased(name: str, case: str) -> str:
    if case == "upper":
        return name.upper()
    if case == "title":
        return name[:1].upper() + name[1:].lower()
    return name.lower()


# --- writing an entry ----------------------------------------------------------------------------


def rewrite_entry(raw: str, changes: Mapping[str, str]) -> str:
    """``raw`` (one entry, ``@`` to closing brace) with the fields in ``changes`` set.

    ``changes`` maps lower-case field names to values written as BibTeX text, without
    delimiters (see :func:`latex_escape` and :func:`format_authors`). The first assignment of
    each field gets the new value; fields the entry lacks are added before the closing brace,
    in the order given. A replaced value keeps its delimiters (a bare number stays bare when
    the new value is a number too); a value that referred to ``@string`` macros becomes a
    literal. Raises :class:`ValueError` when ``raw`` is not a well-formed entry, or when a
    value's braces are unbalanced, which would end the entry early.
    """
    if not changes:
        return raw
    layout = parse_entry(raw)
    if layout is None:
        raise ValueError("not a well-formed BibTeX entry")
    for name, value in changes.items():
        if matching_brace(f"{{{value}}}", 0) != len(value) + 1:
            raise ValueError(f"the new value of {name} has unbalanced braces")
    style = _style(raw, layout)
    edits: list[tuple[int, int, str]] = []
    missing: list[tuple[str, str]] = []
    for name, value in changes.items():
        span = layout.field(name)
        if span is None:
            missing.append((name, value))
        else:
            edits.append((span.value_start, span.value_end, _replacement(raw, span, value, style)))
    if missing:
        edits.extend(_additions(raw, layout, style, missing))
    return splice(raw, edits)


def splice(text: str, edits: Sequence[tuple[int, int, str]]) -> str:
    """``text`` with each ``(start, end, replacement)`` applied; edits must not overlap."""
    pieces: list[str] = []
    position = 0
    for start, end, replacement in sorted(edits, key=lambda edit: (edit[0], edit[1])):
        if start < position:
            raise ValueError("overlapping edits")
        pieces.append(text[position:start])
        pieces.append(replacement)
        position = end
    pieces.append(text[position:])
    return "".join(pieces)


def _replacement(raw: str, span: FieldSpan, value: str, style: _Style) -> str:
    kinds = [part.kind for part in span.parts]
    if kinds == [PartKind.NUMBER] and _NUMBER_RE.fullmatch(value):
        return value
    if kinds in ([PartKind.BRACED], [PartKind.QUOTED]):
        delimiter = "{" if kinds == [PartKind.BRACED] else '"'
    else:
        delimiter = style.delimiter
    content = _quote_safe(value) if delimiter == '"' else value
    lines, indent = _wrap(raw, span, content)
    closing = "}" if delimiter == "{" else '"'
    return delimiter + (style.newline + indent).join(lines) + closing


def _additions(
    raw: str, layout: EntryLayout, style: _Style, missing: Sequence[tuple[str, str]]
) -> list[tuple[int, int, str]]:
    """Insertions that add the ``missing`` fields after the entry's last field."""
    assignments = [_assignment(name, value, style) for name, value in missing]
    last = layout.fields[-1] if layout.fields else None
    if last is None:
        if layout.key_comma is not None:
            return [(layout.key_comma + 1, layout.key_comma + 1, " " + ", ".join(assignments))]
        return [(layout.key_end, layout.key_end, ", " + ", ".join(assignments))]
    if style.indent is None:
        if last.comma is not None:
            text = "".join(f" {assignment}," for assignment in assignments)
            return [(last.comma + 1, last.comma + 1, text)]
        return [(last.value_end, last.value_end, "".join(f", {a}" for a in assignments))]
    lines = [f"{style.newline}{style.indent}{assignment}" for assignment in assignments]
    if last.comma is not None:
        block = "".join(f"{line}," for line in lines)
        anchor = last.comma + 1
    else:
        block = ",".join(lines)
        anchor = last.value_end
    comma = "" if last.comma is not None else ","
    line_end = _line_end(raw, anchor)
    if layout.close < line_end or line_end == last.value_end:
        # The new fields go right after the last value: before a closing brace on the same
        # line, or before the line break that ends the value.
        return [(anchor, anchor, comma + block)]
    # Text after the value on its line (a comment, spaces) stays on that line.
    edits = [(line_end, line_end, block)]
    if comma:
        edits.append((last.value_end, last.value_end, comma))
    return edits


def _assignment(name: str, value: str, style: _Style) -> str:
    """``name = {value}`` laid out like the entry's other fields."""
    written = _cased(name, style.name_case)
    if style.equals_column is not None and style.indent is not None:
        padding = style.equals_column - len(style.indent) - len(written)
        before = " " * padding if padding >= 1 else " "
    else:
        before = style.before_equals
    delimited = f'"{_quote_safe(value)}"' if style.delimiter == '"' else f"{{{value}}}"
    return f"{written}{before}={style.after_equals}{delimited}"


def _quote_safe(value: str) -> str:
    """``value`` made safe inside ``"..."``: a double quote outside braces would end it."""
    pieces: list[str] = []
    depth = 0
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            pieces.append(value[index : index + 2])
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        pieces.append('{"}' if char == '"' and depth == 0 else char)
        index += 1
    return "".join(pieces)


def _wrap(raw: str, span: FieldSpan, content: str) -> tuple[list[str], str]:
    """``content`` cut into lines the way the old value was, and the indent of later lines.

    A value written on one line stays on one line. A value that was wrapped is wrapped at
    the width of its longest old line, with the old continuation indent; name lists break
    between names, keep ``and`` at the end or the start of lines as before, and keep one name
    per line when the old value had one name per line.
    """
    old = raw[span.value_start : span.value_end]
    old_lines = _NEWLINE_RE.split(old)
    if len(old_lines) == 1:
        return [content], ""
    indent_match = _INDENT_RE.match(old_lines[1])
    indent = indent_match.group() if indent_match else ""
    first_column = span.value_start - _line_start(raw, span.value_start)
    width = max(first_column + len(old_lines[0]), *(len(line) for line in old_lines[1:]))
    if span.name.lower() in _NAME_FIELDS and _split_names(content):
        names = _split_names(content)
        and_first = all(_starts_with_and(line) for line in old_lines[1:] if line.strip())
        if and_first:
            tokens = [names[0], *(f"and {name}" for name in names[1:])]
        else:
            tokens = [f"{name} and" for name in names[:-1]] + names[-1:]
        old_names = _split_names(span.literal if span.literal is not None else old)
        if len(old_lines) == len(old_names) and len(names) > 1:
            return tokens, indent
    else:
        tokens = content.split(" ")
    # Room for the closing delimiter, and for the comma when it follows right after.
    closing = 2 if span.comma == span.value_end else 1
    first_width = max(width - first_column - 1 - closing, _MIN_WRAP_WIDTH)
    later_width = max(width - len(indent) - closing, _MIN_WRAP_WIDTH)
    return _fill(tokens, first_width, later_width), indent


def _starts_with_and(line: str) -> bool:
    words = line.split(None, 1)
    return bool(words) and _AND_RE.match(words[0]) is not None


def _fill(tokens: Sequence[str], first_width: int, later_width: int) -> list[str]:
    """Greedy line filling: as many tokens per line as fit, never fewer than one."""
    lines: list[str] = []
    current = ""
    for token in tokens:
        width = first_width if not lines else later_width
        if current and len(current) + 1 + len(token) > width:
            lines.append(current)
            current = token
        else:
            current = f"{current} {token}" if current else token
    lines.append(current)
    return lines


def _split_names(value: str) -> list[str]:
    """The names of a BibTeX name list: pieces between ``and`` words outside braces."""
    names: list[list[str]] = [[]]
    for word in _words_outside_braces(value):
        if _AND_RE.match(word):
            names.append([])
        else:
            names[-1].append(word)
    return [" ".join(words) for words in names if words]


def _words_outside_braces(value: str) -> list[str]:
    words: list[str] = []
    current: list[str] = []
    depth = 0
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            current.append(value[index : index + 2])
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(depth - 1, 0)
        if depth == 0 and char.isspace():
            words.append("".join(current))
            current = []
        else:
            current.append(char)
        index += 1
    words.append("".join(current))
    return [word for word in words if word]


# --- values --------------------------------------------------------------------------------------


def latex_escape(text: str) -> str:
    """Plain text as a BibTeX value: LaTeX's special characters escaped, Unicode kept.

    ``&``, ``%``, ``$``, ``#``, ``_``, ``{`` and ``}`` get a backslash; ``\\``, ``~`` and ``^``
    become ``\\textbackslash{}``, ``\\textasciitilde{}`` and ``\\textasciicircum{}``. Runs of
    whitespace become one space.
    """
    return "".join(_LATEX_SPECIALS.get(char, char) for char in collapse_ws(text))


def cited_initials(cited: Sequence[Author]) -> Initials | None:
    """How the citation writes given names, when it writes every one as initials.

    ``None`` when some cited given name is spelled out, or when no cited author has one: the
    record's given names are then used as they are.
    """
    givens = [author.given for author in cited if author.given and not is_truncation_marker(author)]
    if not givens or not all(_only_initials(given) for given in givens):
        return None
    sample = next((given for given in givens if _initial_count(given) > 1), givens[0])
    several = _initial_count(sample) > 1
    return Initials(
        dots="." in sample,
        spaces=not several or re.search(r"\S\s+\S", sample.strip()) is not None,
    )


def format_authors(
    authors: Sequence[Author], *, initials: Initials | None = None, others: bool = False
) -> str:
    """``Family, Given and Family, Given`` as a BibTeX ``author`` value.

    With ``initials``, given names are shortened to initials in that style
    (``Andrew Jeremy`` → ``A. J.``). Names are LaTeX-escaped and keep their Unicode letters; an
    organisation (a family name without a given name that has several words) is braced so
    BibTeX reads it as one name. ``others`` ends the list with ``and others``.
    """
    names = [format_name(author, initials=initials) for author in authors]
    if others:
        names.append("others")
    return " and ".join(names)


def format_name(author: Author, *, initials: Initials | None = None) -> str:
    """One name as BibTeX text: ``Family, Given``, or ``{Organisation Name}``."""
    family = latex_escape(author.family)
    if not author.given:
        return f"{{{family}}}" if len(family.split()) > 1 or "," in family else family
    given = author.given if initials is None else _abbreviate(author.given, initials)
    return f"{_protected(family)}, {_protected(latex_escape(given))}"


def _protected(part: str) -> str:
    """A name part braced when a comma or the word ``and`` in it would split the name."""
    if "," in part or any(_AND_RE.match(word) for word in part.split()):
        return f"{{{part}}}"
    return part


def _given_words(given: str) -> list[str]:
    return [word for word in re.split(r"[\s.]+", given) if word]


def _compact(word: str) -> bool:
    """Whether a word is a run of capital initials written together, such as ``AJ``."""
    return word.isalpha() and word.isupper() and len(word) <= 3


def _only_initials(given: str) -> bool:
    """Whether every word of a cited given name is an initial: ``A. J.``, ``J.-P.``, ``AJ``."""
    words = _given_words(given)
    for word in words:
        pieces = [piece for piece in word.split("-") if piece]
        single_letters = bool(pieces) and all(
            len(piece) == 1 and piece.isalpha() for piece in pieces
        )
        if not (single_letters or _compact(word)):
            return False
    return bool(words)


def _initial_count(given: str) -> int:
    """How many initials a cited given name holds: ``A. J.`` and ``AJ`` hold two."""
    return sum(
        len(word) if _compact(word) else len([piece for piece in word.split("-") if piece])
        for word in _given_words(given)
    )


def _abbreviate(given: str, style: Initials) -> str:
    """A record's given name as initials: ``Ming-Wei`` → ``M.-W.``, ``Andrew J.`` → ``A. J.``.

    Each word gives one initial, and each part of a hyphenated word one more.
    """
    dot = "." if style.dots else ""
    groups: list[str] = []
    for word in _given_words(given):
        letters = [
            letter
            for piece in word.split("-")
            if (letter := next((char for char in piece if char.isalpha()), None)) is not None
        ]
        if letters:
            groups.append("-".join(f"{letter.upper()}{dot}" for letter in letters))
    return (" " if style.spaces else "").join(groups)
