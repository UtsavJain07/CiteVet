"""Reading .bib files into :class:`~citevet.models.Reference` objects.

bibtexparser splits the file into blocks and this module resolves the values itself. Its default
middleware resolves only whole-value ``@string`` references and skips entries that repeat a key
or a field, while real files also use ``#`` concatenation, the standard month macros and
``crossref``, and contain slips that should cost one entry at most: a missing comma or brace,
an entry commented out with ``%``.
"""

from __future__ import annotations

import codecs
import contextlib
import logging
import os
import re
from collections import deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from bibtexparser.entrypoint import parse_string
from bibtexparser.model import (
    Block,
    DuplicateBlockKeyBlock,
    DuplicateFieldKeyBlock,
    Entry,
    ImplicitComment,
    ParsingFailedBlock,
    String,
)

from citevet.errors import InputError
from citevet.extract.classify import REPORT_TYPES, THESIS_TYPES
from citevet.extract.journal_macros import expand_journal_macro
from citevet.extract.latex import latex_to_text, matching_brace
from citevet.extract.names import parse_bibtex_names
from citevet.ids import (
    arxiv_id_from_doi,
    find_arxiv_id,
    find_doi,
    find_isbn,
    normalize_arxiv_id,
    normalize_doi,
    normalize_isbn,
)
from citevet.models import Author, Location, Reference
from citevet.text import collapse_ws

logger = logging.getLogger(__name__)

MAX_FILE_BYTES = 10 * 1024 * 1024
"""The largest .bib file :func:`load_bib` accepts."""


@dataclass(frozen=True, slots=True)
class BibProblem:
    """Something in a .bib file that could not be read as written."""

    line: int | None
    """1-based line the problem is on, when known."""
    message: str


@dataclass(frozen=True, slots=True)
class BibParseResult:
    """The references read from a .bib file, and the problems met on the way."""

    references: list[Reference]
    problems: list[BibProblem]


@dataclass(slots=True)
class _RawEntry:
    """One entry with ``@string`` names and ``#`` resolved but LaTeX still in place."""

    entry_type: str
    key: str
    fields: dict[str, str]
    raw: str
    line: int | None
    end_line: int | None


@dataclass(slots=True)
class _Value:
    """A field value after resolution, and what was wrong with it."""

    text: str
    undefined: list[str] = field(default_factory=list)
    run_on: tuple[str, str, int] | None = None
    """A following field written without a comma: its name, raw value and line offset."""
    malformed: bool = False


_MONTHS = {
    "jan": "January",
    "feb": "February",
    "mar": "March",
    "apr": "April",
    "may": "May",
    "jun": "June",
    "jul": "July",
    "aug": "August",
    "sep": "September",
    "oct": "October",
    "nov": "November",
    "dec": "December",
}
# biblatex containers that are not works to check: data sets for inheritance, groups of entries.
_SKIPPED_TYPES = frozenset({"xdata", "set"})
# Fields biblatex reads verbatim; rendering them as LaTeX would turn % into a comment, ~ into a
# space and -- into a dash.
_VERBATIM_FIELDS = frozenset({"url", "doi", "eprint", "biburl", "isbn", "issn"})
# Fields reference managers (Zotero, JabRef, Mendeley, BibDesk) keep for their user: paths to
# local files, private notes, the owner's name, when the entry was saved. They say nothing about
# the cited work and must not reach reports, so they are left out of the fields and cut out of
# the entry's source text.
_PRIVATE_FIELDS = frozenset(
    {
        "annotation",
        "annote",
        "file",
        "local-url",
        "localfile",
        "mendeley-tags",
        "owner",
        "pdf",
        "timestamp",
    }
)
_PRIVATE_FIELD_RE = re.compile(r"bdsk-file-\d+")
# Fields a crossref child never takes from its parent. The parent's title names the container
# and becomes the child's booktitle instead.
_NOT_INHERITED = frozenset(
    {
        "crossref",
        "xref",
        "xdata",
        "ids",
        "entryset",
        "related",
        "label",
        "shorthand",
        "sortkey",
        "options",
        "title",
        "subtitle",
        "titleaddon",
        "shorttitle",
    }
)
_ARXIV_FIELDS = ("journal", "journaltitle", "volume", "note", "howpublished", "url", "eid")
_JOURNAL_FIELDS = frozenset({"journal", "journaltitle", "booktitle"})
_EARLIEST_YEAR = 1400
_LATEST_YEAR = 2100
_MAX_CROSSREF_DEPTH = 32

_BLOCK_START_RE = re.compile(r"^[ \t]*@", re.MULTILINE)
_BLOCK_HEAD_RE = re.compile(r"@\s*(\w*)\s*[{(]\s*([^\s,{}()=\"]*)")
_STRAY_FIELD_RE = re.compile(r"^[ \t,}]*[A-Za-z][\w-]*\s*=\s*[{\"\d]", re.MULTILINE)
_COMMENT_RE = re.compile(r"%[^\n]*")
_COMMENT_LINE_RE = re.compile(r"^[ \t]*%[^\n]*(?:\n|$)", re.MULTILINE)
_NAME_RE = re.compile(r"[^\s\"#%'(),={}]+")
_TAIL_FIELD_RE = re.compile(r"([^\s\"#%'(),={}]+)\s*=(.*)", re.DOTALL)
_YEAR_RE = re.compile(r"(?<!\d)(\d{4})(?!\d)")
_DASHES_RE = re.compile(r"\s*[-\u2010-\u2015\u2212]+\s*")
_ENTRY_OPEN_RE = re.compile(r"\s*@\s*\w*\s*[{(]")
_FIELD_START_RE = re.compile(r"([^\s\"#%'(),={}]+)\s*=")
_FIELD_GAP_RE = re.compile(r"(?:\s|,|%[^\n]*)*")
_COMMA_AFTER_RE = re.compile(r"[ \t]*,[ \t]*")

_TILDE_RE = re.compile(r"\{?\\textasciitilde\}?(?:\{\})?|\$\\sim\$")
_LINK_COMMAND_RE = re.compile(r"\\(?:url|nolinkurl|path|doi|href)\s*(?=\{)")
_LINK_TARGET_RE = re.compile(r"\\(?:url|nolinkurl|path|href)\s*\{([^{}]*)\}")
_ADJACENT_GROUPS_RE = re.compile(r"\}\s*\{")
_ESCAPED_RE = re.compile(r"\\([_%&#$~])")
_COMMAND_RE = re.compile(r"\\[A-Za-z]+\*?\s*")
_LINKISH_RE = re.compile(r"\\(?:url|href)\b|https?://|\bwww\.", re.IGNORECASE)
_BARE_URL_RE = re.compile(r"(?:https?|ftp)://[^\s{}]+|\bwww\.[^\s{}]+")


# --- Public API ------------------------------------------------------------------------------


def parse_bib(text: str, *, file: str | None = None) -> BibParseResult:
    """Read every entry of a .bib file given as text.

    ``file`` only labels :attr:`Reference.location` and is reduced to its name. Malformed input
    never raises: a broken entry becomes a :class:`BibProblem` and the others are still read.
    Entries that repeat a key are all kept, with ids ``key``, ``key#2``...
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    problems: list[BibProblem] = []
    lines = text.split("\n")
    blocks = [
        (block, offset)
        for block, offset in _split_blocks(text, problems)
        if not _commented_out(block, offset, lines)
    ]
    macros = _read_macros(blocks, problems)
    entries = _read_entries(blocks, macros, problems)
    _inherit_from_crossrefs(entries, problems)
    file_name = Path(file).name if file else None
    ids = _assign_ids(entries, problems)
    references = [
        _to_reference(entry, index, ids[index], file_name, problems)
        for index, entry in enumerate(entries)
    ]
    problems.sort(key=lambda problem: (problem.line is None, problem.line or 0))
    return BibParseResult(references=references, problems=problems)


def load_bib(path: str | os.PathLike[str]) -> BibParseResult:
    """Read a .bib file from disk.

    The file is decoded as UTF-8 (with or without a byte-order mark), as UTF-16 when it starts
    with that byte-order mark, and otherwise as Latin-1, which is noted as a problem. Raises
    :class:`~citevet.errors.InputError` when the file cannot be read, is larger than 10 MB, is
    not text, or has no readable entry while some failed to parse.
    """
    source = Path(path)
    try:
        if source.stat().st_size > MAX_FILE_BYTES:
            limit = MAX_FILE_BYTES // (1024 * 1024)
            raise InputError(f"{source.name} is larger than {limit} MB.")
        data = source.read_bytes()
    except OSError as exc:
        raise InputError(f"Cannot read {source.name}: {exc.strerror or exc}") from exc
    text, problems = _decode(data)
    if "\x00" in text:
        raise InputError(f"{source.name} is not a text file.")
    result = parse_bib(text, file=source.name)
    if not result.references and result.problems:
        first = result.problems[0]
        where = f" (line {first.line})" if first.line else ""
        raise InputError(f"No entries could be read from {source.name}{where}: {first.message}")
    return BibParseResult(references=result.references, problems=[*problems, *result.problems])


# --- Splitting -------------------------------------------------------------------------------


def _decode(data: bytes) -> tuple[str, list[BibProblem]]:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        with contextlib.suppress(UnicodeDecodeError):
            return data.decode("utf-16"), []
    try:
        return data.decode("utf-8-sig"), []
    except UnicodeDecodeError:
        message = "The file is not valid UTF-8, so it was read as Latin-1; accents may be wrong."
        return data.decode("latin-1"), [BibProblem(line=None, message=message)]


def _split_blocks(text: str, problems: list[BibProblem]) -> list[tuple[Block, int]]:
    """bibtexparser blocks, each with the 0-based line its piece of ``text`` starts on.

    bibtexparser re-raises errors it considers its own bugs. Should one happen, every ``@`` block
    is split on its own, so a single odd entry cannot hide the rest of the file.
    """
    with _without_splitter_warnings():
        try:
            return [(block, 0) for block in parse_string(text, parse_stack=[]).blocks]
        except Exception:  # anything the splitter raises is treated the same way
            logger.warning(
                "bibtexparser failed on the file; reading it block by block", exc_info=True
            )
        blocks: list[tuple[Block, int]] = []
        for offset, chunk in _chunks(text):
            try:
                library = parse_string(chunk, parse_stack=[])
            except Exception:
                logger.debug(
                    "bibtexparser failed on the block at line %d", offset + 1, exc_info=True
                )
                message = "This part of the file could not be read and was skipped."
                problems.append(BibProblem(line=offset + 1, message=message))
                continue
            blocks.extend((block, offset) for block in library.blocks)
        return blocks


class _DropWarnings(logging.Filter):
    """Drops bibtexparser's warnings about blocks it gave up on.

    Each of them becomes a :class:`BibProblem` with a 1-based line number, while bibtexparser
    counts lines from 0; showing both would report every broken entry twice, on different lines.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno > logging.WARNING


@contextlib.contextmanager
def _without_splitter_warnings() -> Iterator[None]:
    splitter_logger = logging.getLogger("bibtexparser.splitter")
    quiet = _DropWarnings()
    splitter_logger.addFilter(quiet)
    try:
        yield
    finally:
        splitter_logger.removeFilter(quiet)


def _chunks(text: str) -> Iterator[tuple[int, str]]:
    """Pieces of ``text`` that each start with an ``@`` at the start of a line."""
    starts = [0, *(match.start() for match in _BLOCK_START_RE.finditer(text) if match.start())]
    line = 0
    previous = 0
    for begin, end in zip(starts, [*starts[1:], len(text)], strict=True):
        line += text.count("\n", previous, begin)
        previous = begin
        yield line, text[begin:end]


def _commented_out(block: Block, offset: int, lines: list[str]) -> bool:
    """Whether the block starts on a line that begins with ``%``.

    BibTeX itself ignores ``%``, but people put it in front of an entry to disable it and do
    not expect that entry to be checked, or reported as broken when its lines no longer parse.
    """
    raw = block.raw
    if not raw or not raw.startswith("@") or block.start_line is None:
        return False
    index = block.start_line + offset
    if not 0 <= index < len(lines):
        return False
    line = lines[index]
    position = line.find(raw.split("\n", 1)[0])
    return position > 0 and line[:position].lstrip().startswith("%")


def _line(block: Block, offset: int) -> int | None:
    return None if block.start_line is None else block.start_line + offset + 1


def _as_entry(block: Block) -> Entry | None:
    """The entry in a block, also when bibtexparser set it aside for a repeated key or field."""
    if isinstance(block, Entry):
        return block
    if isinstance(block, DuplicateBlockKeyBlock | DuplicateFieldKeyBlock) and isinstance(
        block.ignore_error_block, Entry
    ):
        return block.ignore_error_block
    return None


def _as_string(block: Block) -> String | None:
    if isinstance(block, String):
        return block
    if isinstance(block, DuplicateBlockKeyBlock) and isinstance(block.ignore_error_block, String):
        return block.ignore_error_block
    return None


# --- Values ----------------------------------------------------------------------------------


def _read_macros(blocks: list[tuple[Block, int]], problems: list[BibProblem]) -> dict[str, str]:
    """``@string`` definitions by lower-case name. A later definition replaces an earlier one."""
    macros: dict[str, str] = {}
    for block, offset in blocks:
        string = _as_string(block)
        if string is None:
            continue
        value = _evaluate(string.value, macros)
        where = f"@string '{string.key}'"
        _report_value(value, where, "its value", _line(block, offset), problems)
        macros[string.key.strip().lower()] = value.text
    return macros


def _evaluate(value: str, macros: Mapping[str, str]) -> _Value:
    """Resolve a raw field value: ``{...}`` and ``"..."`` literals, numbers, macros and ``#``.

    An undefined macro is kept as its name and anything that is not valid BibTeX is kept as
    written, so no text is lost; the result records what went wrong.
    """
    pieces: list[str] = []
    undefined: list[str] = []
    position = 0
    while True:
        position = _skip_space(value, position)
        if position >= len(value):
            break
        char = value[position]
        if char in '{"':
            close = (
                matching_brace(value, position) if char == "{" else _closing_quote(value, position)
            )
            if close < 0:
                return _Value("".join(pieces) + value[position + 1 :], undefined, malformed=True)
            pieces.append(value[position + 1 : close])
            position = close + 1
        else:
            word = _NAME_RE.match(value, position)
            if word is None:
                break
            pieces.append(_resolve(word.group(0), macros, undefined))
            position = word.end()
        position = _skip_space(value, position)
        if position < len(value) and value[position] == "#":
            position += 1
            continue
        break
    text = "".join(pieces)
    # A line commented out with % ends up here when it follows the value, before the next field
    # or the closing brace; it is not part of the value.
    tail = _COMMENT_LINE_RE.sub("", value[position:]).strip()
    if not tail:
        return _Value(text, undefined)
    run_on = _TAIL_FIELD_RE.fullmatch(tail)
    if run_on is not None and pieces:
        delta = _lines_before_content(value, position)
        return _Value(text, undefined, run_on=(run_on.group(1), run_on.group(2), delta))
    return _Value(f"{text} {tail}".strip(), undefined, malformed=True)


def _lines_before_content(value: str, position: int) -> int:
    """Newlines in ``value`` before the first non-comment text at or after ``position``."""
    skipped = 0
    for line in value[position:].split("\n"):
        stripped = line.strip()
        if stripped and not stripped.startswith("%"):
            break
        skipped += 1
    return value.count("\n", 0, position) + skipped


def _resolve(name: str, macros: Mapping[str, str], undefined: list[str]) -> str:
    if name[0].isdigit():
        return name
    lowered = name.lower()
    if lowered in macros:
        return macros[lowered]
    if lowered in _MONTHS:
        return _MONTHS[lowered]
    undefined.append(name)
    return name


def _skip_space(value: str, position: int) -> int:
    while position < len(value) and value[position].isspace():
        position += 1
    return position


def _closing_quote(value: str, start: int) -> int:
    """Index of the ``"`` closing the one at ``start``; quotes inside braces do not count."""
    depth = 0
    index = start + 1
    while index < len(value):
        char = value[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth = max(depth - 1, 0)
        elif char == '"' and depth == 0:
            return index
        index += 1
    # Unbalanced braces inside the quotes: settle for a final quote when there is one.
    return len(value) - 1 if len(value) > start + 1 and value.endswith('"') else -1


def _report_value(
    value: _Value, where: str, field_name: str, line: int | None, problems: list[BibProblem]
) -> None:
    for name in value.undefined:
        message = (
            f"{where}: '{name}' in {field_name} is not a defined @string, so it is read as text."
        )
        problems.append(BibProblem(line=line, message=message))
    if value.malformed:
        message = f"{where}: {field_name} is not valid BibTeX, so it is read as written."
        problems.append(BibProblem(line=line, message=message))


# --- Entries ---------------------------------------------------------------------------------


def _read_entries(
    blocks: list[tuple[Block, int]], macros: Mapping[str, str], problems: list[BibProblem]
) -> list[_RawEntry]:
    entries: list[_RawEntry] = []
    after_failure = False
    for block, offset in blocks:
        line = _line(block, offset)
        entry = _as_entry(block)
        if entry is not None:
            if entry.entry_type.strip().lower() not in _SKIPPED_TYPES:
                entries.append(_read_entry(entry, offset, macros, problems))
        elif isinstance(block, ParsingFailedBlock):
            if _as_string(block) is None:
                problems.append(_failure(block, line))
        elif (
            isinstance(block, ImplicitComment)
            and not after_failure  # the rest of a broken entry, already reported
            and _STRAY_FIELD_RE.search(block.comment)
        ):
            message = (
                "Text outside any entry looks like a field; an entry above may be closed too early."
            )
            problems.append(BibProblem(line=line, message=message))
        after_failure = isinstance(block, ParsingFailedBlock)
    return entries


def _read_entry(
    entry: Entry, offset: int, macros: Mapping[str, str], problems: list[BibProblem]
) -> _RawEntry:
    key = entry.key.strip()
    line = _line(entry, offset)
    where = f"Entry '{key}'" if key else "An entry without a key"
    fields: dict[str, str] = {}
    pending = deque((item.key, str(item.value), item.start_line) for item in entry.fields)
    while pending:
        raw_name, raw_value, field_line = pending.popleft()
        name, stray = _field_name(raw_name)
        line_of_field = field_line + offset + 1 if field_line is not None else line
        value = _evaluate(raw_value, macros)
        if value.run_on is not None:
            next_name, next_value, delta = value.run_on
            pending.appendleft((next_name, next_value, (field_line or 0) + delta))
            if name:
                message = f"{where}: a comma seems to be missing before the '{next_name}' field."
                problems.append(BibProblem(line=line_of_field, message=message))
        if not name:
            continue
        if stray:
            message = f"{where}: unexpected text '{stray}' before the '{name}' field was ignored."
            problems.append(BibProblem(line=line_of_field, message=message))
        if _is_private(name):
            continue
        _report_value(value, where, f"the {name} field", line_of_field, problems)
        if name in fields:
            message = f"{where} sets '{name}' more than once; the first value is used."
            problems.append(BibProblem(line=line_of_field, message=message))
            continue
        fields[name] = value.text
    raw = entry.raw or ""
    end_line = line + raw.count("\n") if line is not None else None
    entry_type = entry.entry_type.strip().lower()
    return _RawEntry(entry_type, key, fields, _without_private_fields(raw), line, end_line)


def _is_private(name: str) -> bool:
    """Whether the field is one a reference manager keeps for its user (see _PRIVATE_FIELDS)."""
    return name in _PRIVATE_FIELDS or _PRIVATE_FIELD_RE.fullmatch(name) is not None


def _without_private_fields(raw: str) -> str:
    """The entry's source text with every private field's assignment cut out.

    An assignment goes with its comma, and with its lines when it has them to itself; the rest
    of the text is kept byte for byte.
    """
    cuts = [_cut_range(raw, start, end) for start, end in _private_field_spans(raw)]
    if not cuts:
        return raw
    kept: list[str] = []
    position = 0
    for start, end in cuts:
        kept.append(raw[position : max(start, position)])
        position = max(end, position)
    kept.append(raw[position:])
    return "".join(kept)


def _private_field_spans(raw: str) -> Iterator[tuple[int, int]]:
    """Start and end of each ``name = value`` assignment of a private field, in order."""
    opening = _ENTRY_OPEN_RE.match(raw)
    if opening is None:
        return
    position = opening.end()
    # Skip the citation key, unless the entry has none and starts with a field.
    if _FIELD_START_RE.match(raw, _skip_gap(raw, position)) is None:
        comma = raw.find(",", position)
        if comma < 0:
            return
        position = comma + 1
    while True:
        position = _skip_gap(raw, position)
        if position >= len(raw) or raw[position] in "})":
            return
        assignment = _FIELD_START_RE.match(raw, position)
        if assignment is None:
            position += 1  # stray text between fields
            continue
        end = _value_end(raw, assignment.end())
        if end < 0:
            return
        if _is_private(assignment.group(1).lower()):
            yield assignment.start(), end
        position = end


def _skip_gap(text: str, position: int) -> int:
    """Past the whitespace, commas and ``%`` comments at ``position``."""
    gap = _FIELD_GAP_RE.match(text, position)
    return gap.end() if gap else position


def _value_end(text: str, position: int) -> int:
    """Where the value starting at ``position`` ends, ``#`` concatenations included.

    -1 when a brace or quote in it is never closed.
    """
    while True:
        position = _skip_space(text, position)
        if position >= len(text):
            return position
        char = text[position]
        if char in '{"':
            if char == "{":
                close = matching_brace(text, position)
            else:
                close = _closing_quote(text, position)
            if close < 0:
                return -1
            end = close + 1
        else:
            word = _NAME_RE.match(text, position)
            end = word.end() if word else position
        after = _skip_space(text, end)
        if end > position and after < len(text) and text[after] == "#":
            position = after + 1
            continue
        return end


def _cut_range(raw: str, start: int, end: int) -> tuple[int, int]:
    """What to remove for the assignment at ``raw[start:end]``: it and its comma, and the
    whole of its lines when nothing else is on them."""
    comma = _COMMA_AFTER_RE.match(raw, end)
    if comma is not None:
        end = comma.end()
    line_start = raw.rfind("\n", 0, start) + 1
    line_end = raw.find("\n", end)
    line_end = len(raw) if line_end < 0 else line_end
    if not raw[line_start:start].strip() and not raw[end:line_end].strip():
        return line_start, min(line_end + 1, len(raw))
    return start, end


def _field_name(raw_name: str) -> tuple[str, str]:
    """The lower-case field name and any stray words written before it.

    Lines commented out with ``%`` inside an entry end up in front of the next field's name; a
    name that is nothing but a comment means the whole field was commented out (``""``).
    """
    words = _COMMENT_RE.sub("", raw_name).split()
    if not words:
        return "", ""
    return words[-1].lower(), " ".join(words[:-1])


def _failure(block: ParsingFailedBlock, line: int | None) -> BibProblem:
    head = _BLOCK_HEAD_RE.match(block.raw or "")
    entry_type = head.group(1).lower() if head else ""
    key = head.group(2) if head else ""
    if entry_type in {"string", "comment", "preamble"}:
        what = f"a @{entry_type} block"
    elif key:
        what = f"@{entry_type} entry '{key}'"
    else:
        what = f"an @{entry_type} entry"
    return BibProblem(line=line, message=f"Could not read {what}: {_explain(block.error)}.")


def _explain(error: Exception) -> str:
    """bibtexparser's reason for giving up on a block, in plain words."""
    reason = str(getattr(error, "abort_reason", "") or error)
    for marker, explanation in (
        ("Unexpected block start", "it is not closed before the next entry starts"),
        ("end of file", "the file ends before the entry is closed"),
        ("Expected comma after entry key", "the citation key is not followed by a comma"),
        ("after entry key", "a field has no '=' (a stray comma or word?)"),
        ("after a closed entry field value", "two fields are not separated by a comma"),
    ):
        if marker in reason:
            return f"{explanation}; it was skipped"
    detail = collapse_ws(reason.replace("`", "'")).rstrip(".")
    return f"{detail or 'it is not valid BibTeX'}; it was skipped"


def _inherit_from_crossrefs(entries: list[_RawEntry], problems: list[BibProblem]) -> None:
    """Give each entry with ``crossref = {key}`` the fields it lacks from that parent entry."""
    exact: dict[str, _RawEntry] = {}
    folded: dict[str, _RawEntry] = {}
    for entry in entries:
        if entry.key:
            exact.setdefault(entry.key, entry)
            folded.setdefault(entry.key.lower(), entry)
    done: set[int] = set()
    for entry in entries:
        _inherit(entry, exact, folded, done, (), problems)


def _inherit(
    entry: _RawEntry,
    exact: Mapping[str, _RawEntry],
    folded: Mapping[str, _RawEntry],
    done: set[int],
    chain: tuple[int, ...],
    problems: list[BibProblem],
) -> None:
    """Resolve the parent's own crossref first, so a chain of them inherits top-down."""
    if id(entry) in done:
        return
    done.add(id(entry))
    parent_key = re.sub(r"[{}\s]", "", entry.fields.get("crossref", ""))
    if not parent_key:
        return
    parent = exact.get(parent_key) or folded.get(parent_key.lower())
    if parent is None:
        message = f"Entry '{entry.key}' cross-references '{parent_key}', which is not in this file."
        problems.append(BibProblem(line=entry.line, message=message))
        return
    if parent is entry or id(parent) in chain or len(chain) >= _MAX_CROSSREF_DEPTH:
        message = f"Entry '{entry.key}' is part of a crossref loop; nothing was inherited."
        problems.append(BibProblem(line=entry.line, message=message))
        return
    _inherit(parent, exact, folded, done, (*chain, id(entry)), problems)
    # The parent's own title names the child's container. It goes first, so that a booktitle the
    # parent itself inherited from a series above it does not take its place.
    if "booktitle" not in entry.fields and parent.fields.get("title"):
        entry.fields["booktitle"] = parent.fields["title"]
    for name, value in parent.fields.items():
        if name not in _NOT_INHERITED and name not in entry.fields:
            entry.fields[name] = value


def _assign_ids(entries: list[_RawEntry], problems: list[BibProblem]) -> list[str]:
    """Unique ids: the key, ``key#2``, ``key#3``... for repeats, ``ref-<n>`` without a key.

    Each base remembers the next copy number to try, so the time taken grows in proportion to
    the number of entries, however often a key repeats. An id is only skipped when an entry's own
    key already took it (``a#2`` written in the file), and each id can be skipped once at most.
    """
    ids: list[str] = []
    used: set[str] = set()
    next_copy: dict[str, int] = {}
    first_seen: dict[str, int | None] = {}
    for index, entry in enumerate(entries):
        base = entry.key or f"ref-{index + 1}"
        copy = next_copy.get(base, 1)
        candidate = base if copy == 1 else f"{base}#{copy}"
        while candidate in used:
            copy += 1
            candidate = f"{base}#{copy}"
        next_copy[base] = copy + 1
        used.add(candidate)
        ids.append(candidate)
        if not entry.key:
            message = f"An @{entry.entry_type} entry has no key; it is checked as '{candidate}'."
            problems.append(BibProblem(line=entry.line, message=message))
        elif entry.key in first_seen:
            first = first_seen[entry.key]
            where = f" (first on line {first})" if first else ""
            message = (
                f"The key '{entry.key}' is used more than once{where}; "
                f"this copy is checked as '{candidate}'."
            )
            problems.append(BibProblem(line=entry.line, message=message))
        else:
            first_seen[entry.key] = entry.line
    return ids


# --- Building references ---------------------------------------------------------------------


def _to_reference(
    entry: _RawEntry,
    index: int,
    ref_id: str,
    file_name: str | None,
    problems: list[BibProblem],
) -> Reference:
    fields = {name: _decode_field(name, value) for name, value in entry.fields.items()}
    authors, truncated = _people(entry.fields)
    doi = _doi(entry, problems)
    return Reference(
        id=ref_id,
        index=index,
        raw=entry.raw,
        key=entry.key or None,
        entry_type=entry.entry_type or None,
        title=_title(fields),
        authors=authors,
        authors_truncated=truncated,
        year=_year(entry.fields),
        venue=_venue(entry, fields),
        publisher=fields.get("publisher") or None,
        volume=fields.get("volume") or None,
        issue=fields.get("number") or fields.get("issue") or None,
        pages=_DASHES_RE.sub("-", fields["pages"]) if fields.get("pages") else None,
        doi=doi,
        arxiv_id=_arxiv_id(entry.fields, doi),
        isbn=_isbn(entry.fields),
        url=_url(entry.fields),
        fields=fields,
        location=Location(file=file_name, line=entry.line, end_line=entry.end_line),
    )


def _decode_field(name: str, value: str) -> str:
    if name in _VERBATIM_FIELDS:
        return _verbatim(value)
    if name in _JOURNAL_FIELDS:
        value = expand_journal_macro(value)
    return latex_to_text(value)


def _verbatim(value: str) -> str:
    """Text of a field that is not LaTeX (a URL, DOI or eprint): undo escapes, drop markup."""
    text = _TILDE_RE.sub("~", value)
    text = _LINK_COMMAND_RE.sub(" ", text)
    text = _ADJACENT_GROUPS_RE.sub(" ", text)
    text = _ESCAPED_RE.sub(r"\1", text)
    text = _COMMAND_RE.sub("", text)
    return collapse_ws(text.replace("{", "").replace("}", "").replace("\\", ""))


def _people(fields: Mapping[str, str]) -> tuple[list[Author], bool]:
    """Authors, or the editors when there are none (as for an edited volume)."""
    for name in ("author", "editor"):
        value = fields.get(name, "")
        if value.strip():
            authors, truncated = parse_bibtex_names(value)
            if authors or truncated:
                return authors, truncated
    return [], False


def _title(fields: Mapping[str, str]) -> str | None:
    title = fields.get("title", "")
    subtitle = fields.get("subtitle", "")
    if title and subtitle and subtitle.casefold() not in title.casefold():
        separator = "" if title.endswith((":", "?", "!", ".")) else ":"
        title = f"{title}{separator} {subtitle}"
    return title or None


def _year(fields: Mapping[str, str]) -> int | None:
    """The first plausible four-digit year in ``year``, else in biblatex's ``date``."""
    for name in ("year", "date"):
        for match in _YEAR_RE.finditer(fields.get(name, "")):
            year = int(match.group(1))
            if _EARLIEST_YEAR <= year <= _LATEST_YEAR:
                return year
    return None


def _venue(entry: _RawEntry, fields: Mapping[str, str]) -> str | None:
    """Journal, else proceedings, else the school or institution of a thesis or report, else a
    ``howpublished`` that is not a link."""
    for name in ("journal", "journaltitle", "booktitle"):
        if fields.get(name):
            return fields[name]
    if entry.entry_type in THESIS_TYPES or entry.entry_type in REPORT_TYPES:
        for name in ("school", "institution"):
            if fields.get(name):
                return fields[name]
    howpublished = entry.fields.get("howpublished", "")
    if howpublished and not _LINKISH_RE.search(howpublished):
        return fields.get("howpublished") or None
    return None


def _doi(entry: _RawEntry, problems: list[BibProblem]) -> str | None:
    """The ``doi`` field, else a DOI inside ``url``, ``note`` or ``howpublished``."""
    written = _verbatim(entry.fields.get("doi", ""))
    if written:
        doi = normalize_doi(written) or find_doi(written)
        if doi:
            return doi
        where = f"Entry '{entry.key}'" if entry.key else "An entry without a key"
        message = f"{where}: '{written}' in the doi field is not a DOI, so it was ignored."
        problems.append(BibProblem(line=entry.line, message=message))
    for name in ("url", "note", "howpublished"):
        value = entry.fields.get(name)
        if value:
            doi = _doi_in_text(_verbatim(value))
            if doi:
                return doi
    return None


def _doi_in_text(text: str) -> str | None:
    """A DOI in free text or a link (see :func:`citevet.ids.find_doi`)."""
    return find_doi(text)


def _arxiv_id(fields: Mapping[str, str], doi: str | None) -> str | None:
    """From ``eprint`` (when it is an arXiv eprint), an arXiv DOI, or a mention in other fields."""
    eprint = _verbatim(fields.get("eprint", ""))
    archive = _verbatim(fields.get("archiveprefix") or fields.get("eprinttype") or "").lower()
    if eprint and (not archive or archive.startswith("arxiv")):
        arxiv_id = normalize_arxiv_id(eprint)
        subject = _verbatim(fields.get("primaryclass") or fields.get("eprintclass") or "")
        if arxiv_id is None and subject and re.fullmatch(r"\d{7}", eprint):
            arxiv_id = normalize_arxiv_id(f"{subject}/{eprint}")
        if arxiv_id:
            return arxiv_id
    if doi:
        from_doi = arxiv_id_from_doi(doi)
        if from_doi:
            return from_doi
    for name in _ARXIV_FIELDS:
        value = fields.get(name)
        if value:
            found = find_arxiv_id(_verbatim(value))
            if found:
                return found
    return None


def _isbn(fields: Mapping[str, str]) -> str | None:
    value = _verbatim(fields.get("isbn", ""))
    return (normalize_isbn(value) or find_isbn(value)) if value else None


def _url(fields: Mapping[str, str]) -> str | None:
    """The ``url`` field, else a ``\\url{}`` or ``\\href{}`` link in ``howpublished`` or ``note``,
    else a bare link in ``howpublished``."""
    written = _verbatim(fields.get("url", "")).split(" ")[0]
    if written:
        return written
    for name in ("howpublished", "note"):
        value = fields.get(name, "")
        targets = _LINK_TARGET_RE.findall(value)
        if targets and _verbatim(targets[0]):
            return _verbatim(targets[0])
        bare = _BARE_URL_RE.search(_verbatim(value)) if name == "howpublished" else None
        if bare:
            return _trim_url(bare.group(0))
    return None


def _trim_url(url: str) -> str:
    """Drop sentence punctuation after a link, and a closing parenthesis that is not its own."""
    while url and (url[-1] in ".,;:" or (url[-1] == ")" and url.count(")") > url.count("("))):
        url = url[:-1]
    return url
