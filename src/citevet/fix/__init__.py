"""Rewriting a .bib file to correct what checking it found.

:func:`fix_bib_text` takes the text of a .bib file and the report of checking that text, and
returns the text with the entries corrected where the matched record shows a field is wrong:

- a **major** issue with an entry's authors, year, venue or DOI puts the record's value in
  that field: ``author`` (``Family, Given and ...``, with initials if the citation used
  initials), ``year``, ``journal`` for articles or ``booktitle`` for conference papers and
  chapters, ``doi`` (and a ``url`` that is the cited DOI's resolver link). Minor differences
  are notes, not errors, and are left alone;
- an entry without a DOI gets the record's DOI when the check suggested one, unless the record
  is from another year than the entry cites (its DOI would name another edition or version)
  or other entries cross-reference the entry (they would inherit the DOI);
- a comment line starting with ``% CiteVet:`` goes above each entry that was not found, is
  incomplete or can't be checked, cites a preprint that has a published version, is
  retracted, repeats another entry, or keeps a major issue that no field change fixes.

Everything else comes back byte for byte: entries with nothing to fix, the text between
entries, and inside an edited entry every field that is not changed. Verified entries get
nothing but the DOI they lack. Fields are edited where they stand, in the entry's own layout
(see :mod:`citevet.fix.bibtex`).
"""

from __future__ import annotations

import bisect
import codecs
import contextlib
import difflib
import os
import re
import tempfile
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from pylatexenc.latexencode import UnicodeToLatexEncoder

from citevet.errors import InputError
from citevet.extract.bib import MAX_FILE_BYTES
from citevet.fix.bibtex import (
    EntryLayout,
    FieldSpan,
    cited_initials,
    format_authors,
    latex_escape,
    parse_entry,
    rewrite_entry,
    splice,
    split_lines,
)
from citevet.ids import normalize_doi
from citevet.match.authors import is_truncation_marker
from citevet.models import (
    CheckResult,
    FieldName,
    Flag,
    Issue,
    Reference,
    Report,
    Verdict,
    Work,
)
from citevet.report.labels import doi_url, issue_text, new_information, printable, work_url
from citevet.text import collapse_ws, truncate

__all__ = [
    "ALL_KINDS",
    "COMMENT_PREFIX",
    "BibFile",
    "Change",
    "EntryFix",
    "FixKind",
    "FixResult",
    "backup_path",
    "fix_bib_text",
    "read_bib_file",
    "summary_lines",
    "unified_diff",
    "write_atomically",
]


class FixKind(StrEnum):
    """The kinds of change :func:`fix_bib_text` makes; each can be turned off."""

    AUTHORS = "authors"
    YEAR = "year"
    VENUE = "venue"
    DOI = "doi"
    """Wrong DOIs replaced and missing ones added."""
    COMMENTS = "comments"
    """The ``% CiteVet:`` lines above entries."""


ALL_KINDS: frozenset[FixKind] = frozenset(FixKind)

COMMENT_PREFIX = "% CiteVet:"
"""How the comment lines written above entries start."""

_FIELD_KINDS = {
    FieldName.AUTHORS: FixKind.AUTHORS,
    FieldName.YEAR: FixKind.YEAR,
    FieldName.VENUE: FixKind.VENUE,
    FieldName.DOI: FixKind.DOI,
}
_VERDICT_NOTES = {
    Verdict.NOT_FOUND: "not found",
    Verdict.INCOMPLETE: "incomplete",
    Verdict.CANT_CHECK: "can't check",
}
_VENUE_FIELDS = ("journal", "journaltitle", "booktitle")
_VENUE_FIELDS_BY_TYPE = {
    "article": ("journal", "journaltitle"),
    "inproceedings": ("booktitle",),
    "incollection": ("booktitle",),
    "conference": ("booktitle",),
}
_SHOWN = 70
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")
_OWN_COMMENT_RE = re.compile(rf"[ \t]*{re.escape(COMMENT_PREFIX)}")
_DOI_URL_RE = re.compile(r"(?P<prefix>\s*(?:https?://)?(?:dx\.|www\.)?doi\.org/)(?P<doi>\S+?)\s*")
# A DOI written with ``\_``, as DBLP exports do: the file's own way of writing underscores.
_ESCAPED_DOI_RE = re.compile(r"\bdoi\s*=\s*[{\"][^}\"\r\n]*\\_", re.IGNORECASE)
_LATEX_UNDERSCORE_RE = re.compile(r"\\_")
_CROSSREF_KEY_RE = re.compile(r"[{}\s]")


@dataclass(frozen=True, slots=True)
class Change:
    """One field written into an entry."""

    kind: FixKind
    field: str
    """The BibTeX field, in lower case."""
    old: str | None
    """The previous value as written (without the delimiters of a literal), or ``None`` when
    the field was added."""
    new: str
    """The value written, as BibTeX text without delimiters."""

    def describe(self) -> str:
        """``year: 2012 → 2017`` or ``doi added: 10.1038/nature14539``."""
        new = truncate(collapse_ws(self.new), _SHOWN)
        if self.old is None:
            return f"{self.field} added: {new}"
        return f"{self.field}: {truncate(collapse_ws(self.old), _SHOWN)} → {new}"


@dataclass(frozen=True, slots=True)
class EntryFix:
    """What fixing did to one entry."""

    reference_id: str
    key: str | None
    line: int | None
    """The 1-based line the entry starts on in the original text."""
    changes: tuple[Change, ...] = ()
    comments: tuple[str, ...] = ()
    """The ``% CiteVet:`` lines written above the entry (empty when they were already there)."""
    notes: tuple[str, ...] = ()
    """Things to tell people that the text does not show, such as a macro replaced."""


@dataclass(frozen=True, slots=True)
class FixResult:
    """The fixed text of a .bib file, and what was done to which entries."""

    original: str
    text: str
    entries: tuple[EntryFix, ...] = ()
    """The entries that were changed or have notes, in file order."""
    warnings: tuple[str, ...] = ()
    """Entries that needed fixing but were left as they are, and why."""

    @property
    def changed(self) -> bool:
        return self.text != self.original

    def diff(self, name: str) -> str:
        """The changes as a unified diff of ``a/<name>`` and ``b/<name>``."""
        return unified_diff(self.original, self.text, name)


@dataclass(frozen=True, slots=True)
class _Context:
    """What the whole file says about how to write an entry's new values."""

    encoding: str
    escaped_doi_underscores: bool
    crossref_parents: frozenset[str]
    """Keys (in lower case) other entries name in ``crossref``: those entries inherit the
    parent's fields, so a DOI written into the parent would become theirs too."""


@dataclass(slots=True)
class _Outcome:
    """The edits planned for one entry."""

    values: dict[str, str] = field(default_factory=dict)
    changes: list[Change] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    unfixed: list[Issue] = field(default_factory=list)


class _Lines:
    """Line positions in a text whose lines end with ``\\r\\n``, ``\\r`` or ``\\n``, the line
    breaks the .bib reader counts. Lines are numbered from 1."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.starts = [0, *(match.end() for match in _NEWLINE_RE.finditer(text))]

    @property
    def count(self) -> int:
        return len(self.starts)

    def start(self, number: int) -> int:
        return self.starts[number - 1]

    def next_start(self, number: int) -> int:
        """Where the line after ``number`` starts (the end of the text after the last line)."""
        return self.starts[number] if number < len(self.starts) else len(self.text)

    def number(self, offset: int) -> int:
        return bisect.bisect_right(self.starts, offset)

    def content(self, number: int) -> str:
        """The line without its line break."""
        return self.text[self.start(number) : self.next_start(number)].rstrip("\r\n")

    def ending(self, number: int) -> str:
        """The line break that ends the line, or ``""`` for a last line without one."""
        line = self.text[self.start(number) : self.next_start(number)]
        return line[len(line.rstrip("\r\n")) :]


# --- fixing -------------------------------------------------------------------------------------


def fix_bib_text(
    text: str,
    report: Report,
    *,
    kinds: Collection[FixKind] = ALL_KINDS,
    encoding: str = "utf-8",
) -> FixResult:
    """``text`` with the entries corrected as described in this module's documentation.

    ``report`` must come from checking ``text`` itself: entries are found by the line and key
    of each result's reference, and an entry that is not where its reference says is left as
    it is, with a warning. ``kinds`` limits the kinds of change. New values are written so that
    ``encoding`` can store them (accented letters become LaTeX accents in a Latin-1 file).

    Comment lines starting with ``% CiteVet:`` directly above an entry are CiteVet's own: when
    comments are written they replace those lines, so running again never piles them up and
    drops the ones that no longer apply.
    """
    selected = frozenset(kinds)
    lines = _Lines(text)
    context = _Context(
        encoding=encoding,
        escaped_doi_underscores=_ESCAPED_DOI_RE.search(text) is not None,
        crossref_parents=frozenset(
            parent
            for result in report.results
            if (
                parent := _CROSSREF_KEY_RE.sub(
                    "", result.reference.fields.get("crossref", "")
                ).lower()
            )
        ),
    )
    edits: list[tuple[int, int, str]] = []
    entries: list[EntryFix] = []
    warnings: list[str] = []
    done_until = 0
    for result in report.results:
        stale = FixKind.COMMENTS in selected and _comment_above(lines, result.reference)
        if not (_has_work(result, selected) or stale):
            continue
        located = _locate(text, lines, result.reference)
        if located is None:
            if _has_work(result, selected):
                warnings.append(
                    f"{_where(result.reference)}: the entry could not be found as "
                    "written, so it was left as it is"
                )
            continue
        start, end, layout = located
        entry_edits, entry = _fix_entry(text, lines, start, end, layout, result, selected, context)
        if entry_edits and min(edit[0] for edit in entry_edits) < done_until:
            warnings.append(
                f"{_where(result.reference)}: the entry shares lines with the one "
                "before it, so it was left as it is"
            )
            continue
        edits.extend(entry_edits)
        done_until = max([end, *(edit[1] for edit in entry_edits)])
        if entry.changes or entry.comments or entry.notes:
            entries.append(entry)
    return FixResult(
        original=text,
        text=splice(text, edits),
        entries=tuple(entries),
        warnings=tuple(warnings),
    )


def _has_work(result: CheckResult, kinds: frozenset[FixKind]) -> bool:
    """Whether the result calls for any change of the selected kinds."""
    if FixKind.COMMENTS in kinds and (
        result.verdict in _VERDICT_NOTES
        or result.verdict is Verdict.MISMATCH
        or {Flag.RETRACTED, Flag.DUPLICATE, Flag.PUBLISHED_VERSION} & set(result.flags)
    ):
        return True
    if FixKind.DOI in kinds and _suggested_doi(result):
        return True
    return result.match is not None and any(
        _FIELD_KINDS.get(issue.field) in kinds for issue in result.major_issues
    )


def _suggested_doi(result: CheckResult) -> str | None:
    return result.suggested_doi if Flag.DOI_SUGGESTED in result.flags else None


def _where(ref: Reference) -> str:
    line = ref.location.line if ref.location is not None else None
    name = ref.key or ref.id
    return f"{name} (line {line})" if line else name


def _comment_above(lines: _Lines, ref: Reference) -> bool:
    """Whether a ``% CiteVet:`` line sits right above the entry's first line."""
    line = ref.location.line if ref.location is not None else None
    if line is None or not 1 < line <= lines.count:
        return False
    return _OWN_COMMENT_RE.match(lines.content(line - 1)) is not None


def _locate(text: str, lines: _Lines, ref: Reference) -> tuple[int, int, EntryLayout] | None:
    """The start, end and layout of the entry ``ref`` was read from.

    The entry must start on the reference's first line, with its key and type, and end on its
    last line; anything else means the text is not the one that was checked.
    """
    location = ref.location
    if location is None or location.line is None or location.end_line is None:
        return None
    if not 1 <= location.line <= location.end_line <= lines.count:
        return None
    stop = lines.next_start(location.end_line)
    position = text.find("@", lines.start(location.line), lines.next_start(location.line))
    while position >= 0:
        layout = parse_entry(text[position:stop])
        if (
            layout is not None
            and layout.key == (ref.key or "")
            and layout.entry_type.lower() == (ref.entry_type or "")
            and lines.number(position + layout.close) == location.end_line
        ):
            return position, position + layout.close + 1, layout
        position = text.find("@", position + 1, lines.next_start(location.line))
    return None


def _fix_entry(
    text: str,
    lines: _Lines,
    start: int,
    end: int,
    layout: EntryLayout,
    result: CheckResult,
    kinds: frozenset[FixKind],
    context: _Context,
) -> tuple[list[tuple[int, int, str]], EntryFix]:
    raw = text[start:end]
    outcome = _plan(raw, layout, result, kinds, context)
    edits: list[tuple[int, int, str]] = []
    if outcome.values:
        edits.append((start, end, rewrite_entry(raw, outcome.values)))
    comments: list[str] = []
    if FixKind.COMMENTS in kinds:
        wanted = [
            _comment_line(note, context.encoding)
            for note in _comment_notes(result, outcome.unfixed)
        ]
        comment_edit = _comment_edit(text, lines, start, wanted)
        if comment_edit is not None:
            edits.append(comment_edit)
            comments = wanted
            if not wanted:
                outcome.notes.append(
                    f"the {COMMENT_PREFIX} lines above it no longer apply and were removed"
                )
    entry = EntryFix(
        reference_id=result.reference.id,
        key=result.reference.key,
        line=lines.number(start),
        changes=tuple(outcome.changes),
        comments=tuple(comments),
        notes=tuple(outcome.notes),
    )
    return edits, entry


# --- field changes ------------------------------------------------------------------------------


def _plan(
    raw: str,
    layout: EntryLayout,
    result: CheckResult,
    kinds: frozenset[FixKind],
    context: _Context,
) -> _Outcome:
    """The field values to write into one entry, and the major issues left unfixed."""
    outcome = _Outcome()
    handled: set[FixKind] = set()
    parent = layout.key.lower() in context.crossref_parents
    if result.match is not None and result.verdict is Verdict.MISMATCH:
        work = result.match.work
        for issue in result.major_issues:
            kind = _FIELD_KINDS.get(issue.field)
            if kind is None or kind not in kinds or (kind is FixKind.DOI and parent):
                outcome.unfixed.append(issue)
                continue
            if kind in handled:
                continue
            values = _values_for(kind, layout, result.reference, work, issue, context)
            if not values:
                outcome.unfixed.append(issue)
                continue
            handled.add(kind)
            _add(outcome, raw, layout, kind, values, context)
    suggested = _suggested_doi(result)
    if suggested and FixKind.DOI in kinds and FixKind.DOI not in handled:
        reason = _keep_doi_out(result, parent, year_fixed=FixKind.YEAR in handled)
        if reason:
            outcome.notes.append(f"doi {suggested} was not added: {reason}")
        else:
            _add(
                outcome, raw, layout, FixKind.DOI, [_doi_value(layout, suggested, context)], context
            )
    return outcome


def _keep_doi_out(result: CheckResult, parent: bool, *, year_fixed: bool) -> str | None:
    """Why a suggested DOI must not be written into the entry, if it must not.

    A DOI names one version of a work. When the record is from another year than the one the
    entry cites (another edition of a book, the journal version of a conference paper), its DOI
    would contradict the rest of the entry, unless the year is being corrected too.
    """
    if parent:
        return "other entries cross-reference this one and would inherit it"
    cited = result.reference.year
    if year_fixed or cited is None or result.match is None:
        return None
    work = result.match.work
    years = {*work.years, *([work.year] if work.year is not None else [])}
    if not years:
        return None
    closest = min(years, key=lambda year: (abs(year - cited), year))
    if abs(closest - cited) < 2:
        return None
    return (
        f"the record is from {closest} while the entry says {cited}, so the DOI may belong to "
        "another edition or version"
    )


def _values_for(
    kind: FixKind,
    layout: EntryLayout,
    ref: Reference,
    work: Work,
    issue: Issue,
    context: _Context,
) -> list[tuple[str, str]]:
    """``(field, value)`` pairs that fix a major issue of ``kind``; empty when none can."""
    if kind is FixKind.AUTHORS:
        return _author_values(layout, ref, work)
    if kind is FixKind.YEAR:
        year = work.year
        if year is None and issue.found and issue.found.isdigit():
            year = int(issue.found)
        if year is None:
            return []
        span = layout.field("year") or layout.field("date")
        return [(span.name.lower() if span else "year", str(year))]
    if kind is FixKind.VENUE:
        target = _venue_field(layout)
        return [(target, latex_escape(work.venue))] if target and work.venue else []
    if not work.doi:
        return []
    url = _doi_link_value(layout, ref.doi, work.doi)
    if url is not None and layout.field("doi") is None:
        # The cited DOI is written only as the url's resolver link: the link is what changes.
        return [url]
    values = [_doi_value(layout, work.doi, context)]
    if url is not None:
        values.append(url)
    return values


def _author_values(layout: EntryLayout, ref: Reference, work: Work) -> list[tuple[str, str]]:
    """The record's authors for the ``author`` field, in the citation's style.

    A citation that ends with ``and others`` keeps as many names as it had, then ``others``.
    An entry without an ``author`` field (its authors were read from ``editor``) is not
    changed: the record's authors may not be the book's editors.
    """
    record = list(work.authors)
    if layout.field("author") is None or not record:
        return []
    cited = [author for author in ref.authors if not is_truncation_marker(author)]
    kept = max(len(cited), 1)
    others = ref.authors_truncated and len(record) > kept
    names = record[:kept] if others else record
    return [("author", format_authors(names, initials=cited_initials(cited), others=others))]


def _venue_field(layout: EntryLayout) -> str | None:
    """Where the venue goes: ``journal`` (or biblatex's ``journaltitle``) in an article,
    ``booktitle`` in a conference paper or chapter, else the venue field the entry has."""
    expected = _VENUE_FIELDS_BY_TYPE.get(layout.entry_type.lower(), ())
    for name in expected:
        if layout.field(name) is not None:
            return name
    present = [name for name in _VENUE_FIELDS if layout.field(name) is not None]
    if present:
        return present[0]
    return expected[0] if expected else None


def _doi_value(layout: EntryLayout, doi: str, context: _Context) -> tuple[str, str]:
    """``("doi", value)`` with underscores written the way the file writes them."""
    span = layout.field("doi")
    if span is not None and span.literal is not None:
        escaped = "\\_" in span.literal
    else:
        escaped = context.escaped_doi_underscores
    return "doi", _doi_text(doi, escaped=escaped)


def _doi_text(doi: str, *, escaped: bool) -> str:
    """A DOI as a field value. DOIs are verbatim in the styles that link them, so only braces,
    which would unbalance the entry, are escaped, and underscores when the file does so."""
    text = doi.replace("{", "\\{").replace("}", "\\}")
    return text.replace("_", "\\_") if escaped else text


def _doi_link_value(
    layout: EntryLayout, cited_doi: str | None, new_doi: str
) -> tuple[str, str] | None:
    """A ``url`` that is the resolver link of the cited DOI, pointed at the new DOI."""
    span = layout.field("url")
    if span is None or span.literal is None or cited_doi is None:
        return None
    link = _DOI_URL_RE.fullmatch(span.literal)
    if link is None:
        return None
    written = _LATEX_UNDERSCORE_RE.sub("_", link.group("doi"))
    if normalize_doi(written) != cited_doi:
        return None
    escaped = "\\_" in link.group("doi")
    return "url", link.group("prefix").strip() + _doi_text(new_doi, escaped=escaped)


def _add(
    outcome: _Outcome,
    raw: str,
    layout: EntryLayout,
    kind: FixKind,
    values: Sequence[tuple[str, str]],
    context: _Context,
) -> None:
    """Record the values to write, skipping those already in place."""
    for name, value in values:
        span = layout.field(name)
        old = _written(raw, span) if span is not None else None
        storable = _storable(value, context.encoding)
        if storable is None:
            outcome.notes.append(
                f"{name} was left as it is: the record's value has characters this file's "
                f"encoding ({context.encoding}) cannot store"
            )
            continue
        if old is not None and old == storable:
            continue
        outcome.values[name] = storable
        outcome.changes.append(Change(kind=kind, field=name, old=old, new=storable))
        if span is not None and span.macros:
            macros = ", ".join(span.macros)
            plural = "macro" if len(span.macros) == 1 else "macros"
            outcome.notes.append(
                f"{name} used the @string {plural} {macros}; the literal value was written "
                "in its place"
            )


def _written(raw: str, span: FieldSpan) -> str:
    """A field's value as written, without the delimiters of a single literal."""
    literal = span.literal
    return literal if literal is not None else raw[span.value_start : span.value_end]


def _storable(value: str, encoding: str) -> str | None:
    """``value`` with the characters ``encoding`` cannot store written as LaTeX accents, or
    ``None`` when some character has no LaTeX form either."""
    try:
        value.encode(encoding)
    except UnicodeEncodeError:
        pass
    else:
        return value
    encoder = UnicodeToLatexEncoder(
        non_ascii_only=True, replacement_latex_protection="braces-all", unknown_char_policy="keep"
    )
    pieces: list[str] = []
    for char in value:
        try:
            char.encode(encoding)
        except UnicodeEncodeError:
            char = encoder.unicode_to_latex(char)
        pieces.append(char)
    converted = "".join(pieces)
    try:
        converted.encode(encoding)
    except UnicodeEncodeError:
        return None
    return converted


# --- comments -----------------------------------------------------------------------------------


def _comment_notes(result: CheckResult, unfixed: Sequence[Issue]) -> list[str]:
    """What the ``% CiteVet:`` lines above the entry say, one line each."""
    notes: list[str] = []
    label = _VERDICT_NOTES.get(result.verdict)
    if label is not None:
        summary = _lowered(collapse_ws(result.summary))
        text = summary if summary.startswith(label) else f"{label}: {summary}"
        extra = [
            _lowered(issue_text(issue))
            for issue in result.major_issues
            if new_information(issue, result.summary)
        ]
        notes.append("; ".join([text, *extra]))
    elif unfixed:
        notes.append("mismatch: " + "; ".join(_lowered(issue_text(issue)) for issue in unfixed))
    if Flag.RETRACTED in result.flags and result.match is not None:
        link = work_url(result.match.work)
        notes.append(f"retracted: {link}" if link else "retracted")
    if Flag.DUPLICATE in result.flags and result.duplicate_of:
        notes.append(f"duplicate of {result.duplicate_of}")
    if Flag.PUBLISHED_VERSION in result.flags and result.published_version:
        notes.append(f"published version: {doi_url(result.published_version)}")
    return notes


def _lowered(text: str) -> str:
    """``text`` with its first word in lower case when it is merely capitalised, so it reads
    on after a label: "Not found in ..." → "not found in ...", while "DOI ..." stays."""
    word = text.split(" ", 1)[0]
    if word[:1].isupper() and word[1:] == word[1:].lower():
        return text[:1].lower() + text[1:]
    return text


def _comment_line(note: str, encoding: str) -> str:
    """One comment line, safe to put between entries.

    BibTeX ignores text between entries but starts reading an entry at any ``@``, so ``@`` is
    spelled out; control characters and line breaks are removed.
    """
    text = collapse_ws(printable(note)).replace("@", "(at)")
    text = text.encode(encoding, "replace").decode(encoding)
    return f"{COMMENT_PREFIX} {text}"


def _comment_edit(
    text: str, lines: _Lines, start: int, comments: Sequence[str]
) -> tuple[int, int, str] | None:
    """The edit that puts ``comments`` above the entry at ``start``, replacing CiteVet's
    earlier comment lines there; ``None`` when the lines are already as wanted."""
    number = lines.number(start)
    line_start = lines.start(number)
    indent = text[line_start:start]
    newline = lines.ending(number) or (lines.ending(number - 1) if number > 1 else "") or "\n"
    if indent.strip():
        # The entry starts after other text on its line; comments go on lines of their own.
        if not comments:
            return None
        return start, start, "".join(f"{newline}{line}" for line in comments) + newline
    region = line_start
    above = number - 1
    while above >= 1 and _OWN_COMMENT_RE.match(lines.content(above)):
        region = lines.start(above)
        above -= 1
    block = "".join(f"{indent}{line}{newline}" for line in comments)
    if text[region:line_start] == block:
        return None
    return region, line_start, block


# --- summaries and diffs ------------------------------------------------------------------------


def summary_lines(result: FixResult) -> list[str]:
    """One line per change, comment and note, each naming its entry and line (the result's
    warnings are not included)."""
    lines: list[str] = []
    for entry in result.entries:
        where = entry.key or entry.reference_id
        if entry.line is not None:
            where = f"{where} (line {entry.line})"
        lines.extend(f"{where}: {change.describe()}" for change in entry.changes)
        lines.extend(
            f"{where}: comment: {comment.removeprefix(COMMENT_PREFIX).strip()}"
            for comment in entry.comments
        )
        lines.extend(f"{where}: {note}" for note in entry.notes)
    return lines


def unified_diff(before: str, after: str, name: str, *, context: int = 3) -> str:
    """A unified diff from ``a/<name>`` to ``b/<name>``, empty when the texts are equal.

    Lines keep their own line breaks, so a CRLF file gives a diff that applies to it, and a
    last line without a line break is marked the way ``diff`` marks it.
    """
    diff = difflib.unified_diff(
        split_lines(before), split_lines(after), f"a/{name}", f"b/{name}", n=context
    )
    return "".join(
        line if line.endswith(("\n", "\r")) else f"{line}\n\\ No newline at end of file\n"
        for line in diff
    )


# --- files --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BibFile:
    """A .bib file read for fixing, with what is needed to write it back the same way."""

    data: bytes
    """The file's bytes as read."""
    text: str
    encoding: str
    """The codec that writes ``text`` back: ``utf-8``, ``utf-16-le``, ``utf-16-be`` or
    ``latin-1``."""
    bom: bytes = b""
    """The byte-order mark the file starts with, if any."""
    warnings: tuple[str, ...] = ()

    def encode(self, text: str) -> bytes:
        """``text`` as the file's bytes: same encoding, same byte-order mark."""
        return self.bom + text.encode(self.encoding)


def read_bib_file(path: str | os.PathLike[str]) -> BibFile:
    """Read a .bib file for fixing.

    Decodes like :func:`citevet.extract.bib.load_bib` (UTF-8 with or without a byte-order mark,
    UTF-16 with one, else Latin-1 with a warning) and remembers how, so the fixed file is
    written in the same encoding. Raises :class:`~citevet.errors.InputError` when the file
    cannot be read, is larger than 10 MB or is not text.
    """
    source = Path(path)
    try:
        if source.stat().st_size > MAX_FILE_BYTES:
            raise InputError(f"{source.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
        data = source.read_bytes()
    except OSError as exc:
        raise InputError(f"Cannot read {source.name}: {exc.strerror or exc}") from exc
    decoded = _decode(data, source.name)
    if "\x00" in decoded.text:
        raise InputError(f"{source.name} is not a text file.")
    return decoded


def _decode(data: bytes, name: str) -> BibFile:
    for bom, encoding in ((codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be")):
        if data.startswith(bom):
            with contextlib.suppress(UnicodeDecodeError):
                return BibFile(data, data[len(bom) :].decode(encoding), encoding, bom)
    bom = codecs.BOM_UTF8 if data.startswith(codecs.BOM_UTF8) else b""
    try:
        return BibFile(data, data[len(bom) :].decode("utf-8"), "utf-8", bom)
    except UnicodeDecodeError:
        warning = f"{name} is not valid UTF-8, so it was read and is written as Latin-1."
        return BibFile(data, data.decode("latin-1"), "latin-1", warnings=(warning,))


def backup_path(path: Path) -> Path:
    """Where ``--in-place`` keeps the original: ``refs.bib`` → ``refs.bib.bak``."""
    return path.with_name(f"{path.name}.bak")


def write_atomically(path: Path, data: bytes) -> None:
    """Replace ``path`` with ``data`` in one step, keeping its permissions.

    The bytes go to a temporary file next to it first, so an interrupted write never leaves a
    half-written file. Raises :class:`OSError` when the file cannot be written.
    """
    handle, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        with contextlib.suppress(OSError):
            temporary.chmod(path.stat().st_mode & 0o7777)
        temporary.replace(path)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise
