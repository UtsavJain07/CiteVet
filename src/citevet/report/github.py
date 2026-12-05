"""GitHub Actions output: annotations on the entries that need fixing, and a job summary.

``citevet check refs.bib --format github`` prints workflow commands, which the Actions runner
turns into annotations shown next to the entry's lines in a pull request:

- an error for every entry that matches ``--fail-on``;
- a warning for every other entry a person should look at: not found, incomplete, a major
  issue, retracted or listed twice;
- a notice where CiteVet only has a suggestion: a DOI to add, or the published version of a
  cited preprint;
- for a LaTeX source checked with the claim check, a warning on the line of every citing
  sentence that the cited abstract does not support (an error when ``--fail-on`` names
  ``not_supported``).

The entries of a LaTeX source sit in its ``.bib`` files (or in the ``\\bibitem`` entries of
its source), whose paths their locations give relative to the main file's folder; a ``.bib``
file named with ``--bib`` holds them all.

A notice with the totals comes first. GitHub shows at most :data:`ANNOTATION_LIMIT`
annotations of each level per step (and 50 per job) and leaves the rest in the step's log, so
errors come before warnings and notices, each with the problems first as in every report.
An annotation needs a line in a file: entries read from a PDF or from standard input get none.

:func:`write_step_files` appends the Markdown report (problems first, verified entries folded)
to the job summary when ``GITHUB_STEP_SUMMARY`` is set, with a note on what the annotations
could not show, and sets the step outputs ``checked`` and ``problems`` when ``GITHUB_OUTPUT``
is set.

Everything printed may come from other people's files or from remote records, so control
characters are removed and the rest is escaped the way the runner expects: a newline in a
title cannot start a new workflow command, and ``:`` or ``,`` cannot end a property early.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlsplit

from citevet.models import CheckResult, ClaimCheck, ClaimLabel, Flag, Report, Severity, Verdict
from citevet.report.labels import (
    CLAIM_LABELS,
    VERDICT_LABELS,
    claim_summary,
    evidence_url,
    flag_counts,
    flag_labels,
    issue_text,
    issues_in_order,
    llm_assistance,
    new_information,
    ordered,
    plural,
    printable,
    verdict_counts,
)
from citevet.report.markdown import escape, to_markdown
from citevet.text import collapse_ws, truncate

__all__ = [
    "ANNOTATION_LIMIT",
    "SUMMARY_LIMIT",
    "Annotation",
    "Level",
    "annotate",
    "annotation_level",
    "annotation_path",
    "escape_data",
    "escape_property",
    "step_outputs",
    "step_summary",
    "to_github",
    "write_step_files",
]

logger = logging.getLogger(__name__)

ANNOTATION_LIMIT = 10
"""Annotations of each level (error, warning, notice) that GitHub shows for one step."""

SUMMARY_LIMIT = 1024 * 1024
"""Bytes of job summary GitHub accepts from one step; a larger summary is dropped entirely."""

_LINE_LIMIT = 500
"""Longest line of an annotation message, in characters."""


class Level(StrEnum):
    """Annotation levels, from the one that fails the check to the one that only informs."""

    ERROR = "error"
    WARNING = "warning"
    NOTICE = "notice"


_LEVEL_ORDER = {Level.ERROR: 0, Level.WARNING: 1, Level.NOTICE: 2}
_WARNING_VERDICTS = frozenset({Verdict.MISMATCH, Verdict.NOT_FOUND, Verdict.INCOMPLETE})
_WARNING_FLAGS = frozenset({Flag.RETRACTED, Flag.DUPLICATE})
_FLAG_WORDS = {
    Flag.RETRACTED: "retracted",
    Flag.DUPLICATE: "duplicate",
    Flag.PUBLISHED_VERSION: "published version available",
    Flag.DOI_SUGGESTED: "DOI available",
}


def escape_data(text: str) -> str:
    """``text`` as the message of a workflow command: ``%``, CR and LF percent-encoded."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def escape_property(text: str) -> str:
    """``text`` as a property value of a workflow command: like a message, and ``:`` and ``,``
    percent-encoded too, as they separate properties."""
    return escape_data(text).replace(":", "%3A").replace(",", "%2C")


@dataclass(frozen=True, slots=True)
class Annotation:
    """One annotation on the lines of an entry. ``message`` may have several lines."""

    level: Level
    file: str
    line: int
    end_line: int
    title: str
    message: str

    def command(self) -> str:
        """The workflow command that creates the annotation, on one line, without control
        characters (the log viewer would act on escape sequences)."""
        properties = ",".join(
            (
                f"file={escape_property(printable(self.file))}",
                f"line={self.line}",
                f"endLine={self.end_line}",
                f"title={escape_property(printable(self.title))}",
            )
        )
        return f"::{self.level.value} {properties}::{escape_data(printable(self.message))}"


def annotation_level(result: CheckResult, fail_on: Collection[str]) -> Level | None:
    """How an entry is annotated: an error when it matches ``fail_on``, a warning when a person
    should look at it, a notice for a suggestion, or ``None`` when there is nothing to say.
    Claims are annotated on their own lines (see :func:`claim_level`), not on the entry."""
    if result.entry_fails(fail_on):
        return Level.ERROR
    if (
        result.verdict in _WARNING_VERDICTS
        or result.major_issues
        or _WARNING_FLAGS.intersection(result.flags)
    ):
        return Level.WARNING
    if result.flags:
        return Level.NOTICE
    return None


def claim_level(claim: ClaimCheck, fail_on: Collection[str]) -> Level | None:
    """How a claim is annotated: an error when its label is in ``fail_on``, a warning when the
    abstract does not support the sentence, else ``None``."""
    if claim.label.value in fail_on:
        return Level.ERROR
    if claim.label is ClaimLabel.NOT_SUPPORTED:
        return Level.WARNING
    return None


@dataclass(frozen=True, slots=True)
class _Places:
    """Which file each annotation goes in, as GitHub names it."""

    file: str | None
    """The input, for entries of anything but a LaTeX source."""
    folder: Path | None = None
    """For a LaTeX source: the main file's folder, as given on the command line."""
    bib_file: str | None = None
    """For a LaTeX source checked against ``--bib``: that file."""
    workspace: str | None = None

    def entry(self, result: CheckResult) -> str | None:
        if self.folder is None:
            return self.file
        if self.bib_file is not None:
            return self.bib_file
        location = result.reference.location
        if location is None or not location.file:
            return None
        return annotation_path(self.folder / location.file, self.workspace)

    def claim(self, claim: ClaimCheck) -> str | None:
        location = claim.location
        if self.folder is None or location is None or not location.file:
            return None
        if location.page is not None or location.line is None or location.line < 1:
            return None
        return annotation_path(self.folder / location.file, self.workspace)


def _places(
    path: str | os.PathLike[str] | None,
    workspace: str | None,
    latex: bool,
    bib_path: str | os.PathLike[str] | None,
) -> _Places:
    file = annotation_path(path, workspace) if path is not None else None
    if not latex or path is None:
        return _Places(file)
    bib_file = annotation_path(bib_path, workspace) if bib_path is not None else None
    return _Places(file, Path(os.fspath(path)).parent, bib_file, workspace)


def annotation_path(path: str | os.PathLike[str], workspace: str | None = None) -> str:
    """The file name annotations carry, with forward slashes.

    GitHub matches it against the repository, so a file inside ``workspace`` (the checkout,
    ``GITHUB_WORKSPACE``) is named relative to it, wherever the command ran from; any other
    path is kept as given.
    """
    text = os.fspath(path)
    if workspace:
        # Lexical paths, as given: following symlinks could name another file.
        here = Path.cwd()
        try:
            relative: str | None = os.path.relpath(
                os.path.normpath(here / text), os.path.normpath(here / workspace)
            )
        except ValueError:
            # On Windows, a path on another drive has no relative form.
            relative = None
        if relative and relative != os.pardir and not relative.startswith(os.pardir + os.sep):
            text = relative
    return Path(text).as_posix()


def annotate(
    report: Report,
    *,
    file: str | None,
    fail_on: Collection[str],
    folder: str | os.PathLike[str] | None = None,
    bib_file: str | None = None,
    workspace: str | None = None,
) -> list[Annotation]:
    """The annotations for the entries of ``report``, read from ``file``.

    Errors come first, then warnings, then notices, each in report order (problems first).
    Without a file, or for entries without a line in it, there is nothing to annotate.

    For a LaTeX source, ``folder`` is the main file's folder as given on the command line:
    entries sit in the files their locations name relative to it, or all in ``bib_file`` (the
    ``--bib`` file, as annotations name it) when given, and claims the cited abstract does not
    support are annotated at their citing lines. ``workspace`` is as for
    :func:`annotation_path`.
    """
    places = _Places(file, Path(folder) if folder is not None else None, bib_file, workspace)
    return _annotate(report, places, fail_on)


def _annotate(report: Report, places: _Places, fail_on: Collection[str]) -> list[Annotation]:
    if places.file is None:
        return []
    found: list[Annotation] = []
    for result in ordered(report.results):
        level = annotation_level(result, fail_on)
        lines = _lines(result)
        file = places.entry(result)
        if level is not None and lines is not None and file is not None:
            start, end = lines
            found.append(Annotation(level, file, start, end, _title(result), _message(result)))
        for claim in result.claims:
            claim_file = places.claim(claim)
            level = claim_level(claim, fail_on)
            if level is None or claim_file is None or claim.location is None:
                continue
            line = claim.location.line or 1
            found.append(
                Annotation(
                    level,
                    claim_file,
                    line,
                    line,
                    _claim_title(claim),
                    _claim_message(result, claim),
                )
            )
    # A stable sort keeps the report order within each level.
    found.sort(key=lambda annotation: _LEVEL_ORDER[annotation.level])
    return found


def to_github(
    report: Report,
    *,
    path: str | os.PathLike[str] | None,
    fail_on: Collection[str],
    workspace: str | None = None,
    latex: bool = False,
    bib_path: str | os.PathLike[str] | None = None,
) -> str:
    """The workflow commands for standard output: the totals notice, then the annotations.

    ``path`` is the input file as given on the command line (``None`` for standard input).
    ``latex`` says it is a LaTeX source, whose entries sit in its bibliography files (in
    ``bib_path``, the ``--bib`` file as given, when there is one) and whose claims are
    annotated at their citing lines.
    """
    places = _places(path, workspace, latex, bib_path)
    found = _annotate(report, places, fail_on)
    unannotated = _to_annotate(report, fail_on) - _entries_annotated(found)
    lines = [_totals(report, places.file or report.input, fail_on, unannotated)]
    lines.extend(annotation.command() for annotation in found)
    return "\n".join(lines) + "\n"


def step_summary(
    report: Report,
    *,
    path: str | os.PathLike[str] | None,
    fail_on: Collection[str],
    show_verified: bool = True,
    workspace: str | None = None,
    latex: bool = False,
    bib_path: str | os.PathLike[str] | None = None,
) -> str:
    """The job summary for one input: the Markdown report under the file's path, followed by
    a note when GitHub will not show every annotation or some entries could not be annotated.
    ``latex`` and ``bib_path`` are as for :func:`to_github`.
    """
    places = _places(path, workspace, latex, bib_path)
    file = places.file
    titled = report.model_copy(update={"input": file}) if file is not None else report
    parts = [to_markdown(titled, show_verified=show_verified).rstrip("\n")]
    found = _annotate(report, places, fail_on)
    levels = Counter(annotation.level for annotation in found)
    over = [
        plural(levels[level], level.value) for level in Level if levels[level] > ANNOTATION_LIMIT
    ]
    if over:
        parts.append(
            f"**Note:** GitHub shows at most {ANNOTATION_LIMIT} annotations of each level per "
            f"step, and this check raised {' and '.join(over)}. Every entry is in the report "
            "above, and every annotation is in the step's log."
        )
    unannotated = _to_annotate(report, fail_on) - _entries_annotated(found)
    if unannotated:
        were = "has" if unannotated == 1 else "have"
        parts.append(
            f"**Note:** {plural(unannotated, 'entry', 'entries')} to look at {were} no line in "
            "a file to annotate (references read from a PDF or from standard input); the "
            "report above lists them."
        )
    claims = sum(
        1 for result in report.results for claim in result.claims if claim_level(claim, fail_on)
    ) - (len(found) - _entries_annotated(found))
    if claims:
        were = "has" if claims == 1 else "have"
        parts.append(
            f"**Note:** {plural(claims, 'claim')} to look at {were} no line in a file to "
            "annotate (citing sentences read from a PDF); the report above lists them."
        )
    return "\n\n".join(parts) + "\n"


def step_outputs(report: Report, *, fail_on: Collection[str]) -> dict[str, int]:
    """The step outputs: references checked, and entries that match ``fail_on``."""
    return {"checked": len(report.results), "problems": len(report.failing(fail_on))}


def write_step_files(
    report: Report,
    *,
    path: str | os.PathLike[str] | None,
    fail_on: Collection[str],
    show_verified: bool = True,
    environ: Mapping[str, str],
    latex: bool = False,
    bib_path: str | os.PathLike[str] | None = None,
) -> None:
    """Append the job summary and the step outputs to the files the runner names in
    ``environ`` (``GITHUB_STEP_SUMMARY``, ``GITHUB_OUTPUT``); nothing happens outside Actions.

    Both files are only ever appended to: one step may check several files, and other tools
    write to them too. A file that cannot be written is logged and skipped, since the
    annotations are already out.
    """
    workspace = environ.get("GITHUB_WORKSPACE") or None
    summary = environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        _write_summary(
            Path(summary),
            report,
            path=path,
            fail_on=fail_on,
            show_verified=show_verified,
            workspace=workspace,
            latex=latex,
            bib_path=bib_path,
        )
    outputs = environ.get("GITHUB_OUTPUT")
    if outputs:
        values = step_outputs(report, fail_on=fail_on)
        text = "".join(f"{name}={value}\n" for name, value in values.items())
        _append(Path(outputs), text, "step outputs")


def _write_summary(
    file: Path,
    report: Report,
    *,
    path: str | os.PathLike[str] | None,
    fail_on: Collection[str],
    show_verified: bool,
    workspace: str | None,
    latex: bool,
    bib_path: str | os.PathLike[str] | None,
) -> None:
    """Append the summary, shortened when it would push the step past GitHub's size limit:
    first without the verified entries, then down to a pointer to the log."""
    try:
        used = file.stat().st_size
    except OSError:
        used = 0
    room = SUMMARY_LIMIT - used

    def summary(*, verified: bool) -> str:
        return step_summary(
            report,
            path=path,
            fail_on=fail_on,
            show_verified=verified,
            workspace=workspace,
            latex=latex,
            bib_path=bib_path,
        )

    text = summary(verified=show_verified)
    if show_verified and len(text.encode()) > room:
        text = summary(verified=False)
    if len(text.encode()) > room:
        name = annotation_path(path, workspace) if path is not None else report.input
        heading = f"## CiteVet report: {escape(name)}" if name else "## CiteVet report"
        text = (
            f"{heading}\n\nThe report is too large for the job summary, which GitHub limits to "
            "1 MiB per step. The annotations are in the step's log, and `--format markdown "
            "--output report.md` writes the whole report to a file.\n"
        )
    # A blank line keeps this report apart from whatever the step wrote before it.
    _append(file, ("\n" if used else "") + text, "job summary")


def _append(file: Path, text: str, what: str) -> None:
    try:
        with file.open("a", encoding="utf-8") as handle:
            handle.write(text)
    except OSError as exc:
        logger.warning("Could not write the %s to %s: %s", what, file, exc.strerror or exc)


def _to_annotate(report: Report, fail_on: Collection[str]) -> int:
    """Entries that deserve an annotation, whether or not they have a line for it."""
    return sum(1 for result in report.results if annotation_level(result, fail_on) is not None)


def _entries_annotated(found: Collection[Annotation]) -> int:
    """How many of ``found`` annotate entries rather than claims."""
    return sum(1 for annotation in found if not annotation.title.startswith(_CLAIM_TITLE))


def _lines(result: CheckResult) -> tuple[int, int] | None:
    """The first and last line of the entry in its file, or ``None`` when it has none.

    References from a PDF are located by page; a line there would not be a line of the file.
    """
    location = result.reference.location
    if location is None or location.page is not None:
        return None
    start = location.line
    if start is None or start < 1:
        return None
    end = location.end_line
    return (start, end) if end is not None and end >= start else (start, start)


def _title(result: CheckResult) -> str:
    """``CiteVet: Mismatch``, with the flags when there are any:
    ``CiteVet: Verified (retracted, DOI available)``."""
    title = f"CiteVet: {VERDICT_LABELS[result.verdict].text}"
    flags = [_FLAG_WORDS[label.flag] for label in flag_labels(result)]
    return f"{title} ({', '.join(flags)})" if flags else title


_CLAIM_TITLE = "CiteVet: claim "


def _claim_title(claim: ClaimCheck) -> str:
    """``CiteVet: claim not supported``."""
    return _CLAIM_TITLE + CLAIM_LABELS[claim.label].text.lower()


def _claim_message(result: CheckResult, claim: ClaimCheck) -> str:
    """The entry key and the reason, the quote from the abstract, the citing sentence and the
    evidence link, one per line."""
    lines = [f"{result.reference.id}: {claim.reason}"]
    if claim.quote:
        lines.append(f"Abstract: “{claim.quote}”")
    lines.append(f"Sentence: {claim.sentence}")
    url = evidence_url(result)
    if url and _is_http(url):
        lines.append(f"Evidence: {url}")
    return "\n".join(truncate(collapse_ws(printable(line)), _LINE_LIMIT) for line in lines)


def _message(result: CheckResult) -> str:
    """The entry key and summary, the major issues the summary does not state, the flags,
    what a language model contributed and the evidence link, one per line."""
    summary = result.summary
    lines = [f"{result.reference.id}: {summary}" if summary else result.reference.id]
    lines.extend(
        issue_text(issue)
        for issue in issues_in_order(result.issues)
        # Mismatch summaries already state the first major issue.
        if issue.severity is Severity.MAJOR and new_information(issue, summary)
    )
    lines.extend(str(label) for label in flag_labels(result))
    assistance = llm_assistance(result)
    if assistance:
        lines.append(assistance)
    url = evidence_url(result)
    if url and _is_http(url):
        lines.append(f"Evidence: {url}")
    return "\n".join(truncate(collapse_ws(printable(line)), _LINE_LIMIT) for line in lines)


def _is_http(url: str) -> bool:
    """Whether ``url`` is an http(s) link; a record's ``javascript:`` link is left out."""
    try:
        return urlsplit(url.strip()).scheme.lower() in ("http", "https")
    except ValueError:
        return False


def _totals(report: Report, name: str | None, fail_on: Collection[str], unannotated: int) -> str:
    """The notice with the totals, e.g. ``10 references checked: 1 mismatch · 5 verified``."""
    text = f"{plural(len(report.results), 'reference')} checked"
    counts = verdict_counts(report)
    if counts:
        text += ": " + " · ".join(phrase for _, phrase in counts)
    flags = flag_counts(report)
    if flags:
        text += "; flags: " + " · ".join(phrase for _, phrase in flags)
    claims = claim_summary(report)
    if claims:
        text += f"; {claims}"
    failing = len(report.failing(fail_on))
    if failing:
        listed = ",".join(sorted(fail_on))
        text += f"; {plural(failing, 'entry', 'entries')} matched --fail-on {listed}"
    if unannotated:
        were = "has" if unannotated == 1 else "have"
        text += (
            f"; {plural(unannotated, 'entry', 'entries')} to look at {were} no line to "
            "annotate (see the job summary)"
        )
    title = f"CiteVet: {name}" if name else "CiteVet"
    return f"::notice title={escape_property(printable(title))}::{escape_data(printable(text))}"
