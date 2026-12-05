"""The terminal report: a totals heading, then every entry with the problems first.

On consoles at least 100 columns wide the entries form a table (entry and line, verdict,
title, details); narrower consoles, including output piped at the default 80 columns, get the
same content as a list with one heading line per entry, which keeps long links and summaries
readable instead of squeezing them into thin columns.

Entries that need attention carry the full story (summary, major issues, flags, evidence
link) and are followed by a blank line; verified entries are kept to a few lines. Text from the
input and from records is shown exactly as written: it never goes through rich markup, and
control characters are dropped so it cannot drive the terminal.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from rich import box
from rich.console import Console, Group, OverflowMethod
from rich.style import Style
from rich.table import Table
from rich.text import Text

from citevet.models import CheckResult, Report, Severity
from citevet.report.labels import (
    VERDICT_LABELS,
    attempt_text,
    duration_text,
    evidence_url,
    flag_counts,
    flag_labels,
    issue_text,
    issues_in_order,
    line_number,
    needs_attention,
    new_information,
    ordered,
    plural,
    printable,
    source_label,
    title_text,
    verdict_counts,
)

__all__ = ["TABLE_MIN_WIDTH", "render"]

TABLE_MIN_WIDTH = 100
"""Consoles narrower than this get the list layout instead of the table."""
_TITLE_LIMIT = 90
_INDENT = 2
_MIN_WRAP = 20


def render(
    report: Report, console: Console, *, show_verified: bool = True, verbose: bool = False
) -> None:
    """Print ``report`` to ``console``.

    ``show_verified=False`` leaves out verified entries that need no attention (retracted and
    duplicate entries are always shown). ``verbose`` adds minor notes and every source request.
    """
    _print(console, _wrap(_heading(report), console))
    results = [
        result for result in ordered(report.results) if show_verified or needs_attention(result)
    ]
    if results and console.width >= TABLE_MIN_WIDTH:
        console.print(_table(results, verbose=verbose))
    elif results:
        console.print()
        for result in results:
            _print(console, _listing(result, console, verbose=verbose))
    elif report.results:
        _print(console, [Text("Nothing needs attention.", style="green")])
    notes: list[Text] = []
    hidden = len(report.results) - len(results)
    if hidden:
        notes.append(Text(f"{plural(hidden, 'verified entry', 'verified entries')} not shown."))
    notes.extend(_warning(warning) for warning in report.warnings)
    if verbose and report.stats.sources:
        notes.append(_source_stats(report))
    for note in notes:
        _print(console, _wrap(note, console))


def _text(
    value: str,
    style: str | Style = "",
    *,
    no_wrap: bool | None = None,
    overflow: OverflowMethod | None = None,
) -> Text:
    """A :class:`Text` for data from the input or a record: no markup, no control characters."""
    return Text(printable(value), style=style, no_wrap=no_wrap, overflow=overflow)


def _print(console: Console, lines: Iterable[Text]) -> None:
    # Lines arrive wrapped to the console width already; printing each with no_wrap keeps
    # rich from wrapping again and from losing a line's own overflow setting.
    for line in lines:
        console.print(line, no_wrap=True, overflow="ellipsis")


def _wrap(text: Text, console: Console, indent: int = 0) -> list[Text]:
    """``text`` wrapped to the console width without trailing spaces, then indented."""
    lines: list[Text] = []
    for line in text.wrap(console, max(console.width - indent, _MIN_WRAP)):
        line.rstrip()
        lines.append(Text(" " * indent) + line if indent else line)
    return lines


def _heading(report: Report) -> Text:
    heading = Text()
    if report.input:
        heading.append(printable(report.input), style="bold")
        heading.append(": ")
    heading.append(f"{plural(len(report.results), 'reference')} checked")
    if report.stats.seconds:
        heading.append(f" in {duration_text(report.stats.seconds)}")
    for position, (verdict, phrase) in enumerate(verdict_counts(report)):
        heading.append(" · " if position else "\n", style="dim")
        label = VERDICT_LABELS[verdict]
        heading.append(f"{label.symbol} {phrase}", style=label.style)
    flags = flag_counts(report)
    if flags:
        heading.append("\nFlags: ")
        heading.append(" · ".join(phrase for _, phrase in flags))
    return heading


def _table(results: Sequence[CheckResult], *, verbose: bool) -> Table:
    table = Table(box=box.SIMPLE_HEAD, expand=True, header_style="bold", pad_edge=False)
    table.add_column("Entry", max_width=24, overflow="fold")
    table.add_column("Verdict", no_wrap=True)
    table.add_column("Title", ratio=1, min_width=12)
    table.add_column("Details", ratio=2, min_width=24, overflow="fold")
    for position, result in enumerate(results):
        attention = needs_attention(result)
        entry = _text(result.reference.id, "bold")
        line = line_number(result.reference)
        if line is not None:
            entry.append(f"\nline {line}", style="dim")
        # Problem rows are tall, so a blank line follows each one; verified rows stay packed.
        # The details are a group so that each line keeps its own wrapping.
        table.add_row(
            entry,
            _verdict(result),
            _title(result, compact=not attention),
            Group(*_details(result, verbose=verbose)),
            end_section=attention and position < len(results) - 1,
        )
    return table


def _listing(result: CheckResult, console: Console, *, verbose: bool) -> list[Text]:
    """One entry as a heading line (verdict, key, line, title) over indented details."""
    heading = _verdict(result)
    heading.append("  ")
    heading.append(printable(result.reference.id), style="bold")
    line = line_number(result.reference)
    if line is not None:
        heading.append(f"  line {line}", style="dim")
    title = title_text(result.reference, _TITLE_LIMIT)
    if title:
        heading.append(f"  {printable(title)}", style="italic")
    heading.no_wrap = True
    heading.overflow = "ellipsis"
    lines = _wrap(heading, console)
    for detail in _details(result, verbose=verbose):
        lines.extend(_wrap(detail, console, _INDENT))
    if needs_attention(result):
        lines.append(Text())
    return lines


def _verdict(result: CheckResult) -> Text:
    label = VERDICT_LABELS.get(result.verdict)
    if label is None:
        return _text(str(result.verdict))
    return Text(str(label), style=label.style)


def _title(result: CheckResult, *, compact: bool) -> Text:
    """The cited title; kept to one line on rows that need no attention."""
    title = title_text(result.reference, _TITLE_LIMIT)
    if title is None:
        return Text("(no title)", style="dim italic")
    return _text(title, "italic", no_wrap=compact, overflow="ellipsis")


def _details(result: CheckResult, *, verbose: bool) -> list[Text]:
    """Summary, issues, flags, evidence link and (verbose) source requests, one per line."""
    lines: list[Text] = []
    if result.summary:
        lines.append(_text(result.summary))
    for issue in issues_in_order(result.issues):
        major = issue.severity is Severity.MAJOR
        # Mismatch summaries already state the first major issue.
        if major and new_information(issue, result.summary):
            lines.append(_text(f"• {issue_text(issue)}", "yellow"))
        elif not major and verbose:
            lines.append(_text(f"· {issue_text(issue)}", "dim"))
    lines.extend(_text(str(flag), flag.style) for flag in flag_labels(result))
    url = evidence_url(result)
    if url:
        # Folded rather than cut: a shortened link is no use to anyone. The style is built
        # directly because a style string would have to parse whatever the URL contains.
        link = Style(color="blue", link=printable(url))
        lines.append(_text(url, link, overflow="fold"))
    if verbose:
        lines.extend(_text(f"↳ {attempt_text(attempt)}", "dim") for attempt in result.attempts)
    return lines


def _warning(message: str) -> Text:
    text = Text("Warning: ", style="bold yellow")
    text.append(printable(message))
    return text


def _source_stats(report: Report) -> Text:
    parts: list[str] = []
    for name, stats in report.stats.sources.items():
        extras: list[str] = []
        if stats.cache_hits:
            extras.append(f"{stats.cache_hits} cached")
        if stats.errors:
            extras.append(plural(stats.errors, "error"))
        if stats.unavailable:
            extras.append(f"unavailable: {stats.unavailable}")
        part = f"{source_label(name)}: {plural(stats.requests, 'request')}"
        parts.append(f"{part} ({', '.join(extras)})" if extras else part)
    text = Text("Sources: ", style="bold")
    text.append(printable("; ".join(parts)))
    return text
