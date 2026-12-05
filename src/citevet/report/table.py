"""The terminal report: a totals heading, then every entry with the problems first.

On consoles at least 100 columns wide the entries form a table (entry and where it is in the
input, verdict, title, details); narrower consoles, including output piped at the default 80
columns, get the same content as a list with one heading line per entry, which keeps long links
and summaries readable instead of squeezing them into thin columns.

Entries that need attention carry the full story (summary, major issues, flags, evidence
link) and are followed by a blank line; verified entries are kept to a few lines. A result a
language model helped with says so. With the claim check on, the heading counts the claims,
every entry lists the citing sentences its abstract does not support, and ``verbose`` lists
all of its claims with the quote and the reason. Text from the input and from records is
shown exactly as written: it never goes through rich markup, and control characters are
dropped so it cannot drive the terminal. Evidence links become clickable terminal links only
for http(s) URLs; any other scheme a record carries is shown as plain text.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from urllib.parse import urlsplit

from rich import box
from rich.console import Console, Group, OverflowMethod
from rich.style import Style
from rich.table import Table
from rich.text import Text

from citevet.models import CheckResult, ClaimCheck, ClaimLabel, Report, Severity
from citevet.report.labels import (
    CLAIM_LABELS,
    VERDICT_LABELS,
    agent_step_text,
    attempt_text,
    claim_location_text,
    claim_summary,
    claims_in_order,
    claims_note,
    duration_text,
    evidence_url,
    flag_counts,
    flag_labels,
    issue_text,
    issues_in_order,
    llm_assistance,
    llm_note,
    location_text,
    needs_attention,
    new_information,
    ordered,
    plural,
    printable,
    source_label,
    title_text,
    verdict_counts,
)
from citevet.text import collapse_ws, truncate

__all__ = ["TABLE_MIN_WIDTH", "render"]

TABLE_MIN_WIDTH = 100
"""Consoles narrower than this get the list layout instead of the table."""
_TITLE_LIMIT = 90
_SENTENCE_LIMIT = 240
_INDENT = 2
_MIN_WRAP = 20


def render(
    report: Report, console: Console, *, show_verified: bool = True, verbose: bool = False
) -> None:
    """Print ``report`` to ``console``.

    ``show_verified=False`` leaves out verified entries that need no attention (retracted and
    duplicate entries are always shown). ``verbose`` adds minor notes, every claim, every
    source request, the recovery agent's steps and the run's use of each source and of the
    language model.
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
    stats = report.stats
    if verbose and (stats.llm_calls or stats.llm_cache_hits or stats.llm_unavailable):
        note = Text("Language model: ", style="bold")
        note.append(printable(llm_note(stats)))
        notes.append(note)
    if verbose and (stats.claims or stats.claim_llm_calls or stats.claims_unavailable):
        note = Text("Claim check: ", style="bold")
        note.append(printable(claims_note(stats)))
        notes.append(note)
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
    claims = claim_summary(report)
    if claims:
        heading.append(f"\n{claims}")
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
        where = location_text(result.reference)
        if where is not None:
            entry.append(f"\n{where}", style="dim")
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
    """One entry as a heading line (verdict, key, line or page, title) over indented details."""
    heading = _verdict(result)
    heading.append("  ")
    heading.append(printable(result.reference.id), style="bold")
    where = location_text(result.reference)
    if where is not None:
        heading.append(f"  {where}", style="dim")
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
    """Summary, issues, flags, language-model help, evidence link and (verbose) source
    requests and recovery steps, one per line."""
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
    assistance = llm_assistance(result)
    if assistance:
        lines.append(_text(assistance, "cyan"))
    url = evidence_url(result)
    if url:
        # Folded rather than cut: a shortened link is no use to anyone. The style is built
        # directly because a style string would have to parse whatever the URL contains.
        lines.append(_text(url, Style(color="blue", link=_link_target(url)), overflow="fold"))
    for claim in claims_in_order(result.claims):
        if verbose or claim.label is ClaimLabel.NOT_SUPPORTED:
            lines.extend(_claim(claim))
    if verbose:
        lines.extend(_text(f"↳ {attempt_text(attempt)}", "dim") for attempt in result.attempts)
        lines.extend(
            _text(f"↳ {agent_step_text(step, number)}", "dim")
            for number, step in enumerate(result.agent_trace, start=1)
        )
    return lines


def _claim(claim: ClaimCheck) -> list[Text]:
    """A claim on two lines: the label, where it is and the citing sentence, then what the
    abstract says (the quote) and the reason."""
    label = CLAIM_LABELS[claim.label]
    head = Text(f"{label.symbol} {label.text}", style=label.style)
    where = claim_location_text(claim)
    if where:
        head.append(f" · {printable(where)}", style="dim")
    head.append(": ")
    head.append(f"“{printable(truncate(collapse_ws(claim.sentence), _SENTENCE_LIMIT))}”")
    detail = Text("  ")
    if claim.quote:
        detail.append(f"Abstract: “{printable(collapse_ws(claim.quote))}” — ", style="italic")
    detail.append(printable(collapse_ws(claim.reason)), style="dim")
    return [head, detail]


def _link_target(url: str) -> str | None:
    """``url`` as the target of a terminal link when it is an http(s) URL, else ``None``: a
    record's ``javascript:`` or ``file:`` link must not become something to click."""
    target = printable(url).strip()
    try:
        scheme = urlsplit(target).scheme.lower()
    except ValueError:
        return None
    return target if scheme in ("http", "https") else None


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
