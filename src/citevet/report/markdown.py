"""The Markdown report, written to be pasted into a GitHub issue, pull request or wiki.

Entries that need attention come first in one table; verified entries follow, folded into a
``<details>`` block. The second column gives each entry's line, or its page for a PDF. A
result a language model helped with says so, and the recovery agent's steps are listed with
it. With the claim check on, a "Claims" section follows, one folded block per reference with
each citing sentence, its label, the quote from the abstract and the reason; the blocks of
references whose abstract does not support a sentence come first and start open.

Text that comes from the input or from scholarly records (keys, titles, summaries quoting
them, citing sentences, quotes, warnings) is escaped so it can neither break the table nor turn
into markup, links, HTML, mentions of GitHub users or references to issues. Links are made only
for http(s) URLs, with characters that could end the link destination percent-encoded.
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from urllib.parse import quote, urlsplit

from citevet import PROJECT_URL
from citevet.models import CheckResult, ClaimLabel, Flag, Report, Severity
from citevet.report.labels import (
    CLAIM_LABELS,
    VERDICT_LABELS,
    agent_step_text,
    claim_counts_text,
    claim_location_text,
    claim_summary,
    claims_in_order,
    doi_url,
    duration_text,
    evidence_url,
    flag_counts,
    flag_labels,
    issue_text,
    issues_in_order,
    line_number,
    llm_assistance,
    llm_note,
    needs_attention,
    new_information,
    ordered,
    page_number,
    plural,
    printable,
    title_text,
    verdict_counts,
)
from citevet.text import collapse_ws, truncate

__all__ = ["escape", "to_markdown"]

# Characters with a meaning in GitHub Markdown inline text: escapes, code spans, emphasis,
# strikethrough, links and images, table cells and math. HTML is handled separately.
_INLINE_SPECIAL_RE = re.compile(r"([\\`*_~\[\]|$])")
# What turns the start of a line into a heading, list item, rule or setext underline
# (quotes start with ">", which is escaped as HTML anyway).
_BLOCK_MARKER_RE = re.compile(r"^([#=+-])")
_ORDERED_MARKER_RE = re.compile(r"^(\d+)([.)])")
_HTML = {"&": "&amp;", "<": "&lt;", ">": "&gt;"}
_HTML_RE = re.compile("[&<>]")
# GitHub turns "@name" into a mention that notifies the user and "#12" into a link to issue 12.
# An invisible word joiner after "@" and "#" stops both and leaves the text looking the same.
_WORD_JOINER = "⁠"
_REFERENCE_RE = re.compile("([@#])")
# Kept as they are in link destinations; everything else is percent-encoded, which includes
# the parentheses that DOIs often contain and that would otherwise close the link early.
_URL_SAFE = ":/?#@!$&'*+,;=%~-._"
_LINK_TEXT_LIMIT = 60
_TITLE_LIMIT = 80
_SENTENCE_LIMIT = 300


def escape(text: str, *, line_start: bool = False) -> str:
    """``text`` as literal Markdown: one line, no markup or control characters, safe in a table.

    A word joiner (U+2060) follows every ``@`` and ``#``, so the text mentions no one and links
    no issue when pasted into GitHub. ``line_start`` also escapes what would make a line a
    heading or a list item, for text that begins a line, such as a list item's content.
    """
    escaped = _INLINE_SPECIAL_RE.sub(r"\\\1", printable(collapse_ws(text)))
    escaped = _REFERENCE_RE.sub(rf"\1{_WORD_JOINER}", escaped)
    escaped = _HTML_RE.sub(lambda match: _HTML[match.group(0)], escaped)
    if line_start:
        escaped = _BLOCK_MARKER_RE.sub(r"\\\1", escaped)
        escaped = _ORDERED_MARKER_RE.sub(r"\1\\\2", escaped)
    return escaped


def to_markdown(report: Report, *, show_verified: bool = True) -> str:
    """The whole report as GitHub-flavoured Markdown, ending with a newline.

    ``show_verified=False`` leaves out the block of verified entries that need no attention.
    """
    parts = [_title(report), _totals(report)]
    results = ordered(report.results)
    problems = [result for result in results if needs_attention(result)]
    verified = [result for result in results if not needs_attention(result)]
    pages = any(page_number(result.reference) is not None for result in report.results)
    if problems:
        parts.append("### Needs attention\n\n" + _problem_table(problems, pages=pages))
    elif report.results:
        parts.append("Nothing needs attention.")
    if verified and show_verified:
        parts.append(_verified_block(verified, pages=pages))
    elif verified:
        parts.append(f"{plural(len(verified), 'verified entry', 'verified entries')} not shown.")
    # References with a sentence their abstract does not support come first.
    claimed = sorted(
        (result for result in results if result.claims),
        key=lambda result: not any(c.label is ClaimLabel.NOT_SUPPORTED for c in result.claims),
    )
    if claimed:
        parts.append("### Claims\n\n" + "\n\n".join(map(_claims_block, claimed)))
    if report.warnings:
        items = "\n".join(f"- {escape(warning, line_start=True)}" for warning in report.warnings)
        parts.append(f"### Warnings\n\n{items}")
    parts.append(_footer(report))
    return "\n\n".join(parts) + "\n"


def _title(report: Report) -> str:
    if report.input:
        return f"## CiteVet report: {escape(report.input)}"
    return "## CiteVet report"


def _totals(report: Report) -> str:
    checked = f"**{plural(len(report.results), 'reference')} checked**"
    if report.stats.seconds:
        checked += f" in {duration_text(report.stats.seconds)}"
    counts = " · ".join(
        f"{VERDICT_LABELS[verdict].symbol} {phrase}" for verdict, phrase in verdict_counts(report)
    )
    lines = [f"{checked}: {counts}" if counts else checked]
    flags = flag_counts(report)
    if flags:
        lines.append("Flags: " + " · ".join(phrase for _, phrase in flags))
    stats = report.stats
    if stats.llm_calls or stats.llm_cache_hits or stats.llm_unavailable:
        lines.append(f"Language model: {escape(llm_note(stats))}")
    claims = claim_summary(report)
    if claims:
        lines.append(escape(claims))
    # A backslash at the end of a line is a hard line break in CommonMark.
    return "\\\n".join(lines)


def _problem_table(results: Sequence[CheckResult], *, pages: bool) -> str:
    rows = [
        f"| Entry | {_where_heading(pages)} | Verdict | Details |",
        "| --- | ---: | --- | --- |",
    ]
    for result in results:
        label = VERDICT_LABELS.get(result.verdict)
        verdict = str(label) if label else escape(str(result.verdict))
        where = _where(result, pages=pages)
        rows.append(f"| {_entry(result)} | {where} | {verdict} | {_details(result)} |")
    return "\n".join(rows)


def _verified_block(results: Sequence[CheckResult], *, pages: bool) -> str:
    rows = [
        f"| Entry | {_where_heading(pages)} | Details |",
        "| --- | ---: | --- |",
    ]
    rows.extend(
        f"| {_entry(result)} | {_where(result, pages=pages)} | {_details(result)} |"
        for result in results
    )
    summary = plural(len(results), "verified entry", "verified entries")
    # GitHub renders Markdown inside <details> only after a blank line.
    return f"<details>\n<summary>{summary}</summary>\n\n" + "\n".join(rows) + "\n\n</details>"


def _entry(result: CheckResult) -> str:
    entry = escape(result.reference.id)
    title = title_text(result.reference, _TITLE_LIMIT)
    return f"{entry}<br>*{escape(title)}*" if title else entry


def _where_heading(pages: bool) -> str:
    return "Page" if pages else "Line"


def _where(result: CheckResult, *, pages: bool) -> str:
    """The entry's page in a PDF report, else its line."""
    number = page_number(result.reference) if pages else line_number(result.reference)
    return "" if number is None else str(number)


def _details(result: CheckResult) -> str:
    lines: list[str] = []
    if result.summary:
        lines.append(escape(result.summary))
    for issue in issues_in_order(result.issues):
        if issue.severity is Severity.MAJOR:
            # Mismatch summaries already state the first major issue.
            if new_information(issue, result.summary):
                lines.append(f"**Major:** {escape(issue_text(issue))}")
        else:
            lines.append(f"Minor: {escape(issue_text(issue))}")
    for flag in flag_labels(result):
        text = escape(flag.text)
        if flag.target and flag.target_is_doi:
            lines.append(f"{text} {_link(flag.target, doi_url(flag.target))}")
        elif flag.target:
            lines.append(f"{text} {escape(flag.target)}")
        else:
            lines.append(f"**{text}**" if flag.flag is Flag.RETRACTED else text)
    assistance = llm_assistance(result)
    if assistance:
        lines.append(f"*{escape(assistance)}*")
    url = evidence_url(result)
    if url:
        lines.append(f"Evidence: {_link(_shorten(url), url)}")
    lines.extend(
        escape(agent_step_text(step, number))
        for number, step in enumerate(result.agent_trace, start=1)
    )
    return "<br>".join(lines)


def _claims_block(result: CheckResult) -> str:
    """The claims of one reference: a folded block, open when the abstract does not support
    one of them, holding a table of the citing sentences."""
    claims = claims_in_order(result.claims)
    rows = [
        "| Where | Label | Citing sentence | What the abstract says |",
        "| --- | --- | --- | --- |",
    ]
    for claim in claims:
        said = escape(claim.reason)
        if claim.quote:
            said = f"“{escape(claim.quote)}”<br>{said}"
        sentence = escape(truncate(collapse_ws(claim.sentence), _SENTENCE_LIMIT))
        where = escape(claim_location_text(claim) or "")
        rows.append(f"| {where} | {CLAIM_LABELS[claim.label]} | {sentence} | {said} |")
    opened = any(claim.label is ClaimLabel.NOT_SUPPORTED for claim in claims)
    summary = f"<strong>{_html(result.reference.id)}</strong>: {_html(claim_counts_text(claims))}"
    # GitHub renders Markdown inside <details> only after a blank line.
    return (
        f"<details{' open' if opened else ''}>\n<summary>{summary}</summary>\n\n"
        + "\n".join(rows)
        + "\n\n</details>"
    )


def _html(text: str) -> str:
    """``text`` for raw HTML such as a ``<summary>``, where Markdown escapes would show:
    entities escaped, on one line, mentions and issue references kept inert."""
    # Quotes stay as they are: escaped, they would be entities with a "#" for the word joiner
    # to split, and element content does not need them escaped.
    escaped = html.escape(printable(collapse_ws(text)), quote=False)
    return _REFERENCE_RE.sub(rf"\1{_WORD_JOINER}", escaped)


def _link(text: str, url: str) -> str:
    """A Markdown link, or just the escaped text when ``url`` is not an http(s) URL."""
    target = _safe_url(url)
    if target is None:
        return escape(text)
    return f"[{escape(text)}]({target})"


def _safe_url(url: str) -> str | None:
    url = url.strip()
    try:
        scheme = urlsplit(url).scheme.lower()
    except ValueError:
        return None
    if scheme not in ("http", "https"):
        return None
    return quote(url, safe=_URL_SAFE)


def _shorten(url: str) -> str:
    """``https://doi.org/10.1038/nature14539`` → ``doi.org/10.1038/nature14539``."""
    text = re.sub(r"^https?://(www\.)?", "", url.strip(), flags=re.IGNORECASE)
    return truncate(text, _LINK_TEXT_LIMIT)


def _footer(report: Report) -> str:
    created = report.created_at.strftime("%Y-%m-%d %H:%M %Z").strip()
    return f"<sub>Generated by [CiteVet]({PROJECT_URL}) {escape(report.version)} on {created}</sub>"
