"""The HTML report: one page that opens in any browser, offline, with nothing else to fetch.

The page is self-contained: its styles are inline, it loads no fonts, scripts or images, and
it reads the same in light and dark mode. Entries that need attention come first, in the order
of the Markdown report, each with its verdict, where it is in the input (the line of a .bib
entry, the page of a PDF), the summary, the issues (major first), flags, the evidence link and
what a language model contributed. With the claim check on, each entry also lists its claims:
every citing sentence with its label, the quote from the abstract and the reason, folded away
unless the abstract does not support one of them. The requests made to each source, the
recovery agent's steps and the entry as written are folded away under each entry, and verified
entries follow in a folded section of their own.

Text from the input and from scholarly records is escaped everywhere and loses its control
characters, and links are made only for http(s) URLs, with ``rel="noopener noreferrer"``. The
page declares a Content-Security-Policy that allows its own stylesheet and nothing else, so no
script could run in it even if some text slipped through. The markup has no style attributes
and no script of its own, which lets the web app show the same body (:func:`report_body`) under
a policy that only allows stylesheets it serves itself, with :data:`STYLESHEET` as one of them.
"""

from __future__ import annotations

import base64
import hashlib
import html
import re
from collections.abc import Mapping, Sequence
from urllib.parse import urlsplit

from citevet import PROJECT_URL
from citevet.models import (
    CheckResult,
    ClaimCheck,
    ClaimLabel,
    Flag,
    Report,
    RunStats,
    Severity,
    Verdict,
)
from citevet.report.labels import (
    CLAIM_LABELS,
    VERDICT_LABELS,
    FlagLabel,
    agent_step_text,
    attempt_text,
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

__all__ = ["CLAIM_CLASSES", "STYLESHEET", "VERDICT_CLASSES", "report_body", "to_html"]

VERDICT_CLASSES: dict[Verdict, str] = {
    Verdict.VERIFIED: "cv-verified",
    Verdict.MISMATCH: "cv-mismatch",
    Verdict.NOT_FOUND: "cv-not-found",
    Verdict.CANT_CHECK: "cv-cant-check",
    Verdict.INCOMPLETE: "cv-incomplete",
}
"""The class that gives each verdict its colour, on entries and on badges."""

CLAIM_CLASSES: dict[ClaimLabel, str] = {
    ClaimLabel.SUPPORTED: "cv-verified",
    ClaimLabel.NOT_SUPPORTED: "cv-not-found",
    ClaimLabel.CANT_TELL: "cv-unknown",
}
"""The class that gives each claim label its colour."""

_TITLE_LIMIT = 400
_RAW_LIMIT = 3000
_LINK_TEXT_LIMIT = 70
_SCHEME_RE = re.compile(r"^https?://(www\.)?", re.IGNORECASE)

STYLESHEET = """\
:root {
  color-scheme: light dark;
  --cv-bg: #ffffff;
  --cv-fg: #1f2328;
  --cv-muted: #59636e;
  --cv-line: #d1d9e0;
  --cv-soft: #f6f8fa;
  --cv-link: #0969da;
  --cv-focus: #0969da;
  --cv-verified: #116329;
  --cv-verified-bg: #dafbe1;
  --cv-mismatch: #7d4e00;
  --cv-mismatch-bg: #fff8c5;
  --cv-not-found: #a40e26;
  --cv-not-found-bg: #ffebe9;
  --cv-cant-check: #6639ba;
  --cv-cant-check-bg: #fbefff;
  --cv-incomplete: #0550ae;
  --cv-incomplete-bg: #ddf4ff;
}
@media (prefers-color-scheme: dark) {
  :root {
    --cv-bg: #0d1117;
    --cv-fg: #e6edf3;
    --cv-muted: #9198a1;
    --cv-line: #3d444d;
    --cv-soft: #151b23;
    --cv-link: #4493f8;
    --cv-focus: #4493f8;
    --cv-verified: #3fb950;
    --cv-verified-bg: #0f2a1b;
    --cv-mismatch: #d29922;
    --cv-mismatch-bg: #2e2511;
    --cv-not-found: #ff7b72;
    --cv-not-found-bg: #3a1716;
    --cv-cant-check: #bc8cff;
    --cv-cant-check-bg: #2a1d45;
    --cv-incomplete: #58a6ff;
    --cv-incomplete-bg: #102a4c;
  }
}
*, *::before, *::after { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; }
body {
  margin: 0;
  background: var(--cv-bg);
  color: var(--cv-fg);
  font: 1rem/1.5 system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
a { color: var(--cv-link); text-underline-offset: 0.15em; }
a:focus-visible, summary:focus-visible, button:focus-visible, input:focus-visible,
textarea:focus-visible {
  outline: 3px solid var(--cv-focus);
  outline-offset: 2px;
}
code, pre {
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono",
    monospace;
  font-size: 0.875em;
}
.cv-report { max-width: 56rem; margin: 0 auto; padding: 1rem; overflow-wrap: anywhere; }
.cv-report h1 { font-size: 1.5rem; line-height: 1.25; margin: 0.5rem 0 0.75rem; }
.cv-report h2 { font-size: 1.2rem; line-height: 1.3; margin: 2rem 0 0.75rem; }
.cv-totals { margin: 0 0 0.5rem; }
.cv-meta { margin: 0.25rem 0 0; color: var(--cv-muted); }
.cv-counts { display: flex; flex-wrap: wrap; gap: 0.5rem; list-style: none; margin: 0; padding: 0; }
.cv-counts li, .cv-verdict {
  display: inline-block;
  padding: 0.05rem 0.6rem;
  border-radius: 999px;
  font-size: 0.875rem;
  font-weight: 600;
  color: var(--cv-tone);
  background: var(--cv-tone-bg);
}
.cv-verified { --cv-tone: var(--cv-verified); --cv-tone-bg: var(--cv-verified-bg); }
.cv-unknown { --cv-tone: var(--cv-muted); --cv-tone-bg: var(--cv-soft); }
.cv-mismatch { --cv-tone: var(--cv-mismatch); --cv-tone-bg: var(--cv-mismatch-bg); }
.cv-not-found { --cv-tone: var(--cv-not-found); --cv-tone-bg: var(--cv-not-found-bg); }
.cv-cant-check { --cv-tone: var(--cv-cant-check); --cv-tone-bg: var(--cv-cant-check-bg); }
.cv-incomplete { --cv-tone: var(--cv-incomplete); --cv-tone-bg: var(--cv-incomplete-bg); }
.cv-list { list-style: none; margin: 0; padding: 0; }
.cv-entry {
  margin: 0 0 0.75rem;
  padding: 0.75rem 1rem;
  border: 1px solid var(--cv-line);
  border-left: 0.3rem solid var(--cv-tone, var(--cv-line));
  border-radius: 0.5rem;
}
.cv-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.25rem 0.75rem; }
.cv-key { font-weight: 600; }
.cv-where { color: var(--cv-muted); font-size: 0.875rem; }
.cv-title { margin: 0.4rem 0 0; font-style: italic; }
.cv-summary { margin: 0.4rem 0 0; }
.cv-issues, .cv-flags { margin: 0.4rem 0 0; padding-left: 1.25rem; }
.cv-major strong, .cv-retracted strong { color: var(--cv-not-found); }
.cv-assist { margin: 0.4rem 0 0; color: var(--cv-muted); font-style: italic; }
.cv-evidence { margin: 0.4rem 0 0; }
.cv-more { margin-top: 0.5rem; }
.cv-more > summary { cursor: pointer; color: var(--cv-muted); font-size: 0.875rem; }
.cv-more ul, .cv-more ol { margin: 0.35rem 0 0; padding-left: 1.25rem; font-size: 0.875rem; }
.cv-more pre {
  margin: 0.35rem 0 0;
  padding: 0.5rem 0.75rem;
  background: var(--cv-soft);
  border-radius: 0.375rem;
  white-space: pre-wrap;
}
.cv-claims > ul { list-style: none; padding-left: 0; }
.cv-claim {
  margin: 0.5rem 0 0;
  padding-left: 0.6rem;
  border-left: 0.2rem solid var(--cv-tone, var(--cv-line));
}
.cv-claim-label { font-weight: 600; color: var(--cv-tone); }
.cv-claim p { margin: 0.15rem 0 0; }
.cv-quote { font-style: italic; }
.cv-reason { color: var(--cv-muted); }
.cv-folded > summary { cursor: pointer; margin: 2rem 0 0.75rem; }
.cv-folded > summary h2 { display: inline; margin: 0; }
.cv-notes {
  margin: 1rem 0 0;
  padding: 0.75rem 1rem;
  border: 1px solid var(--cv-line);
  border-left: 0.3rem solid var(--cv-mismatch);
  border-radius: 0.5rem;
  background: var(--cv-soft);
}
.cv-notes h2 { margin: 0 0 0.25rem; font-size: 1rem; }
.cv-notes ul { margin: 0; padding-left: 1.25rem; }
.cv-footer {
  margin-top: 2rem;
  padding-top: 0.75rem;
  border-top: 1px solid var(--cv-line);
  color: var(--cv-muted);
  font-size: 0.875rem;
}
.cv-footer p { margin: 0.25rem 0; }
@media print {
  .cv-entry { break-inside: avoid; }
}
"""
"""The report's styles: colours for light and dark mode, and the layout of the entries."""

_STYLE_HASH = base64.b64encode(hashlib.sha256(STYLESHEET.encode("utf-8")).digest()).decode()
# A page opened from disk gets no policy from a server, so it declares its own: the inline
# stylesheet above (by its hash) and nothing else, which leaves no way to run a script.
_PAGE_POLICY = (
    f"default-src 'none'; style-src 'sha256-{_STYLE_HASH}'; img-src data:; base-uri 'none'; "
    "form-action 'none'"
)


def to_html(report: Report, *, show_verified: bool = True) -> str:
    """The whole report as one self-contained HTML page.

    ``show_verified=False`` leaves out the verified entries that need no attention.
    """
    title = f"CiteVet report: {report.input}" if report.input else "CiteVet report"
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{_PAGE_POLICY}">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        '<meta name="referrer" content="no-referrer">\n'
        f"<title>{_text(title)}</title>\n"
        f"<style>{STYLESHEET}</style>\n"
        "</head>\n"
        "<body>\n"
        f"{report_body(report, show_verified=show_verified)}"
        "</body>\n"
        "</html>\n"
    )


def report_body(report: Report, *, show_verified: bool = True) -> str:
    """The report without the page around it: a ``<div class="cv-report">`` holding the totals,
    any warnings, the entries that need attention, the verified ones and a footer.

    It relies on :data:`STYLESHEET` for its looks and has a level-one heading of its own.
    """
    results = ordered(report.results)
    problems = [result for result in results if needs_attention(result)]
    verified = [result for result in results if not needs_attention(result)]
    shown = problems + verified if show_verified else problems
    anchors = {result.reference.id: _anchor(result) for result in shown}
    parts = ['<div class="cv-report">', _header(report)]
    if report.warnings:
        parts.append(_warnings(report.warnings))
    if problems:
        parts.append(
            '<section aria-labelledby="cv-attention">\n'
            f'<h2 id="cv-attention">Needs attention ({len(problems)})</h2>\n'
            f"{_entries(problems, anchors, attention=True)}\n"
            "</section>"
        )
    elif report.results:
        parts.append('<p class="cv-meta">Nothing needs attention.</p>')
    if verified and show_verified:
        heading = plural(len(verified), "verified entry", "verified entries")
        parts.append(
            '<details class="cv-folded">\n'
            f'<summary><h2 id="cv-verified">{heading.capitalize()}</h2></summary>\n'
            f"{_entries(verified, anchors, attention=False)}\n"
            "</details>"
        )
    elif verified:
        hidden = plural(len(verified), "verified entry", "verified entries")
        parts.append(f'<p class="cv-meta">{hidden.capitalize()} not shown.</p>')
    parts.append(_footer(report))
    parts.append("</div>")
    return "\n".join(parts) + "\n"


# --- the parts of the page ------------------------------------------------------------------


def _header(report: Report) -> str:
    title = "CiteVet report"
    if report.input:
        title += f": {_text(report.input)}"
    checked = f"<strong>{plural(len(report.results), 'reference')} checked</strong>"
    if report.stats.seconds:
        checked += f" in {duration_text(report.stats.seconds)}"
    lines = ["<header>", f"<h1>{title}</h1>", f'<p class="cv-totals">{checked}</p>']
    counts = verdict_counts(report)
    if counts:
        items = "".join(
            f'<li class="{VERDICT_CLASSES[verdict]}">'
            f'<span aria-hidden="true">{VERDICT_LABELS[verdict].symbol}</span> {phrase}</li>'
            for verdict, phrase in counts
        )
        lines.append(f'<ul class="cv-counts" aria-label="Verdicts">{items}</ul>')
    flags = flag_counts(report)
    if flags:
        lines.append(f'<p class="cv-meta">Flags: {" · ".join(phrase for _, phrase in flags)}</p>')
    claims = claim_summary(report)
    if claims:
        lines.append(f'<p class="cv-meta">{_text(claims)}</p>')
    stats = report.stats
    if stats.llm_calls or stats.llm_cache_hits or stats.llm_unavailable:
        lines.append(f'<p class="cv-meta">Language model: {_text(llm_note(stats))}</p>')
    lines.append("</header>")
    return "\n".join(lines)


def _warnings(warnings: Sequence[str]) -> str:
    items = "\n".join(f"<li>{_inline(warning)}</li>" for warning in warnings)
    return (
        '<section class="cv-notes" aria-labelledby="cv-warnings">\n'
        f'<h2 id="cv-warnings">{plural(len(warnings), "warning")} about the input</h2>\n'
        f"<ul>\n{items}\n</ul>\n"
        "</section>"
    )


def _entries(results: Sequence[CheckResult], anchors: Mapping[str, str], *, attention: bool) -> str:
    items = "\n".join(_entry(result, anchors, attention=attention) for result in results)
    return f'<ol class="cv-list">\n{items}\n</ol>'


def _entry(result: CheckResult, anchors: Mapping[str, str], *, attention: bool) -> str:
    """One entry as a card; entries that need attention also show the entry as written."""
    tone = VERDICT_CLASSES.get(result.verdict, "")
    lines = [f'<li class="cv-entry {tone}" id="{_anchor(result)}">', _entry_head(result)]
    title = title_text(result.reference, _TITLE_LIMIT)
    if title:
        lines.append(f'<p class="cv-title" dir="auto">{_text(title)}</p>')
    if result.summary:
        lines.append(f'<p class="cv-summary">{_inline(result.summary)}</p>')
    issues = _issues(result)
    if issues:
        lines.append(f'<ul class="cv-issues">{"".join(issues)}</ul>')
    flags = [_flag(label, anchors) for label in flag_labels(result)]
    if flags:
        lines.append(f'<ul class="cv-flags">{"".join(flags)}</ul>')
    assistance = llm_assistance(result)
    if assistance:
        lines.append(f'<p class="cv-assist">{_text(assistance)}</p>')
    url = evidence_url(result)
    if url:
        lines.append(f'<p class="cv-evidence">Evidence: {_link(url, _shorten(url))}</p>')
    if result.claims:
        lines.append(_claims(result.claims))
    if result.agent_trace:
        steps = (
            f"<li>{_inline(agent_step_text(step, number))}</li>"
            for number, step in enumerate(result.agent_trace, start=1)
        )
        summary = f"Recovery agent: {plural(len(result.agent_trace), 'step')}"
        lines.append(_folded(summary, f"<ul>{''.join(steps)}</ul>"))
    if result.attempts:
        requests = (f"<li>{_inline(attempt_text(attempt))}</li>" for attempt in result.attempts)
        summary = f"Sources asked: {plural(len(result.attempts), 'request')}"
        lines.append(_folded(summary, f"<ul>{''.join(requests)}</ul>"))
    if attention and result.reference.raw.strip():
        raw = truncate(result.reference.raw.strip(), _RAW_LIMIT)
        lines.append(_folded("As written in the input", f'<pre dir="auto">{_text(raw)}</pre>'))
    lines.append("</li>")
    return "\n".join(lines)


def _claims(claims: Sequence[ClaimCheck]) -> str:
    """The claims of an entry, folded away unless the abstract does not support one."""
    ordered_claims = claims_in_order(claims)
    items = "".join(_claim(claim) for claim in ordered_claims)
    opened = " open" if any(c.label is ClaimLabel.NOT_SUPPORTED for c in claims) else ""
    return (
        f'<details class="cv-more cv-claims"{opened}>'
        f"<summary>{_text(claim_counts_text(ordered_claims))}</summary>"
        f"<ul>{items}</ul></details>"
    )


def _claim(claim: ClaimCheck) -> str:
    label = CLAIM_LABELS[claim.label]
    head = (
        f'<span class="cv-claim-label"><span aria-hidden="true">{label.symbol}</span> '
        f"{label.text}</span>"
    )
    where = claim_location_text(claim)
    if where:
        head += f' <span class="cv-where">{_inline(where)}</span>'
    parts = [
        f'<li class="cv-claim {CLAIM_CLASSES[claim.label]}">{head}',
        f'<p dir="auto">“{_inline(claim.sentence)}”</p>',
    ]
    if claim.quote:
        parts.append(f'<p class="cv-quote" dir="auto">Abstract: “{_inline(claim.quote)}”</p>')
    parts.append(f'<p class="cv-reason">{_inline(claim.reason)}</p></li>')
    return "".join(parts)


def _entry_head(result: CheckResult) -> str:
    label = VERDICT_LABELS.get(result.verdict)
    if label is None:
        verdict = _text(str(result.verdict))
    else:
        verdict = f'<span aria-hidden="true">{label.symbol}</span> {label.text}'
    parts = [
        '<div class="cv-head">',
        f'<span class="cv-verdict">{verdict}</span>',
        f'<code class="cv-key">{_inline(result.reference.id)}</code>',
    ]
    where = location_text(result.reference)
    if where:
        parts.append(f'<span class="cv-where">{where}</span>')
    parts.append("</div>")
    return "".join(parts)


def _issues(result: CheckResult) -> list[str]:
    """Major issues first; a major issue the summary already states is not repeated."""
    items: list[str] = []
    for issue in issues_in_order(result.issues):
        text = _inline(issue_text(issue))
        if issue.severity is not Severity.MAJOR:
            items.append(f'<li class="cv-minor">Minor: {text}</li>')
        elif new_information(issue, result.summary):
            items.append(f'<li class="cv-major"><strong>Major:</strong> {text}</li>')
    return items


def _flag(label: FlagLabel, anchors: Mapping[str, str]) -> str:
    """A flag; a duplicate links to the entry it repeats when that entry is on the page."""
    text = _text(label.text)
    target = label.target
    if label.flag is Flag.RETRACTED:
        return f'<li class="cv-retracted"><strong>{text}</strong></li>'
    if target and label.target_is_doi:
        return f"<li>{text} {_link(doi_url(target), target)}</li>"
    if target and label.flag is Flag.DUPLICATE and target in anchors:
        return f'<li>{text} <a href="#{anchors[target]}">{_inline(target)}</a></li>'
    if target:
        return f"<li>{text} {_inline(target)}</li>"
    return f"<li>{text}</li>"


def _footer(report: Report) -> str:
    created = report.created_at.strftime("%Y-%m-%d %H:%M %Z").strip()
    project = _link(PROJECT_URL, "CiteVet")
    lines = [
        '<footer class="cv-footer">',
        f"<p>Generated by {project} {_text(report.version)} on {_text(created)}.</p>",
    ]
    sources = _source_lines(report.stats)
    if sources:
        items = "".join(f"<li>{_text(line)}</li>" for line in sources)
        lines.append(_folded("Requests per source", f"<ul>{items}</ul>"))
    lines.append("</footer>")
    return "\n".join(lines)


def _source_lines(stats: RunStats) -> list[str]:
    lines: list[str] = []
    for name, source in stats.sources.items():
        extras: list[str] = []
        if source.cache_hits:
            extras.append(f"{source.cache_hits} cached")
        if source.errors:
            extras.append(plural(source.errors, "error"))
        if source.unavailable:
            extras.append(f"unavailable: {collapse_ws(source.unavailable)}")
        line = f"{source_label(name)}: {plural(source.requests, 'request')}"
        lines.append(f"{line} ({', '.join(extras)})" if extras else line)
    return lines


# --- escaping and links ---------------------------------------------------------------------


def _text(value: str) -> str:
    """``value`` as HTML text or attribute content, without control characters."""
    return html.escape(printable(value), quote=True)


def _inline(value: str) -> str:
    """``value`` on one line, escaped."""
    return _text(collapse_ws(value))


def _folded(summary: str, content: str) -> str:
    return f'<details class="cv-more"><summary>{_text(summary)}</summary>{content}</details>'


def _anchor(result: CheckResult) -> str:
    """The id of an entry's card: from its position, since keys may hold any character."""
    return f"cv-r{result.reference.index}"


def _link(url: str, label: str) -> str:
    """A link that opens without telling the target where it came from, or just the escaped
    label when ``url`` is not an http(s) URL."""
    target = _safe_url(url)
    if target is None:
        return _inline(label)
    return f'<a href="{_text(target)}" rel="noopener noreferrer">{_inline(label)}</a>'


def _safe_url(url: str) -> str | None:
    target = printable(url).strip()
    if not target or any(char.isspace() for char in target):
        return None
    try:
        parts = urlsplit(target)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    return target


def _shorten(url: str) -> str:
    """``https://doi.org/10.1038/nature14539`` → ``doi.org/10.1038/nature14539``."""
    return truncate(_SCHEME_RE.sub("", url.strip()), _LINK_TEXT_LIMIT)
