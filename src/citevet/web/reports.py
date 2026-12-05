"""Finished reports as the web app keeps them: rendered once, and silent about the cache.

The lookups share one cache, so whether an answer came from it says whether someone else asked
the same question recently. Before a report is kept, :func:`without_cache_marks` takes out
everything that tells: each attempt's ``cached`` flag and its time (an answer from the cache
takes no time), cache hits counted apart from requests, and the language model's figures (an
answer from its cache costs no request and no tokens).

The report is then rendered once in every form it is served in (the page, JSON, Markdown and
HTML) and only those bytes are kept: the model itself is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

from citevet.models import Report
from citevet.report.html import report_body, to_html
from citevet.report.json import to_json
from citevet.report.markdown import to_markdown

__all__ = ["StoredReport", "render_report", "without_cache_marks"]


@dataclass(frozen=True, slots=True)
class StoredReport:
    """A finished check's report, rendered and encoded as UTF-8."""

    input_name: str
    """What the report calls its input: the file name, or ``pasted text``."""
    references: int
    counts: dict[str, int]
    """How many references got each verdict, every verdict included."""
    page: bytes
    """The report's body, to show within the check's page (HTML, escaped)."""
    json: bytes
    markdown: bytes
    html: bytes
    """The report as a page of its own, for download."""


def without_cache_marks(report: Report) -> Report:
    """``report`` with nothing left that says which answers came from a cache (see the module
    docstring); verdicts, evidence and everything else stay as they are."""
    results = [
        result.model_copy(
            update={
                "attempts": [
                    attempt.model_copy(update={"cached": False, "elapsed_ms": 0})
                    for attempt in result.attempts
                ]
            }
        )
        for result in report.results
    ]
    sources = {
        name: source.model_copy(
            update={"requests": source.requests + source.cache_hits, "cache_hits": 0}
        )
        for name, source in report.stats.sources.items()
    }
    stats = report.stats.model_copy(
        update={"sources": sources, "llm_calls": 0, "llm_tokens": 0, "llm_cache_hits": 0}
    )
    return report.model_copy(update={"results": results, "stats": stats})


def render_report(report: Report, input_name: str) -> StoredReport:
    """``report``, without its cache marks, in every form the app serves; ``input_name`` names
    the input when the report does not."""
    clean = without_cache_marks(report)
    return StoredReport(
        input_name=clean.input or input_name,
        references=len(clean.results),
        counts={verdict.value: count for verdict, count in clean.counts().items()},
        page=report_body(clean).encode("utf-8"),
        json=(to_json(clean) + "\n").encode("utf-8"),
        markdown=to_markdown(clean).encode("utf-8"),
        html=to_html(clean).encode("utf-8"),
    )
