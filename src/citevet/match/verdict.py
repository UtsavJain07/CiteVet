"""The final verdict for one reference, with a one-sentence summary.

The verdict never claims more than the lookups support: a reference is "not found" only when
every core source that was asked answered; if one could not be reached the result is
"incomplete", and kinds of work that databases cover poorly get "can't check" instead.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

from citevet.config import SOURCE_LABELS
from citevet.ids import arxiv_id_from_doi
from citevet.models import Attempt, AttemptStatus, Issue, Match, Severity, Verdict, Work

_ANSWERED = frozenset({AttemptStatus.MATCH, AttemptStatus.NO_MATCH})
_FAILURE_REASONS = {
    AttemptStatus.ERROR: "request failed",
    AttemptStatus.UNAVAILABLE: "unavailable",
}
_OUT_OF_SCOPE = "This kind of reference is outside the databases searched"
_LOW_COVERAGE = "this kind of work is often missing from these databases"


def _label(source: str) -> str:
    return SOURCE_LABELS.get(source, source)


def _join(items: Sequence[str], conjunction: str) -> str:
    """``["A", "B", "C"]`` → ``"A, B or C"``."""
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} {conjunction} {items[-1]}"


def _decapitalise(text: str) -> str:
    """Lower-case the first letter of a sentence unless it starts an acronym ("DOI")."""
    if len(text) > 1 and text[0].isupper() and not text[1].isupper():
        return text[0].lower() + text[1:]
    return text


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def identifier(work: Work) -> str:
    """How a summary names a record: its DOI, else its arXiv id, else the source's own id."""
    if work.source == "arxiv" and work.arxiv_id:
        return work.arxiv_id
    if work.doi and not arxiv_id_from_doi(work.doi):
        return work.doi
    if work.arxiv_id:
        return f"arXiv:{work.arxiv_id}"
    return work.doi or work.id


def _matched(match: Match, issues: Sequence[Issue]) -> tuple[Verdict, str]:
    record = f"{_label(match.work.source)} {identifier(match.work)}"
    major = [issue for issue in issues if issue.severity is Severity.MAJOR]
    if major:
        summary = f"Matches {record}, but {_decapitalise(major[0].message)}"
        if len(major) > 1:
            summary += f"; {_plural(len(major) - 1, 'more major issue')}"
        return Verdict.MISMATCH, summary
    summary = f"Matches {record}"
    minor = len(issues)
    if minor:
        summary += f"; {_plural(minor, 'minor note')}"
    return Verdict.VERIFIED, summary


def _sources_in_order(attempts: Sequence[Attempt]) -> list[str]:
    return list(dict.fromkeys(attempt.source for attempt in attempts))


def _failures(attempts: Sequence[Attempt], sources: Collection[str]) -> dict[str, str]:
    """Each of ``sources`` that had a failed attempt, with the first failure's reason."""
    failures: dict[str, str] = {}
    for attempt in attempts:
        if attempt.source in sources and attempt.status not in _ANSWERED:
            failures.setdefault(
                attempt.source, attempt.detail or _FAILURE_REASONS.get(attempt.status, "failed")
            )
    return failures


def _unreachable(failures: dict[str, str]) -> str:
    return _join([f"{_label(source)} ({reason})" for source, reason in failures.items()], "and")


REQUIRED_SOURCES: tuple[str, ...] = ("crossref",)
"""Sources that must answer (when they were asked) before "not found" can be said."""
BROAD_SOURCES: tuple[str, ...] = ("openalex", "semanticscholar")
"""Broad indexes: at least one of those asked must answer before "not found" can be said."""
NOTABLE_SOURCES: tuple[str, ...] = ("crossref", "openalex", "semanticscholar", "arxiv")
"""Sources whose failures are named in summaries; others only show up in the attempt list."""


def decide(
    *,
    checkable: bool,
    low_coverage: bool,
    reason: str | None,
    match: Match | None,
    issues: Sequence[Issue],
    attempts: Sequence[Attempt],
    required: Collection[str] = REQUIRED_SOURCES,
    any_of: Collection[str] = BROAD_SOURCES,
    notable: Collection[str] = NOTABLE_SOURCES,
) -> tuple[Verdict, str]:
    """The verdict for one reference and a one-sentence summary.

    ``checkable``, ``low_coverage`` and ``reason`` describe the kind of reference (a web page
    is not checkable; books and theses are checkable but often missing from databases).

    Saying a work is not found needs a quorum of answers: every source in ``required`` that was
    asked, and at least one of the sources in ``any_of`` that were asked, must have answered
    without failing. Otherwise the result is incomplete. A source with any failed attempt counts
    as unreachable, even if another of its requests went through. Sources are named in the order
    they were asked, and only sources that were actually asked are named; failures of sources
    outside ``notable`` are left out of summaries.
    """
    if not checkable:
        return Verdict.CANT_CHECK, (reason or _OUT_OF_SCOPE).rstrip(".")
    if match is not None:
        return _matched(match, issues)
    if not attempts:
        return Verdict.INCOMPLETE, "No sources were consulted"
    sources = _sources_in_order(attempts)
    failed = _failures(attempts, sources)
    answered = [
        source
        for source in sources
        if source not in failed
        and any(a.source == source and a.status in _ANSWERED for a in attempts)
    ]
    if not answered:
        return Verdict.INCOMPLETE, f"Couldn't reach {_unreachable(failed)}"
    asked_required = [source for source in required if source in sources]
    asked_broad = [source for source in any_of if source in sources]
    quorum = all(source in answered for source in asked_required) and (
        not asked_broad or any(source in answered for source in asked_broad)
    )
    labels = [_label(source) for source in answered]
    named_failures = {source: why for source, why in failed.items() if source in notable}
    if not quorum:
        blocking = {
            source: why
            for source, why in failed.items()
            if source in asked_required or source in asked_broad
        }
        summary = f"No match in {_join(labels, 'and')}; couldn't reach {_unreachable(blocking)}"
        return Verdict.INCOMPLETE, summary
    also = f"; couldn't reach {_unreachable(named_failures)}" if named_failures else ""
    if low_coverage:
        why = _decapitalise((reason or _LOW_COVERAGE).rstrip("."))
        return Verdict.CANT_CHECK, f"Not found in {_join(labels, 'or')}; {why}{also}"
    return Verdict.NOT_FOUND, f"Not found in {_join(labels, 'or')}{also}"
