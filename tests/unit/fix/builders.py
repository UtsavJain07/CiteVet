"""Reports built by hand for the fix tests: each reference of a .bib text gets the result a
builder makes for it, so the tests decide exactly what the check found."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from citevet.extract.bib import parse_bib
from citevet.models import (
    CheckResult,
    FieldName,
    Flag,
    Issue,
    Match,
    Reference,
    Report,
    Severity,
    Verdict,
    Work,
)

Builder = Callable[[Reference], CheckResult]


# --- building reports -----------------------------------------------------------------------------


def work(**fields: Any) -> Work:
    fields.setdefault("title", "A record")
    return Work(source="crossref", id=fields.get("doi") or "record", **fields)


def major(
    field: FieldName, message: str, cited: str | None = None, found: str | None = None
) -> Issue:
    return Issue(field=field, severity=Severity.MAJOR, message=message, cited=cited, found=found)


def minor(field: FieldName, message: str) -> Issue:
    return Issue(field=field, severity=Severity.MINOR, message=message)


def verified(**fields: Any) -> Builder:
    def build(ref: Reference) -> CheckResult:
        defaults: dict[str, Any] = {"summary": "Matches Crossref", "match": match_of(work())}
        return CheckResult(reference=ref, verdict=Verdict.VERIFIED, **{**defaults, **fields})

    return build


def mismatch(record: Work, *issues: Issue, **fields: Any) -> Builder:
    def build(ref: Reference) -> CheckResult:
        return CheckResult(
            reference=ref,
            verdict=Verdict.MISMATCH,
            summary=f"Matches Crossref, but {issues[0].message[0].lower()}{issues[0].message[1:]}",
            match=match_of(record),
            issues=list(issues),
            **fields,
        )

    return build


def unmatched(verdict: Verdict, summary: str, *issues: Issue) -> Builder:
    def build(ref: Reference) -> CheckResult:
        return CheckResult(reference=ref, verdict=verdict, summary=summary, issues=list(issues))

    return build


def suggest(doi: str) -> Builder:
    return verified(flags=[Flag.DOI_SUGGESTED], suggested_doi=doi)


def match_of(record: Work) -> Match:
    return Match(work=record, method="search", title_score=99.0, author_match=True)


def report_for(text: str, builders: Mapping[str, Builder] | None = None) -> Report:
    """A report for ``text``: each reference gets its builder's result, else verified."""
    builders = builders or {}
    references = parse_bib(text).references
    unknown = set(builders) - {ref.id for ref in references}
    assert not unknown, unknown
    return Report(
        version="0.5.0",
        created_at=datetime(2026, 12, 4, tzinfo=UTC),
        results=[builders.get(ref.id, verified())(ref) for ref in references],
    )
