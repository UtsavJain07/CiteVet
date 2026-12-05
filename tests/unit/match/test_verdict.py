from __future__ import annotations

from collections.abc import Sequence

import pytest
from unit.match.factories import work

from citevet.match.verdict import decide, identifier
from citevet.models import (
    Attempt,
    AttemptStatus,
    FieldName,
    Issue,
    Match,
    Severity,
    Verdict,
    Work,
)

CORE = ("crossref", "openalex", "semanticscholar", "arxiv")
NATURE = work("Deep learning", id="10.1038/nature14539", doi="10.1038/nature14539")


def _attempt(source: str, status: AttemptStatus, detail: str | None = None) -> Attempt:
    return Attempt(source=source, method="search", status=status, detail=detail)


def _none(*sources: str) -> list[Attempt]:
    return [_attempt(source, AttemptStatus.NO_MATCH) for source in sources]


def _match(record: Work = NATURE) -> Match:
    return Match(work=record, method="doi", title_score=100.0, author_match=True)


def _issue(severity: Severity, message: str, field: FieldName = FieldName.YEAR) -> Issue:
    return Issue(field=field, severity=severity, message=message)


def _decide(
    *,
    checkable: bool = True,
    low_coverage: bool = False,
    reason: str | None = None,
    match: Match | None = None,
    issues: Sequence[Issue] = (),
    attempts: Sequence[Attempt] = (),
) -> tuple[Verdict, str]:
    return decide(
        checkable=checkable,
        low_coverage=low_coverage,
        reason=reason,
        match=match,
        issues=issues,
        attempts=attempts,
    )


def test_not_checkable_uses_the_reason() -> None:
    reason = "Software repositories are outside the databases searched."
    assert _decide(checkable=False, reason=reason, match=_match()) == (
        Verdict.CANT_CHECK,
        "Software repositories are outside the databases searched",
    )
    verdict, summary = _decide(checkable=False)
    assert verdict is Verdict.CANT_CHECK
    assert summary


@pytest.mark.parametrize(
    ("issues", "summary"),
    [
        pytest.param([], "Matches Crossref 10.1038/nature14539", id="clean"),
        pytest.param(
            [_issue(Severity.MINOR, "Year differs: cited 2016, record 2015")],
            "Matches Crossref 10.1038/nature14539; 1 minor note",
            id="one-note",
        ),
        pytest.param(
            [
                _issue(Severity.MINOR, "Title differs slightly"),
                _issue(Severity.MINOR, "Pages differ"),
            ],
            "Matches Crossref 10.1038/nature14539; 2 minor notes",
            id="two-notes",
        ),
    ],
)
def test_verified(issues: list[Issue], summary: str) -> None:
    assert _decide(match=_match(), issues=issues) == (Verdict.VERIFIED, summary)


def test_mismatch_names_the_first_major_issue() -> None:
    issues = [
        _issue(Severity.MINOR, "Title differs slightly"),
        _issue(Severity.MAJOR, "Year differs: cited 2010, record 2015"),
        _issue(Severity.MAJOR, "DOI 10.1234/x is not registered", FieldName.DOI),
    ]
    assert _decide(match=_match(), issues=issues) == (
        Verdict.MISMATCH,
        "Matches Crossref 10.1038/nature14539, but year differs: cited 2010, record 2015; "
        "1 more major issue",
    )


def test_mismatch_keeps_acronyms_capitalised() -> None:
    issues = [_issue(Severity.MAJOR, "DOI 10.1234/x is not registered", FieldName.DOI)]
    verdict, summary = _decide(match=_match(), issues=issues)
    assert verdict is Verdict.MISMATCH
    assert summary.endswith("but DOI 10.1234/x is not registered")


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        pytest.param(NATURE, "10.1038/nature14539", id="doi"),
        pytest.param(
            work(
                "Attention Is All You Need",
                source="arxiv",
                id="1706.03762",
                arxiv_id="1706.03762",
                doi="10.48550/arxiv.1706.03762",
            ),
            "1706.03762",
            id="arxiv-record",
        ),
        pytest.param(
            work(
                "Attention Is All You Need",
                source="semanticscholar",
                id="204e3073870fae3d05bcbc2f6a8e263d9b72e776",
                arxiv_id="1706.03762",
            ),
            "arXiv:1706.03762",
            id="arxiv-id-elsewhere",
        ),
        pytest.param(
            work("A book", source="openlibrary", id="/works/OL1W"), "/works/OL1W", id="source-id"
        ),
    ],
)
def test_identifier(record: Work, expected: str) -> None:
    assert identifier(record) == expected


def test_verified_summary_uses_the_source_label() -> None:
    record = work("Attention", source="arxiv", id="1706.03762", arxiv_id="1706.03762")
    assert _decide(match=_match(record)) == (Verdict.VERIFIED, "Matches arXiv 1706.03762")


def test_not_found_names_every_source_asked() -> None:
    assert _decide(attempts=_none(*CORE)) == (
        Verdict.NOT_FOUND,
        "Not found in Crossref, OpenAlex, Semantic Scholar or arXiv",
    )


def test_not_found_names_only_sources_asked() -> None:
    attempts = [*_none("crossref"), *_none("crossref", "openalex")]
    assert _decide(attempts=attempts) == (Verdict.NOT_FOUND, "Not found in Crossref or OpenAlex")


def test_quorum_holds_when_one_broad_index_answered() -> None:
    attempts = [
        *_none("crossref", "openalex"),
        _attempt("semanticscholar", AttemptStatus.ERROR, "rate limited"),
    ]
    assert _decide(attempts=attempts) == (
        Verdict.NOT_FOUND,
        "Not found in Crossref or OpenAlex; couldn't reach Semantic Scholar (rate limited)",
    )


def test_both_broad_indexes_unreachable_makes_it_incomplete() -> None:
    attempts = [
        *_none("crossref"),
        _attempt("semanticscholar", AttemptStatus.ERROR, "rate limited"),
        _attempt("openalex", AttemptStatus.UNAVAILABLE, "daily budget used up"),
        *_none("arxiv"),
    ]
    assert _decide(attempts=attempts) == (
        Verdict.INCOMPLETE,
        "No match in Crossref and arXiv; couldn't reach Semantic Scholar (rate limited) and "
        "OpenAlex (daily budget used up)",
    )


def test_source_that_answered_once_then_failed_counts_as_unreachable() -> None:
    attempts = [
        *_none("crossref"),
        _attempt("crossref", AttemptStatus.UNAVAILABLE),
        *_none("openalex"),
    ]
    assert _decide(attempts=attempts) == (
        Verdict.INCOMPLETE,
        "No match in OpenAlex; couldn't reach Crossref (unavailable)",
    )


def test_no_source_reachable() -> None:
    attempts = [
        _attempt("crossref", AttemptStatus.ERROR, "timeout"),
        _attempt("openalex", AttemptStatus.UNAVAILABLE, "daily budget used up"),
    ]
    assert _decide(attempts=attempts) == (
        Verdict.INCOMPLETE,
        "Couldn't reach Crossref (timeout) and OpenAlex (daily budget used up)",
    )


def test_failed_optional_source_is_not_named_and_does_not_block() -> None:
    attempts = [*_none(*CORE), _attempt("dblp", AttemptStatus.UNAVAILABLE, "bot check")]
    assert _decide(attempts=attempts) == (
        Verdict.NOT_FOUND,
        "Not found in Crossref, OpenAlex, Semantic Scholar or arXiv",
    )


def test_failed_arxiv_is_named_but_does_not_block() -> None:
    attempts = [
        *_none("crossref", "semanticscholar"),
        _attempt("arxiv", AttemptStatus.ERROR, "HTTP 429"),
    ]
    assert _decide(attempts=attempts) == (
        Verdict.NOT_FOUND,
        "Not found in Crossref or Semantic Scholar; couldn't reach arXiv (HTTP 429)",
    )


def test_only_optional_sources_failed() -> None:
    attempts = [_attempt("openlibrary", AttemptStatus.ERROR, "timeout")]
    assert _decide(attempts=attempts) == (
        Verdict.INCOMPLETE,
        "Couldn't reach Open Library (timeout)",
    )


def test_quorum_ignores_sources_that_were_not_asked() -> None:
    assert _decide(attempts=_none("crossref")) == (Verdict.NOT_FOUND, "Not found in Crossref")
    assert _decide(attempts=_none("openalex")) == (Verdict.NOT_FOUND, "Not found in OpenAlex")


def test_low_coverage_is_cant_check_not_not_found() -> None:
    attempts = _none("crossref", "openalex", "openlibrary")
    reason = "Books are often missing from these databases."
    assert _decide(low_coverage=True, reason=reason, attempts=attempts) == (
        Verdict.CANT_CHECK,
        "Not found in Crossref, OpenAlex or Open Library; books are often missing from these "
        "databases",
    )
    verdict, summary = _decide(low_coverage=True, attempts=attempts)
    assert verdict is Verdict.CANT_CHECK
    assert summary.startswith("Not found in Crossref, OpenAlex or Open Library; ")


def test_unreachable_wins_over_low_coverage() -> None:
    attempts = [*_none("openalex"), _attempt("crossref", AttemptStatus.ERROR)]
    verdict, summary = _decide(low_coverage=True, attempts=attempts)
    assert verdict is Verdict.INCOMPLETE
    assert summary == "No match in OpenAlex; couldn't reach Crossref (request failed)"


def test_no_attempts() -> None:
    assert _decide() == (Verdict.INCOMPLETE, "No sources were consulted")
