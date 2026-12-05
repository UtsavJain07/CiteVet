"""A hand-built report with every verdict and flag, for the renderer and command-line tests."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from citevet.models import (
    Attempt,
    AttemptStatus,
    Author,
    CheckResult,
    FieldName,
    Flag,
    Issue,
    Location,
    Match,
    Reference,
    Report,
    RunStats,
    Severity,
    SourceStats,
    Verdict,
    Work,
)

CREATED = datetime(2026, 12, 4, 9, 30, tzinfo=UTC)
HOSTILE_TITLE = (
    "Pipes | and `ticks` <script>alert(1)</script> [click](https://example.com) "
    "*stars* _under_ [bold]markup[/bold] &amp;\nsecond line"
)
HOSTILE_WARNING = "line 80: unexpected `}` | <b>bold</b> in entry"


def reference(
    key: str, line: int | None, title: str | None, entry_type: str = "article", **fields: Any
) -> Reference:
    location = Location(file="refs.bib", line=line, end_line=line + 6) if line else None
    return Reference(
        id=key,
        index=0,
        raw=f"@{entry_type}{{{key}, ...}}",
        key=key,
        entry_type=entry_type,
        title=title,
        location=location,
        **fields,
    )


def match(work: Work, method: str = "doi") -> Match:
    return Match(work=work, method=method, title_score=100.0, author_match=True)


def attempt(source: str, status: AttemptStatus, method: str = "search", **fields: Any) -> Attempt:
    return Attempt(source=source, method=method, status=status, **fields)


def verified() -> CheckResult:
    work = Work(
        source="crossref",
        id="10.1038/nature14539",
        url="https://doi.org/10.1038/nature14539",
        title="Deep learning",
        doi="10.1038/nature14539",
        year=2015,
    )
    return CheckResult(
        reference=reference("lecun2015deep", 1, "Deep learning", year=2015),
        verdict=Verdict.VERIFIED,
        summary="Matches Crossref 10.1038/nature14539",
        match=match(work),
        attempts=[attempt("crossref", AttemptStatus.MATCH, "doi", cached=True)],
    )


def verified_with_note() -> CheckResult:
    work = Work(
        source="crossref",
        id="10.1109/cvpr.2016.90",
        url="https://doi.org/10.1109/cvpr.2016.90",
        title="Deep Residual Learning for Image Recognition",
        doi="10.1109/cvpr.2016.90",
        year=2016,
    )
    return CheckResult(
        reference=reference(
            "he2016residual", 9, "Deep Residual Learning for Image Recognition", year=2015
        ),
        verdict=Verdict.VERIFIED,
        summary="Matches Crossref 10.1109/cvpr.2016.90; 1 minor note",
        match=match(work, "search"),
        issues=[
            Issue(
                field=FieldName.YEAR,
                severity=Severity.MINOR,
                message="Year differs: cited 2015, record 2016",
                cited="2015",
                found="2016",
            )
        ],
        flags=[Flag.DOI_SUGGESTED],
        suggested_doi="10.1109/cvpr.2016.90",
        attempts=[attempt("crossref", AttemptStatus.MATCH, candidates=5, elapsed_ms=412)],
    )


def preprint() -> CheckResult:
    work = Work(
        source="arxiv",
        id="1706.03762",
        url="https://arxiv.org/abs/1706.03762",
        title="Attention Is All You Need",
        arxiv_id="1706.03762",
        year=2017,
    )
    return CheckResult(
        reference=reference(
            "vaswani2017attention", 17, "Attention Is All You Need", arxiv_id="1706.03762"
        ),
        verdict=Verdict.VERIFIED,
        summary="Matches arXiv 1706.03762",
        match=match(work, "arxiv_id"),
        flags=[Flag.PUBLISHED_VERSION],
        published_version="10.5555/3295222.3295349",
        attempts=[attempt("arxiv", AttemptStatus.MATCH, "arxiv_id")],
    )


def mismatch() -> CheckResult:
    work = Work(
        source="semanticscholar",
        id="33998aff64ce51df8dee45989cdca4b6b1329ec4",
        url="https://www.semanticscholar.org/paper/33998aff64ce51df8dee45989cdca4b6b1329ec4",
        title="Graph Attention Networks",
        arxiv_id="1710.10903",
        year=2018,
    )
    return CheckResult(
        reference=reference(
            "smith2019graph",
            25,
            "Graph Attention Networks",
            authors=[Author(family="Smith", given="John")],
            year=2019,
        ),
        verdict=Verdict.MISMATCH,
        summary=(
            "Matches Semantic Scholar arXiv:1710.10903, but first author John Smith is not "
            "in the record's author list"
        ),
        match=match(work, "search"),
        issues=[
            Issue(
                field=FieldName.YEAR,
                severity=Severity.MINOR,
                message="Year differs: cited 2019, record 2018",
                cited="2019",
                found="2018",
            ),
            Issue(
                field=FieldName.AUTHORS,
                severity=Severity.MAJOR,
                message="First author John Smith is not in the record's author list",
                cited="John Smith",
                found="Petar Veličković, Guillem Cucurull, Arantxa Casanova and 3 more",
            ),
            Issue(
                field=FieldName.VENUE,
                severity=Severity.MAJOR,
                message="Venue differs: cited CVPR, record ICLR",
                cited="CVPR",
                found="ICLR",
            ),
        ],
        attempts=[
            attempt("crossref", AttemptStatus.NO_MATCH, candidates=5, elapsed_ms=380),
            attempt("semanticscholar", AttemptStatus.MATCH, candidates=1, elapsed_ms=990),
        ],
    )


def not_found() -> CheckResult:
    return CheckResult(
        reference=reference(
            "nguyen2021quantum",
            33,
            "Quantum Gradient Boosting for Protein Folding",
            doi="10.1234/qgb.2021.001",
        ),
        verdict=Verdict.NOT_FOUND,
        summary="Not found in Crossref, Semantic Scholar or OpenAlex",
        issues=[
            Issue(
                field=FieldName.DOI,
                severity=Severity.MAJOR,
                message="DOI 10.1234/qgb.2021.001 is not registered",
                cited="10.1234/qgb.2021.001",
            )
        ],
        attempts=[
            attempt("crossref", AttemptStatus.NO_MATCH, "doi"),
            attempt("doiorg", AttemptStatus.NO_MATCH, "doi"),
            attempt("crossref", AttemptStatus.NO_MATCH),
            attempt("semanticscholar", AttemptStatus.NO_MATCH),
            attempt("openalex", AttemptStatus.NO_MATCH),
        ],
    )


def retracted() -> CheckResult:
    doi = "10.1016/s0140-6736(97)11096-0"
    work = Work(
        source="crossref",
        id=doi,
        url=f"https://doi.org/{doi}",
        title="RETRACTED: Ileal-lymphoid-nodular hyperplasia, non-specific colitis",
        doi=doi,
        year=1998,
        is_retracted=True,
    )
    return CheckResult(
        reference=reference(
            "wakefield1998", 41, "Ileal-lymphoid-nodular hyperplasia, non-specific colitis"
        ),
        verdict=Verdict.VERIFIED,
        summary=f"Matches Crossref {doi}",
        match=match(work, "search"),
        flags=[Flag.RETRACTED, Flag.DOI_SUGGESTED],
        suggested_doi=doi,
    )


def duplicate() -> CheckResult:
    result = verified()
    return result.model_copy(
        update={
            "reference": reference("lecun2015nature", 49, "Deep learning", year=2015),
            "flags": [Flag.DUPLICATE],
            "duplicate_of": "lecun2015deep",
        }
    )


def incomplete() -> CheckResult:
    return CheckResult(
        reference=reference(
            "chen2021survey", 57, "A Survey on Contrastive Self-Supervised Learning"
        ),
        verdict=Verdict.INCOMPLETE,
        summary=(
            "No match in Crossref; couldn't reach OpenAlex (daily budget used up) and "
            "Semantic Scholar (request failed)"
        ),
        attempts=[
            attempt("crossref", AttemptStatus.NO_MATCH, candidates=5, elapsed_ms=650),
            attempt("semanticscholar", AttemptStatus.ERROR, detail="request failed"),
            attempt("openalex", AttemptStatus.UNAVAILABLE, detail="daily budget used up"),
        ],
    )


def cant_check() -> CheckResult:
    return CheckResult(
        reference=reference("pytorch", 65, "PyTorch", entry_type="software"),
        verdict=Verdict.CANT_CHECK,
        summary="Software repositories are outside the databases searched",
    )


def hostile() -> CheckResult:
    return CheckResult(
        reference=reference("odd|key`<i>", 72, HOSTILE_TITLE),
        verdict=Verdict.NOT_FOUND,
        summary="Not found in Crossref, Semantic Scholar or OpenAlex",
    )


def sample_report() -> Report:
    """Ten results in input order, covering every verdict and flag."""
    results = [
        verified(),
        verified_with_note(),
        preprint(),
        mismatch(),
        not_found(),
        retracted(),
        duplicate(),
        incomplete(),
        cant_check(),
        hostile(),
    ]
    results = [
        result.model_copy(update={"reference": result.reference.model_copy(update={"index": i})})
        for i, result in enumerate(results)
    ]
    return Report(
        version="0.1.0",
        created_at=CREATED,
        input="refs.bib",
        results=results,
        warnings=[HOSTILE_WARNING],
        stats=RunStats(
            references=len(results),
            seconds=12.3,
            sources={
                "crossref": SourceStats(requests=14, cache_hits=3),
                "openalex": SourceStats(requests=2, unavailable="daily budget used up"),
                "semanticscholar": SourceStats(requests=5, errors=2),
            },
        ),
    )


def all_verified_report() -> Report:
    """A report with nothing to fix."""
    return sample_report().model_copy(update={"results": [verified()], "warnings": []})
