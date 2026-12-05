"""Arbitrary input must never crash the matcher, whatever a .bib file or a database returns."""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from citevet.match.compare import ArxivCheck, DoiCheck, compare
from citevet.match.rank import rank
from citevet.match.score import verify
from citevet.match.verdict import decide
from citevet.models import (
    Attempt,
    AttemptStatus,
    Author,
    Match,
    Reference,
    Verdict,
    Work,
    WorkType,
)

_TEXT = st.text(max_size=40)
_MAYBE_TEXT = st.none() | _TEXT
_TITLES = (
    st.none()
    | st.sampled_from(
        ["Attention Is All You Need", "Erratum: Attention Is All You Need", "Deep learning", ""]
    )
    | _TEXT
)
_PAGES = st.none() | st.sampled_from(["5998--6008", "123-30", "e1003456", "𐩀–𐩁", "pp. ²"]) | _TEXT
_AUTHORS = st.lists(st.builds(Author, family=_TEXT, given=_MAYBE_TEXT), max_size=4)
_YEARS = st.none() | st.integers(min_value=1000, max_value=2100)
_DOIS = st.none() | st.sampled_from(["10.1038/nature14539", "10.48550/arxiv.1706.03762"]) | _TEXT
_ARXIV = st.none() | st.sampled_from(["1706.03762", "hep-th/9901001"]) | _TEXT

_REFERENCES = st.builds(
    Reference,
    id=st.just("ref"),
    index=st.just(0),
    raw=_TEXT,
    title=_TITLES,
    authors=_AUTHORS,
    authors_truncated=st.booleans(),
    year=_YEARS,
    venue=st.none() | st.sampled_from(["NIPS", "arXiv", "Nature"]) | _TEXT,
    volume=_MAYBE_TEXT,
    pages=_PAGES,
    doi=_DOIS,
    arxiv_id=_ARXIV,
    entry_type=st.none() | st.sampled_from(["article", "book", "inproceedings"]),
)
_WORKS = st.builds(
    Work,
    source=st.sampled_from(["crossref", "arxiv", "semanticscholar"]),
    id=_TEXT,
    title=_TITLES,
    subtitle=_MAYBE_TEXT,
    authors=_AUTHORS,
    year=_YEARS,
    years=st.lists(st.integers(min_value=1000, max_value=2100), max_size=3),
    venue=st.none()
    | st.sampled_from(["Advances in Neural Information Processing Systems"])
    | _TEXT,
    volume=_MAYBE_TEXT,
    pages=_PAGES,
    doi=_DOIS,
    arxiv_id=_ARXIV,
    published_doi=_DOIS,
    type=st.sampled_from(list(WorkType)),
    cited_by=st.none() | st.integers(min_value=0, max_value=10**6),
)


@settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_REFERENCES, _WORKS, _WORKS)
def test_matcher_never_raises(cited: Reference, record: Work, other: Work) -> None:
    for via_identifier in (False, True):
        result = verify(cited, record, via_identifier=via_identifier)
        assert 0 <= result.title_score <= 100
        assert result.reason
    ranked = rank(cited, [record, other])
    assert all(verification.accepted for _, verification in ranked)
    issues = compare(
        cited,
        record,
        versions=[other],
        doi_check=DoiCheck(cited.doi or "10.1/x", None, other),
        arxiv_check=ArxivCheck(cited.arxiv_id or "x", other, None),
    )
    match = Match(work=record, method="search", title_score=100.0, author_match=True)
    verdict, summary = decide(
        checkable=True,
        low_coverage=False,
        reason=None,
        match=match,
        issues=issues,
        attempts=[Attempt(source=record.source, method="search", status=AttemptStatus.MATCH)],
    )
    assert verdict in (Verdict.VERIFIED, Verdict.MISMATCH)
    assert summary
