from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import pytest
from fakes import FakeFetcher
from unit.pipeline.doubles import (
    ATTENTION_PREPRINT,
    LECUN,
    NATURE,
    NATURE_DOI,
    UNRELATED,
    VASWANI,
    FakeArxiv,
    FakeCrossref,
    FakeDataCite,
    FakeDoiOrg,
    FakeOpenAlex,
    FakeOpenLibrary,
    Fakes,
    FakeSemanticScholar,
    entry,
    every_source,
    names,
    nature_entry,
    record,
)

from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.match.verdict import decide
from citevet.models import (
    Attempt,
    AttemptStatus,
    CheckResult,
    FieldName,
    Flag,
    Reference,
    Severity,
    Verdict,
    WorkType,
)
from citevet.net.types import HttpResponse
from citevet.pipeline.cascade import (
    INTERNAL_ERROR,
    CacheTrackingFetcher,
    Cascade,
    Prefetched,
    prefetch,
)
from citevet.sources import CrossrefSource, SourceSet

MATCH = AttemptStatus.MATCH
NO_MATCH = AttemptStatus.NO_MATCH
ERROR = AttemptStatus.ERROR
UNAVAILABLE = AttemptStatus.UNAVAILABLE
NOT_FOUND_EVERYWHERE = "Not found in Crossref, Semantic Scholar, OpenAlex or DBLP"


@pytest.fixture
def fakes(settings: Settings) -> Fakes:
    return Fakes(settings)


def statuses(result: CheckResult) -> list[tuple[str, str, AttemptStatus]]:
    return [(attempt.source, attempt.method, attempt.status) for attempt in result.attempts]


def attention_entry(**fields: object) -> Reference:
    values: dict[str, object] = {
        "title": "Attention Is All You Need",
        "authors": VASWANI,
        "year": 2017,
        "venue": "Advances in Neural Information Processing Systems",
    }
    values.update(fields)
    return entry("vaswani2017", entry_type="inproceedings", **values)


# --- not checkable ------------------------------------------------------------------------------


async def test_web_page_is_cant_check_without_any_request(fakes: Fakes, settings: Settings) -> None:
    ref = entry(
        "pytorch",
        entry_type="online",
        title="PyTorch documentation",
        url="https://pytorch.org/docs/stable/",
    )

    result = await Cascade(every_source(fakes), settings).check(ref)

    assert result.verdict is Verdict.CANT_CHECK
    assert result.summary == "Web pages are outside the databases searched"
    assert result.attempts == []
    assert fakes.log == []


# --- DOI ----------------------------------------------------------------------------------------


async def test_doi_match_ends_the_lookup(fakes: Fakes, settings: Settings) -> None:
    crossref = FakeCrossref(fakes, dois={NATURE_DOI: NATURE})

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(
        nature_entry(doi=NATURE_DOI)
    )

    assert result.verdict is Verdict.VERIFIED
    assert result.summary == "Matches Crossref 10.1038/nature14539"
    assert result.match is not None
    assert result.match.method == "doi"
    assert result.match.work == NATURE
    assert result.match.author_match
    assert fakes.log == [("crossref", "by_doi", NATURE_DOI)]
    [attempt] = result.attempts
    assert attempt.model_dump(exclude={"elapsed_ms"}) == {
        "source": "crossref",
        "method": "doi",
        "status": MATCH,
        "query": NATURE_DOI,
        "candidates": 1,
        "detail": None,
        "cached": False,
    }
    assert attempt.elapsed_ms >= 0


async def test_doi_unknown_to_crossref_is_asked_of_datacite(
    fakes: Fakes, settings: Settings
) -> None:
    doi = "10.1234/survey.2019"
    survey = record(
        "Annual survey of coastal erosion",
        source="datacite",
        doi=doi,
        authors=names("Ana Silva"),
        year=2019,
        type=WorkType.REPORT,
    )
    datacite = FakeDataCite(fakes, dois={doi: survey})
    ref = entry(
        "silva2019",
        title="Annual survey of coastal erosion",
        authors=names("Ana Silva"),
        year=2019,
        doi=doi,
    )

    result = await Cascade(every_source(fakes, datacite=datacite), settings).check(ref)

    assert result.verdict is Verdict.VERIFIED
    assert fakes.asked() == ["crossref", "datacite"]
    assert statuses(result) == [("crossref", "doi", NO_MATCH), ("datacite", "doi", MATCH)]
    assert result.attempts[0].detail == "no record for this DOI"


@pytest.mark.parametrize(
    "doi",
    [
        "10.48550/arxiv.2101.00001",
        "10.5281/zenodo.1234567",
        "10.6084/m9.figshare.123",
        "10.5061/dryad.abc123",
        "10.17605/osf.io/abcde",
        "10.7910/dvn/xyz789",
    ],
)
async def test_datacite_is_asked_first_for_its_prefixes(
    fakes: Fakes, settings: Settings, doi: str
) -> None:
    ref = entry("deposit", title="Measurements of river flow in spring", year=2020, doi=doi)

    await Cascade(every_source(fakes), settings).check(ref)

    assert fakes.asked()[:3] == ["datacite", "crossref", "doiorg"]


async def test_unregistered_doi_without_a_match_is_not_found(
    fakes: Fakes, settings: Settings
) -> None:
    doi = "10.1038/not-a-real-doi"

    result = await Cascade(every_source(fakes), settings).check(
        nature_entry(title="Evidence for a missing link in citation networks", doi=doi)
    )

    assert result.verdict is Verdict.NOT_FOUND
    # doi.org holds no records, so it is never listed among the sources that lack the work.
    assert result.summary == "Not found in Crossref, DataCite, Semantic Scholar, OpenAlex or DBLP"
    assert [(issue.field, issue.severity, issue.message) for issue in result.issues] == [
        (FieldName.DOI, Severity.MAJOR, f"DOI {doi} is not registered")
    ]
    [doiorg] = [attempt for attempt in result.attempts if attempt.source == "doiorg"]
    assert (doiorg.status, doiorg.detail) == (NO_MATCH, "the DOI is not registered")


async def test_unregistered_doi_of_a_real_work_is_a_mismatch(
    fakes: Fakes, settings: Settings
) -> None:
    doi = "10.1038/not-a-real-doi"
    crossref = FakeCrossref(fakes, results=[NATURE])

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(
        nature_entry(doi=doi)
    )

    assert result.verdict is Verdict.MISMATCH
    assert result.summary == f"Matches Crossref {NATURE_DOI}, but DOI {doi} is not registered"
    assert result.match is not None
    assert result.match.method == "search"
    assert result.flags == []


async def test_doi_registered_with_another_agency_is_cant_check(
    fakes: Fakes, settings: Settings
) -> None:
    doiorg = FakeDoiOrg(fakes, registered=True)

    result = await Cascade(every_source(fakes, doiorg=doiorg), settings).check(
        nature_entry(title="A study registered with another agency", doi="10.11501/jalc.123")
    )

    assert result.verdict is Verdict.CANT_CHECK
    assert result.summary == (
        "Not found in Crossref, DataCite, Semantic Scholar, OpenAlex or DBLP; the DOI is "
        "registered, but not with Crossref or DataCite, so its record could not be read"
    )
    assert result.issues == []


async def test_doi_of_another_work_then_search_finds_the_cited_one(
    fakes: Fakes, settings: Settings
) -> None:
    assert UNRELATED.doi is not None
    crossref = FakeCrossref(fakes, dois={UNRELATED.doi: UNRELATED}, results=[NATURE])

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(
        nature_entry(doi=UNRELATED.doi)
    )

    assert result.verdict is Verdict.MISMATCH
    assert result.match is not None
    assert (result.match.work, result.match.method) == (NATURE, "search")
    assert statuses(result) == [("crossref", "doi", NO_MATCH), ("crossref", "search", MATCH)]
    assert result.attempts[0].detail == "resolves to a different work"
    [issue] = result.major_issues
    assert issue.field is FieldName.DOI
    assert issue.message == (
        f"DOI {UNRELATED.doi} belongs to another work: A survey of protein folding kinetics"
    )
    assert "doiorg" not in fakes.asked()


async def test_doi_of_another_work_and_no_match_is_not_found_with_the_reason(
    fakes: Fakes, settings: Settings
) -> None:
    assert UNRELATED.doi is not None
    crossref = FakeCrossref(fakes, dois={UNRELATED.doi: UNRELATED})

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(
        nature_entry(doi=UNRELATED.doi)
    )

    assert result.verdict is Verdict.NOT_FOUND
    assert [issue.message for issue in result.issues] == [
        f"DOI {UNRELATED.doi} belongs to another work: A survey of protein folding kinetics"
    ]


async def test_entry_without_a_title_is_never_said_to_cite_another_work(
    fakes: Fakes, settings: Settings
) -> None:
    assert UNRELATED.doi is not None
    crossref = FakeCrossref(fakes, dois={UNRELATED.doi: UNRELATED})
    ref = entry("anonymous", entry_type="misc", doi=UNRELATED.doi, year=2011)

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(ref)

    assert result.verdict is Verdict.CANT_CHECK
    assert result.summary == "There is no title to compare with the record its DOI points to"
    assert result.issues == []
    assert result.attempts[0].detail == "the entry has no title to compare with this record"
    assert fakes.asked() == ["crossref"]


async def test_failed_doi_lookup_goes_on_to_the_next_source(
    fakes: Fakes, settings: Settings
) -> None:
    crossref = FakeCrossref(fakes, dois={NATURE_DOI: SourceError("crossref", "timed out")})
    datacite = FakeDataCite(fakes, dois={NATURE_DOI: NATURE})

    result = await Cascade(
        every_source(fakes, crossref=crossref, datacite=datacite), settings
    ).check(nature_entry(doi=NATURE_DOI))

    assert result.verdict is Verdict.VERIFIED
    assert statuses(result) == [("crossref", "doi", ERROR), ("datacite", "doi", MATCH)]
    assert result.attempts[0].detail == "timed out"


@pytest.mark.parametrize(
    ("registered", "verdict"),
    [
        pytest.param(True, Verdict.INCOMPLETE, id="registered"),
        pytest.param(SourceError("doiorg", "timed out"), Verdict.INCOMPLETE, id="unknown"),
        pytest.param(False, Verdict.NOT_FOUND, id="not-registered"),
    ],
)
async def test_datacite_must_answer_unless_the_doi_is_known_to_be_unregistered(
    fakes: Fakes, settings: Settings, registered: bool | SourceError, verdict: Verdict
) -> None:
    datacite = FakeDataCite(fakes, dois={"10.1234/x": SourceError("datacite", "HTTP 502")})
    doiorg = FakeDoiOrg(fakes, registered=registered)

    result = await Cascade(every_source(fakes, datacite=datacite, doiorg=doiorg), settings).check(
        nature_entry(title="A report that may live in DataCite", doi="10.1234/x")
    )

    assert result.verdict is verdict
    if verdict is Verdict.INCOMPLETE:
        assert result.summary.endswith("couldn't reach DataCite (HTTP 502)")


@pytest.mark.parametrize("failing", ["crossref", "datacite"])
async def test_failed_doi_lookup_is_never_taken_for_a_doi_registered_elsewhere(
    fakes: Fakes, settings: Settings, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    told: list[dict[str, object]] = []

    def spy(**arguments: Any) -> tuple[Verdict, str]:
        told.append(arguments)
        return decide(**arguments)

    monkeypatch.setattr("citevet.pipeline.cascade.decide", spy)
    error = {"10.1234/x": SourceError(failing, "timed out")}
    sources = every_source(
        fakes,
        crossref=FakeCrossref(fakes, dois=error if failing == "crossref" else {}),
        datacite=FakeDataCite(fakes, dois=error if failing == "datacite" else {}),
        doiorg=FakeDoiOrg(fakes, registered=True),
    )

    result = await Cascade(sources, settings).check(
        nature_entry(title="A report that may live with either agency", doi="10.1234/x")
    )

    assert result.verdict is Verdict.INCOMPLETE
    [arguments] = told
    assert (arguments["low_coverage"], arguments["reason"]) == (False, None)


async def test_doi_whose_record_could_not_be_read_does_not_spoil_a_match(
    fakes: Fakes, settings: Settings
) -> None:
    doi = "10.5555/2969033.2969125"
    crossref = FakeCrossref(fakes, dois={doi: SourceError("crossref", "timed out")})
    doiorg = FakeDoiOrg(fakes, registered=True)
    found = NATURE.model_copy(update={"source": "semanticscholar", "id": "a1b2c3"})
    semanticscholar = FakeSemanticScholar(fakes, results=[found])

    result = await Cascade(
        every_source(fakes, crossref=crossref, doiorg=doiorg, semanticscholar=semanticscholar),
        settings,
    ).check(nature_entry(doi=doi))

    assert result.verdict is Verdict.VERIFIED
    assert result.summary == "Matches Semantic Scholar 10.1038/nature14539; 1 minor note"
    [issue] = result.issues
    assert (issue.field, issue.severity, issue.cited) == (FieldName.DOI, Severity.MINOR, doi)


# --- arXiv --------------------------------------------------------------------------------------


async def test_arxiv_id_is_read_from_the_prefetched_batch(fakes: Fakes, settings: Settings) -> None:
    prefetched = Prefetched(
        arxiv={"1706.03762": ATTENTION_PREPRINT},
        arxiv_requested=frozenset({"1706.03762"}),
        arxiv_elapsed_ms=120,
        arxiv_cached=True,
    )

    result = await Cascade(every_source(fakes), settings).check(
        attention_entry(arxiv_id="1706.03762"), prefetched
    )

    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.method == "arxiv_id"
    assert fakes.log == []
    assert result.attempts == [
        Attempt(
            source="arxiv",
            method="arxiv_id",
            status=MATCH,
            query="1706.03762",
            candidates=1,
            cached=True,
            elapsed_ms=120,
        )
    ]
    # A NeurIPS citation is not a preprint citation, and arXiv DOIs are never suggested.
    assert result.flags == []


async def test_arxiv_id_outside_the_batch_is_looked_up_on_its_own(
    fakes: Fakes, settings: Settings
) -> None:
    arxiv = FakeArxiv(fakes, ids={"1706.03762": ATTENTION_PREPRINT})

    result = await Cascade(every_source(fakes, arxiv=arxiv), settings).check(
        attention_entry(arxiv_id="1706.03762")
    )

    assert result.verdict is Verdict.VERIFIED
    assert fakes.log == [("arxiv", "by_id", "1706.03762")]


async def test_unknown_arxiv_id_is_reported(fakes: Fakes, settings: Settings) -> None:
    ref = entry(
        "ghost",
        title="A transformer for nothing in particular",
        authors=names("Jane Doe"),
        year=2017,
        arxiv_id="1706.99999",
    )
    prefetched = Prefetched(arxiv_requested=frozenset({"1706.99999"}))

    result = await Cascade(every_source(fakes), settings).check(ref, prefetched)

    assert result.verdict is Verdict.NOT_FOUND
    assert result.attempts[0].detail == "arXiv has no paper with this id"
    assert [issue.message for issue in result.major_issues] == [
        "arXiv id 1706.99999 does not exist"
    ]
    # A bare arXiv id is a preprint citation, so arXiv is searched right after Crossref.
    assert fakes.asked() == ["crossref", "arxiv", "semanticscholar", "openalex", "dblp"]


async def test_arxiv_id_of_another_work(fakes: Fakes, settings: Settings) -> None:
    prefetched = Prefetched(
        arxiv={"1706.03762": ATTENTION_PREPRINT}, arxiv_requested=frozenset({"1706.03762"})
    )

    result = await Cascade(every_source(fakes), settings).check(
        nature_entry(arxiv_id="1706.03762"), prefetched
    )

    assert result.verdict is Verdict.NOT_FOUND
    assert result.attempts[0].detail == "resolves to a different work"
    assert [issue.message for issue in result.issues] == [
        "arXiv id 1706.03762 belongs to another work: Attention Is All You Need"
    ]


async def test_failed_arxiv_batch_leaves_arxiv_citations_incomplete(
    fakes: Fakes, settings: Settings
) -> None:
    failure = Attempt(
        source="arxiv", method="arxiv_id", status=ERROR, detail="HTTP 503 after 5 attempts"
    )
    prefetched = Prefetched(arxiv_failure=failure, arxiv_requested=frozenset({"1706.03762"}))

    result = await Cascade(every_source(fakes), settings).check(
        attention_entry(arxiv_id="1706.03762"), prefetched
    )

    assert result.attempts[0] == failure.model_copy(update={"query": "1706.03762"})
    assert result.verdict is Verdict.INCOMPLETE
    assert result.summary == (
        "No match in Crossref, Semantic Scholar, OpenAlex and DBLP; "
        "couldn't reach arXiv (HTTP 503 after 5 attempts)"
    )


async def test_doi_match_keeps_the_arxiv_record_as_a_version(
    fakes: Fakes, settings: Settings
) -> None:
    published = record(
        "Attention Is All You Need",
        doi="10.5555/3295222.3295349",
        authors=VASWANI,
        year=2017,
        venue="Advances in Neural Information Processing Systems",
        type=WorkType.PROCEEDINGS,
    )
    crossref = FakeCrossref(fakes, dois={"10.5555/3295222.3295349": published})
    prefetched = Prefetched(
        arxiv={"1706.03762": ATTENTION_PREPRINT}, arxiv_requested=frozenset({"1706.03762"})
    )

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(
        attention_entry(doi="10.5555/3295222.3295349", arxiv_id="1706.03762"), prefetched
    )

    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.work == published
    assert statuses(result) == [("crossref", "doi", MATCH), ("arxiv", "arxiv_id", MATCH)]
    assert result.issues == []


async def test_prefetch_asks_arxiv_once_for_every_id(fakes: Fakes) -> None:
    arxiv = FakeArxiv(fakes, ids={"1706.03762": ATTENTION_PREPRINT})
    refs = [
        entry("a", title="A", arxiv_id="1706.03762"),
        entry("b", title="B"),
        entry("c", title="C", arxiv_id="1706.03762"),
        entry("d", title="D", arxiv_id="hep-th/9711200"),
    ]

    prefetched = await prefetch(every_source(fakes, arxiv=arxiv), refs)

    assert fakes.log == [("arxiv", "by_ids", "1706.03762,hep-th/9711200")]
    assert prefetched.arxiv == {"1706.03762": ATTENTION_PREPRINT}
    assert prefetched.arxiv_requested == {"1706.03762", "hep-th/9711200"}
    assert prefetched.arxiv_failure is None


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (SourceError("arxiv", "HTTP 503 after 5 attempts"), ERROR),
        (SourceUnavailable("arxiv", "offline, and the response is not cached"), UNAVAILABLE),
    ],
)
async def test_prefetch_failure_is_returned_not_raised(
    fakes: Fakes, error: SourceError, status: AttemptStatus
) -> None:
    arxiv = FakeArxiv(fakes, batch_error=error)

    prefetched = await prefetch(every_source(fakes, arxiv=arxiv), [entry(arxiv_id="1706.03762")])

    assert prefetched.arxiv == {}
    assert prefetched.arxiv_requested == {"1706.03762"}
    assert prefetched.arxiv_failure is not None
    assert prefetched.arxiv_failure.status is status
    assert prefetched.arxiv_failure.detail == error.message


async def test_prefetch_skips_arxiv_when_it_is_unavailable(fakes: Fakes) -> None:
    fakes.fetcher.unavailable["arxiv"] = "access refused (HTTP 403)"

    prefetched = await prefetch(every_source(fakes), [entry(arxiv_id="1706.03762")])

    assert fakes.log == []
    assert prefetched.arxiv_failure is not None
    assert prefetched.arxiv_failure.status is UNAVAILABLE
    assert prefetched.arxiv_failure.detail == "access refused (HTTP 403)"


async def test_prefetch_without_arxiv_ids_or_arxiv_asks_nothing(fakes: Fakes) -> None:
    assert await prefetch(every_source(fakes), [nature_entry()]) == Prefetched()
    assert await prefetch(SourceSet(), [entry(arxiv_id="1706.03762")]) == Prefetched()
    assert fakes.log == []


# --- ISBN ---------------------------------------------------------------------------------------


async def test_isbn_lookup_matches_a_book(fakes: Fakes, settings: Settings) -> None:
    authors = names("Ian Goodfellow", "Yoshua Bengio", "Aaron Courville")
    book = record(
        "Deep Learning",
        source="openlibrary",
        id="OL26455783M",
        authors=authors,
        year=2016,
        years=[2016],
        type=WorkType.BOOK,
        isbns=["9780262035613"],
    )
    openlibrary = FakeOpenLibrary(fakes, isbns={"9780262035613": book})
    ref = entry(
        "goodfellow2016",
        entry_type="book",
        title="Deep Learning",
        authors=authors,
        year=2016,
        publisher="MIT Press",
        isbn="9780262035613",
    )

    result = await Cascade(every_source(fakes, openlibrary=openlibrary), settings).check(ref)

    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.method == "isbn"
    assert fakes.asked() == ["openlibrary"]


async def test_paper_with_its_proceedings_isbn_is_checked_as_a_paper(
    fakes: Fakes, settings: Settings
) -> None:
    # ACM's export of a NeurIPS paper gives the ISBN of the proceedings volume.
    ref = entry(
        "doe2017",
        entry_type="inproceedings",
        title="Recurrent attention lattices for zero-shot program synthesis",
        authors=names("Jane Doe", "John Roe"),
        year=2017,
        venue="Proceedings of the 31st International Conference on Neural Information "
        "Processing Systems",
        publisher="Curran Associates Inc.",
        isbn="9781510860964",
    )

    result = await Cascade(every_source(fakes), settings).check(ref)

    assert result.verdict is Verdict.NOT_FOUND
    assert result.summary == NOT_FOUND_EVERYWHERE
    assert "openlibrary" not in fakes.asked()


async def test_isbn_of_a_chapter_is_not_looked_up(fakes: Fakes, settings: Settings) -> None:
    volume = record(
        "Neural Networks: Tricks of the Trade",
        source="openlibrary",
        id="OL25563443M",
        year=2012,
        type=WorkType.BOOK,
        isbns=["9783642352881"],
    )
    openlibrary = FakeOpenLibrary(fakes, isbns={"9783642352881": volume})
    ref = entry(
        "bengio2012practical",
        entry_type="incollection",
        title="Practical recommendations for gradient-based training of deep architectures",
        authors=names("Yoshua Bengio"),
        year=2012,
        venue="Neural Networks: Tricks of the Trade",
        isbn="9783642352881",
    )

    result = await Cascade(every_source(fakes, openlibrary=openlibrary), settings).check(ref)

    assert ("by_isbn", "9783642352881") not in fakes.calls("openlibrary")
    assert [attempt.method for attempt in result.attempts if attempt.method != "search"] == []


async def test_book_whose_doi_has_no_record_is_looked_up_by_isbn(
    fakes: Fakes, settings: Settings
) -> None:
    authors = names("Ian Goodfellow", "Yoshua Bengio", "Aaron Courville")
    book = record(
        "Deep Learning",
        source="openlibrary",
        id="OL26455783M",
        authors=authors,
        year=2016,
        type=WorkType.BOOK,
        isbns=["9780262035613"],
    )
    openlibrary = FakeOpenLibrary(fakes, isbns={"9780262035613": book})
    doiorg = FakeDoiOrg(fakes, registered=True)
    ref = entry(
        "goodfellow2016",
        entry_type="misc",
        title="Deep Learning",
        authors=authors,
        year=2016,
        doi="10.5555/3086952",
        isbn="9780262035613",
    )

    result = await Cascade(
        every_source(fakes, openlibrary=openlibrary, doiorg=doiorg), settings
    ).check(ref)

    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.method == "isbn"


# --- search -------------------------------------------------------------------------------------


async def test_search_order_for_a_journal_article(fakes: Fakes, settings: Settings) -> None:
    result = await Cascade(every_source(fakes), settings).check(nature_entry())

    # arXiv is not searched: Semantic Scholar and OpenAlex both index it fully.
    assert fakes.asked() == ["crossref", "semanticscholar", "openalex", "dblp"]
    assert result.verdict is Verdict.NOT_FOUND
    assert result.summary == NOT_FOUND_EVERYWHERE
    crossref, *others = result.attempts
    assert crossref.query == "LeCun, Bengio, Hinton, Deep learning, Nature, 2015"
    assert {attempt.query for attempt in others} == {"Deep learning"}


async def test_arxiv_search_is_the_fallback_when_both_broad_indexes_fail(
    fakes: Fakes, settings: Settings
) -> None:
    semanticscholar = FakeSemanticScholar(
        fakes, results=SourceError("semanticscholar", "HTTP 429 after 5 attempts")
    )
    fakes.fetcher.unavailable["openalex"] = "daily budget used up"
    arxiv = FakeArxiv(fakes, results=[ATTENTION_PREPRINT])

    result = await Cascade(
        every_source(fakes, semanticscholar=semanticscholar, arxiv=arxiv), settings
    ).check(attention_entry())

    assert fakes.asked() == ["crossref", "semanticscholar", "arxiv"]
    assert statuses(result) == [
        ("crossref", "search", NO_MATCH),
        ("semanticscholar", "search", ERROR),
        ("openalex", "search", UNAVAILABLE),
        ("arxiv", "search", MATCH),
    ]
    assert result.attempts[2].detail == "daily budget used up"
    assert result.verdict is Verdict.VERIFIED


async def test_preprint_citation_searches_arxiv_right_after_crossref(
    fakes: Fakes, settings: Settings
) -> None:
    await Cascade(every_source(fakes), settings).check(attention_entry(venue="arXiv preprint"))

    assert fakes.asked() == ["crossref", "arxiv", "semanticscholar", "openalex", "dblp"]


async def test_book_is_searched_in_open_library_after_crossref(
    fakes: Fakes, settings: Settings
) -> None:
    ref = entry(
        "kuhn1962",
        entry_type="book",
        title="The Structure of Scientific Revolutions",
        authors=names("Thomas Kuhn"),
        year=1962,
        publisher="University of Chicago Press",
    )

    result = await Cascade(every_source(fakes), settings).check(ref)

    assert fakes.asked() == ["crossref", "openlibrary", "semanticscholar", "openalex", "dblp"]
    assert result.verdict is Verdict.CANT_CHECK
    assert result.summary == (
        "Not found in Crossref, Open Library, Semantic Scholar, OpenAlex or DBLP; "
        "books are often missing from the databases searched"
    )


async def test_openalex_is_not_searched_without_a_title(fakes: Fakes, settings: Settings) -> None:
    ref = entry(
        "untitled",
        entry_type="misc",
        authors=names("Jane Doe"),
        venue="Proceedings of the Royal Society of Edinburgh",
        year=1931,
        doi="10.1017/not-registered",
    )

    result = await Cascade(every_source(fakes), settings).check(ref)

    assert "openalex" not in fakes.asked()
    assert fakes.calls("crossref")[-1] == (
        "search",
        "Doe, Proceedings of the Royal Society of Edinburgh, 1931",
    )
    assert result.verdict is Verdict.NOT_FOUND


async def test_first_accepted_record_ends_the_search(fakes: Fakes, settings: Settings) -> None:
    found = NATURE.model_copy(update={"source": "semanticscholar", "id": "abc123"})
    semanticscholar = FakeSemanticScholar(fakes, results=[UNRELATED, found])

    result = await Cascade(every_source(fakes, semanticscholar=semanticscholar), settings).check(
        nature_entry()
    )

    assert fakes.asked() == ["crossref", "semanticscholar"]
    assert fakes.calls("semanticscholar") == [("search", "Deep learning"), ("details", "abc123")]
    assert result.verdict is Verdict.VERIFIED
    assert result.summary == "Matches Semantic Scholar 10.1038/nature14539"
    assert result.attempts[1].candidates == 2
    assert result.match is not None
    assert result.match.method == "search"


async def test_unavailable_source_is_recorded_without_being_asked(
    fakes: Fakes, settings: Settings
) -> None:
    fakes.fetcher.unavailable["semanticscholar"] = "circuit open after 5 failures"

    result = await Cascade(every_source(fakes), settings).check(nature_entry())

    assert "semanticscholar" not in fakes.asked()
    assert [attempt for attempt in result.attempts if attempt.source == "semanticscholar"] == [
        Attempt(
            source="semanticscholar",
            method="search",
            status=UNAVAILABLE,
            query="Deep learning",
            detail="circuit open after 5 failures",
        )
    ]
    # OpenAlex answered for the broad indexes, so "not found" still holds.
    assert result.verdict is Verdict.NOT_FOUND


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (SourceError("crossref", "timed out after 4 attempts"), ERROR),
        (SourceUnavailable("crossref", "timed out after 4 attempts"), UNAVAILABLE),
    ],
)
async def test_crossref_failure_makes_an_unmatched_entry_incomplete(
    fakes: Fakes, settings: Settings, error: SourceError, status: AttemptStatus
) -> None:
    crossref = FakeCrossref(fakes, results=error)

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(nature_entry())

    assert result.attempts[0].status is status
    assert result.verdict is Verdict.INCOMPLETE
    assert result.summary == (
        "No match in Semantic Scholar, OpenAlex and DBLP; "
        "couldn't reach Crossref (timed out after 4 attempts)"
    )


async def test_accepted_search_record_is_refined_by_its_source(
    fakes: Fakes, settings: Settings
) -> None:
    fuller = NATURE.model_copy(update={"is_retracted": True, "cited_by": 90000})
    crossref = FakeCrossref(fakes, results=[NATURE], details=fuller)

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(nature_entry())

    assert fakes.calls("crossref") == [
        ("search", "LeCun, Bengio, Hinton, Deep learning, Nature, 2015"),
        ("details", NATURE_DOI),
    ]
    assert result.match is not None
    assert result.match.work == fuller
    assert Flag.RETRACTED in result.flags


async def test_details_failure_keeps_the_search_record(fakes: Fakes, settings: Settings) -> None:
    crossref = FakeCrossref(
        fakes, results=[NATURE], details=SourceError("crossref", "HTTP 500 after 4 attempts")
    )

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(nature_entry())

    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.work == NATURE


# --- flags --------------------------------------------------------------------------------------


async def test_retracted_record_is_flagged(fakes: Fakes, settings: Settings) -> None:
    retracted = NATURE.model_copy(update={"is_retracted": True})
    crossref = FakeCrossref(fakes, dois={NATURE_DOI: retracted})

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(
        nature_entry(doi=NATURE_DOI)
    )

    assert result.verdict is Verdict.VERIFIED
    assert result.flags == [Flag.RETRACTED]


async def test_preprint_citation_learns_of_the_published_version(
    fakes: Fakes, settings: Settings
) -> None:
    published = record(
        "Attention is All you Need",
        source="openalex",
        id="W2963403868",
        doi="10.5555/3295222.3295349",
        authors=VASWANI,
        year=2017,
        years=[2017],
        venue="Advances in Neural Information Processing Systems",
        type=WorkType.PROCEEDINGS,
    )
    preprint = ATTENTION_PREPRINT.model_copy(update={"source": "openalex", "id": "W2626778328"})
    openalex = FakeOpenAlex(fakes, results=[published, preprint])

    result = await Cascade(every_source(fakes, openalex=openalex), settings).check(
        attention_entry(venue="arXiv preprint arXiv:1706.03762")
    )

    assert result.match is not None
    assert result.match.work.id == "W2626778328"
    assert result.flags == [Flag.PUBLISHED_VERSION]
    assert result.published_version == "10.5555/3295222.3295349"
    assert result.suggested_doi is None


async def test_published_doi_known_to_the_preprint_record(fakes: Fakes, settings: Settings) -> None:
    preprint = ATTENTION_PREPRINT.model_copy(update={"published_doi": "10.5555/3295222.3295349"})
    prefetched = Prefetched(
        arxiv={"1706.03762": preprint}, arxiv_requested=frozenset({"1706.03762"})
    )

    preprint_citation = await Cascade(every_source(fakes), settings).check(
        attention_entry(venue=None, arxiv_id="1706.03762"), prefetched
    )
    neurips_citation = await Cascade(every_source(fakes), settings).check(
        attention_entry(arxiv_id="1706.03762"), prefetched
    )

    assert preprint_citation.flags == [Flag.PUBLISHED_VERSION]
    assert preprint_citation.published_version == "10.5555/3295222.3295349"
    assert neurips_citation.flags == []
    assert neurips_citation.published_version is None


async def test_published_version_is_not_flagged_when_already_cited(
    fakes: Fakes, settings: Settings
) -> None:
    preprint = ATTENTION_PREPRINT.model_copy(update={"published_doi": "10.5555/3295222.3295349"})
    prefetched = Prefetched(
        arxiv={"1706.03762": preprint}, arxiv_requested=frozenset({"1706.03762"})
    )
    crossref = FakeCrossref(fakes, dois={"10.5555/3295222.3295349": None})

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(
        attention_entry(venue="arXiv", doi="10.5555/3295222.3295349", arxiv_id="1706.03762"),
        prefetched,
    )

    assert result.match is not None
    assert result.match.method == "arxiv_id"
    assert Flag.PUBLISHED_VERSION not in result.flags


@pytest.mark.parametrize(
    ("found_doi", "cited_doi", "suggested"),
    [
        pytest.param(NATURE_DOI, None, NATURE_DOI, id="plain-doi"),
        pytest.param("10.48550/arxiv.1706.03762", None, None, id="arxiv-doi"),
        pytest.param(None, None, None, id="no-doi"),
        pytest.param(NATURE_DOI, NATURE_DOI, None, id="already-cited"),
    ],
)
async def test_doi_is_suggested_only_when_useful(
    fakes: Fakes,
    settings: Settings,
    found_doi: str | None,
    cited_doi: str | None,
    suggested: str | None,
) -> None:
    found = NATURE.model_copy(update={"source": "semanticscholar", "id": "abc", "doi": found_doi})
    semanticscholar = FakeSemanticScholar(fakes, results=[found])
    crossref = FakeCrossref(fakes, dois={NATURE_DOI: None})

    result = await Cascade(
        every_source(fakes, crossref=crossref, semanticscholar=semanticscholar), settings
    ).check(nature_entry(doi=cited_doi))

    assert result.suggested_doi == suggested
    assert (Flag.DOI_SUGGESTED in result.flags) is (suggested is not None)


# --- failures and caching -----------------------------------------------------------------------


async def test_unexpected_error_becomes_an_incomplete_result(
    fakes: Fakes, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    semanticscholar = FakeSemanticScholar(fakes, results=RuntimeError("parser bug"))

    with caplog.at_level(logging.ERROR, logger="citevet.pipeline.cascade"):
        result = await Cascade(
            every_source(fakes, semanticscholar=semanticscholar), settings
        ).check(nature_entry())

    assert result.verdict is Verdict.INCOMPLETE
    assert result.summary == INTERNAL_ERROR
    assert statuses(result) == [("crossref", "search", NO_MATCH)]
    assert "Internal error while checking lecun2015" in caplog.text
    assert "parser bug" in caplog.text


def _crossref_lookup(fixture_text: Callable[[str], str], *, from_cache: bool) -> FakeFetcher:
    payload = json.loads(fixture_text("sources/crossref/work_journal_article.json"))
    url = f"https://api.crossref.org/works/{NATURE_DOI}"
    fetcher = FakeFetcher()
    response = HttpResponse(
        status=200,
        url=url,
        text=json.dumps(payload),
        headers={"content-type": "application/json"},
        from_cache=from_cache,
    )
    fetcher.add(url, response)
    return fetcher


@pytest.mark.parametrize("from_cache", [True, False])
async def test_attempts_say_whether_the_answer_came_from_the_cache(
    settings: Settings, fixture_text: Callable[[str], str], from_cache: bool
) -> None:
    fetcher = _crossref_lookup(fixture_text, from_cache=from_cache)
    sources = SourceSet(crossref=CrossrefSource(CacheTrackingFetcher(fetcher), settings))

    result = await Cascade(sources, settings).check(
        nature_entry(authors=LECUN, doi=NATURE_DOI, volume="521", pages="436--444")
    )

    assert result.verdict is Verdict.VERIFIED
    assert result.attempts[0].cached is from_cache


async def test_without_the_tracking_wrapper_attempts_are_not_marked_cached(
    settings: Settings, fixture_text: Callable[[str], str]
) -> None:
    fetcher = _crossref_lookup(fixture_text, from_cache=True)
    sources = SourceSet(crossref=CrossrefSource(fetcher, settings))

    result = await Cascade(sources, settings).check(nature_entry(doi=NATURE_DOI))

    assert result.attempts[0].cached is False


# --- a second opinion when a search match disagrees on a version-dependent field ----------------

REDEPOSIT = record(
    "Attention Is All You Need",
    doi="10.65215/redeposit",
    authors=VASWANI,
    year=2025,
    years=[2025],
    venue="Journal of Reposted Articles",
    type=WorkType.ARTICLE,
)
NEURIPS_2017 = record(
    "Attention Is All You Need",
    source="semanticscholar",
    id="204e3073870fae3d05bcbc2f6a8e263d9b72e776",
    authors=VASWANI,
    year=2017,
    years=[2017],
    venue="Neural Information Processing Systems",
    type=WorkType.PROCEEDINGS,
)


async def test_late_redeposit_found_first_gives_way_to_the_cited_version(
    fakes: Fakes, settings: Settings
) -> None:
    crossref = FakeCrossref(fakes, results=[REDEPOSIT])
    semanticscholar = FakeSemanticScholar(fakes, results=[NEURIPS_2017])

    result = await Cascade(
        every_source(fakes, crossref=crossref, semanticscholar=semanticscholar), settings
    ).check(attention_entry())

    # The Crossref record disagrees on the year, so Semantic Scholar is asked; its record fits,
    # which ends the search before OpenAlex.
    assert fakes.asked() == ["crossref", "semanticscholar"]
    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.work.source == "semanticscholar"
    assert result.suggested_doi is None
    assert all(issue.severity is Severity.MINOR for issue in result.issues)


async def test_wrong_year_stays_a_mismatch_after_every_broad_index_agrees(
    fakes: Fakes, settings: Settings
) -> None:
    crossref_2017 = NEURIPS_2017.model_copy(update={"source": "crossref", "id": "c"})
    openalex_2017 = NEURIPS_2017.model_copy(update={"source": "openalex", "id": "W1"})
    crossref = FakeCrossref(fakes, results=[crossref_2017])
    semanticscholar = FakeSemanticScholar(fakes, results=[NEURIPS_2017])
    openalex = FakeOpenAlex(fakes, results=[openalex_2017])

    result = await Cascade(
        every_source(fakes, crossref=crossref, semanticscholar=semanticscholar, openalex=openalex),
        settings,
    ).check(attention_entry(year=2012))

    assert fakes.asked() == ["crossref", "semanticscholar", "openalex", "dblp"]
    assert result.verdict is Verdict.MISMATCH
    assert result.match is not None
    assert result.match.work.source == "crossref"
    assert [issue.field for issue in result.major_issues] == [FieldName.YEAR]


async def test_closest_year_wins_among_equally_wrong_records(
    fakes: Fakes, settings: Settings
) -> None:
    crossref = FakeCrossref(fakes, results=[REDEPOSIT])
    semanticscholar = FakeSemanticScholar(fakes, results=[NEURIPS_2017])

    result = await Cascade(
        every_source(fakes, crossref=crossref, semanticscholar=semanticscholar), settings
    ).check(attention_entry(year=2012))

    assert result.verdict is Verdict.MISMATCH
    assert result.match is not None
    assert result.match.work.year == 2017


async def test_mismatch_says_when_no_broad_index_could_look_for_another_version(
    fakes: Fakes, settings: Settings
) -> None:
    crossref = FakeCrossref(fakes, results=[REDEPOSIT])
    semanticscholar = FakeSemanticScholar(
        fakes, results=SourceUnavailable("semanticscholar", "HTTP 429")
    )
    openalex = FakeOpenAlex(fakes, results=SourceError("openalex", "timed out"))

    result = await Cascade(
        every_source(fakes, crossref=crossref, semanticscholar=semanticscholar, openalex=openalex),
        settings,
    ).check(attention_entry())

    assert result.verdict is Verdict.MISMATCH
    assert result.summary.endswith(
        "(Semantic Scholar and OpenAlex couldn't be reached to look for another version)"
    )


async def test_doi_issue_alone_does_not_trigger_more_searches(
    fakes: Fakes, settings: Settings
) -> None:
    crossref = FakeCrossref(fakes, dois={"10.1000/unrelated": UNRELATED}, results=[NATURE])

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(
        nature_entry(doi="10.1000/unrelated")
    )

    assert result.verdict is Verdict.MISMATCH
    assert [issue.field for issue in result.major_issues] == [FieldName.DOI]
    assert [name for name in fakes.asked() if name != "crossref"] == []


# --- identifiers-only lookups -------------------------------------------------------------------


async def test_identifiers_only_mode_never_searches(fakes: Fakes, settings: Settings) -> None:
    only_ids = settings.model_copy(update={"lookup": "identifiers"})

    result = await Cascade(every_source(fakes), only_ids).check(nature_entry())

    assert fakes.asked() == []
    assert result.verdict is Verdict.CANT_CHECK
    assert result.summary.startswith("No DOI, arXiv id or ISBN to look up")


async def test_identifiers_only_mode_still_resolves_dois(fakes: Fakes, settings: Settings) -> None:
    only_ids = settings.model_copy(update={"lookup": "identifiers"})
    crossref = FakeCrossref(fakes, dois={NATURE_DOI: NATURE})

    result = await Cascade(every_source(fakes, crossref=crossref), only_ids).check(
        nature_entry(doi=NATURE_DOI)
    )

    assert result.verdict is Verdict.VERIFIED
    assert "semanticscholar" not in fakes.asked()


# --- references printed without a title ---------------------------------------------------------


async def test_reference_without_a_title_is_verified_by_its_coordinates(
    fakes: Fakes, settings: Settings
) -> None:
    from citevet.extract.text import references_from_text
    from citevet.pipeline.parse import parse_printed

    printed = "[7] K. S. Novoselov, A. K. Geim, S. V. Morozov et al., Science 306, 666 (2004)."
    [ref] = parse_printed(references_from_text(printed)[0])
    graphene = record(
        "Electric Field Effect in Atomically Thin Carbon Films",
        doi="10.1126/science.1102896",
        authors=names("K. S. Novoselov", "A. K. Geim", "S. V. Morozov"),
        year=2004,
        years=[2004],
        venue="Science",
        volume="306",
        pages="666-669",
        type=WorkType.ARTICLE,
    )
    crossref = FakeCrossref(fakes, results=[graphene])

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(ref)

    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.work.doi == "10.1126/science.1102896"


async def test_title_less_reference_with_the_wrong_page_is_not_accepted(
    fakes: Fakes, settings: Settings
) -> None:
    from citevet.extract.text import references_from_text
    from citevet.pipeline.parse import parse_printed

    [ref] = parse_printed(references_from_text("[7] K. S. Novoselov, Science 306, 999 (2004).")[0])
    other = record(
        "Electric Field Effect in Atomically Thin Carbon Films",
        doi="10.1126/science.1102896",
        authors=names("K. S. Novoselov", "A. K. Geim"),
        year=2004,
        years=[2004],
        venue="Science",
        volume="306",
        pages="666-669",
        type=WorkType.ARTICLE,
    )
    crossref = FakeCrossref(fakes, results=[other])

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(ref)

    assert result.verdict is not Verdict.VERIFIED


async def test_openalex_looks_up_a_reference_located_by_its_numbers(
    fakes: Fakes, settings: Settings
) -> None:
    from citevet.extract.text import references_from_text
    from citevet.models import Author
    from citevet.pipeline.parse import parse_printed

    printed = "[61] J. Aasi et al., Classical Quantum Gravity 32, 074001 (2015)."
    [ref] = parse_printed(references_from_text(printed)[0])
    advanced_ligo = record(
        "Advanced LIGO",
        source="openalex",
        id="W1529429898",
        doi="10.1088/0264-9381/32/7/074001",
        authors=[Author(family="The LIGO Scientific Collaboration"), *names("J. Aasi")],
        year=2015,
        years=[2015],
        venue="Classical and Quantum Gravity",
        volume="32",
        pages="074001",
        type=WorkType.ARTICLE,
    )
    openalex = FakeOpenAlex(fakes, results=[advanced_ligo])

    result = await Cascade(every_source(fakes, openalex=openalex), settings).check(ref)

    # Semantic Scholar's word search has nothing to match in a string without a title.
    assert fakes.asked() == ["crossref", "openalex"]
    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.work.id == "W1529429898"
    [attempt] = [attempt for attempt in result.attempts if attempt.source == "openalex"]
    assert attempt.query == "volume 32, first page 074001, 2014–2016"


@pytest.mark.parametrize(
    "printed",
    [
        pytest.param(
            "[56] R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and T. "
            "Piran (North-Holland, Amsterdam, 1983), p. 321.",
            id="chapter",
        ),
        pytest.param("[50] R. Schilling (unpublished).", id="no-numbers"),
    ],
)
async def test_openalex_is_not_searched_for_a_reference_without_title_or_numbers(
    fakes: Fakes, settings: Settings, printed: str
) -> None:
    from citevet.extract.text import references_from_text
    from citevet.pipeline.parse import parse_printed

    [ref] = parse_printed(references_from_text(printed)[0])

    await Cascade(every_source(fakes), settings).check(ref)

    assert "openalex" not in fakes.asked()


async def test_a_chapter_printed_without_its_own_title_that_nothing_matches_cannot_be_checked(
    fakes: Fakes, settings: Settings
) -> None:
    from citevet.extract.text import references_from_text
    from citevet.pipeline.parse import parse_printed

    printed = (
        "[56] R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and T. Piran "
        "(North-Holland, Amsterdam, 1983), p. 321."
    )
    [ref] = parse_printed(references_from_text(printed)[0])

    result = await Cascade(every_source(fakes), settings).check(ref)

    assert (ref.title, ref.venue, ref.year) == (None, "Gravitational Radiation", 1983)
    assert result.verdict is Verdict.CANT_CHECK
    assert result.summary.endswith("book chapters are often missing from the databases searched")


async def test_authors_and_an_arxiv_id_alone_are_verified_by_the_first_author(
    fakes: Fakes, settings: Settings
) -> None:
    from citevet.extract.text import references_from_text
    from citevet.pipeline.parse import parse_printed

    printed = "[43] S. Klimenko et al., arXiv:1511.05999 [Phys. Rev. D (to be published)]."
    [ref] = parse_printed(references_from_text(printed)[0])
    paper = record(
        "Method for detection and reconstruction of gravitational wave transients with networks "
        "of advanced detectors",
        source="arxiv",
        arxiv_id="1511.05999",
        authors=names("S. Klimenko", "G. Vedovato", "M. Drago"),
        year=2015,
        years=[2015],
        type=WorkType.PREPRINT,
    )
    arxiv = FakeArxiv(fakes, ids={"1511.05999": paper})

    result = await Cascade(every_source(fakes, arxiv=arxiv), settings).check(ref)

    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.method == "arxiv_id"
    assert not result.major_issues


async def test_a_located_reference_is_not_called_missing_when_openalex_cannot_look_it_up(
    fakes: Fakes, settings: Settings
) -> None:
    from citevet.extract.text import references_from_text
    from citevet.pipeline.parse import parse_printed

    [ref] = parse_printed(
        references_from_text("[1] J. Veitch et al., Phys. Rev. D 91, 042003 (2015).")[0]
    )
    openalex = FakeOpenAlex(fakes, results=SourceUnavailable("openalex", "daily budget used up"))

    result = await Cascade(every_source(fakes, openalex=openalex), settings).check(ref)

    assert "semanticscholar" not in fakes.asked()
    assert result.verdict is Verdict.INCOMPLETE
    assert "OpenAlex (daily budget used up)" in result.summary
