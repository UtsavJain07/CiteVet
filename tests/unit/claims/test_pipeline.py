from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeFetcher, text_response
from pdfgen import Document
from unit.llm.groq_fake import FakeGroq, llm_settings, make_client, ok, rate_limited
from unit.pipeline.doubles import (
    ATTENTION_PREPRINT,
    NATURE,
    NATURE_DOI,
    FakeCrossref,
    Fakes,
    entry,
    every_source,
    nature_entry,
)

from citevet import api
from citevet.claims.abstracts import ARXIV_URL, CROSSREF_URL
from citevet.claims.judge import JUDGE_MODEL, NO_ABSTRACT
from citevet.claims.types import Citation, DocumentCitations
from citevet.config import Settings
from citevet.errors import InputError
from citevet.llm.cache import LLMCache
from citevet.llm.client import DEFAULT_MODEL
from citevet.models import (
    CheckResult,
    ClaimLabel,
    Location,
    Match,
    Reference,
    Verdict,
    Work,
)
from citevet.pipeline import runner
from citevet.pipeline.claims import check_claims, citation_warnings, claim_settings
from citevet.sources import SourceSet

NATURE_ABSTRACT = (
    "Deep learning allows computational models that are composed of multiple processing layers "
    "to learn representations of data with multiple levels of abstraction. These methods have "
    "dramatically improved the state-of-the-art in speech recognition, visual object "
    "recognition, object detection and many other domains such as drug discovery and genomics."
)
ATTENTION_ABSTRACT = (
    "The dominant sequence transduction models are based on complex recurrent or convolutional "
    "neural networks that include an encoder and a decoder. We propose a new simple network "
    "architecture, the Transformer, based solely on attention mechanisms, dispensing with "
    "recurrence and convolutions entirely."
)
FEED = f"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <title>Attention Is All You Need</title>
    <summary>{ATTENTION_ABSTRACT}</summary>
  </entry>
</feed>
"""
CROSSREF_NATURE = {
    "message": {"DOI": NATURE_DOI, "abstract": f"<jats:p>{NATURE_ABSTRACT}</jats:p>"}
}
NATURE_QUOTE = "learn representations of data with multiple levels of abstraction"
ATTENTION_QUOTE = "dispensing with recurrence and convolutions entirely"


def citation(sentence: str, *keys: str, line: int = 1, file: str = "paper.tex") -> Citation:
    return Citation(
        sentence=sentence,
        keys=list(keys),
        marker=f"\\cite{{{','.join(keys)}}}",
        location=Location(file=file, line=line),
    )


def result(ref: Reference, verdict: Verdict, work: Work | None) -> CheckResult:
    found = Match(work=work, method="doi", title_score=100.0, author_match=True) if work else None
    return CheckResult(reference=ref, verdict=verdict, summary="checked", match=found)


def verdicts(*items: tuple[int, str, str | None]) -> dict[str, Any]:
    return {
        "verdicts": [
            {"number": number, "quote": quote, "label": label, "reason": "Because."}
            for number, label, quote in items
        ]
    }


@pytest.fixture
def on(settings: Settings) -> Settings:
    return claim_settings(llm_settings(settings, claims=True))


@pytest.fixture
def fetcher() -> FakeFetcher:
    fake = FakeFetcher()
    fake.add(ARXIV_URL, text_response(FEED, content_type="application/atom+xml"))
    fake.add_json(f"{CROSSREF_URL}/{NATURE_DOI}", CROSSREF_NATURE)
    fake.add_json("https://api.openalex.org/works/*", {}, status=404)
    return fake


LECUN = nature_entry("lecun2015")
VASWANI = entry("vaswani2017", title="Attention Is All You Need", arxiv_id="1706.03762", index=1)
GHOST = entry("ghost2020", title="A study that does not exist", index=2)
UNCITED = nature_entry("lecun2015again", index=3)
RESULTS = [
    result(LECUN, Verdict.VERIFIED, NATURE),
    result(VASWANI, Verdict.MISMATCH, ATTENTION_PREPRINT),
    result(GHOST, Verdict.NOT_FOUND, None),
    result(UNCITED, Verdict.VERIFIED, NATURE),
]
CITATIONS = DocumentCitations(
    citations=[
        citation("Transformers dispense with recurrence [vaswani2017].", "vaswani2017", line=3),
        citation("Deep nets learn layered representations [lecun2015].", "lecun2015", line=5),
        citation("A ghost result [ghost2020].", "ghost2020", line=6),
        citation(
            "Both [lecun2015, vaswani2017] changed the field.", "lecun2015", "vaswani2017", line=8
        ),
        citation("deep nets learn layered representations [lecun2015]. ", "lecun2015", line=9),
    ]
)


# --- the claim check of a run ---------------------------------------------------------------------


async def test_matched_references_get_their_claims_judged(
    on: Settings, fetcher: FakeFetcher
) -> None:
    fake = FakeGroq(
        [
            ok(verdicts((1, "supported", ATTENTION_QUOTE), (2, "cant_tell", None))),
            ok(verdicts((1, "supported", NATURE_QUOTE), (2, "cant_tell", None))),
        ]
    )
    progress: list[tuple[int, int]] = []
    async with make_client(on, fake) as client:
        results, run = await check_claims(
            RESULTS,
            CITATIONS,
            http=fetcher,
            client=client,
            settings=on,
            on_claims=lambda done, total: progress.append((done, total)),
        )

    lecun, vaswani, ghost, uncited = results
    assert ghost.claims == []
    assert uncited.claims == []
    # The document cites vaswani2017 first, so it is judged first.
    assert "Transformers dispense" in fake.user_messages()[0]
    assert [claim.sentence for claim in vaswani.claims] == [
        "Transformers dispense with recurrence [vaswani2017].",
        "Both [lecun2015, vaswani2017] changed the field.",
    ]
    first = vaswani.claims[0]
    assert (first.label, first.quote, first.model) == (
        ClaimLabel.SUPPORTED,
        ATTENTION_QUOTE,
        JUDGE_MODEL,
    )
    assert first.location == Location(file="paper.tex", line=3)
    # The repeated sentence (line 9) is checked once, at its first place.
    assert [claim.location.line for claim in lecun.claims if claim.location] == [5, 8]
    assert [claim.label for claim in lecun.claims] == [ClaimLabel.SUPPORTED, ClaimLabel.CANT_TELL]
    assert (run.claims, run.judged, run.left_out, run.llm_calls) == (4, 4, 0, 2)
    assert run.llm_tokens == 2 * 450
    assert run.unavailable is None
    assert progress == [(1, 2), (2, 2)]
    assert [call.bucket for call in fetcher.calls].count("arxiv") == 1


async def test_without_an_abstract_nothing_is_sent(on: Settings) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json("https://api.openalex.org/works/*", {}, status=404)
    fetcher.add_json(f"{CROSSREF_URL}/{NATURE_DOI}", {"message": {"DOI": NATURE_DOI}})
    fetcher.add_json("https://api.semanticscholar.org/graph/v1/paper/*", {}, status=404)
    fake = FakeGroq()
    citations = DocumentCitations(citations=[citation("Deep nets [lecun2015].", "lecun2015")])
    async with make_client(on, fake) as client:
        results, run = await check_claims(
            RESULTS[:1], citations, http=fetcher, client=client, settings=on
        )

    [claim] = results[0].claims
    assert (claim.label, claim.reason, claim.model) == (ClaimLabel.CANT_TELL, NO_ABSTRACT, None)
    assert fake.bodies == []
    assert (run.claims, run.judged, run.llm_calls) == (1, 0, 0)


async def test_the_run_limit_stops_judging_and_fetching(fetcher: FakeFetcher, on: Settings) -> None:
    limited = on.model_copy(update={"max_llm_calls": 1, "max_claim_calls": 1})
    fake = FakeGroq([ok(verdicts((1, "supported", ATTENTION_QUOTE), (2, "cant_tell", None)))])
    async with make_client(limited, fake) as client:
        results, run = await check_claims(
            RESULTS, CITATIONS, http=fetcher, client=client, settings=limited
        )

    lecun = results[0]
    assert len(fake.bodies) == 1
    assert {claim.reason for claim in lecun.claims} == {
        "not judged: the claim check's limit of 1 requests is used up (CITEVET_MAX_CLAIM_CALLS)"
    }
    assert not fetcher.calls_to(CROSSREF_URL)
    assert run.unavailable == (
        "the claim check's limit of 1 requests is used up (CITEVET_MAX_CLAIM_CALLS)"
    )
    assert (run.claims, run.judged) == (4, 2)


async def test_the_sentence_limit_keeps_every_reference_s_first_sentences(
    fetcher: FakeFetcher, on: Settings
) -> None:
    capped = on.model_copy(update={"max_claim_sentences": 3})
    fake = FakeGroq(
        [
            ok(verdicts((1, "cant_tell", None), (2, "cant_tell", None))),
            ok(verdicts((1, "cant_tell", None))),
        ]
    )
    async with make_client(capped, fake) as client:
        results, run = await check_claims(
            RESULTS, CITATIONS, http=fetcher, client=client, settings=capped
        )

    assert [len(r.claims) for r in results] == [1, 2, 0, 0]
    assert run.left_out == 1


async def test_the_model_that_answered_is_recorded(fetcher: FakeFetcher, on: Settings) -> None:
    fake = FakeGroq([rate_limited("900"), ok(verdicts((1, "supported", NATURE_QUOTE)))])
    citations = DocumentCitations(citations=[citation("Deep nets [lecun2015].", "lecun2015")])
    async with make_client(on, fake) as client:
        results, _ = await check_claims(
            RESULTS[:1], citations, http=fetcher, client=client, settings=on
        )

    assert results[0].claims[0].model == DEFAULT_MODEL


async def test_offline_runs_use_cached_verdicts_and_go_on_without_the_others(
    fetcher: FakeFetcher, on: Settings, tmp_path: Path
) -> None:
    cache_path = tmp_path / "llm-cache.sqlite3"
    first = DocumentCitations(citations=[CITATIONS.citations[0]])
    cache = LLMCache(cache_path)
    async with make_client(
        on, FakeGroq([ok(verdicts((1, "supported", ATTENTION_QUOTE)))]), cache=cache
    ) as client:
        await check_claims(RESULTS, first, http=fetcher, client=client, settings=on)
    cache.close()

    offline = on.model_copy(update={"offline": True})
    both = DocumentCitations(citations=[CITATIONS.citations[1], CITATIONS.citations[0]])
    cache = LLMCache(cache_path)
    async with make_client(offline, FakeGroq(), cache=cache) as client:
        results, run = await check_claims(
            RESULTS, both, http=fetcher, client=client, settings=offline
        )
    cache.close()

    lecun, vaswani = results[0].claims[0], results[1].claims[0]
    assert lecun.reason == "not judged: offline, and the answer is not cached"
    assert (vaswani.label, vaswani.model) == (ClaimLabel.SUPPORTED, JUDGE_MODEL)
    assert run.llm_cache_hits == 1
    assert run.unavailable is None


def test_claim_settings_allow_requests_up_to_the_claim_limit(settings: Settings) -> None:
    changed = claim_settings(settings.model_copy(update={"max_claim_calls": 7}))

    assert changed.llm is True
    assert changed.max_llm_calls == 7
    assert settings.llm is False


def test_citation_warnings_list_the_keys_without_an_entry() -> None:
    citations = DocumentCitations(
        citations=[citation(f"Claim [{key}].", key) for key in ("lecun2015", *"abcdefghijkl")],
        warnings=["Skipped \\input{missing} in paper.tex: file not found."],
    )

    warnings = citation_warnings(citations, [LECUN], bibliography="refs.bib")

    assert warnings == [
        "Skipped \\input{missing} in paper.tex: file not found.",
        "12 cited keys have no entry in refs.bib: a, b, c, d, e, f, g, h, i, j and 2 more.",
    ]
    one = DocumentCitations(citations=[citation("Claim [zz].", "zz")])
    assert citation_warnings(one, [LECUN], bibliography="refs.bib") == [
        "1 cited key has no entry in refs.bib: zz."
    ]


# --- through the runner and the API ---------------------------------------------------------------

BIB = """@article{lecun2015,
  title = {Deep learning},
  author = {LeCun, Yann and Bengio, Yoshua and Hinton, Geoffrey},
  journal = {Nature},
  year = {2015},
  doi = {10.1038/nature14539}
}
"""
TEX = r"""\documentclass{article}
\begin{document}
Deep networks learn representations with several levels of abstraction~\cite{lecun2015}.
We also cite a missing work~\cite{nobody2020}.
\bibliography{refs}
\end{document}
"""


@pytest.fixture
def use_sources(monkeypatch: pytest.MonkeyPatch) -> Callable[[SourceSet], None]:
    def install(sources: SourceSet) -> None:
        monkeypatch.setattr(runner, "build_sources", lambda http, settings: sources)

    return install


@pytest.fixture
def nature_sources(settings: Settings, use_sources: Callable[[SourceSet], None]) -> Fakes:
    fakes = Fakes(settings)
    use_sources(every_source(fakes, crossref=FakeCrossref(fakes, dois={NATURE_DOI: NATURE})))
    return fakes


@pytest.fixture
def document(tmp_path: Path) -> Path:
    folder = tmp_path / "paper"
    folder.mkdir()
    (folder / "refs.bib").write_text(BIB, encoding="utf-8")
    main = folder / "paper.tex"
    main.write_text(TEX, encoding="utf-8")
    return main


async def test_a_latex_document_is_checked_with_its_claims(
    on: Settings, fetcher: FakeFetcher, nature_sources: Fakes, document: Path
) -> None:
    fake = FakeGroq([ok(verdicts((1, "supported", NATURE_QUOTE)))])
    async with make_client(on, fake) as client:
        report = await api.acheck_tex(document, settings=on, http=fetcher, claims_llm=client)

    [checked] = report.results
    assert report.input == "paper.tex"
    assert checked.verdict is Verdict.VERIFIED
    assert checked.reference.location is not None
    assert (checked.reference.location.file, checked.reference.location.line) == ("refs.bib", 1)
    [claim] = checked.claims
    assert claim.label is ClaimLabel.SUPPORTED
    assert claim.location == Location(file="paper.tex", line=3)
    assert "[lecun2015]" in claim.sentence
    assert report.warnings == ["1 cited key has no entry in refs.bib: nobody2020."]
    stats = report.stats
    assert (stats.claims, stats.claims_judged, stats.claim_llm_calls) == (1, 1, 1)
    assert stats.llm_calls == 0


async def test_without_the_claim_check_only_the_bibliography_is_checked(
    settings: Settings, fetcher: FakeFetcher, nature_sources: Fakes, document: Path
) -> None:
    report = await api.acheck_path(document, settings=settings, http=fetcher)

    assert [r.verdict for r in report.results] == [Verdict.VERIFIED]
    assert report.results[0].claims == []
    assert report.stats.claims == 0
    assert not fetcher.calls_to(CROSSREF_URL)


async def test_a_bib_file_can_be_named(
    settings: Settings, fetcher: FakeFetcher, nature_sources: Fakes, tmp_path: Path
) -> None:
    main = tmp_path / "paper.tex"
    main.write_text(TEX.replace(r"\bibliography{refs}", ""), encoding="utf-8")
    elsewhere = tmp_path / "shared" / "library.bib"
    elsewhere.parent.mkdir()
    elsewhere.write_text(BIB, encoding="utf-8")

    report = await api.acheck_tex(main, bib=elsewhere, settings=settings, http=fetcher)

    location = report.results[0].reference.location
    assert location is not None
    assert location.file == "library.bib"
    assert report.warnings == ["1 cited key has no entry in library.bib: nobody2020."]


async def test_several_bib_files_are_read_as_one(
    settings: Settings, fetcher: FakeFetcher, nature_sources: Fakes, tmp_path: Path
) -> None:
    (tmp_path / "bib").mkdir()
    (tmp_path / "bib" / "a.bib").write_text(BIB, encoding="utf-8")
    (tmp_path / "b.bib").write_text(BIB.replace("Deep learning", "Deep learning again"), "utf-8")
    main = tmp_path / "paper.tex"
    main.write_text(TEX.replace(r"\bibliography{refs}", r"\bibliography{bib/a,b}"), "utf-8")

    report = await api.acheck_tex(main, settings=settings, http=fetcher)

    refs = [r.reference for r in report.results]
    assert [(r.id, r.index) for r in refs] == [("lecun2015", 0), ("lecun2015#2", 1)]
    assert [r.location.file for r in refs if r.location] == ["bib/a.bib", "b.bib"]
    assert "1 cited key has no entry in bib/a.bib and b.bib: nobody2020." in report.warnings


async def test_a_bibliography_written_into_the_source_is_used(
    settings: Settings, tmp_path: Path
) -> None:
    main = tmp_path / "paper.tex"
    main.write_text(
        r"""\documentclass{article}
\begin{document}
Deep networks learn layered representations~\cite{lecun2015}.
\begin{thebibliography}{1}
\bibitem{lecun2015} Y. LeCun, Y. Bengio and G. Hinton. Deep learning. Nature 521, 436--444, 2015.
\end{thebibliography}
\end{document}
""",
        encoding="utf-8",
    )
    offline = FakeFetcher(unavailable={"crossref": "offline"})
    only_crossref = settings.model_copy(update={"sources": ("crossref",)})

    report = await api.acheck_tex(main, settings=only_crossref, http=offline)

    [checked] = report.results
    assert checked.reference.key == "lecun2015"
    assert checked.reference.title == "Deep learning"
    assert report.warnings == []


async def test_a_document_without_a_bibliography_is_refused(
    settings: Settings, tmp_path: Path
) -> None:
    main = tmp_path / "paper.tex"
    main.write_text(TEX.replace(r"\bibliography{refs}", r"\bibliography{gone}"), "utf-8")

    with pytest.raises(InputError, match=r"No bibliography found for paper\.tex.*gone"):
        await api.acheck_tex(main, settings=settings, http=FakeFetcher())


def test_tex_files_are_latex_sources() -> None:
    assert api.input_format_for("paper.TEX") == "tex"
    assert "tex" in api.INPUT_FORMATS


# --- PDFs -----------------------------------------------------------------------------------------


def pdf_paper(path: Path, body: str) -> Path:
    doc = Document(header="A paper about learning, page {page}")
    doc.heading("1 Introduction")
    doc.paragraph(body)
    doc.paragraph("The rest of this paper describes our own method in detail. " * 12)
    doc.page_break()
    doc.heading("References")
    doc.paragraph(
        "[1] Y. LeCun, Y. Bengio, and G. Hinton. Deep learning. Nature, 521(7553):436-444, "
        "2015. doi:10.1038/nature14539",
        hanging=14,
    )
    doc.paragraph(
        "[2] J. Smith. A study of nothing in particular. Journal of Examples, 3:1-2, 2019.",
        hanging=14,
    )
    return doc.write(path)


async def test_a_pdf_gets_its_claims_checked_through_its_markers(
    on: Settings, fetcher: FakeFetcher, nature_sources: Fakes, tmp_path: Path
) -> None:
    pdf = pdf_paper(
        tmp_path / "paper.pdf",
        "Deep networks learn representations with several levels of abstraction [1]. "
        "Other work [7] is not in the list.",
    )
    fake = FakeGroq([ok(verdicts((1, "supported", NATURE_QUOTE)))])
    async with make_client(on, fake) as client:
        report = await api.acheck_pdf(
            pdf, settings=on, http=fetcher, claims_llm=client, input_name="upload.pdf"
        )

    first = report.results[0]
    assert first.verdict is Verdict.VERIFIED
    [claim] = first.claims
    assert claim.label is ClaimLabel.SUPPORTED
    assert claim.location is not None
    assert (claim.location.file, claim.location.page) == ("upload.pdf", 1)
    assert "[1]" in claim.sentence
    assert report.results[1].claims == []
    assert any("fit no reference" in warning for warning in report.warnings)


async def test_a_pdf_without_markers_says_so(
    on: Settings, fetcher: FakeFetcher, nature_sources: Fakes, tmp_path: Path
) -> None:
    pdf = pdf_paper(tmp_path / "paper.pdf", "This introduction cites nothing at all.")
    async with make_client(on, FakeGroq()) as client:
        report = await api.acheck_pdf(pdf, settings=on, http=fetcher, claims_llm=client)

    assert report.stats.claims == 0
    assert any("No citation markers" in warning for warning in report.warnings)


def test_an_oversized_bib_is_read_for_the_cited_keys_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from citevet import api

    bib = tmp_path / "anthology.bib"
    filler = "".join(f"@misc{{filler{i}, title = {{Filler {i}}}}}\n" for i in range(50))
    cited = "@article{wanted, title = {The cited work}, author = {Doe, Jane}, year = {2020}}\n"
    bib.write_text("@string{acl = {Association for Computational Linguistics}}\n" + filler + cited)
    monkeypatch.setattr(api, "MAX_FILE_BYTES", 100)
    parsed = api._load_bib_for(bib, {"wanted"})
    assert [ref.key for ref in parsed.references] == ["wanted"]
    assert parsed.references[0].location is not None
    assert parsed.references[0].location.line == 52
    assert "only the 1 cited entries were read" in parsed.problems[0].message
