from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest
from pdfgen import Document

from bench import build_pdf
from bench.build_pdf import (
    Expected,
    PdfExtraction,
    build,
    contains,
    expected_entries,
    fetch_pdf,
    holders,
    measure_paper,
    pair_up,
    read_extraction,
    signature_in,
    totals,
    write_extraction,
)
from bench.build_real import ArxivClient, ArxivError, Paper
from bench.common import Item, write_items
from citevet.match.normalize import normalize_text, normalize_title

BODY = (
    "We study how citation errors spread through a literature and how a checker can find "
    "them before publication, using the reference lists printed in papers. "
) * 5
PRINTED = [
    "[1] A. Smith and B. Jones. Learning to rank citations with graphs. In Proceedings of "
    "KDD, 2019.",
    "[2] C. Brown. Deep networks for parsing printed references. Journal of Parsing, 12, "
    "2020. [3] D. Green. Another title that runs into the entry before it. Nature, 5, 2018.",
    "[4] Wiener N., 1956, Mod. Math. Eng., 12, 34.",
    "[5] Q. Nobody. A reference that the bibliography does not list. 1999.",
]
"""A list in which [3] runs into [2], [4] prints no title and [5] is not cited."""
ENTRIES = {
    "smith2019": (
        "Learning to rank citations with graphs",
        "A. Smith and B. Jones",
        2019,
    ),
    "brown2020": ("Deep networks for parsing printed references", "C. Brown", 2020),
    "green2018": ("Another title that runs into the entry before it", "D. Green", 2018),
    "wiener1956": ("The theory of prediction", "N. Wiener", 1956),
    "doe2001": ("A cited work the list leaves out", "J. Doe", 2001),
}
PAPER = Paper(id="2101.00001", version=2, title="A paper", category="cs.DL", split="test")


def write_paper(path: Path, lines: Sequence[str] = PRINTED) -> Path:
    doc = Document()
    doc.heading("1 Introduction")
    doc.paragraph(BODY)
    doc.heading("References")
    for text in lines:
        doc.paragraph(text, hanging=14)
    return doc.write(path)


def write_dataset(data: Path, order: Sequence[str] | None = None) -> None:
    """The paper's cited entries, in cite order, and a manifest with their ``.bbl`` order."""
    items = [
        Item(
            id=f"real:{PAPER.id}:{key}",
            dataset="real",
            split="test",
            label="real",
            kind="bibtex",
            bibtex=f"@article{{{key},\n  title = {{{title}}},\n  author = {{{authors}}},\n"
            f"  year = {{{year}}}\n}}",
            origin=PAPER.id,
            meta={"key": key, "cite_order": position},
        )
        for position, (key, (title, authors, year)) in enumerate(reversed(ENTRIES.items()))
    ]
    write_items(data / "real" / f"{PAPER.id}.jsonl", items)
    papers: list[dict[str, object]] = [{"id": PAPER.id, "version": PAPER.version}]
    if order is not None:
        papers[0]["bbl_order"] = list(order)
    manifest = {"dataset": "real", "papers": papers}
    (data / "real" / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


# --- matching ----------------------------------------------------------------------------------


def test_a_title_is_in_an_entry_by_partial_ratio_and_a_fragment_must_match_it_whole() -> None:
    title = normalize_title("Deep networks for parsing printed references.")
    entry = normalize_text("C. Brown. Deep networks for parsing printed references. J. P., 2020.")

    assert contains(title, entry) == 100
    assert contains(title, normalize_text("Deep networks for parsing")) == 0
    assert contains(title, normalize_text("Deep networks for parsing printed reference")) > 90
    assert contains(title, normalize_text("C. Brown. Shallow trees for other things, 2020.")) == 0
    assert contains("", entry) == 0


def test_a_reference_without_a_printed_title_is_located_by_first_author_and_year() -> None:
    wiener = Expected("wiener1956", "The theory of prediction", "Wiener", 1956)
    site = Expected("site", None, None, None, "https://github.com/example/tool")

    assert signature_in(wiener, normalize_text("Wiener N., 1956, Mod. Math. Eng., 12, 34."))
    assert not signature_in(wiener, normalize_text("Wienerberg N., 1956, Eng., 12."))
    assert not signature_in(wiener, normalize_text("Wiener N., 1957, Eng., 12."))
    assert signature_in(site, normalize_text("https://github.com/example/tool."))
    assert not signature_in(Expected("x", "Title"), "anything at all")


def test_works_with_the_same_title_are_not_taken_for_a_merge() -> None:
    # Two versions of one paper (preprint and journal), printed as two entries.
    scores = [[100.0, 100.0, 0.0], [100.0, 100.0, 0.0], [0.0, 0.0, 95.0]]

    assert pair_up(scores) == [0, 1, 2]
    assert holders(scores, [80, 90, 70]) == {0: [0], 1: [1], 2: [2]}


def test_a_reference_left_over_goes_with_the_entry_that_holds_it() -> None:
    # References 1 and 2 are both in the second entry; the first entry holds reference 0.
    scores = [[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 97.0, 0.0], [0.0, 0.0, 0.0]]

    assert pair_up(scores) == [0, 1, None, None]
    assert holders(scores, [60, 300, 40]) == {0: [0], 1: [1, 2]}
    # Held equally well by two entries: the longer one, where references run together.
    assert holders([[100.0, 100.0], [100.0, 100.0], [100.0, 100.0]], [50, 400]) == {
        0: [0],
        1: [1, 2],
    }
    assert pair_up([]) == []


# --- ground truth ------------------------------------------------------------------------------


def test_expected_entries_follow_the_bbl_order_with_title_first_author_and_year(
    tmp_path: Path,
) -> None:
    order = ["smith2019", "brown2020", "green2018", "wiener1956", "doe2001"]
    write_dataset(tmp_path, order)

    entries = expected_entries(PAPER, tmp_path)

    assert [entry.key for entry in entries] == order
    assert entries[0] == Expected(
        "smith2019", "Learning to rank citations with graphs", "Smith", 2019, None
    )
    write_dataset(tmp_path, order=None)
    # Without a .bbl order, the order of first citation.
    assert [entry.key for entry in expected_entries(PAPER, tmp_path)] == list(reversed(order))
    with pytest.raises(build_pdf.BenchError, match="does not exist"):
        expected_entries(Paper("2202.00002", 1, "Other", "cs.DL", "dev"), tmp_path)


# --- measuring a PDF ---------------------------------------------------------------------------


def test_a_generated_paper_is_measured_against_its_cited_entries(tmp_path: Path) -> None:
    write_dataset(tmp_path, ["smith2019", "brown2020", "green2018", "wiener1956", "doe2001"])
    pdf = write_paper(tmp_path / "paper.pdf")

    result = measure_paper(PAPER, pdf, expected_entries(PAPER, tmp_path))

    assert result.error is None
    assert (result.style, result.list_page, result.pages) == ("numbered", 1, 1)
    assert (result.expected, result.titled, result.extracted) == (5, 5, 4)
    # Wiener's title is not printed and Doe's entry is missing from the list.
    assert (result.found, result.printed) == (3, 3)
    assert (result.title_recall.k, result.title_recall.n) == (3, 5)
    assert (result.printed_recall.k, result.printed_recall.n) == (3, 3)
    assert [(missing.key, missing.printed) for missing in result.missing] == [
        ("wiener1956", False),
        ("doe2001", False),
    ]
    # Wiener is located by name and year; [2] holds [3]; [5] cites nothing the paper lists.
    assert result.located == 4
    assert [(entry.entry, entry.keys) for entry in result.merged_entries] == [
        (2, ["brown2020", "green2018"])
    ]
    assert (result.merged, result.merged_references) == (1, 2)
    assert [entry.entry for entry in result.unmatched_entries] == [4]
    assert result.unmatched_entries[0].start.startswith("Q. Nobody.")
    assert result.pdf_sha256 is not None


def test_a_pdf_that_cannot_be_read_is_kept_with_its_error(tmp_path: Path) -> None:
    write_dataset(tmp_path, list(ENTRIES))
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\nnot really a PDF")

    result = measure_paper(PAPER, broken, expected_entries(PAPER, tmp_path))

    assert result.error is not None
    assert (result.expected, result.titled, result.extracted) == (5, 5, 0)
    assert (result.title_recall.k, result.title_recall.n) == (0, 5)


# --- downloads ---------------------------------------------------------------------------------


@dataclass
class FakeTime:
    now: float = 1_000_000.0
    sleeps: list[float] = field(default_factory=list)

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


Handler = Callable[[httpx.Request], httpx.Response]


def serving(*responses: httpx.Response, seen: list[httpx.Request]) -> Handler:
    remaining: Iterator[httpx.Response] = iter(responses)

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return next(remaining)

    return handle


def client_for(cache: Path, handler: Handler, fake: FakeTime) -> ArxivClient:
    return ArxivClient(
        cache, transport=httpx.MockTransport(handler), clock=fake.clock, sleep=fake.sleep
    )


def test_each_pdf_is_downloaded_once_at_its_pinned_version(tmp_path: Path) -> None:
    pdf = write_paper(tmp_path / "source.pdf").read_bytes()
    seen: list[httpx.Request] = []
    fake = FakeTime()
    handler = serving(httpx.Response(429), httpx.Response(200, content=pdf), seen=seen)
    with client_for(tmp_path / "arxiv", handler, fake) as client:
        path = fetch_pdf(PAPER, client, tmp_path / "pdf")
        again = fetch_pdf(PAPER, client, tmp_path / "pdf")

    assert path == again == tmp_path / "pdf" / "2101.00001v2.pdf"
    assert path.read_bytes() == pdf
    assert [str(request.url) for request in seen] == ["https://arxiv.org/pdf/2101.00001v2"] * 2
    assert all(request.headers["user-agent"] == "citevet-bench" for request in seen)
    # A minute's wait after the 429.
    assert max(fake.sleeps) >= 60
    with ArxivClient(tmp_path / "arxiv", offline=True) as offline:
        assert fetch_pdf(PAPER, offline, tmp_path / "pdf") == path
        other = Paper("2202.00002", 1, "Other", "cs.DL", "dev")
        with pytest.raises(ArxivError, match="not in the cache"):
            fetch_pdf(other, offline, tmp_path / "pdf")


def test_an_answer_that_is_not_a_pdf_is_not_cached(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    page = httpx.Response(200, content=b"<!doctype html><title>Please wait</title>")
    with (
        client_for(tmp_path / "arxiv", serving(page, seen=seen), FakeTime()) as client,
        pytest.raises(ArxivError, match="did not send a PDF"),
    ):
        fetch_pdf(PAPER, client, tmp_path / "pdf")

    assert not (tmp_path / "pdf").exists()


def test_build_measures_every_paper_and_keeps_the_ones_it_cannot_fetch(tmp_path: Path) -> None:
    data = tmp_path / "data"
    write_dataset(data, list(ENTRIES))
    missing = Paper("2202.00002", 1, "Missing", "cs.DL", "dev")
    write_items(data / "real" / "2202.00002.jsonl", [])
    cache = tmp_path / "pdf"
    cache.mkdir()
    write_paper(cache / "2101.00001v2.pdf")

    with ArxivClient(tmp_path / "arxiv", offline=True) as client:
        extraction = build(
            [PAPER, missing], client, version="9.9.9", data_dir=data, cache_dir=cache
        )

    assert extraction.requests == 0
    assert [paper.id for paper in extraction.papers] == ["2101.00001", "2202.00002"]
    assert extraction.papers[1].error is not None
    overall = extraction.overall
    assert (overall.papers, overall.failed, overall.expected, overall.found) == (2, 1, 5, 3)
    assert (overall.merged, overall.merged_references, overall.unmatched) == (1, 2, 1)
    assert list(extraction.by_style) == ["numbered"]

    path = write_extraction(extraction, tmp_path / "results")
    assert path == tmp_path / "results" / "9.9.9" / "pdf_extraction.json"
    assert read_extraction("9.9.9", tmp_path / "results") == extraction
    assert read_extraction("0.0.0", tmp_path / "results") is None
    assert PdfExtraction.model_validate_json(path.read_text(encoding="utf-8")).definitions


def test_totals_recompute_recall_from_the_papers(tmp_path: Path) -> None:
    write_dataset(tmp_path, list(ENTRIES))
    pdf = write_paper(tmp_path / "paper.pdf")
    result = measure_paper(PAPER, pdf, expected_entries(PAPER, tmp_path))

    both = totals([result, result])

    assert (both.titled, both.found, both.printed) == (10, 6, 6)
    assert both.title_recall.rate == pytest.approx(0.6)
    assert both.printed_recall.rate == pytest.approx(1.0)
    assert totals([]).title_recall.rate is None
