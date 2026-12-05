from __future__ import annotations

import re
from pathlib import Path

import pytest
from fakes import FakeFetcher
from pdfgen import Document

from citevet import api
from citevet.config import ALL_SOURCES, Settings
from citevet.errors import InputError
from citevet.models import CheckResult, Verdict

WEB_PAGES = """@online{pytorch,
  title   = {PyTorch documentation},
  url     = {https://pytorch.org/docs/stable/},
  urldate = {2024-05-01}
}

@online{pytorch,
  title   = {PyTorch documentation, again},
  url     = {https://pytorch.org/},
  urldate = {2024-05-01}
}

@article{broken
  title = {Unfinished,
"""
BROKEN_ONLY = "@article{broken\n  title = {Unfinished,\n"
PASTED = """References

1. Y. LeCun, Y. Bengio, and G. Hinton. Deep learning. Nature, 521(7553):436-444, 2015.
2. PyTorch documentation. https://pytorch.org/docs/stable/ (accessed 1 May 2024).
3. Smith, J., & Doe, J. (2021). Quantum gradient descent for sparse hypergraph
   transformers. Journal of Imaginary Results, 12, 1-20.
"""
REFS = [
    "Y. LeCun, Y. Bengio, and G. Hinton. Deep learning. Nature, 521(7553):436-444, 2015.",
    "K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition. In "
    "CVPR, pages 770-778, 2016.",
    "PyTorch documentation. https://pytorch.org/docs/stable/ (accessed 1 May 2024).",
]


def offline_fetcher() -> FakeFetcher:
    """A fetcher for which every source is unreachable: checks run without any request."""
    return FakeFetcher(unavailable=dict.fromkeys(ALL_SOURCES, "offline"))


def paper(path: Path, references: list[str] = REFS) -> Path:
    doc = Document(header="A paper about references, page {page}")
    doc.heading("1 Introduction")
    doc.paragraph("This paper cites a few works and checks them. " * 30)
    doc.page_break()
    doc.heading("References")
    for number, text in enumerate(references, start=1):
        doc.paragraph(f"[{number}] {text}", hanging=14)
    return doc.write(path)


async def test_text_is_checked_and_reading_problems_become_warnings(settings: Settings) -> None:
    seen: list[tuple[str, int, int]] = []
    fetcher = FakeFetcher()

    report = await api.acheck_bib_text(
        WEB_PAGES,
        settings=settings,
        input_name="/home/someone/paper/refs.bib",
        on_result=lambda result, done, total: seen.append((result.reference.id, done, total)),
        http=fetcher,
    )

    assert [result.reference.id for result in report.results] == ["pytorch", "pytorch#2"]
    assert {result.verdict for result in report.results} == {Verdict.CANT_CHECK}
    assert report.results[0].reference.location is not None
    assert report.results[0].reference.location.file == "refs.bib"
    assert report.input == "refs.bib"
    assert report.warnings == [
        "line 7: The key 'pytorch' is used more than once (first on line 1); "
        "this copy is checked as 'pytorch#2'.",
        "line 13: Could not read @article entry 'broken': the citation key is not followed by "
        "a comma; it was skipped.",
    ]
    assert sorted(done for _, done, _ in seen) == [1, 2]
    assert fetcher.calls == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param("no entries here", "no references found in notes.bib", id="empty"),
        pytest.param(
            BROKEN_ONLY,
            "no references found in notes.bib (line 1: Could not read @article entry 'broken'",
            id="all-broken",
        ),
    ],
)
async def test_text_without_entries_is_an_input_error(
    settings: Settings, text: str, message: str
) -> None:
    with pytest.raises(InputError) as raised:
        await api.acheck_bib_text(text, settings=settings, input_name="notes.bib")

    assert str(raised.value).startswith(message)


async def test_unnamed_text_without_entries(settings: Settings) -> None:
    with pytest.raises(InputError, match=r"^no references found in the input$"):
        await api.acheck_bib_text("", settings=settings)


async def test_path_is_read_and_checked(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    path.write_text(WEB_PAGES, encoding="utf-8")

    report = await api.acheck_path(path, settings=settings, http=FakeFetcher())

    assert report.input == "refs.bib"
    assert len(report.results) == 2
    assert len(report.warnings) == 2


@pytest.mark.parametrize("name", ["refs.docx", "refs"])
async def test_other_suffixes_are_refused(settings: Settings, tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text(WEB_PAGES, encoding="utf-8")

    message = rf"Cannot check {re.escape(name)}: only \.bib, \.pdf, \.txt and \.md files"
    with pytest.raises(InputError, match=message):
        await api.acheck_path(path, settings=settings)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("refs.bib", "bib"),
        ("paper.PDF", "pdf"),
        ("refs.txt", "text"),
        ("refs.md", "text"),
        ("refs.text", "text"),
        ("refs.docx", None),
        ("refs", None),
    ],
)
def test_input_format_for(name: str, expected: str | None) -> None:
    assert api.input_format_for(name) == expected


# --- pasted lists -------------------------------------------------------------------------------


async def test_a_pasted_list_is_checked(settings: Settings) -> None:
    report = await api.acheck_text(
        PASTED, settings=settings, input_name="/home/someone/refs.txt", http=offline_fetcher()
    )

    assert report.input == "refs.txt"
    assert [result.reference.id for result in report.results] == ["ref-1", "ref-2", "ref-3"]
    lines = [
        (result.reference.location.line, result.reference.location.end_line)
        for result in report.results
        if result.reference.location is not None
    ]
    assert lines == [(3, 3), (4, 4), (5, 6)]
    first, web, invented = report.results
    assert first.reference.title == "Deep learning"
    assert first.reference.parsed_by == "rules"
    assert web.verdict is Verdict.CANT_CHECK
    assert web.summary == "Web pages are outside the databases searched"
    # Every source is unreachable, so the others could not be checked.
    assert {first.verdict, invented.verdict} == {Verdict.INCOMPLETE}


@pytest.mark.parametrize("name", ["refs.txt", "refs.md", "refs.text", "REFS.TXT"])
async def test_text_files_are_read_as_reference_lists(
    settings: Settings, tmp_path: Path, name: str
) -> None:
    path = tmp_path / name
    path.write_text(PASTED, encoding="utf-8")

    report = await api.acheck_path(path, settings=settings, http=offline_fetcher())

    assert report.input == name
    assert len(report.results) == 3
    location = report.results[0].reference.location
    assert location is not None
    assert (location.file, location.line) == (name, 3)


async def test_the_input_format_can_be_named(settings: Settings, tmp_path: Path) -> None:
    listing = tmp_path / "refs.list"
    listing.write_text(PASTED, encoding="utf-8")
    bib = tmp_path / "bibliography.data"
    bib.write_text(WEB_PAGES, encoding="utf-8")

    from_text = await api.acheck_path(
        listing, settings=settings, http=offline_fetcher(), input_format="text"
    )
    from_bib = await api.acheck_path(bib, settings=settings, http=FakeFetcher(), input_format="bib")

    assert len(from_text.results) == 3
    assert [result.reference.id for result in from_bib.results] == ["pytorch", "pytorch#2"]
    with pytest.raises(ValueError, match="input_format"):
        await api.acheck_path(listing, settings=settings, input_format="docx")  # type: ignore[arg-type]


@pytest.mark.parametrize("text", ["", "   \n\n  "])
async def test_text_without_references_is_an_input_error(settings: Settings, text: str) -> None:
    with pytest.raises(InputError, match=r"^no references found in the input$"):
        await api.acheck_text(text, settings=settings)


async def test_text_file_problems(settings: Settings, tmp_path: Path) -> None:
    latin = tmp_path / "latin.txt"
    latin.write_bytes(
        "1. M. Müller. A study of things. J. Stuff, 2020.\n2. J. Doe. Another study. "
        "J. Stuff, 2021.\n".encode("latin-1")
    )
    binary = tmp_path / "binary.txt"
    binary.write_bytes(b"1. A reference\x00\x01\x02 with bytes")
    empty = tmp_path / "empty.md"
    empty.write_text("\n  \n\n", encoding="utf-8")

    report = await api.acheck_path(latin, settings=settings, http=offline_fetcher())
    assert report.warnings == [
        "latin.txt is not valid UTF-8, so it was read as Latin-1; accents may be wrong."
    ]
    assert report.results[0].reference.raw.startswith("M. Müller.")
    with pytest.raises(InputError, match=r"binary\.txt is not a text file"):
        await api.acheck_path(binary, settings=settings)
    with pytest.raises(InputError, match=r"^no references found in empty\.md$"):
        await api.acheck_path(empty, settings=settings)
    with pytest.raises(InputError, match=r"Cannot read missing\.txt"):
        await api.acheck_path(tmp_path / "missing.txt", settings=settings)


# --- PDFs ---------------------------------------------------------------------------------------


async def test_the_reference_list_of_a_pdf_is_checked(settings: Settings, tmp_path: Path) -> None:
    path = paper(tmp_path / "paper.pdf")

    report = await api.acheck_pdf(path, settings=settings, http=offline_fetcher())

    assert report.input == "paper.pdf"
    assert len(report.results) == 3
    for result in report.results:
        location = result.reference.location
        assert location is not None
        assert (location.file, location.page, location.line) == ("paper.pdf", 2, None)
    assert report.results[0].reference.title == "Deep learning"
    assert report.results[2].verdict is Verdict.CANT_CHECK


async def test_a_pdf_can_be_labelled_for_the_report(settings: Settings, tmp_path: Path) -> None:
    path = paper(tmp_path / "upload-1234.pdf")

    report = await api.acheck_path(path, settings=settings, http=offline_fetcher())
    labelled = await api.acheck_pdf(
        path, settings=settings, http=offline_fetcher(), input_name="<stdin>"
    )

    assert report.input == "upload-1234.pdf"
    assert labelled.input == "<stdin>"
    assert {
        result.reference.location.file
        for result in labelled.results
        if result.reference.location is not None
    } == {"<stdin>"}


async def test_a_pdf_without_a_reference_list_is_an_input_error(
    settings: Settings, tmp_path: Path
) -> None:
    doc = Document()
    doc.heading("1 Introduction")
    doc.paragraph("A short note that cites nothing at all. " * 20)
    path = doc.write(tmp_path / "note.pdf")

    with pytest.raises(InputError, match=r"^No reference section found in note\.pdf"):
        await api.acheck_pdf(path, settings=settings)


async def test_a_damaged_pdf_is_an_input_error(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nnot really a pdf")

    with pytest.raises(InputError, match=r"broken\.pdf"):
        await api.acheck_path(path, settings=settings)


async def test_suffix_check_ignores_case(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "REFS.BIB"
    path.write_text(WEB_PAGES, encoding="utf-8")

    report = await api.acheck_path(str(path), settings=settings, http=FakeFetcher())

    assert report.input == "REFS.BIB"


async def test_missing_file_is_an_input_error(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(InputError, match=r"Cannot read missing\.bib"):
        await api.acheck_path(tmp_path / "missing.bib", settings=settings)


async def test_file_without_entries_is_an_input_error(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "empty.bib"
    path.write_text("% nothing yet\n", encoding="utf-8")

    with pytest.raises(InputError, match=r"^no references found in empty\.bib$"):
        await api.acheck_path(path, settings=settings)


def test_blocking_wrappers(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    path.write_text(WEB_PAGES, encoding="utf-8")
    web = [REFS[2], "Hugging Face. Transformers. https://github.com/huggingface/transformers"]
    pdf = paper(tmp_path / "paper.pdf", web)
    listing = tmp_path / "refs.list"
    listing.write_text("\n\n".join(web), encoding="utf-8")
    seen: list[CheckResult] = []

    from_text = api.check_bib_text(WEB_PAGES, settings=settings, input_name="refs.bib")
    from_path = api.check_path(
        path, settings=settings, on_result=lambda result, done, total: seen.append(result)
    )
    from_list = api.check_text("\n\n".join(web), settings=settings, input_name="refs.txt")
    from_pdf = api.check_pdf(pdf, settings=settings)
    from_named = api.check_path(listing, settings=settings, input_format="text")

    assert [r.verdict for r in from_text.results] == [Verdict.CANT_CHECK, Verdict.CANT_CHECK]
    assert [r.reference.id for r in from_path.results] == ["pytorch", "pytorch#2"]
    assert len(seen) == 2
    for report in (from_list, from_pdf, from_named):
        assert [r.verdict for r in report.results] == [Verdict.CANT_CHECK, Verdict.CANT_CHECK]
