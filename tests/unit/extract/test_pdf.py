from __future__ import annotations

import json
import math
import os
import platform
import re
import resource
import runpy
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pdfgen import Document, Page, pdf_bytes

from citevet.errors import InputError
from citevet.extract import pdf, pdf_worker
from citevet.extract.pdf import NO_TEXT_LAYER, clean_text, extract_pages, references_from_pdf
from citevet.extract.pdf_worker import (
    Box,
    Glyph,
    disorder,
    entry_numbers,
    numbers_out_of_order,
    reading_regions,
    reads_in_better_order,
    text_by_position,
)
from citevet.models import Location

BODY = (
    "Reference lists are printed in many styles. This paper describes how a checker finds "
    "the list in a PDF, splits it into entries and looks each one up. "
) * 4
REFS = [
    "A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and "
    "I. Polosukhin. Attention is all you need. In Advances in Neural Information Processing "
    "Systems, 2017.",
    "J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova. BERT: Pre-training of deep "
    "bidirectional transformers for language understanding. In NAACL, 2019.",
    "K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition. In "
    "CVPR, pages 770-778, 2016. doi:10.1109/CVPR.2016.90",
    "D. P. Kingma and J. Ba. Adam: A method for stochastic optimization. arXiv preprint "
    "arXiv:1412.6980, 2014.",
    "Y. LeCun, Y. Bengio, and G. Hinton. Deep learning. Nature, 521(7553):436-444, 2015.",
]
AUTHOR_YEAR = [
    "Bahdanau, D., Cho, K., and Bengio, Y. (2015). Neural machine translation by jointly "
    "learning to align and translate. In International Conference on Learning Representations.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1):5-32.",
    "Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of deep "
    "bidirectional transformers for language understanding. In Proceedings of NAACL, "
    "pages 4171-4186.",
    "Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural Computation, "
    "9(8):1735-1780.",
    "Kingma, D. P. and Ba, J. (2015). Adam: A method for stochastic optimization. In ICLR.",
    "LeCun, Y., Bengio, Y., and Hinton, G. (2015). Deep learning. Nature, 521(7553):436-444.",
    "Wager, S. and Athey, S. (2018). Estimation and inference of heterogeneous treatment effects "
    "using random forests. Journal of the American Statistical Association, 113(523):1228-1242.",
]
SCANNED = Page(drawing="0.6 g 72 72 468 648 re f")

_SYLLABLES = ("ba", "ko", "ri", "mel", "dan", "su", "ve", "tor", "li", "ga", "pen", "ho")
_TOPICS = (
    "sparse coding",
    "dark matter halos",
    "graph colouring",
    "protein folding",
    "galaxy mergers",
    "speech synthesis",
    "tidal streams",
    "image denoising",
    "market design",
    "soil carbon",
    "cosmic shear",
    "query planning",
    "gene regulation",
)


def surname(number: int) -> str:
    """A made-up surname, different for each number below 1728."""
    first, second, third = (
        _SYLLABLES[number % 12],
        _SYLLABLES[number // 12 % 12],
        _SYLLABLES[number // 144 % 12],
    )
    return (first + second + third).capitalize()


def topic(number: int) -> str:
    return f"{_TOPICS[number % len(_TOPICS)]} and {_TOPICS[(number * 5 + 3) % len(_TOPICS)]}"


def ieee_entries(count: int) -> list[str]:
    """Numbered-style entries whose lines all differ, letters and not only digits."""
    return [
        f"{surname(n)[0]}. {surname(n)}, {surname(n + 300)[0]}. {surname(n + 300)}, and "
        f"{surname(n + 600)[0]}. {surname(n + 600)}. On {topic(n)}. In Proceedings of the "
        f"{surname(n + 900)} Workshop, pages {n + 10}-{n + 19}, {1990 + n % 30}."
        for n in range(count)
    ]


def apa_entries(count: int) -> list[str]:
    """Author-year entries whose lines all differ, letters and not only digits."""
    return [
        f"{surname(n)}, {surname(n)[0].upper()}. and {surname(n + 400)}, R. ({1990 + n % 30}). "
        f"Notes on {topic(n)}. Journal of {surname(n + 800)} Studies, {n + 3}({n % 4 + 1}), "
        f"{n + 100}-{n + 120}."
        for n in range(count)
    ]


def numbered_doc(count: int = 15, **options: Any) -> Document:
    doc = Document(**options)
    doc.heading("1 Introduction")
    doc.paragraph(BODY)
    doc.heading("References")
    for number in range(1, count + 1):
        doc.paragraph(f"[{number}] {REFS[(number - 1) % len(REFS)]}", hanging=14)
    return doc


def fake_worker(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    """Run ``code`` in place of the PDF worker."""
    monkeypatch.setattr(pdf, "_worker_command", lambda *_: [sys.executable, "-c", code])


def naive_text(path: Path, index: int = 0) -> str:
    """PDFium's own text for a page, in drawing order."""
    document = pdfium.PdfDocument(path)
    try:
        textpage = document[index].get_textpage()
        return str(textpage.get_text_bounded()).replace("\r\n", "\n")
    finally:
        document.close()


def markers(text: str) -> list[int]:
    return [int(number) for number in re.findall(r"\[(\d+)\]", text)]


# --- Cleaning text --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("one\r\ntwo\rthree", "one\ntwo\nthree"),
        ("Trans\x02formers", "Transformers"),
        ("COVID\x0219", "COVID-19"),
        ("Nash\x02Williams", "Nash-Williams"),
        ("state-of-the\x02art", "state-of-the-art"),
        ("https://example.org/some\x02thing", "https://example.org/some-thing"),
        ("Trans\x02", "Trans-"),
        ("G\u00a8uver", "Guver"),
        ("Tackstr \u00a8 om", "Tackstrom"),
        ("Lo\u00a8\u0131c Barrault", "Loic Barrault"),
        ("Erd\u02ddos", "Erdos"),
        ("Dom`enech", "Domenech"),
        ("Fran\u00b8cois", "Francois"),
        ("code `x` here", "code `x` here"),
        ("\u00b4 alone", "alone"),
        ("e\ufb03cient \ufb01ne-tuning", "efficient fine-tuning"),
        ("bad\x00\x07 char\x0c", "bad char"),
        ("  lots \t of\u00a0 space  ", "lots of space"),
    ],
)
def test_clean_text(raw: str, clean: str) -> None:
    assert clean_text(raw) == clean


@settings(max_examples=300, deadline=None)
@given(st.text())
def test_clean_text_takes_any_text(raw: str) -> None:
    cleaned = clean_text(raw)
    assert "\r" not in cleaned
    assert "\x02" not in cleaned
    assert all(line == line.strip() for line in cleaned.split("\n"))


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Trans\x02for\x02mers", "Transformers"),
        ("x" * 300 + "-ab\x02cd", "x" * 300 + "-ab-cd"),
        ("\x02start", "-start"),
        ("a\x02\x02b", "a--b"),
    ],
)
def test_hyphen_marks_in_unusual_places(raw: str, clean: str) -> None:
    assert clean_text(raw) == clean


@pytest.mark.parametrize(
    "raw",
    [
        "a" * 60_000,
        "a" * 60_000 + "\x02b",
        ("a" * 999 + "\x02") * 60,
        "ab\x02" * 20_000,
        ("w" * 5_000 + " ") * 12,
    ],
    ids=["one-long-word", "mark-at-the-end", "long-words-between-marks", "many-marks", "words"],
)
def test_clean_text_time_grows_with_the_length_of_the_text(raw: str) -> None:
    started = time.perf_counter()
    clean_text(raw)
    assert time.perf_counter() - started < 0.25


# --- Reading order --------------------------------------------------------------------------------

PAGE = Box(0, 0, 612, 792)


def rows(left: float, right: float, top: float, bottom: float, step: float = 12) -> list[Box]:
    boxes = []
    y = top
    while y >= bottom:
        boxes.append(Box(left, y - 8, right, y))
        y -= step
    return boxes


def test_one_column_page_reads_as_it_is() -> None:
    assert reading_regions(rows(72, 540, 720, 100), PAGE) is None


def test_one_column_page_of_separate_words_reads_as_it_is() -> None:
    words = []
    for line, box in enumerate(rows(72, 540, 720, 100)):
        x = 72.0 + (line % 7) * 3
        while x < 530:
            words.append(Box(x, box.bottom, min(x + 40, 540), box.top))
            x += 46
    assert reading_regions(words, PAGE) is None


def test_two_columns_read_left_then_right() -> None:
    boxes = rows(72, 290, 720, 100) + rows(322, 540, 720, 100)
    regions = reading_regions(boxes, PAGE)
    assert regions is not None
    top = max(box.top for box in boxes)
    bottom = min(box.bottom for box in boxes)
    middle = (290 + 322) / 2
    assert regions == [
        Box(0, top, 612, 792),
        Box(0, bottom, middle, top),
        Box(middle, bottom, 612, top),
        Box(0, 0, 612, bottom),
    ]


def test_full_width_title_and_table_are_read_across() -> None:
    title = [Box(150, 740, 460, 752)]
    table = [Box(72, 400, 540, 410), Box(72, 386, 540, 396)]
    boxes = title + rows(72, 290, 720, 420) + rows(322, 540, 720, 420)
    boxes += table + rows(72, 290, 370, 100) + rows(322, 540, 370, 100)
    regions = reading_regions(boxes, PAGE)
    assert regions is not None
    widths = [(round(region.left), round(region.right)) for region in regions]
    middle = round((290 + 322) / 2)
    assert widths == [
        (0, 612),  # title and the space above
        (0, middle),
        (middle, 612),
        (0, 612),  # table
        (0, middle),
        (middle, 612),
        (0, 612),  # below the columns
    ]
    assert regions[3] == Box(0, 386, 612, 410)


def test_page_number_above_one_column_is_read_first() -> None:
    page_number = Box(530, 756, 536, 763)
    boxes = [page_number, *rows(72, 290, 720, 100), *rows(322, 540, 720, 100)]
    regions = reading_regions(boxes, PAGE)
    assert regions is not None
    assert regions[0] == Box(0, 720, 612, 792)


def test_too_little_text_to_judge() -> None:
    assert reading_regions(rows(72, 290, 720, 700) + rows(322, 540, 720, 700), PAGE) is None
    assert reading_regions([], PAGE) is None


def grid_gutter(boxes: Sequence[Box]) -> tuple[float, float] | None:
    """The gutter search done position by position, to check the faster one against."""
    lowest = min(box.left for box in boxes)
    highest = max(box.right for box in boxes)
    width = highest - lowest
    if width < 100:
        return None
    origin = math.floor(lowest + 0.3 * width)
    size = math.floor(lowest + 0.7 * width) - origin
    deltas = [0.0] * (size + 1)
    for box in boxes:
        first = max(0, math.floor(box.left) - origin)
        last = min(size, math.ceil(box.right) - origin)
        if first < last:
            deltas[first] += box.height
            deltas[last] -= box.height
    coverage: list[float] = []
    running = 0.0
    for delta in deltas[:size]:
        running += delta
        coverage.append(running)
    least = min(coverage)
    best: tuple[int, int] | None = None
    run_start: int | None = None
    for position, value in enumerate([*coverage, math.inf]):
        if value <= least + 0.5:
            if run_start is None:
                run_start = position
        elif run_start is not None:
            if best is None or position - run_start > best[1] - best[0]:
                best = (run_start, position)
            run_start = None
    if best is None or best[1] - best[0] < 5:
        return None
    return float(origin + best[0]), float(origin + best[1])


_BOXES = st.lists(
    st.builds(
        lambda left, width, bottom, height: Box(left, bottom, left + width, bottom + height),
        st.floats(0, 600),
        st.floats(0, 400),
        st.floats(0, 780),
        st.floats(0.5, 30),
    ),
    min_size=1,
    max_size=60,
)


@settings(max_examples=400, deadline=None)
@given(_BOXES)
def test_gutter_search_agrees_with_the_search_by_position(boxes: list[Box]) -> None:
    assert pdf_worker._find_gutter(boxes) == grid_gutter(boxes)


def test_gutter_search_does_not_grow_with_the_page_width() -> None:
    width = 20_000_000.0
    page = Box(0, 0, width, 792)
    boxes = rows(10, 300, 720, 600) + rows(width - 300, width - 10, 720, 600)
    tracemalloc.start()
    try:
        started = time.perf_counter()
        regions = reading_regions(boxes, page)
        elapsed = time.perf_counter() - started
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert regions is not None
    assert peak < 1_000_000
    assert elapsed < 0.25


# --- Lines drawn out of order ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("numbers", "out_of_place"),
    [
        ([], 0),
        ([1, 2, 3, 4], 0),
        ([1, 3, 4], 0),
        ([2, 1, 3, 4], 1),
        ([*range(25, 49), *range(1, 25)], 24),
        ([1, 25, 2, 26, 3, 27], 2),
    ],
)
def test_disorder(numbers: list[int], out_of_place: int) -> None:
    assert disorder(numbers) == out_of_place


def test_entry_numbers_by_kind_of_marker() -> None:
    text = "[3] C.\n  [1] A.\nwrapped line\n2. B.\n(4) D.\n5) E.\n2019. Not a marker."
    assert entry_numbers(text) == [[3, 1], [4], [5], [2]]
    assert not numbers_out_of_order(text)
    assert numbers_out_of_order("[3] C.\n[1] A.\n[4] D.\n[2] B.")


def test_reordering_must_put_numbers_in_better_order_and_lose_none() -> None:
    scrambled = "[3] C.\n[1] A.\n[4] D.\n[2] B."
    assert reads_in_better_order("[1] A.\n[2] B.\n[3] C.\n[4] D.", scrambled)
    assert not reads_in_better_order("[1] A.\n[2] B.", scrambled)
    assert not reads_in_better_order(scrambled, scrambled)


def glyphs(text: str, left: float, baseline: float, size: float = 10) -> list[Glyph]:
    """The characters of ``text`` set from ``left`` on ``baseline``, 0.5 em each; a space has
    no extent of its own."""
    out = []
    for position, char in enumerate(text):
        x = left + position * size / 2
        box = None if char == " " else Box(x, baseline - 2, x + size / 2, baseline + 7)
        if char == ",":
            box = Box(x, baseline - 2, x + 1, baseline + 1)
        out.append(Glyph(char, box, baseline))
    return out


TWO_COLUMNS = [Box(0, 0, 306, 792), Box(306, 0, 612, 792)]


def test_text_by_position_reads_each_column_top_to_bottom() -> None:
    drawn = [
        *glyphs("[3] Third, entry", 320, 700),
        *glyphs("[2] Second entry", 72, 680),
        *glyphs("[1] First entry", 72, 700),
        *glyphs("goes on, here", 320, 688),
        *glyphs("[4] Fourth", 320, 676),
    ]
    assert text_by_position(drawn, TWO_COLUMNS) == (
        "[1] First entry\n[2] Second entry\n[3] Third, entry\ngoes on, here\n[4] Fourth"
    )


def test_text_by_position_joins_pieces_of_a_line_and_keeps_lines_apart() -> None:
    drawn = [
        *glyphs("of the line", 72 + 12 * 5, 700),
        Glyph("\n", None),
        *glyphs("Next line", 72, 688),
        Glyph("\n", None),
        *glyphs("The start", 72, 700),
    ]
    assert text_by_position(drawn, TWO_COLUMNS) == "The start of the line\nNext line"


def test_text_by_position_sets_text_along_the_margin_aside() -> None:
    stamp = [
        Glyph(char, Box(20, 300 + 8 * n, 28, 306 + 8 * n), 300.0 + 8 * n, upright=False)
        for n, char in enumerate("arXiv:2401.00001v1")
    ]
    drawn = [*glyphs("[1] First", 72, 700), *stamp, *glyphs("[2] Second", 72, 688)]
    assert text_by_position(drawn, TWO_COLUMNS) == "[1] First\n[2] Second\narXiv:2401.00001v1"


# --- The worker -----------------------------------------------------------------------------------


def test_worker_reads_pages(tmp_path: Path) -> None:
    path = numbered_doc(count=40).write(tmp_path / "paper.pdf")
    result = pdf_worker.read_pages(str(path), 400)
    assert result["failed"] == []
    assert result["reordered"] == []
    assert len(result["pages"]) == 2
    assert "References" in result["pages"][0]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (numbered_doc().to_bytes(user_password="secret"), {"error": "encrypted"}),
        (b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ngarbage", {"error": "unreadable"}),
        (b"not a pdf at all", {"error": "unreadable"}),
    ],
)
def test_worker_errors(tmp_path: Path, content: bytes, expected: dict[str, str]) -> None:
    path = tmp_path / "file.pdf"
    path.write_bytes(content)
    assert pdf_worker.read_pages(str(path), 400) == expected


def test_worker_page_limit(tmp_path: Path) -> None:
    path = tmp_path / "long.pdf"
    path.write_bytes(pdf_bytes([SCANNED, SCANNED, SCANNED]))
    assert pdf_worker.read_pages(str(path), 2) == {"error": "too_many_pages", "count": 3}


def test_worker_prints_one_json_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = numbered_doc(count=3).write(tmp_path / "paper.pdf")
    assert pdf_worker.main(["--max-pages", "5", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    assert out.isascii()
    assert "[1] A. Vaswani" in json.loads(out)["pages"][0]


def test_worker_cleans_the_text_it_returns(tmp_path: Path) -> None:
    doc = Document()
    doc.paragraph(BODY)
    doc.heading("References")
    doc.paragraph(["[1] B. G\xa8uver and C. Mu˜noz. A state-of-the-", "art model. 2021."])
    pages = pdf_worker.read_pages(str(doc.write(tmp_path / "paper.pdf")), 400)["pages"]
    assert pages[0].endswith(
        "\nReferences\n[1] B. Guver and C. Munoz. A state-of-the-art model. 2021."
    )
    assert "\r" not in pages[0]
    assert clean_text(pages[0]) == pages[0]


def test_worker_stops_past_the_text_limit(tmp_path: Path) -> None:
    path = numbered_doc(count=40).write(tmp_path / "paper.pdf")
    assert pdf_worker.read_pages(str(path), 400, max_chars=1000) == {
        "error": "too_much_text",
        "limit": 1000,
    }
    assert "pages" in pdf_worker.read_pages(str(path), 400, max_chars=1_000_000)


def test_worker_reports_running_out_of_memory(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def exhausted(*args: object) -> dict[str, Any]:
        raise MemoryError

    monkeypatch.setattr(pdf_worker, "read_pages", exhausted)
    assert pdf_worker.main(["paper.pdf"]) == 0
    assert json.loads(capsys.readouterr().out) == {"error": "memory"}


def test_worker_caps_its_address_space_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, tuple[int, int]]] = []
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(resource, "setrlimit", lambda which, limits: calls.append((which, limits)))
    unlimited = resource.RLIM_INFINITY
    monkeypatch.setattr(resource, "getrlimit", lambda which: (unlimited, unlimited))
    pdf_worker.limit_memory()
    low = 1024**3
    monkeypatch.setattr(resource, "getrlimit", lambda which: (low, low))
    pdf_worker.limit_memory()
    assert calls == [
        (resource.RLIMIT_AS, (pdf_worker.MEMORY_LIMIT, unlimited)),
        (resource.RLIMIT_AS, (low, low)),
    ]
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    pdf_worker.limit_memory()
    assert len(calls) == 2


def test_worker_program_caps_its_address_space_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    calls: list[int] = []
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(resource, "setrlimit", lambda which, limits: calls.append(which))
    monkeypatch.setattr(sys, "argv", ["pdf_worker", "--", str(path)])
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(pdf_worker.__file__, run_name="__main__")
    assert exited.value.code == 0
    assert calls == [resource.RLIMIT_AS]
    assert "References" in json.loads(capsys.readouterr().out)["pages"][0]


def test_worker_program_applies_the_caps_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    calls: list[tuple[int, tuple[int, int]]] = []
    unlimited = resource.RLIM_INFINITY
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(resource, "getrlimit", lambda which: (unlimited, unlimited))
    monkeypatch.setattr(resource, "setrlimit", lambda which, limits: calls.append((which, limits)))
    argv = ["pdf_worker", "--memory-limit", "268435456", "--cpu-limit", "7", "--", str(path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(pdf_worker.__file__, run_name="__main__")
    assert exited.value.code == 0
    assert calls == [
        (resource.RLIMIT_AS, (268435456, unlimited)),
        (resource.RLIMIT_CPU, (7, 8)),
    ]
    assert "References" in json.loads(capsys.readouterr().out)["pages"][0]


@pytest.mark.skipif(os.name != "posix", reason="processor time limits are a POSIX feature")
def test_limit_cpu_keeps_below_an_existing_hard_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, tuple[int, int]]] = []
    monkeypatch.setattr(resource, "setrlimit", lambda which, limits: calls.append((which, limits)))
    monkeypatch.setattr(resource, "getrlimit", lambda which: (resource.RLIM_INFINITY, 3))
    pdf_worker.limit_cpu(60)
    monkeypatch.setattr(resource, "getrlimit", lambda which: (0, resource.RLIM_INFINITY))
    pdf_worker.limit_cpu(0)
    assert calls == [(resource.RLIMIT_CPU, (3, 3)), (resource.RLIMIT_CPU, (1, 2))]


def test_the_reader_passes_its_memory_cap_and_a_cpu_cap_from_the_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    commands: list[list[str]] = []
    real = pdf._worker_command

    def recording(*args: Any) -> list[str]:
        command = real(*args)
        commands.append(command)
        return command

    monkeypatch.setattr(pdf, "_worker_command", recording)
    extract_pages(path, timeout=12.5, memory_limit=300_000_000)
    extract_pages(path)
    first, default = commands
    assert first[first.index("--memory-limit") + 1] == "300000000"
    assert first[first.index("--cpu-limit") + 1] == "13"
    assert default[default.index("--memory-limit") + 1] == str(pdf_worker.MEMORY_LIMIT)
    assert default[default.index("--cpu-limit") + 1] == str(math.ceil(pdf.DEFAULT_TIMEOUT))


@pytest.mark.skipif(os.name != "posix", reason="processor time limits are a POSIX feature")
def test_a_worker_past_its_cpu_cap_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    fake_worker(
        monkeypatch,
        "from citevet.extract import pdf_worker\npdf_worker.limit_cpu(1)\nwhile True:\n    pass\n",
    )
    with pytest.raises(InputError, match=r"Reading paper\.pdf took more processing time"):
        extract_pages(path, timeout=30.0)


@pytest.mark.skipif(platform.system() != "Linux", reason="only Linux enforces the cap")
def test_capped_worker_reads_a_pdf_but_cannot_take_more_memory(tmp_path: Path) -> None:
    path = numbered_doc(count=40).write(tmp_path / "paper.pdf")
    code = (
        "import json, resource, sys\n"
        "from citevet.extract import pdf_worker\n"
        "pdf_worker.limit_memory()\n"
        "pages = pdf_worker.read_pages(sys.argv[1], 400)['pages']\n"
        "print(json.dumps([resource.getrlimit(resource.RLIMIT_AS)[0], len(pages)]))\n"
        "bytearray(2 * 1024 ** 3)\n"
    )
    # This interpreter, running the code above.
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, str(path)], capture_output=True, text=True, check=False
    )
    assert json.loads(done.stdout) == [pdf_worker.MEMORY_LIMIT, 2]
    assert done.returncode != 0
    assert "MemoryError" in done.stderr


# --- extract_pages --------------------------------------------------------------------------------


def test_extract_pages(tmp_path: Path) -> None:
    pages = extract_pages(numbered_doc(count=40).write(tmp_path / "paper.pdf"))
    assert len(pages) == 2
    assert pages[0].startswith("1 Introduction\n")
    assert markers("\n".join(pages)) == list(range(1, 41))
    assert "\r" not in pages[0]


def test_two_columns_drawn_row_by_row_are_read_column_by_column(tmp_path: Path) -> None:
    doc = Document(columns=2, interleave=True, size=9, leading=11)
    for number in range(1, 46):
        doc.paragraph(f"[{number}] {REFS[(number - 1) % len(REFS)]}", hanging=12)
    path = doc.write(tmp_path / "rows.pdf")

    naive = naive_text(path)
    # PDFium joins each left-column line with the right-column line drawn next to it.
    assert markers(naive) != sorted(markers(naive))
    assert any(re.search(r"\S \[\d+\] ", line) for line in naive.splitlines())

    page = extract_pages(path)[0]
    assert markers(page) == sorted(markers(page))
    refs, warnings = references_from_pdf(path)
    assert warnings == []
    assert len(refs) == 45
    assert [ref.raw for ref in refs[:5]] == REFS


def test_two_column_author_year_list_drawn_row_by_row(tmp_path: Path) -> None:
    doc = Document(
        columns=2,
        interleave=True,
        size=9,
        leading=11,
        header="Running Title of the Paper",
        footer="{page}",
    )
    doc.paragraph(BODY)
    doc.heading("REFERENCES")
    for entry in AUTHOR_YEAR * 3:
        doc.paragraph(entry, hanging=10)
    refs, warnings = references_from_pdf(doc.write(tmp_path / "rows.pdf"))
    assert warnings == []
    assert [ref.raw for ref in refs] == AUTHOR_YEAR * 3


def test_full_width_title_above_two_columns(tmp_path: Path) -> None:
    doc = Document(
        columns=2,
        size=9,
        leading=11,
        title=["Finding References in Two-Column Papers Set by a Word Processor"],
        interleave=True,
    )
    doc.paragraph(BODY)
    doc.heading("References")
    for number in range(1, 31):
        doc.paragraph(f"[{number}] {REFS[(number - 1) % len(REFS)]}", hanging=12)
    path = doc.write(tmp_path / "titled.pdf")
    page = extract_pages(path)[0]
    assert page.startswith("Finding References in Two-Column Papers Set by a Word Processor\n")
    refs, warnings = references_from_pdf(path)
    assert warnings == []
    assert [ref.raw for ref in refs] == REFS * 6


def test_two_column_list_drawn_out_of_order_is_read_by_position(tmp_path: Path) -> None:
    entries = ieee_entries(48)
    doc = Document(columns=2, shuffle=7, size=9, leading=11)
    doc.heading("References")
    for number, entry in enumerate(entries, start=1):
        doc.paragraph(f"[{number}] {entry}", hanging=12)
    path = doc.write(tmp_path / "shuffled.pdf")

    # In drawing order the numbers run out of order within each column.
    assert markers(naive_text(path)) != sorted(markers(naive_text(path)))
    assert pdf_worker.read_pages(str(path), 400)["reordered"] == [1, 2]
    refs, warnings = references_from_pdf(path)
    assert warnings == []
    assert [ref.raw for ref in refs] == entries


def test_one_column_page_drawn_out_of_order_is_never_reordered(tmp_path: Path) -> None:
    doc = Document(shuffle=7)
    doc.heading("References")
    for number, entry in enumerate(ieee_entries(20), start=1):
        doc.paragraph(f"[{number}] {entry}", hanging=12)
    result = pdf_worker.read_pages(str(doc.write(tmp_path / "shuffled.pdf")), 400)
    assert result["reordered"] == []
    assert markers(result["pages"][0]) != sorted(markers(result["pages"][0]))


def test_list_ends_before_a_page_of_figures(tmp_path: Path) -> None:
    doc = numbered_doc(count=5)
    doc.page_break()
    doc.paragraph(["Figure 7: Accuracy against the number of training steps.", "0.2 0.4 0.6 0.8"])
    refs, warnings = references_from_pdf(doc.write(tmp_path / "paper.pdf"))
    assert warnings == []
    assert [ref.raw for ref in refs] == REFS


def test_hyphenation_and_detached_accents(tmp_path: Path) -> None:
    doc = Document()
    doc.paragraph(BODY)
    doc.heading("References")
    doc.paragraph(["[1] A. Author. Neural Trans-", "formers for COVID-", "19 data. 2020."])
    doc.paragraph(["[2] B. G\xa8uver and C. Mu\u02dcnoz. A state-of-the-", "art model. 2021."])
    refs, _ = references_from_pdf(doc.write(tmp_path / "paper.pdf"))
    assert [ref.raw for ref in refs] == [
        "A. Author. Neural Transformers for COVID-19 data. 2020.",
        "B. Guver and C. Munoz. A state-of-the-art model. 2021.",
    ]


def test_password_protected_pdf(tmp_path: Path) -> None:
    path = tmp_path / "locked.pdf"
    path.write_bytes(numbered_doc().to_bytes(user_password="secret"))
    with pytest.raises(InputError, match=r"locked\.pdf is protected by a password"):
        extract_pages(path)


def test_pdf_with_only_an_owner_password_is_read(tmp_path: Path) -> None:
    path = tmp_path / "restricted.pdf"
    path.write_bytes(numbered_doc(count=5).to_bytes(owner_password="owner"))
    refs, _ = references_from_pdf(path)
    assert [ref.raw for ref in refs] == REFS


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ngarbage", r"damaged or not a valid PDF"),
        (b"Smith, J. (2020). Not a PDF at all.", r"is not a PDF file"),
        (b"", r"is not a PDF file"),
    ],
)
def test_broken_files(tmp_path: Path, content: bytes, message: str) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(content)
    with pytest.raises(InputError, match=message):
        extract_pages(path)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError, match=r"Cannot read missing\.pdf"):
        extract_pages(tmp_path / "missing.pdf")


def test_scanned_pdf_has_no_text_layer(tmp_path: Path) -> None:
    path = tmp_path / "scan.pdf"
    path.write_bytes(pdf_bytes([SCANNED, SCANNED]))
    with pytest.raises(InputError) as caught:
        extract_pages(path)
    assert str(caught.value) == NO_TEXT_LAYER
    assert NO_TEXT_LAYER == "This PDF has no text layer (scanned?); OCR it first."


def test_size_and_page_limits(tmp_path: Path) -> None:
    path = numbered_doc(count=40).write(tmp_path / "paper.pdf")
    with pytest.raises(InputError, match=r"paper\.pdf is larger than 0\.001 MB"):
        extract_pages(path, max_bytes=1000)
    with pytest.raises(InputError, match=r"paper\.pdf has 2 pages; at most 1 can be read"):
        extract_pages(path, max_pages=1)


def test_text_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = numbered_doc(count=40).write(tmp_path / "paper.pdf")
    message = r"paper\.pdf has more than 1,000 characters of text; at most 1,000 can be read\."
    with pytest.raises(InputError, match=message):
        extract_pages(path, max_chars=1000)
    # The limit holds even if the reader does not keep to it.
    fake_worker(monkeypatch, f"print({json.dumps(json.dumps({'pages': [BODY * 3]}))})")
    with pytest.raises(InputError, match=message):
        extract_pages(path, max_chars=1000)


def test_reader_out_of_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    fake_worker(monkeypatch, 'print(\'{"error": "memory"}\')')
    with pytest.raises(InputError, match=r"Reading paper\.pdf needs more memory than allowed"):
        extract_pages(path)


def test_worker_environment_keeps_only_what_an_interpreter_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in list(os.environ):
        monkeypatch.delenv(name)
    kept = {"PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR"}
    for name in [*kept, "GROQ_API_KEY", "OPENALEX_API_KEY", "PYTHONPATH", "SYSTEMROOT"]:
        monkeypatch.setenv(name, "value")
    expected = kept | {"SYSTEMROOT"} if os.name == "nt" else kept
    assert set(pdf._worker_env()) == expected


def test_worker_gets_no_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-not-for-the-pdf-reader")
    monkeypatch.setenv("CITEVET_OPENALEX_API_KEY", "not-for-the-pdf-reader")
    code = (
        "import json, os; "
        "print(json.dumps({'pages': [' '.join(sorted(os.environ)) + ' ' + 'x' * 60]}))"
    )
    fake_worker(monkeypatch, code)
    names = set(extract_pages(path)[0].split())
    assert "PATH" in names
    assert "GROQ_API_KEY" not in names
    assert "CITEVET_OPENALEX_API_KEY" not in names


@pytest.mark.skipif(os.name != "posix", reason="process groups are a POSIX feature")
def test_what_the_worker_started_is_killed_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    started, survived = tmp_path / "started", tmp_path / "survived"
    child = (
        f"import pathlib, time; pathlib.Path({str(started)!r}).touch(); time.sleep(2); "
        f"pathlib.Path({str(survived)!r}).touch()"
    )
    fake_worker(
        monkeypatch,
        f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); "
        "time.sleep(30)",
    )
    begun = time.monotonic()
    with pytest.raises(InputError, match=r"took longer than 1 seconds"):
        extract_pages(path, timeout=1.0)
    time.sleep(max(0.0, begun + 3.0 - time.monotonic()))
    assert started.exists()
    assert not survived.exists()


def test_file_name_that_looks_like_an_option(tmp_path: Path) -> None:
    path = numbered_doc(count=2).write(tmp_path / "-h.pdf")
    assert "References" in extract_pages(path)[0]


def test_slow_worker_times_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    fake_worker(monkeypatch, "import time; time.sleep(30)")
    with pytest.raises(InputError, match=r"Reading paper\.pdf took longer than 0\.5 seconds"):
        extract_pages(path, timeout=0.5)


@pytest.mark.parametrize(
    "code",
    [
        "import os; os.abort()",
        "import sys; sys.exit(3)",
        "print('not json')",
        "pass",
    ],
)
def test_crashing_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    fake_worker(monkeypatch, code)
    with pytest.raises(InputError, match=r"the PDF reader stopped unexpectedly"):
        extract_pages(path)


def test_worker_output_of_the_wrong_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    fake_worker(monkeypatch, "print('{\"pages\": [1, 2]}')")
    with pytest.raises(InputError, match=r"unexpected output"):
        extract_pages(path)


# --- references_from_pdf --------------------------------------------------------------------------


def test_numbered_list_over_two_pages_with_running_heads_and_an_appendix(tmp_path: Path) -> None:
    doc = numbered_doc(
        count=40, header="Journal of Testing 12 (2024) {page}", footer="Page {page} of 3"
    )
    doc.heading("A Proofs of the main results")
    doc.paragraph(BODY)
    path = doc.write(tmp_path / "paper.pdf")
    refs, warnings = references_from_pdf(path)
    assert warnings == []
    assert len(refs) == 40
    assert [ref.raw for ref in refs] == REFS * 8
    assert all("Journal of Testing" not in ref.raw and "Page" not in ref.raw for ref in refs)
    assert refs[0].id == "ref-1"
    assert refs[0].location == Location(file="paper.pdf", page=1)
    assert refs[-1].location == Location(file="paper.pdf", page=2)
    assert refs[2].doi == "10.1109/cvpr.2016.90"
    assert refs[3].arxiv_id == "1412.6980"


def test_list_without_heading(tmp_path: Path) -> None:
    doc = Document(columns=2, size=9, leading=11)
    doc.paragraph(BODY)
    for number in range(1, 21):
        doc.paragraph(f"{number}. {REFS[(number - 1) % len(REFS)]}")
    refs, warnings = references_from_pdf(doc.write(tmp_path / "paper.pdf"))
    assert warnings == []
    assert [ref.raw for ref in refs] == REFS * 4


def test_author_year_list_followed_by_an_appendix(tmp_path: Path) -> None:
    doc = Document()
    doc.paragraph(BODY)
    doc.heading("References")
    for entry in AUTHOR_YEAR:
        doc.paragraph(entry, hanging=18)
    doc.heading("Appendix A. Additional results")
    doc.paragraph(BODY)
    refs, warnings = references_from_pdf(doc.write(tmp_path / "paper.pdf"))
    assert warnings == []
    assert [ref.raw for ref in refs] == AUTHOR_YEAR


def test_pdf_without_reference_list(tmp_path: Path) -> None:
    doc = Document()
    doc.paragraph(BODY)
    path = tmp_path / "notes.pdf"
    path.write_bytes(pdf_bytes([*doc.pages(), SCANNED, SCANNED]))
    assert references_from_pdf(path) == (
        [],
        ["No reference section found in notes.pdf; 2 of 3 pages have no text layer (scanned?)."],
    )
    path.write_bytes(doc.to_bytes())
    assert references_from_pdf(path) == ([], ["No reference section found in notes.pdf."])


def test_unreadable_pages_are_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    result = {"pages": [f"References\n[1] {REFS[0]}\n[2] {REFS[1]}", ""], "failed": [2]}
    fake_worker(monkeypatch, f"print({json.dumps(json.dumps(result))})")
    refs, warnings = references_from_pdf(path)
    assert [ref.raw for ref in refs] == REFS[:2]
    assert warnings == ["Could not read the text of page 2 of paper.pdf."]


def test_every_page_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = numbered_doc(count=2).write(tmp_path / "paper.pdf")
    fake_worker(monkeypatch, 'print(\'{"pages": ["", ""], "failed": [1, 2]}\')')
    with pytest.raises(InputError, match=r"paper\.pdf is damaged: no page could be read"):
        extract_pages(path)


def test_paper_and_supplement_lists_are_both_read(tmp_path: Path) -> None:
    supplement_only = (
        "T. Chen, S. Kornblith, M. Norouzi, and G. Hinton. A simple framework for contrastive "
        "learning of visual representations. In ICML, 2020."
    )
    doc = numbered_doc(count=5)
    doc.page_break()
    doc.heading("Supplementary Material")
    doc.paragraph(BODY)
    doc.heading("References")
    doc.paragraph(f"[1] {supplement_only}", hanging=14)
    doc.paragraph(f"[2] {REFS[0]}", hanging=14)
    refs, warnings = references_from_pdf(doc.write(tmp_path / "paper.pdf"))
    assert [ref.raw for ref in refs] == [*REFS, supplement_only]
    assert [ref.location.page if ref.location else None for ref in refs] == [1] * 5 + [2]
    assert warnings == [
        "paper.pdf has 2 reference lists (starting on pages 1, 2); all of them are checked, "
        "and an entry repeated in a later list only once."
    ]


def test_title_wrapped_onto_a_line_like_an_appendix_heading_stays_in_its_entry(
    tmp_path: Path,
) -> None:
    doc = Document()
    doc.paragraph(BODY)
    doc.heading("References")
    doc.paragraph(
        ["[1] Ting Chen, Simon Kornblith, Mohammad Norouzi, and", "Geoffrey Hinton. 2020."]
    )
    doc.paragraph(["A Simple Framework for Contrastive Learning of Visual"])
    doc.paragraph(["Representations. In ICML. 1597-1607."])
    for number, ref in enumerate(REFS[1:4], start=2):
        doc.paragraph(f"[{number}] {ref}", hanging=14)
    refs, warnings = references_from_pdf(doc.write(tmp_path / "paper.pdf"))
    assert warnings == []
    assert [ref.raw for ref in refs] == [
        "Ting Chen, Simon Kornblith, Mohammad Norouzi, and Geoffrey Hinton. 2020. A Simple "
        "Framework for Contrastive Learning of Visual Representations. In ICML. 1597-1607.",
        *REFS[1:4],
    ]


MNRAS = [
    ["Abel T., Bryan G. L., Norman M. L., 2002, Science, 295, 93"],
    ["Appel A. W., 1985, SIAM J. Sci. Stat. Comp., 6, 85"],
    [
        "Ascasibar Y., Yepes G., Muller V., Gottlober S., Prada F., Klypin A., 2003, MNRAS,",
        "346, 731",
    ],
    ["Bagla J. S., Ray S., 2003, New Astronomy, 8, 665"],
    [
        "Bonnell I. A., Bate M. R., Clarke C. J., Pringle J. E., Smith K. W.,",
        "Zinnecker H., 1997, MNRAS, 285, 201",
    ],
    [
        "Couchman H. M. P., Thomas P. A., Pearce F. R., Efstathiou G., 1995, ApJ, 452,",
        "797",
    ],
    ["Cox T. J., Primack J., Jonsson P., Somerville R. S., 2004, ApJL, 607, L87"],
    ["Dolag K., Bartelmann M., Perrotta F., et al., 2004, A&A, 416, 853"],
    [
        "Gao L., White S. D. M., Jenkins A., Frenk C., Springel V., Navarro J. F., 2005,",
        "MNRAS, submitted",
    ],
    [
        "Hairer E., Lubich C., Wanner G., 2002, Geometric Numerical Integration. Springer",
        "Series in Computational Mathematics, Springer, Berlin",
    ],
    ["Hernquist L., Katz N., 1989, ApJS, 70, 419"],
    [
        "Norman M. L., Bryan G. L., 1999, in Miyama S. M., Tomisaka K., eds, ASSL Vol. 240:",
        "Numerical Astrophysics. Kluwer, Dordrecht, p. 19",
    ],
    [
        "Press W. H., Teukolsky S. A., Vetterling W. T., Flannery B. P., 1992, Numerical",
        "Recipes in C, 2nd edn. Cambridge Univ. Press, Cambridge",
    ],
    ["Quinn T., Katz N., Stadel J., Lake G., 1997, preprint (astro-ph/9710043)"],
    ["Stadel J. G., 2001, PhD thesis, Univ. Washington"],
    [
        "Tornatore L., Borgani S., Springel V., Matteucci F., Menci N., Murante G., Tozzi P.,",
        "Moscardini L., 2003, MNRAS, 342, 1025",
    ],
    ["Warren M. S., Salmon J. K., 1993, in Supercomputing '93. IEEE Computer Soc., Los Alamos"],
    ["Yoshida N., Springel V., White S. D. M., Tormen G., 2000, ApJ, 544, L87"],
]


def test_astronomy_list_ending_entries_with_volume_and_page(tmp_path: Path) -> None:
    doc = Document(header="Simulating the Universe {page}", footer="(c) 2005 RAS, MNRAS 000, 1-9")
    doc.paragraph(BODY * 7)
    doc.heading("REFERENCES")
    for lines in MNRAS:
        doc.paragraph(lines)
    path = doc.write(tmp_path / "mnras.pdf")
    refs, warnings = references_from_pdf(path)
    assert len(extract_pages(path)) == 2
    assert warnings == []
    assert [ref.raw for ref in refs] == [" ".join(lines) for lines in MNRAS]


def test_running_heads_with_page_numbers_on_every_other_page(tmp_path: Path) -> None:
    entries = apa_entries(110)

    def head(page: int) -> str:
        if page == 1:
            return ""
        return f"{page} REFERENCES" if page % 2 == 0 else f"REFERENCES {page}"

    doc = Document(header=head)
    doc.paragraph(BODY)
    doc.heading("References")
    for entry in entries:
        doc.paragraph(entry, hanging=18)
    path = doc.write(tmp_path / "twoside.pdf")
    assert len(extract_pages(path)) >= 5
    refs, warnings = references_from_pdf(path)
    assert warnings == []
    assert [ref.raw for ref in refs] == entries


CHICAGO = [
    "Abbott, Andrew. 1988. The System of Professions: An Essay on the Division of Expert Labor. "
    "Chicago: University of Chicago Press.",
    "———. 2001. Chaos of Disciplines. Chicago: University of Chicago Press.",
    "———, and Jane Doe. 2005. A Book with a Coauthor. New York: Basic Books.",
    "Becker, Howard S. 1982. Art Worlds. Berkeley: University of California Press.",
    "A Emin Orhan, Vaibhav V Gupta, and Brenden M Lake. 2020. Self-supervised learning through "
    "the eyes of a child. In Advances in Neural Information Processing Systems.",
    "An Yang, Baosong Yang, Binyuan Hui, and Bo Zheng. 2024. Qwen2 technical report. arXiv "
    "preprint arXiv:2407.10671.",
    "———. 2025. A second report by the same authors. arXiv preprint arXiv:2501.00001.",
    "Bourdieu, Pierre. 1984. Distinction: A Social Critique of the Judgement of Taste. "
    "Cambridge, MA: Harvard University Press.",
]


def test_repeated_author_dashes_and_initials_without_full_stops(tmp_path: Path) -> None:
    doc = Document()
    doc.paragraph(BODY)
    doc.heading("Works Cited")
    for entry in CHICAGO:
        doc.paragraph(entry, hanging=18)
    refs, warnings = references_from_pdf(doc.write(tmp_path / "chicago.pdf"))
    assert warnings == []
    assert [ref.raw for ref in refs] == CHICAGO


def test_list_numbered_with_bare_numbers(tmp_path: Path) -> None:
    doc = Document()
    doc.paragraph(BODY)
    doc.heading("7 Bibliography")
    entries = ieee_entries(12)
    for number, entry in enumerate(entries, start=1):
        doc.paragraph(f"{number} {entry}")
    doc.heading("Supplementary Information")
    doc.paragraph(BODY)
    refs, warnings = references_from_pdf(doc.write(tmp_path / "rsc.pdf"))
    assert warnings == []
    assert [ref.raw for ref in refs] == entries


def test_list_that_seems_to_end_too_early_is_reported(tmp_path: Path) -> None:
    doc = Document()
    doc.paragraph(BODY)
    doc.heading("References")
    doc.paragraph(f"[1] {REFS[0]}", hanging=14)
    doc.paragraph(f"[2] {REFS[1]}", hanging=14)
    doc.heading("Appendix A: Supplementary results")
    doc.paragraph(f"[3] {REFS[2]}", hanging=14)
    refs, warnings = references_from_pdf(doc.write(tmp_path / "paper.pdf"))
    assert [ref.raw for ref in refs] == REFS[:2]
    assert warnings == [
        'The reference list in paper.pdf ends at "Appendix A: Supplementary results" (page 1), '
        "but what follows looks like more entries; they were not checked."
    ]
