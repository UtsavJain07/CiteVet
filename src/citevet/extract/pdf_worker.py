"""Read the text of every page of a PDF; meant to run in its own process.

``python -m citevet.extract.pdf_worker [--max-pages N] [--max-chars N] PATH`` prints one line of
JSON on stdout: ``{"pages": [...], "failed": [...], "reordered": [...]}`` with the text of each
page, cleaned by :func:`clean_text`, the 1-based numbers of pages that could not be read, and
those of pages whose lines were put in order by their position (see below), or
``{"error": CODE, ...}`` when the document cannot be read at all or holds more than
``--max-chars`` characters of text. :func:`citevet.extract.pdf.extract_pages` starts this module
in a subprocess so that a malformed file can crash or stall PDFium, or the clean-up, without
taking the caller down. Run as a program, it first caps its own address space at
``--memory-limit`` bytes (on Linux) and its processor time at ``--cpu-limit`` seconds (on POSIX
systems), so a hostile file cannot exhaust the machine even if the caller stops waiting for it.

PDFium returns text in the order it is drawn. LaTeX draws a two-column page column by column,
which reads correctly, but some word processors draw it row by row, and PDFium then joins the
left and right halves of each row into one line. :func:`reading_regions` detects two columns
separated by a clear gutter so that each column can be read on its own, top to bottom. Some
producers draw even the lines of one column out of order; when the entry numbers of a reference
list on a two-column page run out of order, :func:`text_by_position` rebuilds the page's lines
from the boxes of its characters, each column top to bottom.

This module imports nothing from the rest of the package, so the process starts quickly.
"""

from __future__ import annotations

import argparse
import bisect
import itertools
import json
import math
import os
import platform
import re
import statistics
import sys
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MAX_PAGE_CHARS = 100_000
"""Text kept per page; a dense page of prose holds about 6,000 characters."""
MAX_TOTAL_CHARS = 5_000_000
"""Text kept for the whole document: 400 dense pages hold about 2.4 million characters."""
MEMORY_LIMIT = 1536 * 1024 * 1024
"""Address space the worker may use by default where the system enforces it (Linux)."""

_MIN_BOXES = 6
_MIN_GUTTER = 5.0
"""Narrowest gap, in points, taken for a gutter (LaTeX's two-column default is 10 pt)."""
_SEARCH_FROM, _SEARCH_TO = 0.3, 0.7
"""The part of the text's width searched for a gutter."""
_MAX_CROSSING_SHARE = 0.5
"""Largest share of the text height that may cross the gutter (titles, wide figures)."""
_MIN_SIDE_BY_SIDE_SHARE = 0.5
"""Smallest share of the shorter column that must sit beside the other one (the last page of a
list often ends with a short right column)."""
_BAND_JOIN = 5.0
"""Full-width bands closer than this, in points, are read as one: no line of text fits between."""
_MIN_ROWS_FOR_FURNITURE = 6
_MIN_FURNITURE_GAP = 12.0
"""Smallest gap, in points, between the column text and a running head or foot above or
below it; space after a heading is smaller."""


@dataclass(frozen=True, slots=True)
class Box:
    """A rectangle in PDF points, origin at the bottom left of the page."""

    left: float
    bottom: float
    right: float
    top: float

    @property
    def height(self) -> float:
        return self.top - self.bottom


def reading_regions(boxes: Sequence[Box], page: Box) -> list[Box] | None:
    """Areas of ``page`` to read one after another, or ``None`` if it reads as one column.

    ``boxes`` are the rectangles PDFium reports around runs of text. Two columns are assumed
    when a vertical gap of at least 5 pt near the middle of the text is crossed by little text
    and the shorter side holds its text mostly beside the other side's. Text that crosses the
    gap (a title, a full-width table) splits the page into horizontal bands: such a band is
    read across the whole width, and every other band left column first, then right column.
    Whatever lies above or below both columns (running heads, page numbers) is read first or
    last, as it would be on a one-column page.
    """
    boxes = [box for box in boxes if box.right - box.left >= 1 and box.height >= 1]
    if len(boxes) < _MIN_BOXES:
        return None
    gutter = _find_gutter(boxes)
    if gutter is None:
        return None
    start, end = gutter
    crossing: list[Box] = []
    left: list[Box] = []
    right: list[Box] = []
    for box in boxes:
        if box.left < end and box.right > start:
            crossing.append(box)
        elif box.right <= start:
            left.append(box)
        else:
            right.append(box)
    if not _looks_like_columns(boxes, crossing, left, right):
        return None
    wide = [(box.bottom, box.top) for box in crossing]
    body_bottom, body_top = _body_span(left + right)
    if page.bottom < body_bottom:
        wide.append((page.bottom, body_bottom))
    if body_top < page.top:
        wide.append((body_top, page.top))
    return _regions(_merge_spans(wide, join_within=_BAND_JOIN), (start + end) / 2, page)


def _find_gutter(boxes: Sequence[Box]) -> tuple[float, float] | None:
    """The widest run of least-covered positions in the middle of the text, if wide enough.

    Coverage at a position (a whole number of points) is the total height of the boxes over
    it, so full-width lines that cross the gutter raise every position equally and do not hide
    it. Coverage only changes where a box starts or ends, so it is summed edge by edge: the
    work grows with the number of boxes, not with the width of the page.
    """
    lowest = min(box.left for box in boxes)
    highest = max(box.right for box in boxes)
    width = highest - lowest
    if width < 100:
        return None
    origin = math.floor(lowest + _SEARCH_FROM * width)
    size = math.floor(lowest + _SEARCH_TO * width) - origin
    deltas: dict[int, float] = {}
    for box in boxes:
        first = max(0, math.floor(box.left) - origin)
        last = min(size, math.ceil(box.right) - origin)
        if first < last:
            deltas[first] = deltas.get(first, 0.0) + box.height
            deltas[last] = deltas.get(last, 0.0) - box.height
    # Stretches [start, end) of equal coverage, left to right, together covering [0, size).
    stretches: list[tuple[int, int, float]] = []
    running = 0.0
    start = 0
    for edge in sorted(position for position in deltas if position < size):
        if edge > start:
            stretches.append((start, edge, running))
        running += deltas[edge]
        start = edge
    stretches.append((start, size, running))
    least = min(value for _, _, value in stretches)
    best: tuple[int, int] | None = None
    run_start: int | None = None
    for begin, _, value in [*stretches, (size, size, math.inf)]:
        if value <= least + 0.5:
            if run_start is None:
                run_start = begin
        elif run_start is not None:
            if best is None or begin - run_start > best[1] - best[0]:
                best = (run_start, begin)
            run_start = None
    if best is None or best[1] - best[0] < _MIN_GUTTER:
        return None
    return float(origin + best[0]), float(origin + best[1])


def _looks_like_columns(
    boxes: Sequence[Box], crossing: Sequence[Box], left: Sequence[Box], right: Sequence[Box]
) -> bool:
    if len(left) < 3 or len(right) < 3:
        return False
    text_height = _covered(_merge_spans([(box.bottom, box.top) for box in boxes]))
    if text_height <= 0:
        return False
    crossing_height = _covered(_merge_spans([(box.bottom, box.top) for box in crossing]))
    left_spans = _merge_spans([(box.bottom, box.top) for box in left])
    right_spans = _merge_spans([(box.bottom, box.top) for box in right])
    shorter = min(_covered(left_spans), _covered(right_spans))
    side_by_side = _covered(_intersect(left_spans, right_spans))
    return (
        crossing_height <= _MAX_CROSSING_SHARE * text_height
        and side_by_side >= _MIN_SIDE_BY_SIDE_SHARE * shorter
    )


def _body_span(boxes: Sequence[Box]) -> tuple[float, float]:
    """Bottom and top of the column text, leaving out a running head or foot.

    A head or foot is a thin row of text (or two) set apart from the rest by a gap of at least
    12 pt and at least three times the usual gap between lines; a page number above the right
    column is one. Left in the columns, it would be read in the middle of the page.
    """
    rows = _merge_spans([(box.bottom, box.top) for box in boxes])
    if len(rows) < _MIN_ROWS_FOR_FURNITURE:
        return rows[0][0], rows[-1][1]
    gaps = [upper[0] - lower[1] for lower, upper in itertools.pairwise(rows)]
    wide_gap = max(_MIN_FURNITURE_GAP, 3 * statistics.median(gaps))
    thin = 2 * statistics.median(high - low for low, high in rows)
    first, last = 0, len(rows) - 1
    for _ in range(2):
        if (
            last - first >= 3
            and gaps[last - 1] >= wide_gap
            and rows[last][1] - rows[last][0] <= thin
        ):
            last -= 1
        if (
            last - first >= 3
            and gaps[first] >= wide_gap
            and rows[first][1] - rows[first][0] <= thin
        ):
            first += 1
    return rows[first][0], rows[last][1]


def _merge_spans(
    spans: Sequence[tuple[float, float]], *, join_within: float = 0.0
) -> list[tuple[float, float]]:
    """Union of vertical intervals, sorted bottom to top; intervals less than ``join_within``
    apart are joined too."""
    merged: list[tuple[float, float]] = []
    for low, high in sorted(spans):
        if merged and low <= merged[-1][1] + join_within:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged


def _intersect(
    first: Sequence[tuple[float, float]], second: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for low_a, high_a in first:
        for low_b, high_b in second:
            low, high = max(low_a, low_b), min(high_a, high_b)
            if low < high:
                out.append((low, high))
    return out


def _covered(spans: Sequence[tuple[float, float]]) -> float:
    return sum(high - low for low, high in spans)


def _regions(wide: Sequence[tuple[float, float]], middle: float, page: Box) -> list[Box]:
    """Reading order for a page whose full-width bands are ``wide``: top to bottom, and each
    band between them left column first."""
    regions: list[Box] = []
    above = page.top
    for low, high in sorted(wide, key=lambda span: -span[1]):
        if high < above:
            regions += _column_pair(page, middle, high, above)
        regions.append(Box(page.left, low, page.right, high))
        above = low
    if page.bottom < above:
        regions += _column_pair(page, middle, page.bottom, above)
    return regions


def _column_pair(page: Box, middle: float, bottom: float, top: float) -> list[Box]:
    return [Box(page.left, bottom, middle, top), Box(middle, bottom, page.right, top)]


# --- Columns drawn out of order ----------------------------------------------------------------

_MIN_DISORDER = 2
"""Entry numbers out of place on a two-column page before its lines are put in order by their
position on the page."""
# Numbers that open a line as the markers of a numbered reference list do: [12], (12), 12), 12.
_ENTRY_NUMBER_RES = (
    re.compile(r"\[(\d{1,3})\]"),
    re.compile(r"\((\d{1,3})\)(?=\s|$)"),
    re.compile(r"(\d{1,3})\)(?=\s|$)"),
    re.compile(r"(\d{1,3})\.(?=\s|$)"),
)


def entry_numbers(text: str) -> list[list[int]]:
    """The numbers that open the lines of ``text`` as reference markers do ("[12]", "(12)",
    "12)", "12."): one list for each kind of marker, in the order of the lines."""
    found: list[list[int]] = [[] for _ in _ENTRY_NUMBER_RES]
    for line in text.splitlines():
        stripped = line.strip()
        for numbers, pattern in zip(found, _ENTRY_NUMBER_RES, strict=True):
            match = pattern.match(stripped)
            if match:
                numbers.append(int(match.group(1)))
                break
    return found


def disorder(numbers: Sequence[int]) -> int:
    """How many of ``numbers`` must go for the rest to rise: 0 when they are in order.

    That is their count less the length of their longest rising subsequence, found in time
    proportional to ``n log n``.
    """
    tails: list[int] = []
    for number in numbers:
        position = bisect.bisect_left(tails, number)
        if position == len(tails):
            tails.append(number)
        else:
            tails[position] = number
    return len(numbers) - len(tails)


def _main_kind(numbers: Sequence[Sequence[int]]) -> int:
    """The kind of marker found most often (see :func:`entry_numbers`)."""
    return max(range(len(numbers)), key=lambda kind: len(numbers[kind]))


def numbers_out_of_order(text: str) -> bool:
    """Whether the entry numbers of ``text``, of the kind of marker it holds most of, run out of
    order in more than one place."""
    numbers = entry_numbers(text)
    return disorder(numbers[_main_kind(numbers)]) >= _MIN_DISORDER


def reads_in_better_order(reordered: str, text: str) -> bool:
    """Whether the entry numbers of ``reordered`` run in better order than those of ``text``,
    with none of them lost; numbers are compared for the kind of marker ``text`` holds most of."""
    before = entry_numbers(text)
    kind = _main_kind(before)
    after = entry_numbers(reordered)[kind]
    return len(after) >= len(before[kind]) and disorder(after) < disorder(before[kind])


@dataclass(frozen=True, slots=True)
class Glyph:
    """A character of a page as PDFium reads it."""

    char: str
    box: Box | None
    """Its box, or ``None`` when it has no extent (a space, or a line break PDFium added)."""
    baseline: float = 0.0
    """The height of its origin, which the characters of a line share."""
    upright: bool = True
    """Whether it is set upright; text set along a margin (an arXiv stamp) is not."""


_SAME_BASELINE = 0.3
"""Largest gap between two baselines on one line, as a share of the height of its text."""


@dataclass(slots=True)
class _Run:
    """Characters drawn one after another on one line of one region of a page."""

    region: int
    baseline: float
    chars: list[str]
    left: float
    bottom: float
    right: float
    top: float

    def add(self, char: str, box: Box) -> None:
        self.chars.append(char)
        self.left = min(self.left, box.left)
        self.bottom = min(self.bottom, box.bottom)
        self.right = max(self.right, box.right)
        self.top = max(self.top, box.top)

    @property
    def middle(self) -> float:
        return (self.bottom + self.top) / 2

    @property
    def height(self) -> float:
        return self.top - self.bottom


def text_by_position(glyphs: Sequence[Glyph], regions: Sequence[Box]) -> str:
    """The text of a page put together from its characters, region by region in the order of
    ``regions`` (see :func:`reading_regions`), each region's lines top to bottom and each line
    left to right, whatever order the characters were drawn in.

    ``glyphs`` are the page's characters in drawing order. Characters drawn one after another
    stay together, with the spaces PDFium put between them; such a run ends where the drawing
    moves to another baseline, jumps back along the line, or crosses into another region.
    Characters outside every region come after the regions, and characters not set upright come
    last, in drawing order.
    """
    runs: list[_Run] = []
    aside: list[str] = []
    current: _Run | None = None
    upright = True
    for glyph in glyphs:
        char, box = glyph.char, glyph.box
        if char in "\r\n":
            current = None
        elif box is None or char.isspace():
            if not upright:
                aside.append(char)
            elif current is not None:
                current.chars.append(char)
        elif not glyph.upright:
            aside.append(char)
            current, upright = None, False
        else:
            upright = True
            region = _region_of(box, regions)
            if current is not None and _continues(current, glyph, box, region):
                current.add(char, box)
            else:
                current = _Run(region, glyph.baseline, [char], *_edges(box))
                runs.append(current)
    by_region: list[list[_Run]] = [[] for _ in range(len(regions) + 1)]
    for run in runs:
        by_region[run.region].append(run)
    lines = [line for region_runs in by_region for line in _lines(region_runs)]
    if "".join(aside).strip():
        lines.append(" ".join("".join(aside).split()))
    return "\n".join(lines)


def _edges(box: Box) -> tuple[float, float, float, float]:
    """The left, bottom, right and top of ``box``."""
    return box.left, box.bottom, box.right, box.top


def _region_of(box: Box, regions: Sequence[Box]) -> int:
    """The index of the region holding the middle of ``box``, or ``len(regions)``."""
    x, y = (box.left + box.right) / 2, (box.bottom + box.top) / 2
    for index, region in enumerate(regions):
        if region.left <= x <= region.right and region.bottom <= y <= region.top:
            return index
    return len(regions)


def _continues(run: _Run, glyph: Glyph, box: Box, region: int) -> bool:
    """Whether a character drawn right after ``run`` carries it on: in the same region, on the
    same baseline, and not jumping back along the line."""
    height = max(run.height, box.top - box.bottom)
    same_line = abs(glyph.baseline - run.baseline) <= _SAME_BASELINE * height
    jumps_back = box.left < run.right - max(2.0, height)
    return region == run.region and same_line and not jumps_back


def _lines(runs: Sequence[_Run]) -> list[str]:
    """The lines of one region, top to bottom, each read left to right: runs on the same
    baseline make a line, and so does a raised or lowered run (an exponent, an index) with the
    run whose middle lies within its height, or within whose height its middle lies."""
    lines: list[list[_Run]] = []
    baseline = bottom = top = 0.0
    for run in sorted(runs, key=lambda run: (-run.baseline, run.left)):
        height = max(run.height, top - bottom)
        if lines and (
            abs(run.baseline - baseline) <= _SAME_BASELINE * height
            or bottom <= run.middle <= top
            or run.bottom <= (bottom + top) / 2 <= run.top
        ):
            lines[-1].append(run)
            bottom, top = min(bottom, run.bottom), max(top, run.top)
        else:
            lines.append([run])
            baseline, bottom, top = run.baseline, run.bottom, run.top
    return [_join(sorted(line, key=lambda run: run.left)) for line in lines]


def _join(runs: Sequence[_Run]) -> str:
    """The text of the runs of one line, left to right, with a space where a gap parts them."""
    height = max(run.top - run.bottom for run in runs)
    parts: list[str] = []
    previous: _Run | None = None
    for run in runs:
        if previous is not None and run.left - previous.right > 0.15 * height:
            parts.append(" ")
        parts.append("".join(run.chars))
        previous = run
    return "".join(parts).strip()


# --- Reading with PDFium -----------------------------------------------------------------------


def read_pages(path: str, max_pages: int, max_chars: int = MAX_TOTAL_CHARS) -> dict[str, Any]:
    """The JSON-ready result for the PDF at ``path`` (see the module docstring).

    Reading stops with ``{"error": "too_much_text", "limit": max_chars}`` as soon as the cleaned
    pages hold more than ``max_chars`` characters.
    """
    import pypdfium2 as pdfium  # type: ignore[import-untyped, unused-ignore]

    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as exc:
        codes = {
            pdfium.raw.FPDF_ERR_PASSWORD: "encrypted",
            pdfium.raw.FPDF_ERR_SECURITY: "security",
        }
        return {"error": codes.get(exc.err_code, "unreadable")}
    except OSError:
        return {"error": "unreadable"}
    try:
        count = len(document)
        if count > max_pages:
            return {"error": "too_many_pages", "count": count}
        pages: list[str] = []
        failed: list[int] = []
        reordered: list[int] = []
        total = 0
        for index in range(count):
            try:
                raw, by_position = _page_text(document, index)
            except pdfium.PdfiumError:
                raw, by_position = "", False
                failed.append(index + 1)
            if by_position:
                reordered.append(index + 1)
            page = clean_text(raw[:MAX_PAGE_CHARS])
            total += len(page)
            if total > max_chars:
                return {"error": "too_much_text", "limit": max_chars}
            pages.append(page)
        return {"pages": pages, "failed": failed, "reordered": reordered}
    finally:
        document.close()


def _page_text(document: Any, index: int) -> tuple[str, bool]:
    """The text of a page, and whether its lines were put in order by their position.

    A two-column page is read region by region (see :func:`reading_regions`). When the entry
    numbers of a reference list then still run out of order, the regions' lines were drawn out
    of order too, and the page is read again from its characters' boxes (see
    :func:`text_by_position`), which is kept if its numbers run in better order. A page in one
    column is read as PDFium gives it.
    """
    page = document[index]
    try:
        textpage = page.get_textpage()
        try:
            regions = None
            if page.get_rotation() == 0:
                left, bottom, right, top = page.get_bbox()
                boxes = [Box(*textpage.get_rect(i)) for i in range(textpage.count_rects())]
                regions = reading_regions(boxes, Box(left, bottom, right, top))
            if not regions:
                return str(textpage.get_text_bounded()), False
            parts = [
                textpage.get_text_bounded(region.left, region.bottom, region.right, region.top)
                for region in regions
            ]
            text = "\r\n".join(part for part in parts if part)
            if numbers_out_of_order(text):
                by_position = text_by_position(_characters(textpage), regions)
                if reads_in_better_order(by_position, text):
                    return by_position, True
            return text, False
        finally:
            textpage.close()
    finally:
        page.close()


_UPRIGHT_ANGLE = 0.1
"""Largest angle, in radians, of a character still taken to be set upright."""


def _characters(textpage: Any) -> list[Glyph]:
    """The characters of a page in drawing order (see :class:`Glyph`)."""
    import ctypes

    import pypdfium2 as pdfium  # type: ignore[import-untyped, unused-ignore]

    x, y = ctypes.c_double(), ctypes.c_double()
    glyphs: list[Glyph] = []
    for index in range(textpage.count_chars()):
        code = pdfium.raw.FPDFText_GetUnicode(textpage, index)
        if not 0 < code < 0x110000:
            continue
        left, bottom, right, top = textpage.get_charbox(index)
        if right <= left or top <= bottom:
            glyphs.append(Glyph(chr(code), None))
            continue
        pdfium.raw.FPDFText_GetCharOrigin(textpage, index, ctypes.byref(x), ctypes.byref(y))
        angle = pdfium.raw.FPDFText_GetCharAngle(textpage, index)
        upright = angle >= 0 and abs(math.remainder(angle, math.tau)) <= _UPRIGHT_ANGLE
        glyphs.append(Glyph(chr(code), Box(left, bottom, right, top), y.value, upright))
    return glyphs


def limit_memory(limit: int = MEMORY_LIMIT) -> None:
    """Cap the address space of this process at ``limit`` bytes, on Linux.

    An allocation past the cap fails, which ends this process rather than exhausting the
    machine's memory. Other systems do not enforce the cap; there the caller's timeout is the
    only bound.
    """
    if platform.system() != "Linux":
        return
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))


def limit_cpu(seconds: int) -> None:
    """Cap the processor time of this process at ``seconds``, on POSIX systems.

    Past the cap the system sends SIGXCPU, which ends the process, and SIGKILL one second later
    should the first signal be ignored. The cap holds even when nobody waits for the process any
    more, as when its caller was killed. Other systems have no such limit.
    """
    if os.name != "posix":
        return
    import resource

    soft, hard = max(1, seconds), max(1, seconds) + 1
    _, current = resource.getrlimit(resource.RLIMIT_CPU)
    if current != resource.RLIM_INFINITY:
        soft, hard = min(soft, current), min(hard, current)
    resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))


def main(argv: Sequence[str] | None = None, *, limit: bool = False) -> int:
    """Print the JSON result for the PDF named in ``argv``; with ``limit``, first cap this
    process's memory and processor time (see :func:`limit_memory` and :func:`limit_cpu`)."""
    parser = argparse.ArgumentParser(
        prog="python -m citevet.extract.pdf_worker",
        description="Print the cleaned text of each page of a PDF as JSON.",
    )
    parser.add_argument("--max-pages", type=int, default=400)
    parser.add_argument("--max-chars", type=int, default=MAX_TOTAL_CHARS)
    parser.add_argument("--memory-limit", type=int, default=MEMORY_LIMIT)
    parser.add_argument("--cpu-limit", type=int, default=None)
    parser.add_argument("path")
    args = parser.parse_args(argv)
    if limit:
        limit_memory(args.memory_limit)
        if args.cpu_limit is not None:
            limit_cpu(args.cpu_limit)
    try:
        result = read_pages(args.path, args.max_pages, args.max_chars)
    except MemoryError:
        result = {"error": "memory"}
    # ASCII-only JSON survives any stdout encoding the platform picks.
    sys.stdout.write(json.dumps(result, ensure_ascii=True) + "\n")
    sys.stdout.flush()
    return 0


# --- Cleaning extracted text ---------------------------------------------------------------------

_HYPHEN_MARK = "\x02"
_LONGEST_WORD = 256
"""Characters before a hyphen mark looked at to decide whether the hyphen belongs to the word."""
_WORD_RE = re.compile(r"\S*")
_LINK_RE = re.compile(r"https?://|www\.|doi:|doi\.org|/", re.IGNORECASE)
# Accents printed on their own beside the letter they belong to, as TeX's Type 1 fonts produce
# them ("G¨uver", "Tackstr ¨ om", "Dom`enech"): diaeresis, acute and U+02C6-U+02DD
# (circumflex, caron, breve, ring, tilde...) anywhere, the letters around them joined again;
# grave, macron and cedilla only between two letters with no space.
_ACCENTS = "¨´ˆ-˝"
_IN_WORD_ACCENTS = "`¯¸"
_ACCENT_IN_WORD_RE = re.compile(
    rf"([^\W\d_]) ?[{_ACCENTS}] ?([^\W\d_])"
    rf"|([^\W\d_])[{_IN_WORD_ACCENTS}]([^\W\d_])"
)
_DETACHED_ACCENTS_RE = re.compile(f"[{_ACCENTS}]")
_DOTLESS_I = "ı"
_CONTROL_RE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff￾￿]")
_SPACES_RE = re.compile(r"[^\S\n]+")


def clean_text(text: str) -> str:
    """Text from PDFium made ready for matching.

    Line breaks become ``\\n``; PDFium's U+0002 (a line-end hyphen it removed while joining two
    lines) is dropped inside a word ("Trans|formers") but put back as a hyphen before a capital
    or digit or within a hyphenated compound ("COVID-19", "state-of-the-art"); detached accents
    are dropped; NFKC folds ligatures and other compatibility characters; control characters go;
    runs of spaces shrink to one and lines are trimmed. The time taken grows in proportion to
    the length of the text, however long its words.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _restore_hyphens(text)
    text = _ACCENT_IN_WORD_RE.sub(_join_accented, text)
    text = _DETACHED_ACCENTS_RE.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_RE.sub("", text)
    return "\n".join(_SPACES_RE.sub(" ", line).strip() for line in text.split("\n"))


def _join_accented(match: re.Match[str]) -> str:
    """The letters on either side of a detached accent, joined. TeX sets an accented i on a
    dotless i, which becomes a plain i again."""
    letters = [letter for letter in match.groups() if letter]
    return "".join("i" if letter == _DOTLESS_I else letter for letter in letters)


def _restore_hyphens(text: str) -> str:
    """``text`` with each hyphen mark dropped, or replaced by a hyphen.

    Each mark is found with :meth:`str.find`; the decision looks at the word before it (back
    to a space or the previous mark, and at most :data:`_LONGEST_WORD` characters) and the
    character after it. Every character is looked at a bounded number of times.
    """
    if _HYPHEN_MARK not in text:
        return text
    parts: list[str] = []
    done = 0
    mark = text.find(_HYPHEN_MARK)
    while mark >= 0:
        window = text[max(done, mark - _LONGEST_WORD) : mark]
        word = _WORD_RE.match(window[::-1])
        before = window[len(window) - word.end() :] if word else ""
        parts.append(text[done:mark])
        if not _inside_word(before, text[mark + 1 : mark + 2]):
            parts.append("-")
        done = mark + 1
        mark = text.find(_HYPHEN_MARK, done)
    parts.append(text[done:])
    return "".join(parts)


def _inside_word(before: str, after: str) -> bool:
    """Whether a hyphen between ``before`` (the word so far) and ``after`` (the character that
    follows) only split a word across lines, rather than belonging to it."""
    return (
        after.islower()
        and before[-1:].isalpha()
        and "-" not in before
        and not _LINK_RE.search(before)
    )


if __name__ == "__main__":
    raise SystemExit(main(limit=True))
