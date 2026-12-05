"""Measure how well CiteVet reads the reference lists of real papers' PDFs.

Usage::

    uv run python -m bench.build_pdf [--offline] [--version V]

The papers are those of ``bench/papers.toml``, whose cited BibTeX entries make up the ``real``
dataset. Each paper's PDF, at its pinned version, is downloaded once from
``https://arxiv.org/pdf/<id>v<version>`` (arXiv's robots file allows it) into
``bench/.cache/pdf/``, which is never committed. Requests go through
:class:`bench.build_real.ArxivClient`: ``User-Agent: citevet-bench``, at least 20 s between
any two requests to arXiv (in this run or another), and waits of at least a minute after a 429
or 503 answer before trying again. ``--offline`` reads cached PDFs only.

Each PDF is read with :func:`citevet.extract.pdf.references_from_pdf`, as ``citevet check
paper.pdf`` reads it, and compared with the paper's cited entries in
``bench/data/real/<id>.jsonl``, read with :func:`citevet.extract.bib.parse_bib` and listed in
the order the compiled paper prints them (the ``.bbl`` key order recorded in
``manifest.json``). Titles are compared after :func:`citevet.match.normalize.normalize_title`
(entries after :func:`~citevet.match.normalize.normalize_text`), and a title is *in* a text when
``rapidfuzz.fuzz.partial_ratio`` of the two is at least 90; a text shorter than the title must
match it whole (``fuzz.ratio``), since a fragment cannot hold the whole title.

To tell merged and split entries apart, each reference is located in the extracted entries
that hold it: by its title, or, when the PDF does not print the title (physics and astronomy
styles leave article titles out), by its first author's family name and its year, or its link.
A largest one-to-one pairing of references with entries holding them is taken (so two works
with the same title, or a short title inside a longer one, do not look like a merge); a
reference left over goes with the entry that holds it best, which then holds several. Neither
step depends on the order of the entries, which two-column lists can scramble.

See :data:`DEFINITIONS` for what is counted. The results go to
``bench/results/<version>/pdf_extraction.json``; ``python -m bench.tables`` makes a table of them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from bench.build_real import (
    ARXIV_CACHE,
    MANIFEST,
    PAPERS,
    REAL_DIR,
    ArxivClient,
    ArxivError,
    Paper,
    RateLimited,
    file_stem,
    load_papers,
)
from bench.build_real import write_atomic as write_bytes
from bench.common import CACHE, DATA, RESULTS, Split, read_items
from bench.metrics import Rate
from bench.run import BenchError, setup_logging, version_tag, write_atomic
from citevet import __version__
from citevet.errors import InputError
from citevet.extract.bib import parse_bib
from citevet.extract.pdf import extract_pages, references_from_pdf
from citevet.extract.sections import find_references
from citevet.match.normalize import normalize_text, normalize_title
from citevet.models import Reference

__all__ = [
    "DEFINITIONS",
    "PDF_CACHE",
    "PDF_EXTRACTION",
    "THRESHOLD",
    "Expected",
    "PaperResult",
    "PdfExtraction",
    "Totals",
    "build",
    "contains",
    "expected_entries",
    "fetch_pdf",
    "holders",
    "main",
    "measure_paper",
    "pair_up",
    "pdf_url",
    "read_extraction",
    "signature_in",
    "totals",
]

logger = logging.getLogger(__name__)

PDF_CACHE = CACHE / "pdf"
"""Downloaded PDFs. Never committed."""
PDF_URL = "https://arxiv.org/pdf/{id}v{version}"
PDF_EXTRACTION = "pdf_extraction.json"
THRESHOLD = 90.0
"""Least ``partial_ratio`` (0-100) for a title to count as present in a text."""
SNIPPET_CHARS = 100
"""Characters kept of an extracted entry shown for review."""
_PDF_HEADER = b"%PDF-"
_HEADER_BYTES = 1024

DEFINITIONS: dict[str, str] = {
    "expected": "the paper's cited entries (bench/data/real/<id>.jsonl), in the order its "
    "compiled bibliography prints them (the .bbl key order in manifest.json)",
    "titled": "expected entries with a title (read by citevet.extract.bib.parse_bib)",
    "extracted": "entries citevet.extract.pdf.references_from_pdf returns",
    "found": "titled entries whose normalised title has partial_ratio >= 90 with the normalised "
    "text of some extracted entry; an entry shorter than the title must match it whole (ratio)",
    "title_recall": "found / titled, with a 95% Wilson interval",
    "printed": "titled entries whose title is in the text of the PDF's pages from the first page "
    "of the reference list on, by the same test; the others are either left out by the "
    "bibliography style (physics and astronomy styles print no article titles) or unreadable in "
    "the PDF's text",
    "printed_recall": "found / printed: recall over the titles the PDF's text shows",
    "located": "expected entries held by some extracted entry: by the title when the title is "
    "printed, otherwise by the first author's family name and the year (both as whole words), "
    "or the entry's link",
    "pairing": "a largest one-to-one pairing of located references with extracted entries "
    "holding them, independent of order; a located reference left over is put with the entry "
    "holding it best (highest score, then the longest entry)",
    "merged": "extracted entries holding two or more expected entries after the pairing: one "
    "entry for several references",
    "unmatched": "extracted entries holding no expected entry: part of an entry split in two, "
    "text that follows the list, an entry that cannot be located, or a reference the "
    "bibliography does not list",
    "warnings": "the warnings references_from_pdf returned",
}


# --- Ground truth ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Expected:
    """One cited entry of a paper, as its BibTeX gives it."""

    key: str
    title: str | None
    """The title as text, or ``None`` for an entry without one."""
    family: str | None = None
    """The first author's family name."""
    year: int | None = None
    url: str | None = None


def expected_entries(paper: Paper, data_dir: Path = DATA) -> list[Expected]:
    """The cited entries of ``paper`` in print order: the ``.bbl`` order when the manifest has
    it, else the order of first citation."""
    path = data_dir / REAL_DIR / f"{file_stem(paper.id)}.jsonl"
    if not path.is_file():
        raise BenchError(f"{path} does not exist; run python -m bench.build_real first")
    entries: list[tuple[int, Expected]] = []
    for item in read_items(path):
        parsed = parse_bib(item.bibtex or "")
        if len(parsed.references) != 1:
            raise BenchError(f"item {item.id}: expected one BibTeX entry")
        reference = parsed.references[0]
        key = str(item.meta.get("key") or reference.key or item.id)
        cite_order = item.meta.get("cite_order")
        position = cite_order if isinstance(cite_order, int) else len(entries)
        family = reference.authors[0].family if reference.authors else None
        expected = Expected(
            key, reference.title or None, family or None, reference.year, reference.url
        )
        entries.append((position, expected))
    order = _bbl_order(paper, data_dir)
    if order:
        rank = {key: index for index, key in enumerate(order)}
        entries.sort(key=lambda pair: (rank.get(pair[1].key, len(rank)), pair[0]))
    else:
        entries.sort(key=lambda pair: pair[0])
    return [entry for _, entry in entries]


def _bbl_order(paper: Paper, data_dir: Path) -> list[str]:
    path = data_dir / REAL_DIR / MANIFEST
    if not path.is_file():
        return []
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for record in manifest.get("papers", []):
        if isinstance(record, Mapping) and record.get("id") == paper.id:
            order = record.get("bbl_order")
            if isinstance(order, list):
                return [str(key) for key in order]
    return []


# --- Downloads -------------------------------------------------------------------------------


def pdf_url(paper: Paper) -> str:
    return PDF_URL.format(id=paper.id, version=paper.version)


def fetch_pdf(paper: Paper, client: ArxivClient, cache_dir: Path = PDF_CACHE) -> Path:
    """The cached PDF of ``paper``'s pinned version, downloaded first if needed.

    Raises :class:`~bench.build_real.ArxivError` when it is not cached and cannot be
    downloaded, or when arXiv sends something other than a PDF (which is not cached).
    """
    path = cache_dir / f"{file_stem(paper.id)}v{paper.version}.pdf"
    if path.is_file():
        return path
    if client.offline:
        raise ArxivError(f"the PDF of {paper.id}v{paper.version} is not in the cache")
    data = client.fetch(pdf_url(paper))
    if _PDF_HEADER not in data[:_HEADER_BYTES]:
        raise ArxivError(f"arXiv did not send a PDF for {paper.id}v{paper.version}")
    write_bytes(path, data)
    return path


# --- Matching titles to entries --------------------------------------------------------------


def contains(title: str, text: str) -> float:
    """How well the normalised ``title`` occurs in the normalised ``text`` (0-100); 0 below
    :data:`THRESHOLD`. A text shorter than the title is compared with it whole."""
    if not title or not text:
        return 0.0
    if len(text) < len(title):
        return fuzz.ratio(title, text, score_cutoff=THRESHOLD)
    return fuzz.partial_ratio(title, text, score_cutoff=THRESHOLD)


def signature_in(entry: Expected, text: str) -> bool:
    """Whether the normalised ``text`` holds the first author's family name and the year of
    ``entry`` as whole words, or its link."""
    padded = f" {text} "
    if entry.url:
        link = normalize_text(entry.url)
        if link and f" {link} " in padded:
            return True
    if not entry.family or entry.year is None:
        return False
    family = normalize_text(entry.family)
    return bool(family) and f" {family} " in padded and f" {entry.year} " in padded


def pair_up(scores: Sequence[Sequence[float]]) -> list[int | None]:
    """A largest one-to-one pairing of references with entries, from ``scores[ref][entry]``
    (above zero when the entry holds the reference): the entry of each reference, or ``None``.

    Each reference first takes its best-scoring free entry, in print order, so that ties keep
    references and entries in the same order; augmenting paths (Kuhn's algorithm) then pair
    the references left over wherever that is possible.
    """
    count = len(scores[0]) if scores else 0
    choices = [_by_score(row) for row in scores]
    owner: list[int | None] = [None] * count

    def assign(ref: int, seen: set[int]) -> bool:
        for entry in choices[ref]:
            if entry in seen:
                continue
            seen.add(entry)
            holder = owner[entry]
            if holder is None or assign(holder, seen):
                owner[entry] = ref
                return True
        return False

    waiting: list[int] = []
    for ref, entries in enumerate(choices):
        free = next((entry for entry in entries if owner[entry] is None), None)
        if free is None:
            waiting.append(ref)
        else:
            owner[free] = ref
    for ref in waiting:
        assign(ref, set())
    pairing: list[int | None] = [None] * len(scores)
    for entry, paired in enumerate(owner):
        if paired is not None:
            pairing[paired] = entry
    return pairing


def holders(scores: Sequence[Sequence[float]], lengths: Sequence[int]) -> dict[int, list[int]]:
    """The references each entry holds, by entry: its paired reference, and the references
    left over by :func:`pair_up` that it holds best (highest score, then the longest entry,
    which is where several references run together)."""
    pairing = pair_up(scores)
    held: dict[int, list[int]] = {}
    for ref, row in enumerate(scores):
        entry = pairing[ref]
        if entry is None:
            entry = _best_holder(row, lengths)
        if entry is not None:
            held.setdefault(entry, []).append(ref)
    return {entry: sorted(refs) for entry, refs in sorted(held.items())}


def _best_holder(row: Sequence[float], lengths: Sequence[int]) -> int | None:
    candidates = [j for j, score in enumerate(row) if score > 0]
    if not candidates:
        return None
    return max(candidates, key=lambda j: (row[j], lengths[j], -j))


def _by_score(row: Sequence[float]) -> list[int]:
    """The entries holding a reference, best score first, then in order."""
    return sorted((j for j, score in enumerate(row) if score > 0), key=lambda j: (-row[j], j))


# --- Results ---------------------------------------------------------------------------------


class Missing(BaseModel):
    """A titled entry whose title no extracted entry holds."""

    model_config = ConfigDict(extra="forbid")

    key: str
    title: str
    printed: bool


class MergedEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry: int
    """1-based position among the extracted entries."""
    page: int | None = None
    keys: list[str]
    """The expected entries it holds, in print order."""


class Unmatched(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry: int
    page: int | None = None
    chars: int
    start: str
    """The first characters of the entry, for review."""


class PaperResult(BaseModel):
    """How one paper's reference list was read."""

    model_config = ConfigDict(extra="forbid")

    id: str
    version: int
    category: str
    split: Split
    pdf_sha256: str | None = None
    pages: int | None = None
    list_page: int | None = None
    """The page on which the reference list starts, as CiteVet found it."""
    style: str | None = None
    """``numbered`` or ``author_year``, as CiteVet read the list."""
    expected: int = 0
    titled: int = 0
    printed: int = 0
    extracted: int = 0
    found: int = 0
    title_recall: Rate
    printed_recall: Rate
    located: int = 0
    merged: int = 0
    merged_references: int = 0
    """Expected entries held by merged entries."""
    unmatched: int = 0
    warnings: list[str] = Field(default_factory=list)
    seconds: float = 0.0
    """Time ``references_from_pdf`` took."""
    error: str | None = None
    """Why the PDF could not be downloaded or read, if so."""
    missing: list[Missing] = Field(default_factory=list)
    merged_entries: list[MergedEntry] = Field(default_factory=list)
    unmatched_entries: list[Unmatched] = Field(default_factory=list)


class Totals(BaseModel):
    """Sums over several papers."""

    model_config = ConfigDict(extra="forbid")

    papers: int = 0
    failed: int = 0
    """Papers whose PDF could not be downloaded or read."""
    expected: int = 0
    titled: int = 0
    printed: int = 0
    extracted: int = 0
    found: int = 0
    title_recall: Rate
    printed_recall: Rate
    located: int = 0
    merged: int = 0
    merged_references: int = 0
    unmatched: int = 0
    warnings: int = 0


class PdfExtraction(BaseModel):
    """Everything ``pdf_extraction.json`` holds."""

    model_config = ConfigDict(extra="forbid")

    version: str
    """The CiteVet version that read the PDFs."""
    threshold: float = THRESHOLD
    definitions: dict[str, str] = Field(default_factory=lambda: dict(DEFINITIONS))
    requests: int = 0
    """Requests the run that wrote this file sent to arXiv; earlier downloads are cached."""
    overall: Totals
    by_style: dict[str, Totals] = Field(default_factory=dict)
    papers: list[PaperResult] = Field(default_factory=list)


def totals(results: Sequence[PaperResult]) -> Totals:
    """The sums of ``results``, with recall recomputed from them."""
    found = sum(result.found for result in results)
    titled = sum(result.titled for result in results)
    printed = sum(result.printed for result in results)
    return Totals(
        papers=len(results),
        failed=sum(1 for result in results if result.error is not None),
        expected=sum(result.expected for result in results),
        titled=titled,
        printed=printed,
        extracted=sum(result.extracted for result in results),
        found=found,
        title_recall=Rate.of(found, titled),
        printed_recall=Rate.of(found, printed),
        located=sum(result.located for result in results),
        merged=sum(result.merged for result in results),
        merged_references=sum(result.merged_references for result in results),
        unmatched=sum(result.unmatched for result in results),
        warnings=sum(len(result.warnings) for result in results),
    )


# --- Measuring one paper ---------------------------------------------------------------------


def measure_paper(paper: Paper, pdf: Path, expected: Sequence[Expected]) -> PaperResult:
    """Read the reference list of ``pdf`` and compare it with ``expected``."""
    titled = [entry for entry in expected if entry.title]
    base = _unread(paper, expected).model_copy(
        update={"pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest()}
    )
    started = time.perf_counter()
    try:
        references, warnings = references_from_pdf(pdf)
        seconds = time.perf_counter() - started
        pages = extract_pages(pdf)
    except InputError as exc:
        return base.model_copy(update={"error": str(exc)})
    section = find_references(pages)
    first_page = section.first_page if section is not None else 1
    reference_text = normalize_text(" ".join(pages[first_page - 1 :]))
    texts = [normalize_text(reference.raw) for reference in references]
    titles = {entry.key: normalize_title(entry.title or "") for entry in titled}
    scores: list[list[float]] = []
    found: dict[str, bool] = {}
    printed: dict[str, bool] = {}
    for entry in expected:
        title = titles.get(entry.key, "")
        row = [contains(title, text) for text in texts] if title else [0.0] * len(texts)
        if title:
            found[entry.key] = any(score > 0 for score in row)
            printed[entry.key] = found[entry.key] or contains(title, reference_text) > 0
        if not printed.get(entry.key, False):
            row = [100.0 if signature_in(entry, text) else 0.0 for text in texts]
        scores.append(row)
    held = holders(scores, [len(text) for text in texts])
    merged = [
        MergedEntry(
            entry=position + 1,
            page=_page(references[position]),
            keys=[expected[ref].key for ref in refs],
        )
        for position, refs in held.items()
        if len(refs) > 1
    ]
    unmatched = [
        Unmatched(
            entry=position + 1,
            page=_page(reference),
            chars=len(reference.raw),
            start=reference.raw[:SNIPPET_CHARS],
        )
        for position, reference in enumerate(references)
        if position not in held
    ]
    found_count = sum(found.values())
    printed_count = sum(printed.values())
    return base.model_copy(
        update={
            "pages": len(pages),
            "list_page": section.first_page if section is not None else None,
            "style": section.style if section is not None else None,
            "printed": printed_count,
            "extracted": len(references),
            "found": found_count,
            "title_recall": Rate.of(found_count, len(titled)),
            "printed_recall": Rate.of(found_count, printed_count),
            "located": sum(len(refs) for refs in held.values()),
            "merged": len(merged),
            "merged_references": sum(len(entry.keys) for entry in merged),
            "unmatched": len(unmatched),
            "warnings": warnings,
            "seconds": round(seconds, 3),
            "missing": [
                Missing(key=entry.key, title=entry.title or "", printed=printed[entry.key])
                for entry in titled
                if not found[entry.key]
            ],
            "merged_entries": merged,
            "unmatched_entries": unmatched,
        }
    )


def _page(reference: Reference) -> int | None:
    return reference.location.page if reference.location else None


# --- The whole run ---------------------------------------------------------------------------


def build(
    papers: Sequence[Paper],
    client: ArxivClient,
    *,
    version: str = __version__,
    data_dir: Path = DATA,
    cache_dir: Path = PDF_CACHE,
) -> PdfExtraction:
    """Download (or read from the cache) and measure every paper.

    A paper whose PDF cannot be had or read is kept with its error. Raises
    :class:`~bench.build_real.RateLimited` when arXiv keeps refusing requests.
    """
    results: list[PaperResult] = []
    requests_before = client.requests
    for paper in papers:
        expected = expected_entries(paper, data_dir)
        try:
            pdf = fetch_pdf(paper, client, cache_dir)
        except RateLimited:
            raise
        except ArxivError as exc:
            logger.warning("%s: %s", paper.id, exc)
            results.append(_unread(paper, expected, str(exc)))
            continue
        result = measure_paper(paper, pdf, expected)
        _log(result)
        results.append(result)
    styles = sorted({result.style for result in results if result.style})
    return PdfExtraction(
        version=version,
        requests=client.requests - requests_before,
        overall=totals(results),
        by_style={
            style: totals([result for result in results if result.style == style])
            for style in styles
        },
        papers=results,
    )


def _unread(paper: Paper, expected: Sequence[Expected], error: str | None = None) -> PaperResult:
    """The result of a paper before its PDF is read: the expected counts only."""
    titled = sum(1 for entry in expected if entry.title)
    return PaperResult(
        id=paper.id,
        version=paper.version,
        category=paper.category,
        split=paper.split,
        expected=len(expected),
        titled=titled,
        title_recall=Rate.of(0, titled),
        printed_recall=Rate.of(0, 0),
        error=error,
    )


def _log(result: PaperResult) -> None:
    if result.error is not None:
        logger.warning("%s: %s", result.id, result.error)
        return
    logger.info(
        "%s: %d expected, %d extracted (%s), titles found %d of %d (%d printed), "
        "%d located, %d merged entries (%d references), %d unmatched, %d warning(s)",
        result.id,
        result.expected,
        result.extracted,
        result.style or "no list",
        result.found,
        result.titled,
        result.printed,
        result.located,
        result.merged,
        result.merged_references,
        result.unmatched,
        len(result.warnings),
    )


def write_extraction(extraction: PdfExtraction, results_root: Path = RESULTS) -> Path:
    path = results_root / extraction.version / PDF_EXTRACTION
    write_atomic(path, extraction.model_dump_json(indent=2) + "\n")
    return path


def read_extraction(version: str, results_root: Path = RESULTS) -> PdfExtraction | None:
    """The stored PDF results of ``version``, or ``None`` when there are none."""
    path = results_root / version / PDF_EXTRACTION
    if not path.is_file():
        return None
    try:
        return PdfExtraction.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise BenchError(f"{path} cannot be read: {exc}") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.build_pdf",
        description="Measure reference extraction on the PDFs of the real dataset's papers.",
    )
    parser.add_argument("--offline", action="store_true", help="use cached PDFs only")
    parser.add_argument("--version", type=version_tag, default=__version__)
    args = parser.parse_args(argv)
    setup_logging()
    try:
        papers = load_papers(PAPERS)
        with ArxivClient(ARXIV_CACHE, offline=args.offline) as client:
            extraction = build(papers, client, version=args.version)
    except (BenchError, ArxivError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    path = write_extraction(extraction)
    overall = extraction.overall
    logger.info(
        "titles found %d/%d (%s), %d merged, %d unmatched; %d request(s) to arXiv; wrote %s",
        overall.found,
        overall.titled,
        _percent(overall.title_recall),
        overall.merged,
        overall.unmatched,
        extraction.requests,
        path,
    )
    return 0


def _percent(rate: Rate) -> str:
    return "—" if rate.rate is None else f"{rate.rate * 100:.1f}%"


if __name__ == "__main__":
    raise SystemExit(main())
