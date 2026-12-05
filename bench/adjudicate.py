"""The adjudication sheet: every real item CiteVet flagged, for a person to judge.

Usage::

    uv run python -m bench.adjudicate [--version V]

Writes ``bench/data/adjudications.csv`` with one row per item labelled ``real`` that any config
of version V flagged (verdict ``not_found`` or ``mismatch``): what was cited, what CiteVet
matched, its summary, and a link to start checking from. A person fills in ``decision`` and
``note``:

- ``citation_error``: the reference really is wrong; the metrics count it as a problem;
- ``tool_error``: the reference is right and CiteVet raised a false alarm;
- ``unclear``: it cannot be settled; the metrics leave it out.

Running the helper again refreshes the descriptive columns and keeps every decision and note
(and the evidence link of a decided row),
and any column added by hand. Rows of items no longer flagged are kept only when they hold a
decision or a note.
"""

from __future__ import annotations

import argparse
import csv
import io
import logging
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from urllib.parse import quote, quote_plus

from bench.common import DATA, RESULTS, Item
from bench.run import (
    CONFIGS,
    BenchError,
    MatchedRecord,
    ResultLine,
    dataset_files,
    load_dataset,
    read_results,
    result_files,
    setup_logging,
    version_tag,
    write_atomic,
)
from citevet import __version__
from citevet.extract.bib import parse_bib
from citevet.ids import find_doi
from citevet.text import collapse_ws, truncate

__all__ = [
    "ADJUDICATIONS",
    "CITATION_ERROR",
    "COLUMNS",
    "DECISIONS",
    "TOOL_ERROR",
    "UNCLEAR",
    "build_rows",
    "main",
    "read_decisions",
    "read_rows",
    "write_rows",
]

logger = logging.getLogger(__name__)

ADJUDICATIONS = DATA / "adjudications.csv"
CITATION_ERROR = "citation_error"
TOOL_ERROR = "tool_error"
UNCLEAR = "unclear"
DECISIONS = (CITATION_ERROR, TOOL_ERROR, UNCLEAR)
COLUMNS = (
    "id",
    "dataset",
    "split",
    "verdict",
    "flagged_in",
    "summary",
    "cited_title",
    "cited_authors",
    "cited_year",
    "cited_venue",
    "cited_doi",
    "cited_raw",
    "matched",
    "evidence_url",
    "decision",
    "note",
)
_KEPT = ("decision", "note")
"""Columns a person fills in; never overwritten."""
_SEARCH_URL = "https://scholar.google.com/scholar?q="
_QUERY_CHARS = 200


def read_rows(path: Path = ADJUDICATIONS) -> tuple[list[dict[str, str]], list[str]]:
    """The rows of the sheet, and the names of columns added by hand (in file order)."""
    if not path.is_file():
        return [], []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        names = list(reader.fieldnames or [])
        missing = [column for column in ("id", *_KEPT) if column not in names]
        if missing:
            raise BenchError(f"{path.name} lacks the column(s) {', '.join(missing)}")
        rows = [{name: (row.get(name) or "") for name in names} for row in reader]
    extras = [name for name in names if name not in COLUMNS]
    return rows, extras


def read_decisions(path: Path = ADJUDICATIONS) -> dict[str, str]:
    """Every decision filled in, by item id. Unknown decisions are reported and ignored."""
    rows, _ = read_rows(path)
    decisions: dict[str, str] = {}
    for row in rows:
        decision = row.get("decision", "").strip().lower()
        if not decision:
            continue
        if decision not in DECISIONS:
            logger.warning(
                "%s: decision %r for %s is not one of %s; ignored",
                path.name,
                decision,
                row.get("id"),
                ", ".join(DECISIONS),
            )
            continue
        decisions[row["id"].strip()] = decision
    return decisions


def flagged_real(records: Iterable[ResultLine]) -> dict[str, list[ResultLine]]:
    """Flagged real items by id, each with its flagged results, ``full`` config first."""
    order = list(CONFIGS)
    groups: dict[str, list[ResultLine]] = defaultdict(list)
    for record in records:
        if record.label == "real" and record.flagged:
            groups[record.id].append(record)
    for group in groups.values():
        group.sort(
            key=lambda r: (order.index(r.config) if r.config in order else len(order), r.config)
        )
    return dict(groups)


def cited_fields(item: Item | None) -> dict[str, str]:
    """What the item cites, in the sheet's ``cited_*`` columns."""
    if item is None:
        return {}
    if item.kind == "bibtex" and item.bibtex:
        references = parse_bib(item.bibtex).references
        if references:
            ref = references[0]
            authors = "; ".join(str(author) for author in ref.authors)
            if ref.authors_truncated:
                authors = f"{authors}; et al." if authors else "et al."
            return {
                "cited_title": ref.title or "",
                "cited_authors": authors,
                "cited_year": str(ref.year) if ref.year else "",
                "cited_venue": ref.venue or "",
                "cited_doi": ref.doi or "",
            }
    raw = collapse_ws(item.raw or "")
    return {"cited_raw": raw, "cited_doi": find_doi(raw) or ""}


def describe_match(matched: MatchedRecord | None) -> str:
    """``crossref 10.1/x: Title (2019), Venue; Smith, Doe, Lee``, or empty without a match."""
    if matched is None:
        return ""
    head = f"{matched.source} {matched.doi or matched.id}"
    details = matched.title or ""
    if matched.year:
        details += f" ({matched.year})"
    if matched.venue:
        details += f", {matched.venue}"
    if matched.authors:
        details += f"; {', '.join(matched.authors)}"
    return f"{head}: {details.strip()}" if details.strip() else head


def evidence_url(record: ResultLine, cited: Mapping[str, str]) -> str:
    """The matched record's page, else a scholarly search for what was cited."""
    matched = record.matched
    if matched is not None:
        if matched.url:
            return matched.url
        if matched.doi:
            return f"https://doi.org/{quote(matched.doi, safe='/')}"
    text = cited.get("cited_title") or cited.get("cited_raw") or ""
    if not text:
        return ""
    return _SEARCH_URL + quote_plus(truncate(text, _QUERY_CHARS))


def build_rows(
    records: Iterable[ResultLine],
    items: Mapping[str, Item],
    existing: Sequence[Mapping[str, str]] = (),
) -> list[dict[str, str]]:
    """The sheet's rows: one per flagged real item, decisions and notes taken from ``existing``.

    ``items`` maps ids to the items, for the cited fields. Rows of ``existing`` whose item is no
    longer flagged are kept when a decision or note was filled in.
    """
    previous = {row["id"].strip(): row for row in existing if row.get("id", "").strip()}
    rows: dict[str, dict[str, str]] = {}
    for item_id, group in flagged_real(records).items():
        first = group[0]
        row = dict(previous.get(item_id, {}))
        # A link written while deciding is evidence for the decision; keep it.
        chosen_link = row.get("evidence_url", "").strip() if row.get("decision", "").strip() else ""
        cited = cited_fields(items.get(item_id))
        row.update({column: "" for column in COLUMNS if column not in _KEPT})
        row.update(
            {
                "id": item_id,
                "dataset": first.dataset,
                "split": first.split,
                "verdict": first.verdict.value,
                "flagged_in": ";".join(record.config for record in group),
                "summary": first.summary,
                **cited,
                "matched": describe_match(first.matched),
                "evidence_url": chosen_link or evidence_url(first, cited),
            }
        )
        for column in _KEPT:
            row.setdefault(column, "")
        rows[item_id] = row
    for item_id, old in previous.items():
        if item_id not in rows and any(old.get(column, "").strip() for column in _KEPT):
            rows[item_id] = dict(old)
    return sorted(
        rows.values(), key=lambda row: (row.get("dataset", ""), row.get("split", ""), row["id"])
    )


def write_rows(path: Path, rows: Sequence[Mapping[str, str]], extras: Sequence[str] = ()) -> None:
    """Write the sheet: the standard columns, then any added by hand."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=[*COLUMNS, *extras], lineterminator="\n", extrasaction="ignore"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({name: row.get(name, "") for name in (*COLUMNS, *extras)})
    write_atomic(path, buffer.getvalue())


def load_items(datasets: Iterable[str], data_dir: Path = DATA) -> dict[str, Item]:
    """The items of ``datasets`` by id; a dataset that is not there is skipped with a warning."""
    items: dict[str, Item] = {}
    for name in sorted(set(datasets)):
        if not dataset_files(name, data_dir):
            logger.warning("dataset %s is not in %s; its cited fields stay empty", name, data_dir)
            continue
        items.update((item.id, item) for item in load_dataset(name, data_dir).items)
    return items


def update_sheet(
    version: str,
    *,
    path: Path = ADJUDICATIONS,
    results_root: Path = RESULTS,
    data_dir: Path = DATA,
) -> list[dict[str, str]]:
    """Rebuild the sheet at ``path`` from the results of ``version``; returns its rows."""
    files = result_files(version, results_root)
    if not files:
        raise BenchError(f"no result files in {results_root / version}")
    records = [record for file in files for record in read_results(file)]
    flagged = flagged_real(records)
    items = load_items({group[0].dataset for group in flagged.values()}, data_dir)
    existing, extras = read_rows(path)
    rows = build_rows(records, items, existing)
    write_rows(path, rows, extras)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.adjudicate",
        description="Write or refresh the sheet of flagged real items to adjudicate.",
    )
    parser.add_argument("--version", type=version_tag, default=__version__)
    args = parser.parse_args(argv)
    setup_logging()
    try:
        rows = update_sheet(args.version)
    except BenchError as exc:
        logger.error("%s", exc)
        return 2
    pending = sum(1 for row in rows if not row.get("decision", "").strip())
    logger.info("%s: %d row(s), %d without a decision", ADJUDICATIONS, len(rows), pending)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
