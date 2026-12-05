from __future__ import annotations

import csv
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from bench import adjudicate
from bench.adjudicate import (
    COLUMNS,
    build_rows,
    read_decisions,
    read_rows,
    update_sheet,
    write_rows,
)
from bench.common import Item, read_items
from bench.run import ResultLine, ResultsFile
from citevet.models import Verdict

SAMPLE = Path(__file__).parent.parent / "fixtures" / "bench" / "sample_data"
LECUN = "real:2101.00001:003"
ADAM = "real:2101.00001:005"
GAN = "real:2202.00002:001"
RAW = "tinyraw:dev:01"


def line(
    item_id: str,
    verdict: Verdict,
    *,
    config: str = "full",
    label: str = "real",
    dataset: str = "real",
    split: str = "dev",
    matched: dict[str, Any] | None = None,
) -> ResultLine:
    return ResultLine.model_validate(
        {
            "id": item_id,
            "dataset": dataset,
            "split": split,
            "label": label,
            "config": config,
            "verdict": verdict,
            "summary": f"{verdict.value} for {item_id}",
            "matched": matched,
        }
    )


LECUN_RECORD = {
    "source": "crossref",
    "id": "10.1038/nature14539",
    "doi": "10.1038/nature14539",
    "title": "Deep learning",
    "year": 2015,
    "venue": "Nature",
    "authors": ["LeCun", "Bengio", "Hinton"],
}


@pytest.fixture
def items() -> dict[str, Item]:
    every = [
        *read_items(SAMPLE / "real" / "dev.jsonl"),
        *read_items(SAMPLE / "real" / "test.jsonl"),
        *read_items(SAMPLE / "external" / "tinyraw.jsonl"),
    ]
    return {item.id: item for item in every}


def records() -> list[ResultLine]:
    return [
        line(LECUN, Verdict.VERIFIED, config="full", matched=LECUN_RECORD),
        line(LECUN, Verdict.MISMATCH, config="ids", matched=LECUN_RECORD),
        line(LECUN, Verdict.MISMATCH, config="crossref", matched=LECUN_RECORD | {"url": None}),
        line(ADAM, Verdict.NOT_FOUND, config="crossref"),
        line(ADAM, Verdict.NOT_FOUND, config="full"),
        line(GAN, Verdict.VERIFIED, split="test"),
        line("seeded:dev:wrong_year-01", Verdict.MISMATCH, label="problem", dataset="seeded"),
        line(
            RAW,
            Verdict.MISMATCH,
            dataset="tinyraw",
            matched=LECUN_RECORD | {"url": "https://doi.org/10.1038/nature14539"},
        ),
    ]


def by_id(rows: Sequence[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row["id"]: row for row in rows}


def test_one_row_per_flagged_real_item_described_from_its_preferred_config(
    items: dict[str, Item],
) -> None:
    rows = by_id(build_rows(records(), items))

    assert list(rows) == [LECUN, ADAM, RAW]
    lecun = rows[LECUN]
    assert lecun["flagged_in"] == "crossref;ids"
    assert lecun["verdict"] == "mismatch"
    assert lecun["summary"] == f"mismatch for {LECUN}"
    assert lecun["cited_title"] == "Deep learning"
    assert lecun["cited_authors"] == "Yann LeCun; Yoshua Bengio; Geoffrey Hinton"
    assert (lecun["cited_year"], lecun["cited_venue"], lecun["cited_doi"]) == (
        "2015",
        "Nature",
        "10.1038/nature14539",
    )
    assert lecun["matched"] == (
        "crossref 10.1038/nature14539: Deep learning (2015), Nature; LeCun, Bengio, Hinton"
    )
    assert lecun["evidence_url"] == "https://doi.org/10.1038/nature14539"
    assert (lecun["decision"], lecun["note"]) == ("", "")
    adam = rows[ADAM]
    assert adam["flagged_in"] == "full;crossref"
    assert adam["matched"] == ""
    assert adam["evidence_url"].startswith("https://scholar.google.com/scholar?q=Adam%3A+A+Method")
    raw = rows[RAW]
    assert raw["cited_raw"].startswith("LeCun, Y., Bengio, Y., Hinton, G.: Deep learning.")
    assert raw["cited_doi"] == "10.1038/nature14539"
    assert raw["cited_title"] == ""


def test_decisions_notes_and_added_columns_survive_a_refresh(
    items: dict[str, Item], tmp_path: Path
) -> None:
    sheet = tmp_path / "adjudications.csv"
    first = build_rows(records(), items)
    for row in first:
        if row["id"] == LECUN:
            row.update(
                decision="tool_error",
                note="Crossref lists the print year",
                reviewer="UJ",
                evidence_url="https://example.org/publisher-page",
            )
    stale_decided = dict.fromkeys(COLUMNS, "")
    stale_decided.update(id="real:2202.00002:004", dataset="real", split="test", decision="unclear")
    stale_open = dict.fromkeys(COLUMNS, "")
    stale_open.update(id="real:2202.00002:005", dataset="real", split="test")
    write_rows(sheet, [*first, stale_decided, stale_open], extras=["reviewer"])

    existing, extras = read_rows(sheet)
    refreshed = by_id(build_rows(records()[3:], items, existing))

    assert extras == ["reviewer"]
    assert list(refreshed) == [LECUN, ADAM, "real:2202.00002:004", RAW]
    lecun = refreshed[LECUN]
    assert (lecun["decision"], lecun["note"], lecun["reviewer"]) == (
        "tool_error",
        "Crossref lists the print year",
        "UJ",
    )
    assert refreshed["real:2202.00002:004"]["decision"] == "unclear"
    assert lecun["evidence_url"] == "https://example.org/publisher-page"


def test_decisions_are_read_case_insensitively_and_unknown_ones_are_ignored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    sheet = tmp_path / "adjudications.csv"
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "decision", "note"])
        writer.writerow(["a", "Citation_Error ", ""])
        writer.writerow(["b", "maybe", ""])
        writer.writerow(["c", "", "still looking"])
        writer.writerow(["d", "unclear", ""])

    with caplog.at_level(logging.WARNING):
        decisions = read_decisions(sheet)

    assert decisions == {"a": "citation_error", "d": "unclear"}
    assert "'maybe'" in caplog.text
    assert read_decisions(tmp_path / "missing.csv") == {}


def test_a_sheet_without_the_decision_columns_is_refused(tmp_path: Path) -> None:
    sheet = tmp_path / "adjudications.csv"
    sheet.write_text("id,verdict\na,mismatch\n", encoding="utf-8")

    with pytest.raises(adjudicate.BenchError, match="decision, note"):
        read_rows(sheet)


def test_the_sheet_is_rebuilt_from_a_results_folder(tmp_path: Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(SAMPLE, data)
    results = tmp_path / "results"
    ResultsFile(results / "9.9.9" / "real__full.jsonl").append(
        [line(ADAM, Verdict.NOT_FOUND), line(LECUN, Verdict.VERIFIED)]
    )
    ResultsFile(results / "9.9.9" / "tinyraw__full.jsonl").append(
        [line(RAW, Verdict.NOT_FOUND, dataset="tinyraw")]
    )
    sheet = tmp_path / "adjudications.csv"

    rows = update_sheet("9.9.9", path=sheet, results_root=results, data_dir=data)

    assert [row["id"] for row in rows] == [ADAM, RAW]
    with sheet.open(encoding="utf-8", newline="") as handle:
        stored = list(csv.DictReader(handle))
    assert [row["id"] for row in stored] == [ADAM, RAW]
    assert list(stored[0]) == list(COLUMNS)
    assert stored[0]["cited_title"] == "Adam: A Method for Stochastic Optimization"
    with pytest.raises(adjudicate.BenchError, match="no result files"):
        update_sheet("0.0.0", path=sheet, results_root=results, data_dir=data)


def test_the_command_line_reports_a_missing_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adjudicate, "setup_logging", lambda **_: None)
    assert adjudicate.main(["--version", "0.0.0-no-such-results"]) == 2
