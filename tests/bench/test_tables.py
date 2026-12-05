from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest

from bench import tables
from bench.build_pdf import PaperResult, PdfExtraction, totals
from bench.common import Item
from bench.metrics import Metrics, Rate, compute
from bench.run import LLMUsage, ResultLine, RunMeta, RunTotals, Session
from bench.tables import (
    ablation_note,
    ablation_table,
    comparison_table,
    fault_table,
    main_table,
    pdf_table,
    readme_tables,
)
from citevet.models import FieldName, SourceStats, Verdict


def line(
    item_id: str,
    verdict: Verdict,
    *,
    dataset: str,
    label: str = "real",
    fault: str | None = None,
    major: Sequence[FieldName] = (),
    config: str = "full",
    split: str = "test",
    parsed_by: str | None = None,
    agent_steps: int = 0,
    method: str | None = None,
) -> ResultLine:
    matched = None if method is None else {"source": "crossref", "id": "x", "method": method}
    return ResultLine.model_validate(
        {
            "id": item_id,
            "dataset": dataset,
            "split": split,
            "label": label,
            "fault": fault,
            "config": config,
            "verdict": verdict,
            "major": list(major),
            "parsed_by": parsed_by,
            "agent_steps": agent_steps,
            "matched": matched,
        }
    )


def run_totals(
    dataset: str,
    config: str,
    checks: int,
    seconds: float,
    requests: int,
    llm: LLMUsage | None = None,
) -> RunTotals:
    moment = datetime(2026, 12, 4, tzinfo=UTC)
    totals = RunTotals(dataset=dataset, config=config)
    totals.record(
        Session(
            started=moment,
            finished=moment,
            git_commit="abc1234",
            mode="resume",
            split="all",
            checks=checks,
            seconds=seconds,
            sources={"crossref": SourceStats(requests=requests, cache_hits=checks)},
            llm=llm,
        )
    )
    return totals


@pytest.fixture
def metrics() -> Metrics:
    records = [
        line("r1", Verdict.VERIFIED, dataset="real"),
        line("r2", Verdict.NOT_FOUND, dataset="real"),
        line("r3", Verdict.CANT_CHECK, dataset="real"),
        line("r4", Verdict.VERIFIED, dataset="real"),
        line("r1", Verdict.CANT_CHECK, dataset="real", config="ids"),
        line("r2", Verdict.CANT_CHECK, dataset="real", config="ids"),
        line("r3", Verdict.CANT_CHECK, dataset="real", config="ids"),
        line("r4", Verdict.INCOMPLETE, dataset="real", config="ids"),
        line(
            "s1",
            Verdict.MISMATCH,
            dataset="seeded",
            label="problem",
            fault="wrong_year",
            major=[FieldName.YEAR],
        ),
        line("s2", Verdict.VERIFIED, dataset="seeded", label="problem", fault="wrong_year"),
        line("s3", Verdict.NOT_FOUND, dataset="seeded", label="problem", fault="invented"),
        line("d1", Verdict.NOT_FOUND, dataset="seeded", label="problem", split="dev"),
        line("badalova_mayr:P1:001", Verdict.NOT_FOUND, dataset="badalova_mayr", label="problem"),
        line("badalova_mayr:P1:002", Verdict.VERIFIED, dataset="badalova_mayr"),
    ]
    items = [
        Item(
            id="badalova_mayr:P1:001",
            dataset="badalova_mayr",
            split="test",
            label="problem",
            kind="raw",
            raw="Invented reference",
            meta={"tools": {"refchecker": "flagged"}},
        ),
        Item(
            id="badalova_mayr:P1:002",
            dataset="badalova_mayr",
            split="test",
            label="real",
            kind="raw",
            raw="Real reference",
            meta={"tools": {"refchecker": "flagged"}},
        ),
    ]
    meta = RunMeta(
        version="9.9.9",
        runs={
            "real__full": run_totals("real", "full", 4, 10.0, 12),
            "real__ids": run_totals("real", "ids", 4, 2.0, 0),
        },
    )
    return compute(
        records,
        version="9.9.9",
        decisions={"r2": "tool_error"},
        meta=meta,
        comparison_items=items,
    )


def rows(table: str) -> list[list[str]]:
    """The body cells of a Markdown table."""
    return [
        [cell.strip() for cell in text.strip("|").split("|")] for text in table.splitlines()[2:]
    ]


def test_the_main_table_has_a_row_per_dataset(metrics: Metrics) -> None:
    table = main_table(metrics)

    assert table.splitlines()[0] == (
        "| Dataset | n | Recall (95% CI) | False alarms (95% CI) | Adjudicated false alarms "
        "| Can't check | Incomplete |"
    )
    assert rows(table) == [
        ["real", "4", "—", "25.0% (4.6–69.9)", "25.0% (4.6–69.9)", "25.0%", "0.0%"],
        ["seeded", "3", "66.7% (20.8–93.9)", "—", "—", "0.0%", "0.0%"],
        [
            "badalova_mayr",
            "2",
            "100.0% (20.7–100.0)",
            "0.0% (0.0–79.3)",
            "0.0% (0.0–79.3)",
            "0.0%",
            "0.0%",
        ],
    ]
    assert rows(main_table(metrics, split="dev")) == [
        ["seeded", "1", "100.0% (20.7–100.0)", "—", "—", "0.0%", "0.0%"]
    ]
    assert main_table(metrics, config="crossref") == ""


def test_flags_awaiting_adjudication_are_counted_in_the_main_table() -> None:
    records = [
        line("r1", Verdict.NOT_FOUND, dataset="real"),
        line("r2", Verdict.MISMATCH, dataset="real"),
        line("r3", Verdict.VERIFIED, dataset="real"),
    ]

    metrics = compute(records, version="9.9.9", decisions={"r1": "citation_error"})

    cells = rows(main_table(metrics))[0]
    assert cells[3] == "66.7% (20.8–93.9)"
    assert cells[4] == "50.0% (9.5–90.5), 1 pending"


def test_the_fault_table_lists_recall_and_expected_outcomes(metrics: Metrics) -> None:
    assert rows(fault_table(metrics)) == [
        ["invented", "seeded", "1/1", "100.0% (20.7–100.0)", "100.0%"],
        ["wrong_year", "seeded", "1/2", "50.0% (9.5–90.5)", "50.0%"],
        ["unspecified", "badalova_mayr", "1/1", "100.0% (20.7–100.0)", "—"],
    ]


def test_the_ablation_puts_configs_side_by_side(metrics: Metrics) -> None:
    table = ablation_table(metrics)

    assert table.splitlines()[0] == "| Dataset | Measure | full | ids |"
    body = rows(table)
    assert ["real", "False alarms", "25.0% (4.6–69.9)", "0.0% (0.0–49.0)"] in body
    assert ["real", "Can't check", "25.0%", "75.0%"] in body
    assert ["real", "Incomplete", "0.0%", "25.0%"] in body
    assert ["real", "Calls per reference", "4.00", "1.00"] in body
    assert ["real", "Seconds per reference", "2.50", "0.50"] in body
    # No dataset has problem items under both configs here, and seeded has no ids run.
    assert not any(row[:2] == ["real", "Recall"] for row in body)
    assert ["seeded", "Recall", "66.7% (20.8–93.9)", "—"] in body


def test_the_comparison_lists_the_tools_then_citevet(metrics: Metrics) -> None:
    body = rows(comparison_table(metrics))

    assert [row[0] for row in body] == ["RefChecker", "CiteVet (full)"]
    assert body[0][1:6] == ["2/2", "1", "1", "0", "0"]
    assert body[1][1:6] == ["2/2", "1", "0", "1", "0"]
    assert body[1][-1] == "0"


def test_the_readme_block_has_a_heading_per_table(metrics: Metrics) -> None:
    text = readme_tables(metrics)

    assert text.startswith("<!-- Generated by `python -m bench.tables`")
    for heading in (
        "### Results (test split, `full` config)",
        "### Recall per fault type",
        "### Ablation: configurations side by side",
        "### Comparison with the tools evaluated by Badalova & Mayr",
    ):
        assert heading in text
    assert "### Reading reference lists from PDFs" not in text
    empty = Metrics(version="9.9.9")
    assert "###" not in readme_tables(empty)


def test_the_command_line_needs_computed_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tables, "setup_logging", lambda **_: None)
    assert tables.main(["--version", "0.0.0-no-such-results"]) == 2


# --- raw datasets and PDFs ------------------------------------------------------------------------


@pytest.fixture
def raw_metrics() -> Metrics:
    """Two printed references under the four configs of the raw datasets."""

    def problem(item_id: str, verdict: Verdict, config: str, **fields: Any) -> ResultLine:
        return line(
            item_id, verdict, dataset="citeresolve", label="problem", config=config, **fields
        )

    records = [
        problem("c1", Verdict.VERIFIED, "raw"),
        problem("c2", Verdict.INCOMPLETE, "raw"),
        problem("c1", Verdict.MISMATCH, "full", parsed_by="rules"),
        problem("c2", Verdict.NOT_FOUND, "full"),
        problem("c1", Verdict.MISMATCH, "llm", parsed_by="rules"),
        problem("c2", Verdict.NOT_FOUND, "llm", parsed_by="llm"),
        problem("c1", Verdict.MISMATCH, "agent", parsed_by="rules"),
        problem("c2", Verdict.VERIFIED, "agent", parsed_by="llm", agent_steps=2, method="agent"),
    ]
    meta = RunMeta(
        version="9.9.9",
        runs={
            "citeresolve__raw": run_totals("citeresolve", "raw", 2, 2.0, 4),
            "citeresolve__full": run_totals("citeresolve", "full", 2, 2.0, 4),
            "citeresolve__llm": run_totals(
                "citeresolve", "llm", 2, 3.0, 2, LLMUsage(requests=1, prompt_tokens=900)
            ),
            "citeresolve__agent": run_totals(
                "citeresolve", "agent", 2, 9.0, 6, LLMUsage(requests=2, cache_hits=1)
            ),
        },
    )
    return compute(records, version="9.9.9", meta=meta)


def test_the_ablation_of_raw_datasets_shows_parsing_the_agent_and_language_model_calls(
    raw_metrics: Metrics,
) -> None:
    table = ablation_table(raw_metrics)

    assert table.splitlines()[0] == "| Dataset | Measure | raw | full | llm | agent |"
    body = rows(table)
    assert body[0][:3] == ["citeresolve", "Recall", "0.0% (0.0–65.8)"]
    assert ["citeresolve", "Incomplete", "50.0%", "0.0%", "0.0%", "0.0%"] in body
    assert ["citeresolve", "Read by the rules parser", "—", "50.0%", "50.0%", "50.0%"] in body
    assert ["citeresolve", "Read by the language model", "—", "—", "50.0%", "50.0%"] in body
    agent_row = "Matched by the agent (of references it searched for)"
    assert ["citeresolve", agent_row, "—", "—", "—", "1 of 1"] in body
    assert ["citeresolve", "LLM calls per reference", "—", "—", "0.50", "1.50"] in body
    note = ablation_note(raw_metrics)
    assert note.startswith("`raw`: printed references are searched as printed")
    assert "`agent`: as `llm`" in note
    assert "`crossref`" not in note


def test_parsing_rows_stay_out_of_the_ablation_of_bibtex_datasets(metrics: Metrics) -> None:
    labels = {row[1] for row in rows(ablation_table(metrics))}

    assert "Read by the rules parser" not in labels
    assert "LLM calls per reference" not in labels
    assert "Recall" in labels


def paper(paper_id: str, style: str | None, found: int, titled: int, **fields: Any) -> PaperResult:
    values: dict[str, Any] = {
        "id": paper_id,
        "version": 1,
        "category": "cs.CL",
        "split": "test",
        "style": style,
        "expected": titled,
        "titled": titled,
        "printed": titled,
        "found": found,
        "title_recall": Rate.of(found, titled),
        "printed_recall": Rate.of(found, titled),
    }
    values.update(fields)
    return PaperResult.model_validate(values)


def test_the_pdf_table_has_a_row_per_paper_and_one_for_all_papers() -> None:
    results = [
        paper("2101.00001", "author_year", 20, 20, extracted=20),
        paper(
            "2202.00002",
            "numbered",
            8,
            10,
            extracted=6,
            merged=1,
            merged_references=4,
            warnings=["ref-3 is 2,000 characters long"],
        ),
        paper("2303.00003", None, 0, 5, error="arXiv answered HTTP 404"),
    ]
    extraction = PdfExtraction(version="9.9.9", overall=totals(results), papers=results)

    body = rows(pdf_table(extraction))

    assert body[0] == [
        "2101.00001",
        "cs.CL",
        "author-year",
        "20",
        "20",
        "20/20",
        "100.0% (83.9–100.0)",
        "100.0% (83.9–100.0)",
        "0 (0)",
        "0",
    ]
    assert body[1][2:6] == ["numbered", "10", "6", "8/10"]
    assert body[1][-2:] == ["1 (4)", "1"]
    assert body[2][2] == "arXiv answered HTTP 404"
    assert body[3][0] == "All 3 papers"
    assert body[3][3:6] == ["35", "26", "28/35"]
    text = readme_tables(Metrics(version="9.9.9"), pdf=extraction)
    assert "### Reading reference lists from PDFs" in text
    assert "partial_ratio" in text
