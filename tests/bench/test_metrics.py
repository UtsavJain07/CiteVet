from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bench import metrics
from bench.common import Item, read_items, write_items
from bench.metrics import (
    Metrics,
    Rate,
    apply_decisions,
    compare_tools,
    compute,
    confusion,
    cost_metrics,
    format_rate,
    group_metrics,
    markdown_table,
    tool_flag,
    wilson,
    write_metrics,
)
from bench.run import LLMUsage, ResultLine, ResultsFile, RunMeta, RunTotals, Session
from citevet.models import FieldName, SourceStats, Verdict

SAMPLE = Path(__file__).parent.parent / "fixtures" / "bench" / "sample_data"


def line(
    item_id: str,
    verdict: Verdict = Verdict.VERIFIED,
    *,
    label: str = "real",
    fault: str | None = None,
    major: Sequence[FieldName] = (),
    dataset: str = "real",
    split: str = "test",
    config: str = "full",
    seconds: float = 1.0,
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
            "seconds": seconds,
            "parsed_by": parsed_by,
            "agent_steps": agent_steps,
            "matched": matched,
        }
    )


def rate_of(value: Rate | None) -> tuple[int, int]:
    assert value is not None
    return value.k, value.n


# --- rates --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [
        (0, 10, 0.0, 0.2775),
        (10, 10, 0.7225, 1.0),
        (5, 10, 0.2366, 0.7634),
        (1, 100, 0.0018, 0.0545),
    ],
)
def test_wilson_intervals_match_published_values(k: int, n: int, low: float, high: float) -> None:
    interval = wilson(k, n)
    assert interval is not None
    assert interval == pytest.approx((low, high), abs=5e-5)


def test_a_rate_over_nothing_has_no_value_or_interval() -> None:
    assert wilson(0, 0) is None
    assert Rate.of(0, 0) == Rate(k=0, n=0)
    assert format_rate(Rate.of(0, 0)) == "—"
    assert format_rate(None) == "—"
    with pytest.raises(ValueError, match="impossible"):
        wilson(11, 10)


def test_rates_are_formatted_as_percentages_with_their_interval() -> None:
    assert format_rate(Rate.of(5, 10)) == "50.0% (23.7–76.3)"
    assert format_rate(Rate.of(1, 4), interval=False) == "25.0%"


def test_markdown_tables_align_numbers_right_and_escape_pipes() -> None:
    table = markdown_table(("Tool", "n"), [["a|b", "3"]])
    assert table.splitlines() == ["| Tool | n |", "| :--- | ---: |", "| a\\|b | 3 |"]


# --- groups -------------------------------------------------------------------------------------


def test_group_metrics_count_detection_false_alarms_and_coverage() -> None:
    records = [
        line("p1", Verdict.NOT_FOUND, label="problem", fault="invented", seconds=2.0),
        line("p2", Verdict.VERIFIED, label="problem", fault="invented", seconds=4.0),
        line("p3", Verdict.MISMATCH, label="problem", fault="wrong_year", major=[FieldName.YEAR]),
        line("p4", Verdict.INCOMPLETE, label="problem", fault=None),
        line("r1", Verdict.VERIFIED),
        line("r2", Verdict.MISMATCH, major=[FieldName.VENUE]),
        line("r3", Verdict.CANT_CHECK),
        line("r4", Verdict.VERIFIED),
    ]

    group = group_metrics(records)

    assert group.n == 8
    assert group.verdicts == {
        "verified": 3,
        "mismatch": 2,
        "not_found": 1,
        "cant_check": 1,
        "incomplete": 1,
    }
    assert (group.problems, group.real) == (4, 4)
    assert rate_of(group.recall) == (2, 4)
    assert rate_of(group.false_alarms) == (1, 4)
    assert rate_of(group.cant_check) == (1, 8)
    assert rate_of(group.incomplete) == (1, 8)
    assert list(group.by_fault) == ["invented", "unspecified", "wrong_year"]
    assert rate_of(group.by_fault["invented"].recall) == (1, 2)
    assert rate_of(group.by_fault["unspecified"].recall) == (0, 1)
    assert group.by_fault["unspecified"].as_expected is None
    assert group.confusion is not None
    assert (group.confusion.tp, group.confusion.fp, group.confusion.tn, group.confusion.fn) == (
        2,
        1,
        3,
        2,
    )
    assert group.confusion.f1 == pytest.approx(4 / 7)
    assert rate_of(group.confusion.precision) == (2, 3)
    assert group.seconds_mean == pytest.approx(1.5)
    assert group.seconds_median == 1.0


def test_group_metrics_count_what_read_each_reference_and_what_the_agent_found() -> None:
    records = [
        line("a", parsed_by="rules"),
        line("b", parsed_by="rules", agent_steps=2, method="agent"),
        line("c", Verdict.NOT_FOUND, parsed_by="llm", agent_steps=3),
        line("d", Verdict.NOT_FOUND),
        line("e", method="doi"),
    ]

    group = group_metrics(records)

    assert group.parsed == {"rules": 2, "llm": 1, "none": 2}
    assert (group.agent_used, group.agent_matches) == (2, 1)
    assert group_metrics([line("x")]).parsed == {"none": 1}


def test_one_label_only_has_no_confusion_matrix() -> None:
    real_only = group_metrics([line("r1"), line("r2", Verdict.NOT_FOUND)])
    problems_only = group_metrics([line("p1", Verdict.NOT_FOUND, label="problem")])

    assert real_only.confusion is None
    assert real_only.recall is None
    assert problems_only.confusion is None
    assert problems_only.false_alarms is None
    assert problems_only.adjudicated is None


@pytest.mark.parametrize(
    ("fault", "verdict", "major", "expected"),
    [
        ("wrong_year", Verdict.MISMATCH, [FieldName.YEAR], True),
        ("wrong_year", Verdict.MISMATCH, [FieldName.VENUE], False),
        ("wrong_year", Verdict.NOT_FOUND, [], False),
        ("swapped_doi", Verdict.MISMATCH, [FieldName.TITLE, FieldName.DOI], True),
        ("invented", Verdict.NOT_FOUND, [], True),
        ("chimera", Verdict.MISMATCH, [FieldName.AUTHORS], False),
    ],
)
def test_seeded_faults_are_as_expected_only_with_the_right_verdict_and_field(
    fault: str, verdict: Verdict, major: list[FieldName], expected: bool
) -> None:
    group = group_metrics([line("p", verdict, label="problem", fault=fault, major=major)])

    as_expected = group.by_fault[fault].as_expected
    assert as_expected is not None
    assert as_expected.k == int(expected)


def test_adjudication_moves_citation_errors_and_leaves_out_unclear_items() -> None:
    records = [
        line("a", Verdict.NOT_FOUND),
        line("b", Verdict.MISMATCH),
        line("c", Verdict.NOT_FOUND),
        line("d", Verdict.MISMATCH),
        line("e", Verdict.VERIFIED),
        line("p", Verdict.VERIFIED, label="problem"),
    ]
    decisions = {"a": "citation_error", "b": "tool_error", "c": "unclear", "p": "unclear"}

    kept, tally = apply_decisions(records, decisions)
    group = group_metrics(records, decisions)

    assert [(r.id, r.label) for r in kept] == [
        ("a", "problem"),
        ("b", "real"),
        ("d", "real"),
        ("e", "real"),
        ("p", "problem"),
    ]
    assert (tally.citation_errors, tally.tool_errors, tally.unclear, tally.pending) == (1, 1, 1, 1)
    assert rate_of(group.false_alarms) == (4, 5)
    assert group.adjudicated is not None
    assert rate_of(group.adjudicated.false_alarms) == (2, 3)
    assert rate_of(group.adjudicated.recall) == (1, 2)
    assert group.adjudicated.confusion is not None
    assert group.adjudicated.confusion.tp == 1


def test_confusion_counts_problems_as_the_positive_class() -> None:
    result = confusion([(True, True), (True, False), (False, True), (False, False), (False, False)])

    assert (result.tp, result.fn, result.fp, result.tn) == (1, 1, 1, 2)
    assert rate_of(result.fpr) == (1, 3)
    assert result.f1 == pytest.approx(0.5)
    assert confusion([]).f1 is None


# --- cost and comparison ------------------------------------------------------------------------


def session(started: int, checks: int, seconds: float, **sources: SourceStats) -> Session:
    moment = datetime(2026, 12, 4, 10, started, tzinfo=UTC)
    return Session(
        started=moment,
        finished=moment,
        git_commit="abc1234",
        mode="resume",
        split="all",
        checks=checks,
        seconds=seconds,
        sources=sources,
    )


def test_cost_per_check_sums_every_session_of_a_run() -> None:
    totals = RunTotals(dataset="real", config="full")
    totals.record(session(1, 10, 30.0, crossref=SourceStats(requests=12, cache_hits=3)))
    totals.record(
        session(
            2,
            30,
            50.0,
            crossref=SourceStats(requests=20, cache_hits=5),
            openalex=SourceStats(requests=8),
        )
    )
    meta = RunMeta(version="9.9.9", runs={"real__full": totals})

    cost = cost_metrics(meta)["real"]["full"]

    assert cost.checks == 40
    assert cost.seconds_per_check == 2.0
    assert cost.requests_by_source == {"crossref": 0.8, "openalex": 0.2}
    assert cost.calls_by_source == {"crossref": 1.0, "openalex": 0.2}
    assert (cost.requests_per_check, cost.calls_per_check) == (1.0, 1.2)
    assert cost_metrics(None) == {}


def test_cost_per_check_counts_language_model_requests_calls_and_tokens() -> None:
    first = session(1, 20, 40.0, crossref=SourceStats(requests=20))
    first.llm = LLMUsage(requests=10, cache_hits=2, prompt_tokens=8_000, completion_tokens=2_000)
    second = session(2, 20, 20.0, crossref=SourceStats(cache_hits=20))
    second.llm = LLMUsage(requests=4, cache_hits=4, prompt_tokens=3_000, completion_tokens=1_000)
    agent = RunTotals(dataset="citeresolve", config="agent")
    agent.record(first)
    agent.record(second)
    plain = RunTotals(dataset="citeresolve", config="full")
    plain.record(session(3, 40, 10.0, crossref=SourceStats(requests=40)))
    meta = RunMeta(version="9.9.9", runs={"citeresolve__agent": agent, "citeresolve__full": plain})

    costs = cost_metrics(meta)["citeresolve"]

    assert list(costs) == ["full", "agent"]
    assert agent.llm is not None
    assert (agent.llm.requests, agent.llm.cache_hits, agent.llm.tokens) == (14, 6, 14_000)
    cost = costs["agent"]
    assert (cost.llm_requests, cost.llm_tokens) == (14, 14_000)
    assert (cost.llm_requests_per_check, cost.llm_calls_per_check) == (0.35, 0.5)
    assert cost.llm_tokens_per_check == 350.0
    assert costs["full"].llm_calls_per_check is None
    assert costs["full"].llm_requests is None


@pytest.mark.parametrize(
    ("output", "flagged"),
    [
        ("flagged", True),
        ("not_flagged", False),
        ("Not flagged", False),
        (True, True),
        (0, False),
        ({"flagged": "yes"}, True),
        ("timeout", None),
        (None, None),
        (2, None),
    ],
)
def test_tool_outputs_are_read_as_flagged_or_not(output: object, flagged: bool | None) -> None:
    assert tool_flag(output) is flagged


def comparison_items() -> list[Item]:
    def item(number: int, label: str, alpha: str, beta: str | None) -> Item:
        tools = {"alpha": alpha} if beta is None else {"alpha": alpha, "beta": beta}
        return Item(
            id=f"badalova_mayr:P1:{number:03d}",
            dataset="badalova_mayr",
            split="test",
            label=label,  # type: ignore[arg-type]
            kind="raw",
            raw=f"Reference number {number}",
            meta={"tools": tools},
        )

    return [
        item(1, "problem", "flagged", "flagged"),
        item(2, "problem", "not_flagged", "flagged"),
        item(3, "real", "flagged", "not_flagged"),
        item(4, "real", "not_flagged", None),
    ]


def test_the_comparison_puts_each_tool_and_each_citevet_config_on_the_same_references() -> None:
    records = [
        line("badalova_mayr:P1:001", Verdict.NOT_FOUND, label="problem", dataset="badalova_mayr"),
        line("badalova_mayr:P1:002", Verdict.CANT_CHECK, label="problem", dataset="badalova_mayr"),
        line("badalova_mayr:P1:003", Verdict.VERIFIED, dataset="badalova_mayr"),
        line("badalova_mayr:P1:004", Verdict.INCOMPLETE, dataset="badalova_mayr"),
        line("badalova_mayr:P1:001", Verdict.CANT_CHECK, dataset="badalova_mayr", config="ids"),
        line("badalova_mayr:P1:001", Verdict.NOT_FOUND, dataset="badalova_mayr", config="agent"),
        line("badalova_mayr:P1:001", Verdict.VERIFIED, dataset="badalova_mayr", config="raw"),
    ]

    comparison = compare_tools(records, comparison_items())

    assert comparison is not None
    assert (comparison.n, comparison.problems) == (4, 2)
    rows = {row.tool: row for row in comparison.rows}
    assert list(rows) == [
        "alpha",
        "beta",
        "CiteVet (raw)",
        "CiteVet (full)",
        "CiteVet (agent)",
        "CiteVet (ids)",
    ]
    assert rows["CiteVet (raw)"].confusion.fn == 1
    assert rows["CiteVet (agent)"].confusion.tp == 1
    alpha = rows["alpha"].confusion
    assert (alpha.tp, alpha.fn, alpha.fp, alpha.tn) == (1, 1, 1, 1)
    assert (rows["beta"].answered, rows["beta"].missing) == (3, 1)
    full = rows["CiteVet (full)"]
    assert (full.confusion.tp, full.confusion.fn, full.confusion.fp, full.confusion.tn) == (
        1,
        1,
        0,
        2,
    )
    assert full.unchecked == 2
    assert (rows["CiteVet (ids)"].answered, rows["CiteVet (ids)"].missing) == (1, 3)
    assert compare_tools(records, []) is None


def test_compute_groups_datasets_splits_and_configs_in_table_order() -> None:
    records = [
        line("s1", Verdict.NOT_FOUND, label="problem", fault="invented", dataset="seeded"),
        line("r1", Verdict.VERIFIED, split="dev"),
        line("r2", Verdict.NOT_FOUND),
        line("r2", Verdict.CANT_CHECK, config="ids"),
        line("r2", Verdict.VERIFIED, config="crossref"),
        line("x1", Verdict.VERIFIED, dataset="aaa_custom"),
    ]

    result = compute(records, version="9.9.9", decisions={"r2": "tool_error"})

    assert list(result.datasets) == ["real", "seeded", "aaa_custom"]
    assert list(result.datasets["real"]) == ["dev", "test"]
    assert list(result.datasets["real"]["test"]) == ["full", "crossref", "ids"]
    assert list(result.pooled["test"]) == ["full", "crossref", "ids"]
    assert result.pooled["test"]["full"].n == 3
    assert result.adjudications == {"tool_error": 1}
    assert result.comparison is None
    assert Metrics.model_validate_json(result.model_dump_json()) == result
    # Without CiteVet results for the comparison dataset, its items alone make no comparison.
    assert compute(records, version="9.9.9", comparison_items=comparison_items()).comparison is None


# --- files --------------------------------------------------------------------------------------


def test_metrics_are_recomputed_from_a_results_folder(tmp_path: Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(SAMPLE, data)
    raw = read_items(data / "external" / "tinyraw.jsonl")
    write_items(
        data / "external" / "badalova_mayr.jsonl",
        [
            item.model_copy(
                update={
                    "id": item.id.replace("tinyraw", "badalova_mayr"),
                    "dataset": "badalova_mayr",
                }
            )
            for item in raw
        ],
    )
    results = tmp_path / "results"
    folder = results / "9.9.9"
    ResultsFile(folder / "real__full.jsonl").append(
        [line("real:1", Verdict.NOT_FOUND), line("real:2"), line("real:3", split="dev")]
    )
    ResultsFile(folder / "badalova_mayr__full.jsonl").append(
        [
            line(
                item.id.replace("tinyraw", "badalova_mayr"),
                Verdict.NOT_FOUND if item.label == "problem" else Verdict.VERIFIED,
                label=item.label,
                dataset="badalova_mayr",
                split=item.split,
            )
            for item in raw
        ]
    )
    meta = RunMeta(version="9.9.9")
    totals = RunTotals(dataset="real", config="full")
    totals.record(session(1, 3, 6.0, crossref=SourceStats(requests=6)))
    meta.runs["real__full"] = totals
    (folder / "run_meta.json").write_text(meta.model_dump_json(), encoding="utf-8")
    sheet = tmp_path / "adjudications.csv"
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "decision", "note"])
        writer.writerow(["real:1", "citation_error", "the cited year is wrong"])

    result = write_metrics("9.9.9", results_root=results, data_dir=data, adjudications=sheet)

    stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert Metrics.model_validate(stored) == result
    test_group = result.datasets["real"]["test"]["full"]
    assert rate_of(test_group.false_alarms) == (1, 2)
    assert test_group.adjudicated is not None
    assert rate_of(test_group.adjudicated.false_alarms) == (0, 1)
    assert result.cost["real"]["full"].requests_per_check == 2.0
    assert result.comparison is not None
    assert [row.tool for row in result.comparison.rows] == ["alpha", "beta", "CiteVet (full)"]
    markdown = (folder / "metrics.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Benchmark metrics: CiteVet 9.9.9")
    assert "## Test split" in markdown
    assert "## Dev split" in markdown
    assert "## Badalova & Mayr comparison" in markdown
    assert (
        "| real | full | 2 | 1 | 0 | 1 | 0 | 0 | — | 50.0% (9.5–90.5) | 0.0% (0.0–79.3) | — |"
        in markdown
    )
    assert "Adjudication decisions: citation_error 1." in markdown


def test_the_command_line_fails_cleanly_without_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics, "setup_logging", lambda **_: None)
    assert metrics.main(["--version", "0.0.0-no-such-results"]) == 2
