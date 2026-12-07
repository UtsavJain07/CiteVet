from __future__ import annotations

import csv
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest

from bench import compare_tables, compare_tools, recompute
from bench.common import Item
from bench.compare_tables import (
    ALL,
    WITHOUT_OWN,
    Judged,
    adjudicated_table,
    check_coverage,
    commands_list,
    compute,
    group_scores,
    judge,
    readme_table,
    render_markdown,
    runs_table,
    scores,
)
from bench.compare_tools import (
    FLAGGED,
    NOT_FLAGGED,
    TOOLS,
    UNCHECKED,
    CompareLine,
    CompareMeta,
    Entry,
    ToolRun,
    command,
    environment,
    map_check_hallucinations,
    map_citevet,
    map_hallucinator,
    map_output,
    map_refchecker,
    prepare_dataset,
    rekey,
    request_counts,
    rotate,
    select_items,
    shown_command,
    unavailable_sources,
)
from bench.metrics import wilson
from citevet.extract.bib import parse_bib

FIXTURES = Path(__file__).parent.parent / "fixtures" / "bench" / "compare"

TITLES = {
    "probe01": "Acquisition of chess Representations by Inverting Them",
    "probe02": "Double-ring network model of the head-direction system",
    "probe03": "Probing Flavor-Changing Neutral Currents in Heavy-Quark Pair Production",
    "probe04": "Social Distancing and Contact-Intensive Occupations",
    "probe05": "Decoupled weight decay regularization",
    "probe06": "Protocols for checking compromised credentials",
    "probe07": "Batch normalization: Accelerating deep network training by reducing internal "
    "covariate shift",
    "probe08": "Understanding intermediate layers using linear classifier probes",
    "probe09": "Deep-learned Top Tagging with a Lorentz Layer",
    "probe10": "A reference no checker could be asked about",
    "probe11": "Every lookup of this one failed",
}
LINES = (1, 12, 24, 31, 39, 46, 53, 60, 75, 81, 90)


def entries(count: int = len(TITLES)) -> list[Entry]:
    return [
        Entry(key=key, id=f"test:{key}", line=line, title=title)
        for (key, title), line in list(zip(TITLES.items(), LINES, strict=True))[:count]
    ]


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def outcomes(mapped: dict[str, compare_tools.Mapped]) -> dict[str, str]:
    return {key: result.outcome for key, result in mapped.items()}


# --- preparing the files ------------------------------------------------------------------------


def item(item_id: str, *, split: str = "test", label: str = "real") -> Item:
    return Item.model_validate(
        {
            "id": item_id,
            "dataset": "real",
            "split": split,
            "label": label,
            "kind": "bibtex",
            "bibtex": f"@article{{{item_id.replace(':', '')}, title={{T}}}}",
        }
    )


def test_select_items_takes_every_test_item_when_the_quota_allows() -> None:
    groups = {
        "a": [item("a:1"), item("a:2"), item("a:3", split="dev")],
        "b": [item("b:1")],
    }
    chosen = select_items(groups, 3)
    assert sorted(entry.id for entry in chosen) == ["a:1", "a:2", "b:1"]


def test_select_items_samples_each_file_in_proportion_and_repeatably() -> None:
    groups = {
        "a": [item(f"a:{n:02d}") for n in range(30)],
        "b": [item(f"b:{n:02d}") for n in range(10)],
    }
    chosen = select_items(groups, 8)
    assert sum(1 for entry in chosen if entry.id.startswith("a:")) == 6
    assert sum(1 for entry in chosen if entry.id.startswith("b:")) == 2
    assert [entry.id for entry in select_items(groups, 8)] == [entry.id for entry in chosen]
    assert [entry.id for entry in select_items(groups, 8, seed=1)] != [entry.id for entry in chosen]


def test_select_items_refuses_more_than_there_are() -> None:
    with pytest.raises(compare_tools.BenchError):
        select_items({"a": [item("a:1")]}, 2)


def test_rekey_replaces_only_the_key() -> None:
    entry = "@ARTICLE{Smith:2020ab,\n  title = {A, B},\n  year = 2020\n}\n"
    assert rekey(entry, "real001") == "@ARTICLE{real001,\n  title = {A, B},\n  year = 2020\n}"
    assert rekey("@misc(old, title={X})", "k1") == "@misc(k1, title={X})"
    with pytest.raises(compare_tools.BenchError):
        rekey("title = {not an entry}", "k1")


def test_prepare_dataset_writes_neutral_keys_mapped_to_items() -> None:
    texts, prepared = prepare_dataset("check_hallucinations", 47)
    assert len(prepared.entries) == 47
    assert prepared.labels == {"problem": 10, "real": 37}
    assert [entry.key for entry in prepared.entries][:2] == ["chk001", "chk002"]
    assert len({entry.id for entry in prepared.entries}) == 47
    # The corpus repeats five titles (a real entry and an invented variant): those go to a
    # second file, so that no file holds a title twice.
    assert len(texts) == 2
    assert len(prepared.part_sha256) == 1
    assert sum(entry.part == 2 for entry in prepared.entries) == 5
    for part, text in enumerate(texts, start=1):
        own = [entry for entry in prepared.entries if entry.part == part]
        lines = text.split("\n")
        for entry in own:
            assert lines[entry.line - 1].startswith("@")
            assert f"{{{entry.key}," in lines[entry.line - 1]
        parsed = parse_bib(text).references
        assert [reference.key for reference in parsed] == [entry.key for entry in own]
        titles = [compare_tools._normal_title(entry.title) for entry in own]
        assert len(titles) == len(set(titles))
    again, _ = prepare_dataset("check_hallucinations", 47)
    assert again == texts


def test_assign_parts_moves_repeated_titles_to_later_files() -> None:
    titles = ["A Study", "Other", "a study.", "A  STUDY", "", ""]
    assert compare_tools.assign_parts(titles) == [1, 1, 2, 3, 1, 1]


# --- running ------------------------------------------------------------------------------------


@pytest.mark.parametrize("tool", list(TOOLS))
def test_environment_inherits_no_credentials(
    tool: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in (
        "OPENALEX_API_KEY",
        "SEMANTIC_SCHOLAR_API_KEY",
        "SEMANTICSCHOLAR_API_KEY",
        "CITEVET_CONTACT_EMAIL",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.setenv(name, "secret")
    env = environment(tool)
    assert "secret" not in env.values()
    assert not any(name.endswith("_KEY") or "EMAIL" in name for name in env)
    assert env["HOME"] == str(compare_tools.tool_home(tool))
    argv = command(tool, tmp_path / "in.bib", tmp_path / "out.json")
    assert not any("key" in part.lower() or "email" in part.lower() for part in argv)
    assert not any(part.startswith("--llm") for part in argv)


def test_environment_sets_the_benchmark_user_agent_and_no_keyring() -> None:
    assert environment("citevet")["CITEVET_USER_AGENT"] == "citevet-bench"
    assert environment("check_hallucinations")["PYTHON_KEYRING_BACKEND"].endswith("null.Keyring")


def test_commands_ask_for_json_reports(tmp_path: Path) -> None:
    bib, report = tmp_path / "in.bib", tmp_path / "out.json"
    citevet = command("citevet", bib, report)
    assert citevet[1:4] == ["-m", "citevet", "check"]
    assert citevet[citevet.index("--format") + 1] == "json"
    cache = citevet[citevet.index("--cache-path") + 1]
    assert cache == str(compare_tools.TOOLS_DIR / "citevet" / "http-cache.sqlite3")
    refchecker = command("refchecker", bib, report)
    assert refchecker[refchecker.index("--report-format") + 1] == "json"
    assert refchecker[refchecker.index("--report-file") + 1] == str(report)
    hallucinator = command("hallucinator", bib, report)
    assert hallucinator[1] == "check"
    assert hallucinator[hallucinator.index("--json") + 1] == str(report)
    assert command("check_hallucinations", bib, report)[1:] == ["--json", str(bib)]
    with pytest.raises(compare_tools.BenchError):
        command("other", bib, report)


def test_shown_command_keeps_no_absolute_paths() -> None:
    argv = command(
        "refchecker",
        compare_tools.COMPARE_DIR / "real.bib",
        compare_tools.COMPARE_DIR / "out.json",
    )
    shown = shown_command(argv)
    assert shown[0] == "bench/.cache/tools/refchecker/bin/academic-refchecker"
    assert "bench/.cache/compare/real.bib" in shown
    assert not any(part.startswith("/") for part in shown)


def test_shown_paths_keep_the_repository_form_through_symbolic_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, elsewhere = tmp_path / "repo", tmp_path / "elsewhere"
    (repo / "bench" / ".cache").mkdir(parents=True)
    (elsewhere / "refchecker" / "bin").mkdir(parents=True)
    (repo / "bench" / ".cache" / "tools").symlink_to(elsewhere)
    monkeypatch.setattr(compare_tools, "REPO", repo)
    program = repo / "bench" / ".cache" / "tools" / "refchecker" / "bin" / "academic-refchecker"
    assert compare_tools._shown(program) == "bench/.cache/tools/refchecker/bin/academic-refchecker"
    assert compare_tools._shown(elsewhere / "refchecker") == "refchecker"
    assert compare_tools._shown("relative/path") == "relative/path"


def test_rotate() -> None:
    assert rotate(["a", "b", "c"], 0) == ["a", "b", "c"]
    assert rotate(["a", "b", "c"], 1) == ["b", "c", "a"]
    assert rotate(["a", "b", "c"], 4) == ["b", "c", "a"]
    assert rotate([], 2) == []


# --- reading the outputs ------------------------------------------------------------------------


def test_refchecker_errors_and_not_found_flag_warnings_do_not() -> None:
    mapped = map_refchecker(fixture("refchecker_report.json"), entries(10))
    assert outcomes(mapped) == {
        "probe01": FLAGGED,  # not found; seven checkers answered
        "probe02": FLAGGED,  # DOI error beside a venue warning
        "probe03": FLAGGED,  # not found by the checkers that answered
        "probe04": FLAGGED,  # likely hallucinated
        "probe05": FLAGGED,  # author error
        "probe06": NOT_FLAGGED,  # venue warning only
        "probe07": NOT_FLAGGED,  # year warning and a note
        "probe08": NOT_FLAGGED,  # no record: verified
        "probe09": NOT_FLAGGED,
        "probe10": UNCHECKED,  # every checker failed
    }
    assert "hallucination:LIKELY" in mapped["probe05"].signals
    assert mapped["probe06"].signals == ()
    assert mapped["probe06"].context == ("warning:venue",)
    assert mapped["probe10"].signals == (
        "error:unverified:no-checker-answered",
        "failed:Semantic Scholar",
        "failed:DBLP",
    )
    assert "failed:DBLP" in mapped["probe01"].signals


def test_refchecker_verified_via_url_is_not_flagged_and_its_own_failures_are_unchecked() -> None:
    report = {
        "records": [
            {
                "original_reference": {"bibtex_key": "probe01"},
                "_original_errors": [
                    {
                        "error_type": "unverified",
                        "error_details": "Paper not verified but URL references paper: https://x.org",
                    }
                ],
            },
            {
                "original_reference": {"bibtex_key": "probe02"},
                "_original_errors": [
                    {"error_type": "processing_failed", "error_details": "Internal error"}
                ],
            },
        ],
        "summary": {"total_references_processed": 3},
    }
    mapped = map_refchecker(json.dumps(report), entries(3))
    assert outcomes(mapped) == {
        "probe01": NOT_FLAGGED,
        "probe02": UNCHECKED,
        "probe03": NOT_FLAGGED,
    }
    assert mapped["probe01"].context == ("error:unverified:url-references-paper",)
    assert mapped["probe02"].signals == ("error:processing_failed",)


def test_hallucinator_not_found_that_no_database_answered_is_unchecked() -> None:
    def reference(index: int, results: list[tuple[str, str]]) -> dict[str, object]:
        return {
            "index": index,
            "title": list(TITLES.values())[index],
            "status": "not_found",
            "effective_status": "not_found",
            "failed_dbs": [],
            "db_results": [{"db": db, "status": status} for db, status in results],
        }

    report = [
        {
            "filename": "probe.bib",
            "references": [
                reference(0, [("arXiv", "skipped"), ("DBLP", "error"), ("Standards", "no_match")]),
                reference(1, [("CrossRef", "no_match"), ("DBLP", "error")]),
            ],
        }
    ]
    mapped = map_hallucinator(json.dumps(report), entries(2))
    assert outcomes(mapped) == {"probe01": UNCHECKED, "probe02": FLAGGED}


def test_citevet_cant_check_counts_as_not_flagged_once_a_source_answered() -> None:
    def result(key: str, verdict: str, attempts: list[tuple[str, str]]) -> dict[str, object]:
        return {
            "reference": {"key": key},
            "verdict": verdict,
            "attempts": [{"source": source, "status": status} for source, status in attempts],
        }

    report = {
        "results": [
            result("probe01", "cant_check", [("crossref", "no_match"), ("dblp", "unavailable")]),
            result("probe02", "cant_check", []),
            result("probe03", "incomplete", [("crossref", "error")]),
        ]
    }
    mapped = compare_tools.map_citevet(json.dumps(report), entries(3))
    assert outcomes(mapped) == {"probe01": NOT_FLAGGED, "probe02": UNCHECKED, "probe03": UNCHECKED}
    assert mapped["probe01"].signals == ("verdict:cant_check", "searched", "failed:dblp")


def test_a_dataset_in_two_files_is_read_from_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compare_tools, "COMPARE_DIR", tmp_path)
    first, second, third = entries(3)
    prepared = compare_tools.PreparedFile(
        dataset="real",
        seed=0,
        sha256="a",
        part_sha256=["b"],
        entries=[first, second.model_copy(update={"part": 2}), third],
    )
    folder = tmp_path / "out" / "citevet"
    folder.mkdir(parents=True)
    report = {"results": [{"reference": {"key": "probe01"}, "verdict": "verified"}]}
    (folder / "real.json").write_text(json.dumps(report), encoding="utf-8")
    report = {"results": [{"reference": {"key": "probe02"}, "verdict": "not_found"}]}
    (folder / "real.part2.json").write_text(json.dumps(report), encoding="utf-8")
    mapped, _, _ = compare_tools.map_files("citevet", "real", prepared, [0, 1])
    assert list(mapped) == ["probe01", "probe02", "probe03"]
    assert outcomes(mapped) == {"probe01": NOT_FLAGGED, "probe02": FLAGGED, "probe03": UNCHECKED}
    assert compare_tools.bib_path("real", 2) == tmp_path / "real.part2.bib"


def test_empty_cache_removes_what_a_tool_keeps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compare_tools, "TOOLS_DIR", tmp_path)
    folder = tmp_path / "hallucinator"
    (folder / "home" / ".config").mkdir(parents=True)
    (folder / "home" / ".config" / "x").write_text("x")
    (folder / "bin").mkdir()
    (folder / "bin" / "hallucinator-cli").write_text("program")
    for name in ("cache.sqlite3", "cache.sqlite3-wal", "cache.sqlite3-shm"):
        (folder / name).write_text("cached")
    compare_tools.empty_cache("hallucinator")
    assert sorted(path.name for path in folder.iterdir()) == ["bin", "home"]
    assert list((folder / "home").iterdir()) == []


def test_refchecker_entries_missing_from_a_short_report_are_unchecked() -> None:
    mapped = map_refchecker(fixture("refchecker_report.json"), entries(11))
    assert mapped["probe11"].outcome == UNCHECKED
    assert mapped["probe08"].outcome == UNCHECKED
    assert mapped["probe01"].outcome == FLAGGED


def test_refchecker_skips_entries_whose_title_repeats_an_earlier_one() -> None:
    entries_ = entries(10)
    entries_[8] = entries_[8].model_copy(update={"title": TITLES["probe06"].upper()})
    assert compare_tools.refchecker_checked(entries_) == {
        entry.key for entry in entries_ if entry.key != "probe09"
    }
    report = json.loads(fixture("refchecker_report.json"))
    report["summary"]["total_references_processed"] = 9
    mapped = map_refchecker(json.dumps(report), entries_)
    assert mapped["probe09"] == compare_tools.Mapped(UNCHECKED, ("skipped:repeated-title",))
    assert mapped["probe08"].outcome == NOT_FLAGGED
    assert mapped["probe06"].outcome == NOT_FLAGGED
    assert mapped["probe10"].outcome == UNCHECKED


def test_refchecker_marks_author_count_mismatches() -> None:
    report = {
        "summary": {"total_references_processed": 1},
        "records": [
            {
                "original_reference": {"bibtex_key": "probe01"},
                "error_type": "author",
                "_original_errors": [
                    {
                        "error_type": "author",
                        "error_details": "Author count mismatch: 2 cited vs 4 correct:\n"
                        "       cited:  A. One, B. Two",
                    }
                ],
            }
        ],
    }
    mapped = map_refchecker(json.dumps(report), entries(1))
    assert mapped["probe01"] == compare_tools.Mapped(
        FLAGGED, ("error:author", "error:author:count-mismatch")
    )


def test_refchecker_without_original_errors_reads_the_record_type() -> None:
    report = {
        "summary": {"total_references_processed": 1},
        "records": [
            {
                "original_reference": {"bibtex_key": "probe01"},
                "error_type": "unverified",
                "error_details": "Paper not found by any checker; no match in CrossRef",
            }
        ],
    }
    mapped = map_refchecker(json.dumps(report), entries(1))
    assert mapped["probe01"] == compare_tools.Mapped(FLAGGED, ("error:unverified",))


def test_hallucinator_statuses() -> None:
    mapped = map_hallucinator(fixture("hallucinator_report.json"), entries())
    assert outcomes(mapped) == {
        "probe01": FLAGGED,
        "probe02": FLAGGED,  # DOI mismatch
        "probe03": FLAGGED,
        "probe04": FLAGGED,
        "probe05": FLAGGED,
        "probe06": NOT_FLAGGED,
        "probe07": FLAGGED,
        "probe08": NOT_FLAGGED,
        "probe09": NOT_FLAGGED,
        "probe10": UNCHECKED,  # skipped
        "probe11": UNCHECKED,  # every database lookup failed
    }
    assert mapped["probe11"].signals == (
        "status:not_found",
        "failed:CrossRef",
        "failed:DBLP",
        "failed:Semantic Scholar",
        "no-lookup-answered",
    )
    assert mapped["probe06"].signals == ("status:verified",)


def test_hallucinator_positions_are_checked_against_titles() -> None:
    report = json.loads(fixture("hallucinator_report.json"))
    references = report[0]["references"]
    for reference in references:
        if reference["title"] == TITLES["probe06"]:
            reference["index"] = 0  # the position of another entry: the title decides
        if reference["title"] == TITLES["probe01"]:
            reference["index"] = 99
    del references[-1]
    mapped = map_hallucinator(json.dumps(report), entries())
    assert mapped["probe06"].outcome == NOT_FLAGGED
    assert mapped["probe01"].outcome == FLAGGED
    assert mapped["probe11"] == compare_tools.Mapped(UNCHECKED, ("not-in-report",))


def test_check_hallucinations_rules() -> None:
    mapped = map_check_hallucinations(fixture("check_hallucinations_findings.json"), entries())
    assert outcomes(mapped) == {
        "probe01": FLAGGED,  # not-found
        "probe02": FLAGGED,  # doi-not-found beside an unchecked lookup
        "probe03": UNCHECKED,
        "probe04": UNCHECKED,
        "probe05": FLAGGED,  # authors-mismatch
        "probe06": UNCHECKED,
        "probe07": UNCHECKED,
        "probe08": NOT_FLAGGED,  # no finding: confirmed
        "probe09": NOT_FLAGGED,
        "probe10": UNCHECKED,  # unparsed, located by its line
        "probe11": UNCHECKED,  # no-url
    }
    assert mapped["probe02"].signals == ("rule:doi-not-found", "failed:Semantic Scholar")
    assert mapped["probe02"].context == ("rule:unchecked",)


def test_citevet_verdicts() -> None:
    mapped = map_citevet(fixture("citevet_report.json"), entries(9))
    assert outcomes(mapped) == {
        "probe01": FLAGGED,
        "probe02": FLAGGED,
        "probe03": UNCHECKED,  # incomplete
        "probe04": FLAGGED,
        "probe05": FLAGGED,
        "probe06": FLAGGED,
        "probe07": FLAGGED,
        "probe08": NOT_FLAGGED,
        "probe09": UNCHECKED,  # no result
    }
    assert mapped["probe07"].signals == ("verdict:mismatch", "major:year")


@pytest.mark.parametrize(
    ("tool", "text", "exit_code", "timed_out", "reason"),
    [
        ("refchecker", "{}", 0, True, "run:timed-out"),
        ("hallucinator", None, 0, False, "run:no-report"),
        ("citevet", "  ", 1, False, "run:no-report"),
        ("check_hallucinations", "[]", 2, False, "run:exit-2"),
        ("refchecker", "Traceback (most recent call last)", 1, False, "run:unreadable-report"),
        ("check_hallucinations", '{"not": "a list"}', 1, False, "run:unreadable-report"),
    ],
)
def test_failed_runs_leave_every_entry_unchecked(
    tool: str, text: str | None, exit_code: int, timed_out: bool, reason: str
) -> None:
    mapped = map_output(tool, text, entries(3), exit_code=exit_code, timed_out=timed_out)
    assert set(mapped.values()) == {compare_tools.Mapped(UNCHECKED, (reason,))}


def test_a_clean_check_hallucinations_run_confirms_every_entry() -> None:
    mapped = map_output("check_hallucinations", "[]\n", entries(3), exit_code=0)
    assert set(outcomes(mapped).values()) == {NOT_FLAGGED}


def test_request_counts_per_tool() -> None:
    hallucinator = request_counts("hallucinator", fixture("hallucinator_report.json"))
    assert hallucinator["Semantic Scholar: rate_limited"] == 6
    assert hallucinator["CrossRef: timeout"] == 1
    refchecker = request_counts(
        "refchecker", fixture("refchecker_report.json"), "HTTP 429 Too Many Requests\nok\n"
    )
    assert refchecker["checker failure: DBLP API request failed"] == 3
    assert refchecker["checker failure: Semantic Scholar API failed: rate_limited_or_timeout"] == 2
    assert refchecker["log lines about rate limits"] == 1
    checker = request_counts("check_hallucinations", fixture("check_hallucinations_findings.json"))
    assert checker == {"Semantic Scholar: HTTP 429": 5}
    citevet = request_counts("citevet", fixture("citevet_report.json"))
    assert citevet == {
        "crossref: cache hits": 11,
        "crossref: requests": 2,
        "dblp: errors": 1,
        "dblp: requests": 1,
    }
    assert request_counts("citevet", "not json") == {}
    assert unavailable_sources("citevet", fixture("citevet_report.json")) == [
        "dblp: answered with a non-data page (likely a bot check)"
    ]


# --- results files ------------------------------------------------------------------------------


def test_compare_lines_round_trip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(compare_tools, "RESULTS", tmp_path)
    _, prepared = prepare_dataset("check_hallucinations", 47)
    mapped = {entry.key: compare_tools.Mapped(NOT_FLAGGED) for entry in prepared.entries}
    lines = compare_tools.compare_lines("citevet", "check_hallucinations", prepared.entries, mapped)
    assert {line.label for line in lines} == {"real", "problem"}
    compare_tools.write_compare_lines("1.0.0", "citevet", "check_hallucinations", lines)
    other = lines[0].model_copy(update={"dataset": "seeded", "key": "seeded001"})
    compare_tools.write_compare_lines("1.0.0", "citevet", "seeded", [other])
    path = compare_tools.results_path("1.0.0", "citevet")
    assert path == tmp_path / "1.0.0" / "compare_citevet.jsonl"
    stored = compare_tools.read_compare_lines(path)
    assert [line.dataset for line in stored] == ["check_hallucinations"] * 47 + ["seeded"]
    compare_tools.write_compare_lines("1.0.0", "citevet", "check_hallucinations", lines[:2])
    assert len(compare_tools.read_compare_lines(path)) == 3


# --- metrics ------------------------------------------------------------------------------------


def line(
    item_id: str,
    outcome: str,
    *,
    label: str = "real",
    tool: str = "citevet",
    dataset: str = "real",
    fault: str | None = None,
    signals: tuple[str, ...] = (),
) -> CompareLine:
    return CompareLine.model_validate(
        {
            "id": item_id,
            "dataset": dataset,
            "label": label,
            "fault": fault,
            "tool": tool,
            "key": item_id.split(":")[-1],
            "outcome": outcome,
            "signals": list(signals),
        }
    )


def test_scores_leave_unchecked_entries_out_of_the_rates() -> None:
    entries_ = [
        Judged("p1", True, FLAGGED),
        Judged("p2", True, FLAGGED),
        Judged("p3", True, NOT_FLAGGED),
        Judged("p4", True, UNCHECKED),
        Judged("r1", False, FLAGGED),
        Judged("r2", False, NOT_FLAGGED),
        Judged("r3", False, NOT_FLAGGED),
        Judged("r4", False, UNCHECKED),
    ]
    result = scores(entries_)
    assert (result.flagged, result.not_flagged, result.unchecked) == (3, 3, 2)
    assert result.recall is not None
    assert (result.recall.k, result.recall.n) == (2, 3)
    assert result.false_alarms is not None
    assert (result.false_alarms.k, result.false_alarms.n) == (1, 3)
    assert result.unchecked_share.rate == pytest.approx(0.25)
    assert result.confusion is not None
    assert (result.confusion.tp, result.confusion.fp, result.confusion.tn, result.confusion.fn) == (
        2,
        1,
        2,
        1,
    )
    assert result.confusion.f1 == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    assert result.flagged_of_all_problems is not None
    assert (result.flagged_of_all_problems.k, result.flagged_of_all_problems.n) == (2, 4)
    low, high = wilson(2, 3) or (0.0, 0.0)
    assert result.recall.low == pytest.approx(low)
    assert result.recall.high == pytest.approx(high)


def test_scores_of_problems_only_have_no_false_alarms_or_confusion() -> None:
    result = scores([Judged("p1", True, FLAGGED), Judged("p2", True, UNCHECKED)])
    assert result.false_alarms is None
    assert result.confusion is None
    assert result.recall is not None
    assert (result.recall.k, result.recall.n) == (1, 1)


def test_judge_applies_the_adjudication_decisions() -> None:
    lines = [
        line("real:a", FLAGGED),
        line("real:b", FLAGGED),
        line("real:c", NOT_FLAGGED),
        line("seeded:d", FLAGGED, label="problem"),
    ]
    decisions = {"real:a": "citation_error", "real:b": "tool_error", "real:c": "unclear"}
    judged, became, left = judge(lines, decisions)
    assert (became, left) == (1, 1)
    assert [(entry.id, entry.is_problem) for entry in judged] == [
        ("real:a", True),
        ("real:b", False),
        ("seeded:d", True),
    ]
    raw, became, left = judge(lines)
    assert (became, left) == (0, 0)
    assert [entry.is_problem for entry in raw] == [False, False, False, True]


def test_group_scores_count_pending_flags_and_faults() -> None:
    lines = [
        line("real:a", FLAGGED, tool="refchecker"),
        line("real:b", FLAGGED, tool="refchecker"),
        line("real:c", NOT_FLAGGED, tool="refchecker"),
        line("seeded:y1", FLAGGED, label="problem", fault="wrong_year", tool="refchecker"),
        line("seeded:y2", UNCHECKED, label="problem", fault="wrong_year", tool="refchecker"),
        line("seeded:i1", NOT_FLAGGED, label="problem", fault="invented", tool="refchecker"),
    ]
    lines[1] = line(
        "real:b", FLAGGED, tool="refchecker", signals=("error:unverified", "failed:DBLP")
    )
    lines[4] = line(
        "seeded:y2",
        UNCHECKED,
        label="problem",
        fault="wrong_year",
        tool="refchecker",
        signals=("failed:Semantic Scholar",),
    )
    group = group_scores("refchecker", ALL, lines, {"real:a": "tool_error"}, seconds=12.0)
    assert group.flagged_with_failures == 1
    assert group.failures_behind_flags == {"DBLP": 1}
    assert group.real_flag_signals == {"error:unverified": 1}
    assert group.unchecked_signals == {}
    assert compare_tables.failed_sources(lines[4]) == ["Semantic Scholar"]
    assert group.pending == 1
    assert (group.by_fault["wrong_year"].k, group.by_fault["wrong_year"].n) == (1, 1)
    assert group.unchecked_by_fault == {"invented": 0, "wrong_year": 1}
    assert group.seconds_per_entry == pytest.approx(2.0)
    assert group.raw.false_alarms is not None
    assert group.raw.false_alarms.k == 2


def run(tool: str, dataset: str, seconds: float, requests: dict[str, int] | None = None) -> ToolRun:
    moment = datetime(2026, 12, 4, 7, 0, tzinfo=UTC)
    return ToolRun(
        tool=tool,
        dataset=dataset,
        started=moment,
        finished=moment,
        seconds=seconds,
        entries=2,
        exit_code=0,
        requests=requests or {},
    )


def sample_lines() -> list[CompareLine]:
    lines: list[CompareLine] = []
    for tool, outcomes_ in (
        ("refchecker", (FLAGGED, FLAGGED, FLAGGED, NOT_FLAGGED)),
        ("citevet", (FLAGGED, NOT_FLAGGED, UNCHECKED, FLAGGED)),
    ):
        lines += [
            line("real:a", outcomes_[0], tool=tool),
            line("real:b", outcomes_[1], tool=tool),
            line("seeded:c", outcomes_[2], tool=tool, label="problem", dataset="seeded"),
            line("seeded:d", outcomes_[3], tool=tool, label="problem", dataset="seeded"),
        ]
    return lines


def sample_meta() -> CompareMeta:
    meta = CompareMeta(version="1.0.0")
    meta.runs = [
        run("citevet", "real", 1.0, {"crossref: cache hits": 9, "crossref: requests": 1}),
        run("citevet", "seeded", 3.0),
        run("refchecker", "real", 10.0, {"checker failure: DBLP API request failed": 2}),
        run("refchecker", "seeded", 14.0),
    ]
    meta.tools = {
        tool: compare_tools.ToolInfo(
            label=TOOLS[tool].label,
            package=TOOLS[tool].package,
            version=TOOLS[tool].version,
            installed=TOOLS[tool].version,
            licence=TOOLS[tool].licence,
            url=TOOLS[tool].url,
            install=TOOLS[tool].install,
            settings=TOOLS[tool].settings,
            notes=["a note"] if tool == "refchecker" else [],
        )
        for tool in ("citevet", "refchecker")
    }
    return meta


def test_compute_pools_datasets_and_orders_tools() -> None:
    metrics = compute(
        sample_lines(),
        version="1.0.0",
        decisions={"real:a": "citation_error", "other:z": "tool_error"},
        meta=sample_meta(),
    )
    assert metrics.tools == ["citevet", "refchecker"]
    assert metrics.datasets == ["real", "seeded"]
    assert metrics.adjudications == {"citation_error": 1}
    pooled = metrics.groups["citevet"][ALL]
    assert pooled.raw.entries == 4
    assert pooled.raw.recall is not None
    assert (pooled.raw.recall.k, pooled.raw.recall.n) == (1, 1)
    assert pooled.adjudicated.recall is not None
    assert (pooled.adjudicated.recall.k, pooled.adjudicated.recall.n) == (2, 2)
    assert pooled.seconds == pytest.approx(4.0)
    assert pooled.seconds_per_entry == pytest.approx(1.0)
    refchecker = metrics.groups["refchecker"]
    assert refchecker["real"].raw.false_alarms is not None
    assert refchecker["real"].raw.false_alarms.rate == pytest.approx(1.0)
    assert refchecker["real"].pending == 1
    assert refchecker[ALL].adjudicated.confusion is not None


def test_seconds_are_unknown_when_a_run_is_missing() -> None:
    meta = sample_meta()
    meta.runs = meta.runs[:3]
    metrics = compute(sample_lines(), version="1.0.0", meta=meta)
    assert metrics.groups["refchecker"]["seeded"].seconds is None
    assert metrics.groups["refchecker"][ALL].seconds is None


def test_markdown_holds_the_readme_table_conditions_and_caveats() -> None:
    meta = sample_meta()
    metrics = compute(sample_lines(), version="1.0.0", meta=meta)
    table = readme_table(metrics, meta)
    assert table.splitlines()[0].startswith("| Tool | Version | Recall (95% CI)")
    assert "| CiteVet |" in table
    assert "| RefChecker | 3.1.17 |" in table
    text = render_markdown(metrics, meta)
    assert "## Per dataset" in text
    assert "### Runs" in text
    assert "- RefChecker: a note" in text
    assert "CiteVet answered 9 of its 10 lookups (90.0%) from its cache" in text
    assert "checker failure: DBLP API request failed 2" in text
    assert "## Flags that came with failed lookups" in text
    assert "## What decided the outcomes" in text
    assert "## Recall per fault type" not in text


def test_headline_table_uses_the_same_labels_for_every_tool() -> None:
    decisions = {"real:a": "citation_error"}
    metrics = compute(sample_lines(), version="1.0.0", decisions=decisions, meta=sample_meta())
    header = readme_table(metrics).splitlines()[0]
    assert "| Precision | F1 |" in header
    assert "adjudicated" not in header
    citevet = metrics.groups["citevet"][ALL]
    assert citevet.raw.confusion is not None
    assert citevet.adjudicated.confusion is not None
    assert citevet.raw.confusion.f1 == pytest.approx(2 / 3)
    assert citevet.adjudicated.confusion.f1 == pytest.approx(1.0)
    row = next(line for line in readme_table(metrics).splitlines() if "| CiteVet |" in line)
    assert "| 0.67 |" in row
    adjudicated = adjudicated_table(metrics)
    assert "| CiteVet | 1 | 0 |" in adjudicated
    text = render_markdown(metrics, sample_meta())
    assert "## With the adjudication sheet" in text
    assert text.index("## Results, all datasets pooled") < text.index("## With the adjudication")


def test_replaced_runs_are_listed_apart_and_not_scored() -> None:
    meta = sample_meta()
    old = run("citevet", "real", 99.0)
    old.command = ["python", "-m", "citevet", "check", "old.bib", "--cache-path", "shared"]
    meta.runs.insert(0, old)
    for entry in meta.runs[1:]:
        entry.command = ["python", "-m", entry.tool, "real.bib"]
    assert meta.scored_runs() == meta.runs[1:]
    assert meta.replaced_runs() == [old]
    metrics = compute(sample_lines(), version="1.0.0", meta=meta)
    assert metrics.groups["citevet"]["real"].seconds == pytest.approx(1.0)
    table = runs_table(meta)
    assert len(table.splitlines()) == 2 + len(meta.runs) - 1
    assert "1 min 39 s" not in table
    assert all("old.bib" not in line for line in commands_list(meta, ["citevet"]))
    text = render_markdown(metrics, meta)
    assert "Runs replaced by a later run of the same tool on the same dataset" in text
    assert "CiteVet on real, 2026-12-04 07:00 UTC" in text


def test_order_line_follows_the_scored_runs() -> None:
    meta = sample_meta()
    text = render_markdown(compute(sample_lines(), version="1.0.0", meta=meta), meta)
    assert "each dataset's runs one after the other" not in text
    assert "on each dataset in the order they ran: real: CiteVet, RefChecker; seeded:" in text
    assert "some of these runs were made again after runs on other datasets" in text
    meta.runs = [meta.runs[2], meta.runs[0], meta.runs[1], meta.runs[3]]
    text = render_markdown(compute(sample_lines(), version="1.0.0", meta=meta), meta)
    assert (
        "each dataset's runs one after the other, the tools in this order: "
        "real: RefChecker, CiteVet; seeded: CiteVet, RefChecker (table below)."
    ) in text


def test_runs_table_shows_every_file_and_the_cache() -> None:
    meta = sample_meta()
    meta.runs[0].exit_codes = [1, 0]
    meta.runs[1].cache = "emptied"
    meta.runs[2].exit_code = None
    meta.runs[2].timed_out = True
    table = runs_table(meta)
    assert "| Cache | Exit status |" in table.splitlines()[0]
    assert "| real | kept | 1, 0 |" in table
    assert "| seeded | emptied | 0 |" in table
    assert "| real | kept | timed out |" in table
    text = render_markdown(compute(sample_lines(), version="1.0.0", meta=meta), meta)
    assert "unless the run table marks the run `emptied`" in text
    for entry in meta.runs:
        entry.cache = "emptied"
    text = render_markdown(compute(sample_lines(), version="1.0.0", meta=meta), meta)
    assert "Every scored run started with the tool's cache emptied." in text


def test_a_tool_leaving_many_entries_unchecked_gets_a_caveat() -> None:
    meta = sample_meta()
    text = render_markdown(compute(sample_lines(), version="1.0.0", meta=meta), meta)
    assert (
        "Many entries left unchecked: CiteVet 1 of 4 (25.0%), so its rates rest on the other 3."
    ) in text
    assert "RefChecker 0 of" not in text
    lines = [entry for entry in sample_lines() if entry.outcome != UNCHECKED]
    text = render_markdown(compute(lines, version="1.0.0", meta=meta), meta)
    assert "Many entries left unchecked" not in text


def test_a_source_unavailable_in_several_files_of_a_run_is_listed_once() -> None:
    meta = sample_meta()
    meta.runs[0].unavailable = ["dblp: bot check", "dblp: bot check", "arxiv: HTTP 429"]
    meta.runs[1].unavailable = ["dblp: bot check"]
    (citevet,) = (
        entry for entry in compare_tables.requests_list(meta, ["citevet"]) if "CiteVet" in entry
    )
    assert citevet.endswith(
        "unavailable during the run: real: dblp: bot check; real: arxiv: HTTP 429; "
        "seeded: dblp: bot check."
    )


def test_commands_generalise_only_the_dataset_file_names() -> None:
    meta = sample_meta()
    meta.runs[0].command = [
        "python",
        "-m",
        "citevet",
        "check",
        "bench/.cache/compare/real.bib",
        "--output",
        "out/citevet/real.part2.json",
        "--cache-path",
        "bench/.cache/real-cache/real.sqlite3",
    ]
    [shown] = commands_list(meta, ["citevet"])
    assert "bench/.cache/compare/<dataset>.bib" in shown
    assert "out/citevet/<dataset>.part2.json" in shown
    assert "bench/.cache/real-cache/real.sqlite3" in shown


def test_results_must_cover_the_same_entries() -> None:
    lines = sample_lines()
    check_coverage(lines)
    with pytest.raises(compare_tools.BenchError, match="RefChecker lacks 1"):
        check_coverage(
            [entry for entry in lines if entry.id != "seeded:d" or entry.tool != "refchecker"]
        )


def test_a_tool_s_own_corpus_gets_a_table_without_it() -> None:
    lines = sample_lines()
    for tool in ("citevet", "refchecker"):
        lines.append(
            line(
                "check_hallucinations:e",
                FLAGGED,
                tool=tool,
                label="problem",
                dataset="check_hallucinations",
            )
        )
    meta = sample_meta()
    meta.runs += [
        run("citevet", "check_hallucinations", 2.0),
        run("refchecker", "check_hallucinations", 2.0),
    ]
    metrics = compute(lines, version="1.0.0", meta=meta)
    assert metrics.groups["citevet"][ALL].raw.entries == 5
    assert metrics.groups["citevet"][WITHOUT_OWN].raw.entries == 4
    assert metrics.groups["citevet"][WITHOUT_OWN].seconds == pytest.approx(4.0)
    text = render_markdown(metrics, meta)
    assert "checked the same 5 BibTeX entries from three datasets" in text
    assert "## Results without `check_hallucinations`" in text
    assert "check-hallucinations's own regression corpus" not in text
    assert "`check_hallucinations` is check-hallucinations' own regression corpus" in text
    assert "| all but check_hallucinations |" in text
    plain = compute(sample_lines(), version="1.0.0", meta=sample_meta())
    assert WITHOUT_OWN not in plain.groups["citevet"]
    assert "## Results without" not in render_markdown(plain, sample_meta())


def test_write_tables_reads_results_and_adjudications(tmp_path: Path) -> None:
    folder = tmp_path / "1.0.0"
    folder.mkdir()
    for tool in ("citevet", "refchecker"):
        own = [entry for entry in sample_lines() if entry.tool == tool]
        (folder / f"compare_{tool}.jsonl").write_text(
            "".join(entry.model_dump_json() + "\n" for entry in own), encoding="utf-8"
        )
    (folder / "compare_meta.json").write_text(sample_meta().model_dump_json(), encoding="utf-8")
    sheet = tmp_path / "adjudications.csv"
    with sheet.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "decision", "note"])
        writer.writerow(["real:a", "citation_error", ""])
    text = compare_tables.write_tables("1.0.0", results_root=tmp_path, adjudications=sheet)
    assert (folder / "compare.md").read_text(encoding="utf-8") == text
    assert "Head-to-head" in text
    with pytest.raises(compare_tools.BenchError):
        compare_tables.load_lines("0.0.1", tmp_path)


def test_recompute_rebuilds_the_head_to_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "1.0.0"
    folder.mkdir()
    for tool in ("citevet", "refchecker"):
        own = [entry for entry in sample_lines() if entry.tool == tool]
        (folder / f"compare_{tool}.jsonl").write_text(
            "".join(entry.model_dump_json() + "\n" for entry in own), encoding="utf-8"
        )
    (folder / "compare_meta.json").write_text(sample_meta().model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(recompute, "RESULTS", tmp_path)
    assert recompute.recompute("1.0.0") == ["head-to-head"]
    assert "Head-to-head" in (folder / "compare.md").read_text(encoding="utf-8")


def test_recompute_stops_with_an_error_on_results_it_cannot_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    folder = tmp_path / "1.0.0"
    folder.mkdir()
    for tool in ("citevet", "refchecker"):
        own = [
            entry
            for entry in sample_lines()
            if entry.tool == tool and (tool == "citevet" or entry.id != "real:b")
        ]
        (folder / f"compare_{tool}.jsonl").write_text(
            "".join(entry.model_dump_json() + "\n" for entry in own), encoding="utf-8"
        )
    monkeypatch.setattr(recompute, "RESULTS", tmp_path)
    with caplog.at_level(logging.ERROR):
        assert recompute.main([]) == 2
    assert "do not cover the same entries: RefChecker lacks 1" in caplog.text
    assert not (folder / "compare.md").exists()
