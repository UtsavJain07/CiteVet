from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import pytest
from unit.report.sample import (
    cant_check,
    duplicate,
    incomplete,
    match,
    mismatch,
    not_found,
    pdf_report,
    preprint,
    reference,
    retracted,
    sample_report,
    verified,
    verified_with_note,
)

from citevet.models import CheckResult, Location, Report, Verdict, Work
from citevet.report import github
from citevet.report.github import (
    ANNOTATION_LIMIT,
    Level,
    annotate,
    annotation_level,
    annotation_path,
    escape_data,
    escape_property,
    step_outputs,
    step_summary,
    to_github,
    write_step_files,
)

DEFAULT = frozenset({"not_found", "mismatch"})
# Sets the terminal's window title when printed raw.
RETITLE = "\x1b]2;PWNED\x07"


def parse(command: str) -> tuple[str, dict[str, str], str]:
    """Read a workflow command the way the runner does: name, properties and message, with
    the escaping undone."""
    assert command.startswith("::")
    head, separator, data = command[2:].partition("::")
    assert separator, command
    name, _, listed = head.partition(" ")
    properties: dict[str, str] = {}
    for item in listed.split(",") if listed else []:
        key, _, value = item.partition("=")
        properties[key] = unescape(value, ("%3A", ":"), ("%2C", ","))
    return name, properties, unescape(data)


def unescape(text: str, *extra: tuple[str, str]) -> str:
    for code, char in (("%0D", "\r"), ("%0A", "\n"), *extra, ("%25", "%")):
        text = text.replace(code, char)
    return text


def report_of(*results: CheckResult) -> Report:
    return sample_report().model_copy(update={"results": list(results), "warnings": []})


@pytest.fixture(scope="module")
def output() -> list[str]:
    return to_github(sample_report(), path="refs.bib", fail_on=DEFAULT).splitlines()


# --- escaping ---------------------------------------------------------------------------------


def test_messages_escape_percent_signs_first_then_line_breaks() -> None:
    assert escape_data("100%\r\nnext") == "100%25%0D%0Anext"
    # A literal "%0A" in a title stays text: the runner must not read a line break into it.
    assert escape_data("%0A") == "%250A"
    assert escape_data("a: b, c") == "a: b, c"


def test_properties_also_escape_colons_and_commas() -> None:
    assert escape_property("CiteVet: x, y%\n") == "CiteVet%3A x%2C y%25%0A"


# --- which entries get which annotation --------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "level"),
    [
        (verified, None),
        (verified_with_note, Level.NOTICE),
        (preprint, Level.NOTICE),
        (mismatch, Level.ERROR),
        (not_found, Level.ERROR),
        (retracted, Level.WARNING),
        (duplicate, Level.WARNING),
        (incomplete, Level.WARNING),
        (cant_check, None),
    ],
)
def test_levels_with_the_default_fail_on(
    factory: Callable[[], CheckResult], level: Level | None
) -> None:
    assert annotation_level(factory(), DEFAULT) is level


def test_problems_outside_fail_on_are_warnings() -> None:
    assert annotation_level(mismatch(), frozenset()) is Level.WARNING
    assert annotation_level(not_found(), frozenset()) is Level.WARNING
    assert annotation_level(incomplete(), frozenset({"incomplete"})) is Level.ERROR


def test_flags_named_in_fail_on_are_errors() -> None:
    assert annotation_level(retracted(), frozenset({"retracted"})) is Level.ERROR
    assert annotation_level(verified_with_note(), frozenset({"doi_suggested"})) is Level.ERROR


def test_a_verified_entry_with_only_minor_notes_gets_no_annotation() -> None:
    result = verified_with_note().model_copy(update={"flags": [], "suggested_doi": None})
    assert annotation_level(result, DEFAULT) is None


# --- the commands -------------------------------------------------------------------------------


def test_the_totals_notice_comes_first(output: list[str]) -> None:
    assert output[0] == (
        "::notice title=CiteVet%3A refs.bib::10 references checked: 1 mismatch · 2 not found"
        " · 1 incomplete · 1 can't check · 5 verified; flags: 1 retracted · 1 duplicate"
        " · 1 published version available · 2 DOIs to add; 3 entries matched --fail-on"
        " mismatch,not_found"
    )


def test_errors_come_first_then_warnings_then_notices(output: list[str]) -> None:
    found = [parse(line) for line in output[1:]]
    assert [(name, int(props["line"])) for name, props, _ in found] == [
        ("error", 25),
        ("error", 33),
        ("error", 72),
        ("warning", 41),
        ("warning", 49),
        ("warning", 57),
        ("notice", 9),
        ("notice", 17),
    ]


def test_an_annotation_names_the_file_the_lines_and_the_verdict(output: list[str]) -> None:
    assert output[1] == (
        "::error file=refs.bib,line=25,endLine=31,title=CiteVet%3A Mismatch::"
        "smith2019graph: Matches Semantic Scholar arXiv:1710.10903, but first author John Smith "
        "is not in the record's author list%0AVenue differs: cited CVPR, record ICLR%0A"
        "Evidence: https://www.semanticscholar.org/paper/33998aff64ce51df8dee45989cdca4b6b1329ec4"
    )


def test_messages_add_major_issues_the_summary_does_not_state(output: list[str]) -> None:
    _, _, message = parse(output[1])
    assert "Venue differs: cited CVPR, record ICLR" in message
    assert message.casefold().count("first author john smith") == 1
    # Minor notes stay in the summary report.
    assert "Year differs" not in message
    _, _, missing = parse(output[2])
    assert missing.splitlines() == [
        "nguyen2021quantum: Not found in Crossref, Semantic Scholar or OpenAlex",
        "DOI 10.1234/qgb.2021.001 is not registered",
    ]


def test_flags_show_in_the_title_and_the_message(output: list[str]) -> None:
    _, properties, message = parse(output[4])
    assert properties["title"] == "CiteVet: Verified (retracted, DOI available)"
    assert message.splitlines() == [
        "wakefield1998: Matches Crossref 10.1016/s0140-6736(97)11096-0",
        "Retracted",
        "DOI available: 10.1016/s0140-6736(97)11096-0",
        "Evidence: https://doi.org/10.1016/s0140-6736(97)11096-0",
    ]
    _, duplicate_props, duplicate_message = parse(output[5])
    assert duplicate_props["title"] == "CiteVet: Verified (duplicate)"
    assert "Duplicate of lecun2015deep" in duplicate_message.splitlines()
    _, notice_props, notice_message = parse(output[8])
    assert notice_props["title"] == "CiteVet: Verified (published version available)"
    assert "Published version: 10.5555/3295222.3295349" in notice_message


def test_hostile_text_cannot_start_another_workflow_command() -> None:
    result = not_found().model_copy(
        update={
            "reference": reference("key\n::add-mask::secret", 3, "Title"),
            "summary": f"Not found\r\n::stop-commands::x %0A::error::fake {RETITLE}",
        }
    )
    lines = to_github(report_of(result), path="refs.bib", fail_on=DEFAULT).splitlines()

    assert len(lines) == 2
    assert lines[1].startswith("::error file=refs.bib,line=3,")
    assert "\x1b" not in lines[1]
    assert "\x07" not in lines[1]
    _, _, message = parse(lines[1])
    # Each value keeps its words on one line: the runner sees text, not commands.
    assert message.splitlines() == [
        "key ::add-mask::secret: Not found ::stop-commands::x %0A::error::fake ]2;PWNED",
        "DOI 10.1234/qgb.2021.001 is not registered",
    ]


def test_file_names_with_commas_and_colons_stay_one_property() -> None:
    text = to_github(report_of(mismatch()), path="drafts,v2:final/refs.bib", fail_on=DEFAULT)
    name, properties, _ = parse(text.splitlines()[1])
    assert name == "error"
    assert properties["file"] == "drafts,v2:final/refs.bib"
    assert set(properties) == {"file", "line", "endLine", "title"}


def test_file_names_lose_control_characters_and_keep_to_one_line() -> None:
    text = to_github(report_of(mismatch()), path=f"odd\n::error::x{RETITLE}.bib", fail_on=DEFAULT)
    lines = text.splitlines()
    assert len(lines) == 2
    assert "\x1b" not in text
    assert "\x07" not in text
    assert parse(lines[1])[1]["file"] == "odd\n::error::x]2;PWNED.bib"
    assert parse(lines[0])[1]["title"] == "CiteVet: odd\n::error::x]2;PWNED.bib"


def test_long_lines_are_shortened() -> None:
    result = not_found().model_copy(update={"summary": "word " * 400})
    _, _, message = parse(
        to_github(report_of(result), path="a.bib", fail_on=DEFAULT).splitlines()[1]
    )
    assert max(len(line) for line in message.splitlines()) <= 500
    assert message.splitlines()[0].endswith("…")


def test_only_http_evidence_links_are_shown() -> None:
    work = Work(source="crossref", id="x", url="javascript:alert(1)", title="Deep learning")
    result = mismatch().model_copy(update={"match": match(work)})
    text = to_github(report_of(result), path="refs.bib", fail_on=DEFAULT)
    assert "Evidence" not in text
    assert "javascript" not in text


@pytest.mark.parametrize(
    ("line", "end_line", "expected"),
    [(5, 9, (5, 9)), (5, None, (5, 5)), (5, 3, (5, 5)), (5, 5, (5, 5))],
)
def test_end_lines_never_come_before_the_start(
    line: int, end_line: int | None, expected: tuple[int, int]
) -> None:
    ref = reference("key", 1, "Title").model_copy(
        update={"location": Location(file="refs.bib", line=line, end_line=end_line)}
    )
    found = annotate(
        report_of(not_found().model_copy(update={"reference": ref})),
        file="refs.bib",
        fail_on=DEFAULT,
    )
    assert [(item.line, item.end_line) for item in found] == [expected]


def test_entries_without_a_line_are_left_to_the_summary() -> None:
    lines = to_github(pdf_report(), path="paper.pdf", fail_on=DEFAULT).splitlines()
    assert lines == [
        "::notice title=CiteVet%3A paper.pdf::3 references checked: 1 not found · 2 verified;"
        " 1 entry matched --fail-on mismatch,not_found; 1 entry to look at has no line to"
        " annotate (see the job summary)"
    ]


def test_a_located_page_is_not_a_line_of_the_file() -> None:
    ref = reference("key", 1, "Title").model_copy(
        update={"location": Location(file="paper.pdf", line=12, page=3)}
    )
    report = report_of(not_found().model_copy(update={"reference": ref}))
    assert annotate(report, file="paper.pdf", fail_on=DEFAULT) == []


def test_standard_input_has_no_file_to_annotate() -> None:
    report = sample_report().model_copy(update={"input": "<stdin>"})
    lines = to_github(report, path=None, fail_on=DEFAULT).splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("::notice title=CiteVet%3A <stdin>::10 references checked")
    assert lines[0].endswith(
        "; 8 entries to look at have no line to annotate (see the job summary)"
    )


# --- paths --------------------------------------------------------------------------------------


def test_paths_are_relative_to_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "paper").mkdir()
    monkeypatch.chdir(tmp_path / "paper")
    workspace = str(tmp_path)
    assert annotation_path("refs.bib", workspace) == "paper/refs.bib"
    assert annotation_path(tmp_path / "paper" / "refs.bib", workspace) == "paper/refs.bib"
    assert annotation_path("../other/refs.bib", workspace) == "other/refs.bib"


def test_paths_outside_the_workspace_or_without_one_are_kept_as_given(tmp_path: Path) -> None:
    workspace = str(tmp_path / "checkout")
    assert annotation_path("/elsewhere/refs.bib", workspace) == "/elsewhere/refs.bib"
    assert annotation_path(tmp_path / "refs.bib", workspace) == f"{tmp_path.as_posix()}/refs.bib"
    assert annotation_path("./paper/refs.bib") == "paper/refs.bib"
    assert annotation_path("refs.bib", "") == "refs.bib"


# --- the job summary ----------------------------------------------------------------------------


def test_the_summary_is_the_markdown_report_under_the_files_path() -> None:
    text = step_summary(sample_report(), path="paper/refs.bib", fail_on=DEFAULT)
    assert text.startswith("## CiteVet report: paper/refs.bib\n\n**10 references checked**")
    assert text.index("### Needs attention") < text.index("<summary>3 verified entries</summary>")
    assert "**Note:**" not in text
    assert text.endswith("</sub>\n")


def test_the_summary_can_leave_verified_entries_out() -> None:
    text = step_summary(sample_report(), path="refs.bib", fail_on=DEFAULT, show_verified=False)
    assert "<details>" not in text
    assert "3 verified entries not shown." in text


def test_the_summary_says_when_github_will_not_show_every_annotation() -> None:
    results = [
        not_found().model_copy(
            update={"reference": reference(f"ref{number}", number * 10, f"Title {number}")}
        )
        for number in range(1, ANNOTATION_LIMIT + 3)
    ]
    text = step_summary(report_of(*results), path="refs.bib", fail_on=DEFAULT)
    assert (
        "**Note:** GitHub shows at most 10 annotations of each level per step, and this check "
        "raised 12 errors. Every entry is in the report above, and every annotation is in the "
        "step's log."
    ) in text
    assert "12 errors" not in step_summary(report_of(*results[:10]), path="a.bib", fail_on=DEFAULT)


def test_the_summary_says_which_entries_could_not_be_annotated() -> None:
    text = step_summary(pdf_report(), path="paper.pdf", fail_on=DEFAULT)
    assert (
        "**Note:** 1 entry to look at has no line in a file to annotate (references read from a "
        "PDF or from standard input); the report above lists them."
    ) in text


def test_step_outputs_count_references_and_problems() -> None:
    assert step_outputs(sample_report(), fail_on=DEFAULT) == {"checked": 10, "problems": 3}
    assert step_outputs(sample_report(), fail_on=frozenset()) == {"checked": 10, "problems": 0}


# --- the runner's files ---------------------------------------------------------------------------


def runner_files(tmp_path: Path) -> dict[str, str]:
    return {
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_WORKSPACE": str(tmp_path),
    }


def test_the_summary_and_outputs_are_appended_never_overwritten(tmp_path: Path) -> None:
    environ = runner_files(tmp_path)
    summary = tmp_path / "summary.md"
    summary.write_text("# Build\n\nAll good.\n", encoding="utf-8")
    (tmp_path / "output").write_text("earlier=1\n", encoding="utf-8")

    write_step_files(sample_report(), path="refs.bib", fail_on=DEFAULT, environ=environ)
    write_step_files(sample_report(), path="more.bib", fail_on=DEFAULT, environ=environ)

    text = summary.read_text(encoding="utf-8")
    assert text.startswith("# Build\n\nAll good.\n\n## CiteVet report: refs.bib\n")
    assert "\n\n## CiteVet report: more.bib\n" in text
    assert (tmp_path / "output").read_text(encoding="utf-8") == (
        "earlier=1\nchecked=10\nproblems=3\nchecked=10\nproblems=3\n"
    )


def test_nothing_is_written_outside_github_actions(tmp_path: Path) -> None:
    write_step_files(sample_report(), path="refs.bib", fail_on=DEFAULT, environ={})
    write_step_files(
        sample_report(),
        path="refs.bib",
        fail_on=DEFAULT,
        environ={"GITHUB_STEP_SUMMARY": "", "GITHUB_OUTPUT": ""},
    )
    assert list(tmp_path.iterdir()) == []


def test_a_file_that_cannot_be_written_is_logged_and_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    environ = runner_files(tmp_path) | {"GITHUB_STEP_SUMMARY": str(tmp_path)}
    with caplog.at_level(logging.WARNING, logger="citevet.report.github"):
        write_step_files(sample_report(), path="refs.bib", fail_on=DEFAULT, environ=environ)
    assert "Could not write the job summary" in caplog.text
    assert (tmp_path / "output").read_text(encoding="utf-8") == "checked=10\nproblems=3\n"


def test_a_summary_too_large_for_github_is_shortened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environ = runner_files(tmp_path)
    summary = tmp_path / "summary.md"
    problems_only = step_summary(
        sample_report(), path="refs.bib", fail_on=DEFAULT, show_verified=False
    )
    monkeypatch.setattr(github, "SUMMARY_LIMIT", len(problems_only.encode()) + 10)

    write_step_files(sample_report(), path="refs.bib", fail_on=DEFAULT, environ=environ)
    assert summary.read_text(encoding="utf-8") == problems_only

    write_step_files(sample_report(), path="refs.bib", fail_on=DEFAULT, environ=environ)
    rest = summary.read_text(encoding="utf-8")[len(problems_only) :]
    assert rest.startswith("\n## CiteVet report: refs.bib\n\nThe report is too large")
    assert "<details>" not in rest


def test_the_summary_title_falls_back_to_the_report_input() -> None:
    report = sample_report().model_copy(update={"input": "<stdin>"})
    text = step_summary(report, path=None, fail_on=DEFAULT)
    assert text.startswith("## CiteVet report: &lt;stdin&gt;\n")
    assert "**Note:** 8 entries to look at have no line in a file to annotate" in text


def test_verdicts_have_titles_for_every_value() -> None:
    for verdict in Verdict:
        result = not_found().model_copy(update={"verdict": verdict})
        found = annotate(report_of(result), file="refs.bib", fail_on={verdict.value})
        assert found[0].title.startswith("CiteVet: ")
