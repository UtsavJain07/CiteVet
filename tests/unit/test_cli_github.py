"""``citevet check --format github``: annotations on standard output, the job summary and the
step outputs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result
from unit.report.sample import cant_check, incomplete, sample_report

from citevet import api, cli
from citevet.models import Report

BIB = "@article{lecun2015deep,\n  title = {Deep learning},\n  year = {2015}\n}\n"
SECRET = "sk-test-0123456789abcdef"
MISMATCH_ANNOTATION = "::error file={file},line=25,endLine=31,title=CiteVet%3A Mismatch::"


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """No settings or runner files from the environment (the suite itself may run in GitHub
    Actions), no .env from the working copy, and a cache under the test's directory."""
    for name in list(os.environ):
        if name.startswith(("CITEVET_", "GITHUB_")) or name.endswith("_API_KEY"):
            monkeypatch.delenv(name)
    for name in ("CONTACT_EMAIL", "S2_API_KEY", "COLUMNS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache-home"))
    monkeypatch.chdir(tmp_path)


class Lookups:
    """Stands in for the lookups behind ``citevet check``: returns ``report`` for any input."""

    def __init__(self) -> None:
        self.report = sample_report()

    def check(self, *args: Any, **options: Any) -> Report:
        return self.report


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch) -> Lookups:
    fake = Lookups()
    for name in ("check_path", "check_bib_text", "check_text"):
        monkeypatch.setattr(api, name, fake.check)
    return fake


@pytest.fixture
def bib(tmp_path: Path) -> Path:
    path = tmp_path / "refs.bib"
    path.write_text(BIB, encoding="utf-8")
    return path


def invoke(*args: str, env: dict[str, str] | None = None, stdin: str | None = None) -> Result:
    return CliRunner().invoke(cli.app, list(args), env=env, input=stdin)


def runner_env(tmp_path: Path) -> dict[str, str]:
    return {
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
    }


def test_annotations_go_to_standard_output(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", "refs.bib", "--format", "github")

    assert result.exit_code == 1
    lines = result.stdout.splitlines()
    assert lines[0].startswith("::notice title=CiteVet%3A refs.bib::10 references checked: ")
    assert lines[1].startswith(MISMATCH_ANNOTATION.format(file="refs.bib"))
    assert len(lines) == 9
    assert all(line.startswith(("::error ", "::warning ", "::notice ")) for line in lines)
    assert "3 entries matched --fail-on mismatch,not_found" in result.stderr


def test_the_format_name_is_case_insensitive(lookups: Lookups, bib: Path) -> None:
    assert invoke("check", "refs.bib", "-f", "GitHub").stdout.startswith("::notice ")


def test_the_file_is_named_as_given_on_the_command_line(lookups: Lookups, tmp_path: Path) -> None:
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "refs.bib").write_text(BIB, encoding="utf-8")

    for given in ("paper/refs.bib", "./paper/refs.bib"):
        result = invoke("check", given, "-f", "github")
        assert MISMATCH_ANNOTATION.format(file="paper/refs.bib") in result.stdout


def test_in_github_actions_the_file_is_named_from_the_workspace(
    lookups: Lookups, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "refs.bib").write_text(BIB, encoding="utf-8")
    monkeypatch.chdir(tmp_path / "paper")
    env = {"GITHUB_WORKSPACE": str(tmp_path)}

    relative = invoke("check", "refs.bib", "-f", "github", env=env)
    absolute = invoke("check", str(tmp_path / "paper" / "refs.bib"), "-f", "github", env=env)

    for result in (relative, absolute):
        assert MISMATCH_ANNOTATION.format(file="paper/refs.bib") in result.stdout


def test_fail_on_none_leaves_warnings_and_exits_with_0(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", "refs.bib", "-f", "github", "--fail-on", "none")

    assert result.exit_code == 0
    assert "::error " not in result.stdout
    assert "::warning file=refs.bib,line=25,endLine=31,title=CiteVet%3A Mismatch::" in (
        result.stdout
    )


def test_the_report_is_appended_to_the_job_summary(
    lookups: Lookups, bib: Path, tmp_path: Path
) -> None:
    summary = tmp_path / "summary.md"
    summary.write_text("Output of an earlier step.\n", encoding="utf-8")

    invoke("check", "refs.bib", "-f", "github", env=runner_env(tmp_path))
    invoke("check", "refs.bib", "-f", "github", env=runner_env(tmp_path))

    text = summary.read_text(encoding="utf-8")
    assert text.startswith("Output of an earlier step.\n\n## CiteVet report: refs.bib\n")
    assert text.count("## CiteVet report: refs.bib") == 2
    first = text.index("### Needs attention")
    assert first < text.index("<summary>3 verified entries</summary>")


def test_only_problems_keeps_verified_entries_out_of_the_summary(
    lookups: Lookups, bib: Path, tmp_path: Path
) -> None:
    invoke("check", "refs.bib", "-f", "github", "--only-problems", env=runner_env(tmp_path))
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "<details>" not in text
    assert "3 verified entries not shown." in text


def test_the_counts_become_step_outputs(lookups: Lookups, bib: Path, tmp_path: Path) -> None:
    invoke("check", "refs.bib", "-f", "github", env=runner_env(tmp_path))
    invoke("check", "refs.bib", "-f", "github", "--fail-on", "none", env=runner_env(tmp_path))
    assert (tmp_path / "output").read_text(encoding="utf-8") == (
        "checked=10\nproblems=3\nchecked=10\nproblems=0\n"
    )


def test_other_formats_leave_the_runner_files_alone(
    lookups: Lookups, bib: Path, tmp_path: Path
) -> None:
    invoke("check", "refs.bib", "-f", "markdown", env=runner_env(tmp_path))
    assert not (tmp_path / "summary.md").exists()
    assert not (tmp_path / "output").exists()


def test_an_unwritable_summary_is_a_warning_not_an_error(
    lookups: Lookups, bib: Path, tmp_path: Path
) -> None:
    env = runner_env(tmp_path) | {"GITHUB_STEP_SUMMARY": str(tmp_path)}
    result = invoke("check", "refs.bib", "-f", "github", env=env)
    assert result.exit_code == 1
    assert "Could not write the job summary" in result.stderr
    assert result.stdout.startswith("::notice ")


def test_a_run_that_reached_no_source_still_reports_to_github(
    lookups: Lookups, bib: Path, tmp_path: Path
) -> None:
    lookups.report = sample_report().model_copy(
        update={"results": [incomplete(), incomplete(), cant_check()]}
    )
    result = invoke("check", "refs.bib", "-f", "github", env=runner_env(tmp_path))
    assert result.exit_code == 2
    assert "nothing was checked" in result.stderr
    assert "::warning file=refs.bib,line=57," in result.stdout
    assert "chen2021survey" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert (tmp_path / "output").read_text(encoding="utf-8") == "checked=3\nproblems=0\n"


def test_standard_input_has_no_file_to_annotate(lookups: Lookups, tmp_path: Path) -> None:
    lookups.report = sample_report().model_copy(update={"input": "<stdin>"})
    result = invoke("check", "-", "-f", "github", stdin=BIB, env=runner_env(tmp_path))
    assert result.stdout.splitlines() == [result.stdout.strip()]
    assert result.stdout.startswith("::notice title=CiteVet%3A <stdin>::")
    assert "## CiteVet report: &lt;stdin&gt;" in (tmp_path / "summary.md").read_text(
        encoding="utf-8"
    )


def test_annotations_can_be_written_to_a_file(lookups: Lookups, bib: Path, tmp_path: Path) -> None:
    result = invoke("check", "refs.bib", "-f", "github", "-o", "annotations.txt")
    assert result.stdout == ""
    text = (tmp_path / "annotations.txt").read_text(encoding="utf-8")
    assert MISMATCH_ANNOTATION.format(file="refs.bib") in text
    assert "Wrote the github report to annotations.txt" in result.stderr


def test_credentials_never_reach_the_annotations_or_the_summary(
    lookups: Lookups, bib: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", SECRET)
    email = "researcher@example.org"
    result = invoke("check", "refs.bib", "-f", "github", "--email", email, env=runner_env(tmp_path))
    written = (tmp_path / "summary.md").read_text(encoding="utf-8")
    written += (tmp_path / "output").read_text(encoding="utf-8")
    for secret in (SECRET, email):
        assert secret not in result.stdout + result.stderr + written


def test_help_lists_the_github_format() -> None:
    help_text = " ".join(invoke("check", "--help").stdout.split())
    assert "github prints annotations for GitHub Actions" in help_text
