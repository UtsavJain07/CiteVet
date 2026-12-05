from __future__ import annotations

import io
import json
import logging
import runpy
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner, Result
from unit.report.sample import (
    all_verified_report,
    cant_check,
    incomplete,
    sample_report,
    verified,
)

from citevet import __version__, api, cli
from citevet.config import ALL_SOURCES, Settings
from citevet.errors import InputError
from citevet.models import Report, RunStats
from citevet.net.cache import EXPIRED_KEPT_FOR, SqliteCache
from citevet.net.types import HttpResponse

BIB = "@article{lecun2015deep,\n  title = {Deep learning},\n  year = {2015}\n}\n"
PASTED = "1. Y. LeCun, Y. Bengio and G. Hinton. Deep learning. Nature, 2015.\n"
SECRET = "sk-test-0123456789abcdef"
GROQ_KEY = "gsk_test_cli_0123456789abcdefghij"
EMAIL = "researcher@example.org"
# Sets the terminal's window title when printed raw.
RETITLE = "\x1b]2;PWNED\x1b\\"
# Every variable Settings reads, so the developer's own environment cannot leak into tests.
ENVIRONMENT = (
    "CITEVET_CONTACT_EMAIL",
    "CONTACT_EMAIL",
    "CITEVET_OPENALEX_API_KEY",
    "OPENALEX_API_KEY",
    "CITEVET_SEMANTIC_SCHOLAR_API_KEY",
    "SEMANTIC_SCHOLAR_API_KEY",
    "S2_API_KEY",
    "CITEVET_USER_AGENT",
    "CITEVET_CACHE_PATH",
    "CITEVET_CACHE",
    "CITEVET_OFFLINE",
    "CITEVET_TIMEOUT",
    "CITEVET_CONCURRENCY",
    "CITEVET_MAX_RETRY_WAIT",
    "CITEVET_SOURCES",
    "CITEVET_LLM",
    "CITEVET_GROQ_API_KEY",
    "GROQ_API_KEY",
    "CITEVET_MAX_LLM_CALLS",
    "COLUMNS",
)


@dataclass
class Lookups:
    """Stands in for ``citevet.api``: returns a prepared report and records each call."""

    report: Report = field(default_factory=sample_report)
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def check_path(
        self,
        path: Any,
        *,
        settings: Settings | None = None,
        on_result: Any = None,
        input_format: str | None = None,
    ) -> Report:
        self.calls.append(
            {
                "function": "check_path",
                "path": Path(path),
                "settings": settings,
                "on_result": on_result,
                "input_format": input_format,
            }
        )
        return self._answer(on_result)

    def check_bib_text(
        self,
        text: str,
        *,
        settings: Settings | None = None,
        input_name: str | None = None,
        on_result: Any = None,
    ) -> Report:
        return self._text("check_bib_text", text, settings, input_name, on_result)

    def check_text(
        self,
        text: str,
        *,
        settings: Settings | None = None,
        input_name: str | None = None,
        on_result: Any = None,
    ) -> Report:
        return self._text("check_text", text, settings, input_name, on_result)

    def check_pdf(
        self,
        path: Any,
        *,
        settings: Settings | None = None,
        input_name: str | None = None,
        on_result: Any = None,
    ) -> Report:
        self.calls.append(
            {
                "function": "check_pdf",
                "path": Path(path),
                "pdf": Path(path).read_bytes(),
                "input_name": input_name,
                "settings": settings,
                "on_result": on_result,
            }
        )
        return self._answer(on_result)

    def _text(
        self,
        function: str,
        text: str,
        settings: Settings | None,
        input_name: str | None,
        on_result: Any,
    ) -> Report:
        self.calls.append(
            {
                "function": function,
                "text": text,
                "input_name": input_name,
                "settings": settings,
                "on_result": on_result,
            }
        )
        return self._answer(on_result)

    @property
    def settings(self) -> Settings:
        settings = self.calls[-1]["settings"]
        assert isinstance(settings, Settings)
        return settings

    def _answer(self, on_result: Any) -> Report:
        if self.error is not None:
            raise self.error
        for done, result in enumerate(self.report.results, start=1):
            if on_result is not None:
                on_result(result, done, len(self.report.results))
        return self.report


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """No credentials, no .env from the working copy, and a cache under the test's directory."""
    for name in ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache-home"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch) -> Lookups:
    fake = Lookups()
    monkeypatch.setattr(api, "check_path", fake.check_path)
    monkeypatch.setattr(api, "check_bib_text", fake.check_bib_text)
    monkeypatch.setattr(api, "check_text", fake.check_text)
    monkeypatch.setattr(api, "check_pdf", fake.check_pdf)
    return fake


@pytest.fixture
def bib(tmp_path: Path) -> Path:
    path = tmp_path / "refs.bib"
    path.write_text(BIB, encoding="utf-8")
    return path


def invoke(*args: str, stdin: str | None = None, env: dict[str, str] | None = None) -> Result:
    return CliRunner().invoke(cli.app, list(args), input=stdin, env=env)


def invoke_bytes(*args: str, stdin: bytes) -> Result:
    return CliRunner().invoke(cli.app, list(args), input=stdin)


def error_line(result: Result) -> str:
    """The single error line a failed command printed."""
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("Error: ")
    return lines[0]


# --- exit status --------------------------------------------------------------------------------


def test_findings_in_the_default_fail_on_list_exit_with_1(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib))
    assert result.exit_code == 1
    assert "smith2019graph" in result.stdout
    assert "3 entries matched --fail-on mismatch,not_found" in result.stderr


def test_a_clean_report_exits_with_0(lookups: Lookups, bib: Path) -> None:
    lookups.report = all_verified_report()
    result = invoke("check", str(bib))
    assert result.exit_code == 0
    assert result.stderr == ""


def test_fail_on_none_never_fails(lookups: Lookups, bib: Path) -> None:
    assert invoke("check", str(bib), "--fail-on", "none").exit_code == 0


@pytest.mark.parametrize(
    ("fail_on", "status"),
    [
        ("retracted", 1),
        ("duplicate", 1),
        ("doi_suggested", 1),
        ("Can't check", 1),
        ("Not-Found , INCOMPLETE", 1),
        ("verified", 1),
    ],
)
def test_fail_on_accepts_verdicts_and_flags_in_any_spelling(
    lookups: Lookups, bib: Path, fail_on: str, status: int
) -> None:
    assert invoke("check", str(bib), "--fail-on", fail_on).exit_code == status


def test_fail_on_flags_only_count_when_present(lookups: Lookups, bib: Path) -> None:
    lookups.report = all_verified_report()
    assert invoke("check", str(bib), "--fail-on", "retracted,incomplete").exit_code == 0


def unreachable_report() -> Report:
    """Every entry that could be checked is incomplete; one is outside database coverage."""
    return sample_report().model_copy(
        update={"results": [incomplete(), incomplete(), cant_check()]}
    )


@pytest.mark.parametrize("fail_on", ["not_found,mismatch", "none", "incomplete"])
def test_a_run_that_reached_no_source_exits_with_2(
    lookups: Lookups, bib: Path, fail_on: str
) -> None:
    lookups.report = unreachable_report()
    result = invoke("check", str(bib), "--fail-on", fail_on)
    assert result.exit_code == 2
    assert error_line(result) == (
        "Error: couldn't reach the scholarly sources; nothing was checked — check the network "
        "connection and run again (--verbose shows each request)"
    )
    # The report is still written, so each entry's attempts can be read.
    assert "chen2021survey" in result.stdout


def test_an_offline_run_with_nothing_cached_points_at_the_cache(
    lookups: Lookups, bib: Path
) -> None:
    lookups.report = unreachable_report()
    result = invoke("check", str(bib), "--offline", "--quiet")
    assert result.exit_code == 2
    line = error_line(result)
    assert line.startswith("Error: couldn't reach the scholarly sources; nothing was checked")
    assert "run once without --offline to fill it" in line


@pytest.mark.parametrize(
    ("results", "status"),
    [
        ([verified(), incomplete()], 0),
        ([cant_check()], 0),
        ([cant_check(), incomplete()], 2),
    ],
)
def test_only_runs_where_every_checkable_entry_is_incomplete_count_as_unreachable(
    lookups: Lookups, bib: Path, results: list[Any], status: int
) -> None:
    lookups.report = sample_report().model_copy(update={"results": results})
    assert invoke("check", str(bib)).exit_code == status


def test_an_offline_check_with_an_empty_cache_exits_with_2(bib: Path, tmp_path: Path) -> None:
    cache = tmp_path / "empty-cache.sqlite3"
    result = invoke("check", str(bib), "--offline", "--cache-path", str(cache), "-f", "json")
    assert result.exit_code == 2
    assert "nothing was checked" in error_line(result)
    assert [entry["verdict"] for entry in json.loads(result.stdout)["results"]] == ["incomplete"]


@pytest.mark.parametrize(
    ("fail_on", "message"),
    [
        ("notfound", "unknown value notfound (did you mean not_found?)"),
        ("bogus", "choose from verified, mismatch, not_found, cant_check, incomplete, retracted"),
        ("none,mismatch", "none cannot be combined with other values"),
        (" , ", "--fail-on needs at least one value"),
    ],
)
def test_bad_fail_on_values_are_usage_errors(
    lookups: Lookups, bib: Path, fail_on: str, message: str
) -> None:
    result = invoke("check", str(bib), "--fail-on", fail_on)
    assert result.exit_code == 2
    assert message in error_line(result)
    assert lookups.calls == []


# --- input ------------------------------------------------------------------------------------


def test_missing_file_is_an_input_error(lookups: Lookups) -> None:
    result = invoke("check", "missing.bib")
    assert result.exit_code == 2
    assert error_line(result) == "Error: missing.bib: no such file"
    assert lookups.calls == []


def test_directory_is_an_input_error(lookups: Lookups, tmp_path: Path) -> None:
    result = invoke("check", str(tmp_path))
    assert result.exit_code == 2
    assert "is a directory" in error_line(result)


def test_input_errors_from_the_lookups_are_reported_on_one_line(
    lookups: Lookups, tmp_path: Path
) -> None:
    lookups.error = InputError("Cannot check notes.txt: only .bib files are supported.")
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")
    result = invoke("check", str(path))
    assert result.exit_code == 2
    assert error_line(result) == "Error: Cannot check notes.txt: only .bib files are supported."
    assert result.stdout == ""


def test_the_file_path_is_passed_to_the_lookups(lookups: Lookups, bib: Path) -> None:
    invoke("check", str(bib))
    assert lookups.calls[0]["path"] == bib


def test_bibtex_can_come_from_standard_input(lookups: Lookups) -> None:
    result = invoke("check", "-", stdin=BIB)
    assert result.exit_code == 1
    assert lookups.calls[0]["text"] == BIB
    assert lookups.calls[0]["input_name"] == "<stdin>"


def test_empty_standard_input_is_an_input_error(lookups: Lookups) -> None:
    lookups.error = InputError("no references found in <stdin>")
    result = invoke("check", "-", stdin="")
    assert result.exit_code == 2
    assert error_line(result) == "Error: no references found in <stdin>"


def test_missing_argument_is_a_usage_error() -> None:
    result = invoke("check")
    assert result.exit_code == 2
    assert "Missing argument 'PATH'" in result.stderr


@pytest.mark.parametrize("name", ["paper.pdf", "refs.txt", "refs.md", "refs.text", "REFS.BIB"])
def test_pdfs_and_reference_lists_are_passed_to_the_lookups(
    lookups: Lookups, tmp_path: Path, name: str
) -> None:
    path = tmp_path / name
    path.write_text(PASTED, encoding="utf-8")

    result = invoke("check", str(path))

    assert result.exit_code == 1
    call = lookups.calls[0]
    assert (call["function"], call["path"], call["input_format"]) == ("check_path", path, None)


def test_the_input_format_can_be_named(lookups: Lookups, tmp_path: Path) -> None:
    path = tmp_path / "refs.list"
    path.write_text(PASTED, encoding="utf-8")

    invoke("check", str(path), "--input-format", "TEXT")
    invoke("check", str(path), "-i", "bib")

    assert [call["input_format"] for call in lookups.calls] == ["text", "bib"]


def test_other_file_types_need_an_input_format(lookups: Lookups, tmp_path: Path) -> None:
    path = tmp_path / "refs.docx"
    path.write_text(PASTED, encoding="utf-8")

    result = invoke("check", str(path))

    assert result.exit_code == 2
    assert error_line(result) == (
        "Error: Cannot check refs.docx: only .bib, .tex, .pdf, .txt and .md files are "
        "supported; name the format with --input-format bib, tex, text or pdf"
    )
    assert lookups.calls == []


def test_unknown_input_format_is_a_usage_error(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--input-format", "docx")
    assert result.exit_code == 2
    assert "--input-format" in result.stderr
    assert lookups.calls == []


def test_a_pasted_list_can_come_from_standard_input(lookups: Lookups) -> None:
    result = invoke("check", "-", stdin=PASTED)

    assert result.exit_code == 1
    call = lookups.calls[0]
    assert (call["function"], call["text"], call["input_name"]) == (
        "check_text",
        PASTED,
        "<stdin>",
    )


def test_standard_input_is_bibtex_when_it_starts_with_an_at_sign(lookups: Lookups) -> None:
    invoke("check", "-", stdin=f"\n   {BIB}")
    invoke("check", "-", stdin=f"% a comment first\n{BIB}")

    assert [call["function"] for call in lookups.calls] == ["check_bib_text", "check_text"]


def test_the_input_format_wins_over_detection_on_standard_input(lookups: Lookups) -> None:
    invoke("check", "-", "--input-format", "text", stdin=BIB)
    invoke("check", "-", "--input-format", "bib", stdin=PASTED)

    assert [call["function"] for call in lookups.calls] == ["check_text", "check_bib_text"]


def test_a_pdf_can_come_from_standard_input(lookups: Lookups) -> None:
    data = b"%PDF-1.4\n% a stand-in for a real file\n"

    result = invoke_bytes("check", "-", "--input-format", "pdf", stdin=data)

    assert result.exit_code == 1
    call = lookups.calls[0]
    assert call["function"] == "check_pdf"
    assert call["pdf"] == data
    assert call["path"].name == "stdin.pdf"
    assert call["input_name"] == "<stdin>"
    # The temporary copy is gone once the check is over.
    assert not call["path"].exists()


def test_an_empty_pdf_on_standard_input_is_an_error(lookups: Lookups) -> None:
    result = invoke_bytes("check", "-", "--input-format", "pdf", stdin=b"")
    assert result.exit_code == 2
    assert "standard input is empty" in error_line(result)
    assert lookups.calls == []


def test_standard_input_larger_than_a_text_file_may_be_is_refused(lookups: Lookups) -> None:
    result = invoke("check", "-", stdin="x" * (10 * 1024 * 1024 + 1))
    assert result.exit_code == 2
    assert error_line(result) == "Error: standard input is larger than 10 MB"
    assert lookups.calls == []


def test_standard_input_up_to_the_limit_is_read(
    lookups: Lookups, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("citevet.extract.bib.MAX_FILE_BYTES", len(PASTED.encode()))
    invoke("check", "-", stdin=PASTED)
    invoke("check", "-", stdin=PASTED + " ")
    assert [call["function"] for call in lookups.calls] == ["check_text"]


def test_a_pdf_on_standard_input_larger_than_a_pdf_file_may_be_is_refused(
    lookups: Lookups, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"%PDF-1.4\n% a stand-in for a real file\n"
    monkeypatch.setattr("citevet.extract.pdf.DEFAULT_MAX_BYTES", len(data) - 1)
    result = invoke_bytes("check", "-", "--input-format", "pdf", stdin=data)
    assert result.exit_code == 2
    assert (
        error_line(result) == f"Error: standard input is larger than {(len(data) - 1) / 1e6:g} MB"
    )
    assert lookups.calls == []


# --- language-model help ----------------------------------------------------------------------


def llm_report() -> Report:
    report = sample_report()
    stats = report.stats.model_copy(
        update={"llm_calls": 3, "llm_tokens": 4512, "llm_cache_hits": 2}
    )
    return report.model_copy(update={"stats": stats})


def test_llm_needs_a_groq_key(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--llm")

    assert result.exit_code == 2
    assert error_line(result) == (
        "Error: --llm needs a Groq API key: set GROQ_API_KEY in the environment or in a .env "
        "file (free at console.groq.com)"
    )
    assert lookups.calls == []


def test_llm_turned_on_in_the_environment_needs_a_key_too(
    lookups: Lookups, bib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CITEVET_LLM", "true")

    result = invoke("check", str(bib))

    assert result.exit_code == 2
    assert error_line(result).startswith("Error: CITEVET_LLM needs a Groq API key")
    assert invoke("check", str(bib), "--no-llm").exit_code == 1
    assert lookups.settings.llm is False


def test_llm_with_a_key_prints_how_much_it_was_used(
    lookups: Lookups, bib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    lookups.report = llm_report()

    result = invoke("check", str(bib), "--llm", "--verbose")

    assert result.exit_code == 1
    assert lookups.settings.llm is True
    assert "3 LLM calls (4,512 tokens); 2 answers taken from the cache" in result.stderr
    assert "Language model: 3 LLM calls (4,512 tokens)" in result.stdout
    assert GROQ_KEY not in result.stdout + result.stderr


def test_the_llm_note_says_when_help_stopped(
    lookups: Lookups, bib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    report = sample_report()
    lookups.report = report.model_copy(
        update={
            "stats": RunStats(
                references=10,
                llm_calls=40,
                llm_tokens=61_000,
                llm_unavailable="this run's limit of 40 language-model requests is used up",
            )
        }
    )

    result = invoke("check", str(bib), "--llm")

    assert (
        "40 LLM calls (61,000 tokens); language-model help stopped: this run's limit of 40 "
        "language-model requests is used up"
    ) in " ".join(result.stderr.split())


def test_no_note_without_llm_or_when_quiet(
    lookups: Lookups, bib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)
    lookups.report = llm_report()

    without = invoke("check", str(bib))
    quiet = invoke("check", str(bib), "--llm", "--quiet", "-f", "json")

    assert "LLM call" not in without.stderr
    assert quiet.stderr == ""
    assert json.loads(quiet.stdout)["stats"]["llm_calls"] == 3


def test_an_offline_llm_run_needs_no_key(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--llm", "--offline")

    assert result.exit_code == 1
    assert lookups.settings.llm is True
    assert lookups.settings.offline is True


# --- formats and output -----------------------------------------------------------------------


def test_table_goes_to_standard_output(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), env={"COLUMNS": "120"})
    assert "Entry" in result.stdout
    assert "Details" in result.stdout
    assert "⚠ Mismatch" in result.stdout
    assert "https://doi.org/10.1038/nature14539" in result.stdout
    assert "\x1b[" not in result.stdout


def test_piped_table_falls_back_to_the_list_layout(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib))
    assert "⚠ Mismatch  smith2019graph  line 25  Graph Attention Networks" in result.stdout


def test_json_on_standard_output_reads_back(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--format", "json")
    assert Report.model_validate_json(result.stdout) == lookups.report
    assert result.stdout.endswith("}\n")


def test_markdown_on_standard_output(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "-f", "MARKDOWN")
    assert result.stdout.startswith("## CiteVet report: refs.bib\n")
    assert "<details>" in result.stdout


def test_unknown_format_is_a_usage_error(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--format", "xml")
    assert result.exit_code == 2
    assert "--format" in result.stderr
    assert lookups.calls == []


@pytest.mark.parametrize(
    ("name", "report_format", "start"),
    [
        ("report.md", "markdown", "## CiteVet report"),
        ("report.JSON", "json", "{"),
        ("report.txt", "table", "refs.bib: 10 references checked"),
    ],
)
def test_output_file_format_follows_its_name(
    lookups: Lookups, bib: Path, tmp_path: Path, name: str, report_format: str, start: str
) -> None:
    target = tmp_path / name
    result = invoke("check", str(bib), "--output", str(target))
    assert result.exit_code == 1
    assert result.stdout == ""
    assert target.read_text(encoding="utf-8").startswith(start)
    assert f"Wrote the {report_format} report to {target}" in result.stderr


def test_explicit_format_wins_over_the_file_name(
    lookups: Lookups, bib: Path, tmp_path: Path
) -> None:
    target = tmp_path / "report.md"
    invoke("check", str(bib), "-o", str(target), "-f", "json")
    assert json.loads(target.read_text(encoding="utf-8"))["tool"] == "citevet"


def test_table_written_to_a_file_has_no_colour_codes(
    lookups: Lookups, bib: Path, tmp_path: Path
) -> None:
    target = tmp_path / "report.txt"
    invoke("check", str(bib), "-o", str(target), "-f", "table")
    text = target.read_text(encoding="utf-8")
    assert "\x1b[" not in text
    assert "Details" in text


def test_output_cannot_overwrite_the_input(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--output", str(bib), "--format", "json")
    assert result.exit_code == 2
    assert "would overwrite the input file" in error_line(result)
    assert bib.read_text(encoding="utf-8") == BIB
    assert lookups.calls == []


def test_unwritable_output_is_an_error(lookups: Lookups, bib: Path, tmp_path: Path) -> None:
    target = tmp_path / "missing" / "report.md"
    result = invoke("check", str(bib), "--output", str(target))
    assert result.exit_code == 2
    assert error_line(result).startswith(f"Error: cannot write {target}")


def test_only_problems_hides_verified_entries(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--only-problems")
    assert "lecun2015deep  line 1" not in result.stdout
    assert "wakefield1998" in result.stdout
    assert "3 verified entries not shown." in result.stdout
    data = json.loads(invoke("check", str(bib), "--only-problems", "-f", "json").stdout)
    assert len(data["results"]) == 7
    assert data["stats"]["references"] == 10


def test_verbose_shows_minor_notes_and_source_requests(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--verbose")
    assert "↳ OpenAlex search: unavailable (daily budget used up)" in result.stdout
    assert "· Year differs: cited 2015, record 2016" in result.stdout


def test_quiet_prints_the_report_and_nothing_else(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--quiet", "--format", "json")
    assert result.exit_code == 1
    assert result.stderr == ""
    assert json.loads(result.stdout)["tool"] == "citevet"


def test_quiet_and_verbose_together_are_a_usage_error(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "-q", "-v")
    assert result.exit_code == 2
    assert "--quiet and --verbose" in error_line(result)


# --- settings ---------------------------------------------------------------------------------


def test_defaults_come_from_the_environment(
    lookups: Lookups, bib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CITEVET_OFFLINE", "1")
    monkeypatch.setenv("CITEVET_CONCURRENCY", "2")
    invoke("check", str(bib))
    assert lookups.settings.offline is True
    assert lookups.settings.concurrency == 2
    assert lookups.settings.sources == ALL_SOURCES


def test_flags_win_over_the_environment(
    lookups: Lookups, bib: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CITEVET_SOURCES", "dblp")
    monkeypatch.setenv("CITEVET_CONCURRENCY", "2")
    cache = tmp_path / "elsewhere.sqlite3"
    args = ["--sources", "Semantic Scholar,crossref", "--concurrency", "8", "--cache-path"]
    invoke("check", str(bib), *args, str(cache), "--offline")
    settings = lookups.settings
    assert settings.sources == ("crossref", "semanticscholar")
    assert settings.concurrency == 8
    assert settings.cache_path == cache
    assert settings.offline is True
    assert settings.use_cache is True
    invoke("check", str(bib), "--no-cache")
    assert lookups.settings.use_cache is False


def test_offline_without_the_cache_is_a_usage_error(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--offline", "--no-cache")
    assert result.exit_code == 2
    assert error_line(result) == (
        "Error: --offline and --no-cache cannot be used together: an offline run answers only "
        "from the cache"
    )
    assert lookups.calls == []


def test_offline_without_the_cache_names_the_environment_variable(
    lookups: Lookups, bib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CITEVET_CACHE", "false")
    result = invoke("check", str(bib), "--offline")
    assert result.exit_code == 2
    assert "--offline and CITEVET_CACHE=0 cannot be used together" in error_line(result)
    monkeypatch.delenv("CITEVET_CACHE")
    monkeypatch.setenv("CITEVET_OFFLINE", "true")
    result = invoke("check", str(bib), "--no-cache")
    assert "CITEVET_OFFLINE and --no-cache cannot be used together" in error_line(result)
    assert lookups.calls == []


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        ("crosref", "unknown source crosref (did you mean crossref?)"),
        ("google", "choose from crossref, datacite, doiorg, openalex"),
        (",", "--sources needs at least one source"),
    ],
)
def test_bad_sources_are_usage_errors(
    lookups: Lookups, bib: Path, sources: str, message: str
) -> None:
    result = invoke("check", str(bib), "--sources", sources)
    assert result.exit_code == 2
    assert message in error_line(result)
    assert lookups.calls == []


def test_concurrency_out_of_range_names_the_flag(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--concurrency", "0")
    assert result.exit_code == 2
    assert error_line(result).startswith("Error: --concurrency: ")


def test_bad_environment_values_name_the_variable(
    lookups: Lookups, bib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CITEVET_CONCURRENCY", "99")
    result = invoke("check", str(bib))
    assert result.exit_code == 2
    assert error_line(result).startswith("Error: invalid setting CITEVET_CONCURRENCY: ")


def test_email_sets_the_contact_address(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--email", EMAIL, "--verbose")
    assert lookups.settings.contact_email == EMAIL
    assert EMAIL not in result.stdout + result.stderr


def test_bad_email_is_a_usage_error_that_does_not_repeat_it(lookups: Lookups, bib: Path) -> None:
    result = invoke("check", str(bib), "--email", "not-an-address")
    assert result.exit_code == 2
    assert "not-an-address" not in error_line(result)


def test_credentials_are_never_printed(
    lookups: Lookups, bib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", SECRET)
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", SECRET)
    for options in ([], ["--verbose"], ["-f", "json"], ["-f", "markdown"]):
        result = invoke("check", str(bib), *options)
        assert SECRET not in result.stdout + result.stderr
    assert lookups.settings.openalex_api_key is not None


def test_settings_problems_do_not_echo_secret_values(
    lookups: Lookups, bib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CITEVET_TIMEOUT", SECRET)
    result = invoke("check", str(bib))
    assert result.exit_code == 2
    assert SECRET not in result.stderr
    assert "CITEVET_TIMEOUT" in error_line(result)


# --- terminal escape sequences ---------------------------------------------------------------


def test_error_messages_carry_no_terminal_escape_sequences(lookups: Lookups, bib: Path) -> None:
    lookups.error = InputError(f"line 3: cannot read the entry {RETITLE}key")
    from_input = invoke("check", str(bib))
    missing = invoke("check", f"missing{RETITLE}.bib")
    for result in (from_input, missing):
        assert result.exit_code == 2
        assert "\x1b" not in result.stderr
    assert error_line(from_input) == "Error: line 3: cannot read the entry ]2;PWNED\\key"
    assert error_line(missing) == "Error: missing]2;PWNED\\.bib: no such file"


def test_log_messages_carry_no_terminal_escape_sequences(
    bib: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def check_path(path: Any, **options: Any) -> Report:
        log = logging.getLogger("citevet.pipeline")
        log.warning("entry %s could not be checked", f"key{RETITLE}")
        try:
            raise ValueError(f"server said \x1b[2Jhello{RETITLE}")
        except ValueError:
            log.exception("lookup failed for %s", "\x9b31mkey")
        return all_verified_report()

    monkeypatch.setattr(api, "check_path", check_path)
    result = invoke("check", str(bib))
    assert result.exit_code == 0
    assert "entry key]2;PWNED\\ could not be checked" in result.stderr
    assert "ValueError: server said [2Jhello]2;PWNED\\" in result.stderr
    assert "lookup failed for 31mkey" in result.stderr
    assert "\x1b" not in result.stderr
    assert "\x9b" not in result.stderr


# --- progress, version, cache and entry points -----------------------------------------------


def test_progress_callback_follows_the_run() -> None:
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=True, width=80)
    report = sample_report()
    with cli._progress(console, "refs.bib", enabled=True) as on_result:
        assert on_result is not None
        for done, result in enumerate(report.results, start=1):
            on_result(result, done, len(report.results))
    with cli._progress(console, "refs.bib", enabled=False) as disabled:
        assert disabled is None


def test_version() -> None:
    result = invoke("--version")
    assert result.exit_code == 0
    assert result.stdout == f"citevet {__version__}\n"


def test_help_lists_the_commands() -> None:
    result = invoke("--help")
    assert result.exit_code == 0
    assert "check" in result.stdout
    assert "cache" in result.stdout
    check_help = invoke("check", "--help").stdout
    options = (
        "--format",
        "--output",
        "--fail-on",
        "--sources",
        "--only-problems",
        "--input-format",
        "--llm",
        "--no-llm",
    )
    for option in options:
        assert option in check_help


def _filled_cache(path: Path) -> None:
    cache = SqliteCache(path)
    for number in range(2):
        response = HttpResponse(status=200, url=f"https://api.example.org/{number}", text="{}")
        cache.put(f"key-{number}", response, ttl=3600)
    cache.close()


def test_cache_info_and_clear(tmp_path: Path) -> None:
    path = tmp_path / "http.sqlite3"
    _filled_cache(path)
    info = invoke("cache", "info", "--cache-path", str(path))
    assert info.exit_code == 0
    assert f"Path:     {path}" in info.stdout
    assert "Entries:  2 responses" in info.stdout
    assert "Size:" in info.stdout
    cleared = invoke("cache", "clear", "--cache-path", str(path))
    assert cleared.exit_code == 0
    assert f"Removed 2 cached responses from {path}." in cleared.stdout
    assert "Entries:  0 responses" in invoke("cache", "info", "--cache-path", str(path)).stdout


def test_cache_commands_use_the_configured_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "configured.sqlite3"
    _filled_cache(path)
    monkeypatch.setenv("CITEVET_CACHE_PATH", str(path))
    assert "Entries:  2 responses" in invoke("cache", "info").stdout


def test_cache_commands_do_not_create_a_missing_cache(tmp_path: Path) -> None:
    path = tmp_path / "none.sqlite3"
    assert "No HTTP cache at" in invoke("cache", "info", "--cache-path", str(path)).stdout
    assert "nothing to clear" in invoke("cache", "clear", "--cache-path", str(path)).stdout
    assert not path.exists()


def test_unusable_cache_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.sqlite3"
    path.write_bytes(b"this is not a database" * 100)
    result = invoke("cache", "info", "--cache-path", str(path))
    assert result.exit_code == 2
    assert "HTTP cache" in error_line(result)


def _other_database(path: Path) -> bytes:
    """Another program's SQLite file (rollback journal, a table of its own); returns its bytes."""
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
        conn.execute("INSERT INTO notes (body) VALUES ('keep me')")
        conn.commit()
    return path.read_bytes()


def _layout(path: Path) -> tuple[str, int, list[str]]:
    """Journal mode, user_version and table names of a SQLite file."""
    with closing(sqlite3.connect(path)) as conn:
        mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0])
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        names = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return mode, version, sorted(str(name) for (name,) in names)


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("info", "is not a CiteVet HTTP cache"),
        ("clear", "is not a CiteVet HTTP cache; it was left as it is"),
    ],
)
def test_cache_commands_leave_other_databases_alone(
    tmp_path: Path, command: str, message: str
) -> None:
    path = tmp_path / "notes.sqlite3"
    before = _other_database(path)
    result = invoke("cache", command, "--cache-path", str(path))
    assert result.exit_code == 2
    assert error_line(result) == f"Error: {path} {message}"
    assert path.read_bytes() == before
    assert _layout(path) == ("delete", 0, ["notes"])


def test_cache_info_only_reads_the_cache(tmp_path: Path) -> None:
    path = tmp_path / "http.sqlite3"
    _filled_cache(path)
    long_ago = time.time() - EXPIRED_KEPT_FOR - 3600
    cache = SqliteCache(path, clock=lambda: long_ago)
    cache.put("old", HttpResponse(status=200, url="https://api.example.org/old", text="{}"), 60)
    cache.close()
    before = path.read_bytes()
    result = invoke("cache", "info", "--cache-path", str(path))
    assert result.exit_code == 0
    assert "Entries:  2 responses (1 expired)" in result.stdout
    # Opening the cache for a check would purge the long-expired row; info leaves it.
    assert path.read_bytes() == before
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT count(*) FROM responses").fetchone()[0] == 3


def test_python_dash_m_runs_the_same_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["citevet", "--version"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("citevet", run_name="__main__")
    assert stopped.value.code == 0
    assert capsys.readouterr().out == f"citevet {__version__}\n"


def test_internal_errors_exit_with_2_not_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken() -> None:
        raise RuntimeError("unexpected")

    monkeypatch.setattr(cli, "app", broken)
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2
    assert "Internal error in CiteVet" in capsys.readouterr().err


def test_output_is_utf8_even_when_the_locale_is_not(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    cli._utf8_output()
    stream.write("✓ Veličković")
    stream.flush()
    assert raw.getvalue().decode("utf-8") == "✓ Veličković"
