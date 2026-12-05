"""The command line with LaTeX sources and the claim check."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result
from unit.report.claims_sample import latex_report

from citevet import api, cli
from citevet.config import Settings
from citevet.models import Report

GROQ_KEY = "gsk_test_cli_claims_0123456789abcdef"
TEX = "\\documentclass{article}\n\\begin{document}\nText~\\cite{lecun2015deep}.\n\\end{document}\n"
BIB = "@article{lecun2015deep,\n  title = {Deep learning},\n  year = {2015}\n}\n"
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
    "CITEVET_SOURCES",
    "CITEVET_LLM",
    "CITEVET_GROQ_API_KEY",
    "GROQ_API_KEY",
    "CITEVET_MAX_LLM_CALLS",
    "CITEVET_CLAIMS",
    "CITEVET_MAX_CLAIM_CALLS",
    "CITEVET_MAX_CLAIM_SENTENCES",
    "GITHUB_STEP_SUMMARY",
    "GITHUB_OUTPUT",
    "GITHUB_WORKSPACE",
    "COLUMNS",
)


@dataclass
class Checks:
    """Stands in for ``citevet.api``: returns a prepared report and records each call."""

    report: Report = field(default_factory=latex_report)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def check_tex(self, path: Any, **kwargs: Any) -> Report:
        self.calls.append({"function": "check_tex", "path": Path(path), **kwargs})
        return self.report

    def check_path(self, path: Any, **kwargs: Any) -> Report:
        self.calls.append({"function": "check_path", "path": Path(path), **kwargs})
        return self.report

    def check_bib_text(self, text: str, **kwargs: Any) -> Report:
        self.calls.append({"function": "check_bib_text", **kwargs})
        return self.report

    @property
    def settings(self) -> Settings:
        settings = self.calls[-1]["settings"]
        assert isinstance(settings, Settings)
        return settings


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for name in ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache-home"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def checks(monkeypatch: pytest.MonkeyPatch) -> Checks:
    fake = Checks()
    for name in ("check_tex", "check_path", "check_bib_text"):
        monkeypatch.setattr(api, name, getattr(fake, name))
    return fake


@pytest.fixture
def tex(tmp_path: Path) -> Path:
    folder = tmp_path / "paper"
    folder.mkdir()
    (folder / "refs.bib").write_text(BIB, encoding="utf-8")
    path = folder / "paper.tex"
    path.write_text(TEX, encoding="utf-8")
    return path


@pytest.fixture
def keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", GROQ_KEY)


def invoke(*args: str, stdin: str | None = None) -> Result:
    return CliRunner().invoke(cli.app, list(args), input=stdin)


def error_line(result: Result) -> str:
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("Error: ")
    return lines[0]


# --- LaTeX sources ----------------------------------------------------------------------------


def test_a_latex_source_is_checked_through_its_bibliography(checks: Checks, tex: Path) -> None:
    result = invoke("check", str(tex), "--fail-on", "none")

    assert result.exit_code == 0
    [call] = checks.calls
    assert (call["function"], call["path"], call["bib"]) == ("check_tex", tex, None)
    assert checks.settings.claims is False
    assert call["on_claims"] is None
    assert "sent to Groq" not in result.stderr


def test_a_bib_file_can_be_named_for_a_latex_source(checks: Checks, tex: Path) -> None:
    other = tex.parent / "other.bib"
    other.write_text(BIB, encoding="utf-8")

    invoke("check", str(tex), "--bib", str(other))

    assert checks.calls[0]["bib"] == other


def test_bib_needs_a_latex_source_and_an_existing_file(checks: Checks, tex: Path) -> None:
    bib = tex.parent / "refs.bib"

    wrong = invoke("check", str(bib), "--bib", str(bib))
    missing = invoke("check", str(tex), "--bib", "gone.bib")

    assert error_line(wrong) == "Error: --bib applies only to LaTeX sources (.tex)"
    assert error_line(missing) == "Error: gone.bib: no such file"
    assert checks.calls == []


def test_the_input_format_can_name_a_latex_source(checks: Checks, tex: Path) -> None:
    renamed = tex.with_suffix(".ltx")
    renamed.write_text(TEX, encoding="utf-8")

    invoke("check", str(renamed), "-i", "tex")

    assert checks.calls[0]["function"] == "check_tex"


def test_a_latex_source_cannot_come_from_standard_input(checks: Checks) -> None:
    result = invoke("check", "-", "-i", "tex", stdin=TEX)

    assert result.exit_code == 2
    assert "a LaTeX source cannot be read from standard input" in error_line(result)


# --- the claim check ----------------------------------------------------------------------------


def test_claims_need_a_groq_key(checks: Checks, tex: Path) -> None:
    result = invoke("check", str(tex), "--claims")

    assert result.exit_code == 2
    assert error_line(result) == (
        "Error: --claims needs a Groq API key: set GROQ_API_KEY in the environment or in a "
        ".env file (free at console.groq.com)"
    )
    assert checks.calls == []


def test_claims_need_citing_sentences(checks: Checks, tex: Path, keyed: None) -> None:
    bib = invoke("check", str(tex.parent / "refs.bib"), "--claims")
    stdin = invoke("check", "-", "--claims", stdin=BIB)

    for result in (bib, stdin):
        assert result.exit_code == 2
        assert error_line(result).startswith("Error: --claims needs a LaTeX source (.tex) or a PDF")
    assert checks.calls == []


def test_claims_print_the_privacy_note_and_what_they_used(
    checks: Checks, tex: Path, keyed: None
) -> None:
    result = invoke("check", str(tex), "--claims", "--fail-on", "none")

    assert result.exit_code == 0
    assert checks.settings.claims is True
    stderr = " ".join(result.stderr.split())
    assert "Note: with --claims, citing sentences and abstracts are sent to Groq." in stderr
    assert "Claim check: 4 claims, 3 judged in 2 LLM calls (1,830 tokens)" in stderr
    assert stderr.index("sent to Groq") < stderr.index("Claim check:")
    assert GROQ_KEY not in result.stdout + result.stderr


def test_quiet_claims_print_only_the_report(checks: Checks, tex: Path, keyed: None) -> None:
    result = invoke("check", str(tex), "--claims", "--quiet", "-f", "json", "--fail-on", "none")

    assert result.stderr == ""
    assert json.loads(result.stdout)["stats"]["claims"] == 4


def test_an_offline_claim_check_needs_no_key(checks: Checks, tex: Path) -> None:
    result = invoke("check", str(tex), "--claims", "--offline", "--fail-on", "none")

    assert result.exit_code == 0
    assert checks.settings.claims is True
    assert checks.settings.offline is True


def test_claims_turned_on_in_the_environment_skip_inputs_without_citations(
    checks: Checks, tex: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CITEVET_CLAIMS", "1")

    result = invoke("check", str(tex.parent / "refs.bib"), "--fail-on", "none")
    no_key = invoke("check", str(tex))

    assert result.exit_code == 0
    assert "sent to Groq" not in result.stderr
    assert error_line(no_key).startswith("Error: CITEVET_CLAIMS needs a Groq API key")


def test_pdfs_get_the_claim_check(checks: Checks, tmp_path: Path, keyed: None) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    result = invoke("check", str(pdf), "--claims", "--fail-on", "none")

    assert result.exit_code == 0
    [call] = checks.calls
    assert call["function"] == "check_path"
    assert call["settings"].claims is True


def test_fail_on_not_supported_exits_with_1(checks: Checks, tex: Path, keyed: None) -> None:
    failing = invoke("check", str(tex), "--claims", "--fail-on", "not_supported")
    checks.report = latex_report().model_copy(
        update={
            "results": [
                result.model_copy(update={"claims": result.claims[:1]})
                for result in latex_report().results[:1]
            ]
        }
    )
    passing = invoke("check", str(tex), "--claims", "--fail-on", "not-supported")

    assert failing.exit_code == 1
    assert "1 entry matched --fail-on not_supported" in failing.stderr
    assert passing.exit_code == 0


def test_github_annotations_of_a_latex_source(checks: Checks, tex: Path, keyed: None) -> None:
    result = invoke("check", str(tex), "--claims", "-f", "github", "--fail-on", "not_supported")

    folder = tex.parent.as_posix()
    commands = result.stdout.splitlines()
    assert any(
        line.startswith(f"::error file={folder}/sections/intro.tex,line=30,endLine=30,")
        for line in commands
    )
    assert any(line.startswith(f"::warning file={folder}/refs.bib,line=25,") for line in commands)


def test_help_lists_the_new_options() -> None:
    text = invoke("check", "--help").stdout

    for option in ("--claims", "--no-claims", "--bib", "not_supported"):
        assert option in text
