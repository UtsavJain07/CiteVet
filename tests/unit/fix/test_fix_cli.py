from __future__ import annotations

import codecs
import io
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner, Result
from unit.fix.builders import (
    Builder,
    major,
    mismatch,
    report_for,
    unmatched,
    work,
)

from citevet import api, cli
from citevet.config import Settings
from citevet.errors import InputError
from citevet.fix import BibFile, unified_diff
from citevet.models import Author, FieldName, Flag, Report, Verdict

BIB = """% Two entries: the first has the wrong authors and no DOI.

@inproceedings{devlin2019bert,
  title     = {{BERT}: Pre-training of Deep Bidirectional Transformers},
  author    = {Smith, John and Garcia, Maria},
  booktitle = {Proceedings of NAACL-HLT},
  year      = {2019}
}

@article{lecun2015deep,
  title   = {Deep learning},
  journal = {Nature},
  year    = {2015},
  doi     = {10.1038/nature14539}
}
"""
FIXED = BIB.replace(
    "{Smith, John and Garcia, Maria}",
    "{Devlin, Jacob and Chang, Ming-Wei}",
).replace(
    "  year      = {2019}\n}", "  year      = {2019},\n  doi       = {10.18653/v1/n19-1423}\n}"
)
RECORD = work(
    authors=[Author(family="Devlin", given="Jacob"), Author(family="Chang", given="Ming-Wei")],
    doi="10.18653/v1/n19-1423",
)
WRONG_AUTHORS = major(
    FieldName.AUTHORS, "First author John Smith is not in the record's author list"
)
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
    "CITEVET_CONCURRENCY",
    "CITEVET_SOURCES",
    "CITEVET_LLM",
    "CITEVET_GROQ_API_KEY",
    "GROQ_API_KEY",
    "COLUMNS",
)


@dataclass
class Lookups:
    """Stands in for ``citevet.api.check_bib_text``: builds the report from ``builders``."""

    builders: dict[str, Builder] = field(
        default_factory=lambda: {
            "devlin2019bert": mismatch(
                RECORD,
                WRONG_AUTHORS,
                flags=[Flag.DOI_SUGGESTED],
                suggested_doi="10.18653/v1/n19-1423",
            ),
        }
    )
    warnings: list[str] = field(default_factory=list)
    error: Exception | None = None
    during: Any = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def check_bib_text(
        self,
        text: str,
        *,
        settings: Settings | None = None,
        input_name: str | None = None,
        on_result: Any = None,
    ) -> Report:
        self.calls.append({"text": text, "settings": settings, "input_name": input_name})
        if self.during is not None:
            self.during()
        if self.error is not None:
            raise self.error
        report = report_for(text, self.builders)
        return report.model_copy(update={"warnings": self.warnings})

    @property
    def settings(self) -> Settings:
        settings = self.calls[-1]["settings"]
        assert isinstance(settings, Settings)
        return settings


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache-home"))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch) -> Lookups:
    fake = Lookups()
    monkeypatch.setattr(api, "check_bib_text", fake.check_bib_text)
    return fake


@pytest.fixture
def bib(tmp_path: Path) -> Path:
    path = tmp_path / "refs.bib"
    path.write_text(BIB, encoding="utf-8")
    return path


def invoke(*args: str) -> Result:
    return CliRunner().invoke(cli.app, ["fix", *args])


def error_line(result: Result) -> str:
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("Error: ")
    return lines[0]


# --- the three ways to get the fixes --------------------------------------------------------------


def test_the_fixes_are_shown_as_a_diff_and_no_file_changes(lookups: Lookups, bib: Path) -> None:
    result = invoke(str(bib))
    assert result.exit_code == 1
    assert result.stdout == unified_diff(BIB, FIXED, "refs.bib")
    assert bib.read_text(encoding="utf-8") == BIB
    assert result.stderr.splitlines() == [
        "Fixes for refs.bib:",
        "  devlin2019bert (line 3): author: Smith, John and Garcia, Maria → Devlin, Jacob and "
        "Chang, Ming-Wei",
        "  devlin2019bert (line 3): doi added: 10.18653/v1/n19-1423",
        "Nothing was written; run again with --in-place to fix refs.bib, or with -o FILE to "
        "write the fixed file elsewhere",
    ]
    assert lookups.calls[0]["input_name"] == "refs.bib"
    assert invoke(str(bib), "--diff").stdout == result.stdout


def test_nothing_to_fix_exits_with_0(lookups: Lookups, bib: Path) -> None:
    lookups.builders = {}
    result = invoke(str(bib))
    assert result.exit_code == 0
    assert result.stdout == ""
    assert result.stderr == "Nothing to fix in refs.bib\n"


def test_in_place_rewrites_the_file_after_saving_a_backup(lookups: Lookups, bib: Path) -> None:
    bib.chmod(0o640)
    result = invoke(str(bib), "--in-place")
    assert result.exit_code == 1
    assert result.stdout == ""
    assert bib.read_text(encoding="utf-8") == FIXED
    assert (bib.parent / "refs.bib.bak").read_text(encoding="utf-8") == BIB
    assert stat.S_IMODE(bib.stat().st_mode) == 0o640
    assert result.stderr.splitlines()[-1] == "Fixed refs.bib; the original is in refs.bib.bak"
    assert sorted(path.name for path in bib.parent.iterdir() if path.is_file()) == [
        "refs.bib",
        "refs.bib.bak",
    ]


def test_in_place_writes_through_a_symbolic_link(lookups: Lookups, tmp_path: Path) -> None:
    real = tmp_path / "library" / "refs.bib"
    real.parent.mkdir()
    real.write_text(BIB, encoding="utf-8")
    link = tmp_path / "refs.bib"
    link.symlink_to(real)
    assert invoke(str(link), "--in-place").exit_code == 1
    assert link.is_symlink()
    assert real.read_text(encoding="utf-8") == FIXED
    assert (tmp_path / "refs.bib.bak").read_text(encoding="utf-8") == BIB


def test_in_place_refuses_a_backup_that_is_a_symbolic_link(
    lookups: Lookups, bib: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "home" / ".ssh" / "authorized_keys"
    outside.parent.mkdir(parents=True)
    backup = bib.parent / "refs.bib.bak"
    backup.symlink_to(outside)
    result = invoke(str(bib), "--in-place")
    assert result.exit_code == 2
    assert error_line(result) == (
        f"Error: {backup} is a symbolic link; remove it, or write the fixed file elsewhere "
        "with -o FILE. Nothing was written"
    )
    assert not outside.exists()
    assert bib.read_text(encoding="utf-8") == BIB
    outside.write_text("keys\n", encoding="utf-8")
    assert invoke(str(bib), "--in-place").exit_code == 2
    assert outside.read_text(encoding="utf-8") == "keys\n"
    assert bib.read_text(encoding="utf-8") == BIB


def test_in_place_refuses_a_file_that_is_a_symbolic_link_to_its_backup(
    lookups: Lookups, tmp_path: Path
) -> None:
    backup = tmp_path / "refs.bib.bak"
    backup.write_text(BIB, encoding="utf-8")
    link = tmp_path / "refs.bib"
    link.symlink_to(backup.name)
    result = invoke(str(link), "--in-place")
    assert result.exit_code == 2
    assert error_line(result) == (
        f"Error: {link} is a symbolic link to {backup}, where the original would be saved; "
        "write the fixed file elsewhere with -o FILE. Nothing was written"
    )
    assert link.is_symlink()
    assert backup.read_text(encoding="utf-8") == BIB
    assert sorted(path.name for path in tmp_path.glob("*refs.bib*")) == ["refs.bib", "refs.bib.bak"]


def test_in_place_backup_has_the_originals_permissions(lookups: Lookups, bib: Path) -> None:
    bib.chmod(0o600)
    assert invoke(str(bib), "--in-place").exit_code == 1
    assert stat.S_IMODE((bib.parent / "refs.bib.bak").stat().st_mode) == 0o600


def test_in_place_does_not_touch_a_file_with_nothing_to_fix(lookups: Lookups, bib: Path) -> None:
    lookups.builders = {}
    result = invoke(str(bib), "--in-place")
    assert result.exit_code == 0
    assert not (bib.parent / "refs.bib.bak").exists()
    assert bib.read_text(encoding="utf-8") == BIB


def test_in_place_keeps_crlf_line_endings_and_the_byte_order_mark(
    lookups: Lookups, tmp_path: Path
) -> None:
    path = tmp_path / "refs.bib"
    original = b"\xef\xbb\xbf" + BIB.replace("\n", "\r\n").encode()
    path.write_bytes(original)
    assert invoke(str(path), "--in-place").exit_code == 1
    assert path.read_bytes() == b"\xef\xbb\xbf" + FIXED.replace("\n", "\r\n").encode()
    assert (tmp_path / "refs.bib.bak").read_bytes() == original


def test_output_writes_the_fixed_file_elsewhere(
    lookups: Lookups, bib: Path, tmp_path: Path
) -> None:
    target = tmp_path / "fixed.bib"
    result = invoke(str(bib), "-o", str(target))
    assert result.exit_code == 1
    assert result.stdout == ""
    assert target.read_text(encoding="utf-8") == FIXED
    assert bib.read_text(encoding="utf-8") == BIB
    assert result.stderr.splitlines()[-1] == f"Wrote the fixed refs.bib to {target}"


def test_output_is_written_even_when_nothing_needs_fixing(
    lookups: Lookups, bib: Path, tmp_path: Path
) -> None:
    lookups.builders = {}
    target = tmp_path / "fixed.bib"
    result = invoke(str(bib), "--output", str(target))
    assert result.exit_code == 0
    assert target.read_text(encoding="utf-8") == BIB
    assert result.stderr == f"Nothing to fix in refs.bib; copied it to {target}\n"


def test_output_dash_prints_the_fixed_file(lookups: Lookups, bib: Path) -> None:
    result = invoke(str(bib), "-o", "-", "--quiet")
    assert result.exit_code == 1
    assert result.stdout == FIXED
    assert result.stderr == ""
    noisy = invoke(str(bib), "-o", "-")
    assert noisy.stderr.splitlines()[-1] == "Wrote the fixed refs.bib to standard output"


def test_output_dash_prints_the_files_own_bytes(lookups: Lookups, tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    path.write_bytes(BIB.replace("Proceedings", "Procédures").encode("latin-1"))
    result = invoke(str(path), "-o", "-", "--quiet")
    assert result.stdout_bytes == FIXED.replace("Proceedings", "Procédures").encode("latin-1")
    path.write_bytes(codecs.BOM_UTF8 + BIB.encode())
    with_mark = invoke(str(path), "-o", "-", "--quiet")
    assert with_mark.stdout_bytes == codecs.BOM_UTF8 + FIXED.encode()


def test_a_latin1_file_is_written_back_as_latin1(lookups: Lookups, tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    path.write_bytes(BIB.replace("Garcia", "García").encode("latin-1"))
    lookups.builders["devlin2019bert"] = mismatch(
        work(authors=[Author(family="Kaiser", given="Łukasz"), Author(family="García")]),
        WRONG_AUTHORS,
    )
    target = tmp_path / "fixed.bib"
    result = invoke(str(path), "-o", str(target))
    assert result.exit_code == 1
    written = target.read_bytes().decode("latin-1")
    assert "author    = {Kaiser, {\\L}ukasz and García}," in written
    assert "Warning: refs.bib is not valid UTF-8, so it was read and is written as Latin-1." in (
        result.stderr
    )


# --- choosing what to fix -------------------------------------------------------------------------


def test_only_limits_the_kinds_of_change(lookups: Lookups, bib: Path) -> None:
    lookups.builders["lecun2015deep"] = unmatched(Verdict.NOT_FOUND, "Not found in Crossref")
    doi_only = invoke(str(bib), "--only", "DOIs", "-o", "-", "--quiet").stdout
    authors_only = invoke(str(bib), "--only", "author", "-o", "-", "--quiet").stdout
    comments = invoke(str(bib), "--only", "comments", "-o", "-", "--quiet").stdout
    fields = invoke(str(bib), "--only", "mismatch", "-o", "-", "--quiet").stdout
    assert doi_only == BIB.replace(
        "  year      = {2019}\n}", "  year      = {2019},\n  doi       = {10.18653/v1/n19-1423}\n}"
    )
    assert authors_only == BIB.replace(
        "{Smith, John and Garcia, Maria}", "{Devlin, Jacob and Chang, Ming-Wei}"
    )
    # Comments alone name the problems the turned-off kinds would have fixed.
    assert comments == BIB.replace(
        "@inproceedings{devlin",
        "% CiteVet: mismatch: first author John Smith is not in the record's author list\n"
        "@inproceedings{devlin",
    ).replace("@article{lecun", "% CiteVet: not found in Crossref\n@article{lecun")
    assert fields == FIXED


@pytest.mark.parametrize(
    ("only", "message"),
    [
        ("titles", "--only: unknown kind titles; choose from authors, year, venue, doi, comments"),
        ("venu", "unknown kind venu (did you mean venue?)"),
        (" , ", "--only needs at least one kind of change"),
    ],
)
def test_bad_only_values_are_usage_errors(
    lookups: Lookups, bib: Path, only: str, message: str
) -> None:
    result = invoke(str(bib), "--only", only)
    assert result.exit_code == 2
    assert message in error_line(result)
    assert lookups.calls == []


# --- refusing what cannot be fixed ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["paper.pdf", "refs.txt", "refs.md", "refs"])
def test_only_bib_files_can_be_fixed(lookups: Lookups, tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text(BIB, encoding="utf-8")
    result = invoke(str(path))
    assert result.exit_code == 2
    assert error_line(result) == (
        f"Error: citevet fix rewrites .bib files only, and {name} is not one; citevet check "
        "reads PDFs and reference lists"
    )
    assert lookups.calls == []


def test_upper_case_suffixes_are_bib_files(lookups: Lookups, tmp_path: Path) -> None:
    path = tmp_path / "REFS.BIB"
    path.write_text(BIB, encoding="utf-8")
    assert invoke(str(path)).exit_code == 1


def test_standard_input_cannot_be_fixed(lookups: Lookups) -> None:
    result = invoke("-")
    assert result.exit_code == 2
    assert "does not read standard input" in error_line(result)


def test_missing_files_and_directories_are_errors(lookups: Lookups, tmp_path: Path) -> None:
    missing = invoke("missing.bib")
    (tmp_path / "folder.bib").mkdir()
    folder = invoke(str(tmp_path / "folder.bib"))
    assert (missing.exit_code, folder.exit_code) == (2, 2)
    assert error_line(missing) == "Error: missing.bib: no such file"
    assert "is a directory" in error_line(folder)


def test_an_unreadable_file_is_an_error(lookups: Lookups, tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    path.write_bytes(b"@misc{a,\x00}")
    result = invoke(str(path))
    assert result.exit_code == 2
    assert error_line(result) == "Error: refs.bib is not a text file."
    assert lookups.calls == []


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--in-place", "-o", "x.bib"], "--in-place and --output cannot be used together"),
        (["--diff", "--in-place"], "--diff and --in-place cannot be used together"),
        (["--diff", "-o", "-"], "--diff and --output cannot be used together"),
        (["-q", "-v"], "--quiet and --verbose cannot be used together"),
    ],
)
def test_conflicting_options_are_usage_errors(
    lookups: Lookups, bib: Path, options: list[str], message: str
) -> None:
    result = invoke(str(bib), *options)
    assert result.exit_code == 2
    assert message in error_line(result)
    assert lookups.calls == []


def test_output_cannot_be_the_input(lookups: Lookups, bib: Path) -> None:
    result = invoke(str(bib), "-o", str(bib))
    assert result.exit_code == 2
    assert "is the input file; use --in-place to rewrite it" in error_line(result)
    assert bib.read_text(encoding="utf-8") == BIB


# --- lookups --------------------------------------------------------------------------------------


def test_lookup_options_reach_the_check(lookups: Lookups, bib: Path, tmp_path: Path) -> None:
    cache = tmp_path / "elsewhere.sqlite3"
    invoke(
        str(bib),
        "--offline",
        "--sources",
        "Semantic Scholar,crossref",
        "--email",
        "researcher@example.org",
        "--cache-path",
        str(cache),
        "--concurrency",
        "2",
        "--no-llm",
    )
    settings = lookups.settings
    assert settings.offline is True
    assert settings.sources == ("crossref", "semanticscholar")
    assert settings.contact_email == "researcher@example.org"
    assert settings.cache_path == cache
    assert settings.concurrency == 2
    assert settings.llm is False
    invoke(str(bib), "--no-cache")
    assert lookups.settings.use_cache is False


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--offline", "--no-cache"], "--offline and --no-cache cannot be used together"),
        (["--email", "not-an-address"], "--email needs an address such as name@example.org"),
        (["--sources", "crosref"], "unknown source crosref (did you mean crossref?)"),
        (["--concurrency", "0"], "--concurrency: "),
        (["--llm"], "--llm needs a Groq API key"),
    ],
)
def test_bad_lookup_options_are_usage_errors(
    lookups: Lookups, bib: Path, options: list[str], message: str
) -> None:
    result = invoke(str(bib), *options)
    assert result.exit_code == 2
    assert message in error_line(result)
    assert "not-an-address" not in result.stderr.replace(message, "")
    assert lookups.calls == []


def test_a_run_that_reached_no_source_writes_nothing(lookups: Lookups, bib: Path) -> None:
    lookups.builders = {
        "devlin2019bert": unmatched(Verdict.INCOMPLETE, "No sources were consulted"),
        "lecun2015deep": unmatched(Verdict.INCOMPLETE, "No sources were consulted"),
    }
    result = invoke(str(bib), "--in-place", "--offline")
    assert result.exit_code == 2
    line = error_line(result)
    assert line.startswith("Error: couldn't reach the scholarly sources; nothing was checked")
    assert "run once without --offline to fill it" in line
    assert bib.read_text(encoding="utf-8") == BIB
    assert not (bib.parent / "refs.bib.bak").exists()


def test_errors_from_the_check_are_reported_on_one_line(lookups: Lookups, bib: Path) -> None:
    lookups.error = InputError("no references found in refs.bib")
    result = invoke(str(bib))
    assert result.exit_code == 2
    assert error_line(result) == "Error: no references found in refs.bib"
    assert result.stdout == ""


def test_a_file_edited_during_the_check_is_not_overwritten(lookups: Lookups, bib: Path) -> None:
    edited = BIB.replace("Deep learning", "Deep Learning")
    lookups.during = lambda: bib.write_text(edited, encoding="utf-8")
    result = invoke(str(bib), "--in-place")
    assert result.exit_code == 2
    assert "changed while it was being checked; nothing was written" in error_line(result)
    assert bib.read_text(encoding="utf-8") == edited
    assert not (bib.parent / "refs.bib.bak").exists()


def test_parse_problems_are_shown_as_warnings(lookups: Lookups, tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    path.write_text(BIB + "\n@article{broken,\n  title = {Never closed\n", encoding="utf-8")
    lookups.builders = {}
    lookups.warnings = ["line 17: Could not read entry 'broken'"]
    result = invoke(str(path))
    assert result.exit_code == 0
    assert result.stderr.splitlines() == [
        "Warning: line 17: Could not read entry 'broken'",
        "Nothing to fix in refs.bib",
    ]


# --- output on a terminal -------------------------------------------------------------------------


def test_the_diff_is_coloured_on_a_terminal_and_cannot_drive_it() -> None:
    diff = unified_diff(
        "@misc{a,\n  note = {x}\n}\n", "@misc{a,\n  note = {y\x1b]2;t\x07}\n}\n", "a"
    )
    buffer = io.StringIO()
    cli._show_diff(diff, Console(file=buffer, force_terminal=True, color_system="standard"))
    shown = buffer.getvalue()
    assert "\x1b[1m--- a/a\x1b[0m" in shown
    assert "\x1b[32m+  note = {y]2;t}\x1b[0m" in shown
    assert "\x1b[31m-  note = {x}\x1b[0m" in shown
    assert "\x07" not in shown
    assert "\x1b]" not in shown


def test_removed_lines_starting_with_dashes_are_not_taken_for_file_names() -> None:
    diff = unified_diff("--- old note\n", "new note\n", "a")
    buffer = io.StringIO()
    cli._show_diff(diff, Console(file=buffer, force_terminal=True, color_system="standard"))
    assert "\x1b[31m---- old note\x1b[0m" in buffer.getvalue()


def test_a_piped_diff_is_exact(lookups: Lookups, tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    path.write_bytes(BIB.replace("\n", "\r\n").encode())
    result = CliRunner().invoke(cli.app, ["fix", str(path)])
    assert result.stdout_bytes.decode() == unified_diff(
        BIB.replace("\n", "\r\n"), FIXED.replace("\n", "\r\n"), "refs.bib"
    )


def test_a_piped_diff_is_in_the_files_own_encoding(lookups: Lookups, tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    latin = BIB.replace("Proceedings", "Procédures")
    path.write_bytes(latin.encode("latin-1"))
    result = invoke(str(path), "--quiet")
    expected = unified_diff(latin, FIXED.replace("Proceedings", "Procédures"), "refs.bib")
    assert "Procédures" in expected
    assert result.stdout_bytes == expected.encode("latin-1")


def test_piped_diffs_keep_the_byte_order_mark_on_the_first_line() -> None:
    marked = BibFile(b"", "a\n", "utf-8", codecs.BOM_UTF8)
    data = cli._diff_bytes(marked, "a\n", "b\n", "x")
    assert b"\n-\xef\xbb\xbfa\n+\xef\xbb\xbfb\n" in data
    wide = BibFile(b"", "a\n", "utf-16-le", codecs.BOM_UTF16_LE)
    assert cli._diff_bytes(wide, "a\n", "b\n", "x") == unified_diff("a\n", "b\n", "x").encode()


def test_quiet_prints_only_the_diff(lookups: Lookups, bib: Path) -> None:
    result = invoke(str(bib), "--quiet")
    assert result.exit_code == 1
    assert result.stderr == ""
    assert result.stdout.startswith("--- a/refs.bib\n+++ b/refs.bib\n")


def test_help_lists_the_fix_command_and_its_options() -> None:
    assert "fix" in CliRunner().invoke(cli.app, ["--help"]).stdout
    text = invoke("--help").stdout
    for option in ("--in-place", "--output", "--diff", "--only", "--offline", "--sources"):
        assert option in text
