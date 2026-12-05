from __future__ import annotations

import io
import re

import pytest
from rich.console import Console
from unit.report.sample import (
    HOSTILE_TITLE,
    all_verified_report,
    not_found,
    reference,
    sample_report,
)

from citevet.models import CheckResult, Match, Reference, Report, Verdict, Work
from citevet.report.table import TABLE_MIN_WIDTH, render


def rendered(report: Report, width: int, **options: bool) -> str:
    buffer = io.StringIO()
    render(report, Console(file=buffer, width=width, color_system=None), **options)
    return buffer.getvalue()


def table_row(output: str, key: str) -> int:
    """Line number of the table row that starts with ``key``."""
    for number, line in enumerate(output.splitlines()):
        if re.match(rf"\s?{re.escape(key)}\s", line):
            return number
    raise AssertionError(f"no row for {key}")


def listing(output: str, key: str) -> int:
    """Line number of the list heading for ``key``."""
    for number, line in enumerate(output.splitlines()):
        if f"  {key}  " in line and not line.startswith(" "):
            return number
    raise AssertionError(f"no heading for {key}")


ORDER = [
    "smith2019graph",
    "nguyen2021quantum",
    "wakefield1998",
    "lecun2015nature",
    "chen2021survey",
    "pytorch",
    "lecun2015deep",
    "he2016residual",
    "vaswani2017attention",
]


def test_heading_gives_totals_and_flags() -> None:
    output = rendered(sample_report(), 100)
    assert output.startswith("refs.bib: 10 references checked in 12.3 s\n")
    assert "⚠ 1 mismatch · ✗ 2 not found · ⏸ 1 incomplete · – 1 can't check · ✓ 5 verified" in (
        output
    )
    assert "Flags: 1 retracted · 1 duplicate · 1 published version available · 2 DOIs to add" in (
        output
    )


def test_wide_console_gets_a_table_with_problems_first() -> None:
    output = rendered(sample_report(), 100)
    header = output.splitlines()[4]
    for column in ("Entry", "Verdict", "Title", "Details"):
        assert column in header
    rows = [table_row(output, key) for key in ORDER]
    assert rows == sorted(rows)
    assert all(len(line) <= 100 for line in output.splitlines())


def test_table_rows_show_line_verdict_summary_issues_flags_and_link() -> None:
    output = rendered(sample_report(), 140)
    lines = output.splitlines()
    row = table_row(output, "smith2019graph")
    assert "⚠ Mismatch" in lines[row]
    assert "line 25" in lines[row + 1]
    block = "\n".join(lines[row : row + 8])
    assert "Matches Semantic Scholar arXiv:1710.10903, but first author John" in block
    assert "• Venue differs: cited CVPR, record ICLR" in block
    assert "https://www.semanticscholar.org/paper/" in block
    retracted = "\n".join(lines[table_row(output, "wakefield1998") :][:6])
    assert "Retracted" in retracted
    assert "DOI available: 10.1016/s0140-6736(97)11096-0" in retracted


def test_narrow_console_gets_a_list_with_the_same_order() -> None:
    output = rendered(sample_report(), 80)
    assert "Details" not in output
    headings = [listing(output, key) for key in ORDER]
    assert headings == sorted(headings)
    assert "⚠ Mismatch  smith2019graph  line 25  Graph Attention Networks" in output
    assert "  • Venue differs: cited CVPR, record ICLR" in output


def test_list_lines_fit_the_console_without_trailing_spaces() -> None:
    for width in (40, 60, 80, TABLE_MIN_WIDTH - 1):
        lines = rendered(sample_report(), width, verbose=True).splitlines()
        assert all(len(line) <= width for line in lines), width
        assert all(line == line.rstrip() for line in lines), width


def test_links_are_never_cut_short() -> None:
    url = "https://www.semanticscholar.org/paper/33998aff64ce51df8dee45989cdca4b6b1329ec4"
    output = rendered(sample_report(), 80)
    assert f"  {url}\n" in output
    narrow = rendered(sample_report(), 50)
    assert url in "".join(line.strip() for line in narrow.splitlines())


def test_verified_entries_stay_compact() -> None:
    output = rendered(sample_report(), 80)
    lines = output.splitlines()
    start = listing(output, "lecun2015deep")
    assert lines[start + 1 : start + 4] == [
        "  Matches Crossref 10.1038/nature14539",
        "  https://doi.org/10.1038/nature14539",
        "✓ Verified  he2016residual  line 9  Deep Residual Learning for Image Recognition",
    ]
    assert "Year differs: cited 2015" not in output


def test_verbose_adds_minor_notes_attempts_and_source_totals() -> None:
    output = rendered(sample_report(), 80, verbose=True)
    assert "  · Year differs: cited 2015, record 2016" in output
    assert "  ↳ OpenAlex search: unavailable (daily budget used up)" in output
    assert "  ↳ Crossref DOI lookup: match, cached" in output
    assert "Sources: Crossref: 14 requests (3 cached); OpenAlex: 2 requests (unavailable:" in output


def test_hiding_verified_entries_keeps_flagged_ones() -> None:
    output = rendered(sample_report(), 100, show_verified=False)
    for key in ("wakefield1998", "lecun2015nature", "pytorch"):
        table_row(output, key)
    for key in ("lecun2015deep", "he2016residual", "vaswani2017attention"):
        with pytest.raises(AssertionError):
            table_row(output, key)
    assert "3 verified entries not shown." in output


def test_a_clean_report_with_verified_hidden_says_so() -> None:
    output = rendered(all_verified_report(), 80, show_verified=False)
    assert "Nothing needs attention." in output
    assert "1 verified entry not shown." in output


def test_warnings_are_printed_after_the_entries() -> None:
    output = rendered(sample_report(), 80)
    assert output.rstrip().endswith("Warning: line 80: unexpected `}` | <b>bold</b> in entry")


@pytest.mark.parametrize("width", [80, 120])
def test_square_brackets_are_shown_not_read_as_markup(width: int) -> None:
    result = not_found().model_copy(
        update={"reference": reference("key[1]", 3, "[bold red]Loud[/] titles [link=x]here")}
    )
    output = rendered(sample_report().model_copy(update={"results": [result]}), width)
    # The table wraps titles at spaces, so look for each word.
    for token in ("key[1]", "[bold", "red]Loud[/]", "[link=x]here"):
        assert token in output


@pytest.mark.parametrize("width", [99, 200])
def test_hostile_titles_are_shown_as_written(width: int) -> None:
    output = rendered(sample_report(), width)
    # Titles are shortened for display, so only the start is certain to be shown.
    for token in HOSTILE_TITLE.split()[:5]:
        assert token in output


def test_missing_fields_do_not_break_either_layout() -> None:
    bare = CheckResult(
        reference=Reference(id="bare", index=0, raw="@misc{bare}", key="bare"),
        verdict=Verdict.INCOMPLETE,
        summary="",
    )
    report = sample_report().model_copy(update={"results": [bare], "input": None, "warnings": []})
    report.stats.seconds = 0
    for width in (40, 120):
        output = rendered(report, width, verbose=True)
        assert output.startswith("1 reference checked\n")
        assert "bare" in output
    assert "(no title)" in rendered(report, 120)


def test_an_empty_report_prints_only_the_heading() -> None:
    report = sample_report().model_copy(update={"results": [], "warnings": []})
    assert rendered(report, 80) == "refs.bib: 0 references checked in 12.3 s\n"


def test_wording_stays_neutral() -> None:
    for width in (80, 120):
        output = rendered(sample_report(), width, verbose=True).lower()
        assert "fake" not in output
        assert "hallucinat" not in output


def test_colours_follow_the_verdict() -> None:
    buffer = io.StringIO()
    console = Console(file=buffer, width=80, color_system="standard", force_terminal=True)
    render(sample_report(), console)
    assert "\x1b[" in buffer.getvalue()
    assert "Mismatch" in buffer.getvalue()


@pytest.mark.parametrize("width", [80, 120])
def test_control_characters_from_the_data_never_reach_the_terminal(width: int) -> None:
    escape = "\x1b]0;retitled\x07\x1b[2J\x9b"
    result = not_found().model_copy(
        update={
            "reference": reference(f"key{escape}", 3, f"Title{escape}"),
            "summary": f"Not found{escape}",
        }
    )
    report = sample_report().model_copy(
        update={"results": [result], "warnings": [f"line 9: bad{escape}"], "input": f"x{escape}"}
    )
    output = rendered(report, width, verbose=True)
    assert "\x1b" not in output
    assert "\x9b" not in output
    assert "Not found]0;retitled[2J" in output


@pytest.mark.parametrize("width", [80, TABLE_MIN_WIDTH + 20])
def test_only_web_links_become_terminal_links(width: int) -> None:
    def linked(key: str, url: str) -> CheckResult:
        work = Work(source="crossref", id=key, url=url, title="A title", year=2020)
        return CheckResult(
            reference=reference(key, 1, "A title"),
            verdict=Verdict.VERIFIED,
            summary="Matches Crossref",
            match=Match(work=work, method="search", title_score=100.0, author_match=True),
        )

    web = "https://doi.org/10.1000/abc"
    others = ["javascript:alert(1)", "file:///etc/passwd", "data:text/html,hi"]
    results = [linked("web", web), *(linked(f"other{i}", url) for i, url in enumerate(others))]
    report = all_verified_report().model_copy(update={"results": results})
    buffer = io.StringIO()
    console = Console(file=buffer, width=width, force_terminal=True, color_system="standard")
    render(report, console)
    output = buffer.getvalue()
    targets = re.findall(r"\x1b\]8;[^;]*;([^\x1b]*)\x1b\\", output)
    assert set(targets) - {""} == {web}
    for url in others:
        assert url in output
