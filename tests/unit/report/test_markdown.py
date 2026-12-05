from __future__ import annotations

import re

import pytest
from unit.report.sample import all_verified_report, mismatch, reference, sample_report

from citevet.models import Match, Report, Work
from citevet.report.markdown import escape, to_markdown

WJ = "\u2060"
"""The invisible word joiner placed after ``@`` and ``#``."""


@pytest.fixture(scope="module")
def markdown() -> str:
    return to_markdown(sample_report())


def cells(row: str) -> list[str]:
    """Split a table row the way GitHub does: a backslash escapes the next character."""
    parts: list[str] = []
    current = ""
    escaped = False
    for char in row:
        if escaped:
            current += char
            escaped = False
        elif char == "\\":
            current += char
            escaped = True
        elif char == "|":
            parts.append(current)
            current = ""
        else:
            current += char
    parts.append(current)
    return [part.strip() for part in parts[1:-1]]


def table_rows(markdown: str, header: str) -> list[list[str]]:
    """The body rows of the table whose header line is ``header``."""
    lines = markdown.splitlines()
    start = lines.index(header) + 2
    rows: list[list[str]] = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append(cells(line))
    return rows


PROBLEMS = "| Entry | Line | Verdict | Details |"
VERIFIED = "| Entry | Line | Details |"


def test_title_and_one_line_totals(markdown: str) -> None:
    assert markdown.startswith("## CiteVet report: refs.bib\n\n")
    assert (
        "**10 references checked** in 12.3 s: ⚠ 1 mismatch · ✗ 2 not found · ⏸ 1 incomplete"
        " · – 1 can't check · ✓ 5 verified\\\n"
        "Flags: 1 retracted · 1 duplicate · 1 published version available · 2 DOIs to add"
    ) in markdown


def test_problems_come_first_in_one_table(markdown: str) -> None:
    rows = table_rows(markdown, PROBLEMS)
    keys = [row[0].split("<br>")[0] for row in rows]
    assert keys == [
        "smith2019graph",
        "nguyen2021quantum",
        "odd\\|key\\`&lt;i&gt;",
        "wakefield1998",
        "lecun2015nature",
        "chen2021survey",
        "pytorch",
    ]
    assert [row[2] for row in rows] == [
        "⚠ Mismatch",
        "✗ Not found",
        "✗ Not found",
        "✓ Verified",
        "✓ Verified",
        "⏸ Incomplete",
        "– Can't check",
    ]
    assert markdown.index("### Needs attention") < markdown.index("<details>")


def test_every_row_keeps_its_columns_even_with_pipes_in_the_text(markdown: str) -> None:
    assert all(len(row) == 4 for row in table_rows(markdown, PROBLEMS))
    assert all(len(row) == 3 for row in table_rows(markdown, VERIFIED))


def test_rows_show_line_title_summary_and_evidence(markdown: str) -> None:
    row = table_rows(markdown, PROBLEMS)[0]
    assert row[0] == "smith2019graph<br>*Graph Attention Networks*"
    assert row[1] == "25"
    details = row[3].split("<br>")
    assert details[0].startswith("Matches Semantic Scholar arXiv:1710.10903, but first author")
    assert details[-1] == (
        "Evidence: [semanticscholar.org/paper/33998aff64ce51df8dee45989cdca4b6b…]"
        "(https://www.semanticscholar.org/paper/33998aff64ce51df8dee45989cdca4b6b1329ec4)"
    )


def test_major_issues_come_before_minor_and_the_summary_is_not_repeated(markdown: str) -> None:
    details = table_rows(markdown, PROBLEMS)[0][3].split("<br>")
    assert details[1:3] == [
        "**Major:** Venue differs: cited CVPR, record ICLR",
        "Minor: Year differs: cited 2019, record 2018",
    ]
    assert not any("**Major:** First author" in line for line in details)


def test_a_not_found_entry_lists_its_doi_problem(markdown: str) -> None:
    details = table_rows(markdown, PROBLEMS)[1][3]
    assert details == (
        "Not found in Crossref, Semantic Scholar or OpenAlex"
        "<br>**Major:** DOI 10.1234/qgb.2021.001 is not registered"
    )


def test_flags_link_their_dois(markdown: str) -> None:
    retracted = table_rows(markdown, PROBLEMS)[3][3].split("<br>")
    assert retracted[1] == "**Retracted**"
    assert retracted[2] == (
        "DOI available: [10.1016/s0140-6736(97)11096-0]"
        "(https://doi.org/10.1016/s0140-6736%2897%2911096-0)"
    )
    assert "Duplicate of lecun2015deep" in table_rows(markdown, PROBLEMS)[4][3]
    assert (
        "Published version: [10.5555/3295222.3295349](https://doi.org/10.5555/3295222.3295349)"
        in markdown
    )


def test_links_percent_encode_parentheses_so_they_stay_whole(markdown: str) -> None:
    targets = re.findall(r"\]\(([^)]*)\)", markdown)
    assert "https://doi.org/10.1016/s0140-6736%2897%2911096-0" in targets
    assert all(" " not in target and "<" not in target for target in targets)


def test_verified_entries_are_folded_into_details(markdown: str) -> None:
    block = markdown[markdown.index("<details>") : markdown.index("</details>")]
    assert "<summary>3 verified entries</summary>\n\n|" in block
    keys = [row[0].split("<br>")[0] for row in table_rows(markdown, VERIFIED)]
    assert keys == ["lecun2015deep", "he2016residual", "vaswani2017attention"]
    he2016 = table_rows(markdown, VERIFIED)[1][2]
    assert "Minor: Year differs: cited 2015, record 2016" in he2016
    assert "Evidence: [doi.org/10.1109/cvpr.2016.90](https://doi.org/10.1109/cvpr.2016.90)" in (
        he2016
    )


def test_user_text_cannot_inject_markup_or_html(markdown: str) -> None:
    row = table_rows(markdown, PROBLEMS)[2]
    assert row[0] == (
        "odd\\|key\\`&lt;i&gt;<br>*Pipes \\| and \\`ticks\\` &lt;script&gt;alert(1)&lt;/script&gt;"
        " \\[click\\](https://example.com) \\*sta…*"
    )
    for raw in ("<script>", "<i>", "<b>", "[click](https://example.com)"):
        assert raw not in markdown


def test_warnings_are_listed_escaped(markdown: str) -> None:
    assert "### Warnings\n\n- line 80: unexpected \\`}\\` \\| &lt;b&gt;bold&lt;/b&gt; in entry" in (
        markdown
    )


def test_footer_names_the_tool_version_and_time(markdown: str) -> None:
    assert markdown.endswith(
        "<sub>Generated by [CiteVet](https://github.com/UtsavJain07/CiteVet) 0.1.0 "
        "on 2026-12-04 09:30 UTC</sub>\n"
    )


def test_wording_stays_neutral(markdown: str) -> None:
    lowered = markdown.lower()
    assert "fake" not in lowered
    assert "hallucinat" not in lowered


def test_verified_block_can_be_left_out() -> None:
    markdown = to_markdown(sample_report(), show_verified=False)
    assert "<details>" not in markdown
    assert "3 verified entries not shown." in markdown
    assert "wakefield1998" in markdown


def test_a_clean_report_says_nothing_needs_attention() -> None:
    markdown = to_markdown(all_verified_report())
    assert "Nothing needs attention." in markdown
    assert "### Needs attention" not in markdown
    assert "<summary>1 verified entry</summary>" in markdown
    assert "### Warnings" not in markdown


def test_a_report_without_input_name_or_timing_still_renders() -> None:
    report = sample_report().model_copy(update={"input": None, "results": [mismatch()]})
    report.stats.seconds = 0
    markdown = to_markdown(report)
    assert markdown.startswith("## CiteVet report\n\n**1 reference checked**: ⚠ 1 mismatch\n")


def test_only_http_links_are_made() -> None:
    result = mismatch()
    assert result.match is not None
    work = Work(source="other", id="x", url="javascript:alert(1)")
    result = result.model_copy(
        update={"match": Match.model_validate({**dict(result.match), "work": work})}
    )
    markdown = to_markdown(Report.model_validate({**dict(sample_report()), "results": [result]}))
    assert "Evidence: javascript:alert(1)" in markdown
    assert "](javascript" not in markdown


@pytest.mark.parametrize(
    ("text", "line_start", "expected"),
    [
        ("plain words", False, "plain words"),
        ("a | b", False, "a \\| b"),
        (
            "`code` *em* _em_ ~del~ [x](y) $m$",
            False,
            "\\`code\\` \\*em\\* \\_em\\_ \\~del\\~ \\[x\\](y) \\$m\\$",
        ),
        ("<b>&amp;</b>", False, "&lt;b&gt;&amp;amp;&lt;/b&gt;"),
        ("back\\slash", False, "back\\\\slash"),
        ("two\nlines", False, "two lines"),
        ("# heading", False, f"#{WJ} heading"),
        ("# heading", True, f"\\#{WJ} heading"),
        ("Could not read @article entry", False, f"Could not read @{WJ}article entry"),
        ("Fixes #12 and owner/repo#3", False, f"Fixes #{WJ}12 and owner/repo#{WJ}3"),
        ("@octocat said so", True, f"@{WJ}octocat said so"),
        ("mail me@example.org", False, f"mail me@{WJ}example.org"),
        ("- item", True, "\\- item"),
        ("1999. A year", True, "1999\\. A year"),
        ("> quote", True, "&gt; quote"),
    ],
)
def test_escape(text: str, line_start: bool, expected: str) -> None:
    assert escape(text, line_start=line_start) == expected


def test_user_text_cannot_mention_people_or_link_issues_on_github() -> None:
    result = mismatch()
    cited = reference("lecun2015deep#2", 3, "Fixing bug #12 with help from @octocat")
    report = sample_report().model_copy(
        update={
            "results": [result.model_copy(update={"reference": cited})],
            "warnings": ["line 7: Could not read @article entry"],
        }
    )
    markdown = to_markdown(report)
    assert re.search(f"@(?!{WJ})", markdown) is None
    assert re.search(r"#\d", markdown) is None
    assert f"lecun2015deep#{WJ}2<br>*Fixing bug #{WJ}12 with help from @{WJ}octocat*" in markdown
    assert f"- line 7: Could not read @{WJ}article entry" in markdown


def test_link_destinations_keep_their_at_signs_and_fragments() -> None:
    result = mismatch()
    assert result.match is not None
    work = Work(source="other", id="x", url="https://example.org/@lab/paper#section-2")
    result = result.model_copy(
        update={"match": Match.model_validate({**dict(result.match), "work": work})}
    )
    markdown = to_markdown(Report.model_validate({**dict(sample_report()), "results": [result]}))
    assert f"[example.org/@{WJ}lab/paper#{WJ}section-2]" in markdown
    assert "(https://example.org/@lab/paper#section-2)" in markdown


def test_escape_drops_control_characters() -> None:
    assert escape("Deep\x1b[2J learning\x07\r\nnext") == "Deep\\[2J learning next"
