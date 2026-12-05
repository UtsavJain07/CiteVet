"""The claims of a LaTeX report in every format."""

from __future__ import annotations

import io
import json

import pytest
from rich.console import Console
from unit.report.claims_sample import QUOTE, claim, latex_report
from unit.report.sample import CREATED, verified

from citevet.models import (
    ClaimCheck,
    ClaimLabel,
    Location,
    Report,
)
from citevet.report import table
from citevet.report.github import annotate, claim_level, step_summary, to_github
from citevet.report.html import to_html
from citevet.report.json import to_json
from citevet.report.labels import (
    claim_counts_text,
    claim_location_text,
    claim_summary,
    claims_in_order,
    claims_note,
    needs_attention,
)
from citevet.report.markdown import to_markdown

# --- labels ---------------------------------------------------------------------------------------


def test_the_summary_line_counts_every_label() -> None:
    assert claim_summary(latex_report()) == (
        "4 claims: 1 supported, 1 not supported, 2 can't tell (1 not judged)"
    )
    plain = Report(version="0.6.0", created_at=CREATED, results=[verified()])
    assert claim_summary(plain) is None


def test_claims_are_listed_most_serious_first() -> None:
    claims = latex_report().results[0].claims

    ordered = claims_in_order(claims)

    assert [c.label for c in ordered] == [
        ClaimLabel.NOT_SUPPORTED,
        ClaimLabel.SUPPORTED,
        ClaimLabel.CANT_TELL,
    ]
    assert claim_counts_text(ordered) == "3 claims: 1 not supported, 1 supported, 1 can't tell"


def test_claim_locations() -> None:
    assert claim_location_text(claim(ClaimLabel.SUPPORTED, "S.", 7)) == "sections/intro.tex:7"
    on_page = ClaimCheck(
        sentence="S.", location=Location(file="p.pdf", page=3), label="cant_tell", reason="R."
    )
    assert claim_location_text(on_page) == "page 3"
    nowhere = ClaimCheck(sentence="S.", label="cant_tell", reason="R.")
    assert claim_location_text(nowhere) is None


def test_a_claim_not_supported_needs_attention() -> None:
    lecun, graph, _ = latex_report().results

    assert needs_attention(lecun)
    assert needs_attention(graph)  # a mismatch anyway
    plain = verified().model_copy(update={"claims": lecun.claims[:1]})
    assert not needs_attention(plain)


def test_claims_note() -> None:
    stats = latex_report().stats.model_copy(
        update={"claims_left_out": 5, "claims_unavailable": "limit reached"}
    )

    assert claims_note(stats) == (
        "4 claims, 3 judged in 2 LLM calls (1,830 tokens); 1 answer taken from the cache; "
        "5 citing sentences left out by the per-document limit; judging stopped: limit reached"
    )


def test_not_supported_fails_the_check() -> None:
    lecun = latex_report().results[0]

    assert lecun.fails({"not_supported"})
    assert not lecun.entry_fails({"not_supported"})
    assert [c.line for c in (x.location for x in lecun.failing_claims({"not_supported"})) if c] == [
        30
    ]
    assert latex_report().failing({"not_supported"}) == [lecun]
    assert latex_report().claim_counts()[ClaimLabel.CANT_TELL] == 2


# --- table ----------------------------------------------------------------------------------------


def render(report: Report, *, verbose: bool, width: int = 120) -> str:
    buffer = io.StringIO()
    console = Console(file=buffer, width=width, color_system=None, force_terminal=False)
    table.render(report, console, verbose=verbose)
    return buffer.getvalue()


@pytest.mark.parametrize("width", [80, 160])
def test_the_table_shows_claims_not_supported_and_the_summary(width: int) -> None:
    text = render(latex_report(), verbose=False, width=width)
    flat = " ".join(text.split())

    assert "4 claims: 1 supported, 1 not supported, 2 can't tell (1 not judged)" in flat
    assert "✗ Not supported · sections/intro.tex:30" in flat
    assert "Deep learning needs no data" in flat
    assert "Deep nets learn layers" not in flat
    assert "Claim check:" not in flat


def test_verbose_shows_every_claim_with_its_quote_and_reason() -> None:
    text = render(latex_report(), verbose=True, width=200)
    flat = " ".join(text.split())

    assert "✓ Supported · sections/intro.tex:12" in flat
    assert f"Abstract: “{QUOTE}” — The abstract says otherwise." in flat
    assert "? Can't tell · sections/intro.tex:41" in flat
    assert "no abstract available" in flat
    assert "Claim check: 4 claims, 3 judged in 2 LLM calls (1,830 tokens)" in flat
    assert "\x1b" not in text
    assert "<script>alert(1)</script>" in flat


# --- markdown -------------------------------------------------------------------------------------


def test_markdown_has_a_claims_section_per_reference() -> None:
    text = to_markdown(latex_report())

    assert "4 claims: 1 supported, 1 not supported, 2 can't tell (1 not judged)" in text
    claims = text.split("### Claims", 1)[1]
    assert claims.index("lecun2015deep") < claims.index("smith2019graph")
    assert "<details open>\n<summary><strong>lecun2015deep</strong>: 3 claims: 1 not supported" in (
        claims
    )
    assert "<details>\n<summary><strong>smith2019graph</strong>: 1 claim: 1 can't tell" in claims
    assert "| sections/intro.tex:30 | ✗ Not supported | Deep learning needs no data" in claims
    assert "“learn representations of data”<br>The abstract says otherwise." in claims


def test_markdown_escapes_citing_sentences() -> None:
    row = next(line for line in to_markdown(latex_report()).splitlines() if "Pipes" in line)

    assert "Pipes \\| \\`ticks\\` &lt;script&gt;" in row
    assert "@⁠someone #⁠12" in row
    assert "\\[x\\](https://e.com)" in row
    assert "\x1b" not in row
    assert row.count(" | ") == 3


# --- html -----------------------------------------------------------------------------------------


def test_html_lists_the_claims_of_each_entry() -> None:
    page = to_html(latex_report())

    assert "4 claims: 1 supported, 1 not supported, 2 can&#x27;t tell (1 not judged)" in page
    assert '<details class="cv-more cv-claims" open><summary>3 claims: 1 not supported' in page
    assert '<li class="cv-claim cv-not-found"><span class="cv-claim-label">' in page
    assert f"Abstract: “{QUOTE}”" in page
    assert '<span class="cv-where">sections/intro.tex:30</span>' in page
    assert "<script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "\x1b" not in page


def test_the_html_page_policy_still_matches_its_stylesheet() -> None:
    page = to_html(latex_report())

    assert ".cv-claim-label" in page
    assert "style-src 'sha256-" in page


# --- json -----------------------------------------------------------------------------------------


def test_json_carries_the_claims_and_reads_back() -> None:
    report = latex_report()
    data = json.loads(to_json(report))

    assert data["schema_version"] == "1"
    first = data["results"][0]["claims"][1]
    assert first == {
        "sentence": "Deep learning needs no data [lecun2015deep].",
        "location": {"file": "sections/intro.tex", "line": 30, "end_line": None, "page": None},
        "label": "not_supported",
        "quote": "learn representations of data",
        "reason": "The abstract says otherwise.",
        "model": "openai/gpt-oss-120b",
    }
    assert data["stats"]["claims_judged"] == 3
    assert Report.model_validate_json(to_json(report)) == report


def test_reports_without_claims_read_as_before() -> None:
    old = json.loads(to_json(Report(version="0.5.0", created_at=CREATED, results=[verified()])))
    for result in old["results"]:
        del result["claims"]
    for name in [key for key in old["stats"] if key.startswith("claim")]:
        del old["stats"][name]

    restored = Report.model_validate(old)

    assert restored.results[0].claims == []
    assert restored.stats.claims == 0


# --- github ---------------------------------------------------------------------------------------

DEFAULT = frozenset({"not_found", "mismatch"})


def test_claims_not_supported_are_annotated_at_their_citing_lines() -> None:
    lines = to_github(latex_report(), path="paper/paper.tex", fail_on=DEFAULT, latex=True)

    notice, *commands = lines.splitlines()
    assert "4 claims: 1 supported, 1 not supported, 2 can't tell (1 not judged)" in notice
    claims = [c for c in commands if "claim not supported" in c]
    assert len(claims) == 1
    assert claims[0].startswith(
        "::warning file=paper/sections/intro.tex,line=30,endLine=30,"
        "title=CiteVet%3A claim not supported::lecun2015deep: The abstract says otherwise."
    )
    assert "%0AAbstract: “learn representations of data”" in claims[0]
    assert "%0ASentence: Deep learning needs no data [lecun2015deep]." in claims[0]


def test_entries_of_a_latex_source_are_annotated_in_its_bibliography() -> None:
    commands = to_github(latex_report(), path="paper/paper.tex", fail_on=DEFAULT, latex=True)

    entries = [c for c in commands.splitlines() if "CiteVet%3A Mismatch" in c]
    assert entries
    assert entries[0].startswith("::error file=paper/refs.bib,line=25,endLine=31,")
    named = to_github(
        latex_report(), path="paper/paper.tex", fail_on=DEFAULT, latex=True, bib_path="lib.bib"
    )
    assert "::error file=lib.bib,line=25,endLine=31," in named


def test_fail_on_not_supported_makes_the_claim_an_error_not_the_entry() -> None:
    fail_on = frozenset({"not_supported"})
    found = annotate(latex_report(), file="paper.tex", fail_on=fail_on, folder=".")

    levels = {(a.title, a.level.value) for a in found}
    assert ("CiteVet: claim not supported", "error") in levels
    assert all(not a.title.startswith("CiteVet: Verified") for a in found)
    assert claim_level(latex_report().results[0].claims[0], fail_on) is None


def test_claims_of_other_inputs_are_not_annotated() -> None:
    lines = to_github(latex_report(), path="paper/paper.tex", fail_on=DEFAULT)

    assert "claim not supported" not in lines


def test_the_job_summary_notes_claims_without_a_line() -> None:
    report = latex_report()
    pdf_claim = (
        report.results[0]
        .claims[1]
        .model_copy(update={"location": Location(file="paper.pdf", page=4)})
    )
    lecun = report.results[0].model_copy(update={"claims": [pdf_claim]})
    on_pages = report.model_copy(update={"results": [lecun]})

    text = step_summary(on_pages, path="paper.pdf", fail_on=DEFAULT, latex=True)

    assert "1 claim to look at has no line in a file to annotate" in text


def test_a_claim_without_label_problems_gets_no_annotation() -> None:
    supported = verified().model_copy(
        update={"claims": [claim(ClaimLabel.SUPPORTED, "Fine [x].", 3, quote=QUOTE)]}
    )
    report = Report(version="0.6.0", created_at=CREATED, results=[supported])

    assert annotate(report, file="paper.tex", fail_on=DEFAULT, folder=".") == []
