"""The HTML report: a self-contained page, problems first, everything from outside escaped."""

from __future__ import annotations

import base64
import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner
from unit.report.sample import (
    AGENT_HOSTILE,
    HOSTILE_TITLE,
    all_verified_report,
    mismatch,
    pdf_report,
    sample_report,
)

from citevet import api, cli
from citevet.models import Match, Report, Work
from citevet.report.html import STYLESHEET, VERDICT_CLASSES, report_body, to_html


class Page(HTMLParser):
    """The parts of a page the tests look at: elements with their attributes, and the text."""

    def __init__(self, html: str) -> None:
        super().__init__(convert_charrefs=True)
        self.elements: list[tuple[str, dict[str, str | None]]] = []
        self.text: list[str] = []
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.elements.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        self.text.append(data)

    def all(self, tag: str) -> list[dict[str, str | None]]:
        return [attrs for name, attrs in self.elements if name == tag]


@pytest.fixture(scope="module")
def html() -> str:
    return to_html(sample_report())


@pytest.fixture(scope="module")
def page(html: str) -> Page:
    return Page(html)


def keys_in(fragment: str) -> list[str]:
    return re.findall(r'<code class="cv-key">([^<]*)</code>', fragment)


# --- a page that stands alone -------------------------------------------------------------------


def test_one_self_contained_page(html: str, page: Page) -> None:
    assert html.startswith('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">')
    assert html.endswith("</body>\n</html>\n")
    assert "<title>CiteVet report: refs.bib</title>" in html
    assert f"<style>{STYLESHEET}</style>" in html
    # Nothing to fetch: no scripts, stylesheets, images, fonts or frames.
    for tag in ("script", "link", "img", "iframe", "object", "embed"):
        assert page.all(tag) == [], tag
    assert "@import" not in STYLESHEET
    assert "url(" not in STYLESHEET
    assert "@font-face" not in STYLESHEET
    # Styles live in the stylesheet only, so the body also works under a strict policy.
    assert all("style" not in attrs for _, attrs in page.elements)


def test_the_page_declares_a_policy_that_allows_only_its_own_stylesheet(page: Page) -> None:
    metas = [attrs for attrs in page.all("meta") if attrs.get("http-equiv")]
    assert len(metas) == 1
    policy = metas[0]["content"] or ""
    digest = base64.b64encode(hashlib.sha256(STYLESHEET.encode()).digest()).decode()
    assert policy == (
        f"default-src 'none'; style-src 'sha256-{digest}'; img-src data:; base-uri 'none'; "
        "form-action 'none'"
    )


def test_readable_in_light_and_dark_mode() -> None:
    assert "color-scheme: light dark;" in STYLESHEET
    assert "@media (prefers-color-scheme: dark)" in STYLESHEET
    for tone in VERDICT_CLASSES.values():
        assert f".{tone} {{ --cv-tone:" in STYLESHEET
    assert "system-ui" in STYLESHEET
    assert ":focus-visible" in STYLESHEET


def test_body_alone_has_no_page_around_it() -> None:
    body = report_body(sample_report())
    assert body.startswith('<div class="cv-report">\n<header>\n<h1>CiteVet report: refs.bib</h1>')
    assert "<html" not in body
    assert "<style" not in body
    assert "<meta" not in body


# --- order and content --------------------------------------------------------------------------


def test_totals_and_flags(html: str) -> None:
    assert '<p class="cv-totals"><strong>10 references checked</strong> in 12.3 s</p>' in html
    assert (
        '<li class="cv-mismatch"><span aria-hidden="true">⚠</span> 1 mismatch</li>'
        '<li class="cv-not-found"><span aria-hidden="true">✗</span> 2 not found</li>'
    ) in html
    assert (
        "Flags: 1 retracted · 1 duplicate · 1 published version available · 2 DOIs to add"
    ) in html


def test_problems_first_then_verified_entries_folded_away(html: str) -> None:
    attention, verified = html.split('<details class="cv-folded">')
    assert '<h2 id="cv-attention">Needs attention (7)</h2>' in attention
    assert keys_in(attention) == [
        "smith2019graph",
        "nguyen2021quantum",
        "odd|key`&lt;i&gt;",
        "wakefield1998",
        "lecun2015nature",
        "chen2021survey",
        "pytorch",
    ]
    assert '<summary><h2 id="cv-verified">3 verified entries</h2></summary>' in verified
    assert keys_in(verified) == ["lecun2015deep", "he2016residual", "vaswani2017attention"]


def test_each_entry_shows_its_verdict_line_and_details(html: str) -> None:
    entry = html.split('id="cv-r3">', 1)[1].split("</li>\n<li", 1)[0]
    assert entry.startswith(
        '\n<div class="cv-head"><span class="cv-verdict"><span aria-hidden="true">⚠</span> '
        'Mismatch</span><code class="cv-key">smith2019graph</code>'
        '<span class="cv-where">line 25</span></div>'
    )
    assert '<p class="cv-title" dir="auto">Graph Attention Networks</p>' in entry
    # The first major issue is already in the summary and is not repeated.
    assert entry.lower().count("first author john smith is not in the record") == 1
    assert (
        '<ul class="cv-issues"><li class="cv-major"><strong>Major:</strong> Venue differs: cited '
        'CVPR, record ICLR</li><li class="cv-minor">Minor: Year differs: cited 2019, record 2018'
        "</li></ul>"
    ) in entry
    assert (
        'Evidence: <a href="https://www.semanticscholar.org/paper/'
        '33998aff64ce51df8dee45989cdca4b6b1329ec4" rel="noopener noreferrer">'
    ) in entry
    assert (
        '<details class="cv-more"><summary>Sources asked: 2 requests</summary><ul>'
        "<li>Crossref search: no match, 5 candidates, 380 ms</li>"
        "<li>Semantic Scholar search: match, 1 candidate, 990 ms</li></ul></details>"
    ) in entry
    assert "<summary>As written in the input</summary>" in entry


def test_flags(html: str) -> None:
    assert '<li class="cv-retracted"><strong>Retracted</strong></li>' in html
    assert (
        'DOI available: <a href="https://doi.org/10.1016/s0140-6736(97)11096-0" '
        'rel="noopener noreferrer">10.1016/s0140-6736(97)11096-0</a>'
    ) in html
    assert (
        'Published version: <a href="https://doi.org/10.5555/3295222.3295349" '
        'rel="noopener noreferrer">10.5555/3295222.3295349</a>'
    ) in html
    # A duplicate points at the entry it repeats, further down the same page.
    assert '<li>Duplicate of <a href="#cv-r0">lecun2015deep</a></li>' in html
    assert 'id="cv-r0"' in html


def test_verified_entries_do_not_repeat_the_entry_as_written(html: str) -> None:
    verified = html.split('<details class="cv-folded">')[1]
    assert "As written in the input" not in verified


def test_warnings_come_before_the_entries(html: str) -> None:
    assert html.index("1 warning about the input") < html.index("Needs attention")
    assert "<li>line 80: unexpected `}` | &lt;b&gt;bold&lt;/b&gt; in entry</li>" in html


def test_footer_names_the_version_date_and_requests(html: str) -> None:
    assert (
        'Generated by <a href="https://github.com/UtsavJain07/CiteVet" '
        'rel="noopener noreferrer">CiteVet</a> 0.1.0 on 2026-12-04 09:30 UTC.'
    ) in html
    assert "<li>Crossref: 14 requests (3 cached)</li>" in html
    assert "<li>OpenAlex: 2 requests (unavailable: daily budget used up)</li>" in html


def test_pdf_entries_show_pages_and_language_model_help() -> None:
    html = to_html(pdf_report())
    assert '<span class="cv-where">page 12</span>' in html
    assert '<span class="cv-where">page 13</span>' in html
    assert '<span class="cv-where">line' not in html
    assert (
        '<p class="cv-meta">Language model: 4 LLM calls (5,210 tokens); 1 answer taken from the '
        "cache</p>"
    ) in html
    assert '<p class="cv-assist">LLM-assisted: fields read by a language model</p>' in html
    assert "LLM-assisted: match found by the recovery agent" in html
    assert "<summary>Recovery agent: 3 steps</summary>" in html
    assert (
        "<li>Recovery 1: search DBLP for Smith 2021 “quantum hypergraph” → DBLP: no candidates</li>"
    ) in html


def test_text_references_without_a_title_show_the_printed_string() -> None:
    html = to_html(pdf_report())
    assert (
        '<p class="cv-title" dir="auto">A. Vaswani et al. Atention is all you ned. NIPS, 2017.</p>'
    ) in html


def test_nothing_to_fix() -> None:
    html = to_html(all_verified_report())
    assert '<p class="cv-meta">Nothing needs attention.</p>' in html
    assert "Needs attention (" not in html
    assert "1 verified entry" in html


def test_only_problems() -> None:
    html = to_html(sample_report(), show_verified=False)
    assert '<details class="cv-folded">' not in html
    assert '<p class="cv-meta">3 verified entries not shown.</p>' in html
    assert "lecun2015deep</code>" not in html
    # The duplicate's original is not on the page, so it is named without a link.
    assert "<li>Duplicate of lecun2015deep</li>" in html


def test_an_empty_report() -> None:
    html = to_html(sample_report().model_copy(update={"results": [], "warnings": []}))
    assert "<strong>0 references checked</strong>" in html
    assert "Needs attention" not in html
    assert "Nothing needs attention." not in html


# --- escaping and links -------------------------------------------------------------------------


def test_text_from_the_input_is_escaped(html: str, page: Page) -> None:
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<b>bold</b>" not in html
    assert "<i>" not in html
    # The hostile title reads as written once the escaping is undone.
    text = " ".join("".join(page.text).split())
    assert " ".join(HOSTILE_TITLE.split()) in text


def test_agent_text_is_escaped() -> None:
    html = to_html(pdf_report())
    assert "<b>instructions</b>" not in html
    assert "Ignore | `previous` &lt;b&gt;instructions&lt;/b&gt;" in html
    assert AGENT_HOSTILE.split("<b>")[0] in html


def test_every_outside_link_opens_without_a_referrer(page: Page) -> None:
    links = page.all("a")
    assert links
    for attrs in links:
        href = attrs["href"] or ""
        if href.startswith("#"):
            continue
        assert href.startswith("https://"), href
        assert attrs["rel"] == "noopener noreferrer"


def test_quotes_in_links_cannot_break_out_of_the_attribute() -> None:
    work = Work(
        source="crossref", id="x", url='https://example.org/a"onmouseover="alert(1)', title="T"
    )
    report = sample_report().model_copy(
        update={
            "results": [
                mismatch().model_copy(
                    update={
                        "match": Match(
                            work=work, method="search", title_score=100.0, author_match=True
                        )
                    }
                )
            ]
        }
    )
    html = to_html(report)
    assert 'href="https://example.org/a&quot;onmouseover=&quot;alert(1)"' in html
    assert ' onmouseover="' not in html


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(document.cookie)",
        "JaVaScRiPt:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "file:///etc/passwd",
        "https://exa mple.org/space",
        "//evil.example/path",
        "https:///no-host",
    ],
)
def test_only_http_links_are_made(url: str) -> None:
    work = Work(source="crossref", id="x", url=url, title="Graph Attention Networks")
    result = mismatch().model_copy(
        update={"match": Match(work=work, method="search", title_score=100.0, author_match=True)}
    )
    html = to_html(sample_report().model_copy(update={"results": [result]}))
    evidence = html.split('<p class="cv-evidence">', 1)[1].split("</p>", 1)[0]
    assert "<a " not in evidence
    assert "<script>" not in html
    assert evidence.startswith("Evidence: ")


def test_control_characters_are_dropped() -> None:
    result = mismatch()
    reference = result.reference.model_copy(update={"id": "key\x1b]2;x\x07", "title": "A\x00B"})
    html = to_html(
        sample_report().model_copy(
            update={"results": [result.model_copy(update={"reference": reference})]}
        )
    )
    assert "\x1b" not in html
    assert "\x00" not in html
    assert "key]2;x" in html


# --- the command line ---------------------------------------------------------------------------


@pytest.fixture
def lookups(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def check_path(path: Any, **options: Any) -> Report:
        calls.append({"path": path, **options})
        return sample_report()

    monkeypatch.setattr(api, "check_path", check_path)
    monkeypatch.chdir(tmp_path)
    for name in ("CITEVET_CACHE_PATH", "GROQ_API_KEY", "CITEVET_LLM", "CONTACT_EMAIL"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "refs.bib").write_text("@article{a, title={A}}\n", encoding="utf-8")
    return calls


def test_cli_writes_html_to_standard_output(lookups: list[dict[str, Any]]) -> None:
    result = CliRunner().invoke(cli.app, ["check", "refs.bib", "--format", "html"])
    assert result.exit_code == 1
    assert result.stdout.startswith("<!doctype html>")
    assert result.stdout == to_html(sample_report())


def test_cli_output_file_named_html_gets_html(
    lookups: list[dict[str, Any]], tmp_path: Path
) -> None:
    target = tmp_path / "report.html"
    result = CliRunner().invoke(cli.app, ["check", "refs.bib", "-o", str(target)])
    assert result.stdout == ""
    assert target.read_text(encoding="utf-8").startswith("<!doctype html>")
    assert f"Wrote the html report to {target}" in result.stderr


def test_cli_only_problems_in_html(lookups: list[dict[str, Any]]) -> None:
    result = CliRunner().invoke(cli.app, ["check", "refs.bib", "-f", "HTML", "--only-problems"])
    assert "3 verified entries not shown." in result.stdout
    assert '<details class="cv-folded">' not in result.stdout


def test_cli_help_lists_the_html_format(lookups: list[dict[str, Any]]) -> None:
    result = CliRunner().invoke(cli.app, ["check", "--help"])
    assert "table, json, markdown or html" in " ".join(result.stdout.split())
