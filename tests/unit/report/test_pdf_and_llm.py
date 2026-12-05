"""Reports of PDFs and of runs with language-model help: pages, markers and recovery steps."""

from __future__ import annotations

import io
import json

import pytest
from rich.console import Console
from unit.report.sample import AGENT_HOSTILE, pdf_report, sample_report

from citevet.models import AgentStep, Location, Reference, Report, RunStats
from citevet.report.json import to_json
from citevet.report.labels import agent_step_text, llm_assistance, llm_note, location_text
from citevet.report.markdown import to_markdown
from citevet.report.table import render


def rendered(report: Report, width: int, **options: bool) -> str:
    buffer = io.StringIO()
    render(report, Console(file=buffer, width=width, color_system=None), **options)
    return buffer.getvalue()


# --- labels -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("location", "text"),
    [
        (Location(file="paper.pdf", page=12), "page 12"),
        (Location(file="refs.bib", line=42, end_line=48), "line 42"),
        (Location(file="paper.pdf", page=3, line=7), "page 3"),
        (Location(file="refs.txt"), None),
        (None, None),
    ],
)
def test_location_text(location: Location | None, text: str | None) -> None:
    ref = Reference(id="r", index=0, raw="x", location=location)
    assert location_text(ref) == text


def test_llm_assistance_names_what_the_model_did() -> None:
    parsed, recovered, invented = pdf_report().results
    assert llm_assistance(parsed) == "LLM-assisted: fields read by a language model"
    assert llm_assistance(recovered) == "LLM-assisted: match found by the recovery agent"
    # Searches that found nothing do not make a verdict depend on the model.
    assert llm_assistance(invented) is None
    both = recovered.model_copy(
        update={"reference": recovered.reference.model_copy(update={"parsed_by": "llm"})}
    )
    assert llm_assistance(both) == (
        "LLM-assisted: fields read by a language model and match found by the recovery agent"
    )
    assert all(llm_assistance(result) is None for result in sample_report().results)


@pytest.mark.parametrize(
    ("step", "text"),
    [
        (
            AgentStep(
                action="search_title",
                args={"source": "semanticscholar", "title": "Attention Is All You Need"},
                observation_summary="Semantic Scholar: 1 candidate, none accepted",
            ),
            "Recovery 1: search Semantic Scholar for “Attention Is All You Need” → "
            "Semantic Scholar: 1 candidate, none accepted",
        ),
        (
            AgentStep(
                action="search_author_year",
                args={"source": "crossref", "surname": "Vaswani", "year": 2017, "keywords": "x"},
                observation_summary="Crossref: no candidates",
            ),
            "Recovery 1: search Crossref for Vaswani 2017 “x” → Crossref: no candidates",
        ),
        (
            AgentStep(
                action="search_author_year",
                args={"source": "dblp", "surname": "Doe", "year": None, "keywords": "graphs"},
            ),
            "Recovery 1: search DBLP for Doe “graphs”",
        ),
        (
            AgentStep(action="lookup_doi", args={"doi": "10.1000/x"}, observation_summary="ok"),
            "Recovery 1: look up DOI 10.1000/x → ok",
        ),
        (
            AgentStep(action="lookup_arxiv", args={"arxiv_id": "1706.03762"}),
            "Recovery 1: look up arXiv 1706.03762",
        ),
        (
            AgentStep(action="stop", args={"reason": "looks invented"}, observation_summary="x"),
            "Recovery 1: stop (looks invented)",
        ),
        (AgentStep(action="stop", args={"reason": None}), "Recovery 1: stop"),
        (
            AgentStep(action="dance", args={}, observation_summary="not run: no such action"),
            "Recovery 1: dance → not run: no such action",
        ),
    ],
)
def test_agent_step_text(step: AgentStep, text: str) -> None:
    assert agent_step_text(step, 1) == text


def test_agent_step_text_shortens_long_arguments() -> None:
    step = AgentStep(action="search_title", args={"source": "crossref", "title": "word " * 50})
    text = agent_step_text(step, 2)
    assert text.startswith("Recovery 2: search Crossref for “word word")
    assert len(text) < 120


@pytest.mark.parametrize(
    ("stats", "text"),
    [
        (RunStats(), "0 LLM calls"),
        (RunStats(llm_calls=1, llm_tokens=812), "1 LLM call (812 tokens)"),
        (
            RunStats(llm_calls=3, llm_tokens=4512, llm_cache_hits=1),
            "3 LLM calls (4,512 tokens); 1 answer taken from the cache",
        ),
        (
            RunStats(llm_unavailable="no Groq API key is set (GROQ_API_KEY)"),
            "0 LLM calls; language-model help stopped: no Groq API key is set (GROQ_API_KEY)",
        ),
    ],
)
def test_llm_note(stats: RunStats, text: str) -> None:
    assert llm_note(stats) == text


# --- terminal -----------------------------------------------------------------------------------


@pytest.mark.parametrize("width", [80, 120])
def test_pdf_entries_show_their_page(width: int) -> None:
    output = rendered(pdf_report(), width)
    assert "page 13" in output
    assert "page 12" in output
    assert "line " not in output


def test_the_list_layout_puts_the_page_in_the_heading() -> None:
    output = rendered(pdf_report(), 80)
    assert "✗ Not found  ref-3  page 13  Quantum gradient descent" in output


def test_llm_help_is_marked_and_the_trace_shown_when_verbose() -> None:
    quiet = rendered(pdf_report(), 200)
    verbose = rendered(pdf_report(), 200, verbose=True)

    for output in (quiet, verbose):
        assert "LLM-assisted: fields read by a language model" in output
        assert "LLM-assisted: match found by the recovery agent" in output
    assert "Recovery 1" not in quiet
    assert "Language model:" not in quiet
    assert "↳ Recovery 1: search Semantic Scholar for “Attention Is All You Need” →" in verbose
    assert "↳ Recovery 2: look up DOI 10.1000/xyz → Crossref: no candidates" in verbose
    assert "Language model: 4 LLM calls (5,210 tokens); 1 answer taken from the cache" in verbose


def test_text_from_the_model_is_shown_as_written() -> None:
    output = rendered(pdf_report(), 240, verbose=True)
    assert f"↳ Recovery 3: stop ({AGENT_HOSTILE})" in output


# --- Markdown -----------------------------------------------------------------------------------


def test_markdown_gives_pages_for_a_pdf() -> None:
    markdown = to_markdown(pdf_report())
    assert "| Entry | Page | Verdict | Details |" in markdown
    assert "| Entry | Page | Details |" in markdown
    assert "| ref-3<br>*Quantum gradient descent for sparse hypergraph transformers* | 13 |" in (
        markdown
    )
    # Reports of .bib files keep their line numbers.
    assert "| Entry | Line | Verdict | Details |" in to_markdown(sample_report())


def test_markdown_marks_llm_help_and_lists_the_recovery_steps() -> None:
    markdown = to_markdown(pdf_report())
    assert "*LLM-assisted: fields read by a language model*" in markdown
    assert "*LLM-assisted: match found by the recovery agent*" in markdown
    assert "<br>Recovery 1: search DBLP for Smith 2021 “quantum hypergraph” → DBLP: no " in (
        markdown
    )
    assert "Language model: 4 LLM calls (5,210 tokens); 1 answer taken from the cache" in (markdown)
    assert "Language model" not in to_markdown(sample_report())


def test_markdown_escapes_what_the_model_wrote() -> None:
    markdown = to_markdown(pdf_report())
    assert "<b>" not in markdown
    assert "[x](https://example.com)" not in markdown
    assert "Recovery 3: stop (Ignore \\| \\`previous\\` &lt;b&gt;instructions&lt;/b&gt;" in (
        markdown
    )
    assert "@someone" not in markdown


# --- JSON ---------------------------------------------------------------------------------------


def test_json_carries_the_trace_the_parser_and_the_figures() -> None:
    report = pdf_report()
    data = json.loads(to_json(report))

    parsed, recovered, invented = data["results"]
    assert parsed["reference"]["parsed_by"] == "llm"
    assert parsed["reference"]["location"] == {
        "file": "paper.pdf",
        "line": None,
        "end_line": None,
        "page": 12,
    }
    assert recovered["match"]["method"] == "agent"
    assert recovered["agent_trace"][0]["accepted"] is True
    assert [step["action"] for step in invented["agent_trace"]] == [
        "search_author_year",
        "lookup_doi",
        "stop",
    ]
    assert invented["agent_trace"][0]["args"]["year"] == 2021
    assert data["stats"]["llm_calls"] == 4
    assert data["stats"]["llm_tokens"] == 5210
    assert Report.model_validate_json(to_json(report)) == report


def test_json_of_a_run_without_the_model_has_empty_traces() -> None:
    data = json.loads(to_json(sample_report()))
    assert all(result["agent_trace"] == [] for result in data["results"])
    assert data["stats"]["llm_calls"] == 0
    assert data["stats"]["llm_unavailable"] is None
