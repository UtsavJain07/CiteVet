"""A whole run over a generated PDF: extraction, parsing, lookups against recorded responses,
language-model help from a scripted model, and the reports.

The paper's reference list spans two pages under a running head. It holds a DOI citation, an
arXiv citation, two papers found only by searching, an invented paper, a web page, and the
first paper again in a style the rules cannot read.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
from integration.recorded import recorded_fetcher
from pdfgen import Document
from rich.console import Console
from unit.llm.groq_fake import FakeGroq, llm_settings, make_client, ok

from citevet import api
from citevet.agent.recover import NO_SOURCE
from citevet.config import Settings
from citevet.models import Flag, Report, Verdict
from citevet.report import table
from citevet.report.json import to_json
from citevet.report.markdown import to_markdown

REFERENCES = [
    'Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," Nature, vol. 521, no. 7553, '
    "pp. 436-444, 2015, doi: 10.1038/nature14539.",
    "A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and "
    'I. Polosukhin, "Attention is all you need," in Advances in Neural Information Processing '
    "Systems, 2017, arXiv:1706.03762.",
    'J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep '
    'bidirectional transformers for language understanding," in Proc. NAACL-HLT, 2019, '
    "pp. 4171-4186.",
    'W. Ammar, D. Groeneveld, C. Bhagavatula, I. Beltagy, et al., "Construction of the '
    'Literature Graph in Semantic Scholar," in Proc. NAACL-HLT, 2018, pp. 84-91.',
    'J. Smith and J. Doe, "Quantum gradient descent for sparse hypergraph transformers," '
    "Journal of Imaginary Results, vol. 12, pp. 1-20, 2021.",
    'PyTorch Contributors, "PyTorch documentation." [Online]. Available: '
    "https://pytorch.org/docs/stable/ (accessed May 1, 2024).",
    "LeCun Y; Bengio Y; Hinton G - Deep learning - Nature (2015) 521:436-444",
]
INVENTED_TITLE = "Quantum gradient descent for sparse hypergraph transformers"
EXPECTED = {
    "ref-1": (Verdict.VERIFIED, "crossref", "doi", 1),
    "ref-2": (Verdict.VERIFIED, "arxiv", "arxiv_id", 1),
    "ref-3": (Verdict.VERIFIED, "openalex", "search", 1),
    "ref-4": (Verdict.VERIFIED, "semanticscholar", "search", 2),
    "ref-5": (Verdict.NOT_FOUND, None, None, 2),
    "ref-6": (Verdict.CANT_CHECK, None, None, 2),
    "ref-7": (Verdict.VERIFIED, "crossref", "search", 2),
}
_LINE_RE = re.compile(r"^(\d+)\. (.*)$", re.MULTILINE)


def write_paper(path: Path) -> Path:
    doc = Document(header="Checking references in practice, page {page}", footer="{page}")
    doc.heading("Abstract")
    doc.paragraph("We show how references printed in a paper are found, read and checked. " * 8)
    doc.heading("1 Introduction")
    doc.paragraph("Citation errors are common and costly to find by hand. " * 50)
    doc.heading("References")
    for number, text in enumerate(REFERENCES, start=1):
        doc.paragraph(f"[{number}] {text}", hanging=14)
    return doc.write(path)


def outcomes(report: Report) -> dict[str, tuple[Verdict, str | None, str | None, int | None]]:
    found = {}
    for result in report.results:
        match = result.match
        location = result.reference.location
        found[result.reference.id] = (
            result.verdict,
            match.work.source if match else None,
            match.method if match else None,
            location.page if location else None,
        )
    return found


def parse_answer(body: dict[str, Any]) -> httpx.Response:
    """A model that reads the one style the rules leave alone."""
    items = []
    for number, text in _LINE_RE.findall(body["messages"][1]["content"]):
        lecun = text.startswith("LeCun Y;")
        items.append(
            {
                "number": int(number),
                "title": "Deep learning" if lecun else None,
                "authors": ["LeCun, Y.", "Bengio, Y.", "Hinton, G."] if lecun else [],
                "year": 2015 if lecun else None,
                "venue": "Nature" if lecun else None,
            }
        )
    return ok({"references": items})


def decision(action: str, **arguments: Any) -> httpx.Response:
    answer: dict[str, Any] = dict.fromkeys(
        ("title", "surname", "year", "keywords", "doi", "arxiv_id", "reason")
    )
    answer.update({"action": action, "source": NO_SOURCE, **arguments})
    return ok(answer)


async def test_a_pdf_is_checked_against_recorded_responses(
    settings: Settings, tmp_path: Path
) -> None:
    path = write_paper(tmp_path / "paper.pdf")
    fetcher = recorded_fetcher()

    report = await api.acheck_pdf(path, settings=settings, http=fetcher)

    assert report.input == "paper.pdf"
    assert report.warnings == []
    assert outcomes(report) == EXPECTED
    results = {result.reference.id: result for result in report.results}
    # The rules read every style but the last, which is searched as printed.
    assert [result.reference.parsed_by for result in report.results] == [
        "rules",
        "rules",
        "rules",
        "rules",
        "rules",
        "rules",
        None,
    ]
    assert results["ref-3"].flags == [Flag.DOI_SUGGESTED]
    assert results["ref-3"].suggested_doi == "10.18653/v1/n19-1423"
    assert results["ref-5"].summary == "Not found in Crossref, Semantic Scholar or OpenAlex"
    assert results["ref-6"].summary == "Web pages are outside the databases searched"
    assert results["ref-7"].flags == [Flag.DOI_SUGGESTED, Flag.DUPLICATE]
    assert results["ref-7"].duplicate_of == "ref-1"
    assert all(result.agent_trace == [] for result in report.results)
    assert report.stats.llm_calls == 0
    # The running head and page numbers stay out of the entries.
    assert not any("Checking references in practice" in r.reference.raw for r in report.results)

    markdown = to_markdown(report)
    assert "| Entry | Page | Verdict | Details |" in markdown
    assert "| ref-5<br>*Quantum gradient descent for sparse hypergraph transformers* | 2 |" in (
        markdown
    )
    console = Console(width=80, record=True, color_system=None)
    table.render(report, console)
    assert "ref-5  page 2  Quantum gradient descent" in console.export_text()


async def test_language_model_help_on_the_same_pdf(settings: Settings, tmp_path: Path) -> None:
    path = write_paper(tmp_path / "paper.pdf")
    on = llm_settings(settings)
    fake = FakeGroq()
    fake.add(
        parse_answer,
        decision("search_title", source="crossref", title=INVENTED_TITLE),
        decision("stop", reason="No database holds a work like this; it looks invented."),
    )

    report = await api.acheck_pdf(
        path, settings=on, http=recorded_fetcher(), llm=make_client(on, fake)
    )

    assert outcomes(report) == EXPECTED
    results = {result.reference.id: result for result in report.results}
    lecun_again = results["ref-7"]
    assert lecun_again.reference.parsed_by == "llm"
    assert lecun_again.reference.title == "Deep learning"
    assert lecun_again.duplicate_of == "ref-1"
    invented = results["ref-5"]
    assert invented.summary == (
        "Not found in Crossref, Semantic Scholar or OpenAlex; 1 more search by the recovery "
        "agent found no match"
    )
    assert [(step.action, step.accepted) for step in invented.agent_trace] == [
        ("search_title", False),
        ("stop", False),
    ]
    assert invented.agent_trace[0].observation_summary == "Crossref: 3 candidates, none accepted"
    # Only the string the rules could not read went to the model, then the invented one.
    batch, first_step, second_step = fake.user_messages()
    assert "LeCun Y; Bengio Y; Hinton G" in batch
    assert "Deep learning," not in batch
    assert INVENTED_TITLE in first_step
    assert "Crossref: 3 candidates, none accepted" in second_step
    assert (report.stats.llm_calls, report.stats.llm_tokens) == (3, 1350)

    markdown = to_markdown(report)
    assert "*LLM-assisted: fields read by a language model*" in markdown
    assert "Recovery 1: search Crossref for “Quantum gradient descent" in markdown
    assert "Language model: 3 LLM calls (1,350 tokens)" in markdown
    console = Console(width=240, record=True, color_system=None)
    table.render(report, console, verbose=True)
    text = console.export_text()
    assert "LLM-assisted: fields read by a language model" in text
    assert "↳ Recovery 2: stop (No database holds a work like this; it looks invented.)" in text
    data = json.loads(to_json(report))
    assert data["results"][4]["agent_trace"][0]["args"] == {
        "source": "crossref",
        "title": INVENTED_TITLE,
    }
    assert data["stats"]["llm_calls"] == 3
    assert Report.model_validate_json(to_json(report)) == report
