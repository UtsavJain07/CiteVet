"""Checking and fixing examples/sample.bib end to end, offline.

The real source clients, cascade and runner answer from the responses recorded in
``tests/fixtures/sources``. A few answers the recordings lack are derived from them: the
OpenAlex search results are recorded works wrapped in a result page, and the Crossref records
of the BERT and AlphaFold papers are the recorded ResNet record with that paper's details.
"""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from fakes import Call, FakeFetcher
from integration.recorded import FIXTURES, serve
from typer.testing import CliRunner

from citevet import api, cli
from citevet.config import Settings
from citevet.fix import fix_bib_text, summary_lines
from citevet.models import Report, Verdict
from citevet.net.types import HttpResponse

SAMPLE = Path(__file__).parents[3] / "examples" / "sample.bib"
UNREGISTERED = "10.1038/s41586-021-03819-9"
ALPHAFOLD_DOI = "10.1038/s41586-021-03819-2"
BERT_DOI = "10.18653/v1/n19-1423"
_JSON = "application/json"
_ENVIRONMENT = (
    "CITEVET_CONTACT_EMAIL",
    "CONTACT_EMAIL",
    "CITEVET_SOURCES",
    "CITEVET_CONCURRENCY",
    "CITEVET_OFFLINE",
    "CITEVET_CACHE",
    "CITEVET_CACHE_PATH",
    "CITEVET_LOOKUP",
    "CITEVET_LLM",
)

ADAM_ATOM = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1412.6980v9</id>
    <title>Adam: A Method for Stochastic Optimization</title>
    <updated>2017-01-30T01:27:54Z</updated>
    <published>2014-12-22T13:54:29Z</published>
    <author>
      <name>Diederik P. Kingma</name>
    </author>
    <author>
      <name>Jimmy Ba</name>
    </author>
  </entry>
</feed>
"""


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _page(*works: Mapping[str, Any]) -> str:
    return json.dumps({"meta": {"count": len(works), "page": 1, "per_page": 5}, "results": works})


def _alphafold_openalex() -> dict[str, Any]:
    work: dict[str, Any] = json.loads(_fixture("openalex/work_journal_article.json"))
    link = f"https://doi.org/{ALPHAFOLD_DOI}"
    work.update(
        id="https://openalex.org/W3177828909",
        doi=link,
        display_name="Highly accurate protein structure prediction with AlphaFold",
        publication_year=2021,
        publication_date="2021-07-15",
        type="article",
        ids={"openalex": "https://openalex.org/W3177828909", "doi": link},
        biblio={"volume": "596", "issue": "7873", "first_page": "583", "last_page": "589"},
        authorships=[
            {"author_position": "middle", "author": {"display_name": name}, "raw_author_name": name}
            for name in ("John Jumper", "Richard Evans", "Alexander Pritzel", "Tim Green")
        ],
    )
    for location in (work["primary_location"], *work["locations"]):
        location.update(doi=link, landing_page_url=link)
    return work


def _crossref_record(doi: str, title: str, authors: list[tuple[str, str]], **fields: Any) -> str:
    """The recorded ResNet record with another paper's details."""
    record = copy.deepcopy(json.loads(_fixture("crossref/work_proceedings.json")))
    message = record["message"]
    message.update(
        DOI=doi,
        title=[title],
        author=[
            {"given": given, "family": family, "sequence": "first" if index == 0 else "additional"}
            for index, (given, family) in enumerate(authors)
        ],
        **fields,
    )
    return json.dumps(record)


_OPENALEX_SEARCHES = {
    "attention is all you need": _page(json.loads(_fixture("openalex/work_arxiv.json"))),
    "deep residual learning": _page(json.loads(_fixture("openalex/work_proceedings.json"))),
    "highly accurate protein structure": _page(_alphafold_openalex()),
}
_CROSSREF_LOOKUPS = {
    "10.1109/cvpr.2016.90": _fixture("crossref/work_proceedings.json"),
    BERT_DOI: _crossref_record(
        BERT_DOI,
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        [("Jacob", "Devlin"), ("Ming-Wei", "Chang"), ("Kenton", "Lee"), ("Kristina", "Toutanova")],
        **{
            "container-title": ["Proceedings of the 2019 Conference of the North"],
            "publisher": "Association for Computational Linguistics",
            "page": "4171-4186",
            "issued": {"date-parts": [[2019]]},
            "published": {"date-parts": [[2019]]},
            "published-print": {"date-parts": [[2019]]},
        },
    ),
    ALPHAFOLD_DOI: _crossref_record(
        ALPHAFOLD_DOI,
        "Highly accurate protein structure prediction with AlphaFold",
        [("John", "Jumper"), ("Richard", "Evans"), ("Alexander", "Pritzel"), ("Tim", "Green")],
        **{
            "type": "journal-article",
            "container-title": ["Nature"],
            "publisher": "Springer Science and Business Media LLC",
            "page": "583-589",
            "issued": {"date-parts": [[2021, 7, 15]]},
            "published": {"date-parts": [[2021, 7, 15]]},
            "published-print": {"date-parts": [[2021, 8, 26]]},
        },
    ),
}


def _answer(url: str, params: Mapping[str, Any]) -> tuple[int, str, str]:
    if url == "https://api.openalex.org/works":
        title = str(params.get("search.title", "")).lower()
        for words, body in _OPENALEX_SEARCHES.items():
            if words in title:
                return 200, body, _JSON
    if url == "https://openlibrary.org/search.json" and params.get("author") == "Kuhn":
        return 200, _fixture("openlibrary/search_kuhn.json"), _JSON
    if url.startswith("https://api.crossref.org/works/"):
        doi = url.removeprefix("https://api.crossref.org/works/")
        if doi in _CROSSREF_LOOKUPS:
            return 200, _CROSSREF_LOOKUPS[doi], _JSON
        if doi == UNREGISTERED:
            return 404, _fixture("crossref/work_missing.txt"), "text/plain"
    if url == f"https://doi.org/api/handles/{UNREGISTERED}":
        return 404, _fixture("doiorg/missing.json"), _JSON
    if url == f"https://api.datacite.org/dois/{UNREGISTERED}":
        return 404, _fixture("datacite/missing.json"), _JSON
    if url == "https://export.arxiv.org/api/query" and params.get("id_list") == "1412.6980":
        return 200, ADAM_ATOM, "application/atom+xml"
    return serve(url, params)


class Recorded:
    """A fetcher answering from the recordings; requests nobody expected are collected,
    because the runner turns the error they raise into an "incomplete" result."""

    def __init__(self) -> None:
        self.unexpected: list[str] = []
        self.fetcher = FakeFetcher()
        self.fetcher.add("https://*", self._respond)

    def _respond(self, call: Call) -> HttpResponse:
        try:
            status, text, content_type = _answer(call.url, call.params)
        except AssertionError:
            self.unexpected.append(f"{call.url} {call.params}")
            raise
        return HttpResponse(status, call.url, text, {"content-type": content_type})

    def check(self, text: str, settings: Settings) -> Report:
        return asyncio.run(
            api.acheck_bib_text(text, settings=settings, input_name="sample.bib", http=self.fetcher)
        )


def _expected(original: str) -> str:
    """examples/sample.bib after fixing: three fields corrected, two DOIs added, five notes."""
    replacements = [
        (
            "  pages     = {770--778},\n  year      = {2016}\n}",
            "  pages     = {770--778},\n  year      = {2016},\n"
            "  doi       = {10.1109/cvpr.2016.90}\n}",
        ),
        (
            "@article{wakefield1998ileal,",
            "% CiteVet: retracted: https://doi.org/10.1016/s0140-6736(97)11096-0\n"
            "@article{wakefield1998ileal,",
        ),
        (
            "@misc{scikit-learn-repo,",
            "% CiteVet: can't check: software repositories are outside the databases searched\n"
            "@misc{scikit-learn-repo,",
        ),
        (
            "@inproceedings{vaswani2012attention,",
            "% CiteVet: duplicate of vaswani2017attention\n@inproceedings{vaswani2012attention,",
        ),
        ("  year      = {2012}\n}", "  year      = {2017}\n}"),
        (
            "{Smith, John and Garcia, Maria and Chen, Wei}",
            "{Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina}",
        ),
        (
            "  booktitle = {Proceedings of NAACL-HLT},\n  year      = {2019}\n}",
            "  booktitle = {Proceedings of NAACL-HLT},\n  year      = {2019},\n"
            f"  doi       = {{{BERT_DOI}}}\n}}",
        ),
        (f"doi     = {{{UNREGISTERED}}}", f"doi     = {{{ALPHAFOLD_DOI}}}"),
        (
            "@article{hamilton2023neural,",
            "% CiteVet: not found in Crossref, Semantic Scholar or OpenAlex\n"
            "@article{hamilton2023neural,",
        ),
    ]
    text = original
    for old, new in replacements:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def test_the_sample_bibliography_is_checked_and_fixed(settings: Settings) -> None:
    recorded = Recorded()
    original = SAMPLE.read_text(encoding="utf-8")

    report = recorded.check(original, settings)
    result = fix_bib_text(original, report)

    assert recorded.unexpected == []
    verdicts = {r.reference.id: r.verdict for r in report.results}
    assert verdicts == {
        "lecun2015deep": Verdict.VERIFIED,
        "vaswani2017attention": Verdict.VERIFIED,
        "he2016deep": Verdict.VERIFIED,
        "kingma2014adam": Verdict.VERIFIED,
        "kuhn1962structure": Verdict.VERIFIED,
        "wakefield1998ileal": Verdict.VERIFIED,
        "scikit-learn-repo": Verdict.CANT_CHECK,
        "vaswani2012attention": Verdict.MISMATCH,
        "devlin2019bert": Verdict.MISMATCH,
        "jumper2021alphafold": Verdict.MISMATCH,
        "hamilton2023neural": Verdict.NOT_FOUND,
    }
    assert result.text == _expected(original)
    assert result.warnings == ()
    assert summary_lines(result) == [
        "he2016deep (line 24): doi added: 10.1109/cvpr.2016.90",
        "wakefield1998ileal (line 46): comment: retracted: "
        "https://doi.org/10.1016/s0140-6736(97)11096-0",
        "scikit-learn-repo (line 58): comment: can't check: software repositories are outside "
        "the databases searched",
        "vaswani2012attention (line 66): year: 2012 → 2017",
        "vaswani2012attention (line 66): comment: duplicate of vaswani2017attention",
        "devlin2019bert (line 73): author: Smith, John and Garcia, Maria and Chen, Wei → Devlin, "
        "Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kris…",
        f"devlin2019bert (line 73): doi added: {BERT_DOI}",
        f"jumper2021alphafold (line 80): doi: {UNREGISTERED} → {ALPHAFOLD_DOI}",
        "hamilton2023neural (line 88): comment: not found in Crossref, Semantic Scholar or "
        "OpenAlex",
    ]


def test_checking_the_fixed_file_again_leaves_nothing_to_fix(settings: Settings) -> None:
    recorded = Recorded()
    fixed = _expected(SAMPLE.read_text(encoding="utf-8"))

    report = recorded.check(fixed, settings)
    again = fix_bib_text(fixed, report)

    assert recorded.unexpected == []
    assert {r.reference.id for r in report.results if r.verdict is Verdict.MISMATCH} == set()
    assert again.text == fixed
    assert not again.changed


def test_citevet_fix_in_place_on_the_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = Recorded()

    def check_bib_text(text: str, *, settings: Settings, **options: Any) -> Report:
        return recorded.check(text, settings)

    monkeypatch.setattr(api, "check_bib_text", check_bib_text)
    # The command builds its settings from the environment and a .env file in the working
    # directory; neither may change what this test sees.
    for name in _ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache-home"))
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "sample.bib"
    original = SAMPLE.read_bytes()
    path.write_bytes(original)
    runner = CliRunner()

    first = runner.invoke(cli.app, ["fix", str(path), "--in-place", "--offline"])
    second = runner.invoke(cli.app, ["fix", str(path), "--in-place", "--offline"])

    assert recorded.unexpected == []
    assert first.exit_code == 1, first.stderr
    assert path.read_text(encoding="utf-8") == _expected(original.decode())
    assert (tmp_path / "sample.bib.bak").read_bytes() == original
    assert "Fixed sample.bib; the original is in sample.bib.bak" in first.stderr
    assert second.exit_code == 0, second.stderr
    assert second.stderr.strip().endswith("Nothing to fix in sample.bib")
