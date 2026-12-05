from __future__ import annotations

from typing import Any

import pytest
from fakes import FakeFetcher, text_response
from pydantic import SecretStr

from citevet.claims.abstracts import (
    ARXIV_URL,
    CROSSREF_URL,
    MAX_ABSTRACT_CHARS,
    OPENALEX_URL,
    SEMANTIC_SCHOLAR_URL,
    Abstract,
    AbstractFinder,
    abstract_from_inverted_index,
    clean_abstract,
    find_abstracts,
    parse_arxiv_summaries,
    parse_crossref_abstract,
    parse_openalex_abstract,
    parse_semanticscholar_abstract,
)
from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.models import Work, WorkType

ATTENTION = (
    "The dominant sequence transduction models are based on complex recurrent or "
    "convolutional neural networks in an encoder-decoder configuration. The best performing "
    "models also connect the encoder and decoder through an attention mechanism. We propose a "
    "new simple network architecture, the Transformer, based solely on attention mechanisms, "
    "dispensing with recurrence and convolutions entirely."
)
_WRAP = ATTENTION.index(" ", 100)
"""arXiv wraps summaries at spaces, with each line indented."""
ARXIV_FEED = f"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" \
xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
  <id>https://arxiv.org/api/7Yc0lGxV1Eo</id>
  <title>arXiv Query: id_list=1706.03762,hep-th/9711200</title>
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <title>Attention Is All You Need</title>
    <summary>  {ATTENTION[:_WRAP]}
  {ATTENTION[_WRAP + 1 :]}
</summary>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/hep-th/9711200v3</id>
    <title>The Large N Limit of Superconformal Field Theories and Supergravity</title>
    <summary>Too short to be an abstract.</summary>
  </entry>
  <entry>
    <id>https://arxiv.org/api/errors#incorrect_id_format_for_x</id>
    <title>Error</title>
    <summary>incorrect id format for x, which is long enough to pass for an abstract if the \
error entries were not skipped by the parser as they should be in every case.</summary>
  </entry>
</feed>
"""
GRAPH_TEXT = (
    "Graph neural networks learn node representations by passing messages along edges. We "
    "show that attention over neighbours improves accuracy on three citation benchmarks and "
    "scales to graphs with millions of nodes."
)
CROSSREF_JATS = (
    "<jats:title>Abstract</jats:title><jats:p>Deep learning allows computational models that "
    "are composed of multiple processing layers to learn representations of data with multiple "
    "levels of abstraction.</jats:p><jats:p>These methods have dramatically improved the state "
    "of the art in speech recognition &amp; visual object recognition.</jats:p>"
)
S2_TEXT = (
    "We present a game-playing program that combines deep neural networks with tree search and "
    "defeats a professional player in the full-sized game of Go, a feat previously thought to "
    "be at least a decade away."
)


def inverted(text: str) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for position, word in enumerate(text.split()):
        index.setdefault(word, []).append(position)
    return index


def work(**fields: Any) -> Work:
    values: dict[str, Any] = {"source": "crossref", "id": "10.1000/x", "title": "A study"}
    values.update(fields)
    return Work(**values)


def atom(text: str) -> Any:
    return text_response(text, content_type="application/atom+xml")


# --- parsing ------------------------------------------------------------------------------------


def test_clean_abstract_keeps_paragraphs_apart_and_drops_the_heading() -> None:
    text = clean_abstract(CROSSREF_JATS)

    assert text is not None
    assert text.startswith("Deep learning allows computational models")
    assert "abstraction. These methods" in text
    assert "speech recognition & visual object recognition." in text
    assert "<" not in text


def test_clean_abstract_refuses_placeholders_and_fragments() -> None:
    assert clean_abstract("No abstract available.") is None
    assert clean_abstract("<jats:p>[Abstract not available for this article]</jats:p>") is None
    assert clean_abstract("   ") is None


def test_clean_abstract_cuts_long_text_at_a_sentence_end() -> None:
    sentence = "Each sentence of this abstract says the same thing about the method again. "
    text = clean_abstract(sentence * 100)

    assert text is not None
    assert len(text) <= MAX_ABSTRACT_CHARS
    assert text.endswith("again.")


def test_clean_abstract_keeps_a_word_starting_with_abstract() -> None:
    text = clean_abstract("Abstraction " + GRAPH_TEXT)

    assert text is not None
    assert text.startswith("Abstraction Graph neural networks")


def test_arxiv_summaries_by_identifier_without_versions_or_errors() -> None:
    summaries = parse_arxiv_summaries(ARXIV_FEED)

    assert summaries == {"1706.03762": ATTENTION}


@pytest.mark.parametrize("body", ["<html><body>busy</body></html>", "not xml at all"])
def test_arxiv_summaries_refuse_other_bodies(body: str) -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_arxiv_summaries(body)


def test_inverted_index_is_put_back_in_order() -> None:
    assert abstract_from_inverted_index(inverted(GRAPH_TEXT)) == GRAPH_TEXT


def test_inverted_index_ignores_malformed_positions() -> None:
    index: dict[str, Any] = inverted(GRAPH_TEXT)
    index["junk"] = [True, -1, 10**9, "3"]
    index["more"] = "not a list"

    assert abstract_from_inverted_index(index) == GRAPH_TEXT


@pytest.mark.parametrize("index", [None, [], "text", {}, {"Too": [0], "short": [1]}])
def test_inverted_index_without_an_abstract(index: Any) -> None:
    assert abstract_from_inverted_index(index) is None


def test_openalex_abstract() -> None:
    payload = {"id": "https://openalex.org/W1", "abstract_inverted_index": inverted(GRAPH_TEXT)}

    assert parse_openalex_abstract(payload) == GRAPH_TEXT
    assert parse_openalex_abstract({"id": "W1", "abstract_inverted_index": None}) is None
    with pytest.raises(SourceError):
        parse_openalex_abstract([])


def test_crossref_abstract() -> None:
    assert parse_crossref_abstract({"message": {"abstract": CROSSREF_JATS}}) is not None
    assert parse_crossref_abstract({"message": {"DOI": "10.1/x"}}) is None
    with pytest.raises(SourceError):
        parse_crossref_abstract({"status": "ok"})


def test_semanticscholar_abstract() -> None:
    assert parse_semanticscholar_abstract({"paperId": "a1", "abstract": S2_TEXT}) == S2_TEXT
    assert parse_semanticscholar_abstract({"paperId": "a1", "abstract": None}) is None
    with pytest.raises(SourceError):
        parse_semanticscholar_abstract("text")


# --- finding --------------------------------------------------------------------------------------


@pytest.fixture
def fetcher() -> FakeFetcher:
    return FakeFetcher()


async def test_arxiv_identifiers_are_looked_up_in_one_batch(
    fetcher: FakeFetcher, settings: Settings
) -> None:
    fetcher.add(ARXIV_URL, atom(ARXIV_FEED))
    finder = AbstractFinder(fetcher, settings)
    attention = work(source="arxiv", id="1706.03762", arxiv_id="1706.03762v7")
    maldacena = work(source="arxiv", id="hep-th/9711200", arxiv_id="hep-th/9711200")

    await finder.prefetch([attention, maldacena, attention])
    found = await finder.find(attention)

    assert found == Abstract(ATTENTION, "arxiv")
    [call] = fetcher.calls
    assert call.bucket == "arxiv"
    assert call.params == {"id_list": "1706.03762,hep-th/9711200", "max_results": 2}
    assert call.expect == "xml"


async def test_each_source_is_asked_in_turn_until_one_has_an_abstract(
    fetcher: FakeFetcher, settings: Settings
) -> None:
    doi = "10.1145/3292500.3330925"
    fetcher.add(ARXIV_URL, atom(ARXIV_FEED.replace("1706.03762v7", "2001.00001v1")))
    fetcher.add_json(f"{OPENALEX_URL}/doi:{doi}", {"id": "W9", "abstract_inverted_index": None})
    fetcher.add_json(f"{CROSSREF_URL}/{doi}", {"message": {"DOI": doi}})
    fetcher.add_json(f"{SEMANTIC_SCHOLAR_URL}/DOI:{doi}", {"paperId": "p", "abstract": S2_TEXT})
    paper = work(doi=doi, arxiv_id="1909.00001")

    found = await AbstractFinder(fetcher, settings).find(paper)

    assert found == Abstract(S2_TEXT, "semanticscholar")
    assert [call.bucket for call in fetcher.calls] == [
        "arxiv",
        "openalex.lookup",
        "crossref.lookup",
        "semanticscholar",
    ]
    openalex, crossref, semanticscholar = fetcher.calls[1:]
    assert openalex.params == {"select": "id,abstract_inverted_index"}
    assert crossref.params == {}
    assert semanticscholar.params == {"fields": "abstract"}
    assert semanticscholar.headers == {}


async def test_the_first_abstract_found_wins(fetcher: FakeFetcher, settings: Settings) -> None:
    fetcher.add_json(
        f"{OPENALEX_URL}/W2741809807", {"abstract_inverted_index": inverted(GRAPH_TEXT)}
    )
    paper = work(source="openalex", id="W2741809807", doi="10.1000/graph")

    found = await AbstractFinder(fetcher, settings).find(paper)

    assert found == Abstract(GRAPH_TEXT, "openalex")
    assert len(fetcher.calls) == 1


async def test_crossref_answers_with_its_abstract(fetcher: FakeFetcher, settings: Settings) -> None:
    doi = "10.1038/nature14539"
    fetcher.add_json(f"{OPENALEX_URL}/doi:{doi}", {}, status=404)
    fetcher.add_json(f"{CROSSREF_URL}/{doi}", {"message": {"DOI": doi, "abstract": CROSSREF_JATS}})

    found = await AbstractFinder(fetcher, settings).find(work(id=doi, doi=doi))

    assert found is not None
    assert found.source == "crossref"
    assert found.text.startswith("Deep learning allows")


async def test_arxiv_dois_are_not_sent_to_crossref_but_the_published_version_is(
    fetcher: FakeFetcher, settings: Settings
) -> None:
    published = "10.5555/3295222.3295349"
    fetcher.add(ARXIV_URL, atom(ARXIV_FEED.replace("1706.03762v7", "2001.00001v1")))
    fetcher.add_json(f"{OPENALEX_URL}/doi:10.48550/arxiv.1706.03762", {}, status=404)
    fetcher.add_json(f"{CROSSREF_URL}/{published}", {"message": {"abstract": CROSSREF_JATS}})
    preprint = work(
        source="arxiv",
        id="1706.03762",
        arxiv_id="1706.03762",
        doi="10.48550/arxiv.1706.03762",
        published_doi=published,
        type=WorkType.PREPRINT,
    )

    found = await AbstractFinder(fetcher, settings).find(preprint)

    assert found is not None
    assert found.source == "crossref"
    assert not fetcher.calls_to(f"{CROSSREF_URL}/10.48550")


async def test_semantic_scholar_is_asked_by_its_own_id_or_the_arxiv_id(
    fetcher: FakeFetcher, settings: Settings
) -> None:
    fetcher.add_json(f"{SEMANTIC_SCHOLAR_URL}/abc123", {"paperId": "abc123", "abstract": S2_TEXT})
    fetcher.add_json(f"{SEMANTIC_SCHOLAR_URL}/ARXIV:1512.03385", {"abstract": S2_TEXT})
    only_s2 = settings.model_copy(update={"sources": ("semanticscholar",)})
    finder = AbstractFinder(fetcher, only_s2)

    own = await finder.find(work(source="semanticscholar", id="abc123"))
    by_arxiv = await finder.find(work(source="dblp", id="x", arxiv_id="1512.03385"))

    assert own == by_arxiv == Abstract(S2_TEXT, "semanticscholar")


async def test_credentials_go_where_each_source_expects_them(
    fetcher: FakeFetcher, settings: Settings
) -> None:
    keyed = settings.model_copy(
        update={
            "openalex_api_key": SecretStr("oa-key"),
            "semantic_scholar_api_key": SecretStr("s2-key"),
            "contact_email": "someone@example.org",
        }
    )
    doi = "10.1000/keyed"
    fetcher.add_json(f"{OPENALEX_URL}/doi:{doi}", {}, status=404)
    fetcher.add_json(f"{CROSSREF_URL}/{doi}", {}, status=404)
    fetcher.add_json(f"{SEMANTIC_SCHOLAR_URL}/DOI:{doi}", {}, status=404)

    assert await AbstractFinder(fetcher, keyed).find(work(doi=doi)) is None
    openalex, crossref, semanticscholar = fetcher.calls
    assert openalex.params["api_key"] == "oa-key"
    assert crossref.params == {"mailto": "someone@example.org"}
    assert semanticscholar.headers == {"x-api-key": "s2-key"}


async def test_failing_sources_are_skipped(fetcher: FakeFetcher, settings: Settings) -> None:
    doi = "10.1000/flaky"
    fetcher.add(f"{OPENALEX_URL}/doi:{doi}", SourceError("openalex", "HTTP 503 after retries"))
    fetcher.add_json(f"{CROSSREF_URL}/{doi}", {}, status=500)
    fetcher.add_json(f"{SEMANTIC_SCHOLAR_URL}/DOI:{doi}", {"abstract": S2_TEXT})

    found = await AbstractFinder(fetcher, settings).find(work(doi=doi))

    assert found == Abstract(S2_TEXT, "semanticscholar")


async def test_turned_off_and_unavailable_sources_are_not_asked(
    fetcher: FakeFetcher, settings: Settings
) -> None:
    fetcher.mark_unavailable("semanticscholar", "HTTP 403")
    some = settings.model_copy(update={"sources": ("crossref", "semanticscholar")})
    doi = "10.1000/none"
    fetcher.add_json(f"{CROSSREF_URL}/{doi}", {"message": {"DOI": doi}})

    assert await AbstractFinder(fetcher, some).find(work(doi=doi, arxiv_id="2001.00001")) is None
    assert [call.bucket for call in fetcher.calls] == ["crossref.lookup"]


async def test_a_failed_arxiv_batch_is_not_asked_again(
    fetcher: FakeFetcher, settings: Settings
) -> None:
    fetcher.add(ARXIV_URL, SourceUnavailable("arxiv", "offline, and the response is not cached"))
    only_arxiv = settings.model_copy(update={"sources": ("arxiv",)})
    finder = AbstractFinder(fetcher, only_arxiv)
    paper = work(source="arxiv", id="1706.03762", arxiv_id="1706.03762")

    await finder.prefetch([paper])

    assert await finder.find(paper) is None
    assert len(fetcher.calls) == 1


async def test_a_record_that_carries_its_abstract_needs_no_request(
    fetcher: FakeFetcher, settings: Settings
) -> None:
    found = await AbstractFinder(fetcher, settings).find(work(abstract=f"<p>{GRAPH_TEXT}</p>"))

    assert found == Abstract(GRAPH_TEXT, "crossref")
    assert fetcher.calls == []


async def test_find_abstracts_keeps_the_order(fetcher: FakeFetcher, settings: Settings) -> None:
    fetcher.add(ARXIV_URL, atom(ARXIV_FEED))
    only_arxiv = settings.model_copy(update={"sources": ("arxiv",)})
    works = [
        work(source="arxiv", id="hep-th/9711200", arxiv_id="hep-th/9711200"),
        work(source="arxiv", id="1706.03762", arxiv_id="1706.03762"),
        work(id="10.1/none"),
    ]

    found = await find_abstracts(works, fetcher, only_arxiv)

    assert found == [None, Abstract(ATTENTION, "arxiv"), None]
    assert len(fetcher.calls) == 1
