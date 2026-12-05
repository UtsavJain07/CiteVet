"""Semantic Scholar client: parsing and request building.

The fixtures follow Semantic Scholar's documented response schema and are written by hand,
because its data licence does not allow redistributing recorded responses.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from fakes import FakeFetcher
from pydantic import SecretStr

from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.models import Author, WorkType
from citevet.sources.base import SearchQuery
from citevet.sources.semanticscholar import (
    BASE_URL,
    FIELDS,
    SemanticScholarSource,
    match_query,
    parse_match,
    parse_work,
    work_type,
)

MATCH_URL = f"{BASE_URL}/paper/search/match"
GRAPH_PAPER_ID = "649def34f8be52c8b66281af98ae884c09aef38b"
GRAPH_TITLE = "Construction of the Literature Graph in Semantic Scholar"
RATE_LIMITED = {
    "message": "Too Many Requests. Please wait and try again or apply for a key for higher "
    "rate limits. https://www.semanticscholar.org/product/api#api-key-form",
    "code": "429",
}

Loader = Callable[[str], Any]


@pytest.fixture
def load(fixture_text: Callable[[str], str]) -> Loader:
    def read(name: str) -> Any:
        return json.loads(fixture_text(f"sources/semanticscholar/{name}"))

    return read


# --- parsing ------------------------------------------------------------------------------


def test_match_result_for_a_conference_paper(load: Loader) -> None:
    works = parse_match(load("match_literature_graph.json"))

    assert len(works) == 1
    work = works[0]
    assert work.source == "semanticscholar"
    assert work.id == GRAPH_PAPER_ID
    assert work.url == f"https://www.semanticscholar.org/paper/{GRAPH_PAPER_ID}"
    assert work.title == GRAPH_TITLE
    assert work.authors[0] == Author(family="Ammar", given="Waleed")
    assert Author(family="van Zuylen", given="Madeleine") in work.authors
    assert (work.year, work.years) == (2018, [2018])
    assert work.venue == "North American Chapter of the Association for Computational Linguistics"
    assert (work.volume, work.pages) == (None, "84-91")
    assert work.doi == "10.18653/v1/n18-3011"
    assert work.arxiv_id == "1805.02262"
    assert work.type is WorkType.PROCEEDINGS
    assert work.cited_by == 420


def test_journal_article(load: Loader) -> None:
    work = parse_work(load("paper_alphago.json"))

    assert work is not None
    assert work.title == "Mastering the game of Go with deep neural networks and tree search"
    assert (work.venue, work.volume, work.pages) == ("Nature", "529", "484-489")
    assert work.doi == "10.1038/nature16961"
    assert work.arxiv_id is None
    assert work.type is WorkType.ARTICLE


def test_record_known_only_from_arxiv_is_a_preprint(load: Loader) -> None:
    work = parse_work(load("paper_layer_norm.json"))

    assert work is not None
    assert work.type is WorkType.PREPRINT
    assert work.arxiv_id == "1607.06450"
    assert work.venue == "ArXiv"
    assert work.volume is None, "abs/1607.06450 is an arXiv placeholder, not a volume"
    assert work.authors[0] == Author(family="Ba", given="Jimmy Lei")


def test_real_venue_wins_over_the_arxiv_journal_placeholder(load: Loader) -> None:
    paper = load("paper_layer_norm.json") | {
        "venue": "Neural Information Processing Systems",
        "publicationVenue": {"name": "Neural Information Processing Systems", "type": "conference"},
        "publicationTypes": ["JournalArticle", "Conference"],
    }

    work = parse_work(paper)

    assert work is not None
    assert work.venue == "Neural Information Processing Systems"
    assert work.type is WorkType.PROCEEDINGS
    assert work.volume is None


def test_book_without_venue(load: Loader) -> None:
    work = parse_work(load("paper_deep_learning_book.json"))

    assert work is not None
    assert work.type is WorkType.BOOK
    assert work.venue is None
    assert work.doi is None
    assert work.authors[2] == Author(family="Courville", given="Aaron C.")


@pytest.mark.parametrize(
    ("types", "expected"),
    [
        (["JournalArticle"], WorkType.ARTICLE),
        (["Review", "JournalArticle"], WorkType.ARTICLE),
        (["JournalArticle", "Conference"], WorkType.PROCEEDINGS),
        (["Book"], WorkType.BOOK),
        (["BookSection"], WorkType.CHAPTER),
        (["Dataset"], WorkType.DATASET),
        (["News"], WorkType.OTHER),
        (["SomethingNew"], WorkType.OTHER),
        ([], WorkType.OTHER),
        (None, WorkType.OTHER),
    ],
)
def test_work_type(types: list[str] | None, expected: WorkType) -> None:
    assert work_type(types) is expected


def test_years_combine_year_and_publication_date(load: Loader) -> None:
    online_first = parse_work(load("paper_alphago.json") | {"publicationDate": "2015-12-30"})
    undated = parse_work(load("paper_alphago.json") | {"year": None})

    assert online_first is not None
    assert (online_first.year, online_first.years) == (2016, [2015, 2016])
    assert undated is not None
    assert (undated.year, undated.years) == (2016, [2016])


def test_papers_without_id_or_title_are_skipped() -> None:
    assert parse_work({"paperId": "abc", "title": None}) is None
    assert parse_work({"title": "A title but no id"}) is None
    assert parse_match({"data": [{"paperId": "abc", "title": "  "}]}) == []


@pytest.mark.parametrize("payload", [[], "text", {"data": None}, {"data": {"paperId": "abc"}}])
def test_unexpected_match_shape(payload: Any) -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_match(payload)


def test_unexpected_paper_shape() -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_work(["not", "an", "object"])


def test_match_query_splits_hyphenated_words() -> None:
    query = SearchQuery(raw="ignored", title="BERT: Pre-training of  Deep Transformers")

    assert match_query(query) == "BERT: Pre training of Deep Transformers"


def test_match_query_clips_the_raw_reference_at_a_word_boundary() -> None:
    text = match_query(SearchQuery(raw="lengthy " * 60))

    assert len(text) <= 300
    assert set(text.split(" ")) == {"lengthy"}


# --- requests -----------------------------------------------------------------------------


async def test_search_sends_the_title_with_the_field_list(settings: Settings, load: Loader) -> None:
    http = FakeFetcher()
    http.add_json(MATCH_URL, load("match_literature_graph.json"))
    source = SemanticScholarSource(http, settings)

    works = await source.search(SearchQuery(raw="Ammar et al. 2018", title=GRAPH_TITLE))

    assert [work.id for work in works] == [GRAPH_PAPER_ID]
    (call,) = http.calls
    assert call.bucket == "semanticscholar"
    assert call.kind == "search"
    assert call.params == {"query": GRAPH_TITLE, "fields": FIELDS}
    assert call.accept == (200, 404)
    assert call.expect == "json"
    assert call.headers == {}


async def test_search_404_means_no_match(settings: Settings) -> None:
    http = FakeFetcher()
    http.add_json(MATCH_URL, {"error": "Title match not found"}, status=404)
    source = SemanticScholarSource(http, settings)

    assert await source.search(SearchQuery(raw="x", title="An unknown title")) == []


async def test_search_with_zero_limit_sends_nothing(settings: Settings) -> None:
    http = FakeFetcher()
    source = SemanticScholarSource(http, settings)

    assert await source.search(SearchQuery(raw="x", title=GRAPH_TITLE), limit=0) == []
    assert http.calls == []


async def test_by_doi(settings: Settings, load: Loader) -> None:
    http = FakeFetcher()
    http.add_json(f"{BASE_URL}/paper/DOI:10.1038/nature16961", load("paper_alphago.json"))
    source = SemanticScholarSource(http, settings)

    work = await source.by_doi("10.1038/nature16961")

    assert work is not None
    assert work.doi == "10.1038/nature16961"
    (call,) = http.calls
    assert call.bucket == "semanticscholar"
    assert call.kind == "lookup"
    assert call.params == {"fields": FIELDS}
    assert call.accept == (200, 404)


async def test_by_doi_404_is_none(settings: Settings) -> None:
    http = FakeFetcher()
    http.add_json(
        f"{BASE_URL}/paper/DOI:10.1038/nature14539",
        {"error": "Paper with id DOI:10.1038/nature14539 not found"},
        status=404,
    )
    source = SemanticScholarSource(http, settings)

    assert await source.by_doi("10.1038/nature14539") is None


async def test_by_doi_escapes_characters_unsafe_in_a_path(settings: Settings, load: Loader) -> None:
    http = FakeFetcher()
    http.add_json(
        f"{BASE_URL}/paper/DOI:10.1016/s0140-6736%2820%2930183-5", load("paper_alphago.json")
    )
    source = SemanticScholarSource(http, settings)

    assert await source.by_doi("10.1016/S0140-6736(20)30183-5") is not None


async def test_by_doi_ignores_values_that_are_not_dois(settings: Settings) -> None:
    http = FakeFetcher()
    source = SemanticScholarSource(http, settings)

    assert await source.by_doi("not a doi") is None
    assert http.calls == []


async def test_api_key_is_sent_only_as_a_header(settings: Settings, load: Loader) -> None:
    keyed = settings.model_copy(update={"semantic_scholar_api_key": SecretStr("s2-test-key")})
    http = FakeFetcher()
    http.add_json(MATCH_URL, load("match_literature_graph.json"))
    source = SemanticScholarSource(http, keyed)

    await source.search(SearchQuery(raw="x", title=GRAPH_TITLE))

    (call,) = http.calls
    assert call.headers == {"x-api-key": "s2-test-key"}
    assert "s2-test-key" not in json.dumps(call.params)


async def test_rate_limiting_is_an_error_not_a_miss(settings: Settings) -> None:
    http = FakeFetcher()
    http.add_json(MATCH_URL, RATE_LIMITED, status=429)
    source = SemanticScholarSource(http, settings)

    with pytest.raises(SourceError, match="429"):
        await source.search(SearchQuery(raw="x", title=GRAPH_TITLE))


async def test_fetcher_errors_propagate(settings: Settings) -> None:
    http = FakeFetcher()
    http.add(MATCH_URL, SourceError("semanticscholar", "timed out"))
    http.add(f"{BASE_URL}/paper/*", SourceUnavailable("semanticscholar", "circuit open"))
    source = SemanticScholarSource(http, settings)

    with pytest.raises(SourceError, match="timed out"):
        await source.search(SearchQuery(raw="x", title=GRAPH_TITLE))
    with pytest.raises(SourceUnavailable, match="circuit open"):
        await source.by_doi("10.1038/nature16961")


async def test_html_instead_of_json_makes_the_source_unavailable(settings: Settings) -> None:
    http = FakeFetcher()
    http.add_text(
        MATCH_URL, "<!doctype html><html><body>Busy</body></html>", content_type="text/html"
    )
    source = SemanticScholarSource(http, settings)

    with pytest.raises(SourceUnavailable):
        await source.search(SearchQuery(raw="x", title=GRAPH_TITLE))
    assert http.unavailable_reason("semanticscholar") is not None
