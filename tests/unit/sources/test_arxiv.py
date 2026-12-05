"""arXiv client: Atom parsing, batched lookups, malformed-identifier recovery and title search.

The fixtures are export API responses recorded in December 2026, with abstracts, links and
categories removed.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from fakes import Call, FakeFetcher, text_response

from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.models import Author, WorkType
from citevet.net.types import HttpResponse
from citevet.sources.arxiv import (
    API_URL,
    ArxivSource,
    parse_errors,
    parse_feed,
    search_query,
    significant_words,
)
from citevet.sources.base import SearchQuery

ATOM = "application/atom+xml; charset=utf-8"
FeedText = Callable[[str], str]


@pytest.fixture
def feed_text(fixture_text: Callable[[str], str]) -> FeedText:
    def read(name: str) -> str:
        return fixture_text(f"sources/arxiv/{name}")

    return read


def atom(text: str, *, status: int = 200) -> HttpResponse:
    return text_response(text, status=status, content_type=ATOM, url=API_URL)


def synthetic_feed(ids: list[str]) -> str:
    """A minimal feed with one entry per identifier, as arXiv returns for known ids."""
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/{arxiv_id}v1</id><title>Paper {arxiv_id}</title>"
        "<published>2021-01-04T00:00:00Z</published><updated>2021-01-04T00:00:00Z</updated>"
        "<author><name>Ada Lovelace</name></author></entry>"
        for arxiv_id in ids
    )
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'


def requested(call: Call) -> list[str]:
    return str(call.params["id_list"]).split(",")


# --- parsing ------------------------------------------------------------------------------


def test_batch_feed(feed_text: FeedText) -> None:
    works = {work.id: work for work in parse_feed(feed_text("batch.xml"))}

    assert list(works) == ["hep-th/9711200", "1706.03762", "1810.04805"], "arXiv's order"
    maldacena = works["hep-th/9711200"]
    assert maldacena.source == "arxiv"
    assert maldacena.title == "The Large N Limit of Superconformal Field Theories and Supergravity"
    assert maldacena.authors == [Author(family="Maldacena", given="Juan M.")]
    assert (maldacena.year, maldacena.years) == (1997, [1997, 1998])
    assert maldacena.published_doi == "10.1023/a:1026654312961"
    assert maldacena.doi == "10.48550/arxiv.hep-th/9711200"
    assert maldacena.arxiv_id == "hep-th/9711200"
    assert maldacena.url == "https://arxiv.org/abs/hep-th/9711200"
    assert maldacena.venue == "arXiv"
    assert maldacena.type is WorkType.PREPRINT

    attention = works["1706.03762"]
    assert (attention.year, attention.years) == (2017, [2017, 2023])
    assert len(attention.authors) == 8
    assert attention.authors[0] == Author(family="Vaswani", given="Ashish")
    assert attention.published_doi is None


def test_error_feed(feed_text: FeedText) -> None:
    text = feed_text("error_malformed_id.xml")

    assert parse_feed(text) == []
    assert parse_errors(text) == [
        ("incorrect_id_format_for_notanid", "incorrect id format for notanid")
    ]


def test_feed_title_and_whitespace_are_collapsed() -> None:
    text = (
        '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
        "<id>http://arxiv.org/abs/2101.00001v2</id><title>A Title\n  Split  Over Lines</title>"
        "<published>2021-01-01T00:00:00Z</published></entry>"
        "<entry><id>http://arxiv.org/abs/2101.00002v1</id><title> </title></entry></feed>"
    )

    works = parse_feed(text)

    assert [(work.id, work.title, work.years) for work in works] == [
        ("2101.00001", "A Title Split Over Lines", [2021])
    ]


@pytest.mark.parametrize(
    "text",
    ["not xml at all", "<html><body>Service busy</body></html>", "<feed><entry/></feed>"],
)
def test_anything_but_an_atom_feed_is_rejected(text: str) -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_feed(text)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Attention Is All You Need", ["Attention", "All", "Need"]),
        (
            "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
            [
                "BERT",
                "Pre",
                "training",
                "Deep",
                "Bidirectional",
                "Transformers",
                "Language",
                "Understanding",
            ],
        ),
        ("Rényi Differential Privacy", ["Differential", "Privacy"]),
        (
            "An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale",
            ["Image", "Worth", "Words", "Transformers", "Recognition", "Scale"],
        ),
        (
            "Planck 2018 results. VI. Cosmological parameters",
            ["Planck", "results", "VI", "Cosmological", "parameters"],
        ),
        ("Is P = NP? Or Not", ["NP"]),
    ],
)
def test_significant_words(title: str, expected: list[str]) -> None:
    assert significant_words(title) == expected


def test_significant_words_are_capped() -> None:
    title = "one two three four five six seven eight nine ten"

    assert significant_words(title) == title.split()[:8]


def test_search_query_requires_each_title_word() -> None:
    query = SearchQuery(
        raw="Vaswani et al. Attention is all you need", title="Attention Is All You Need"
    )

    assert search_query(query) == "ti:Attention AND ti:All AND ti:Need"


def test_search_query_without_a_title_searches_all_fields() -> None:
    query = SearchQuery(raw="Vaswani, Shazeer. Attention is all you need. 2017")

    assert (
        search_query(query)
        == "all:Vaswani AND all:Shazeer AND all:Attention AND all:all AND all:need"
    )


def test_search_query_with_nothing_to_search_for() -> None:
    assert search_query(SearchQuery(raw="ignored", title="Is it?")) is None


# --- lookups by identifier ----------------------------------------------------------------


async def test_by_ids_sends_one_normalised_batch(settings: Settings, feed_text: FeedText) -> None:
    http = FakeFetcher()
    http.add(API_URL, atom(feed_text("batch.xml")))
    source = ArxivSource(http, settings)

    found = await source.by_ids(
        ["arXiv:1706.03762v5", "1810.04805", "https://arxiv.org/abs/hep-th/9711200v2", "1706.03762"]
    )

    assert set(found) == {"1706.03762", "1810.04805", "hep-th/9711200"}
    (call,) = http.calls
    assert call.bucket == "arxiv"
    # Unknown ids are left out of a batch answer, so it is cached like a search.
    assert call.kind == "search"
    assert call.params == {"id_list": "1706.03762,1810.04805,hep-th/9711200", "max_results": 3}
    assert call.accept == (200, 400)
    assert call.expect == "xml"


async def test_unknown_ids_are_simply_absent(settings: Settings, feed_text: FeedText) -> None:
    http = FakeFetcher()
    http.add(API_URL, atom(feed_text("batch_unknown_id.xml")))
    source = ArxivSource(http, settings)

    found = await source.by_ids(["1706.03762", "1706.99999", "hep-th/9711200"])

    assert set(found) == {"1706.03762", "hep-th/9711200"}


async def test_by_id(settings: Settings, feed_text: FeedText) -> None:
    http = FakeFetcher()
    http.add(API_URL, atom(feed_text("batch_unknown_id.xml")))
    source = ArxivSource(http, settings)

    work = await source.by_id("arXiv:1706.03762v7")
    missing = await source.by_id("1706.99999")

    assert work is not None
    assert work.title == "Attention Is All You Need"
    assert missing is None
    assert [call.params["id_list"] for call in http.calls] == ["1706.03762", "1706.99999"]


async def test_invalid_ids_are_never_sent(settings: Settings) -> None:
    http = FakeFetcher()
    source = ArxivSource(http, settings)

    assert await source.by_ids(["notanid", "1713.00001", ""]) == {}
    assert await source.by_id("garbage") is None
    assert http.calls == []


async def test_large_requests_are_split_into_batches_of_100(settings: Settings) -> None:
    http = FakeFetcher()
    http.add(API_URL, lambda call: atom(synthetic_feed(requested(call))))
    source = ArxivSource(http, settings)
    ids = [f"2101.{number:05d}" for number in range(1, 251)]

    found = await source.by_ids(ids)

    assert len(found) == 250
    assert [len(requested(call)) for call in http.calls] == [100, 100, 50]
    assert [call.params["max_results"] for call in http.calls] == [100, 100, 50]


async def test_a_rejected_id_is_dropped_and_the_rest_retried(
    settings: Settings, feed_text: FeedText
) -> None:
    bad = "abc/9901001"
    error = feed_text("error_malformed_id.xml").replace("notanid", bad)

    def respond(call: Call) -> HttpResponse:
        ids = requested(call)
        return atom(error, status=400) if bad in ids else atom(synthetic_feed(ids))

    http = FakeFetcher()
    http.add(API_URL, respond)
    source = ArxivSource(http, settings)

    found = await source.by_ids(["1706.03762", bad, "hep-th/9711200"])

    assert set(found) == {"1706.03762", "hep-th/9711200"}
    assert [requested(call) for call in http.calls] == [
        ["1706.03762", bad, "hep-th/9711200"],
        ["1706.03762", "hep-th/9711200"],
    ]


async def test_an_unrecognised_rejection_is_isolated_by_halving(
    settings: Settings, feed_text: FeedText
) -> None:
    bad = "abc/9901001"
    # arXiv names the identifier differently from how it was sent.
    error = feed_text("error_malformed_id.xml").replace("notanid", "ABC/9901001")

    def respond(call: Call) -> HttpResponse:
        ids = requested(call)
        return atom(error, status=400) if bad in ids else atom(synthetic_feed(ids))

    http = FakeFetcher()
    http.add(API_URL, respond)
    source = ArxivSource(http, settings)

    found = await source.by_ids(["1706.03762", "1810.04805", bad, "hep-th/9711200"])

    assert set(found) == {"1706.03762", "1810.04805", "hep-th/9711200"}
    assert [requested(call) for call in http.calls] == [
        ["1706.03762", "1810.04805", bad, "hep-th/9711200"],
        ["1706.03762", "1810.04805"],
        [bad, "hep-th/9711200"],
        [bad],
        ["hep-th/9711200"],
    ]


async def test_other_rejections_raise(settings: Settings, feed_text: FeedText) -> None:
    error = (
        feed_text("error_malformed_id.xml")
        .replace("incorrect_id_format_for_notanid", "start_must_be_an_integer")
        .replace("incorrect id format for notanid", "start must be an integer")
    )
    http = FakeFetcher()
    http.add(API_URL, atom(error, status=400))
    source = ArxivSource(http, settings)

    with pytest.raises(SourceError, match="start must be an integer"):
        await source.by_ids(["1706.03762"])


# --- search -------------------------------------------------------------------------------


async def test_search(settings: Settings, feed_text: FeedText) -> None:
    http = FakeFetcher()
    http.add(API_URL, atom(feed_text("search_attention.xml")))
    source = ArxivSource(http, settings)

    works = await source.search(SearchQuery(raw="x", title="Attention Is All You Need"))

    assert [work.id for work in works][:2] == ["2104.04692", "1706.03762"]
    assert len(works) == 5
    (call,) = http.calls
    assert call.bucket == "arxiv"
    assert call.kind == "search"
    assert call.params == {"search_query": "ti:Attention AND ti:All AND ti:Need", "max_results": 5}
    assert call.accept == (200,)
    assert call.expect == "xml"


async def test_search_honours_the_limit(settings: Settings, feed_text: FeedText) -> None:
    http = FakeFetcher()
    http.add(API_URL, atom(feed_text("search_attention.xml")))
    source = ArxivSource(http, settings)

    works = await source.search(SearchQuery(raw="x", title="Attention Is All You Need"), limit=2)

    assert len(works) == 2
    assert http.calls[0].params["max_results"] == 2


async def test_search_with_nothing_to_search_for_sends_nothing(settings: Settings) -> None:
    http = FakeFetcher()
    source = ArxivSource(http, settings)

    assert await source.search(SearchQuery(raw="x", title="Is it?")) == []
    assert await source.search(SearchQuery(raw="x", title="Layer Normalization"), limit=0) == []
    assert http.calls == []


# --- failures -----------------------------------------------------------------------------


async def test_a_404_is_an_error_not_an_empty_result(settings: Settings) -> None:
    http = FakeFetcher()
    http.add(API_URL, atom("<feed/>", status=404))
    source = ArxivSource(http, settings)

    with pytest.raises(SourceError, match="404"):
        await source.search(SearchQuery(raw="x", title="Layer Normalization"))
    with pytest.raises(SourceError, match="404"):
        await source.by_ids(["1607.06450"])


async def test_fetcher_errors_propagate(settings: Settings) -> None:
    http = FakeFetcher()
    http.add(API_URL, SourceError("arxiv", "HTTP 503 after retries"))
    source = ArxivSource(http, settings)

    with pytest.raises(SourceError, match="503"):
        await source.by_ids(["1706.03762"])


async def test_an_html_page_makes_arxiv_unavailable(settings: Settings) -> None:
    http = FakeFetcher()
    http.add_text(
        API_URL, "<!DOCTYPE html><html><body>Rate exceeded.</body></html>", content_type="text/html"
    )
    source = ArxivSource(http, settings)

    with pytest.raises(SourceUnavailable):
        await source.search(SearchQuery(raw="x", title="Layer Normalization"))
    assert http.unavailable_reason("arxiv") is not None
