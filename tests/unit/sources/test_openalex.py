from __future__ import annotations

import json
import string
from collections.abc import Callable
from typing import Any

import pytest
from fakes import FakeFetcher, json_response
from hypothesis import given
from hypothesis import strategies as st
from pydantic import SecretStr

from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.models import Author, WorkType
from citevet.net.types import HttpResponse
from citevet.sources.base import SearchQuery
from citevet.sources.openalex import (
    SELECT,
    OpenAlexSource,
    budget_exhausted,
    coordinates_params,
    parse_lookup,
    parse_search,
    parse_work,
    search_params,
    search_text,
)

WORKS = "https://api.openalex.org/works"
LOOKUP = WORKS + "/doi:"
AUTOCOMPLETE = "https://api.openalex.org/autocomplete/works"
NO_SUGGESTIONS: dict[str, Any] = {"meta": {"count": 0}, "results": []}
BERT = "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"

# 429 bodies follow the error format OpenAlex documents; spending a real budget to record one
# is not worth it.
DAILY_BUDGET_BODY = {
    "error": "Rate limit exceeded",
    "message": "Daily budget exceeded. It resets at midnight UTC.",
    "reason": "daily_budget",
    "dailyRemainingUsd": 0,
}
PER_SECOND_BODY = {
    "error": "Rate limit exceeded",
    "message": "Rate limit exceeded: this key can send 10 requests per second.",
    "reason": "requests_per_second",
    "perSecondLimit": 10,
    "retryAfter": 0.2,
}

Loader = Callable[[str], Any]


@pytest.fixture
def load(fixture_text: Callable[[str], str]) -> Loader:
    def read(name: str) -> Any:
        return json.loads(fixture_text(f"sources/openalex/{name}.json"))

    return read


def _item(**fields: Any) -> dict[str, Any]:
    return {"id": "https://openalex.org/W123", "display_name": "A title", **fields}


def _response(status: int, text: str, headers: dict[str, str] | None = None) -> HttpResponse:
    return HttpResponse(status=status, url=WORKS, text=text, headers=headers or {})


# --- parsing recorded responses ---------------------------------------------------------------


def test_journal_article(load: Loader) -> None:
    work = parse_lookup(load("work_journal_article"))

    assert work is not None
    assert work.source == "openalex"
    assert work.id == "W2919115771"
    assert work.url == "https://openalex.org/W2919115771"
    assert work.title == "Deep learning"
    assert work.doi == "10.1038/nature14539"
    # OpenAlex types this paper "review"; review articles are still articles.
    assert work.type is WorkType.ARTICLE
    assert work.authors == [
        Author(family="LeCun", given="Yann"),
        Author(family="Bengio", given="Yoshua"),
        Author(family="Hinton", given="Geoffrey E."),
    ]
    assert (work.year, work.years) == (2015, [2015])
    assert (work.venue, work.publisher) == ("Nature", "Nature Portfolio")
    assert (work.volume, work.issue, work.pages) == ("521", "7553", "436-444")
    assert work.arxiv_id is None
    assert work.is_retracted is False
    assert work.cited_by == 112905


def test_conference_paper(load: Loader) -> None:
    work = parse_lookup(load("work_proceedings"))

    assert work is not None
    assert work.type is WorkType.PROCEEDINGS
    assert work.doi == "10.1109/cvpr.2016.90"
    assert work.publisher == "Institute of Electrical and Electronics Engineers"
    assert work.pages == "770-778"


def test_retracted_work(load: Loader) -> None:
    work = parse_lookup(load("work_retracted"))

    assert work is not None
    assert work.is_retracted is True
    assert work.authors[0] == Author(family="Wakefield", given="Andrew J.")


def test_paper_in_a_book_series(load: Loader) -> None:
    work = parse_lookup(load("work_book_chapter"))

    assert work is not None
    assert work.type is WorkType.PROCEEDINGS
    assert work.venue == "Lecture notes in computer science"
    assert work.pages == "234-241"


def test_merged_preprint_and_proceedings_record(load: Loader) -> None:
    work = parse_lookup(load("work_arxiv"))

    assert work is not None
    assert work.id == "W2626778328"
    assert work.doi == "10.48550/arxiv.1706.03762"
    assert work.arxiv_id == "1706.03762"
    assert work.type is WorkType.PROCEEDINGS
    assert work.venue == "neural information processing systems"
    assert (work.volume, work.pages) == ("30", "5998-6008")


def test_title_search_results(load: Loader) -> None:
    works = parse_search(load("search_title"))

    assert [work.id for work in works] == ["W2896457183", "W2963341956", "W3033156098"]
    assert [work.type for work in works] == [
        WorkType.PREPRINT,
        WorkType.PROCEEDINGS,
        WorkType.ARTICLE,
    ]
    assert [work.arxiv_id for work in works] == ["1810.04805", None, None]
    assert works[1].doi == "10.18653/v1/n19-1423"
    assert works[0].title == works[1].title == BERT


# --- parsing rules ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("openalex_type", "source_type", "expected"),
    [
        ("article", "journal", WorkType.ARTICLE),
        ("article", "conference", WorkType.PROCEEDINGS),
        ("conference-paper", "conference", WorkType.PROCEEDINGS),
        ("review", "journal", WorkType.ARTICLE),
        ("preprint", "repository", WorkType.PREPRINT),
        ("book", None, WorkType.BOOK),
        ("book-chapter", "book series", WorkType.CHAPTER),
        ("dissertation", "repository", WorkType.THESIS),
        ("report", None, WorkType.REPORT),
        ("dataset", "repository", WorkType.DATASET),
        ("software", "repository", WorkType.SOFTWARE),
        ("erratum", "journal", WorkType.OTHER),
        ("retraction", "journal", WorkType.OTHER),
        ("paratext", "journal", WorkType.OTHER),
        ("libguides", None, WorkType.OTHER),
        ("a-type-added-later", None, WorkType.OTHER),
    ],
)
def test_type_table(openalex_type: str, source_type: str | None, expected: WorkType) -> None:
    work = parse_work(_item(type=openalex_type, primary_location={"source": {"type": source_type}}))

    assert work is not None
    assert work.type is expected


def test_records_without_id_or_title_are_skipped() -> None:
    assert parse_work(_item(id=None)) is None
    assert parse_work(_item(display_name="")) is None
    assert parse_work(_item(display_name=None, title="Fallback title")) is not None


def test_author_names() -> None:
    work = parse_work(
        _item(
            authorships=[
                {"author": {"display_name": "Ludwig van Beethoven"}},
                {"author": {"display_name": None}, "raw_author_name": "Curie, Marie"},
                {"author": {}, "raw_author_name": ""},
                "not an authorship",
            ]
        )
    )

    assert work is not None
    assert work.authors == [
        Author(family="van Beethoven", given="Ludwig"),
        Author(family="Curie", given="Marie"),
    ]


def test_arxiv_ids_only_from_arxiv_links() -> None:
    elsewhere = parse_work(
        _item(locations=[{"landing_page_url": "https://journal.example/abs/2003.01234"}])
    )
    on_arxiv = parse_work(
        _item(locations=[{"landing_page_url": "https://arxiv.org/abs/2003.01234v2"}])
    )
    by_doi = parse_work(_item(locations=[{"doi": "https://doi.org/10.48550/arXiv.2003.01234"}]))

    assert elsewhere is not None
    assert elsewhere.arxiv_id is None
    assert on_arxiv is not None
    assert on_arxiv.arxiv_id == "2003.01234"
    assert by_doi is not None
    assert by_doi.arxiv_id == "2003.01234"


def test_venue_falls_back_to_the_printed_source_name() -> None:
    work = parse_work(_item(primary_location={"source": None, "raw_source_name": "Proc. SODA"}))

    assert work is not None
    assert work.venue == "Proc. SODA"
    assert work.publisher is None


def test_pages_and_years() -> None:
    work = parse_work(
        _item(
            biblio={"first_page": "12", "last_page": "12"},
            publication_year=None,
            publication_date="2009-07-01",
        )
    )

    assert work is not None
    assert work.pages == "12"
    assert (work.year, work.years) == (2009, [2009])


@pytest.mark.parametrize("payload", [[], None, "text"])
def test_lookup_with_unexpected_shape(payload: Any) -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_lookup(payload)


@pytest.mark.parametrize("payload", [{"meta": {}}, {"results": None}, []])
def test_search_with_unexpected_shape(payload: Any) -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_search(payload)


_KEYS = st.sampled_from(
    [
        *SELECT.split(","),
        "title",
        "author",
        "raw_author_name",
        "source",
        "raw_source_name",
        "host_organization_name",
        "landing_page_url",
        "pdf_url",
        "arxiv",
        "first_page",
        "last_page",
        "volume",
        "issue",
    ]
) | st.text(max_size=6)
_LEAVES = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False)
    | st.text(max_size=12)
    | st.sampled_from(
        [
            "article",
            "conference",
            "https://arxiv.org/abs/1706.03762",
            "https://doi.org/10.48550/arxiv.1706.03762",
            "2017-06-12",
        ]
    )
)
_JSON = st.recursive(
    _LEAVES,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_KEYS, inner, max_size=4),
    max_leaves=16,
)


@given(fields=st.dictionaries(_KEYS, _JSON, max_size=8))
def test_odd_records_never_raise(fields: dict[str, Any]) -> None:
    work = parse_work({**fields, "id": "https://openalex.org/W1", "display_name": "T"})

    assert work is not None
    assert work.id == "W1"


@given(st.text())
def test_search_text_carries_no_query_syntax(text: str) -> None:
    cleaned = search_text(text)

    assert len(cleaned) <= 300
    assert cleaned == cleaned.strip()
    assert not any(char in string.punctuation + string.ascii_uppercase for char in cleaned)


# --- search parameters ------------------------------------------------------------------------


def test_known_titles_are_searched_in_titles() -> None:
    params = search_params(SearchQuery(raw=f"Devlin J. et al. {BERT}. NAACL 2019", title=BERT), 5)

    assert params == {
        "per_page": 5,
        "select": SELECT,
        "search.title": "bert pre training of deep bidirectional transformers for language "
        "understanding",
    }


def test_reference_strings_are_searched_everywhere() -> None:
    params = search_params(SearchQuery(raw="He, K. (2016). Deep residual learning, CVPR."), 3)

    assert params == {
        "per_page": 3,
        "select": SELECT,
        "search": "he k 2016 deep residual learning cvpr",
    }


def test_capitalised_operators_are_lower_cased() -> None:
    params = search_params(SearchQuery(raw="x", title="NEURAL NETWORKS AND FUZZY SYSTEMS"), 5)

    assert params is not None
    assert params["search.title"] == "neural networks and fuzzy systems"


def test_long_text_is_clipped_at_a_word() -> None:
    params = search_params(SearchQuery(raw="segmentation " * 60), 5)

    assert params is not None
    text = str(params["search"])
    assert len(text) <= 300
    assert text.split(" ")[-1] == "segmentation"


def test_nothing_to_search() -> None:
    assert search_params(SearchQuery(raw="?!", title="???"), 5) is None
    assert search_params(SearchQuery(raw="Deep learning"), 0) is None
    fallback = search_params(SearchQuery(raw="Deep learning", title="???"), 5)
    assert fallback is not None
    assert fallback["search"] == "deep learning"


# --- daily budget -----------------------------------------------------------------------------


def test_budget_reasons() -> None:
    assert budget_exhausted(_response(429, json.dumps(DAILY_BUDGET_BODY))) is True
    assert budget_exhausted(_response(429, json.dumps(PER_SECOND_BODY))) is False
    busy = {"error": "Rate limit exceeded", "message": "Busy"}
    assert budget_exhausted(_response(429, json.dumps(busy))) is False


def test_budget_from_headers_when_the_body_has_no_reason() -> None:
    assert budget_exhausted(_response(429, "", {"x-ratelimit-remaining": "0"})) is True
    assert budget_exhausted(_response(429, "", {"x-ratelimit-remaining": "-10"})) is True
    assert budget_exhausted(_response(429, "", {"x-ratelimit-remaining": "950"})) is False
    assert budget_exhausted(_response(429, "", {"x-ratelimit-remaining": "n/a"})) is False
    assert budget_exhausted(_response(429, "<html>Too Many Requests</html>")) is False


# --- the client -------------------------------------------------------------------------------


async def test_by_doi_request(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(LOOKUP + "10.1016/s0140-6736%2897%2911096-0", load("work_retracted"))

    work = await OpenAlexSource(fetcher, settings).by_doi("10.1016/S0140-6736(97)11096-0")

    assert work is not None
    assert work.is_retracted is True
    [call] = fetcher.calls
    assert call.bucket == "openalex.lookup"
    assert call.kind == "lookup"
    assert call.accept == (200, 404, 429)
    assert call.params == {"select": SELECT}


async def test_by_doi_not_found(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(LOOKUP + "10.1038/citevet-test-missing-0000", load("work_missing"), status=404)
    source = OpenAlexSource(fetcher, settings)

    assert await source.by_doi("10.1038/citevet-test-missing-0000") is None
    assert await source.by_doi("not a doi") is None
    assert len(fetcher.calls) == 1


async def test_api_key_is_sent_and_mailto_is_not(settings: Settings, load: Loader) -> None:
    keyed = settings.model_copy(
        update={"openalex_api_key": SecretStr("test-key"), "contact_email": "someone@example.org"}
    )
    fetcher = FakeFetcher()
    fetcher.add_json(LOOKUP + "10.1038/nature14539", load("work_journal_article"))
    fetcher.add_json(AUTOCOMPLETE, NO_SUGGESTIONS)
    fetcher.add_json(WORKS, load("search_title"))
    source = OpenAlexSource(fetcher, keyed)

    await source.by_doi("10.1038/nature14539")
    await source.search(SearchQuery(raw=BERT, title=BERT))

    for call in fetcher.calls:
        assert call.params["api_key"] == "test-key"
        assert "mailto" not in call.params


async def test_title_search_runs_when_autocomplete_suggests_nothing(
    settings: Settings, load: Loader
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(AUTOCOMPLETE, NO_SUGGESTIONS)
    fetcher.add_json(WORKS, load("search_title"))

    works = await OpenAlexSource(fetcher, settings).search(
        SearchQuery(raw=BERT, title=BERT), limit=2
    )

    assert [work.id for work in works] == ["W2896457183", "W2963341956"]
    suggest, call = fetcher.calls
    assert suggest.bucket == "openalex.autocomplete"
    assert suggest.params["q"].startswith("bert: pre-training")
    assert call.bucket == "openalex.search"
    assert call.kind == "search"
    assert call.accept == (200, 404, 429)
    assert call.params["per_page"] == 2
    assert call.params["search.title"].startswith("bert pre training")
    assert "search" not in call.params


async def test_search_with_nothing_to_send(settings: Settings) -> None:
    fetcher = FakeFetcher()

    assert await OpenAlexSource(fetcher, settings).search(SearchQuery(raw="...")) == []
    assert fetcher.calls == []


async def test_a_spent_budget_stops_only_the_metered_search(
    settings: Settings, load: Loader
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(AUTOCOMPLETE, NO_SUGGESTIONS)
    fetcher.add(WORKS, json_response(DAILY_BUDGET_BODY, status=429, url=WORKS))
    fetcher.add_json(LOOKUP + "10.1038/nature14539", load("work_journal_article"))
    source = OpenAlexSource(fetcher, settings)

    # Autocomplete has answered for the title: the refused search finds nothing, and the
    # attempt is an answer rather than a failure.
    assert await source.search(SearchQuery(raw=BERT, title=BERT)) == []
    assert source.metered_exhausted
    assert fetcher.unavailable_reason("openalex") is None
    # The free endpoints go on answering; no metered search is sent again.
    assert await source.search(SearchQuery(raw=BERT, title=BERT)) == []
    assert await source.by_doi("10.1038/nature14539") is not None
    assert [call.url for call in fetcher.calls] == [
        AUTOCOMPLETE,
        WORKS,
        AUTOCOMPLETE,
        LOOKUP + "10.1038/nature14539",
    ]


async def test_a_spent_budget_leaves_unanswered_what_only_a_metered_request_answers(
    settings: Settings,
) -> None:
    fetcher = FakeFetcher()
    fetcher.add(WORKS, json_response(DAILY_BUDGET_BODY, status=429, url=WORKS))
    source = OpenAlexSource(fetcher, settings)

    # Nothing else asked OpenAlex about these, so they fail rather than find nothing.
    with pytest.raises(SourceUnavailable, match="daily budget used up"):
        await source.search(LOCATED)
    with pytest.raises(SourceUnavailable, match="daily budget used up"):
        await source.search(SearchQuery(raw="Deep learning"))
    assert len(fetcher.calls) == 1
    assert fetcher.unavailable_reason("openalex") is None


async def test_a_spent_budget_on_a_free_endpoint_makes_openalex_unavailable(
    settings: Settings,
) -> None:
    fetcher = FakeFetcher()
    fetcher.add(AUTOCOMPLETE, json_response(DAILY_BUDGET_BODY, status=429, url=AUTOCOMPLETE))
    source = OpenAlexSource(fetcher, settings)

    with pytest.raises(SourceUnavailable, match="daily budget used up"):
        await source.search(SearchQuery(raw=BERT, title=BERT))
    assert fetcher.unavailable_reason("openalex") == "daily budget used up"


async def test_budget_header_alone_is_enough(settings: Settings) -> None:
    fetcher = FakeFetcher()
    fetcher.add(WORKS + "*", _response(429, "", {"x-ratelimit-remaining": "0"}))

    with pytest.raises(SourceUnavailable, match="daily budget used up"):
        await OpenAlexSource(fetcher, settings).by_doi("10.1038/nature14539")


async def test_per_second_limit_is_left_to_the_http_layer(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(AUTOCOMPLETE, NO_SUGGESTIONS)
    fetcher.add(WORKS, json_response(PER_SECOND_BODY, status=429, url=WORKS), times=1)
    fetcher.add_json(WORKS, load("search_title"))

    works = await OpenAlexSource(fetcher, settings).search(SearchQuery(raw=BERT, title=BERT))

    assert len(works) == 3
    _, first, second = fetcher.calls
    assert first.accept == (200, 404, 429)
    assert second.accept == (200, 404)
    assert second.params == first.params
    assert first.kind == second.kind == "search"
    assert fetcher.unavailable_reason("openalex") is None


@pytest.mark.parametrize(
    ("status", "error"), [(503, SourceError), (403, SourceUnavailable), (202, SourceUnavailable)]
)
async def test_fetcher_errors_propagate(
    settings: Settings, status: int, error: type[Exception]
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(WORKS, {}, status=status)

    with pytest.raises(error):
        await OpenAlexSource(fetcher, settings).search(SearchQuery(raw="Deep learning"))


async def test_unexpected_body_is_a_source_error(settings: Settings) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(WORKS, {"meta": {"count": 0}})

    with pytest.raises(SourceError, match="unexpected response shape"):
        await OpenAlexSource(fetcher, settings).search(SearchQuery(raw="Deep learning"))


def test_capabilities() -> None:
    assert OpenAlexSource.name == "openalex"
    assert OpenAlexSource.core is True
    assert OpenAlexSource.supports_doi is True
    assert OpenAlexSource.supports_search is True


# --- free title lookups through autocomplete ------------------------------------------------------

ATTENTION = "Attention Is All You Need"
SUGGESTIONS: dict[str, Any] = {
    "results": [
        {
            "id": "https://openalex.org/W2626778328",
            "display_name": "Attention Is All You Need",
            "hint": "Ashish Vaswani, Noam Shazeer, Niki Parmar, et al.",
            "external_id": "https://doi.org/10.48550/arxiv.1706.03762",
        },
        {
            "id": "https://openalex.org/W9000000001",
            "display_name": "A survey of attention mechanisms in vision",
            "hint": "Someone Else",
        },
        {"id": "https://openalex.org/W9000000002", "display_name": "Attention is all you need"},
    ]
}


def _record(work_id: str, title: str, year: int) -> dict[str, Any]:
    return _item(id=f"https://openalex.org/{work_id}", display_name=title, publication_year=year)


async def test_autocomplete_suggestions_are_fetched_as_full_records(settings: Settings) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(AUTOCOMPLETE, SUGGESTIONS)
    fetcher.add_json(WORKS + "/W2626778328", _record("W2626778328", ATTENTION, 2017))
    fetcher.add_json(WORKS + "/W9000000002", _record("W9000000002", ATTENTION, 2025))

    query = SearchQuery(raw=ATTENTION, title=ATTENTION)
    works = await OpenAlexSource(fetcher, settings).search(query)

    assert [work.id for work in works] == ["W2626778328", "W9000000002"]
    assert [work.year for work in works] == [2017, 2025]
    # The dissimilar suggestion is never fetched, and the metered search never runs.
    assert [call.url for call in fetcher.calls] == [
        AUTOCOMPLETE,
        WORKS + "/W2626778328",
        WORKS + "/W9000000002",
    ]
    assert fetcher.calls[0].params["q"] == "attention is all you need"


async def test_dissimilar_suggestions_fall_back_to_the_title_search(
    settings: Settings, load: Loader
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(AUTOCOMPLETE, {"results": [SUGGESTIONS["results"][1]]})
    fetcher.add_json(WORKS, load("search_title"))

    works = await OpenAlexSource(fetcher, settings).search(SearchQuery(raw=BERT, title=BERT))

    assert works
    assert [call.url for call in fetcher.calls] == [AUTOCOMPLETE, WORKS]


def test_autocomplete_keeps_apostrophes() -> None:
    from citevet.sources.openalex import autocomplete_text

    title = "Why Johnny Can't Encrypt: A Usability Evaluation of PGP 5.0"
    assert autocomplete_text(title) == "why johnny can't encrypt: a usability evaluation of pgp 5.0"


async def test_low_budget_skips_the_metered_title_search(settings: Settings) -> None:
    from citevet.net.types import HttpResponse as Response

    fetcher = FakeFetcher()
    empty = Response(
        status=200,
        url=AUTOCOMPLETE,
        text='{"results": []}',
        headers={"content-type": "application/json", "x-ratelimit-remaining": "120"},
    )
    fetcher.add(AUTOCOMPLETE, empty)
    source = OpenAlexSource(fetcher, settings)

    works = await source.search(SearchQuery(raw=BERT, title=BERT))

    assert works == []
    assert source.remaining_budget == 120
    assert [call.url for call in fetcher.calls] == [AUTOCOMPLETE]


# --- references located by volume, first page and year ----------------------------------------

LOCATED = SearchQuery(
    raw="J. Aasi et al., Classical Quantum Gravity 32, 074001 (2015).",
    authors=("Aasi",),
    year=2015,
    venue="Classical Quantum Gravity",
    volume="32",
    first_page="074001",
)
ADVANCED_LIGO: dict[str, Any] = {
    "meta": {"count": 1},
    "results": [
        _item(
            id="https://openalex.org/W1529429898",
            display_name="Advanced LIGO",
            doi="https://doi.org/10.1088/0264-9381/32/7/074001",
            publication_year=2015,
            biblio={"volume": "32", "issue": "7", "first_page": "074001", "last_page": None},
            authorships=[
                {"author": {"display_name": "J. Aasi"}},
                {"author": {"display_name": "B. P. Abbott"}},
            ],
        )
    ],
}


async def test_a_reference_located_by_its_numbers_is_looked_up_with_a_filter(
    settings: Settings,
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(WORKS, ADVANCED_LIGO)

    works = await OpenAlexSource(fetcher, settings).search(LOCATED, limit=5)

    assert [(work.volume, work.pages) for work in works] == [("32", "074001")]
    [call] = fetcher.calls
    assert call.url == WORKS
    assert (call.bucket, call.kind) == ("openalex.search", "search")
    assert call.params == {
        "filter": "biblio.volume:32,biblio.first_page:074001,publication_year:2014-2016",
        "per_page": 5,
        "select": SELECT,
    }


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"title": "Advanced LIGO"}, id="has-a-title"),
        pytest.param({"year": None}, id="no-year"),
        pytest.param({"volume": None}, id="no-volume"),
        pytest.param({"first_page": None}, id="no-page"),
        pytest.param({"first_page": "074001,074002"}, id="page-breaks-the-filter"),
        pytest.param({"volume": "32|33"}, id="volume-breaks-the-filter"),
    ],
)
def test_the_filter_needs_volume_first_page_and_year_and_no_title(
    change: dict[str, Any],
) -> None:
    assert coordinates_params(LOCATED.model_copy(update=change), 5) is None
    assert coordinates_params(LOCATED, 0) is None
