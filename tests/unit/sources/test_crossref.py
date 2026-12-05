from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from fakes import FakeFetcher
from hypothesis import given
from hypothesis import strategies as st

from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.models import Author, WorkType
from citevet.sources.base import SearchQuery
from citevet.sources.crossref import (
    FIELD_SEARCH_ROWS,
    FIELDS,
    CrossrefSource,
    container_query,
    field_search_params,
    parse_lookup,
    parse_search,
    parse_work,
)

LOOKUP = "https://api.crossref.org/works/"
SEARCH = "https://api.crossref.org/works"
RETRACTED_DOI = "10.1016/s0140-6736(97)11096-0"

Loader = Callable[[str], Any]


@pytest.fixture
def load(fixture_text: Callable[[str], str]) -> Loader:
    def read(name: str) -> Any:
        return json.loads(fixture_text(f"sources/crossref/{name}.json"))

    return read


def _item(**fields: Any) -> dict[str, Any]:
    return {"DOI": "10.5555/12345678", "title": ["A title"], **fields}


# --- parsing recorded responses ---------------------------------------------------------------


def test_journal_article(load: Loader) -> None:
    work = parse_lookup(load("work_journal_article"))

    assert work is not None
    assert work.source == "crossref"
    assert work.id == work.doi == "10.1038/nature14539"
    assert work.url == "https://doi.org/10.1038/nature14539"
    assert work.title == "Deep learning"
    assert work.subtitle is None
    assert work.authors == [
        Author(family="LeCun", given="Yann"),
        Author(family="Bengio", given="Yoshua"),
        Author(family="Hinton", given="Geoffrey"),
    ]
    assert (work.year, work.years) == (2015, [2015])
    assert work.venue == "Nature"
    assert work.publisher == "Springer Science and Business Media LLC"
    assert (work.volume, work.issue, work.pages) == ("521", "7553", "436-444")
    assert work.type is WorkType.ARTICLE
    assert work.is_retracted is False
    assert work.published_doi is None
    assert work.cited_by == 80104


def test_proceedings_article(load: Loader) -> None:
    work = parse_lookup(load("work_proceedings"))

    assert work is not None
    assert work.type is WorkType.PROCEEDINGS
    assert work.venue == "2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)"
    assert work.authors[0] == Author(family="He", given="Kaiming")
    assert (work.year, work.pages) == (2016, "770-778")


def test_book_chapter_names_the_volume_rather_than_the_series(load: Loader) -> None:
    work = parse_lookup(load("work_book_chapter"))

    assert work is not None
    assert work.type is WorkType.CHAPTER
    assert work.venue == "Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015"
    assert work.isbns == ["9783319245737", "9783319245744"]
    assert work.years == [2015]


def test_retraction_comes_from_updated_by(load: Loader) -> None:
    message = load("work_retracted")["message"]
    work = parse_work(message)

    assert work is not None
    assert work.is_retracted is True
    assert work.title is not None
    assert work.title.startswith("RETRACTED: Ileal-lymphoid-nodular hyperplasia")
    # created (2002) and deposited (2019) describe the metadata, not the article.
    assert (work.year, work.years) == (1998, [1998])

    without_marker = parse_work({**message, "title": ["Ileal-lymphoid-nodular hyperplasia"]})
    assert without_marker is not None
    assert without_marker.is_retracted is True


def test_posted_content_without_a_published_version(load: Loader) -> None:
    work = parse_lookup(load("work_preprint"))

    assert work is not None
    assert work.type is WorkType.PREPRINT
    assert work.published_doi is None
    assert work.venue is None
    assert work.publisher == "openRxiv"
    assert (work.year, work.years) == (2020, [2020])
    assert len(work.authors) == 29


def test_preprints_link_to_their_version_of_record(load: Loader) -> None:
    works = parse_search(load("search_preprints"))

    assert [work.type for work in works] == [WorkType.PREPRINT] * 3
    assert [work.published_doi for work in works] == [
        "10.1364/oe.572415",
        "10.2337/ds24-0025",
        "10.3390/su16177745",
    ]


def test_markup_escaped_twice_is_still_removed(load: Loader) -> None:
    works = parse_search(load("search_preprints"))

    assert works[1].title == (
        "LGBTQ+ Supportive and Inclusive Care Practices: Survey Data From the T1D Exchange "
        "Quality Improvement Collaborative"
    )


def test_organisation_author_keeps_its_whole_name(load: Loader) -> None:
    work = parse_lookup(load("work_consortium"))

    assert work is not None
    assert work.authors == [Author(family="The ENCODE Project Consortium")]


def test_mathml_title_is_reduced_to_its_text(load: Loader) -> None:
    work = parse_lookup(load("work_mathml"))

    assert work is not None
    assert work.title == "Evidence for the 2 π Decay of the K 2 0 Meson"
    assert work.authors[0] == Author(family="Christenson", given="J. H.")


def test_search_results_keep_crossref_order(load: Loader) -> None:
    works = parse_search(load("search_bibliographic"))

    assert [work.doi for work in works] == [
        "10.1038/nature14539",
        "10.1145/1553374.1553543",
        "10.1007/s11263-015-0813-1",
    ]
    assert [work.type for work in works] == [
        WorkType.ARTICLE,
        WorkType.PROCEEDINGS,
        WorkType.ARTICLE,
    ]


@pytest.mark.parametrize(
    "name",
    [
        "work_journal_article",
        "work_proceedings",
        "work_book_chapter",
        "work_retracted",
        "work_preprint",
        "work_consortium",
        "work_mathml",
    ],
)
def test_search_select_keeps_every_field_the_parser_reads(load: Loader, name: str) -> None:
    message = load(name)["message"]
    selected = {key: value for key, value in message.items() if key in FIELDS}

    assert parse_work(selected) == parse_work(message)


# --- parsing rules ----------------------------------------------------------------------------


def test_records_without_doi_or_title_are_skipped() -> None:
    assert parse_work(_item(title=[])) is None
    assert parse_work(_item(title=["  "])) is None
    assert parse_work({"title": ["A title"]}) is None
    assert parse_work(_item(DOI="not a doi")) is None


@pytest.mark.parametrize(
    ("update_type", "retracted"),
    [
        ("retraction", True),
        ("Retraction", True),
        ("withdrawal", True),
        ("removal", True),
        ("correction", False),
        ("erratum", False),
        ("expression_of_concern", False),
        ("partial_retraction", False),
    ],
)
def test_update_types_that_mean_retracted(update_type: str, retracted: bool) -> None:
    item = _item(**{"updated-by": [{"DOI": "10.5555/notice", "type": update_type}]})
    work = parse_work(item)

    assert work is not None
    assert work.is_retracted is retracted


def test_retracted_title_marker() -> None:
    marked = parse_work(_item(title=["RETRACTED: A title"]))
    notice = parse_work(
        _item(
            title=["RETRACTED: A title"],
            **{"update-to": [{"DOI": "10.5555/original", "type": "retraction"}]},
        )
    )
    lower_case = parse_work(_item(title=["Retracted: A title"]))

    assert marked is not None
    assert marked.is_retracted is True
    assert notice is not None
    assert notice.is_retracted is False
    assert lower_case is not None
    assert lower_case.is_retracted is False


@pytest.mark.parametrize(
    ("crossref_type", "expected"),
    [
        ("journal-article", WorkType.ARTICLE),
        ("proceedings-article", WorkType.PROCEEDINGS),
        ("posted-content", WorkType.PREPRINT),
        ("monograph", WorkType.BOOK),
        ("edited-book", WorkType.BOOK),
        ("book-part", WorkType.CHAPTER),
        ("dissertation", WorkType.THESIS),
        ("report", WorkType.REPORT),
        ("dataset", WorkType.DATASET),
        ("peer-review", WorkType.OTHER),
        ("journal-issue", WorkType.OTHER),
        ("a-type-added-later", WorkType.OTHER),
    ],
)
def test_type_table(crossref_type: str, expected: WorkType) -> None:
    work = parse_work(_item(type=crossref_type))

    assert work is not None
    assert work.type is expected


def test_years_skip_missing_date_parts() -> None:
    work = parse_work(
        _item(
            issued={"date-parts": [[None]]},
            **{
                "published-print": {"date-parts": [[2019, 3]]},
                "published-online": {"date-parts": [[2018, 12, 1]]},
                "created": {"date-parts": [[2017, 1, 1]]},
            },
        )
    )

    assert work is not None
    assert (work.year, work.years) == (2019, [2018, 2019])


def test_malformed_dates_are_ignored() -> None:
    work = parse_work(
        _item(
            issued={"date-parts": [["²"]]},
            published={"date-parts": [[9999]]},
            posted={"date-parts": []},
            **{"published-print": {"date-parts": [["2014"]]}, "published-online": "2013"},
        )
    )

    assert work is not None
    assert (work.year, work.years) == (2014, [2014])


def test_author_variants() -> None:
    work = parse_work(
        _item(
            author=[
                {"given": "Ludwig", "family": "van Beethoven", "sequence": "first"},
                {"name": "IPCC", "sequence": "additional"},
                {"given": "Ada Lovelace", "sequence": "additional"},
                {"family": "Plato", "sequence": "additional"},
                {"sequence": "additional"},
                "not an author",
            ]
        )
    )

    assert work is not None
    assert work.authors == [
        Author(family="van Beethoven", given="Ludwig"),
        Author(family="IPCC"),
        Author(family="Lovelace", given="Ada"),
        Author(family="Plato"),
    ]


def test_venue_fallbacks() -> None:
    short = parse_work(
        _item(**{"container-title": [], "short-container-title": ["Phys. Rev. Lett."]})
    )
    series_only = parse_work(_item(**{"container-title": ["Lecture Notes in Computer Science"]}))
    series_last = parse_work(
        _item(
            **{
                "container-title": [
                    "Computer Vision – ECCV 2016",
                    "Lecture Notes in Computer Science",
                ]
            }
        )
    )

    assert short is not None
    assert short.venue == "Phys. Rev. Lett."
    assert series_only is not None
    assert series_only.venue == "Lecture Notes in Computer Science"
    assert series_last is not None
    assert series_last.venue == "Computer Vision – ECCV 2016"


def test_isbns_are_normalised_and_deduplicated() -> None:
    work = parse_work(_item(ISBN=["0-306-40615-2", "9780306406157", "not an isbn"]))

    assert work is not None
    assert work.isbns == ["9780306406157"]


@pytest.mark.parametrize(
    "payload",
    [[], {"status": "ok"}, {"message": "not an object"}, None],
)
def test_lookup_with_unexpected_shape(payload: Any) -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_lookup(payload)


def test_search_with_unexpected_shape() -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_search({"message": {"items": None}})


_KEYS = st.sampled_from(
    [*FIELDS, "given", "family", "name", "date-parts", "id-type", "id", "is-preprint-of"]
) | st.text(max_size=6)
_LEAVES = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False)
    | st.text(max_size=12)
    | st.sampled_from(["retraction", "doi", "RETRACTED: X", "10.5555/abc", "978-0-306-40615-7"])
)
_JSON = st.recursive(
    _LEAVES,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_KEYS, inner, max_size=4),
    max_leaves=16,
)


@given(fields=st.dictionaries(_KEYS, _JSON, max_size=8), complete=st.booleans())
def test_odd_records_never_raise(fields: dict[str, Any], complete: bool) -> None:
    item = {**fields, "DOI": "10.5555/12345678", "title": ["A title"]} if complete else fields

    work = parse_work(item)

    if complete:
        assert work is not None
    else:
        assert work is None or work.doi is not None


# --- the client -------------------------------------------------------------------------------


async def test_by_doi_requests_the_quoted_doi(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(LOOKUP + "10.1016/s0140-6736%2897%2911096-0", load("work_retracted"))

    work = await CrossrefSource(fetcher, settings).by_doi("10.1016/S0140-6736(97)11096-0")

    assert work is not None
    assert work.doi == RETRACTED_DOI
    [call] = fetcher.calls
    assert call.bucket == "crossref.lookup"
    assert call.kind == "lookup"
    assert call.accept == (200, 404)
    assert call.params == {}


async def test_by_doi_accepts_resolver_links(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(LOOKUP + "10.1038/nature14539", load("work_journal_article"))

    work = await CrossrefSource(fetcher, settings).by_doi("https://doi.org/10.1038/NATURE14539")

    assert work is not None
    assert work.title == "Deep learning"


async def test_by_doi_not_found(settings: Settings, fixture_text: Callable[[str], str]) -> None:
    fetcher = FakeFetcher()
    url = LOOKUP + "10.1038/citevet-test-missing-0000"
    fetcher.add_text(url, fixture_text("sources/crossref/work_missing.txt"), status=404)

    assert (
        await CrossrefSource(fetcher, settings).by_doi("10.1038/citevet-test-missing-0000") is None
    )


async def test_by_doi_skips_values_that_are_not_dois(settings: Settings) -> None:
    fetcher = FakeFetcher()

    assert await CrossrefSource(fetcher, settings).by_doi("not a doi") is None
    assert fetcher.calls == []


async def test_contact_address_goes_to_the_polite_pool(settings: Settings, load: Loader) -> None:
    polite = settings.model_copy(update={"contact_email": "someone@example.org"})
    fetcher = FakeFetcher()
    fetcher.add_json(LOOKUP + "10.1038/nature14539", load("work_journal_article"))
    fetcher.add_json(SEARCH, load("search_bibliographic"))
    source = CrossrefSource(fetcher, polite)

    await source.by_doi("10.1038/nature14539")
    await source.search(SearchQuery(raw="Deep learning"))

    assert [call.params.get("mailto") for call in fetcher.calls] == ["someone@example.org"] * 2


async def test_search_sends_the_reference_string(settings: Settings, load: Loader) -> None:
    raw = "LeCun, Y., Bengio, Y. and Hinton, G. Deep learning. Nature 521, 436-444 (2015)"
    fetcher = FakeFetcher()
    fetcher.add_json(SEARCH, load("search_bibliographic"))

    works = await CrossrefSource(fetcher, settings).search(
        SearchQuery(raw=raw, title="Deep learning", authors=("LeCun",), year=2015), limit=3
    )

    assert [work.doi for work in works][:1] == ["10.1038/nature14539"]
    [call] = fetcher.calls
    assert call.bucket == "crossref.search"
    assert call.kind == "search"
    assert call.accept == (200, 404)
    assert call.params == {"query.bibliographic": raw, "rows": 3, "select": ",".join(FIELDS)}


async def test_search_respects_the_limit(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(SEARCH, load("search_bibliographic"))

    works = await CrossrefSource(fetcher, settings).search(
        SearchQuery(raw="Deep learning"), limit=1
    )

    assert len(works) == 1
    assert fetcher.calls[0].params["rows"] == 1


async def test_search_clips_long_reference_strings(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(SEARCH, load("search_bibliographic"))

    await CrossrefSource(fetcher, settings).search(SearchQuery(raw="convolution " * 200))

    sent = fetcher.calls[0].params["query.bibliographic"]
    assert len(sent) <= 1000
    assert sent.split(" ")[-1] == "convolution"


async def test_search_without_text_or_results(settings: Settings) -> None:
    fetcher = FakeFetcher()
    fetcher.add_text(SEARCH, "Resource not found.", status=404)
    source = CrossrefSource(fetcher, settings)

    assert await source.search(SearchQuery(raw="   ")) == []
    assert await source.search(SearchQuery(raw="Deep learning"), limit=0) == []
    assert fetcher.calls == []
    assert await source.search(SearchQuery(raw="Deep learning")) == []


@pytest.mark.parametrize(
    ("status", "error"),
    [(503, SourceError), (429, SourceError), (400, SourceError), (202, SourceUnavailable)],
)
async def test_fetcher_errors_propagate(
    settings: Settings, status: int, error: type[Exception]
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(LOOKUP + "10.1038/nature14539", {}, status=status)
    fetcher.add_json(SEARCH, {}, status=status)
    source = CrossrefSource(fetcher, settings)

    with pytest.raises(error):
        await source.by_doi("10.1038/nature14539")
    with pytest.raises(error):
        await source.search(SearchQuery(raw="Deep learning"))


async def test_bot_check_page_makes_crossref_unavailable(settings: Settings) -> None:
    fetcher = FakeFetcher()
    fetcher.add_text(
        SEARCH, "<!DOCTYPE html><html>Just a moment...</html>", content_type="text/html"
    )

    with pytest.raises(SourceUnavailable):
        await CrossrefSource(fetcher, settings).search(SearchQuery(raw="Deep learning"))
    assert fetcher.unavailable_reason("crossref") is not None


async def test_unexpected_body_is_a_source_error(settings: Settings) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(LOOKUP + "10.1038/nature14539", ["not", "a", "work"])

    with pytest.raises(SourceError, match="unexpected response shape"):
        await CrossrefSource(fetcher, settings).by_doi("10.1038/nature14539")


async def test_details_needs_no_second_request(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(SEARCH, load("search_bibliographic"))
    source = CrossrefSource(fetcher, settings)
    [work, *_] = await source.search(SearchQuery(raw="Deep learning"))

    assert await source.details(work) is work
    assert len(fetcher.calls) == 1


def test_capabilities() -> None:
    assert CrossrefSource.name == "crossref"
    assert CrossrefSource.core is True
    assert CrossrefSource.supports_doi is True
    assert CrossrefSource.supports_search is True


def test_article_number_stands_in_for_pages() -> None:
    item = {
        "DOI": "10.1103/PhysRevLett.116.061102",
        "title": ["Observation of Gravitational Waves from a Binary Black Hole Merger"],
        "article-number": "061102",
        "volume": "116",
        "issued": {"date-parts": [[2016]]},
        "type": "journal-article",
    }
    work = parse_work(item)
    assert work is not None
    assert work.pages == "061102"


# --- references printed without a title -------------------------------------------------------

AASI = "J. Aasi et al., Classical Quantum Gravity 32, 074001 (2015)."
UNTITLED = SearchQuery(
    raw=AASI,
    authors=("Aasi",),
    year=2015,
    venue="Classical Quantum Gravity",
    volume="32",
    first_page="074001",
)
ADVANCED_LIGO = _item(
    DOI="10.1088/0264-9381/32/7/074001",
    title=["Advanced LIGO"],
    author=[{"name": "The LIGO Scientific Collaboration"}, {"given": "J", "family": "Aasi"}],
    volume="32",
    page="074001",
    issued={"date-parts": [[2015, 3, 16]]},
    type="journal-article",
)
OTHER_PAPER = _item(
    DOI="10.1088/0264-9381/31/1/015001",
    title=["Another paper by the same author"],
    author=[{"given": "J", "family": "Aasi"}],
    volume="31",
    page="015001",
    issued={"date-parts": [[2014, 1, 7]]},
    type="journal-article",
)


def _results(*items: dict[str, Any]) -> dict[str, Any]:
    return {"status": "ok", "message-type": "work-list", "message": {"items": list(items)}}


def test_field_search_params() -> None:
    assert field_search_params(UNTITLED) == {
        "query.author": "Aasi",
        "query.container-title": "classical quantum gravity",
        "filter": "from-pub-date:2014,until-pub-date:2016",
        "rows": FIELD_SEARCH_ROWS,
        "select": ",".join(FIELDS),
    }
    assert FIELD_SEARCH_ROWS == 10


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"title": "Advanced LIGO"}, id="has-a-title"),
        pytest.param({"authors": ()}, id="no-author"),
        pytest.param({"year": None}, id="no-year"),
        pytest.param({"venue": None}, id="no-venue"),
    ],
)
def test_field_search_needs_an_author_a_year_a_venue_and_no_title(change: dict[str, Any]) -> None:
    assert field_search_params(UNTITLED.model_copy(update=change)) is None


async def test_a_reference_without_a_title_is_searched_by_field(settings: Settings) -> None:
    polite = settings.model_copy(update={"contact_email": "someone@example.org"})
    fetcher = FakeFetcher()
    fetcher.add_json(SEARCH, _results(OTHER_PAPER, ADVANCED_LIGO), params={"query.author": "Aasi"})

    works = await CrossrefSource(fetcher, polite).search(UNTITLED, limit=5)

    assert [work.doi for work in works] == [OTHER_PAPER["DOI"], ADVANCED_LIGO["DOI"].lower()]
    [call] = fetcher.calls
    assert (call.bucket, call.kind) == ("crossref.search", "search")
    assert call.params == {**field_search_params(UNTITLED), "mailto": "someone@example.org"}


async def test_the_reference_string_is_searched_when_the_field_search_finds_nothing(
    settings: Settings,
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(SEARCH, _results(), params={"query.author": "Aasi"})
    fetcher.add_json(SEARCH, _results(ADVANCED_LIGO), params={"query.bibliographic": AASI})

    works = await CrossrefSource(fetcher, settings).search(UNTITLED, limit=5)

    assert [work.title for work in works] == ["Advanced LIGO"]
    field, bibliographic = fetcher.calls
    assert field.params["query.author"] == "Aasi"
    assert bibliographic.params == {
        "query.bibliographic": AASI,
        "rows": 5,
        "select": ",".join(FIELDS),
    }


async def test_the_reference_string_is_searched_when_no_field_hit_has_the_cited_numbers(
    settings: Settings,
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(SEARCH, _results(OTHER_PAPER), params={"query.author": "Aasi"})
    fetcher.add_json(SEARCH, _results(ADVANCED_LIGO), params={"query.bibliographic": AASI})

    works = await CrossrefSource(fetcher, settings).search(UNTITLED, limit=5)

    # The string search's records first, then the field search's.
    assert [work.title for work in works] == ["Advanced LIGO", "Another paper by the same author"]
    assert len(fetcher.calls) == 2


async def test_without_cited_numbers_any_field_hit_stands(settings: Settings) -> None:
    chapter = SearchQuery(
        raw="R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and T. Piran "
        "(North-Holland, Amsterdam, 1983), p. 321.",
        authors=("Drever",),
        year=1983,
        venue="Gravitational Radiation",
        first_page="321",
    )
    fetcher = FakeFetcher()
    fetcher.add_json(SEARCH, _results(OTHER_PAPER), params={"query.author": "Drever"})

    works = await CrossrefSource(fetcher, settings).search(chapter)

    assert len(works) == 1
    [call] = fetcher.calls
    assert call.params["query.container-title"] == "gravitational radiation"
    assert call.params["filter"] == "from-pub-date:1982,until-pub-date:1984"


@pytest.mark.parametrize(
    ("venue", "words"),
    [
        ("Phys. Rev. D", "physics physical review reviews d"),
        ("Astrophys. J. Lett.", "astrophysics astrophysical journal letters"),
        ("Mon. Not. R. Astron. Soc.", "monthly notices royal astronomy astronomical society"),
        ("Classical Quantum Gravity", "classical quantum gravity"),
        ("Nature (London)", "nature london"),
        ("J. Phys.: Condens. Matter", "journal physics physical condensed matter"),
    ],
)
def test_container_queries_spell_out_journal_abbreviations(venue: str, words: str) -> None:
    # Crossref matches whole words: "Phys. Rev. D" finds nothing under "Physical Review D".
    assert container_query(venue) == words
