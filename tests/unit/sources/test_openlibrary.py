"""Open Library client: Books API and search parsing, and request building.

The fixtures are responses recorded in December 2026, trimmed to the fields the parser reads.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from fakes import FakeFetcher

from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.models import Author, WorkType
from citevet.sources.base import SearchQuery
from citevet.sources.openlibrary import (
    BOOKS_URL,
    SEARCH_FIELDS,
    SEARCH_URL,
    OpenLibrarySource,
    book_authors,
    main_title,
    parse_edition,
    parse_search,
    parse_work,
)

Loader = Callable[[str], Any]


@pytest.fixture
def load(fixture_text: Callable[[str], str]) -> Loader:
    def read(name: str) -> Any:
        return json.loads(fixture_text(f"sources/openlibrary/{name}"))

    return read


# --- parsing ------------------------------------------------------------------------------


def test_edition_from_the_books_api(load: Loader) -> None:
    work = parse_edition(load("books_isbn_deep_learning.json")["ISBN:9780262035613"])

    assert work is not None
    assert work.source == "openlibrary"
    assert work.id == "OL26455783M"
    assert work.url == "https://openlibrary.org/books/OL26455783M"
    assert work.title == "Deep Learning"
    assert work.subtitle is None
    assert [author.family for author in work.authors] == [
        "Goodfellow",
        "Bengio",
        "Courville",
        "Bach",
    ]
    assert (work.year, work.years) == (2017, [2017])
    assert work.publisher == "MIT Press"
    assert work.isbns == ["9780262035613"]
    assert work.type is WorkType.BOOK


def test_search_keeps_every_edition_year(load: Loader) -> None:
    works = parse_search(load("search_kuhn.json"))

    assert len(works) == 3
    kuhn = works[0]
    assert kuhn.id == "OL3259254W"
    assert kuhn.url == "https://openlibrary.org/works/OL3259254W"
    assert kuhn.title == "The Structure of Scientific Revolutions"
    assert kuhn.authors[0] == Author(family="Kuhn", given="Thomas S.")
    # Open Library's first_publish_year comes from a mistaken record; 1962 is among the years.
    assert kuhn.year == 1955
    assert 1962 in kuhn.years
    assert kuhn.years == sorted(set(kuhn.years))
    assert kuhn.type is WorkType.BOOK


def test_search_keeps_the_first_ten_valid_isbns(load: Loader) -> None:
    kuhn = parse_search(load("search_kuhn.json"))[0]

    assert len(kuhn.isbns) == 10
    assert len(set(kuhn.isbns)) == 10
    assert all(len(isbn) == 13 and isbn.isdigit() for isbn in kuhn.isbns)
    assert kuhn.isbns[:2] == ["9789735020309", "9783518276259"]


def test_search_sorts_unordered_edition_years_and_reads_subtitles(load: Loader) -> None:
    geb = parse_search(load("search_geb.json"))[0]

    assert geb.title == "Gödel, Escher, Bach"
    assert geb.subtitle == "an Eternal Golden Braid"
    assert geb.full_title == "Gödel, Escher, Bach: an Eternal Golden Braid"
    assert geb.year == 1979
    assert geb.years[:3] == [1979, 1980, 1985]
    assert geb.years == sorted(geb.years)


def test_authors_packed_into_one_catalogue_string_are_split(load: Loader) -> None:
    translation = parse_search(load("search_goodfellow.json"))[1]

    assert translation.authors == [
        Author(family="Goodfellow", given="Ian"),
        Author(family="Bengio", given="Yoshua"),
        Author(family="Courville", given="Aaron"),
    ]


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["Thomas S. Kuhn"], [Author(family="Kuhn", given="Thomas S.")]),
        (["Kuhn, Thomas S., 1922-1996"], [Author(family="Kuhn", given="Thomas S.")]),
        (
            ["Doe, Jane; Roe, Richard"],
            [Author(family="Doe", given="Jane"), Author(family="Roe", given="Richard")],
        ),
        (
            ["Goodfellow, Ian, Bengio, Yoshua"],
            [Author(family="Goodfellow", given="Ian"), Author(family="Bengio", given="Yoshua")],
        ),
        (["Plato", " "], [Author(family="Plato")]),
    ],
)
def test_book_authors(names: list[str], expected: list[Author]) -> None:
    assert book_authors(names) == expected


@pytest.mark.parametrize(
    ("publish_date", "year"),
    [("3 January 2017", 2017), ("c1995.", 1995), ("[1962]", 1962), ("n.d.", None), (None, None)],
)
def test_publish_date_year(publish_date: str | None, year: int | None) -> None:
    work = parse_edition({"key": "/books/OL1M", "title": "A Book", "publish_date": publish_date})

    assert work is not None
    assert work.year == year


def test_records_without_title_or_key_are_skipped() -> None:
    assert parse_edition({"key": "/books/OL1M"}) is None
    assert parse_edition({"title": "No identifiers at all"}) is None
    assert parse_work({"key": "/works/OL1W"}) is None
    assert parse_work({"title": "No key"}) is None


def test_edition_without_key_falls_back_to_its_isbn() -> None:
    work = parse_edition({"title": "A Book", "identifiers": {"isbn_10": ["0262035618"]}})

    assert work is not None
    assert work.id == "9780262035613"


@pytest.mark.parametrize("payload", [[], "text", {"docs": None}, {"docs": ["not an object"]}])
def test_unexpected_search_shape(payload: Any) -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_search(payload)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Gödel, Escher, Bach: An Eternal Golden Braid", "Gödel, Escher, Bach"),
        ("The Structure of Scientific Revolutions", "The Structure of Scientific Revolutions"),
        ("R: A Language for Data Analysis", "R: A Language for Data Analysis"),
    ],
)
def test_main_title(title: str, expected: str) -> None:
    assert main_title(title) == expected


# --- requests -----------------------------------------------------------------------------


async def test_by_isbn(settings: Settings, load: Loader) -> None:
    http = FakeFetcher()
    http.add_json(BOOKS_URL, load("books_isbn_deep_learning.json"))
    source = OpenLibrarySource(http, settings)

    work = await source.by_isbn("0-262-03561-8")

    assert work is not None
    assert work.id == "OL26455783M"
    (call,) = http.calls
    assert call.bucket == "openlibrary"
    assert call.params == {"bibkeys": "ISBN:9780262035613", "format": "json", "jscmd": "data"}
    assert call.accept == (200,)
    # An unknown ISBN is a 200 with an empty object, so the answer is cached like a search.
    assert call.kind == "search"


async def test_unknown_isbn_is_none(settings: Settings) -> None:
    http = FakeFetcher()
    http.add_json(BOOKS_URL, {})
    source = OpenLibrarySource(http, settings)

    assert await source.by_isbn("9798999999993") is None


async def test_invalid_isbn_sends_nothing(settings: Settings) -> None:
    http = FakeFetcher()
    source = OpenLibrarySource(http, settings)

    assert await source.by_isbn("978-0-262-03561-4") is None
    assert http.calls == []


async def test_search_by_main_title_and_first_author(settings: Settings, load: Loader) -> None:
    http = FakeFetcher()
    http.add_json(SEARCH_URL, load("search_geb.json"))
    source = OpenLibrarySource(http, settings)
    query = SearchQuery(
        raw="Hofstadter. Gödel, Escher, Bach. 1979",
        title="Gödel, Escher, Bach: An Eternal Golden Braid",
        authors=("Hofstadter", "Someone"),
    )

    works = await source.search(query, limit=2)

    assert [work.id for work in works] == ["OL716850W", "OL34998078W"]
    (call,) = http.calls
    assert call.bucket == "openlibrary"
    assert call.kind == "search"
    assert call.params == {
        "title": "Gödel, Escher, Bach",
        "author": "Hofstadter",
        "limit": 2,
        "fields": SEARCH_FIELDS,
    }
    assert call.accept == (200,)


async def test_search_without_a_title_sends_the_raw_reference(
    settings: Settings, load: Loader
) -> None:
    http = FakeFetcher()
    http.add_json(SEARCH_URL, load("search_kuhn.json"))
    source = OpenLibrarySource(http, settings)

    await source.search(SearchQuery(raw="Kuhn  The Structure of Scientific Revolutions 1962"))

    params = http.calls[0].params
    assert params["q"] == "Kuhn The Structure of Scientific Revolutions 1962"
    assert "title" not in params
    assert "author" not in params


async def test_search_with_nothing_to_send(settings: Settings) -> None:
    http = FakeFetcher()
    source = OpenLibrarySource(http, settings)

    assert await source.search(SearchQuery(raw="  ")) == []
    assert await source.search(SearchQuery(raw="x", title="Deep Learning"), limit=0) == []
    assert http.calls == []


async def test_a_404_is_an_error_not_a_missing_book(settings: Settings) -> None:
    http = FakeFetcher()
    http.add_json(BOOKS_URL, {"error": "notfound"}, status=404)
    source = OpenLibrarySource(http, settings)

    with pytest.raises(SourceError, match="404"):
        await source.by_isbn("9780262035613")


async def test_fetcher_errors_propagate(settings: Settings) -> None:
    http = FakeFetcher()
    http.add(SEARCH_URL, SourceError("openlibrary", "timed out"))
    http.add_text(BOOKS_URL, "<html><body>Maintenance</body></html>", content_type="text/html")
    source = OpenLibrarySource(http, settings)

    with pytest.raises(SourceError, match="timed out"):
        await source.search(SearchQuery(raw="x", title="Deep Learning"))
    with pytest.raises(SourceUnavailable):
        await source.by_isbn("9780262035613")
