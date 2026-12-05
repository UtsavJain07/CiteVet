from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from fakes import FakeFetcher
from hypothesis import example, given
from hypothesis import strategies as st

from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.models import Author, WorkType
from citevet.sources.datacite import DataCiteSource, parse_lookup, parse_work

DOIS = "https://api.datacite.org/dois/"

Loader = Callable[[str], Any]


@pytest.fixture
def load(fixture_text: Callable[[str], str]) -> Loader:
    def read(name: str) -> Any:
        return json.loads(fixture_text(f"sources/datacite/{name}.json"))

    return read


def _resource(**attributes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"doi": "10.5281/zenodo.1234567", "titles": [{"title": "A title"}]}
    return {"id": base["doi"], "type": "dois", "attributes": {**base, **attributes}}


# --- parsing recorded responses ---------------------------------------------------------------


def test_arxiv_record(load: Loader) -> None:
    work = parse_lookup(load("arxiv_new_style"))

    assert work is not None
    assert work.source == "datacite"
    assert work.id == work.doi == "10.48550/arxiv.1706.03762"
    assert work.url == "https://doi.org/10.48550/arxiv.1706.03762"
    assert work.title == "Attention Is All You Need"
    assert work.arxiv_id == "1706.03762"
    assert work.type is WorkType.PREPRINT
    assert (work.venue, work.publisher) == ("arXiv", "arXiv")
    assert len(work.authors) == 8
    assert work.authors[0] == Author(family="Vaswani", given="Ashish")
    assert work.published_doi is None


def test_arxiv_years_come_from_submissions_not_metadata_updates(load: Loader) -> None:
    work = parse_lookup(load("arxiv_new_style"))

    assert work is not None
    # v1 was submitted in 2017 and v6/v7 in 2023; "Updated" dates are not counted.
    assert (work.year, work.years) == (2017, [2017, 2023])


def test_arxiv_records_the_journal_doi_as_a_version(load: Loader) -> None:
    """arXiv lists the journal DOI an author supplied as an ``IsVersionOf`` related identifier.

    Recorded live: hep-th/9711200 points to 10.1023/a:1026654312961 (Int. J. Theor. Phys.) and
    1602.03837 to Physical Review Letters; 1706.03762, which has no journal version, lists none.
    """
    old_style = parse_lookup(load("arxiv_old_style"))
    letter = parse_lookup(load("arxiv_with_journal_doi"))

    assert old_style is not None
    assert old_style.arxiv_id == "hep-th/9711200"
    assert old_style.published_doi == "10.1023/a:1026654312961"
    assert old_style.years == [1997, 1998]
    assert letter is not None
    assert letter.published_doi == "10.1103/physrevlett.116.061102"


def test_older_arxiv_records_declared_as_text_are_still_preprints(load: Loader) -> None:
    payload = load("arxiv_old_style")

    assert payload["data"]["attributes"]["types"]["resourceTypeGeneral"] == "Text"
    work = parse_lookup(payload)
    assert work is not None
    assert work.type is WorkType.PREPRINT


def test_organisational_creators(load: Loader) -> None:
    work = parse_lookup(load("arxiv_with_journal_doi"))

    assert work is not None
    assert work.authors == [
        Author(family="The LIGO Scientific Collaboration"),
        Author(family="The Virgo Collaboration"),
    ]


def test_zenodo_software(load: Loader) -> None:
    work = parse_lookup(load("zenodo_software"))

    assert work is not None
    assert work.type is WorkType.SOFTWARE
    assert work.title == "pandas-dev/pandas: Pandas"
    assert work.authors == [Author(family="The pandas development team")]
    assert work.publisher == "Zenodo"
    # A concept DOI carries the year of its latest release.
    assert (work.year, work.years) == (2026, [2026])
    assert work.arxiv_id is None
    assert work.published_doi is None


# --- parsing rules ----------------------------------------------------------------------------


def test_title_and_subtitle() -> None:
    work = parse_work(
        _resource(
            titles=[
                {"title": "Titre", "titleType": "TranslatedTitle", "lang": "fr"},
                {"title": "Main <i>title</i>"},
                {"title": "A subtitle", "titleType": "Subtitle"},
            ]
        )
    )

    assert work is not None
    assert (work.title, work.subtitle) == ("Main title", "A subtitle")
    assert work.full_title == "Main title: A subtitle"


def test_alternative_title_is_used_when_no_plain_title_exists() -> None:
    work = parse_work(_resource(titles=[{"title": "Only title", "titleType": "AlternativeTitle"}]))

    assert work is not None
    assert work.title == "Only title"


def test_records_without_title_or_doi_are_skipped() -> None:
    assert parse_work(_resource(titles=[])) is None
    assert parse_work(_resource(titles=[{"title": "Sub", "titleType": "Subtitle"}])) is None
    assert parse_work({"id": "x", "attributes": {"titles": [{"title": "A title"}]}}) is None
    assert parse_work({"id": "10.5281/zenodo.1"}) is None


def test_creator_name_forms() -> None:
    work = parse_work(
        _resource(
            creators=[
                {"name": "Curie, Marie", "nameType": "Personal"},
                {"name": "Ada Lovelace"},
                {"name": "European Space Agency", "nameType": "Organizational"},
                {"name": "", "nameType": "Personal"},
                {"familyName": "Noether", "givenName": "Emmy", "name": "Noether, Emmy"},
            ]
        )
    )

    assert work is not None
    assert work.authors == [
        Author(family="Curie", given="Marie"),
        Author(family="Lovelace", given="Ada"),
        Author(family="European Space Agency"),
        Author(family="Noether", given="Emmy"),
    ]


def test_publisher_container_and_pages() -> None:
    work = parse_work(
        _resource(
            publisher={"name": "Copernicus GmbH"},
            container={
                "type": "Journal",
                "title": "Earth System Science Data",
                "volume": "12",
                "issue": 4,
                "firstPage": "3269",
                "lastPage": "3340",
            },
        )
    )

    assert work is not None
    assert work.publisher == "Copernicus GmbH"
    assert work.venue == "Earth System Science Data"
    assert (work.volume, work.issue, work.pages) == ("12", "4", "3269-3340")


def test_dates_and_years() -> None:
    work = parse_work(
        _resource(
            publicationYear="2021",
            dates=[
                {"date": "2019-05-01/2020-04-30", "dateType": "Created"},
                {"date": "2021-02-03", "dateType": "Issued"},
                {"date": "2024-01-01", "dateType": "Updated"},
                {"date": "2018", "dateType": "Collected"},
                {"date": "unknown", "dateType": "Available"},
            ],
        )
    )

    assert work is not None
    assert (work.year, work.years) == (2021, [2019, 2021])


def test_year_falls_back_to_the_issued_date() -> None:
    work = parse_work(_resource(dates=[{"date": "2016-03", "dateType": "Issued"}]))

    assert work is not None
    assert (work.year, work.years) == (2016, [2016])


@pytest.mark.parametrize(
    ("general", "expected"),
    [
        ("Preprint", WorkType.PREPRINT),
        ("JournalArticle", WorkType.ARTICLE),
        ("ConferencePaper", WorkType.PROCEEDINGS),
        ("Book", WorkType.BOOK),
        ("BookChapter", WorkType.CHAPTER),
        ("Dissertation", WorkType.THESIS),
        ("Report", WorkType.REPORT),
        ("Dataset", WorkType.DATASET),
        ("Software", WorkType.SOFTWARE),
        ("Text", WorkType.OTHER),
        ("Image", WorkType.OTHER),
        ("SomethingNew", WorkType.OTHER),
    ],
)
def test_type_table(general: str, expected: WorkType) -> None:
    work = parse_work(_resource(types={"resourceTypeGeneral": general}))

    assert work is not None
    assert work.type is expected


def test_version_links_outside_arxiv_are_not_published_versions() -> None:
    work = parse_work(
        _resource(
            relatedIdentifiers=[
                {
                    "relationType": "IsVersionOf",
                    "relatedIdentifier": "10.5281/zenodo.1234566",
                    "relatedIdentifierType": "DOI",
                }
            ]
        )
    )

    assert work is not None
    assert work.published_doi is None


def test_arxiv_ids_and_isbns_from_alternate_identifiers() -> None:
    work = parse_work(
        _resource(
            identifiers=[
                {"identifier": "arXiv:2101.00001v2", "identifierType": "arXiv"},
                {"identifier": "978-0-306-40615-7", "identifierType": "ISBN"},
                {"identifier": "not an isbn", "identifierType": "ISBN"},
            ]
        )
    )

    assert work is not None
    assert work.arxiv_id == "2101.00001"
    assert work.isbns == ["9780306406157"]


@pytest.mark.parametrize("payload", [[], {"data": []}, {"errors": []}, None])
def test_lookup_with_unexpected_shape(payload: Any) -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_lookup(payload)


_KEYS = st.sampled_from(
    [
        "doi",
        "titles",
        "title",
        "titleType",
        "creators",
        "name",
        "nameType",
        "givenName",
        "familyName",
        "publisher",
        "container",
        "volume",
        "firstPage",
        "lastPage",
        "publicationYear",
        "dates",
        "date",
        "dateType",
        "types",
        "resourceTypeGeneral",
        "relatedIdentifiers",
        "relatedIdentifier",
        "relatedIdentifierType",
        "relationType",
        "identifiers",
        "identifier",
        "identifierType",
    ]
) | st.text(max_size=6)
_LEAVES = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False)
    | st.text(max_size=12)
    | st.sampled_from(
        ["Issued", "Subtitle", "Organizational", "IsVersionOf", "DOI", "arXiv", "ISBN", "2017-06"]
    )
)
_JSON = st.recursive(
    _LEAVES,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_KEYS, inner, max_size=4),
    max_leaves=16,
)


@given(
    attributes=st.dictionaries(_KEYS, _JSON, max_size=8),
    doi=st.sampled_from(["10.5281/zenodo.1234567", "10.48550/arXiv.1706.03762"]),
)
@example(attributes={"dates": [{"dateType": []}]}, doi="10.5281/zenodo.1234567")
@example(
    attributes={"relatedIdentifiers": [{"relatedIdentifierType": "DOI", "relationType": [1]}]},
    doi="10.48550/arXiv.1706.03762",
)
def test_odd_records_never_raise(attributes: dict[str, Any], doi: str) -> None:
    resource = {"id": doi, "attributes": {**attributes, "doi": doi, "titles": [{"title": "T"}]}}

    work = parse_work(resource)

    assert work is not None
    assert work.doi == doi.lower()


# --- the client -------------------------------------------------------------------------------


async def test_by_doi_keeps_the_slashes_of_old_arxiv_ids(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(DOIS + "10.48550/arxiv.hep-th/9711200", load("arxiv_old_style"))

    work = await DataCiteSource(fetcher, settings).by_doi("10.48550/arXiv.hep-th/9711200")

    assert work is not None
    assert work.arxiv_id == "hep-th/9711200"
    [call] = fetcher.calls
    assert call.bucket == "datacite"
    assert call.kind == "lookup"
    assert call.accept == (200, 404)
    assert call.params == {}


async def test_by_doi_quotes_special_characters(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(DOIS + "10.5281/zenodo.1234567%3Bv%3D2", {"data": _resource()})

    work = await DataCiteSource(fetcher, settings).by_doi("10.5281/zenodo.1234567;v=2")

    assert work is not None


async def test_by_doi_not_found(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(DOIS + "10.5281/citevet-test-missing-0000", load("missing"), status=404)
    source = DataCiteSource(fetcher, settings)

    assert await source.by_doi("10.5281/citevet-test-missing-0000") is None
    assert await source.by_doi("not a doi") is None
    assert len(fetcher.calls) == 1


@pytest.mark.parametrize(
    ("status", "error"), [(500, SourceError), (403, SourceUnavailable), (202, SourceUnavailable)]
)
async def test_fetcher_errors_propagate(
    settings: Settings, status: int, error: type[Exception]
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(DOIS + "10.5281/zenodo.1234567", {}, status=status)

    with pytest.raises(error):
        await DataCiteSource(fetcher, settings).by_doi("10.5281/zenodo.1234567")


async def test_unexpected_body_is_a_source_error(settings: Settings) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(DOIS + "10.5281/zenodo.1234567", {"data": None})

    with pytest.raises(SourceError, match="unexpected response shape"):
        await DataCiteSource(fetcher, settings).by_doi("10.5281/zenodo.1234567")


def test_capabilities() -> None:
    assert DataCiteSource.name == "datacite"
    assert DataCiteSource.core is False
    assert DataCiteSource.supports_doi is True
    assert DataCiteSource.supports_search is False
