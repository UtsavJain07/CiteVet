"""DBLP client: JSON parsing, request building and the bot-check page.

``bot_check.html`` is DBLP's answer to a scripted search in December 2026 (HTTP 202), with the
stylesheet and footer removed and the echoed client address replaced by a documentation
address. DBLP served no JSON to scripted clients at that time, so the search fixtures follow its
documented JSON layout.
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
from citevet.sources.dblp import SEARCH_URL, DblpSource, parse_search, parse_work, work_type

RESNET = "Deep Residual Learning for Image Recognition"
Loader = Callable[[str], Any]


@pytest.fixture
def load(fixture_text: Callable[[str], str]) -> Loader:
    def read(name: str) -> Any:
        return json.loads(fixture_text(f"sources/dblp/{name}"))

    return read


def info(**fields: Any) -> dict[str, Any]:
    """A hit's ``info`` object with a key and title, plus ``fields``."""
    return {"key": "conf/test/Doe24", "title": "A Title.", **fields}


# --- parsing ------------------------------------------------------------------------------


def test_conference_paper_and_its_corr_version(load: Loader) -> None:
    cvpr, corr = parse_search(load("search_resnet.json"))

    assert cvpr.source == "dblp"
    assert cvpr.id == "conf/cvpr/HeZRS16"
    assert cvpr.title == RESNET
    assert cvpr.authors == [
        Author(family="He", given="Kaiming"),
        Author(family="Zhang", given="Xiangyu"),
        Author(family="Ren", given="Shaoqing"),
        Author(family="Sun", given="Jian"),
    ]
    assert (cvpr.year, cvpr.years) == (2016, [2016])
    assert (cvpr.venue, cvpr.pages, cvpr.volume) == ("CVPR", "770-778", None)
    assert cvpr.doi == "10.1109/cvpr.2016.90"
    assert cvpr.url == "https://doi.org/10.1109/CVPR.2016.90"
    assert cvpr.arxiv_id is None
    assert cvpr.type is WorkType.PROCEEDINGS

    assert corr.id == "journals/corr/HeZRS15"
    assert corr.type is WorkType.PREPRINT
    assert corr.arxiv_id == "1512.03385"
    assert corr.venue == "CoRR"
    assert corr.volume is None, "abs/1512.03385 is the arXiv identifier, not a volume"
    assert corr.url == "http://arxiv.org/abs/1512.03385"
    assert corr.year == 2015


def test_single_author_object(load: Loader) -> None:
    (work,) = parse_search(load("search_lamport.json"))

    assert work.authors == [Author(family="Lamport", given="Leslie")]
    assert work.title == "Time, Clocks, and the Ordering of Events in a Distributed System"
    assert (work.venue, work.volume, work.issue, work.pages) == (
        "Commun. ACM",
        "21",
        "7",
        "558-565",
    )
    assert work.doi == "10.1145/359545.359563"
    assert work.type is WorkType.ARTICLE


def test_no_hits() -> None:
    payload = {
        "result": {
            "query": "zzzz*",
            "status": {"@code": "200", "text": "OK"},
            "hits": {"@total": "0", "@computed": "0", "@sent": "0", "@first": "0"},
        }
    }

    assert parse_search(payload) == []


def test_a_single_hit_object(load: Loader) -> None:
    payload = load("search_lamport.json")
    payload["result"]["hits"]["hit"] = payload["result"]["hits"]["hit"][0]

    assert [work.id for work in parse_search(payload)] == ["journals/cacm/Lamport78"]


def test_a_failed_search_status_raises() -> None:
    payload = {"result": {"status": {"@code": "500", "text": "Error"}, "hits": {"@total": "0"}}}

    with pytest.raises(SourceError, match="status 500"):
        parse_search(payload)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"result": None},
        {"result": {"hits": None}},
        {"result": {"hits": {"hit": "text"}}},
        {"result": {"hits": {"hit": [{"no": "info"}]}}},
    ],
)
def test_unexpected_shape(payload: Any) -> None:
    with pytest.raises(SourceError, match="unexpected response shape"):
        parse_search(payload)


@pytest.mark.parametrize(
    ("type_name", "key", "expected"),
    [
        ("Journal Articles", "journals/nature/LeCunBH15", WorkType.ARTICLE),
        ("Conference and Workshop Papers", "conf/nips/VaswaniSPUJGKP17", WorkType.PROCEEDINGS),
        ("Books and Theses", "books/daglib/0040158", WorkType.BOOK),
        ("Books and Theses", "phd/us/Smith20", WorkType.THESIS),
        ("Parts in Books or Collections", "reference/ml/Doe17", WorkType.CHAPTER),
        ("Editorship", "conf/cvpr/2016", WorkType.BOOK),
        ("Reference Works", "reference/db/Doe18", WorkType.CHAPTER),
        ("Data and Artifacts", "data/10/Doe22", WorkType.DATASET),
        ("Informal and Other Publications", "journals/iacr/Doe21", WorkType.OTHER),
        ("A Type Added Later", "misc/x/Doe25", WorkType.OTHER),
        (None, "misc/x/Doe25", WorkType.OTHER),
    ],
)
def test_work_type(type_name: str | None, key: str, expected: WorkType) -> None:
    assert work_type(type_name, key) is expected


def test_corr_record_identified_by_its_arxiv_doi() -> None:
    work = parse_work(
        info(
            key="journals/corr/abs-2101-00001",
            venue="CoRR",
            doi="10.48550/ARXIV.2101.00001",
            ee="https://doi.org/10.48550/arXiv.2101.00001",
            type="Informal and Other Publications",
        )
    )

    assert work is not None
    assert work.arxiv_id == "2101.00001"
    assert work.doi == "10.48550/arxiv.2101.00001"
    assert work.type is WorkType.PREPRINT


def test_preprint_servers_other_than_corr() -> None:
    work = parse_work(
        info(venue="IACR Cryptol. ePrint Arch.", type="Informal and Other Publications")
    )

    assert work is not None
    assert work.type is WorkType.PREPRINT
    assert work.arxiv_id is None


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("A Title.", "A Title"),
        ("Is Attention All You Need?", "Is Attention All You Need?"),
        ("And So On...", "And So On..."),
        ("Tag <i>soup</i> &amp; entities.", "Tag soup & entities"),
    ],
)
def test_title_loses_only_the_closing_period(title: str, expected: str) -> None:
    work = parse_work(info(title=title))

    assert work is not None
    assert work.title == expected


def test_link_and_venue_lists_and_missing_link() -> None:
    linked = parse_work(
        info(ee=["https://doi.org/10.1/a", "https://example.org/a"], venue=["CoRR"])
    )
    unlinked = parse_work(info(url="https://dblp.org/rec/conf/test/Doe24"))

    assert linked is not None
    assert (linked.url, linked.venue) == ("https://doi.org/10.1/a", "CoRR")
    assert unlinked is not None
    assert unlinked.url == "https://dblp.org/rec/conf/test/Doe24"


def test_records_without_key_or_title_are_skipped() -> None:
    assert parse_work({"title": "No key."}) is None
    assert parse_work({"key": "conf/test/Doe24"}) is None


# --- requests -----------------------------------------------------------------------------


async def test_search(settings: Settings, load: Loader) -> None:
    http = FakeFetcher()
    http.add_json(SEARCH_URL, load("search_resnet.json"))
    source = DblpSource(http, settings)

    works = await source.search(SearchQuery(raw="He et al. 2016", title=RESNET), limit=3)

    assert [work.id for work in works] == ["conf/cvpr/HeZRS16", "journals/corr/HeZRS15"]
    (call,) = http.calls
    assert call.bucket == "dblp"
    assert call.kind == "search"
    assert call.params == {"q": RESNET, "format": "json", "h": 3}
    assert call.accept == (200,)
    assert call.expect == "json"


async def test_search_with_nothing_to_send(settings: Settings) -> None:
    http = FakeFetcher()
    source = DblpSource(http, settings)

    assert await source.search(SearchQuery(raw=" ")) == []
    assert await source.search(SearchQuery(raw="x", title=RESNET), limit=0) == []
    assert http.calls == []


async def test_bot_check_page_makes_dblp_unavailable(
    settings: Settings, fixture_text: Callable[[str], str]
) -> None:
    http = FakeFetcher()
    http.add_text(
        SEARCH_URL,
        fixture_text("sources/dblp/bot_check.html"),
        status=202,
        content_type="text/html; charset=utf-8",
    )
    source = DblpSource(http, settings)

    with pytest.raises(SourceUnavailable):
        await source.search(SearchQuery(raw="x", title=RESNET))
    assert http.unavailable_reason("dblp") is not None
    with pytest.raises(SourceUnavailable):
        await source.search(SearchQuery(raw="x", title="Another title"))


async def test_bot_check_page_with_status_200_is_also_unavailable(
    settings: Settings, fixture_text: Callable[[str], str]
) -> None:
    http = FakeFetcher()
    http.add_text(
        SEARCH_URL,
        fixture_text("sources/dblp/bot_check.html"),
        content_type="text/html; charset=utf-8",
    )
    source = DblpSource(http, settings)

    with pytest.raises(SourceUnavailable):
        await source.search(SearchQuery(raw="x", title=RESNET))


async def test_a_404_is_an_error_not_an_empty_result(settings: Settings) -> None:
    http = FakeFetcher()
    http.add_json(SEARCH_URL, {}, status=404)
    source = DblpSource(http, settings)

    with pytest.raises(SourceError, match="404"):
        await source.search(SearchQuery(raw="x", title=RESNET))


async def test_fetcher_errors_propagate(settings: Settings) -> None:
    http = FakeFetcher()
    http.add(SEARCH_URL, SourceError("dblp", "HTTP 429 after retries"))
    source = DblpSource(http, settings)

    with pytest.raises(SourceError, match="429"):
        await source.search(SearchQuery(raw="x", title=RESNET))
