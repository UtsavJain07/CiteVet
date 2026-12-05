"""Live checks of the Semantic Scholar, arXiv, Open Library and DBLP clients.

Run with ``CITEVET_LIVE=1``. Together the tests send seven to eleven requests, spaced by the HTTP
layer's per-source rate limits; each test uses one client so that spacing holds within a source.
Semantic Scholar's shared pool and arXiv both throttle even polite clients at busy times; a test
is skipped, not failed, when that happens.
"""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator

import pytest

from citevet.config import Settings, source_policies
from citevet.errors import SourceError, SourceUnavailable
from citevet.models import WorkType
from citevet.net.http import HttpClient
from citevet.sources.arxiv import ArxivSource
from citevet.sources.base import SearchQuery
from citevet.sources.dblp import DblpSource
from citevet.sources.openlibrary import OpenLibrarySource
from citevet.sources.semanticscholar import SemanticScholarSource

pytestmark = pytest.mark.live

THROTTLED = ("HTTP 429", "HTTP 503")


def throttled(exc: SourceError) -> bool:
    return any(marker in str(exc) for marker in THROTTLED)


@pytest.fixture
async def http(settings: Settings) -> AsyncIterator[HttpClient]:
    policies = source_policies(settings)
    # One retry is enough to tell a throttled source from a passing hiccup.
    for name in ("semanticscholar", "arxiv"):
        policies[name] = dataclasses.replace(policies[name], max_retries=1)
    async with HttpClient(settings, policies=policies) as client:
        yield client


async def test_semantic_scholar_match_and_doi_lookup(http: HttpClient, settings: Settings) -> None:
    source = SemanticScholarSource(http, settings)
    title = "Construction of the Literature Graph in Semantic Scholar"

    try:
        works = await source.search(
            SearchQuery(raw=f"Ammar et al. {title}. NAACL 2018", title=title)
        )
        by_doi = await source.by_doi("10.18653/v1/n18-3011")
    except SourceError as exc:
        if not throttled(exc):
            raise
        pytest.skip(f"Semantic Scholar is throttling this client: {exc}")

    assert len(works) == 1
    assert works[0].title == title
    assert works[0].arxiv_id == "1805.02262"
    assert works[0].doi == "10.18653/v1/n18-3011"
    assert by_doi is not None, "DOI lookups should not depend on the DOI's letter case"
    assert by_doi.id == works[0].id


async def test_arxiv_batch_and_title_search(http: HttpClient, settings: Settings) -> None:
    source = ArxivSource(http, settings)

    try:
        found = await source.by_ids(["1706.03762", "hep-th/9711200", "1706.99999", "abc/9901001"])
        works = await source.search(SearchQuery(raw="x", title="Attention Is All You Need"))
    except SourceError as exc:
        if not throttled(exc):
            raise
        pytest.skip(f"arXiv is throttling this client: {exc}")

    assert set(found) == {"1706.03762", "hep-th/9711200"}
    maldacena = found["hep-th/9711200"]
    assert maldacena.published_doi == "10.1023/a:1026654312961"
    assert maldacena.years[0] == 1997
    assert "1706.03762" in [work.id for work in works]


async def test_open_library_isbn_and_search(http: HttpClient, settings: Settings) -> None:
    source = OpenLibrarySource(http, settings)

    book = await source.by_isbn("9780262035613")
    works = await source.search(
        SearchQuery(
            raw="Kuhn. The Structure of Scientific Revolutions. 1962",
            title="The Structure of Scientific Revolutions",
            authors=("Kuhn",),
        )
    )

    assert book is not None
    assert book.title == "Deep Learning"
    assert book.authors[0].family == "Goodfellow"
    assert works, "Open Library should find Kuhn's book"
    assert works[0].authors[0].family == "Kuhn"
    assert 1962 in works[0].years
    assert works[0].type is WorkType.BOOK


async def test_dblp_answers_or_is_reported_unavailable(
    http: HttpClient, settings: Settings
) -> None:
    source = DblpSource(http, settings)
    title = "Deep Residual Learning for Image Recognition"

    try:
        works = await source.search(SearchQuery(raw=title, title=title))
    except SourceUnavailable:
        # DBLP has answered scripted clients with a bot-check page since late 2026.
        assert http.unavailable_reason("dblp") is not None
        return
    assert "conf/cvpr/HeZRS16" in [work.id for work in works]
