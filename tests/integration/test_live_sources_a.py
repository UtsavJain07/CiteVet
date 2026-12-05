"""Live checks of the Crossref, DataCite, doi.org and OpenAlex clients against the real APIs.

Eight requests in all, sent one at a time with a pause before each. The OpenAlex lookup is free;
the one OpenAlex search costs a thousandth of a dollar of the daily budget.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Collection, Mapping
from typing import Any

import httpx
import pytest

from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.models import WorkType
from citevet.net.types import Expect, HttpResponse, Params
from citevet.sources.base import SearchQuery
from citevet.sources.crossref import CrossrefSource
from citevet.sources.datacite import DataCiteSource
from citevet.sources.doiorg import DoiOrgSource
from citevet.sources.openalex import OpenAlexSource

pytestmark = pytest.mark.live

PAUSE = 1.5
MISSING_DOI = "10.1038/citevet-test-missing-0000"


class PoliteFetcher:
    """A small real fetcher for these checks: one request at a time, no retries, no cache."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client
        self.unavailable: dict[str, str] = {}

    async def get(
        self,
        bucket: str,
        url: str,
        *,
        params: Params | None = None,
        headers: Mapping[str, str] | None = None,
        accept: Collection[int] = (200, 404),
        expect: Expect = "json",
        cache: bool = True,
        kind: str = "lookup",
    ) -> HttpResponse:
        source = bucket.split(".", 1)[0]
        if source in self.unavailable:
            raise SourceUnavailable(source, self.unavailable[source])
        await asyncio.sleep(PAUSE)
        reply = await self.client.get(url, params=dict(params or {}), headers=dict(headers or {}))
        response = HttpResponse(
            status=reply.status_code,
            url=str(reply.url),
            text=reply.text,
            headers={name.lower(): value for name, value in reply.headers.items()},
        )
        if response.ok and expect == "json":
            try:
                json.loads(response.text)
            except ValueError as exc:
                raise SourceUnavailable(source, "answered with a non-JSON page") from exc
        if response.status in accept:
            return response
        raise SourceError(source, f"HTTP {response.status}")

    async def post_json(self, bucket: str, url: str, *, body: Any, **kwargs: Any) -> HttpResponse:
        raise NotImplementedError

    def mark_unavailable(self, source: str, reason: str, *, seconds: float | None = None) -> None:
        self.unavailable[source] = reason

    def unavailable_reason(self, source: str) -> str | None:
        return self.unavailable.get(source)


@pytest.fixture
async def http(settings: Settings) -> AsyncIterator[PoliteFetcher]:
    headers = {"User-Agent": settings.http_user_agent}
    async with httpx.AsyncClient(headers=headers, follow_redirects=False, timeout=30.0) as client:
        yield PoliteFetcher(client)


async def test_crossref_lookup(http: PoliteFetcher, settings: Settings) -> None:
    work = await CrossrefSource(http, settings).by_doi("10.1038/nature14539")

    assert work is not None
    assert work.title == "Deep learning"
    assert work.authors[0].family == "LeCun"
    assert (work.year, work.venue) == (2015, "Nature")


async def test_crossref_unknown_doi(http: PoliteFetcher, settings: Settings) -> None:
    assert await CrossrefSource(http, settings).by_doi(MISSING_DOI) is None


async def test_crossref_search_results_carry_retractions(
    http: PoliteFetcher, settings: Settings
) -> None:
    raw = (
        "Wakefield AJ, Murch SH, Anthony A, et al. Ileal-lymphoid-nodular hyperplasia, "
        "non-specific colitis, and pervasive developmental disorder in children. "
        "Lancet. 1998;351(9103):637-641."
    )

    works = await CrossrefSource(http, settings).search(SearchQuery(raw=raw), limit=3)

    article = next(work for work in works if work.doi == "10.1016/s0140-6736(97)11096-0")
    assert article.is_retracted is True


async def test_datacite_arxiv_record_names_the_journal_version(
    http: PoliteFetcher, settings: Settings
) -> None:
    work = await DataCiteSource(http, settings).by_doi("10.48550/arXiv.hep-th/9711200")

    assert work is not None
    assert work.type is WorkType.PREPRINT
    assert work.arxiv_id == "hep-th/9711200"
    assert work.published_doi == "10.1023/a:1026654312961"


async def test_doiorg_registration(http: PoliteFetcher, settings: Settings) -> None:
    source = DoiOrgSource(http, settings)

    assert await source.exists("10.1038/nature14539") is True
    assert await source.exists(MISSING_DOI) is False


async def test_openalex_lookup(http: PoliteFetcher, settings: Settings) -> None:
    work = await OpenAlexSource(http, settings).by_doi("10.1109/cvpr.2016.90")

    assert work is not None
    assert work.id == "W2194775991"
    assert work.type is WorkType.PROCEEDINGS
    assert work.title == "Deep Residual Learning for Image Recognition"


async def test_openalex_title_search(http: PoliteFetcher, settings: Settings) -> None:
    query = SearchQuery(
        raw="Vaswani A. et al. Attention is all you need. NeurIPS 2017.",
        title="Attention Is All You Need",
    )

    works = await OpenAlexSource(http, settings).search(query, limit=5)

    assert "1706.03762" in {work.arxiv_id for work in works}
