from __future__ import annotations

import asyncio
import itertools
import json
import logging
import random
import sqlite3
import zlib
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import closing
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import pytest
from fakes import FakeFetcher, text_response
from pydantic import SecretStr
from unit.net.fake_time import FakeTime

from citevet.config import DAY, BucketPolicy, Settings, SourcePolicy
from citevet.errors import SourceError, SourceUnavailable
from citevet.models import SourceStats
from citevet.net.cache import SqliteCache, cache_key
from citevet.net.http import HttpClient
from citevet.net.types import Expect, HttpResponse

ITEM = "https://api.example.org/items/1"
OTHER = "https://api.example.org/items/2"
BOT_CHECK = "answered with a non-data page (likely a bot check)"

SECRET_KEY = "sk-live-0123456789"
S2_KEY = "s2-key-abcdef123"
EMAIL = "researcher@example.org"

Step = Exception | Callable[[httpx.Request], httpx.Response]


def reply(
    status: int = 200,
    *,
    payload: Any = None,
    text: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    """A step that answers with a fresh response every time it is used."""

    def build(request: httpx.Request) -> httpx.Response:
        if text is not None:
            return httpx.Response(status, text=text, headers=headers)
        body = {"ok": True} if payload is None else payload
        return httpx.Response(status, json=body, headers=headers)

    return build


class Server:
    """A scripted handler for ``httpx.MockTransport`` that records what it receives.

    Each request takes the next step of its URL's script (``routes``, keyed by URL without the
    query) or of the default script; the last step of a script repeats.
    """

    def __init__(self, *script: Step, routes: Mapping[str, Sequence[Step]] | None = None) -> None:
        self.script = list(script)
        self.routes = {url: list(steps) for url, steps in (routes or {}).items()}
        self.requests: list[httpx.Request] = []
        self.sent_at: list[float] = []
        self.clock: FakeTime | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.clock is not None:
            self.sent_at.append(self.clock.elapsed)
        steps = self.routes.get(str(request.url.copy_with(query=None)), self.script)
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if isinstance(step, Exception):
            raise step
        return step(request)

    @property
    def count(self) -> int:
        return len(self.requests)


def policy(
    *,
    concurrency: int = 1,
    rate: float = 100.0,
    burst: int = 100,
    max_retries: int = 3,
    ttl_hit: int = 30 * DAY,
    ttl_search: int = 2 * DAY,
    ttl_miss: int = 2 * DAY,
    timeout: float = 20.0,
    extra_headers: Mapping[str, str] | None = None,
) -> dict[str, SourcePolicy]:
    """Policies for a single source named ``test``, generous unless a test says otherwise."""
    return {
        "test": SourcePolicy(
            concurrency=concurrency,
            buckets={"test": BucketPolicy(rate=rate, burst=burst)},
            timeout=timeout,
            max_retries=max_retries,
            ttl_hit=ttl_hit,
            ttl_search=ttl_search,
            ttl_miss=ttl_miss,
            extra_headers=dict(extra_headers or {}),
        )
    }


def make_client(
    settings: Settings,
    server: Server,
    clock: FakeTime,
    *,
    cache: SqliteCache | None = None,
    policies: Mapping[str, SourcePolicy] | None = None,
) -> HttpClient:
    server.clock = clock
    return HttpClient(
        settings,
        policies=policies,
        cache=cache,
        transport=httpx.MockTransport(server),
        clock=clock,
        sleep=clock.sleep,
        rng=random.Random(7),
    )


def gaps(times: list[float]) -> list[float]:
    return [later - earlier for earlier, later in itertools.pairwise(times)]


def stored_text(path: Path) -> str:
    """Every column of every cached row as text, bodies decompressed."""
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute("SELECT key, status, url, headers, body FROM responses").fetchall()
    return "\n".join(
        f"{key} {status} {url} {headers} {zlib.decompress(body).decode('utf-8')}"
        for key, status, url, headers, body in rows
    )


async def outcome(call: Awaitable[HttpResponse]) -> str:
    try:
        response = await call
    except SourceError as exc:
        return type(exc).__name__
    return f"returned {response.status}"


@pytest.fixture
def clock() -> FakeTime:
    return FakeTime()


@pytest.fixture
def wall() -> FakeTime:
    return FakeTime(start=1_800_000_000.0)


@pytest.fixture
def cache_path(tmp_path: Path) -> Path:
    return tmp_path / "responses.sqlite3"


@pytest.fixture
def cache(cache_path: Path, wall: FakeTime) -> Iterator[SqliteCache]:
    store = SqliteCache(cache_path, clock=wall)
    yield store
    store.close()


# Caching


async def test_a_200_is_cached_for_the_hit_ttl(
    settings: Settings, clock: FakeTime, wall: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(payload={"title": "Attention Is All You Need"}))
    async with make_client(
        settings, server, clock, cache=cache, policies=policy(ttl_hit=100)
    ) as client:
        first = await client.get("test", ITEM)
        second = await client.get("test", ITEM)
        wall.advance(99)
        third = await client.get("test", ITEM)
        wall.advance(1)
        fourth = await client.get("test", ITEM)
    assert [r.from_cache for r in (first, second, third, fourth)] == [False, True, True, False]
    assert second.status == 200
    assert second.json() == {"title": "Attention Is All You Need"}
    assert second.headers["content-type"] == "application/json"
    assert second.url == ITEM
    assert server.count == 2


@pytest.mark.parametrize("status", [404, 410])
async def test_missing_records_are_cached_for_the_miss_ttl(
    settings: Settings, clock: FakeTime, wall: FakeTime, cache: SqliteCache, status: int
) -> None:
    server = Server(reply(status, payload={"status": "not found"}))
    async with make_client(
        settings, server, clock, cache=cache, policies=policy(ttl_hit=1000, ttl_miss=10)
    ) as client:
        responses = [await client.get("test", ITEM, accept=(200, 404, 410))]
        responses.append(await client.get("test", ITEM, accept=(200, 404, 410)))
        wall.advance(10)
        responses.append(await client.get("test", ITEM, accept=(200, 404, 410)))
    assert [r.status for r in responses] == [status] * 3
    assert [r.from_cache for r in responses] == [False, True, False]
    assert server.count == 2


async def test_search_answers_are_cached_for_the_search_ttl(
    settings: Settings, clock: FakeTime, wall: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(payload={"results": []}))
    policies = policy(ttl_hit=1000, ttl_search=10)
    async with make_client(settings, server, clock, cache=cache, policies=policies) as client:
        await client.get("test", ITEM, kind="search")
        await client.get("test", OTHER)
        wall.advance(9)
        assert (await client.get("test", ITEM, kind="search")).from_cache
        wall.advance(1)
        searched = await client.get("test", ITEM, kind="search")
        looked_up = await client.get("test", OTHER)
    # The search is asked again once its shorter lifetime is over; the lookup is still cached.
    assert not searched.from_cache
    assert looked_up.from_cache
    assert server.count == 3


async def test_a_404_to_a_search_keeps_the_miss_ttl(
    settings: Settings, clock: FakeTime, wall: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(404, payload={"status": "no match"}))
    policies = policy(ttl_hit=1000, ttl_search=10, ttl_miss=100)
    async with make_client(settings, server, clock, cache=cache, policies=policies) as client:
        await client.get("test", ITEM, kind="search")
        wall.advance(99)
        assert (await client.get("test", ITEM, kind="search")).from_cache
        wall.advance(1)
        assert not (await client.get("test", ITEM, kind="search")).from_cache
    assert server.count == 2


async def test_post_json_searches_use_the_search_ttl(
    settings: Settings, clock: FakeTime, wall: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(payload={"data": []}))
    policies = policy(ttl_hit=1000, ttl_search=10)
    async with make_client(settings, server, clock, cache=cache, policies=policies) as client:
        await client.post_json("test", ITEM, body={"ids": ["a"]}, kind="search")
        await client.post_json("test", ITEM, body={"ids": ["b"]})
        wall.advance(10)
        searched = await client.post_json("test", ITEM, body={"ids": ["a"]}, kind="search")
        looked_up = await client.post_json("test", ITEM, body={"ids": ["b"]})
    assert (searched.from_cache, looked_up.from_cache) == (False, True)
    assert server.count == 3


async def test_offline_answers_with_expired_entries(
    settings: Settings, clock: FakeTime, wall: FakeTime, cache: SqliteCache
) -> None:
    online = Server(reply(payload={"title": "stale but useful"}))
    policies = policy(ttl_hit=10, ttl_search=10, ttl_miss=10)
    async with make_client(settings, online, clock, cache=cache, policies=policies) as client:
        await client.get("test", ITEM)
        await client.get("test", OTHER, kind="search")
    wall.advance(30 * DAY)
    offline = Server(AssertionError("the network was used while offline"))
    offline_settings = settings.model_copy(update={"offline": True})
    async with make_client(
        offline_settings, offline, clock, cache=cache, policies=policies
    ) as client:
        lookup = await client.get("test", ITEM)
        search = await client.get("test", OTHER, kind="search")
    assert lookup.from_cache
    assert search.from_cache
    assert lookup.json() == {"title": "stale but useful"}
    assert offline.count == 0


async def test_online_runs_ignore_expired_entries_and_keep_them_for_offline_runs(
    settings: Settings, clock: FakeTime, wall: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(payload={"title": "first answer"}), reply(503))
    policies = policy(ttl_hit=10, max_retries=0)
    async with make_client(settings, server, clock, cache=cache, policies=policies) as client:
        await client.get("test", ITEM)
        wall.advance(11)
        # Expired, so the source is asked again; it fails, and nothing stale is handed back.
        with pytest.raises(SourceError, match="HTTP 503"):
            await client.get("test", ITEM)
    offline_settings = settings.model_copy(update={"offline": True})
    async with make_client(
        offline_settings, server, clock, cache=cache, policies=policies
    ) as client:
        stale = await client.get("test", ITEM)
    assert stale.json() == {"title": "first answer"}
    assert server.count == 2


async def test_other_accepted_statuses_are_returned_but_never_cached(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(400, payload={"message": "query too long"}))
    async with make_client(settings, server, clock, cache=cache, policies=policy()) as client:
        first = await client.get("test", ITEM, accept=(200, 400))
        second = await client.get("test", ITEM, accept=(200, 400))
    assert (first.status, second.status) == (400, 400)
    assert not second.from_cache
    assert server.count == 2


async def test_errors_are_never_cached(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(500), reply(200))
    async with make_client(
        settings, server, clock, cache=cache, policies=policy(max_retries=0)
    ) as client:
        with pytest.raises(SourceError):
            await client.get("test", ITEM)
        assert not (await client.get("test", ITEM)).from_cache
        assert (await client.get("test", ITEM)).from_cache
    assert server.count == 2


async def test_cache_false_neither_reads_nor_writes(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(200))
    async with make_client(settings, server, clock, cache=cache, policies=policy()) as client:
        await client.get("test", ITEM, cache=False)
        await client.get("test", ITEM, cache=False)
        assert not (await client.get("test", ITEM)).from_cache
        assert (await client.get("test", ITEM)).from_cache
        assert not (await client.get("test", ITEM, cache=False)).from_cache
    assert server.count == 4


async def test_offline_answers_from_the_cache_and_never_touches_the_network(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    online = Server(reply(payload={"title": "cached"}))
    async with make_client(settings, online, clock, cache=cache, policies=policy()) as client:
        await client.get("test", ITEM)
    offline = Server(AssertionError("the network was used while offline"))
    offline_settings = settings.model_copy(update={"offline": True})
    async with make_client(
        offline_settings, offline, clock, cache=cache, policies=policy()
    ) as client:
        hit = await client.get("test", ITEM)
        with pytest.raises(SourceUnavailable, match="offline"):
            await client.get("test", OTHER)
        with pytest.raises(SourceUnavailable, match="offline"):
            await client.get("test", ITEM, cache=False)
        stats = client.stats()["test"]
    assert hit.from_cache
    assert hit.json() == {"title": "cached"}
    assert offline.count == 0
    assert stats == SourceStats(requests=0, cache_hits=1, errors=0, unavailable=None)


async def test_offline_without_a_cache_has_nothing_to_offer(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(AssertionError("the network was used while offline"))
    offline_settings = settings.model_copy(update={"offline": True})
    async with make_client(offline_settings, server, clock, policies=policy()) as client:
        with pytest.raises(SourceUnavailable, match="offline"):
            await client.get("test", ITEM)
    assert server.count == 0


async def test_the_cache_answers_even_when_the_source_is_unavailable(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(200))
    async with make_client(settings, server, clock, cache=cache, policies=policy()) as client:
        await client.get("test", ITEM)
        client.mark_unavailable("test", "down for maintenance")
        assert (await client.get("test", ITEM)).from_cache
        with pytest.raises(SourceUnavailable, match="down for maintenance"):
            await client.get("test", OTHER)
    assert server.count == 1


async def test_a_cached_body_of_another_kind_is_not_reused(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    page = reply(200, text="<html><body>Hello</body></html>", headers={"content-type": "text/html"})
    server = Server(page)
    async with make_client(settings, server, clock, cache=cache, policies=policy()) as client:
        assert (await client.get("test", ITEM, expect="any")).status == 200
        with pytest.raises(SourceUnavailable, match="non-data page"):
            await client.get("test", ITEM, expect="json")
    assert server.count == 2


async def test_a_cached_404_is_an_error_where_404_is_not_accepted(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(404, payload={"status": "not found"}))
    async with make_client(settings, server, clock, cache=cache, policies=policy()) as client:
        assert (await client.get("test", ITEM)).status == 404
        with pytest.raises(SourceError, match="HTTP 404") as raised:
            await client.get("test", ITEM, accept=(200,))
        stats = client.stats()["test"]
    assert type(raised.value) is SourceError
    assert server.count == 1
    assert (stats.cache_hits, stats.errors) == (1, 1)


async def test_a_404_outside_accept_is_an_error_and_is_not_cached(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(404, payload={"status": "not found"}))
    async with make_client(settings, server, clock, cache=cache, policies=policy()) as client:
        with pytest.raises(SourceError, match="HTTP 404"):
            await client.get("test", ITEM, accept=(200,))
        assert not (await client.get("test", ITEM)).from_cache
    assert server.count == 2


# Retries


async def test_503_is_retried_with_backoff_until_it_succeeds(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(reply(503), reply(503), reply(200, payload={"title": "found"}))
    async with make_client(settings, server, clock, policies=policy()) as client:
        response = await client.get("test", ITEM)
        stats = client.stats()["test"]
    assert response.json() == {"title": "found"}
    assert server.count == 3
    assert len(clock.sleeps) == 2
    assert 0.5 <= clock.sleeps[0] <= 1.0
    assert 1.0 <= clock.sleeps[1] <= 2.0
    assert stats == SourceStats(requests=3, cache_hits=0, errors=0, unavailable=None)


async def test_retries_run_out(settings: Settings, clock: FakeTime) -> None:
    server = Server(reply(502))
    async with make_client(settings, server, clock, policies=policy(max_retries=2)) as client:
        with pytest.raises(SourceError, match="HTTP 502 after 3 attempts") as raised:
            await client.get("test", ITEM)
    assert type(raised.value) is SourceError
    assert server.count == 3


async def test_any_5xx_is_retried(settings: Settings, clock: FakeTime) -> None:
    server = Server(reply(522), reply(200))
    async with make_client(settings, server, clock, policies=policy()) as client:
        assert (await client.get("test", ITEM)).status == 200
    assert server.count == 2


async def test_timeouts_and_connection_errors_are_retried(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(
        httpx.ReadTimeout("the read timed out"),
        httpx.ConnectError("connection refused"),
        httpx.RemoteProtocolError("server disconnected"),
        reply(200),
    )
    async with make_client(settings, server, clock, policies=policy()) as client:
        assert (await client.get("test", ITEM)).status == 200
    assert server.count == 4


async def test_timeouts_that_persist_raise_source_error(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(httpx.ConnectTimeout("connect timed out"))
    async with make_client(settings, server, clock, policies=policy(max_retries=1)) as client:
        with pytest.raises(SourceError, match="timed out after 2 attempts") as raised:
            await client.get("test", ITEM)
        assert client.stats()["test"].errors == 1
    assert type(raised.value) is SourceError
    assert server.count == 2


async def test_transport_failures_that_retrying_cannot_fix_are_not_retried(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(httpx.UnsupportedProtocol("unsupported scheme"))
    async with make_client(settings, server, clock, policies=policy()) as client:
        with pytest.raises(SourceError, match=r"request failed \(UnsupportedProtocol\)"):
            await client.get("test", ITEM)
    assert server.count == 1
    assert clock.sleeps == []


async def test_retry_after_is_honoured(settings: Settings, clock: FakeTime) -> None:
    server = Server(reply(429, headers={"retry-after": "7"}), reply(200))
    async with make_client(settings, server, clock, policies=policy()) as client:
        assert (await client.get("test", ITEM)).status == 200
    assert clock.sleeps == [7.0]
    assert server.sent_at == [0.0, 7.0]


async def test_retry_after_on_a_503_is_honoured(settings: Settings, clock: FakeTime) -> None:
    server = Server(reply(503, headers={"retry-after": "3"}), reply(200))
    async with make_client(settings, server, clock, policies=policy()) as client:
        assert (await client.get("test", ITEM)).status == 200
    assert server.sent_at == [0.0, 3.0]


async def test_a_429_holds_back_other_requests_to_the_source(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(routes={ITEM: [reply(429, headers={"retry-after": "5"})], OTHER: [reply()]})
    async with make_client(settings, server, clock, policies=policy(max_retries=0)) as client:
        with pytest.raises(SourceError, match=r"HTTP 429 after 1 attempt$"):
            await client.get("test", ITEM)
        assert (await client.get("test", OTHER)).status == 200
    assert server.sent_at == [0.0, 5.0]


async def test_a_429_without_retry_after_still_pauses_the_source(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(routes={ITEM: [reply(429)], OTHER: [reply()]})
    async with make_client(settings, server, clock, policies=policy(max_retries=0)) as client:
        with pytest.raises(SourceError, match="HTTP 429"):
            await client.get("test", ITEM)
        await client.get("test", OTHER)
    assert 0.5 <= server.sent_at[1] <= 1.0


async def test_retry_after_beyond_the_maximum_wait_makes_the_source_unavailable_for_that_long(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(reply(429, headers={"retry-after": "3600"}), reply(200))
    async with make_client(settings, server, clock, policies=policy()) as client:
        with pytest.raises(SourceUnavailable, match="HTTP 429, asked to wait 60 min"):
            await client.get("test", ITEM)
        assert clock.sleeps == []
        with pytest.raises(SourceUnavailable, match="asked to wait"):
            await client.get("test", OTHER)
        assert server.count == 1
        clock.advance(3599)
        assert client.unavailable_reason("test") is not None
        clock.advance(1)
        assert client.unavailable_reason("test") is None
        assert (await client.get("test", OTHER)).status == 200
        stats = client.stats()["test"]
    assert stats.unavailable == "HTTP 429, asked to wait 60 min"
    assert server.count == 2


async def test_retry_after_as_a_date_beyond_the_maximum_wait(
    settings: Settings, clock: FakeTime
) -> None:
    later = format_datetime(datetime.now(UTC) + timedelta(hours=3), usegmt=True)
    server = Server(reply(503, headers={"retry-after": later}))
    async with make_client(settings, server, clock, policies=policy()) as client:
        with pytest.raises(SourceUnavailable, match=r"HTTP 503, asked to wait 3\.0 h"):
            await client.get("test", ITEM)
    assert server.count == 1


async def test_the_maximum_wait_comes_from_settings(settings: Settings, clock: FakeTime) -> None:
    patient = settings.model_copy(update={"max_retry_wait": 120.0})
    server = Server(reply(429, headers={"retry-after": "90"}), reply(200))
    async with make_client(patient, server, clock, policies=policy()) as client:
        assert (await client.get("test", ITEM)).status == 200
    assert clock.sleeps == [90.0]


async def test_the_slot_is_released_while_waiting_to_retry(settings: Settings) -> None:
    other_sent = asyncio.Event()

    async def sleep_until_other_request_is_sent(seconds: float) -> None:
        await asyncio.wait_for(other_sent.wait(), timeout=5)

    server = Server(routes={ITEM: [reply(503), reply(200)], OTHER: [reply(200)]})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/2"):
            other_sent.set()
        return server(request)

    client = HttpClient(
        settings,
        policies=policy(concurrency=1),
        transport=httpx.MockTransport(handler),
        clock=FakeTime(),
        sleep=sleep_until_other_request_is_sent,
    )
    async with client:
        first = asyncio.create_task(client.get("test", ITEM))
        await asyncio.sleep(0)
        second = asyncio.create_task(client.get("test", OTHER))
        results = await asyncio.gather(first, second)
    assert [r.status for r in results] == [200, 200]
    assert [r.url.path for r in server.requests] == ["/items/1", "/items/2", "/items/1"]


# Unavailable sources


@pytest.mark.parametrize(
    ("status", "body", "content_type", "expect"),
    [
        (202, '{"status": "queued"}', "application/json", "json"),
        (
            200,
            "<!DOCTYPE html><html><body>Checking your browser</body></html>",
            "text/html",
            "json",
        ),
        (200, "<html><body>Please solve the captcha</body></html>", "text/plain", "json"),
        (200, '{"message": {"items": [', "application/json", "json"),
        (200, '{"feed": []}', "application/json", "xml"),
        (200, "<!doctype html><title>Blocked</title>", "application/xml", "xml"),
    ],
)
async def test_non_data_pages_make_the_source_unavailable_for_the_run(
    settings: Settings,
    clock: FakeTime,
    cache: SqliteCache,
    status: int,
    body: str,
    content_type: str,
    expect: Expect,
) -> None:
    server = Server(reply(status, text=body, headers={"content-type": content_type}))
    async with make_client(settings, server, clock, cache=cache, policies=policy()) as client:
        with pytest.raises(SourceUnavailable, match="non-data page"):
            await client.get("test", ITEM, expect=expect)
        with pytest.raises(SourceUnavailable):
            await client.get("test", OTHER, expect=expect)
        clock.advance(10 * DAY)
        with pytest.raises(SourceUnavailable):
            await client.get("test", OTHER)
        assert client.unavailable_reason("test") == BOT_CHECK
        stats = client.stats()["test"]
    assert server.count == 1
    assert cache.get(cache_key("GET", ITEM)) is None
    assert stats == SourceStats(requests=1, cache_hits=0, errors=1, unavailable=BOT_CHECK)


async def test_expect_any_takes_any_body(settings: Settings, clock: FakeTime) -> None:
    page = "<!doctype html><html><body>An HTML landing page</body></html>"
    server = Server(reply(200, text=page, headers={"content-type": "text/html"}))
    async with make_client(settings, server, clock, policies=policy()) as client:
        response = await client.get("test", ITEM, expect="any")
    assert response.text == page


async def test_xml_is_accepted_where_xml_is_expected(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    feed = '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'
    server = Server(reply(200, text=feed, headers={"content-type": "application/atom+xml"}))
    async with make_client(settings, server, clock, cache=cache, policies=policy()) as client:
        assert (await client.get("test", ITEM, expect="xml")).text == feed
        assert (await client.get("test", ITEM, expect="xml")).from_cache
    assert server.count == 1


async def test_a_byte_order_mark_does_not_spoil_json(settings: Settings, clock: FakeTime) -> None:
    body = '\ufeff{"title": "With a BOM"}'
    server = Server(reply(200, text=body, headers={"content-type": "application/json"}))
    async with make_client(settings, server, clock, policies=policy()) as client:
        response = await client.get("test", ITEM)
    assert response.json() == {"title": "With a BOM"}


@pytest.mark.parametrize("status", [401, 403])
async def test_refused_access_makes_the_source_unavailable(
    settings: Settings, clock: FakeTime, status: int
) -> None:
    server = Server(reply(status, payload={"message": "Forbidden"}))
    async with make_client(settings, server, clock, policies=policy()) as client:
        with pytest.raises(SourceUnavailable, match=f"access refused \\(HTTP {status}\\)"):
            await client.get("test", ITEM, accept=(200, 404, status))
        with pytest.raises(SourceUnavailable):
            await client.get("test", OTHER)
        clock.advance(DAY)
        with pytest.raises(SourceUnavailable):
            await client.get("test", OTHER)
        stats = client.stats()["test"]
    assert server.count == 1
    assert stats.unavailable == f"access refused (HTTP {status})"


async def test_400_raises_source_error_without_retrying(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(reply(400, payload={"message": "malformed query"}))
    async with make_client(settings, server, clock, policies=policy()) as client:
        with pytest.raises(SourceError, match="HTTP 400") as raised:
            await client.get("test", ITEM)
        assert client.unavailable_reason("test") is None
    assert type(raised.value) is SourceError
    assert server.count == 1
    assert clock.sleeps == []


async def test_redirects_are_not_followed(settings: Settings, clock: FakeTime) -> None:
    server = Server(reply(301, text="", headers={"location": "https://elsewhere.example.org/"}))
    async with make_client(settings, server, clock, policies=policy()) as client:
        with pytest.raises(SourceError, match="redirects are not followed"):
            await client.get("test", ITEM)
    assert server.count == 1


async def test_an_accepted_429_is_handed_back_without_retrying(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    server = Server(reply(429, payload={"error": "daily budget exceeded"}))
    async with make_client(settings, server, clock, cache=cache, policies=policy()) as client:
        first = await client.get("test", ITEM, accept=(200, 404, 429))
        second = await client.get("test", ITEM, accept=(200, 404, 429))
    assert (first.status, second.status) == (429, 429)
    assert not second.from_cache
    assert clock.sleeps == []
    assert server.count == 2


async def test_mark_unavailable_for_a_while(settings: Settings, clock: FakeTime) -> None:
    server = Server(reply(200))
    async with make_client(settings, server, clock, policies=policy()) as client:
        client.mark_unavailable("test", "daily budget used up", seconds=30)
        assert client.unavailable_reason("test") == "daily budget used up"
        with pytest.raises(SourceUnavailable, match="daily budget used up"):
            await client.get("test", ITEM)
        assert server.count == 0
        clock.advance(30)
        assert client.unavailable_reason("test") is None
        assert (await client.get("test", ITEM)).status == 200
        stats = client.stats()["test"]
    assert stats.unavailable == "daily budget used up"
    assert stats.errors == 0


async def test_mark_unavailable_for_the_run(settings: Settings, clock: FakeTime) -> None:
    server = Server(reply(200))
    async with make_client(settings, server, clock, policies=policy()) as client:
        client.mark_unavailable("test", "API key rejected")
        clock.advance(30 * DAY)
        assert client.unavailable_reason("test") == "API key rejected"
        with pytest.raises(SourceUnavailable, match="API key rejected"):
            await client.get("test", ITEM)
    assert server.count == 0


async def test_refused_requests_do_not_queue_for_a_slot(
    settings: Settings, clock: FakeTime
) -> None:
    feed = reply(200, text="<feed></feed>", headers={"content-type": "application/atom+xml"})
    server = Server(feed)
    async with make_client(settings, server, clock) as client:
        await client.get("arxiv", "https://export.arxiv.org/api/query?id_list=1", expect="xml")
        client.mark_unavailable("arxiv", "maintenance window")
        with pytest.raises(SourceUnavailable, match="maintenance window"):
            await client.get("arxiv", "https://export.arxiv.org/api/query?id_list=2", expect="xml")
    assert clock.sleeps == []
    assert server.count == 1


async def test_queued_requests_are_not_sent_once_the_source_is_down(
    settings: Settings, clock: FakeTime
) -> None:
    release = asyncio.Event()
    received: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        received.append(str(request.url))
        await release.wait()
        return httpx.Response(200, json={"ok": True})

    client = HttpClient(
        settings,
        policies=policy(concurrency=1),
        transport=httpx.MockTransport(handler),
        clock=clock,
        sleep=clock.sleep,
    )
    async with client:
        first = asyncio.create_task(client.get("test", ITEM))
        queued = [asyncio.create_task(client.get("test", f"{OTHER}?n={n}")) for n in range(3)]
        for _ in range(10):
            await asyncio.sleep(0)
        assert received == [ITEM]
        client.mark_unavailable("test", "answered with a bot check")
        release.set()
        assert (await first).status == 200
        results = await asyncio.gather(*queued, return_exceptions=True)
    assert all(isinstance(result, SourceUnavailable) for result in results)
    assert received == [ITEM]


async def test_unknown_sources_are_a_programming_error(settings: Settings, clock: FakeTime) -> None:
    async with make_client(settings, Server(reply()), clock, policies=policy()) as client:
        with pytest.raises(ValueError, match="no request policy for source 'nowhere'"):
            await client.get("nowhere.search", ITEM)


# Circuit breaker


async def test_the_breaker_opens_after_five_failures_and_half_opens(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(reply(503))
    async with make_client(settings, server, clock, policies=policy(max_retries=0)) as client:
        for _ in range(4):
            with pytest.raises(SourceError, match=r"HTTP 503 after 1 attempt$"):
                await client.get("test", ITEM)
        with pytest.raises(SourceUnavailable, match=r"5 failures in a row \(HTTP 503\)"):
            await client.get("test", ITEM)
        assert server.count == 5
        with pytest.raises(SourceUnavailable):
            await client.get("test", OTHER)
        assert server.count == 5
        clock.advance(60)
        server.script = [reply(200)]
        assert (await client.get("test", ITEM)).status == 200
        assert (await client.get("test", OTHER)).status == 200
        assert client.unavailable_reason("test") is None
        stats = client.stats()["test"]
    assert server.count == 7
    assert stats.unavailable == "5 failures in a row (HTTP 503)"


async def test_failures_during_retries_count_towards_the_breaker(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(httpx.ReadTimeout("slow"))
    async with make_client(settings, server, clock, policies=policy(max_retries=10)) as client:
        with pytest.raises(SourceUnavailable, match=r"5 failures in a row \(timed out\)"):
            await client.get("test", ITEM)
    assert server.count == 5


async def test_a_failed_trial_reopens_the_breaker(settings: Settings, clock: FakeTime) -> None:
    server = Server(reply(503))
    async with make_client(settings, server, clock, policies=policy(max_retries=0)) as client:
        for _ in range(5):
            with pytest.raises(SourceError):
                await client.get("test", ITEM)
        clock.advance(60)
        with pytest.raises(SourceUnavailable, match=r"still failing after a pause \(HTTP 503\)"):
            await client.get("test", ITEM)
        with pytest.raises(SourceUnavailable):
            await client.get("test", ITEM)
    assert server.count == 6


async def test_only_one_trial_is_in_flight_while_half_open(
    settings: Settings, clock: FakeTime
) -> None:
    release = asyncio.Event()
    trial_sent = asyncio.Event()
    failing = True

    async def handler(request: httpx.Request) -> httpx.Response:
        if failing:
            return httpx.Response(503)
        trial_sent.set()
        await release.wait()
        return httpx.Response(200, json={"ok": True})

    client = HttpClient(
        settings,
        policies=policy(max_retries=0, concurrency=4),
        transport=httpx.MockTransport(handler),
        clock=clock,
        sleep=clock.sleep,
    )
    async with client:
        for _ in range(5):
            with pytest.raises(SourceError):
                await client.get("test", ITEM)
        failing = False
        clock.advance(60)
        trial = asyncio.create_task(client.get("test", ITEM))
        await asyncio.wait_for(trial_sent.wait(), timeout=5)
        with pytest.raises(SourceUnavailable, match="5 failures in a row"):
            await client.get("test", OTHER)
        release.set()
        assert (await trial).status == 200
        assert (await client.get("test", OTHER)).status == 200


async def test_late_successes_do_not_cut_a_cooldown_short(
    settings: Settings, clock: FakeTime
) -> None:
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/slow"):
            await release.wait()
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(503)

    client = HttpClient(
        settings,
        policies=policy(max_retries=0, concurrency=2),
        transport=httpx.MockTransport(handler),
        clock=clock,
        sleep=clock.sleep,
    )
    async with client:
        slow = asyncio.create_task(client.get("test", "https://api.example.org/slow"))
        await asyncio.sleep(0)
        for _ in range(5):
            with pytest.raises(SourceError):
                await client.get("test", ITEM)
        release.set()
        assert (await slow).status == 200
        assert client.unavailable_reason("test") == "5 failures in a row (HTTP 503)"


# Credentials


async def test_credentials_are_sent_but_never_cached_or_logged(
    settings: Settings,
    clock: FakeTime,
    cache: SqliteCache,
    cache_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="citevet")
    keyed = settings.model_copy(
        update={
            "user_agent": None,
            "contact_email": EMAIL,
            "openalex_api_key": SecretStr(SECRET_KEY),
            "semantic_scholar_api_key": SecretStr(S2_KEY),
        }
    )

    def echo(request: httpx.Request) -> httpx.Response:
        # Some APIs echo the query back, credentials included.
        return httpx.Response(200, json={"query": dict(request.url.params), "title": "A"})

    server = Server(echo)
    params = {"filter": "doi:10.1000/xyz", "api_key": SECRET_KEY, "mailto": EMAIL}
    async with make_client(keyed, server, clock, cache=cache, policies=policy()) as client:
        fresh = await client.get("test", ITEM, params=params, headers={"x-api-key": S2_KEY})
        again = await client.get("test", ITEM, params={"filter": "doi:10.1000/xyz"})

    sent = server.requests[0]
    assert sent.url.params["api_key"] == SECRET_KEY
    assert sent.url.params["mailto"] == EMAIL
    assert sent.headers["x-api-key"] == S2_KEY
    assert EMAIL not in sent.headers["user-agent"]
    assert again.from_cache
    assert server.count == 1
    assert fresh.url == "https://api.example.org/items/1?filter=doi%3A10.1000%2Fxyz"
    assert cache_key("GET", ITEM, params) == cache_key("GET", ITEM, {"filter": "doi:10.1000/xyz"})
    stored = stored_text(cache_path)
    for secret in (SECRET_KEY, S2_KEY, EMAIL, quote(EMAIL, safe="")):
        assert secret not in stored
        assert secret not in caplog.text
        assert secret not in again.text
        assert secret not in again.url
    assert "GET test https://api.example.org/items/1?filter=doi%3A10.1000%2Fxyz -> 200" in (
        caplog.text
    )


async def test_failure_logs_carry_no_credentials(
    settings: Settings, clock: FakeTime, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="citevet")
    leaky = httpx.ConnectError(f"cannot reach https://api.example.org/?api_key={SECRET_KEY}")
    server = Server(leaky)
    async with make_client(settings, server, clock, policies=policy(max_retries=1)) as client:
        with pytest.raises(SourceError) as raised:
            await client.get("test", ITEM, params={"api_key": SECRET_KEY})
    assert "ConnectError" in caplog.text
    assert SECRET_KEY not in caplog.text
    assert SECRET_KEY not in str(raised.value)


# Rate limits and concurrency


async def test_requests_in_one_bucket_are_spaced_by_the_source_policy(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(reply(200))
    async with make_client(settings, server, clock) as client:
        papers = [f"https://api.semanticscholar.org/graph/v1/paper/{n}" for n in range(4)]
        await asyncio.gather(*(client.get("semanticscholar", url) for url in papers))
    assert gaps(server.sent_at) == pytest.approx([1.0, 1.0, 1.0])


async def test_arxiv_requests_are_three_seconds_apart(settings: Settings, clock: FakeTime) -> None:
    feed = reply(200, text="<feed></feed>", headers={"content-type": "application/atom+xml"})
    server = Server(feed)
    async with make_client(settings, server, clock) as client:
        queries = [f"https://export.arxiv.org/api/query?id_list=2101.0000{n}" for n in range(3)]
        await asyncio.gather(*(client.get("arxiv", url, expect="xml") for url in queries))
    assert gaps(server.sent_at) == pytest.approx([3.0, 3.0])


async def test_crossref_lookups_and_searches_use_separate_buckets(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(reply(200))
    async with make_client(settings, server, clock) as client:
        await client.get("crossref.search", "https://api.crossref.org/works?query=a")
        await client.get("crossref.lookup", "https://api.crossref.org/works/10.1000/a")
        await client.get("crossref.search", "https://api.crossref.org/works?query=b")
        await client.get("crossref.lookup", "https://api.crossref.org/works/10.1000/b")
    assert server.sent_at == pytest.approx([0.0, 0.0, 1.0, 1.0])


async def test_retries_wait_for_the_bucket_too(settings: Settings, clock: FakeTime) -> None:
    feed = reply(200, text="<feed></feed>", headers={"content-type": "application/atom+xml"})
    server = Server(reply(503), feed)
    async with make_client(settings, server, clock) as client:
        await client.get("arxiv", "https://export.arxiv.org/api/query?id_list=1", expect="xml")
    assert server.sent_at == pytest.approx([0.0, 3.0])


async def test_concurrency_is_capped_per_source(settings: Settings, clock: FakeTime) -> None:
    release = asyncio.Event()
    active: dict[str, int] = {"api.example.org": 0, "other.example.org": 0}
    peak = dict(active)

    async def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        active[host] += 1
        peak[host] = max(peak[host], active[host])
        await release.wait()
        active[host] -= 1
        return httpx.Response(200, json={"ok": True})

    policies = policy(concurrency=2) | {
        "other": SourcePolicy(concurrency=1, buckets={"other": BucketPolicy(100.0, 100)})
    }
    client = HttpClient(
        settings,
        policies=policies,
        transport=httpx.MockTransport(handler),
        clock=clock,
        sleep=clock.sleep,
    )
    async with client:
        tasks = [asyncio.create_task(client.get("test", f"{ITEM}?n={n}")) for n in range(6)]
        tasks.append(asyncio.create_task(client.get("other", "https://other.example.org/x")))
        for _ in range(20):
            await asyncio.sleep(0)
        assert active == {"api.example.org": 2, "other.example.org": 1}
        release.set()
        responses = await asyncio.gather(*tasks)
    assert all(response.status == 200 for response in responses)
    assert peak == {"api.example.org": 2, "other.example.org": 1}


# Requests


async def test_requests_carry_the_user_agent_headers_and_policy_timeout(
    settings: Settings, clock: FakeTime
) -> None:
    policies = policy(timeout=12.0, extra_headers={"Accept": "application/json", "X-Via": "policy"})
    server = Server(reply(200, headers={"X-RateLimit-Limit": "50"}))
    async with make_client(settings, server, clock, policies=policies) as client:
        response = await client.get(
            "test", ITEM, params={"rows": 5}, headers={"X-Request": "yes", "x-via": "request"}
        )
    sent = server.requests[0]
    assert sent.headers["user-agent"] == "citevet-tests"
    assert sent.headers["accept"] == "application/json"
    assert sent.headers["x-request"] == "yes"
    assert sent.headers["x-via"] == "request"
    assert sent.url.params["rows"] == "5"
    assert sent.extensions["timeout"] == {
        "connect": 10.0,
        "read": 12.0,
        "write": 12.0,
        "pool": 12.0,
    }
    assert response.headers["x-ratelimit-limit"] == "50"


async def test_short_timeouts_shorten_the_connect_timeout_too(
    settings: Settings, clock: FakeTime
) -> None:
    server = Server(reply(200))
    async with make_client(settings, server, clock, policies=policy(timeout=4.0)) as client:
        await client.get("test", ITEM)
    assert server.requests[0].extensions["timeout"]["connect"] == 4.0


async def test_post_json_sends_json_and_is_cached_by_body(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    def echo(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"echo": json.loads(request.content)})

    server = Server(echo)
    async with make_client(settings, server, clock, cache=cache, policies=policy()) as client:
        first = await client.post_json("test", ITEM, body={"ids": ["a", "b"]})
        repeat = await client.post_json("test", ITEM, body={"ids": ["a", "b"]})
        other = await client.post_json("test", ITEM, body={"ids": ["c"]})
    sent = server.requests[0]
    assert sent.method == "POST"
    assert sent.headers["content-type"] == "application/json"
    assert json.loads(sent.content) == {"ids": ["a", "b"]}
    assert first.json() == repeat.json() == {"echo": {"ids": ["a", "b"]}}
    assert repeat.from_cache
    assert other.json() == {"echo": {"ids": ["c"]}}
    assert server.count == 2


async def test_debug_log_names_method_bucket_url_status_and_time(
    settings: Settings, clock: FakeTime, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="citevet.net.http")
    async with make_client(settings, Server(reply(200)), clock, policies=policy()) as client:
        await client.get("test.lookup", ITEM)
    assert "GET test.lookup https://api.example.org/items/1 -> 200 in 0 ms" in caplog.text


# Statistics


async def test_stats_count_requests_cache_hits_errors_and_unavailability(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    crossref = "https://api.crossref.org/works/10.1000/a"
    server = Server(
        routes={
            crossref: [reply(503), reply(200)],
            "https://api.crossref.org/works/10.1000/bad": [reply(400)],
            "https://api.openalex.org/works/W1": [reply(401)],
        }
    )
    async with make_client(settings, server, clock, cache=cache) as client:
        await client.get("crossref.lookup", crossref)
        await client.get("crossref.lookup", crossref)
        with pytest.raises(SourceError):
            await client.get("crossref.lookup", "https://api.crossref.org/works/10.1000/bad")
        with pytest.raises(SourceUnavailable):
            await client.get("openalex.lookup", "https://api.openalex.org/works/W1")
        with pytest.raises(SourceUnavailable):
            await client.get("openalex.search", "https://api.openalex.org/works?search=x")
        stats = client.stats()
        stats["crossref"].requests = 999
        assert client.stats()["crossref"].requests == 3
    assert list(stats) == ["crossref", "openalex"]
    assert stats["openalex"] == SourceStats(
        requests=1, cache_hits=0, errors=1, unavailable="access refused (HTTP 401)"
    )
    assert client.stats()["crossref"] == SourceStats(
        requests=3, cache_hits=1, errors=1, unavailable=None
    )


# Construction


async def test_from_settings_opens_the_cache_at_the_configured_path(settings: Settings) -> None:
    async with HttpClient.from_settings(settings) as client:
        assert client.unavailable_reason("crossref") is None
    with closing(sqlite3.connect(settings.cache_path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1


async def test_from_settings_can_run_without_a_cache(settings: Settings) -> None:
    uncached = settings.model_copy(update={"use_cache": False, "offline": True})
    async with HttpClient.from_settings(uncached) as client:
        with pytest.raises(SourceUnavailable, match="offline"):
            await client.get("crossref.lookup", "https://api.crossref.org/works/10.1000/a")
    assert not settings.cache_path.exists()


async def test_from_settings_carries_on_when_the_cache_is_broken(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    settings.cache_path.write_bytes(b"this is not a database" * 64)
    offline = settings.model_copy(update={"offline": True})
    with caplog.at_level(logging.WARNING, logger="citevet"):
        async with HttpClient.from_settings(offline) as client:
            with pytest.raises(SourceUnavailable, match="offline"):
                await client.get("crossref.lookup", "https://api.crossref.org/works/10.1000/a")
    assert "HTTP cache disabled" in caplog.text
    assert str(settings.cache_path) in caplog.text


async def test_a_cache_failure_mid_run_disables_the_cache_once(
    settings: Settings, clock: FakeTime, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    broken = SqliteCache(tmp_path / "closed.sqlite3")
    broken.close()
    server = Server(reply(200))
    with caplog.at_level(logging.WARNING, logger="citevet"):
        async with make_client(settings, server, clock, cache=broken, policies=policy()) as client:
            assert (await client.get("test", ITEM)).status == 200
            assert (await client.get("test", ITEM)).status == 200
    assert server.count == 2
    assert caplog.text.count("HTTP cache disabled for the rest of the run") == 1


async def test_closing_leaves_a_borrowed_cache_open(
    settings: Settings, clock: FakeTime, cache: SqliteCache
) -> None:
    client = make_client(settings, Server(reply(200)), clock, cache=cache, policies=policy())
    await client.aclose()
    await client.aclose()
    assert cache.get("anything") is None


# Same behaviour as the fake used by the source tests


PARITY_CASES = [
    (200, "application/json", '{"a": 1}', (200, 404), "json"),
    (404, "application/json", '{"status": "missing"}', (200, 404), "json"),
    (410, "application/json", "{}", (200, 404), "json"),
    (410, "application/json", "{}", (200, 404, 410), "json"),
    (202, "application/json", "{}", (200, 404), "json"),
    (200, "text/html", "<!doctype html><p>Are you a robot?</p>", (200, 404), "json"),
    (200, "application/json", "not json", (200, 404), "json"),
    (200, "application/atom+xml", "<feed></feed>", (200,), "xml"),
    (200, "application/json", "{}", (200,), "xml"),
    (200, "text/html", "<html></html>", (200,), "any"),
    (401, "application/json", "{}", (200, 404), "json"),
    (403, "text/html", "<html>denied</html>", (200, 403), "json"),
    (400, "application/json", "{}", (200, 404), "json"),
    (400, "application/json", "{}", (200, 400), "json"),
    (429, "application/json", "{}", (200, 404), "json"),
    (429, "application/json", "{}", (200, 404, 429), "json"),
    (500, "text/plain", "oops", (200, 404), "json"),
    (503, "text/plain", "busy", (200, 404), "json"),
    (301, "text/plain", "", (200, 404), "json"),
]


@pytest.mark.parametrize(("status", "content_type", "body", "accept", "expect"), PARITY_CASES)
async def test_statuses_are_handled_like_the_fake_fetcher(
    settings: Settings,
    clock: FakeTime,
    status: int,
    content_type: str,
    body: str,
    accept: tuple[int, ...],
    expect: Expect,
) -> None:
    fake = FakeFetcher()
    fake.add(ITEM, text_response(body, status=status, content_type=content_type, url=ITEM))
    server = Server(reply(status, text=body, headers={"content-type": content_type}))
    async with make_client(settings, server, clock, policies=policy(max_retries=1)) as client:
        real = await outcome(client.get("test", ITEM, accept=accept, expect=expect))
    assert real == await outcome(fake.get("test", ITEM, accept=accept, expect=expect))
