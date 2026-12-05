"""The HTTP client every source uses: cache, rate limits, retries and circuit breakers."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self
from urllib.parse import quote, quote_plus

import httpx

from citevet.config import ALL_SOURCES, SOURCE_LABELS, Settings, SourcePolicy, source_policies
from citevet.errors import CiteVetError, SourceError, SourceUnavailable
from citevet.models import SourceStats
from citevet.net.breaker import CircuitBreaker
from citevet.net.cache import (
    CachedResponse,
    SqliteCache,
    _is_credential,
    _redact_url,
    _request_url,
    cache_key,
)
from citevet.net.ratelimit import RateLimiter
from citevet.net.retry import RETRY_STATUSES, backoff_delay, parse_retry_after
from citevet.net.types import Expect, Fetcher, HttpResponse, Params, RequestKind

__all__ = ["HttpClient"]

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT = 10.0
_NON_DATA_PAGE = "answered with a non-data page (likely a bot check)"
_CACHED_STATUSES = frozenset({200, 404, 410})
_CREDENTIAL_HEADERS = frozenset(
    {"authorization", "proxy-authorization", "x-api-key", "api-key", "apikey", "cookie"}
)
_MIN_SECRET_LENGTH = 4
"""Shorter credential values are not scrubbed from text: replacing them would mangle it."""
_RETRYABLE_ERRORS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    httpx.ProxyError,
)


@dataclass(frozen=True, slots=True)
class _Request:
    method: str
    bucket: str
    source: str
    policy: SourcePolicy
    url: httpx.URL
    safe_url: str
    """``url`` without credentials, for logs and the response."""
    headers: dict[str, str]
    body: bytes | None
    accept: frozenset[int]
    expect: Expect
    kind: RequestKind
    secrets: tuple[str, ...]
    """Credential values (and their URL-encoded forms) to scrub from logged and stored text."""


class HttpClient(Fetcher):
    """Sends every source's requests, treating each status as the Fetcher protocol describes.

    :class:`~citevet.net.types.Fetcher` lists what each outcome means. Each request goes
    through: a cache read (which works even when the source is down or the run is offline, and
    offline also returns expired entries), the offline check, the source's circuit breaker, a
    concurrency slot and a token from the request's bucket, then the network. Failed attempts
    are retried with backoff, and the slot is released while waiting. A 429 also pauses every
    other request to the source.

    The client is meant to be shared by all sources for one run. Use it as an async context
    manager or call :meth:`aclose` when done.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        policies: Mapping[str, SourcePolicy] | None = None,
        cache: SqliteCache | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._settings = settings
        self._policies = dict(policies) if policies is not None else source_policies(settings)
        self._cache = cache
        self._owned_cache: SqliteCache | None = None
        self._clock = clock
        self._sleep = sleep
        self._rng = rng
        self._limiter = RateLimiter(self._policies, clock=clock, sleep=sleep)
        self._breakers: dict[str, CircuitBreaker] = {}
        self._stats: dict[str, SourceStats] = {}
        self._settings_secrets = _settings_secrets(settings)
        self._client = httpx.AsyncClient(
            transport=transport,
            follow_redirects=False,
            headers={"User-Agent": settings.http_user_agent},
            timeout=_timeout(settings.timeout),
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """A client using the SQLite cache at ``settings.cache_path`` when ``settings.use_cache``.

        A cache that cannot be opened is reported as a warning and the run goes on without one.
        """
        cache: SqliteCache | None = None
        if settings.use_cache:
            try:
                cache = SqliteCache(settings.cache_path)
            except CiteVetError as exc:
                logger.warning("HTTP cache disabled: %s", exc)
        client = cls(settings, cache=cache)
        client._owned_cache = cache
        return client

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the connection pool, and the cache if this client opened it."""
        await self._client.aclose()
        if self._owned_cache is not None:
            self._owned_cache.close()
            self._owned_cache = None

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
        kind: RequestKind = "lookup",
    ) -> HttpResponse:
        """Send a GET request. :class:`~citevet.net.types.Fetcher` describes each outcome."""
        request = self._prepare("GET", bucket, url, params, headers, None, accept, expect, kind)
        return await self._perform(request, use_cache=cache)

    async def post_json(
        self,
        bucket: str,
        url: str,
        *,
        body: Any,
        params: Params | None = None,
        headers: Mapping[str, str] | None = None,
        accept: Collection[int] = (200, 404),
        expect: Expect = "json",
        cache: bool = True,
        kind: RequestKind = "lookup",
    ) -> HttpResponse:
        """POST ``body`` as JSON. Cached like a GET, with the body as part of the key."""
        content = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        request = self._prepare("POST", bucket, url, params, headers, content, accept, expect, kind)
        return await self._perform(request, use_cache=cache)

    def mark_unavailable(self, source: str, reason: str, *, seconds: float | None = None) -> None:
        """Stop sending requests to ``source`` for ``seconds`` (``None``: the rest of the run)."""
        self._trip(source, reason, seconds)

    def unavailable_reason(self, source: str) -> str | None:
        """Why ``source`` is currently unavailable, or ``None`` if requests may be sent."""
        breaker = self._breakers.get(source)
        return None if breaker is None else breaker._refusal()

    def stats(self) -> dict[str, SourceStats]:
        """Counters for every source used so far, in the usual source order (copies)."""
        order = {name: index for index, name in enumerate(ALL_SOURCES)}
        names = sorted(self._stats, key=lambda name: (order.get(name, len(order)), name))
        return {name: self._stats[name].model_copy() for name in names}

    def _prepare(
        self,
        method: str,
        bucket: str,
        url: str,
        params: Params | None,
        headers: Mapping[str, str] | None,
        body: bytes | None,
        accept: Collection[int],
        expect: Expect,
        kind: RequestKind,
    ) -> _Request:
        source = bucket.split(".", 1)[0]
        policy = self._policies.get(source)
        if policy is None:
            raise ValueError(f"no request policy for source {source!r} (bucket {bucket!r})")
        try:
            target = _request_url(url, params)
        except httpx.InvalidURL as exc:
            raise SourceError(source, "invalid request URL") from exc
        merged = {name.lower(): value for name, value in policy.extra_headers.items()}
        merged.update({name.lower(): value for name, value in (headers or {}).items()})
        if body is not None:
            merged.setdefault("content-type", "application/json")
        return _Request(
            method=method,
            bucket=bucket,
            source=source,
            policy=policy,
            url=target,
            safe_url=_redact_url(target),
            headers=merged,
            body=body,
            accept=frozenset(accept),
            expect=expect,
            kind=kind,
            secrets=self._secrets_for(target, merged),
        )

    async def _perform(self, request: _Request, *, use_cache: bool) -> HttpResponse:
        stats = self._stats_for(request.source)
        key = self._cache_key(request) if use_cache else None
        if key is not None:
            cached = self._read_cache(key, request)
            if cached is not None:
                stats.cache_hits += 1
                return self._serve_cached(request, cached, stats)
        if self._settings.offline:
            raise SourceUnavailable(request.source, "offline, and the response is not cached")
        response = await self._fetch(request, stats)
        if key is not None:
            self._write_cache(key, request, response)
        return response

    async def _fetch(self, request: _Request, stats: SourceStats) -> HttpResponse:
        """Send ``request`` until it succeeds, fails for good, or retries run out."""
        breaker = self._breaker(request.source)
        attempt = 0
        sent = False
        try:
            while True:
                # Refuse before queueing for a slot, then ask again right before sending: the
                # breaker may have opened while we waited, and a half-open breaker hands its one
                # trial to the request that is actually about to go out.
                refusal = breaker._refusal()
                if refusal is not None:
                    raise SourceUnavailable(request.source, refusal)
                async with self._limiter.slot(request.bucket):
                    refusal = breaker.check()
                    if refusal is not None:
                        raise SourceUnavailable(request.source, refusal)
                    stats.requests += 1
                    sent = True
                    outcome = await self._attempt(request, attempt)
                if isinstance(outcome, HttpResponse):
                    return outcome
                await self._sleep(outcome)
                attempt += 1
        except SourceError:
            if sent:
                stats.errors += 1
            raise

    async def _attempt(self, request: _Request, attempt: int) -> HttpResponse | float:
        """Send once. Returns the response to hand back, or the delay before the next attempt."""
        started = self._clock()
        try:
            raw = await self._client.send(self._build(request))
        except _RETRYABLE_ERRORS as exc:
            self._log_failure(request, started, exc)
            if isinstance(exc, httpx.TimeoutException):
                why = "timed out"
            else:
                why = f"connection failed ({type(exc).__name__})"
            return self._retry_or_raise(request, attempt, why, retry_after=None, throttled=False)
        except httpx.HTTPError as exc:
            self._log_failure(request, started, exc)
            raise SourceError(request.source, f"request failed ({type(exc).__name__})") from exc
        response = _to_response(raw, request.safe_url)
        logger.debug(
            "%s %s %s -> %d in %d ms",
            request.method,
            request.bucket,
            request.safe_url,
            response.status,
            self._elapsed_ms(started),
        )
        return self._classify(request, response, attempt)

    def _classify(
        self, request: _Request, response: HttpResponse, attempt: int
    ) -> HttpResponse | float:
        status = response.status
        source = request.source
        if status == 202 or (
            response.ok and not _body_matches(request.expect, response.text, response.headers)
        ):
            raise SourceUnavailable(source, self._trip(source, _NON_DATA_PAGE, None))
        if status in (401, 403):
            reason = f"access refused (HTTP {status})"
            raise SourceUnavailable(source, self._trip(source, reason, None))
        retryable = _is_retryable(status)
        if status in request.accept:
            if retryable:
                self._record_failure(source, f"HTTP {status}")
            else:
                self._record_success(source)
            return response
        if not retryable:
            self._record_success(source)
            raise SourceError(source, _status_message(status))
        return self._retry_or_raise(
            request,
            attempt,
            f"HTTP {status}",
            retry_after=response.headers.get("retry-after"),
            throttled=status == 429,
        )

    def _retry_or_raise(
        self,
        request: _Request,
        attempt: int,
        why: str,
        *,
        retry_after: str | None,
        throttled: bool,
    ) -> float:
        """Record a failed attempt and return how long to wait before the next one, or raise."""
        source = request.source
        wait = parse_retry_after(retry_after)
        if wait is not None and wait > self._settings.max_retry_wait:
            reason = f"{why}, asked to wait {_duration(wait)}"
            raise SourceUnavailable(source, self._trip(source, reason, wait))
        self._record_failure(source, why)
        refusal = self._breaker(source)._refusal()
        if refusal is not None:
            raise SourceUnavailable(source, refusal)
        delay = wait if wait is not None else backoff_delay(attempt, rng=self._rng)
        if throttled or wait is not None:
            # The server asked for room: hold back every request to it, not just this one.
            self._limiter.pause(source, delay)
        if attempt >= request.policy.max_retries:
            raise SourceError(source, f"{why} after {_attempts(attempt + 1)}")
        logger.debug(
            "%s: %s; retry %d of %d in %.1f s",
            source,
            why,
            attempt + 1,
            request.policy.max_retries,
            delay,
        )
        return delay

    def _trip(self, source: str, reason: str, seconds: float | None) -> str:
        """Open the source's breaker on purpose; returns the reason now in force."""
        breaker = self._breaker(source)
        before = breaker._refusal()
        breaker.trip(reason, seconds)
        after = breaker._refusal()
        self._note_refusal(source, before, after)
        return after or reason

    def _record_failure(self, source: str, why: str) -> None:
        breaker = self._breaker(source)
        before = breaker._refusal()
        breaker.record_failure(why)
        self._note_refusal(source, before, breaker._refusal())

    def _record_success(self, source: str) -> None:
        breaker = self._breaker(source)
        trial = breaker.state == "half_open"
        breaker.record_success()
        if trial and breaker.state == "closed":
            logger.info("%s is answering again", _label(source))

    def _note_refusal(self, source: str, before: str | None, after: str | None) -> None:
        if after is not None and after != before:
            self._stats_for(source).unavailable = after
            logger.warning("%s is unavailable: %s", _label(source), after)

    def _cache_key(self, request: _Request) -> str | None:
        if self._cache is None:
            return None
        return cache_key(request.method, str(request.url), None, request.headers, request.body)

    def _read_cache(self, key: str, request: _Request) -> CachedResponse | None:
        if self._cache is None:
            return None
        # Called on the event loop on purpose: a primary-key lookup in a WAL database takes well
        # under a millisecond, less than handing it to a worker thread would cost. Offline, an
        # expired answer is still better than none.
        try:
            cached = self._cache.get(key, allow_expired=self._settings.offline)
        except CiteVetError as exc:
            self._drop_cache(exc)
            return None
        if cached is None:
            return None
        if cached.status == 200 and not _body_matches(request.expect, cached.text, cached.headers):
            # Stored for a request that expected another kind of body: not an answer to this one.
            return None
        return cached

    def _serve_cached(
        self, request: _Request, cached: CachedResponse, stats: SourceStats
    ) -> HttpResponse:
        logger.debug(
            "%s %s %s -> %d (%s)",
            request.method,
            request.bucket,
            request.safe_url,
            cached.status,
            "cached, expired" if cached.expired else "cached",
        )
        if cached.status not in request.accept:
            stats.errors += 1
            raise SourceError(request.source, _status_message(cached.status))
        return HttpResponse(
            status=cached.status,
            url=cached.url,
            text=cached.text,
            headers=dict(cached.headers),
            from_cache=True,
        )

    def _write_cache(self, key: str, request: _Request, response: HttpResponse) -> None:
        if self._cache is None or response.status not in _CACHED_STATUSES:
            return
        policy = request.policy
        if response.status != 200:
            ttl = policy.ttl_miss
        elif request.kind == "search":
            ttl = policy.ttl_search
        else:
            ttl = policy.ttl_hit
        stored = response
        if request.secrets:
            stored = dataclasses.replace(response, text=_scrub(response.text, request.secrets))
        try:
            self._cache.put(key, stored, ttl)
        except CiteVetError as exc:
            self._drop_cache(exc)

    def _drop_cache(self, exc: CiteVetError) -> None:
        logger.warning("HTTP cache disabled for the rest of the run: %s", exc)
        self._cache = None

    def _build(self, request: _Request) -> httpx.Request:
        return self._client.build_request(
            request.method,
            request.url,
            headers=request.headers,
            content=request.body,
            timeout=_timeout(request.policy.timeout),
        )

    def _breaker(self, source: str) -> CircuitBreaker:
        breaker = self._breakers.get(source)
        if breaker is None:
            breaker = CircuitBreaker(clock=self._clock)
            self._breakers[source] = breaker
        return breaker

    def _stats_for(self, source: str) -> SourceStats:
        stats = self._stats.get(source)
        if stats is None:
            stats = SourceStats()
            self._stats[source] = stats
        return stats

    def _secrets_for(self, url: httpx.URL, headers: Mapping[str, str]) -> tuple[str, ...]:
        values = set(self._settings_secrets)
        values.update(value for name, value in url.params.multi_items() if _is_credential(name))
        values.update(value for name, value in headers.items() if name in _CREDENTIAL_HEADERS)
        if url.password:
            values.add(url.password)
        forms = {
            form
            for value in values
            if len(value) >= _MIN_SECRET_LENGTH
            for form in (value, quote(value, safe=""), quote_plus(value))
        }
        # Longest first, so a secret that contains another is replaced whole.
        return tuple(sorted(forms, key=len, reverse=True))

    def _log_failure(self, request: _Request, started: float, exc: Exception) -> None:
        logger.debug(
            "%s %s %s failed after %d ms: %s",
            request.method,
            request.bucket,
            request.safe_url,
            self._elapsed_ms(started),
            _scrub(f"{type(exc).__name__}: {exc}", request.secrets),
        )

    def _elapsed_ms(self, started: float) -> int:
        return round((self._clock() - started) * 1000)


def _timeout(seconds: float) -> httpx.Timeout:
    return httpx.Timeout(seconds, connect=min(_CONNECT_TIMEOUT, seconds))


def _settings_secrets(settings: Settings) -> frozenset[str]:
    values = {settings.contact_email}
    for key in (settings.openalex_api_key, settings.semantic_scholar_api_key):
        if key is not None:
            values.add(key.get_secret_value())
    return frozenset(value for value in values if value)


def _scrub(text: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        text = text.replace(secret, "***")
    return text


def _to_response(raw: httpx.Response, url: str) -> HttpResponse:
    return HttpResponse(
        status=raw.status_code,
        url=url,
        text=raw.text.removeprefix("\ufeff"),
        headers={name.lower(): value for name, value in raw.headers.items()},
    )


def _body_matches(expect: Expect, text: str, headers: Mapping[str, str]) -> bool:
    """Whether a 2xx body is the kind of document the caller asked for.

    A bot check or error page served with a success status is HTML, so anything that looks like
    HTML fails both ``json`` and ``xml``.
    """
    if expect == "any":
        return True
    content_type = headers.get("content-type", "").lower()
    head = text.lstrip()[:200].lower()
    if "html" in content_type or head.startswith(("<!doctype html", "<html")):
        return False
    if expect == "xml":
        return head.startswith("<")
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _is_retryable(status: int) -> bool:
    return status in RETRY_STATUSES or 500 <= status <= 599


def _status_message(status: int) -> str:
    if 300 <= status < 400:
        return f"HTTP {status} (redirects are not followed)"
    return f"HTTP {status}"


def _attempts(count: int) -> str:
    return f"{count} attempt" if count == 1 else f"{count} attempts"


def _duration(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 2 * 3600:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _label(source: str) -> str:
    return SOURCE_LABELS.get(source, source)
