"""Client-side rate limits: token buckets per bucket name, concurrency caps per source."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager

from citevet.config import SourcePolicy

__all__ = ["RateLimiter", "TokenBucket"]

_Clock = Callable[[], float]
_Sleep = Callable[[float], Awaitable[None]]


class TokenBucket:
    """Hands out tokens at ``rate`` per second on average and at most ``burst`` back to back.

    Callers queue on a lock, so tokens go out in arrival order and only the caller at the head of
    the queue sleeps. The token is taken when :meth:`acquire` returns, so the spacing is measured
    between the moments callers proceed, not the moments they joined the queue.
    """

    def __init__(
        self,
        rate: float,
        burst: int = 1,
        *,
        clock: _Clock = time.monotonic,
        sleep: _Sleep = asyncio.sleep,
    ) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        if burst < 1:
            raise ValueError("burst must be at least 1")
        self._rate = rate
        self._burst = burst
        self._clock = clock
        self._sleep = sleep
        self._tokens = float(burst)
        self._updated = clock()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a token is available, then take it."""
        async with self._lock:
            self._refill()
            if self._tokens < 1:
                await self._sleep((1 - self._tokens) / self._rate)
                self._refill()
            # A sleep can end a hair early (event-loop granularity, float rounding). Taking the
            # token anyway leaves a tiny debt that delays the next caller by the same amount, so
            # the average rate still holds, and a clock that never advances cannot trap us here.
            self._tokens -= 1

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._updated)
        self._tokens = min(float(self._burst), self._tokens + elapsed * self._rate)
        self._updated = now


class RateLimiter:
    """Applies every source's :class:`~citevet.config.SourcePolicy` to outgoing requests.

    Each source gets one semaphore sized by its ``concurrency``; each bucket name gets one
    :class:`TokenBucket`. A bucket name the policy does not list (``crossref.other``) shares the
    bucket named after the source, so new endpoints cannot quietly double a source's rate. Both
    are created on first use.
    """

    def __init__(
        self,
        policies: Mapping[str, SourcePolicy],
        *,
        clock: _Clock = time.monotonic,
        sleep: _Sleep = asyncio.sleep,
    ) -> None:
        self._policies = policies
        self._clock = clock
        self._sleep = sleep
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._buckets: dict[str, TokenBucket] = {}
        self._paused_until: dict[str, float] = {}

    @asynccontextmanager
    async def slot(self, bucket: str) -> AsyncIterator[None]:
        """Hold one of the source's concurrency slots and a token from ``bucket``.

        The semaphore is taken first and the token last, right before the request goes out, so
        the bucket spaces out send times even when requests queue for a slot.
        """
        source = _source_of(bucket)
        semaphore = self._semaphore(source)
        tokens = self._bucket(bucket)
        async with semaphore:
            while True:
                await self._wait_out_pause(source)
                pause_seen = self._paused_until.get(source)
                await tokens.acquire()
                if not self._pause_began(source, pause_seen):
                    break
                # The source asked us to back off while we waited for the token: give the token
                # up and wait for the pause to end instead of sending into it.
            yield

    def pause(self, source: str, seconds: float) -> None:
        """Hold back every request to ``source`` not yet sent until ``seconds`` from now.

        A pause never shortens one already in force.
        """
        until = self._clock() + max(0.0, seconds)
        if until > self._paused_until.get(source, float("-inf")):
            self._paused_until[source] = until

    async def _wait_out_pause(self, source: str) -> None:
        while True:
            until = self._paused_until.get(source)
            if until is None:
                return
            remaining = until - self._clock()
            if remaining <= 0:
                return
            await self._sleep(remaining)
            if self._paused_until.get(source) == until:
                return

    def _pause_began(self, source: str, seen: float | None) -> bool:
        until = self._paused_until.get(source)
        return until is not None and until != seen and until > self._clock()

    def _semaphore(self, source: str) -> asyncio.Semaphore:
        semaphore = self._semaphores.get(source)
        if semaphore is None:
            concurrency = self._policy(source).concurrency
            if concurrency < 1:
                # A zero-sized semaphore would make every request wait forever.
                raise ValueError(f"concurrency for source {source!r} must be at least 1")
            semaphore = asyncio.Semaphore(concurrency)
            self._semaphores[source] = semaphore
        return semaphore

    def _bucket(self, name: str) -> TokenBucket:
        source = _source_of(name)
        policy = self._policy(source)
        key = name if name in policy.buckets else source
        bucket = self._buckets.get(key)
        if bucket is None:
            try:
                rule = policy.bucket(name)
            except KeyError:
                raise ValueError(f"no rate limit configured for bucket {name!r}") from None
            bucket = TokenBucket(rule.rate, rule.burst, clock=self._clock, sleep=self._sleep)
            self._buckets[key] = bucket
        return bucket

    def _policy(self, source: str) -> SourcePolicy:
        policy = self._policies.get(source)
        if policy is None:
            raise ValueError(f"no request policy for source {source!r}")
        return policy


def _source_of(bucket: str) -> str:
    return bucket.split(".", 1)[0]
