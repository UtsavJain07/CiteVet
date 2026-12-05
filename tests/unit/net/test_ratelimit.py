from __future__ import annotations

import asyncio
import itertools
from collections.abc import Mapping

import pytest
from unit.net.fake_time import FakeTime

from citevet.config import BucketPolicy, SourcePolicy
from citevet.net.ratelimit import RateLimiter, TokenBucket


def gaps(times: list[float]) -> list[float]:
    return [later - earlier for earlier, later in itertools.pairwise(times)]


def limiter_for(
    clock: FakeTime, buckets: Mapping[str, BucketPolicy], *, concurrency: int = 1
) -> RateLimiter:
    policies = {"src": SourcePolicy(concurrency=concurrency, buckets=buckets)}
    return RateLimiter(policies, clock=clock, sleep=clock.sleep)


async def send_through(
    limiter: RateLimiter, bucket: str, clock: FakeTime, log: list[float]
) -> None:
    async with limiter.slot(bucket):
        log.append(clock.elapsed)


async def test_bucket_allows_a_burst_then_spaces_calls_at_the_rate() -> None:
    clock = FakeTime()
    bucket = TokenBucket(2.0, burst=3, clock=clock, sleep=clock.sleep)
    times = []
    for _ in range(6):
        await bucket.acquire()
        times.append(clock.elapsed)
    assert times == pytest.approx([0.0, 0.0, 0.0, 0.5, 1.0, 1.5])


async def test_bucket_refills_only_up_to_the_burst() -> None:
    clock = FakeTime()
    bucket = TokenBucket(1.0, burst=2, clock=clock, sleep=clock.sleep)
    await bucket.acquire()
    await bucket.acquire()
    clock.advance(100)
    times = []
    for _ in range(3):
        await bucket.acquire()
        times.append(clock.elapsed)
    assert times == pytest.approx([100.0, 100.0, 101.0])


async def test_bucket_never_exceeds_burst_plus_rate_in_any_window() -> None:
    clock = FakeTime()
    rate, burst = 5.0, 2
    bucket = TokenBucket(rate, burst=burst, clock=clock, sleep=clock.sleep)
    times = []
    for index in range(60):
        await bucket.acquire()
        times.append(clock.elapsed)
        if index % 7 == 0:
            clock.advance(0.13)
    for first in range(len(times)):
        for last in range(first, len(times)):
            window = times[last] - times[first]
            assert last - first + 1 <= burst + rate * window + 1e-9


async def test_bucket_serves_waiters_in_arrival_order() -> None:
    clock = FakeTime()
    bucket = TokenBucket(1.0, clock=clock, sleep=clock.sleep)
    order: list[int] = []

    async def take(index: int) -> None:
        await bucket.acquire()
        order.append(index)

    await asyncio.gather(*(take(index) for index in range(6)))
    assert order == list(range(6))
    assert clock.sleeps == pytest.approx([1.0] * 5)
    assert clock.elapsed == pytest.approx(5.0)


async def test_bucket_does_not_spin_when_the_clock_stands_still() -> None:
    naps: list[float] = []

    async def no_sleep(seconds: float) -> None:
        naps.append(seconds)

    bucket = TokenBucket(1.0, clock=lambda: 0.0, sleep=no_sleep)
    for _ in range(3):
        await bucket.acquire()
    assert len(naps) == 2


async def test_a_cancelled_waiter_leaves_its_token_behind() -> None:
    clock = FakeTime()
    gate = asyncio.Event()

    async def stuck(seconds: float) -> None:
        clock.sleeps.append(seconds)
        await gate.wait()

    bucket = TokenBucket(1.0, clock=clock, sleep=stuck)
    await bucket.acquire()
    waiter = asyncio.create_task(bucket.acquire())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    clock.advance(1.0)
    await bucket.acquire()
    assert clock.sleeps == [1.0]


def test_bucket_rejects_nonsense_settings() -> None:
    with pytest.raises(ValueError, match="rate"):
        TokenBucket(0)
    with pytest.raises(ValueError, match="burst"):
        TokenBucket(1.0, burst=0)


async def test_slots_space_requests_in_one_bucket() -> None:
    clock = FakeTime()
    limiter = limiter_for(clock, {"src": BucketPolicy(rate=1.0)})
    sent: list[float] = []
    await asyncio.gather(*(send_through(limiter, "src", clock, sent) for _ in range(4)))
    assert gaps(sent) == pytest.approx([1.0, 1.0, 1.0])


async def test_named_buckets_are_independent_and_unlisted_names_share_the_source_bucket() -> None:
    clock = FakeTime()
    limiter = limiter_for(
        clock, {"src": BucketPolicy(rate=1.0), "src.search": BucketPolicy(rate=0.5)}
    )
    sent: list[float] = []
    await send_through(limiter, "src.search", clock, sent)
    await send_through(limiter, "src", clock, sent)
    await send_through(limiter, "src.lookup", clock, sent)
    await send_through(limiter, "src.search", clock, sent)
    assert sent == pytest.approx([0.0, 0.0, 1.0, 2.0])


async def test_spacing_counts_from_send_time_not_queue_time() -> None:
    clock = FakeTime()
    limiter = limiter_for(clock, {"src": BucketPolicy(rate=1.0)})
    sent: list[float] = []

    async def slow_request() -> None:
        async with limiter.slot("src"):
            sent.append(clock.elapsed)
            await clock.sleep(5.0)

    # Two requests queue behind a slow one. Had they taken tokens while queueing, both would
    # go out back to back the moment the slow request finished.
    await asyncio.gather(
        slow_request(),
        send_through(limiter, "src", clock, sent),
        send_through(limiter, "src", clock, sent),
    )
    assert sent == pytest.approx([0.0, 5.0, 6.0])


async def test_concurrency_is_capped_per_source_across_buckets() -> None:
    clock = FakeTime()
    policies = {
        "src": SourcePolicy(
            concurrency=2,
            buckets={"src": BucketPolicy(rate=100.0, burst=10), "src.a": BucketPolicy(100.0, 10)},
        ),
        "other": SourcePolicy(concurrency=1, buckets={"other": BucketPolicy(rate=100.0)}),
    }
    limiter = RateLimiter(policies, clock=clock, sleep=clock.sleep)
    release = asyncio.Event()
    active = {"src": 0, "other": 0}
    peak = {"src": 0, "other": 0}

    async def hold(bucket: str) -> None:
        source = bucket.split(".")[0]
        async with limiter.slot(bucket):
            active[source] += 1
            peak[source] = max(peak[source], active[source])
            await release.wait()
            active[source] -= 1

    tasks = [asyncio.create_task(hold("src.a" if n % 2 else "src")) for n in range(6)]
    tasks.append(asyncio.create_task(hold("other")))
    for _ in range(10):
        await asyncio.sleep(0)
    assert active == {"src": 2, "other": 1}
    release.set()
    await asyncio.gather(*tasks)
    assert peak == {"src": 2, "other": 1}


async def test_pause_holds_back_later_requests() -> None:
    clock = FakeTime()
    limiter = limiter_for(clock, {"src": BucketPolicy(rate=10.0)})
    sent: list[float] = []
    limiter.pause("src", 5.0)
    await send_through(limiter, "src", clock, sent)
    assert sent == pytest.approx([5.0])
    assert clock.sleeps == pytest.approx([5.0])


async def test_a_pause_never_shortens_an_earlier_one() -> None:
    clock = FakeTime()
    limiter = limiter_for(clock, {"src": BucketPolicy(rate=10.0)})
    sent: list[float] = []
    limiter.pause("src", 10.0)
    limiter.pause("src", 2.0)
    limiter.pause("src", -3.0)
    await send_through(limiter, "src", clock, sent)
    assert sent == pytest.approx([10.0])


async def test_a_pause_that_starts_while_waiting_for_a_token_is_respected() -> None:
    clock = FakeTime()
    limiter = limiter_for(clock, {"src": BucketPolicy(rate=1.0)}, concurrency=2)
    sent: list[float] = []
    await send_through(limiter, "src", clock, sent)

    def another_request_got_429(seconds: float) -> None:
        clock.on_sleep = None
        limiter.pause("src", 5.0)

    clock.on_sleep = another_request_got_429
    await send_through(limiter, "src", clock, sent)
    assert sent == pytest.approx([0.0, 5.0])
    assert clock.sleeps == pytest.approx([1.0, 4.0])


async def test_pauses_are_per_source() -> None:
    clock = FakeTime()
    policies = {
        "src": SourcePolicy(concurrency=1, buckets={"src": BucketPolicy(rate=10.0)}),
        "other": SourcePolicy(concurrency=1, buckets={"other": BucketPolicy(rate=10.0)}),
    }
    limiter = RateLimiter(policies, clock=clock, sleep=clock.sleep)
    sent: list[float] = []
    limiter.pause("src", 30.0)
    await send_through(limiter, "other", clock, sent)
    assert sent == [0.0]


async def test_unknown_sources_and_buckets_are_rejected() -> None:
    clock = FakeTime()
    limiter = limiter_for(clock, {"src.search": BucketPolicy(rate=1.0)})
    with pytest.raises(ValueError, match="no request policy for source 'nope'"):
        await send_through(limiter, "nope.search", clock, [])
    with pytest.raises(ValueError, match=r"no rate limit configured for bucket 'src\.lookup'"):
        await send_through(limiter, "src.lookup", clock, [])


async def test_a_policy_without_concurrency_is_rejected_rather_than_hanging() -> None:
    clock = FakeTime()
    limiter = limiter_for(clock, {"src": BucketPolicy(rate=1.0)}, concurrency=0)
    with pytest.raises(ValueError, match="concurrency for source 'src' must be at least 1"):
        await send_through(limiter, "src", clock, [])
