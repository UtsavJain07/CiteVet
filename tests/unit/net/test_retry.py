from __future__ import annotations

import random
from datetime import UTC, datetime

import pytest

from citevet.net.retry import RETRY_STATUSES, backoff_delay, parse_retry_after

NOW = datetime(2026, 12, 4, 12, 0, 0, tzinfo=UTC)


class _EdgeRandom(random.Random):
    """Always draws the lowest or the highest value ``uniform`` can return."""

    def __init__(self, *, high: bool) -> None:
        super().__init__(0)
        self.high = high

    def uniform(self, a: float, b: float) -> float:
        return b if self.high else a


def test_retry_statuses_are_the_transient_ones() -> None:
    assert frozenset({429, 500, 502, 503, 504}) == RETRY_STATUSES


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("120", 120.0),
        ("  7 ", 7.0),
        ("0", 0.0),
        ("1.5", 1.5),
        ("-5", 0.0),
        ("Fri, 04 Dec 2026 12:00:30 GMT", 30.0),
        ("Friday, 04-Dec-26 12:01:00 GMT", 60.0),
        ("Fri Dec  4 12:00:10 2026", 10.0),
        ("Thu, 03 Dec 2026 12:00:00 GMT", 0.0),
    ],
)
def test_parse_retry_after_reads_seconds_and_dates(value: str, expected: float) -> None:
    assert parse_retry_after(value, now=NOW) == pytest.approx(expected)


@pytest.mark.parametrize(
    "value",
    [None, "", "   ", "soon", "nan", "inf", "-inf", "1 minute", "Fri, 99 Foo 2026 12:00:00 GMT"],
)
def test_parse_retry_after_rejects_junk(value: str | None) -> None:
    assert parse_retry_after(value, now=NOW) is None


def test_parse_retry_after_treats_a_naive_reference_time_as_utc() -> None:
    naive = datetime(2026, 12, 4, 12, 0, 0)
    assert parse_retry_after("Fri, 04 Dec 2026 12:00:45 GMT", now=naive) == pytest.approx(45.0)


def test_parse_retry_after_defaults_to_the_current_time() -> None:
    assert parse_retry_after("Thu, 01 Jan 1970 00:00:00 GMT") == 0.0
    future = parse_retry_after("Fri, 31 Dec 9999 23:59:59 GMT")
    assert future is not None
    assert future > 1e9


@pytest.mark.parametrize(
    ("attempt", "ceiling"),
    [(0, 1.0), (1, 2.0), (2, 4.0), (3, 8.0), (4, 16.0), (5, 30.0), (12, 30.0)],
)
def test_backoff_delay_waits_between_half_and_all_of_the_ceiling(
    attempt: int, ceiling: float
) -> None:
    rng = random.Random(attempt)
    delays = [backoff_delay(attempt, rng=rng) for _ in range(200)]
    assert all(ceiling / 2 <= delay <= ceiling for delay in delays)
    assert backoff_delay(attempt, rng=_EdgeRandom(high=False)) == pytest.approx(ceiling / 2)
    assert backoff_delay(attempt, rng=_EdgeRandom(high=True)) == pytest.approx(ceiling)


def test_backoff_delay_is_jittered() -> None:
    rng = random.Random(42)
    assert len({backoff_delay(2, rng=rng) for _ in range(20)}) > 1


def test_backoff_delay_respects_base_and_cap() -> None:
    low = _EdgeRandom(high=False)
    high = _EdgeRandom(high=True)
    assert backoff_delay(0, base=0.2, rng=high) == pytest.approx(0.2)
    assert backoff_delay(3, base=0.2, rng=high) == pytest.approx(1.6)
    assert backoff_delay(3, base=2.0, cap=5.0, rng=low) == pytest.approx(2.5)
    assert backoff_delay(3, base=2.0, cap=5.0, rng=high) == pytest.approx(5.0)


def test_backoff_delay_survives_extreme_attempts() -> None:
    assert 15.0 <= backoff_delay(100_000) <= 30.0
    assert backoff_delay(-3, rng=_EdgeRandom(high=True)) == pytest.approx(1.0)


def test_backoff_delay_works_without_an_rng() -> None:
    assert 2.0 <= backoff_delay(2) <= 4.0
