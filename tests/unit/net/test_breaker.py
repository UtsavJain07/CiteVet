from __future__ import annotations

import pytest
from unit.net.fake_time import FakeTime

from citevet.net.breaker import CircuitBreaker


@pytest.fixture
def clock() -> FakeTime:
    return FakeTime()


@pytest.fixture
def breaker(clock: FakeTime) -> CircuitBreaker:
    return CircuitBreaker(clock=clock)


def fail(breaker: CircuitBreaker, times: int, reason: str = "HTTP 503") -> None:
    for _ in range(times):
        breaker.record_failure(reason)


def test_a_new_breaker_is_closed(breaker: CircuitBreaker) -> None:
    assert breaker.state == "closed"
    assert breaker.check() is None


def test_opens_after_five_consecutive_failures(breaker: CircuitBreaker) -> None:
    fail(breaker, 4)
    assert breaker.state == "closed"
    assert breaker.check() is None
    breaker.record_failure("HTTP 503")
    assert breaker.state == "open"
    assert breaker.check() == "5 failures in a row (HTTP 503)"


def test_a_success_resets_the_failure_count(breaker: CircuitBreaker) -> None:
    fail(breaker, 4)
    breaker.record_success()
    fail(breaker, 4)
    assert breaker.state == "closed"
    breaker.record_failure("timed out")
    assert breaker.check() == "5 failures in a row (timed out)"


def test_half_open_lets_exactly_one_trial_through(breaker: CircuitBreaker, clock: FakeTime) -> None:
    fail(breaker, 5)
    clock.advance(59.9)
    assert breaker.state == "open"
    assert breaker.check() is not None
    clock.advance(0.1)
    assert breaker.state == "half_open"
    assert breaker.check() is None
    assert breaker.check() == "5 failures in a row (HTTP 503)"
    assert breaker.check() is not None
    breaker.record_success()
    assert breaker.state == "closed"
    assert breaker.check() is None
    assert breaker.check() is None


def test_a_failed_trial_opens_the_breaker_for_another_cooldown(
    breaker: CircuitBreaker, clock: FakeTime
) -> None:
    fail(breaker, 5)
    clock.advance(60)
    assert breaker.check() is None
    breaker.record_failure("timed out")
    assert breaker.state == "open"
    assert breaker.check() == "still failing after a pause (timed out)"
    clock.advance(59)
    assert breaker.check() is not None
    clock.advance(1)
    assert breaker.check() is None


def test_an_abandoned_trial_is_written_off_after_a_cooldown(
    breaker: CircuitBreaker, clock: FakeTime
) -> None:
    fail(breaker, 5)
    clock.advance(60)
    assert breaker.check() is None
    clock.advance(59)
    assert breaker.check() is not None
    clock.advance(1)
    assert breaker.check() is None


def test_results_that_arrive_while_open_are_ignored(
    breaker: CircuitBreaker, clock: FakeTime
) -> None:
    fail(breaker, 5)
    clock.advance(30)
    breaker.record_success()
    assert breaker.state == "open"
    fail(breaker, 3, "HTTP 500")
    clock.advance(30)
    assert breaker.state == "half_open"
    assert breaker.check() is None


def test_trip_for_the_rest_of_the_run(breaker: CircuitBreaker, clock: FakeTime) -> None:
    breaker.trip("access refused (HTTP 401)", None)
    clock.advance(10**9)
    breaker.record_success()
    breaker.record_failure("HTTP 503")
    assert breaker.state == "open"
    assert breaker.check() == "access refused (HTTP 401)"


def test_trip_for_a_while_then_probe(breaker: CircuitBreaker, clock: FakeTime) -> None:
    breaker.trip("asked to wait", 30)
    clock.advance(29.5)
    assert breaker.check() == "asked to wait"
    clock.advance(0.5)
    assert breaker.state == "half_open"
    assert breaker.check() is None
    assert breaker.check() == "asked to wait"
    breaker.record_success()
    assert breaker.state == "closed"


def test_the_longer_trip_wins(breaker: CircuitBreaker, clock: FakeTime) -> None:
    breaker.trip("long", 100)
    breaker.trip("short", 10)
    assert breaker.check() == "long"
    breaker.trip("longer", 200)
    assert breaker.check() == "longer"
    breaker.trip("for the run", None)
    breaker.trip("a week", 7 * 24 * 3600)
    clock.advance(10**7)
    assert breaker.check() == "for the run"


def test_a_trip_outlasting_a_cooldown_replaces_it(breaker: CircuitBreaker, clock: FakeTime) -> None:
    fail(breaker, 5)
    breaker.trip("short", 5)
    assert breaker.check() == "5 failures in a row (HTTP 503)"
    breaker.trip("asked to wait an hour", 3600)
    clock.advance(60)
    assert breaker.check() == "asked to wait an hour"


def test_a_trip_during_a_trial_takes_over(breaker: CircuitBreaker, clock: FakeTime) -> None:
    fail(breaker, 5)
    clock.advance(60)
    assert breaker.check() is None
    breaker.trip("access refused (HTTP 403)", None)
    clock.advance(10**6)
    assert breaker.state == "open"
    assert breaker.check() == "access refused (HTTP 403)"


def test_threshold_and_cooldown_are_configurable(clock: FakeTime) -> None:
    breaker = CircuitBreaker(failure_threshold=2, cooldown=5.0, clock=clock)
    fail(breaker, 2, "HTTP 502")
    assert breaker.check() == "2 failures in a row (HTTP 502)"
    clock.advance(5)
    assert breaker.check() is None


def test_rejects_nonsense_settings() -> None:
    with pytest.raises(ValueError, match="failure_threshold"):
        CircuitBreaker(failure_threshold=0)
    with pytest.raises(ValueError, match="cooldown"):
        CircuitBreaker(cooldown=-1)
