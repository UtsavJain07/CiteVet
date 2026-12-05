from __future__ import annotations

import logging
import os
import sqlite3
import stat
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from citevet.config import Settings
from citevet.errors import LLMUnavailable
from citevet.llm.budget import (
    DAILY_REQUESTS,
    DAILY_TOKENS,
    LLMBudget,
    Usage,
    llm_budget_path,
)

SMALL = "openai/gpt-oss-20b"
LARGE = "openai/gpt-oss-120b"


class Clock:
    """Wall-clock seconds that a test sets by hand."""

    def __init__(self, moment: datetime) -> None:
        self.now = moment.timestamp()

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta.total_seconds()


NOON = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


def test_the_daily_caps_stay_under_groqs_free_tier() -> None:
    assert DAILY_REQUESTS == 900
    assert DAILY_TOKENS == 180_000


def test_the_run_cap_counts_every_request(tmp_path: Path) -> None:
    budget = LLMBudget(tmp_path / "usage.sqlite3", max_calls=2)
    budget.acquire(SMALL)
    budget.acquire(LARGE)
    with pytest.raises(LLMUnavailable, match="limit of 2"):
        budget.acquire(SMALL)
    assert budget.run_refusal() is not None
    assert budget.run == Usage(2, 0)
    budget.close()


def test_a_run_cap_of_zero_allows_nothing() -> None:
    with pytest.raises(LLMUnavailable):
        LLMBudget(None, max_calls=0).acquire(SMALL)


def test_daily_counts_are_shared_by_every_run_using_the_file(tmp_path: Path) -> None:
    path = tmp_path / "usage.sqlite3"
    clock = Clock(NOON)
    first = LLMBudget(path, max_calls=100, daily_requests=2, clock=clock)
    first.acquire(SMALL)
    first.acquire(SMALL)
    first.close()
    second = LLMBudget(path, max_calls=100, daily_requests=2, clock=clock)
    assert second.model_refusal(SMALL) == f"{SMALL} has used today's 2 requests"
    assert second.model_refusal(LARGE) is None
    with pytest.raises(LLMUnavailable, match="today's 2 requests"):
        second.acquire(SMALL)
    second.acquire(LARGE)
    assert second.today(SMALL) == Usage(2, 0)
    assert second.run == Usage(1, 0)
    second.close()


def test_tokens_have_their_own_daily_cap(tmp_path: Path) -> None:
    budget = LLMBudget(tmp_path / "usage.sqlite3", max_calls=100, clock=Clock(NOON))
    budget.acquire(SMALL)
    budget.add_tokens(SMALL, DAILY_TOKENS - 1)
    assert budget.model_refusal(SMALL) is None
    budget.add_tokens(SMALL, 1)
    assert budget.model_refusal(SMALL) == f"{SMALL} has used today's 180,000 tokens"
    assert budget.run == Usage(1, DAILY_TOKENS)
    budget.close()


def test_a_new_utc_day_starts_from_zero(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 12, 4, 23, 59, 30, tzinfo=UTC))
    budget = LLMBudget(tmp_path / "usage.sqlite3", max_calls=100, daily_requests=1, clock=clock)
    budget.acquire(SMALL)
    assert budget.model_refusal(SMALL) is not None
    clock.advance(timedelta(minutes=1))
    assert budget.model_refusal(SMALL) is None
    budget.acquire(SMALL)
    budget.close()


def test_counts_older_than_a_week_are_deleted_on_opening(tmp_path: Path) -> None:
    path = tmp_path / "usage.sqlite3"
    clock = Clock(NOON)
    budget = LLMBudget(path, max_calls=100, clock=clock)
    budget.acquire(SMALL)
    budget.close()
    clock.advance(timedelta(days=10))
    LLMBudget(path, max_calls=100, clock=clock).close()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT count(*) FROM usage").fetchone() == (0,)


def test_without_a_file_the_caps_still_hold_for_the_run() -> None:
    budget = LLMBudget(None, max_calls=100, daily_requests=1, daily_tokens=10)
    budget.acquire(SMALL)
    with pytest.raises(LLMUnavailable):
        budget.acquire(SMALL)
    budget.add_tokens(LARGE, 10)
    assert budget.model_refusal(LARGE) is not None


def test_a_file_that_is_not_a_usage_file_is_left_alone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "other.sqlite3"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE notes (body TEXT)")
        conn.commit()
    budget = LLMBudget(path, max_calls=100, daily_requests=1)
    assert "for this run only" in caplog.text
    budget.acquire(SMALL)
    with pytest.raises(LLMUnavailable):
        budget.acquire(SMALL)
    with closing(sqlite3.connect(path)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    assert tables == {"notes"}


def test_settings_place_the_file_next_to_the_http_cache(settings: Settings) -> None:
    budget = LLMBudget.from_settings(settings.model_copy(update={"max_llm_calls": 3}))
    assert llm_budget_path(settings).parent == settings.cache_path.parent
    for _ in range(3):
        budget.acquire(SMALL)
    with pytest.raises(LLMUnavailable):
        budget.acquire(SMALL)
    budget.close()
    assert llm_budget_path(settings).exists()


def test_closing_twice_is_harmless(caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    caplog.set_level(logging.WARNING)
    budget = LLMBudget(tmp_path / "usage.sqlite3", max_calls=1)
    budget.close()
    budget.close()
    assert not caplog.records


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_the_usage_file_is_readable_by_its_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "citevet" / "llm-usage.sqlite3"
    previous = os.umask(0o022)
    try:
        budget = LLMBudget(path, max_calls=5)
        budget.acquire(SMALL)
        budget.add_tokens(SMALL, 100)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    files = sorted(path.parent.iterdir())
    assert path in files
    assert {file.name: stat.S_IMODE(file.stat().st_mode) for file in files} == {
        file.name: 0o600 for file in files
    }
    budget.close()
