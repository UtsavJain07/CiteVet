"""What the web app caches between checks: deleted by age, and the language model's answers kept
in a folder of the app's own process."""

from __future__ import annotations

import dataclasses
import sqlite3
import stat
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from unit.web.support import app_client

from citevet.config import Settings
from citevet.llm.cache import LLMCache
from citevet.llm.client import GroqClient
from citevet.models import Report
from citevet.net.cache import SqliteCache
from citevet.net.types import HttpResponse
from citevet.web import app as web_app
from citevet.web.app import pipeline_checker
from citevet.web.caches import Caches
from citevet.web.jobs import CheckRequest

DAY = 24 * 3600.0


def store_lookup(path: Path, key: str, stored_at: float) -> None:
    cache = SqliteCache(path, clock=lambda: stored_at)
    try:
        response = HttpResponse(status=200, url=f"https://api.example.org/{key}", text="{}")
        cache.put(key, response, 30 * DAY)
    finally:
        cache.close()


def lookup_keys(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return [row[0] for row in conn.execute("SELECT key FROM responses ORDER BY key")]


def answer_keys(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return [row[0] for row in conn.execute("SELECT key FROM answers ORDER BY key")]


def test_lookups_are_deleted_once_they_reach_the_age_limit(settings: Settings) -> None:
    now = time.time()
    store_lookup(settings.cache_path, "old", now - 3600)
    store_lookup(settings.cache_path, "recent", now - 600)
    caches = Caches(settings, max_age=3540)
    try:
        caches.purge()
        assert lookup_keys(settings.cache_path) == ["recent"]
    finally:
        caches.close()


def test_nothing_is_cached_or_purged_when_caching_is_off(settings: Settings) -> None:
    caches = Caches(settings.model_copy(update={"use_cache": False}), max_age=0)
    caches.purge()
    caches.close()
    assert not settings.cache_path.exists()


def test_the_app_deletes_old_lookups_as_it_starts(core: Settings) -> None:
    store_lookup(core.cache_path, "yesterday", time.time() - DAY)
    store_lookup(core.cache_path, "just now", time.time())
    with app_client(core) as client:
        assert client.get("/healthz").status_code == 200
        assert lookup_keys(core.cache_path) == ["just now"]


async def test_language_model_answers_stay_in_a_private_folder_until_they_expire(
    settings: Settings,
) -> None:
    caches = Caches(settings, max_age=3600)
    async with caches.groq(settings.model_copy(update={"llm": True})):
        pass
    path = caches.answers_path
    assert path is not None
    assert path.parent != settings.cache_path.parent
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    now = time.time()
    for key, stored_at in (("old", now - 3700), ("recent", now - 60)):
        answers = LLMCache(path, ttl=3600, clock=lambda stored_at=stored_at: stored_at)
        answers.put(key, "model", {"title": "A reference someone checked"})
        answers.close()
    caches.purge()
    assert answer_keys(path) == ["recent"]
    caches.close()
    assert not path.parent.exists()


async def test_checks_with_the_language_model_use_the_private_answer_cache(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    async def fake_run(references: Any, **options: Any) -> Report:
        seen.update(options)
        return Report(version="0.4.0", created_at=datetime.now(UTC))

    monkeypatch.setattr(web_app, "run", fake_run)
    caches = Caches(settings, max_age=3600)
    check = pipeline_checker(settings, caches)
    request = CheckRequest(
        references=[], warnings=[], input_name="x", llm=True, on_result=lambda *_: None
    )
    await check(request)
    assert isinstance(seen["llm"], GroqClient)
    assert seen["settings"].llm is True
    assert caches.answers_path is not None
    assert caches.answers_path.exists()
    assert not settings.cache_path.with_name("llm-cache.sqlite3").exists()
    seen.clear()
    await check(dataclasses.replace(request, llm=False))
    assert "llm" not in seen
    assert seen["settings"].llm is False
    folder = caches.answers_path.parent
    caches.close()
    assert not folder.exists()
