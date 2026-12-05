from __future__ import annotations

import os
import sqlite3
import stat
import zlib
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from citevet.config import DAY, Settings
from citevet.errors import CiteVetError
from citevet.llm.cache import TTL, LLMCache, cache_key, llm_cache_path

MODEL = "openai/gpt-oss-20b"
SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}}}
MESSAGES = [
    {"role": "system", "content": "Read references."},
    {"role": "user", "content": "1. PRIVATE-PROMPT-MARKER Smith, J. (2020). A title."},
]


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def test_answers_are_kept_thirty_days() -> None:
    assert TTL == 30 * DAY


def test_the_key_covers_the_model_the_messages_and_the_schema() -> None:
    key = cache_key(MODEL, MESSAGES, SCHEMA)
    assert key == cache_key(MODEL, [dict(m) for m in MESSAGES], dict(reversed(SCHEMA.items())))
    assert len(key) == 64
    assert key != cache_key("openai/gpt-oss-120b", MESSAGES, SCHEMA)
    assert key != cache_key(MODEL, MESSAGES[:1], SCHEMA)
    assert key != cache_key(MODEL, MESSAGES, {"type": "object"})


def test_an_answer_comes_back_until_it_expires(tmp_path: Path) -> None:
    clock = Clock()
    cache = LLMCache(tmp_path / "llm.sqlite3", clock=clock)
    key = cache_key(MODEL, MESSAGES, SCHEMA)
    assert cache.get(key) is None
    cache.put(key, MODEL, {"title": "A title"})
    assert cache.get(key) == {"title": "A title"}
    clock.now += TTL - 1
    assert cache.get(key) == {"title": "A title"}
    clock.now += 2
    assert cache.get(key) is None
    cache.close()


def test_expired_answers_are_deleted_on_opening(tmp_path: Path) -> None:
    path = tmp_path / "llm.sqlite3"
    clock = Clock()
    cache = LLMCache(path, clock=clock)
    cache.put("k", MODEL, {"title": "A title"})
    cache.close()
    clock.now += TTL + 1
    LLMCache(path, clock=clock).close()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT count(*) FROM answers").fetchone() == (0,)


def test_the_file_holds_answers_but_never_the_prompt(tmp_path: Path) -> None:
    path = tmp_path / "llm.sqlite3"
    cache = LLMCache(path)
    cache.put(cache_key(MODEL, MESSAGES, SCHEMA), MODEL, {"title": "A title"})
    cache.close()
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute("SELECT key, model, body FROM answers").fetchall()
    stored = " ".join(
        f"{key} {model} {zlib.decompress(body).decode()}" for key, model, body in rows
    )
    assert "A title" in stored
    assert "PRIVATE-PROMPT-MARKER" not in stored
    assert b"PRIVATE-PROMPT-MARKER" not in path.read_bytes()


def test_a_damaged_answer_is_dropped(tmp_path: Path) -> None:
    path = tmp_path / "llm.sqlite3"
    cache = LLMCache(path)
    cache.put("k", MODEL, {"title": "A title"})
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE answers SET body = ?", (b"not zlib",))
        conn.commit()
    assert cache.get("k") is None
    assert cache.clear() == 0
    cache.close()


def test_clear_reports_how_many_answers_it_removed(tmp_path: Path) -> None:
    cache = LLMCache(tmp_path / "llm.sqlite3")
    cache.put("a", MODEL, {"x": 1})
    cache.put("b", MODEL, {"x": 2})
    assert cache.clear() == 2
    assert cache.get("a") is None
    cache.close()


def test_a_database_holding_something_else_is_refused_untouched(tmp_path: Path) -> None:
    path = tmp_path / "other.sqlite3"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE notes (body TEXT)")
        conn.commit()
    with pytest.raises(CiteVetError, match="not a CiteVet language-model cache"):
        LLMCache(path)
    with closing(sqlite3.connect(path)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    assert tables == {"notes"}


def test_settings_place_the_cache_next_to_the_http_cache(settings: Settings) -> None:
    cache = LLMCache.from_settings(settings)
    assert cache is not None
    cache.close()
    assert llm_cache_path(settings) == settings.cache_path.with_name("llm-cache.sqlite3")
    assert llm_cache_path(settings).exists()


def test_no_cache_when_caching_is_off(settings: Settings) -> None:
    assert LLMCache.from_settings(settings.model_copy(update={"use_cache": False})) is None


def test_an_unusable_cache_file_means_no_cache(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    path = llm_cache_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"this is not a database at all, just some bytes" * 100)
    assert LLMCache.from_settings(settings) is None
    assert "cache disabled" in caplog.text


@pytest.fixture
def usual_umask() -> Iterator[None]:
    """The umask most systems start with (0022), under which new files are world-readable."""
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
@pytest.mark.usefixtures("usual_umask")
def test_the_cache_is_readable_by_its_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "citevet" / "llm-cache.sqlite3"
    cache = LLMCache(path)
    cache.put(cache_key(MODEL, MESSAGES, SCHEMA), MODEL, {"title": "A title"})
    assert _mode(path.parent) == 0o700
    files = sorted(path.parent.iterdir())
    assert path in files
    assert {file.name: _mode(file) for file in files} == {file.name: 0o600 for file in files}
    cache.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
@pytest.mark.usefixtures("usual_umask")
def test_an_existing_folder_and_file_keep_their_permissions(tmp_path: Path) -> None:
    folder = tmp_path / "shared"
    folder.mkdir(mode=0o755)
    path = folder / "llm-cache.sqlite3"
    LLMCache(path).close()
    assert _mode(folder) == 0o755
    path.chmod(0o640)
    LLMCache(path).close()
    assert _mode(path) == 0o640
