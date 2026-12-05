"""A cache of language-model answers in SQLite, keyed by what was asked.

The key is a SHA-256 over the model, the messages and the response schema: the same references
sent to the same model with the same instructions are answered from disk for :data:`TTL`
seconds, at no cost to the daily budget.

What is stored is the answers: the JSON objects the model returned, which hold what it read
from the user's references (titles, author names, years, venues) and the model's name. The
prompts are never written down, nor is the API key; the hash in the key cannot be turned back
into the prompt. The folder holding the file is created readable by its owner only (0700), and
so is the file (0600), with the journal files SQLite keeps beside it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from citevet.config import DAY, Settings
from citevet.errors import CiteVetError

__all__ = ["TTL", "LLMCache", "cache_key", "create_private_file", "llm_cache_path"]

logger = logging.getLogger(__name__)

TTL = 30 * DAY
"""Seconds an answer is kept."""

_BUSY_TIMEOUT = 5.0
_SCHEMA_VERSION = 1
_COLUMNS = frozenset({"key", "model", "body", "stored_at", "expires_at"})
_SCHEMA = f"""
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS answers (
    key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    body BLOB NOT NULL,
    stored_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS answers_expires_at ON answers (expires_at);
PRAGMA user_version = {_SCHEMA_VERSION};
COMMIT;
"""


def llm_cache_path(settings: Settings) -> Path:
    """Where answers are cached: next to the HTTP cache."""
    return settings.cache_path.with_name("llm-cache.sqlite3")


_PRIVATE_FOLDER = 0o700
_PRIVATE_FILE = 0o600


def create_private_file(path: Path) -> None:
    """Create the empty file ``path`` for its owner only (0600), in a folder created 0700.

    An existing file or folder is left as it is. SQLite opens an empty file as a new database
    and gives the journal files it creates beside it the database file's permissions. Raises
    :class:`OSError`.
    """
    path.parent.mkdir(mode=_PRIVATE_FOLDER, parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, _PRIVATE_FILE)
    except FileExistsError:
        return
    os.close(descriptor)


def cache_key(model: str, messages: Sequence[Mapping[str, str]], schema: Mapping[str, Any]) -> str:
    """SHA-256 over the model, the messages and the response schema, in a stable encoding."""
    material = json.dumps(
        [model, [dict(message) for message in messages], schema],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class LLMCache:
    """Answers kept in one SQLite file shared by every run on the machine.

    Bodies are zlib-compressed JSON. Expired answers are never returned and are deleted when
    the cache is opened. A database that holds anything else is refused before anything in it
    changes; every failure raises :class:`~citevet.errors.CiteVetError` with the path.
    """

    def __init__(
        self, path: str | Path, *, ttl: float = TTL, clock: Callable[[], float] = time.time
    ) -> None:
        self._path = Path(path)
        self._ttl = ttl
        self._clock = clock
        self._lock = threading.Lock()
        self._conn = _connect(self._path, clock())

    @classmethod
    def from_settings(cls, settings: Settings) -> LLMCache | None:
        """The cache next to the HTTP cache, or ``None`` when caching is off or it cannot be
        opened (with a warning)."""
        if not settings.use_cache:
            return None
        try:
            return cls(llm_cache_path(settings))
        except CiteVetError as exc:
            logger.warning("language-model answer cache disabled: %s", exc)
            return None

    def get(self, key: str) -> dict[str, Any] | None:
        """The answer stored under ``key``, or ``None`` when there is none or it expired."""
        with self._lock:
            row = self._run(
                "read", "SELECT body, expires_at FROM answers WHERE key = ?", (key,)
            ).fetchone()
            if row is None or row[1] <= self._clock():
                return None
            answer = _decode(row[0])
            if answer is None:
                self._run("delete", "DELETE FROM answers WHERE key = ?", (key,))
            return answer

    def put(self, key: str, model: str, answer: Mapping[str, Any]) -> None:
        """Store ``answer`` (given by ``model``) under ``key``."""
        now = self._clock()
        body = zlib.compress(json.dumps(answer, ensure_ascii=False).encode("utf-8"))
        with self._lock:
            self._run(
                "write",
                "INSERT OR REPLACE INTO answers (key, model, body, stored_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (key, model, body, now, now + self._ttl),
            )

    def clear(self) -> int:
        """Delete every answer and return how many there were."""
        with self._lock:
            return int(self._run("clear", "DELETE FROM answers", ()).rowcount)

    def close(self) -> None:
        """Close the database file. Safe to call more than once."""
        with self._lock:
            self._conn.close()

    def _run(self, action: str, sql: str, params: tuple[Any, ...]) -> sqlite3.Cursor:
        try:
            return self._conn.execute(sql, params)
        except sqlite3.Error as exc:
            raise CiteVetError(
                f"language-model cache {action} failed ({self._path}): {exc}"
            ) from exc


def _connect(path: Path, now: float) -> sqlite3.Connection:
    try:
        create_private_file(path)
        conn = sqlite3.connect(
            path, timeout=_BUSY_TIMEOUT, isolation_level=None, check_same_thread=False
        )
    except (OSError, sqlite3.Error) as exc:
        raise CiteVetError(f"cannot open the language-model cache at {path}: {exc}") from exc
    try:
        new = _needs_schema(conn, path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        if new:
            conn.executescript(_SCHEMA)
        conn.execute("DELETE FROM answers WHERE expires_at <= ?", (now,))
    except CiteVetError:
        conn.close()
        raise
    except sqlite3.Error as exc:
        conn.close()
        raise CiteVetError(f"cannot use the language-model cache at {path}: {exc}") from exc
    return conn


def _needs_schema(conn: sqlite3.Connection, path: Path) -> bool:
    """Whether the database is empty and must be set up; refuses one that holds other data."""
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    names = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    tables = {str(name) for (name,) in names if not str(name).lower().startswith("sqlite_")}
    if not tables:
        if version == 0:
            return True
        raise CiteVetError(f"{path} is not a CiteVet language-model cache")
    columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(answers)")}
    if tables != {"answers"} or columns != _COLUMNS or version not in (0, _SCHEMA_VERSION):
        raise CiteVetError(f"{path} is not a CiteVet language-model cache")
    return version == 0


def _decode(body: bytes) -> dict[str, Any] | None:
    try:
        answer = json.loads(zlib.decompress(body).decode("utf-8"))
    except (zlib.error, UnicodeDecodeError, ValueError, TypeError):
        return None
    return answer if isinstance(answer, dict) else None
