"""How many language-model requests and tokens a run, and a day, may use.

Groq's free tier gives each model 1,000 requests and 200,000 tokens a day. CiteVet stops
earlier, at :data:`DAILY_REQUESTS` requests or :data:`DAILY_TOKENS` tokens per model and UTC
day, so that other work on the same account keeps some room. The counts live in SQLite next to
the HTTP cache and are shared by every run on the machine; when that file cannot be used they
are kept for the run only. A run also stops after ``Settings.max_llm_calls`` requests. Answers
served from the cache cost nothing.

A request is counted when it is sent, whatever the answer, so concurrent callers can never
overshoot a cap; its tokens are added when the answer arrives.

The file holds counts per model and day, nothing from the user's documents. Like the answer
cache, it is created readable by its owner only (0600), in a folder created 0700.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from citevet.config import Settings
from citevet.errors import CiteVetError, LLMUnavailable
from citevet.llm.cache import create_private_file

__all__ = ["DAILY_REQUESTS", "DAILY_TOKENS", "LLMBudget", "Usage", "llm_budget_path"]

logger = logging.getLogger(__name__)

DAILY_REQUESTS = 900
"""Requests per model and UTC day (Groq's free tier allows 1,000)."""
DAILY_TOKENS = 180_000
"""Tokens per model and UTC day (Groq's free tier allows 200,000)."""

_BUSY_TIMEOUT = 5.0
_KEEP_DAYS = 8
_SCHEMA_VERSION = 1
_COLUMNS = frozenset({"day", "model", "requests", "tokens"})
_SCHEMA = f"""
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS usage (
    day TEXT NOT NULL,
    model TEXT NOT NULL,
    requests INTEGER NOT NULL,
    tokens INTEGER NOT NULL,
    PRIMARY KEY (day, model)
);
PRAGMA user_version = {_SCHEMA_VERSION};
COMMIT;
"""
_ADD = (
    "INSERT INTO usage (day, model, requests, tokens) VALUES (?, ?, ?, ?) "
    "ON CONFLICT (day, model) DO UPDATE SET requests = requests + excluded.requests, "
    "tokens = tokens + excluded.tokens"
)


def llm_budget_path(settings: Settings) -> Path:
    """Where the daily counts are kept: next to the HTTP cache."""
    return settings.cache_path.with_name("llm-usage.sqlite3")


@dataclass(frozen=True, slots=True)
class Usage:
    """Requests sent and tokens used."""

    requests: int = 0
    tokens: int = 0


class LLMBudget:
    """The per-run cap and the per-model daily caps on language-model requests.

    :meth:`acquire` counts a request before it is sent and raises
    :class:`~citevet.errors.LLMUnavailable` when a cap is reached; :meth:`add_tokens` records
    what an answer used.
    """

    def __init__(
        self,
        path: str | Path | None,
        *,
        max_calls: int,
        daily_requests: int = DAILY_REQUESTS,
        daily_tokens: int = DAILY_TOKENS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._max_calls = max_calls
        self._daily_requests = daily_requests
        self._daily_tokens = daily_tokens
        self._clock = clock
        self._lock = threading.Lock()
        self._run = Usage()
        self._memory: dict[tuple[str, str], Usage] = {}
        self._conn: sqlite3.Connection | None = None
        if path is not None:
            try:
                self._conn = _connect(Path(path), self._day(days_ago=_KEEP_DAYS))
            except CiteVetError as exc:
                logger.warning("daily language-model counts kept for this run only: %s", exc)

    @classmethod
    def from_settings(cls, settings: Settings) -> LLMBudget:
        """A budget with the run cap from ``settings`` and the counts next to the HTTP cache."""
        return cls(llm_budget_path(settings), max_calls=settings.max_llm_calls)

    @property
    def run(self) -> Usage:
        """Requests sent and tokens used by this run."""
        return self._run

    def run_refusal(self) -> str | None:
        """Why this run may send no more requests, or ``None``."""
        if self._run.requests >= self._max_calls:
            return f"this run's limit of {self._max_calls} language-model requests is used up"
        return None

    def model_refusal(self, model: str) -> str | None:
        """Why ``model`` may take no more requests today, or ``None``."""
        with self._lock:
            return self._refusal(model, self._today(model))

    def today(self, model: str) -> Usage:
        """What ``model`` has used so far this UTC day."""
        with self._lock:
            return self._today(model)

    def acquire(self, model: str) -> None:
        """Count one request to ``model``, or raise :class:`LLMUnavailable` if a cap is reached."""
        with self._lock:
            refusal = self.run_refusal()
            if refusal is None:
                if self._conn is None:
                    refusal = self._refusal(model, self._today(model))
                    if refusal is None:
                        self._remember(model, Usage(1, 0))
                else:
                    refusal = self._acquire_stored(self._conn, model)
            if refusal is not None:
                raise LLMUnavailable(refusal)
            self._run = Usage(self._run.requests + 1, self._run.tokens)

    def add_tokens(self, model: str, tokens: int) -> None:
        """Record ``tokens`` used by an answer from ``model``."""
        if tokens <= 0:
            return
        with self._lock:
            self._run = Usage(self._run.requests, self._run.tokens + tokens)
            if self._conn is None:
                self._remember(model, Usage(0, tokens))
                return
            try:
                self._conn.execute(_ADD, (self._day(), model, 0, tokens))
            except sqlite3.Error as exc:
                self._fall_back(exc)
                self._remember(model, Usage(0, tokens))

    def close(self) -> None:
        """Close the database file. Safe to call more than once."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _acquire_stored(self, conn: sqlite3.Connection, model: str) -> str | None:
        """Check and count in one transaction, so runs sharing the file cannot overshoot."""
        day = self._day()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                refusal = self._refusal(model, _stored(conn, day, model))
                if refusal is None:
                    conn.execute(_ADD, (day, model, 1, 0))
            finally:
                conn.execute("COMMIT")
        except sqlite3.Error as exc:
            self._fall_back(exc)
            refusal = self._refusal(model, self._today(model))
            if refusal is None:
                self._remember(model, Usage(1, 0))
        return refusal

    def _refusal(self, model: str, usage: Usage) -> str | None:
        if usage.requests >= self._daily_requests:
            return f"{model} has used today's {self._daily_requests} requests"
        if usage.tokens >= self._daily_tokens:
            return f"{model} has used today's {self._daily_tokens:,} tokens"
        return None

    def _today(self, model: str) -> Usage:
        if self._conn is not None:
            try:
                return _stored(self._conn, self._day(), model)
            except sqlite3.Error as exc:
                self._fall_back(exc)
        return self._memory.get((self._day(), model), Usage())

    def _remember(self, model: str, extra: Usage) -> None:
        key = (self._day(), model)
        usage = self._memory.get(key, Usage())
        self._memory[key] = Usage(usage.requests + extra.requests, usage.tokens + extra.tokens)

    def _fall_back(self, exc: sqlite3.Error) -> None:
        logger.warning("daily language-model counts kept for this run only: %s", exc)
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _day(self, *, days_ago: int = 0) -> str:
        moment = datetime.fromtimestamp(self._clock(), UTC) - timedelta(days=days_ago)
        return moment.date().isoformat()


def _stored(conn: sqlite3.Connection, day: str, model: str) -> Usage:
    row = conn.execute(
        "SELECT requests, tokens FROM usage WHERE day = ? AND model = ?", (day, model)
    ).fetchone()
    return Usage(int(row[0]), int(row[1])) if row else Usage()


def _connect(path: Path, oldest_kept: str) -> sqlite3.Connection:
    try:
        create_private_file(path)
        conn = sqlite3.connect(
            path, timeout=_BUSY_TIMEOUT, isolation_level=None, check_same_thread=False
        )
    except (OSError, sqlite3.Error) as exc:
        raise CiteVetError(f"cannot open {path}: {exc}") from exc
    try:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        tables = _tables(conn)
        if tables:
            columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(usage)")}
            if tables != {"usage"} or columns != _COLUMNS or version not in (0, _SCHEMA_VERSION):
                raise CiteVetError(f"{path} is not a CiteVet usage file")
        elif version != 0:
            raise CiteVetError(f"{path} is not a CiteVet usage file")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        if not tables or version == 0:
            conn.executescript(_SCHEMA)
        conn.execute("DELETE FROM usage WHERE day < ?", (oldest_kept,))
    except CiteVetError:
        conn.close()
        raise
    except sqlite3.Error as exc:
        conn.close()
        raise CiteVetError(f"cannot use {path}: {exc}") from exc
    return conn


def _tables(conn: sqlite3.Connection) -> set[str]:
    rows: list[Any] = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {str(name) for (name,) in rows if not str(name).lower().startswith("sqlite_")}
