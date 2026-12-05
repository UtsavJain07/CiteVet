"""A response cache in SQLite, with cache keys and stored rows that never hold credentials."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from citevet.errors import CiteVetError
from citevet.net.types import HttpResponse, Params

__all__ = [
    "EXPIRED_KEPT_FOR",
    "CachedResponse",
    "NotACacheError",
    "SqliteCache",
    "cache_key",
    "read_info",
]

logger = logging.getLogger(__name__)

EXPIRED_KEPT_FOR = 30 * 24 * 60 * 60
"""Seconds an expired response stays on disk for offline runs to fall back on. Rows that expired
longer ago than this are deleted whenever the cache is opened."""

_CREDENTIAL_PARAMS = frozenset({"api_key", "apikey", "key", "mailto", "email", "token"})
_STORED_HEADERS = ("content-type", "retry-after")
_USERINFO_RE = re.compile(r"//[^/?#@]*@")
_BUSY_TIMEOUT = 5.0
"""Seconds to wait for another process holding the database lock."""

_SCHEMA_VERSION = 1
_COLUMNS = frozenset({"key", "status", "url", "headers", "body", "stored_at", "expires_at"})
# One transaction, so another process never sees the table without the version or the reverse.
_SCHEMA = f"""
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS responses (
    key TEXT PRIMARY KEY,
    status INTEGER NOT NULL,
    url TEXT NOT NULL,
    headers TEXT NOT NULL,
    body BLOB NOT NULL,
    stored_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS responses_expires_at ON responses (expires_at);
PRAGMA user_version = {_SCHEMA_VERSION};
COMMIT;
"""
_COUNT_SQL = "SELECT count(*), count(CASE WHEN expires_at <= ? THEN 1 END) FROM responses"


class NotACacheError(CiteVetError):
    """The file at the cache path is a database that holds something other than a CiteVet cache.

    CiteVet neither uses nor changes such a file.
    """

    def __init__(self, path: Path) -> None:
        super().__init__(f"{path} is not a CiteVet HTTP cache")
        self.path = path


@dataclass(frozen=True, slots=True)
class CachedResponse:
    """A response read back from the cache."""

    status: int
    url: str
    """The request URL, without credential parameters."""
    text: str
    headers: Mapping[str, str]
    """Only ``content-type`` and ``retry-after`` are kept."""
    stored_at: float
    """When it was stored, in seconds since the epoch (by the cache's clock)."""
    expired: bool = False
    """Whether it is past its expiry (returned only when the reader allows expired entries)."""


def cache_key(
    method: str,
    url: str,
    params: Params | None = None,
    headers: Mapping[str, str] | None = None,
    body: bytes | str | None = None,
) -> str:
    """A stable key for a request that is the same whatever credentials the request carries.

    The SHA-256 covers the method, the URL without its query string, the query parameters
    (from ``url`` and ``params`` together, sorted, minus ``api_key``, ``apikey``, ``key``,
    ``mailto``, ``email`` and ``token``), the ``Accept`` header and the body. No other header
    counts, so ``x-api-key`` and ``User-Agent`` never change the key.
    """
    target = _request_url(url, params)
    pairs = sorted(
        (name, value) for name, value in target.params.multi_items() if not _is_credential(name)
    )
    accept = next(
        (value for name, value in (headers or {}).items() if name.lower() == "accept"), ""
    )
    location = str(target.copy_with(query=None, fragment=None, userinfo=b""))
    material = json.dumps(
        [method.upper(), location, pairs, accept], ensure_ascii=False, separators=(",", ":")
    )
    digest = hashlib.sha256(material.encode("utf-8"))
    if body:
        digest.update(b"\x00")
        digest.update(body.encode("utf-8") if isinstance(body, str) else body)
    return digest.hexdigest()


class SqliteCache:
    """HTTP responses kept in one SQLite file and shared by every run on the machine.

    Bodies are zlib-compressed. A row past its expiry is returned only to a reader that allows
    expired entries (offline runs do); it stays on disk until a fresh response replaces it, or
    until it has been expired for :data:`EXPIRED_KEPT_FOR` seconds, when the next opening of
    the cache deletes it. One connection is shared between threads behind a lock.

    A missing or empty file is set up as a new cache. A database that holds anything else is
    refused with :class:`NotACacheError` before anything in it is changed. Every failure,
    including a file that cannot be opened or is not a usable cache, raises
    :class:`citevet.errors.CiteVetError` with the path and the cause.
    """

    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.time) -> None:
        self._path = Path(path)
        self._clock = clock
        self._lock = threading.Lock()
        self._conn = _connect(self._path, clock())

    def get(self, key: str, *, allow_expired: bool = False) -> CachedResponse | None:
        """The stored response for ``key``, or ``None`` if there is none.

        An expired response counts as missing unless ``allow_expired`` is true; it is then
        returned with ``expired`` set.
        """
        now = self._clock()
        with self._lock:
            row = self._run(
                "read",
                "SELECT status, url, headers, body, stored_at, expires_at "
                "FROM responses WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            expired = row[5] <= now
            if expired and not allow_expired:
                return None
            response = _decode(row, expired=expired)
            if response is None:
                # A row damaged on disk: drop it so the response is fetched again.
                self._run("delete", "DELETE FROM responses WHERE key = ?", (key,))
            return response

    def put(self, key: str, response: HttpResponse, ttl: float) -> None:
        """Store ``response`` under ``key`` for ``ttl`` seconds; nothing is stored if ``ttl <= 0``.

        Only the ``content-type`` and ``retry-after`` headers are kept, and the URL is stored
        without credential parameters or user info.
        """
        if ttl <= 0:
            return
        now = self._clock()
        lowered = {name.lower(): value for name, value in response.headers.items()}
        headers = {name: lowered[name] for name in _STORED_HEADERS if name in lowered}
        row = (
            key,
            response.status,
            _redact_url(response.url),
            json.dumps(headers),
            zlib.compress(response.text.encode("utf-8")),
            now,
            now + ttl,
        )
        with self._lock:
            self._run(
                "write",
                "INSERT OR REPLACE INTO responses "
                "(key, status, url, headers, body, stored_at, expires_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                row,
            )

    def purge_older_than(self, seconds: float) -> int:
        """Delete every response stored ``seconds`` or more ago, expired or not, and return how
        many there were.

        The deleted rows' space in the file is overwritten with zeros, and the write-ahead log is
        emptied when no other connection is in the middle of using it, so what the rows held
        does not linger on disk.
        """
        cutoff = self._clock() - seconds
        with self._lock:
            self._run("purge", "PRAGMA secure_delete = ON", ())
            cursor = self._run("purge", "DELETE FROM responses WHERE stored_at <= ?", (cutoff,))
            removed = int(cursor.rowcount)
            if removed:
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.Error as exc:
                    logger.debug("could not empty the HTTP cache's log: %s", exc)
        return removed

    def clear(self) -> int:
        """Delete every stored response and return how many rows there were."""
        with self._lock:
            removed = int(self._run("clear", "DELETE FROM responses", ()).rowcount)
            try:
                self._conn.execute("VACUUM")
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error as exc:
                # Another process may be using the file; the rows are gone either way.
                logger.debug("could not compact the HTTP cache: %s", exc)
        return removed

    def info(self) -> dict[str, Any]:
        """The cache's ``path``, live ``entries``, ``expired`` rows and ``size_bytes`` on disk."""
        now = self._clock()
        with self._lock:
            total, expired = self._run("read", _COUNT_SQL, (now,)).fetchone()
        return _summary(self._path, int(total), int(expired))

    def close(self) -> None:
        """Close the database file. Safe to call more than once."""
        with self._lock:
            self._conn.close()

    def _run(self, action: str, sql: str, params: tuple[Any, ...]) -> sqlite3.Cursor:
        try:
            return self._conn.execute(sql, params)
        except sqlite3.Error as exc:
            raise CiteVetError(f"HTTP cache {action} failed ({self._path}): {exc}") from exc


def read_info(path: str | Path, *, clock: Callable[[], float] = time.time) -> dict[str, Any]:
    """What :meth:`SqliteCache.info` reports for the file at ``path``, read without changing it.

    The file is opened read-only, so no schema is created, nothing is purged and the journal
    mode stays as it is. An empty database counts as an empty cache. Raises
    :class:`NotACacheError` for a database that holds something else, and
    :class:`~citevet.errors.CiteVetError` for a path that cannot be read as a database.
    """
    target = Path(path)
    if target.is_dir():
        raise CiteVetError(f"cannot read the HTTP cache at {target}: it is a directory")
    try:
        conn = sqlite3.connect(
            f"{target.absolute().as_uri()}?mode=ro", uri=True, timeout=_BUSY_TIMEOUT
        )
    except sqlite3.Error as exc:
        raise CiteVetError(f"cannot read the HTTP cache at {target}: {exc}") from exc
    try:
        if _needs_schema(conn, target):
            total = expired = 0
        else:
            total, expired = conn.execute(_COUNT_SQL, (clock(),)).fetchone()
    except sqlite3.Error as exc:
        raise CiteVetError(f"cannot read the HTTP cache at {target}: {exc}") from exc
    finally:
        conn.close()
    return _summary(target, int(total), int(expired))


def _connect(path: Path, now: float) -> sqlite3.Connection:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            path, timeout=_BUSY_TIMEOUT, isolation_level=None, check_same_thread=False
        )
    except (OSError, sqlite3.Error) as exc:
        raise CiteVetError(f"cannot open the HTTP cache at {path}: {exc}") from exc
    try:
        # What the file holds is checked before anything in it changes.
        new = _needs_schema(conn, path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        if new:
            conn.executescript(_SCHEMA)
        conn.execute("DELETE FROM responses WHERE expires_at <= ?", (now - EXPIRED_KEPT_FOR,))
    except CiteVetError:
        conn.close()
        raise
    except sqlite3.Error as exc:
        conn.close()
        raise CiteVetError(f"cannot use the HTTP cache at {path}: {exc}") from exc
    return conn


def _needs_schema(conn: sqlite3.Connection, path: Path) -> bool:
    """Whether the database still has to be set up as a cache, which is so only when it is empty.

    Only reads. Raises :class:`NotACacheError` when the database holds something other than a
    CiteVet cache, and :class:`~citevet.errors.CiteVetError` for a cache of another schema
    version.
    """
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    names = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    # Names starting with "sqlite_" belong to SQLite itself (statistics, sequences).
    tables = {str(name) for (name,) in names if not str(name).lower().startswith("sqlite_")}
    if not tables:
        if version == 0:
            return True
        raise NotACacheError(path)
    if "responses" not in tables:
        raise NotACacheError(path)
    if version not in (0, _SCHEMA_VERSION):
        raise CiteVetError(
            f"cannot use the HTTP cache at {path}: it has schema version {version}, "
            f"and this version of CiteVet reads version {_SCHEMA_VERSION}"
        )
    columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(responses)")}
    if tables != {"responses"} or columns != _COLUMNS:
        raise NotACacheError(path)
    # Version 0 with the table in place: set up by a run that stopped before recording the
    # version. Creating the schema again finishes the job.
    return version == 0


def _summary(path: Path, total: int, expired: int) -> dict[str, Any]:
    return {
        "path": str(path),
        "entries": total - expired,
        "expired": expired,
        "size_bytes": _size_on_disk(path),
    }


def _size_on_disk(path: Path) -> int:
    total = 0
    for part in (path, path.with_name(path.name + "-wal")):
        try:
            total += part.stat().st_size
        except OSError:
            continue
    return total


def _decode(row: tuple[Any, ...], *, expired: bool) -> CachedResponse | None:
    status, url, headers_json, body, stored_at, _expires_at = row
    try:
        text = zlib.decompress(body).decode("utf-8")
        headers = json.loads(headers_json)
    except (zlib.error, UnicodeDecodeError, ValueError, TypeError):
        return None
    if not isinstance(headers, dict):
        return None
    return CachedResponse(
        status=int(status),
        url=str(url),
        text=text,
        headers={str(name): str(value) for name, value in headers.items()},
        stored_at=float(stored_at),
        expired=expired,
    )


def _is_credential(name: str) -> bool:
    return name.lower() in _CREDENTIAL_PARAMS


def _request_url(url: str, params: Params | None) -> httpx.URL:
    """``url`` with ``params`` merged into its query string, exactly as httpx will send it."""
    target = httpx.URL(url)
    return target.copy_merge_params(params) if params else target


def _redact_url(url: str | httpx.URL) -> str:
    """``url`` without credential query parameters or user info, safe to store and log."""
    try:
        parsed = url if isinstance(url, httpx.URL) else httpx.URL(url)
    except httpx.InvalidURL:
        head = str(url).split("#", 1)[0].split("?", 1)[0]
        return _USERINFO_RE.sub("//", head, count=1)
    pairs = parsed.params.multi_items()
    kept = [(name, value) for name, value in pairs if not _is_credential(name)]
    if len(kept) == len(pairs) and not parsed.userinfo:
        return str(parsed)
    return str(parsed.copy_with(params=kept, userinfo=b""))
