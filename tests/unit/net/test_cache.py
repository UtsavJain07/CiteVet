from __future__ import annotations

import json
import sqlite3
import zlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from unit.net.fake_time import FakeTime

from citevet.errors import CiteVetError
from citevet.net.cache import (
    EXPIRED_KEPT_FOR,
    CachedResponse,
    NotACacheError,
    SqliteCache,
    cache_key,
    read_info,
)
from citevet.net.types import HttpResponse

URL = "https://api.example.org/works/10.1000/xyz"
SECRET = "sk-0123456789abcdef"
EMAIL = "researcher@example.org"


@pytest.fixture
def wall() -> FakeTime:
    return FakeTime(start=1_800_000_000.0)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "cache.sqlite3"


@pytest.fixture
def cache(path: Path, wall: FakeTime) -> Iterator[SqliteCache]:
    store = SqliteCache(path, clock=wall)
    yield store
    store.close()


def response(
    status: int = 200,
    text: str = '{"title": "Deep learning"}',
    *,
    url: str = URL,
    headers: dict[str, str] | None = None,
) -> HttpResponse:
    return HttpResponse(
        status=status,
        url=url,
        text=text,
        headers=headers if headers is not None else {"content-type": "application/json"},
    )


def raw_rows(path: Path) -> list[tuple[Any, ...]]:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT * FROM responses").fetchall()


def journal_mode(path: Path) -> str:
    with closing(sqlite3.connect(path)) as conn:
        return str(conn.execute("PRAGMA journal_mode").fetchone()[0])


def other_database(path: Path, *, user_version: int = 0) -> bytes:
    """Write another program's database (rollback journal, one table) and return its bytes."""
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
        conn.execute("INSERT INTO notes (body) VALUES ('keep me')")
        conn.commit()
        conn.execute(f"PRAGMA user_version = {user_version}")
    return path.read_bytes()


def test_put_then_get_round_trips(cache: SqliteCache, wall: FakeTime) -> None:
    cache.put("k", response(headers={"content-type": "application/json", "retry-after": "3"}), 60)
    assert cache.get("k") == CachedResponse(
        status=200,
        url=URL,
        text='{"title": "Deep learning"}',
        headers={"content-type": "application/json", "retry-after": "3"},
        stored_at=wall.now,
    )


def test_unknown_keys_miss(cache: SqliteCache) -> None:
    assert cache.get("nothing here") is None


def test_expired_entries_count_as_missing_but_stay_on_disk(
    cache: SqliteCache, wall: FakeTime, path: Path
) -> None:
    cache.put("k", response(), 10)
    wall.advance(9.9)
    assert cache.get("k") is not None
    wall.advance(0.1)
    assert cache.get("k") is None
    assert [row[0] for row in raw_rows(path)] == ["k"]


def test_expired_entries_are_returned_when_the_reader_allows_them(
    cache: SqliteCache, wall: FakeTime
) -> None:
    cache.put("k", response(), 10)
    fresh = cache.get("k", allow_expired=True)
    wall.advance(10)
    stale = cache.get("k", allow_expired=True)
    assert fresh is not None
    assert not fresh.expired
    assert stale == CachedResponse(
        status=200,
        url=URL,
        text='{"title": "Deep learning"}',
        headers={"content-type": "application/json"},
        stored_at=wall.now - 10,
        expired=True,
    )


def test_a_fresh_response_replaces_an_expired_one(cache: SqliteCache, wall: FakeTime) -> None:
    cache.put("k", response(text='{"v": 1}'), 10)
    wall.advance(20)
    cache.put("k", response(text='{"v": 2}'), 10)
    hit = cache.get("k")
    assert hit is not None
    assert (hit.text, hit.expired) == ('{"v": 2}', False)


def test_entries_expired_for_long_are_purged_when_the_cache_is_opened(
    cache: SqliteCache, wall: FakeTime, path: Path
) -> None:
    cache.put("old", response(), 10)
    cache.put("recent", response(), 1000)
    cache.close()
    wall.advance(EXPIRED_KEPT_FOR + 500)
    reopened = SqliteCache(path, clock=wall)
    try:
        assert [row[0] for row in raw_rows(path)] == ["recent"]
        assert reopened.get("recent") is None
        stale = reopened.get("recent", allow_expired=True)
        assert stale is not None
        assert stale.expired
    finally:
        reopened.close()


def test_purge_older_than_deletes_rows_by_age_whether_expired_or_not(
    cache: SqliteCache, wall: FakeTime, path: Path
) -> None:
    cache.put("long-lived", response(), 30 * 24 * 3600)
    cache.put("expired", response(), 10)
    wall.advance(600)
    cache.put("recent", response(), 30 * 24 * 3600)
    wall.advance(3000)
    assert cache.purge_older_than(3600) == 2
    assert [row[0] for row in raw_rows(path)] == ["recent"]
    assert cache.get("long-lived", allow_expired=True) is None
    assert cache.purge_older_than(3600) == 0
    wall.advance(600)
    assert cache.purge_older_than(3600) == 1
    assert raw_rows(path) == []


def test_purged_rows_do_not_linger_in_the_file(
    cache: SqliteCache, wall: FakeTime, path: Path
) -> None:
    secret = "secret-title-of-an-unpublished-paper"
    cache.put("old", response(url=f"{URL}?query={secret}", text=secret * 20), 3600)
    wall.advance(7200)
    cache.put("new", response(), 3600)
    assert cache.purge_older_than(3600) == 1
    cache.close()
    on_disk = b"".join(
        part.read_bytes() for part in (path, path.with_name(path.name + "-wal")) if part.exists()
    )
    assert secret.encode() not in on_disk


def test_entries_survive_reopening(cache: SqliteCache, wall: FakeTime, path: Path) -> None:
    cache.put("k", response(404, '{"status": "not found"}'), 60)
    cache.close()
    reopened = SqliteCache(path, clock=wall)
    try:
        hit = reopened.get("k")
        assert hit is not None
        assert hit.status == 404
    finally:
        reopened.close()


def test_a_ttl_of_zero_or_less_stores_nothing(cache: SqliteCache, path: Path) -> None:
    cache.put("zero", response(), 0)
    cache.put("negative", response(), -5)
    assert raw_rows(path) == []


def test_put_replaces_an_existing_entry(cache: SqliteCache) -> None:
    cache.put("k", response(text='{"v": 1}'), 60)
    cache.put("k", response(text='{"v": 2}'), 60)
    hit = cache.get("k")
    assert hit is not None
    assert hit.text == '{"v": 2}'


def test_bodies_are_stored_compressed(cache: SqliteCache, path: Path) -> None:
    text = json.dumps({"items": ["Attention is all you need"] * 200})
    cache.put("k", response(text=text), 60)
    body = raw_rows(path)[0][4]
    assert isinstance(body, bytes)
    assert len(body) < len(text) / 10
    assert zlib.decompress(body).decode("utf-8") == text


def test_unicode_bodies_round_trip(cache: SqliteCache) -> None:
    text = '{"title": "Über die Elektrodynamik bewegter Körper — α, β, γ"}'
    cache.put("k", response(text=text), 60)
    hit = cache.get("k")
    assert hit is not None
    assert hit.text == text


def test_only_content_type_and_retry_after_are_stored(cache: SqliteCache, path: Path) -> None:
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Retry-After": "120",
        "Set-Cookie": f"session={SECRET}",
        "X-Api-Key": SECRET,
        "X-Rate-Limit-Limit": "50",
    }
    cache.put("k", response(headers=headers), 60)
    hit = cache.get("k")
    assert hit is not None
    assert hit.headers == {"content-type": "application/json; charset=utf-8", "retry-after": "120"}
    assert SECRET not in repr(raw_rows(path))


def test_stored_urls_carry_no_credentials(cache: SqliteCache, path: Path) -> None:
    url = (
        f"https://user:{SECRET}@api.example.org/works?query=deep+learning"
        f"&mailto=researcher%40example.org&api_key={SECRET}&API_KEY={SECRET}&token={SECRET}"
        f"&key={SECRET}&apikey={SECRET}&email=researcher%40example.org&rows=5"
    )
    cache.put("k", response(url=url), 60)
    hit = cache.get("k")
    assert hit is not None
    assert hit.url == "https://api.example.org/works?query=deep+learning&rows=5"
    dump = repr(raw_rows(path))
    assert SECRET not in dump
    assert "researcher" not in dump


def test_database_uses_wal_and_records_its_schema_version(cache: SqliteCache, path: Path) -> None:
    cache.put("k", response(), 60)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    # synchronous is a per-connection setting, so it can only be seen on the cache's own one.
    assert cache._conn.execute("PRAGMA synchronous").fetchone()[0] == 1


def test_parent_directories_are_created(tmp_path: Path, wall: FakeTime) -> None:
    nested = tmp_path / "a" / "b" / "c" / "http.sqlite3"
    store = SqliteCache(nested, clock=wall)
    store.close()
    assert nested.exists()


def test_a_corrupt_file_raises_a_clear_error(path: Path) -> None:
    path.write_bytes(b"this is not a database at all" * 100)
    with pytest.raises(CiteVetError, match=r"cannot use the HTTP cache at .*cache\.sqlite3"):
        SqliteCache(path)


def test_a_path_that_cannot_be_opened_raises_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(CiteVetError, match="HTTP cache at"):
        SqliteCache(tmp_path)


def test_a_parent_that_is_a_file_raises_a_clear_error(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(CiteVetError, match="cannot open the HTTP cache"):
        SqliteCache(blocker / "cache.sqlite3")


def test_an_unknown_schema_version_is_refused(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, body BLOB, vary TEXT)")
        conn.execute("PRAGMA user_version = 7")
    before = path.read_bytes()
    with pytest.raises(CiteVetError, match="schema version 7") as raised:
        SqliteCache(path)
    assert not isinstance(raised.value, NotACacheError)
    assert path.read_bytes() == before


@pytest.mark.parametrize("user_version", [0, 1, 7])
def test_another_programs_database_is_refused_and_left_unchanged(
    path: Path, user_version: int
) -> None:
    before = other_database(path, user_version=user_version)
    with pytest.raises(NotACacheError, match=r"cache\.sqlite3 is not a CiteVet HTTP cache"):
        SqliteCache(path)
    assert path.read_bytes() == before
    assert journal_mode(path) == "delete"


def test_a_responses_table_of_another_shape_is_not_taken_for_a_cache(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE responses (id INTEGER PRIMARY KEY, answer TEXT)")
        conn.execute("PRAGMA user_version = 1")
    before = path.read_bytes()
    with pytest.raises(NotACacheError):
        SqliteCache(path)
    assert path.read_bytes() == before


def test_a_database_with_no_tables_but_a_version_is_not_taken_for_a_cache(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA user_version = 3")
    with pytest.raises(NotACacheError):
        SqliteCache(path)


def test_an_empty_file_is_set_up_as_a_new_cache(path: Path, wall: FakeTime) -> None:
    path.write_bytes(b"")
    store = SqliteCache(path, clock=wall)
    try:
        store.put("k", response(), 60)
        assert store.get("k") is not None
    finally:
        store.close()
    assert journal_mode(path) == "wal"


def test_a_cache_whose_setup_stopped_halfway_is_finished(path: Path, wall: FakeTime) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE responses (key TEXT PRIMARY KEY, status INTEGER NOT NULL, "
            "url TEXT NOT NULL, headers TEXT NOT NULL, body BLOB NOT NULL, "
            "stored_at REAL NOT NULL, expires_at REAL NOT NULL)"
        )
    store = SqliteCache(path, clock=wall)
    store.close()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1


def test_sqlite_statistics_tables_do_not_make_a_cache_foreign(
    cache: SqliteCache, wall: FakeTime, path: Path
) -> None:
    cache.put("k", response(), 60)
    cache.close()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("ANALYZE")
    reopened = SqliteCache(path, clock=wall)
    try:
        assert reopened.get("k") is not None
    finally:
        reopened.close()


def test_a_damaged_row_is_dropped(cache: SqliteCache, path: Path) -> None:
    cache.put("k", response(), 60)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE responses SET body = ? WHERE key = 'k'", (b"not zlib data",))
        conn.commit()
    assert cache.get("k") is None
    assert raw_rows(path) == []


def test_clear_removes_everything_and_reports_the_count(cache: SqliteCache) -> None:
    for key in ("a", "b", "c"):
        cache.put(key, response(), 60)
    assert cache.clear() == 3
    assert cache.get("a") is None
    assert cache.clear() == 0


def test_info_describes_the_cache(cache: SqliteCache, wall: FakeTime, path: Path) -> None:
    cache.put("short", response(), 10)
    cache.put("long", response(), 1000)
    wall.advance(50)
    info = cache.info()
    assert info["path"] == str(path)
    assert info["entries"] == 1
    assert info["expired"] == 1
    assert info["size_bytes"] > 0


def test_read_info_reads_the_file_without_changing_it(
    cache: SqliteCache, wall: FakeTime, path: Path
) -> None:
    cache.put("ancient", response(), 10)
    wall.advance(EXPIRED_KEPT_FOR + 100)
    cache.put("live", response(), 60)
    cache.close()
    before = path.read_bytes()
    info = read_info(path, clock=wall)
    assert info["path"] == str(path)
    assert (info["entries"], info["expired"]) == (1, 1)
    assert info["size_bytes"] >= len(before)
    # Opening the cache would have purged the long-expired row; reading the file does not.
    assert path.read_bytes() == before
    assert sorted(row[0] for row in raw_rows(path)) == ["ancient", "live"]


def test_read_info_refuses_another_programs_database_without_touching_it(path: Path) -> None:
    before = other_database(path)
    with pytest.raises(NotACacheError):
        read_info(path)
    assert path.read_bytes() == before
    assert journal_mode(path) == "delete"


def test_read_info_counts_an_empty_database_as_an_empty_cache(path: Path) -> None:
    path.write_bytes(b"")
    info = read_info(path)
    assert (info["entries"], info["expired"], info["size_bytes"]) == (0, 0, 0)
    assert path.read_bytes() == b""


def test_read_info_reports_a_newer_cache_schema(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, body BLOB, vary TEXT)")
        conn.execute("PRAGMA user_version = 2")
    with pytest.raises(CiteVetError, match="schema version 2"):
        read_info(path)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"this is not a database at all" * 100, "cannot read the HTTP cache at .*: file is not"),
        (None, "cannot read the HTTP cache at .*: it is a directory"),
    ],
)
def test_read_info_errors_name_the_path_and_the_cause(
    tmp_path: Path, contents: bytes | None, message: str
) -> None:
    target = tmp_path / "cache.sqlite3"
    if contents is None:
        target.mkdir()
    else:
        target.write_bytes(contents)
    with pytest.raises(CiteVetError, match=message) as raised:
        read_info(target)
    assert not isinstance(raised.value, NotACacheError)


def test_a_closed_cache_raises_cache_errors(path: Path) -> None:
    store = SqliteCache(path)
    store.close()
    store.close()
    with pytest.raises(CiteVetError, match="HTTP cache read failed"):
        store.get("k")
    with pytest.raises(CiteVetError, match="HTTP cache write failed"):
        store.put("k", response(), 60)


def test_threads_can_share_one_cache(cache: SqliteCache) -> None:
    def work(worker: int) -> int:
        hits = 0
        for index in range(40):
            key = f"{worker}-{index}"
            cache.put(key, response(text=json.dumps({"n": index})), 60)
            hit = cache.get(key)
            hits += hit is not None and hit.text == json.dumps({"n": index})
        return hits

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(work, range(8))) == [40] * 8
    assert cache.info()["entries"] == 320


def test_cache_key_is_a_sha256_hex_digest() -> None:
    key = cache_key("GET", URL)
    assert len(key) == 64
    int(key, 16)


def test_cache_key_ignores_credential_parameters() -> None:
    plain = cache_key("GET", URL, {"rows": 5, "query": "deep learning"})
    with_credentials = cache_key(
        "GET",
        URL,
        {
            "rows": 5,
            "query": "deep learning",
            "mailto": EMAIL,
            "api_key": SECRET,
            "API_KEY": SECRET,
            "apikey": SECRET,
            "key": SECRET,
            "email": EMAIL,
            "token": SECRET,
        },
    )
    assert with_credentials == plain
    assert SECRET not in with_credentials


def test_cache_key_ignores_credentials_written_into_the_url() -> None:
    plain = cache_key("GET", URL, {"rows": 5})
    assert cache_key("GET", f"{URL}?rows=5&mailto=researcher%40example.org") == plain
    assert cache_key("GET", URL.replace("https://", f"https://me:{SECRET}@"), {"rows": 5}) == plain


def test_cache_key_counts_only_the_accept_header() -> None:
    plain = cache_key("GET", URL, None, {})
    noisy = {"x-api-key": SECRET, "User-Agent": f"citevet (mailto:{EMAIL})", "Authorization": "x"}
    assert cache_key("GET", URL, None, noisy) == plain
    json_accept = cache_key("GET", URL, None, {"Accept": "application/json"})
    assert json_accept != plain
    assert cache_key("GET", URL, None, {"accept": "application/json", **noisy}) == json_accept


def test_cache_key_does_not_depend_on_parameter_order_or_placement() -> None:
    expected = cache_key("GET", URL, {"a": 1, "b": "x y"})
    assert cache_key("GET", URL, {"b": "x y", "a": 1}) == expected
    assert cache_key("GET", f"{URL}?b=x+y&a=1") == expected
    assert cache_key("GET", f"{URL}?b=x%20y", {"a": "1"}) == expected


def test_cache_key_tells_different_requests_apart() -> None:
    base = cache_key("GET", URL, {"rows": 5})
    assert cache_key("POST", URL, {"rows": 5}) != base
    assert cache_key("GET", URL + "/more", {"rows": 5}) != base
    assert cache_key("GET", URL, {"rows": 6}) != base
    assert cache_key("GET", URL, {"rows": 5, "offset": 0}) != base
    post = cache_key("POST", URL, None, None, b'{"ids":["a"]}')
    assert post != cache_key("POST", URL, None, None, b'{"ids":["b"]}')
    assert post == cache_key("POST", URL, None, None, '{"ids":["a"]}')
