"""Limits on checks per client and per day, and which address a request counts against."""

from __future__ import annotations

import threading
from datetime import UTC, datetime

import pytest
from pydantic import SecretStr
from unit.web.support import START, Clock, FakeChecker, app_client, submit, wait_for, web_settings

from citevet.config import Settings
from citevet.web.limits import (
    HOUR,
    UNVERIFIED,
    Limits,
    Refusal,
    Slots,
    client_address,
    seconds_to_midnight,
)

PASTED = "1. Y. LeCun, Y. Bengio and G. Hinton. Deep learning. Nature, 2015.\n"


# --- the client address -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("forwarded", "peer", "trusted", "address"),
    [
        # One proxy in front: the last entry is the address it saw.
        (["203.0.113.7"], "10.0.0.2", 1, "203.0.113.7"),
        # Entries before it are whatever the client sent, and are ignored.
        (["198.51.100.1, 203.0.113.7"], "10.0.0.2", 1, "203.0.113.7"),
        (["198.51.100.1", "203.0.113.7"], "10.0.0.2", 1, "203.0.113.7"),
        # Two proxies: the client is second from the end.
        (["198.51.100.1, 203.0.113.7, 10.1.1.1"], "10.0.0.2", 2, "203.0.113.7"),
        # Fewer entries than proxies: the request did not come through them, and neither the
        # header nor the connection (which may be a proxy's) can name the client. All such
        # requests share one address.
        (["203.0.113.7"], "10.0.0.2", 2, UNVERIFIED),
        ([], "10.0.0.2", 1, UNVERIFIED),
        ([], "testclient", 1, UNVERIFIED),
        # No proxy trusted: the header is ignored entirely.
        (["203.0.113.7"], "10.0.0.2", 0, "10.0.0.2"),
        ([], "testclient", 0, "testclient"),
        # Ports and brackets are dropped; an entry that is not an address counts as shared.
        (["203.0.113.7:4711"], "10.0.0.2", 1, "203.0.113.7"),
        (["[2001:db8::1]:443"], "10.0.0.2", 1, "2001:db8::/56"),
        (["not-an-address"], "10.0.0.2", 1, UNVERIFIED),
        (["unknown"], None, 1, UNVERIFIED),
        (["203.0.113.7, not-an-address"], "10.0.0.2", 1, UNVERIFIED),
        # IPv6 clients count per /56; IPv4 written as IPv6 counts as IPv4.
        (["2001:db8:0:0:aaaa::1"], None, 1, "2001:db8::/56"),
        (["2001:db8:0:ff:1::1"], None, 1, "2001:db8::/56"),
        (["2001:db8:0:100::1"], None, 1, "2001:db8:0:100::/56"),
        (["::ffff:203.0.113.7"], None, 1, "203.0.113.7"),
    ],
)
def test_client_address(forwarded: list[str], peer: str | None, trusted: int, address: str) -> None:
    assert client_address(forwarded, peer, trusted) == address


def test_slots_cap_each_client_and_everyone_together() -> None:
    slots = Slots(2, 1)
    assert slots.take("a") is None
    assert slots.take("a") == "client"
    assert slots.take("b") is None
    assert slots.take("c") == "total"
    assert (slots.in_use, slots.held("a"), slots.held("c")) == (2, 1, 0)
    slots.release("a")
    slots.release("a")
    assert slots.in_use == 1
    assert slots.take("c") is None
    unlimited = Slots(None, 2)
    assert [unlimited.take(f"client{n}") for n in range(50)] == [None] * 50
    assert unlimited.take("client0") is None
    assert unlimited.take("client0") == "client"


def test_seconds_to_midnight() -> None:
    assert seconds_to_midnight(datetime(2026, 12, 4, 23, 59, 30, tzinfo=UTC).timestamp()) == 31
    assert seconds_to_midnight(START) == 15 * 3600 + 1


# --- counting -----------------------------------------------------------------------------------


def test_hourly_limit_per_client() -> None:
    clock = Clock()
    limits = Limits(web_settings(jobs_per_ip_hour=2, jobs_per_ip_day=10), clock=clock)
    for _ in range(2):
        assert limits.refusal("a") is None
        limits.record("a")
        clock.advance(60)
    refusal = limits.refusal("a")
    assert refusal == Refusal(
        429,
        "You have started 2 checks in the last hour, the most this demo allows. You can start "
        "another in 59 minutes.",
        3481,
    )
    assert limits.refusal("b") is None
    clock.advance(3481)
    assert limits.refusal("a") is None


def test_daily_limit_per_client() -> None:
    clock = Clock()
    limits = Limits(web_settings(jobs_per_ip_hour=10, jobs_per_ip_day=3), clock=clock)
    for _ in range(3):
        limits.record("a")
        clock.advance(HOUR)
    refusal = limits.refusal("a")
    assert refusal is not None
    assert refusal.status == 429
    assert refusal.message.startswith("You have started 3 checks in the last 24 hours")
    # Waits are rounded up, so nobody is sent back too early.
    assert refusal.message.endswith("You can start another in 22 hours.")
    assert refusal.retry_after == 21 * 3600 + 1
    clock.advance(refusal.retry_after - 2)
    assert limits.refusal("a") is not None
    clock.advance(2)
    assert limits.refusal("a") is None


def test_global_daily_limit_resets_at_midnight_utc() -> None:
    clock = Clock()
    limits = Limits(web_settings(jobs_per_day=2), clock=clock)
    limits.record("a")
    limits.record("b")
    refusal = limits.refusal("c")
    assert refusal is not None
    assert refusal.status == 503
    assert "limit of 2 checks for today" in refusal.message
    assert refusal.retry_after == seconds_to_midnight(clock.now)
    clock.advance(refusal.retry_after)
    assert limits.refusal("c") is None


def test_language_model_jobs_have_their_own_daily_count() -> None:
    clock = Clock()
    limits = Limits(web_settings(llm_jobs_per_day=2), clock=clock)
    assert limits.llm_left() == 2
    limits.record("a", llm=True)
    limits.record("b")
    assert limits.llm_left() == 1
    limits.record("c", llm=True)
    assert limits.llm_left() == 0
    clock.advance(seconds_to_midnight(clock.now))
    assert limits.llm_left() == 2


def test_prune_forgets_quiet_clients() -> None:
    clock = Clock()
    limits = Limits(web_settings(), clock=clock)
    limits.record("a")
    clock.advance(12 * HOUR)
    limits.record("b")
    clock.advance(12 * HOUR)
    limits.prune()
    assert set(limits._starts) == {"b"}


# --- through the app ----------------------------------------------------------------------------


def test_per_address_limit_uses_the_forwarded_address(core: Settings) -> None:
    with app_client(core, jobs_per_ip_hour=2) as client:
        for _ in range(2):
            answer = submit(client, text=PASTED, forwarded="203.0.113.5")
            assert answer.status_code == 202
            wait_for(client, answer.json()["id"])
        refused = submit(client, text=PASTED, forwarded="203.0.113.5")
        # A forged entry in front of the proxy's own does not help.
        forged = submit(client, text=PASTED, forwarded="198.51.100.9, 203.0.113.5")
        other = submit(client, text=PASTED, forwarded="203.0.113.6")
        page = submit(client, text=PASTED, forwarded="203.0.113.5", path="/checks")
    assert refused.status_code == forged.status_code == 429
    assert refused.headers["retry-after"] == "3601"
    assert refused.json()["error"].startswith("You have started 2 checks in the last hour")
    assert other.status_code == 202
    assert page.status_code == 429
    assert page.headers["retry-after"] == "3601"
    assert "Too many checks" in page.text


def test_without_trusted_proxies_the_header_is_ignored(core: Settings) -> None:
    with app_client(core, jobs_per_ip_hour=1, trusted_proxies=0) as client:
        first = submit(client, text=PASTED, forwarded="203.0.113.5")
        assert first.status_code == 202
        wait_for(client, first.json()["id"])
        assert submit(client, text=PASTED, forwarded="203.0.113.6").status_code == 429


def test_requests_the_proxies_did_not_vouch_for_share_one_address(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate), trusted_proxies=2) as client:
        # One entry where two proxies would have written two: whatever it says, the request
        # counts against the shared address, which has a check running.
        first = submit(client, text=PASTED, forwarded="203.0.113.5")
        second = submit(client, text=PASTED, forwarded="203.0.113.6")
        proper = submit(client, text=PASTED, forwarded="198.51.100.1, 203.0.113.7, 10.0.0.1")
        gate.set()
    assert first.status_code == 202
    assert second.status_code == 429
    assert proper.status_code == 202


def test_refused_uploads_do_not_count(core: Settings) -> None:
    with app_client(core, jobs_per_ip_hour=1) as client:
        assert submit(client, forwarded="203.0.113.5").status_code == 400
        assert submit(client, text=PASTED, forwarded="203.0.113.5").status_code == 202


def test_one_check_per_address_at_a_time(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate)) as client:
        started = submit(client, text=PASTED, forwarded="203.0.113.5")
        job = started.json()["id"]
        # The browser that started the check holds its id in a cookie; anyone else at the
        # address gets the same refusal without the link.
        again = submit(client, text=PASTED, forwarded="203.0.113.5")
        client.cookies.clear()
        neighbour = submit(client, text=PASTED, forwarded="203.0.113.5")
        neighbour_page = submit(client, text=PASTED, forwarded="203.0.113.5", path="/checks")
        queued_elsewhere = submit(client, text=PASTED, forwarded="203.0.113.6")
        gate.set()
        wait_for(client, job)
        wait_for(client, queued_elsewhere.json()["id"])
        after = submit(client, text=PASTED, forwarded="203.0.113.5")
    assert started.status_code == queued_elsewhere.status_code == after.status_code == 202
    assert again.status_code == neighbour.status_code == neighbour_page.status_code == 429
    assert again.headers["retry-after"] == "60"
    assert again.json() == {
        "error": "You already have a check waiting or running; this demo runs one per address at "
        "a time. You can start another once it has finished.",
        "link": f"/checks/{job}",
    }
    assert neighbour.json() == {
        "error": "A check from your address is already waiting or running; this demo runs one "
        "per address at a time. You can start another once it has finished."
    }
    assert job not in neighbour_page.text


def test_the_check_page_link_comes_with_the_refusal_page(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate)) as client:
        first = submit(client, text=PASTED, forwarded="203.0.113.5", path="/checks")
        job = first.headers["location"].rsplit("/", 1)[1]
        cookie = first.headers["set-cookie"]
        again = submit(client, text=PASTED, forwarded="203.0.113.5", path="/checks")
        gate.set()
    assert first.status_code == 303
    assert cookie.startswith(f"citevet_check={job};")
    for attribute in ("HttpOnly", "Max-Age=86400", "Path=/", "SameSite=strict"):
        assert attribute in cookie
    assert "Secure" not in cookie
    assert again.status_code == 429
    assert f'<a href="/checks/{job}">Follow your check</a>' in again.text


def test_the_cookie_is_secure_over_https(core: Settings) -> None:
    with app_client(core) as client:
        answer = client.post(
            "/api/checks",
            data={"text": PASTED},
            files={"file": ("", b"", "application/octet-stream")},
            headers={"X-Forwarded-Proto": "https", "X-Forwarded-For": "203.0.113.5"},
        )
    assert answer.status_code == 202
    assert "Secure" in answer.headers["set-cookie"]


def test_global_daily_limit_through_the_app(core: Settings) -> None:
    clock = Clock()
    with app_client(core, clock=clock, jobs_per_day=2) as client:
        assert submit(client, text=PASTED, forwarded="203.0.113.1").status_code == 202
        assert submit(client, text=PASTED, forwarded="203.0.113.2").status_code == 202
        refused = submit(client, text=PASTED, forwarded="203.0.113.3")
        clock.advance(seconds_to_midnight(clock.now))
        tomorrow = submit(client, text=PASTED, forwarded="203.0.113.3")
    assert refused.status_code == 503
    assert refused.headers["retry-after"] == str(15 * 3600 + 1)
    assert tomorrow.status_code == 202


def test_full_queue_is_refused_with_retry_after(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate), queue_size=1) as client:
        running = submit(client, text=PASTED, forwarded="203.0.113.1").json()["id"]
        wait_for(client, running, frozenset({"running"}))
        waiting = submit(client, text=PASTED, forwarded="203.0.113.2")
        refused = submit(client, text=PASTED, forwarded="203.0.113.3")
        gate.set()
        wait_for(client, waiting.json()["id"])
        after = submit(client, text=PASTED, forwarded="203.0.113.3")
    assert waiting.status_code == 202
    assert refused.status_code == 503
    assert refused.headers["retry-after"] == "60"
    assert refused.json()["error"] == (
        "The demo is busy: 1 check is waiting already. Please try again in a few minutes."
    )
    assert after.status_code == 202


def test_bytes_waiting_in_the_queue_are_capped(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate), queue_bytes=1500) as client:
        running = submit(client, text=PASTED, forwarded="203.0.113.1").json()["id"]
        wait_for(client, running, frozenset({"running"}))
        big = "1. " + "A long reference. " * 50 + "\n"
        first = submit(client, text=big, forwarded="203.0.113.2")
        second = submit(client, text=big, forwarded="203.0.113.3")
        gate.set()
    assert first.status_code == 202
    assert second.status_code == 503


def test_a_lone_upload_may_exceed_the_queue_byte_cap(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate), queue_bytes=10) as client:
        running = submit(client, text=PASTED, forwarded="203.0.113.1").json()["id"]
        wait_for(client, running, frozenset({"running"}))
        alone = submit(client, text=PASTED, forwarded="203.0.113.2")
        behind = submit(client, text=PASTED, forwarded="203.0.113.3")
        gate.set()
    assert alone.status_code == 202
    assert behind.status_code == 503


def test_language_model_limit_counts_only_jobs_that_use_it(core: Settings) -> None:
    keyed = core.model_copy(update={"groq_api_key": SecretStr("gsk_test_web_0123456789")})
    checker = FakeChecker()
    with app_client(keyed, checker, llm_jobs_per_day=1) as client:
        wait_for(client, submit(client, text=PASTED).json()["id"])
        wait_for(client, submit(client, text=PASTED, llm=True).json()["id"])
    assert [request.llm for request in checker.requests] == [False, True]
