"""How many checks a client, and everyone together, may start, and what may run at once.

Each client address may start ``jobs_per_ip_hour`` checks in any hour and ``jobs_per_ip_day``
in any 24 hours; everyone together may start ``jobs_per_day`` per UTC day, of which
``llm_jobs_per_day`` with language-model help. Only accepted checks count: a refused upload
costs nothing. The counts live in memory, so a restart clears them. :class:`Slots` counts what
is happening right now instead, such as uploads arriving and open event streams.

The client address comes from ``X-Forwarded-For`` only as far as the trusted proxies vouch for
it: each proxy appends the address it received the request from, so with one proxy in front
(as on Render) the last entry is the client and anything before it is whatever the client
chose to send. A request whose header is shorter than the proxies would make it did not come
through them as expected; all such requests count against one shared address, so that nobody
can choose an address of their own. IPv6 clients are counted per /56 network, the smallest block
providers commonly hand a customer, so that walking through one's own addresses does not reset
the count.
"""

from __future__ import annotations

import ipaddress
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from citevet.web.settings import WebSettings

__all__ = [
    "HOUR",
    "UNVERIFIED",
    "Limits",
    "Refusal",
    "Slots",
    "client_address",
    "forwarded_hops",
    "seconds_to_midnight",
]

HOUR = 3600.0
DAY = 24 * HOUR
UNVERIFIED = "unverified"
"""The one address that every request not vouched for by the trusted proxies counts against."""
_IPV6_BLOCK = 56


@dataclass(frozen=True, slots=True)
class Refusal:
    """Why a check cannot start now: an HTTP status, a sentence for people, and how many
    seconds to wait before trying again."""

    status: int
    message: str
    retry_after: int


def client_address(forwarded: Iterable[str], peer: str | None, trusted_proxies: int) -> str:
    """The address to count a request against.

    ``forwarded`` holds the ``X-Forwarded-For`` header values in order and ``peer`` the address
    of the connection. Without trusted proxies the connection's address is the client's, and
    the header is ignored. With ``trusted_proxies`` proxies in front, the client is the entry
    that many places from the end; a header with fewer entries, or an entry that is not an
    address, means the request did not come through them as expected, and it counts against
    :data:`UNVERIFIED`.
    """
    if trusted_proxies <= 0:
        address = _parse_address(peer or "")
        return _bucket(address) if address is not None else (peer or UNVERIFIED)
    hops = forwarded_hops(forwarded)
    if len(hops) >= trusted_proxies:
        address = _parse_address(hops[-trusted_proxies])
        if address is not None:
            return _bucket(address)
    return UNVERIFIED


def forwarded_hops(forwarded: Iterable[str]) -> list[str]:
    """The entries of ``X-Forwarded-For`` header values, in order."""
    return [part.strip() for value in forwarded for part in value.split(",") if part.strip()]


def _parse_address(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """An address from ``1.2.3.4``, ``1.2.3.4:5678``, ``2001:db8::1`` or ``[2001:db8::1]:443``."""
    value = text.strip()
    if value.startswith("["):
        value = value[1:].split("]", 1)[0]
    elif value.count(":") == 1:
        value = value.split(":", 1)[0]
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _bucket(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    if isinstance(address, ipaddress.IPv6Address):
        return str(ipaddress.IPv6Network((address, _IPV6_BLOCK), strict=False))
    return str(address)


class Slots:
    """Places for things that happen at the same time, such as uploads arriving or open event
    streams: at most ``total`` in all (no cap when ``None``) and ``per_client`` for any one client
    address. Everything runs on the event loop, so taking a place is never interrupted."""

    def __init__(self, total: int | None, per_client: int) -> None:
        self._total = total
        self._per_client = per_client
        self._held: dict[str, int] = {}
        self._count = 0

    def take(self, client: str) -> Literal["client", "total"] | None:
        """Take a place for ``client``. Returns ``None`` when it got one, else which cap is
        reached: ``client`` when it holds all it may, ``total`` when every place is taken."""
        held = self._held.get(client, 0)
        if held >= self._per_client:
            return "client"
        if self._total is not None and self._count >= self._total:
            return "total"
        self._held[client] = held + 1
        self._count += 1
        return None

    def release(self, client: str) -> None:
        """Give back a place ``client`` took."""
        held = self._held.get(client, 0)
        if held <= 0:
            return
        if held == 1:
            del self._held[client]
        else:
            self._held[client] = held - 1
        self._count -= 1

    def held(self, client: str) -> int:
        """Places ``client`` holds."""
        return self._held.get(client, 0)

    @property
    def in_use(self) -> int:
        """Places taken by everyone together."""
        return self._count


def seconds_to_midnight(now: float) -> int:
    """Whole seconds from the Unix time ``now`` until the next midnight UTC (at least 1)."""
    moment = datetime.fromtimestamp(now, UTC)
    midnight = datetime.combine(moment.date() + timedelta(days=1), datetime.min.time(), UTC)
    return max(1, int((midnight - moment).total_seconds()) + 1)


class Limits:
    """Counts accepted checks per client and per UTC day, and says when one must wait.

    ``clock`` gives Unix time; tests pass a fake one.
    """

    def __init__(self, settings: WebSettings, *, clock: Callable[[], float] = time.time) -> None:
        self._settings = settings
        self._clock = clock
        self._starts: dict[str, deque[float]] = {}
        self._day = ""
        self._today = 0
        self._llm_today = 0

    def refusal(self, client: str) -> Refusal | None:
        """Why ``client`` may not start a check now, or ``None`` when it may."""
        now = self._clock()
        self._roll_day(now)
        settings = self._settings
        if self._today >= settings.jobs_per_day:
            return Refusal(
                503,
                f"The demo has reached its limit of {settings.jobs_per_day} checks for today. "
                "It starts again at midnight UTC; the command-line tool has no such limit.",
                seconds_to_midnight(now),
            )
        starts = self._recent(client, now)
        hour = [start for start in starts if start > now - HOUR]
        if len(hour) >= settings.jobs_per_ip_hour:
            wait = _wait(hour, settings.jobs_per_ip_hour, now, HOUR)
            return Refusal(
                429,
                f"You have started {len(hour)} checks in the last hour, the most this demo "
                f"allows. You can start another in {_duration(wait)}.",
                wait,
            )
        if len(starts) >= settings.jobs_per_ip_day:
            wait = _wait(list(starts), settings.jobs_per_ip_day, now, DAY)
            return Refusal(
                429,
                f"You have started {len(starts)} checks in the last 24 hours, the most this "
                f"demo allows. You can start another in {_duration(wait)}.",
                wait,
            )
        return None

    def llm_left(self) -> int:
        """Checks with language-model help that may still start today."""
        self._roll_day(self._clock())
        return max(0, self._settings.llm_jobs_per_day - self._llm_today)

    def record(self, client: str, *, llm: bool = False) -> None:
        """Count a check that ``client`` started, with or without language-model help."""
        now = self._clock()
        self._roll_day(now)
        self._recent(client, now).append(now)
        self._today += 1
        if llm:
            self._llm_today += 1

    def prune(self) -> None:
        """Forget clients that started nothing in the last 24 hours."""
        now = self._clock()
        for client in list(self._starts):
            if not self._recent(client, now):
                del self._starts[client]

    def _recent(self, client: str, now: float) -> deque[float]:
        """The start times of ``client`` in the last 24 hours, oldest first."""
        starts = self._starts.setdefault(client, deque())
        while starts and starts[0] <= now - DAY:
            starts.popleft()
        return starts

    def _roll_day(self, now: float) -> None:
        day = datetime.fromtimestamp(now, UTC).date().isoformat()
        if day != self._day:
            self._day = day
            self._today = 0
            self._llm_today = 0


def _wait(starts: list[float], allowed: int, now: float, window: float) -> int:
    """Seconds until fewer than ``allowed`` of ``starts`` (oldest first, all inside the window)
    fall in the last ``window`` seconds: until the start that many places from the end leaves
    it."""
    if allowed <= 0 or not starts:
        return int(window)
    return max(1, int(starts[len(starts) - allowed] + window - now) + 1)


def _duration(seconds: int) -> str:
    """``45 seconds``, ``12 minutes``, ``3 hours``: rounded up, for messages."""
    if seconds < 60:
        return f"{seconds} second{'s' if seconds != 1 else ''}"
    minutes = -(-seconds // 60)
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''}"
    hours = -(-minutes // 60)
    return f"{hours} hour{'s' if hours != 1 else ''}"
