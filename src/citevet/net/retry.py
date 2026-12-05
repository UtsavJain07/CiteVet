"""When to retry a request and how long to wait first."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

__all__ = ["RETRY_STATUSES", "backoff_delay", "parse_retry_after"]

RETRY_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
"""Statuses that mean "try again later". The client treats any other 5xx the same way."""

_MAX_EXPONENT = 60
"""Beyond this many doublings every realistic ``cap`` has long been reached."""


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """Seconds to wait according to a ``Retry-After`` header value.

    Accepts delta-seconds (``"120"``) and HTTP-dates (``"Wed, 21 Oct 2026 07:28:00 GMT"``). A
    negative number or a date in the past gives 0; a missing or unparseable value gives ``None``.
    ``now`` is the reference time for dates and defaults to the current time; a naive datetime is
    taken to be UTC, as HTTP-dates always are.
    """
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        return _seconds_until(text, now)
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def _seconds_until(text: str, now: datetime | None) -> float | None:
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    reference = now if now is not None else datetime.now(UTC)
    return max(0.0, (_as_utc(when) - _as_utc(reference)).total_seconds())


def _as_utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment


def backoff_delay(
    attempt: int,
    *,
    base: float = 1.0,
    cap: float = 30.0,
    rng: random.Random | None = None,
) -> float:
    """Seconds to wait before retry number ``attempt`` (0 for the first retry).

    The ceiling doubles with every attempt, from ``base`` up to ``cap``. Half of it is always waited
    and the other half is random ("equal jitter"): clients that failed together spread out when they
    retry, and no retry comes sooner than half the ceiling.
    """
    ceiling = min(cap, base * 2.0 ** min(max(attempt, 0), _MAX_EXPONENT))
    half = ceiling / 2
    # Jitter only needs to be unpredictable enough to spread retries out, not secure.
    jitter = rng.uniform(0, half) if rng is not None else random.uniform(0, half)  # noqa: S311
    return half + jitter
