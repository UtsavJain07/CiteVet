"""A circuit breaker that stops calling a source that keeps failing, then probes it."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

__all__ = ["CircuitBreaker"]


class CircuitBreaker:
    """Refuses requests to one source after repeated failures or when told the source is down.

    ``failure_threshold`` consecutive failures open the breaker for ``cooldown`` seconds. When the
    cooldown is over the breaker is half-open: :meth:`check` lets exactly one trial request
    through. A success closes the breaker; a failure opens it for another cooldown. :meth:`trip`
    opens it on purpose, for a given time or for the rest of the run.

    Results that arrive while the breaker is open (from requests sent before it opened) are
    ignored, so a late success cannot cut a cooldown short.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if cooldown < 0:
            raise ValueError("cooldown must not be negative")
        self._threshold = failure_threshold
        self._cooldown = cooldown
        self._clock = clock
        self._failures = 0
        self._open = False
        self._until: float | None = None
        """When an open breaker turns half-open; ``None`` while open: for the rest of the run."""
        self._reason: str | None = None
        self._trial_since: float | None = None
        """When the current half-open trial was let through, if one is out."""

    @property
    def state(self) -> Literal["closed", "open", "half_open"]:
        """``closed`` (requests flow), ``open`` (refused) or ``half_open`` (a trial may go)."""
        if not self._open:
            return "closed"
        if self._cooling_down(self._clock()):
            return "open"
        return "half_open"

    def check(self) -> str | None:
        """``None`` if a request may be sent now, else the reason it may not.

        In the half-open state the first caller gets ``None`` and carries the trial; everyone else
        is refused until its result is recorded. A trial whose result never arrives (for example
        because the request was cancelled) is written off after one cooldown.
        """
        now = self._clock()
        refusal = self._refusal_at(now)
        if refusal is None and self._open:
            self._trial_since = now
        return refusal

    def record_success(self) -> None:
        """The source answered: reset the failure count, or close the breaker after a trial."""
        if self._open:
            if self._cooling_down(self._clock()):
                return
            self._close()
        self._failures = 0

    def record_failure(self, reason: str) -> None:
        """A request failed with ``reason`` (for example ``HTTP 503`` or ``timed out``)."""
        now = self._clock()
        if self._open:
            if self._cooling_down(now):
                return
            self._open_until(now + self._cooldown, f"still failing after a pause ({reason})")
            return
        self._failures += 1
        if self._failures >= self._threshold:
            self._open_until(now + self._cooldown, f"{self._failures} failures in a row ({reason})")

    def trip(self, reason: str, seconds: float | None) -> None:
        """Open the breaker for ``seconds``, or for the rest of the run when ``None``.

        An earlier trip that lasts longer stays in force, with its own reason.
        """
        now = self._clock()
        until = None if seconds is None else now + max(0.0, seconds)
        if self._open and self._cooling_down(now):
            if self._until is None:
                return
            if until is not None and until <= self._until:
                return
        self._open_until(until, reason)

    def _refusal(self) -> str | None:
        """Why :meth:`check` would refuse a request right now, without starting a trial."""
        return self._refusal_at(self._clock())

    def _refusal_at(self, now: float) -> str | None:
        if not self._open:
            return None
        if self._cooling_down(now):
            return self._reason
        if self._trial_since is not None and now - self._trial_since < self._cooldown:
            return self._reason
        return None

    def _cooling_down(self, now: float) -> bool:
        return self._until is None or now < self._until

    def _open_until(self, until: float | None, reason: str) -> None:
        self._open = True
        self._until = until
        self._reason = reason
        self._trial_since = None
        self._failures = 0

    def _close(self) -> None:
        self._open = False
        self._until = None
        self._reason = None
        self._trial_since = None
        self._failures = 0
