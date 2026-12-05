"""A controllable clock for the HTTP layer's tests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable


class FakeTime:
    """A clock that moves only when a coroutine sleeps on it or a test advances it.

    ``sleep`` moves the clock forward by the requested time at once, so code that waits runs
    instantly while still seeing the time pass. Every sleep is recorded in ``sleeps``, and
    ``on_sleep`` (if set) is called with the duration before the clock moves.
    """

    def __init__(self, start: float = 1_000.0) -> None:
        self.start = start
        self.now = start
        self.sleeps: list[float] = []
        self.on_sleep: Callable[[float], None] | None = None

    def __call__(self) -> float:
        return self.now

    @property
    def elapsed(self) -> float:
        return self.now - self.start

    def advance(self, seconds: float) -> None:
        self.now += seconds

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        if self.on_sleep is not None:
            self.on_sleep(seconds)
        self.now += max(0.0, seconds)
        # Give other tasks a turn, as a real sleep would.
        await asyncio.sleep(0)
