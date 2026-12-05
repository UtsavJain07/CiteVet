"""Checking a whole input: references in parallel, results in input order, one report."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from citevet import __version__
from citevet.config import Settings
from citevet.models import CheckResult, Reference, Report, RunStats, SourceStats
from citevet.net.http import HttpClient
from citevet.net.types import Fetcher
from citevet.pipeline.cascade import CacheTrackingFetcher, Cascade, Prefetched, prefetch
from citevet.pipeline.duplicates import mark_duplicates
from citevet.sources import build_sources

__all__ = ["OnResult", "run"]

logger = logging.getLogger(__name__)

OnResult = Callable[[CheckResult, int, int], None]
"""Called after each reference is checked with the result, how many are done, and the total.
Results arrive in the order they finish, not in input order."""


@runtime_checkable
class _ReportsStats(Protocol):
    def stats(self) -> dict[str, SourceStats]: ...


async def run(
    references: Sequence[Reference],
    *,
    settings: Settings,
    http: Fetcher | None = None,
    input_name: str | None = None,
    warnings: Sequence[str] = (),
    on_result: OnResult | None = None,
) -> Report:
    """Check every reference and return the report, with results in input order.

    Without ``http``, an :class:`~citevet.net.http.HttpClient` is built from ``settings`` and
    closed at the end; a fetcher passed in is left open. References are checked
    ``settings.concurrency`` at a time, and each source still keeps to its own limits. A
    reference whose check fails unexpectedly gets an "incomplete" result and the run goes on.
    An exception raised by ``on_result`` stops the run and propagates.
    """
    if http is None:
        async with HttpClient.from_settings(settings) as client:
            return await run(
                references,
                settings=settings,
                http=client,
                input_name=input_name,
                warnings=warnings,
                on_result=on_result,
            )
    started = time.perf_counter()
    sources = build_sources(CacheTrackingFetcher(http), settings)
    prefetched = await prefetch(sources, references)
    results = await _check_all(
        Cascade(sources, settings), prefetched, references, settings.concurrency, on_result
    )
    mark_duplicates(results)
    seconds = time.perf_counter() - started
    logger.debug("checked %d reference(s) in %.1f s", len(results), seconds)
    return Report(
        version=__version__,
        created_at=datetime.now(UTC),
        input=Path(input_name).name if input_name else None,
        results=results,
        warnings=list(warnings),
        stats=RunStats(
            references=len(results),
            seconds=round(seconds, 3),
            sources=http.stats() if isinstance(http, _ReportsStats) else {},
        ),
    )


async def _check_all(
    cascade: Cascade,
    prefetched: Prefetched,
    references: Sequence[Reference],
    concurrency: int,
    on_result: OnResult | None,
) -> list[CheckResult]:
    semaphore = asyncio.Semaphore(concurrency)

    async def check(position: int, ref: Reference) -> tuple[int, CheckResult]:
        async with semaphore:
            return position, await cascade.check(ref, prefetched)

    tasks = [asyncio.create_task(check(position, ref)) for position, ref in enumerate(references)]
    results: dict[int, CheckResult] = {}
    try:
        for finished in asyncio.as_completed(tasks):
            position, result = await finished
            results[position] = result
            if on_result is not None:
                on_result(result, len(results), len(tasks))
    finally:
        # Matters only when the loop stops early (a failing callback, or cancellation): the
        # checks still running are cancelled and awaited so none outlives the run.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return [results[position] for position in range(len(tasks))]
