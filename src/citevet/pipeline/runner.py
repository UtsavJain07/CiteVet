"""Checking a whole input: references in parallel, results in input order, one report.

A run reads the fields of references taken from text first (the rules parser, then, with
language-model help on, the model for the strings the rules could not read), fetches the arXiv
records of the whole input in one request, and checks every reference with the lookup cascade,
whose recovery agent searches again for unmatched references when language-model help is on.
With the claim check on and the document's citations given, the sentences citing each matched
reference are then checked against its abstract (:mod:`citevet.pipeline.claims`).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from citevet import __version__
from citevet.agent.recover import RecoveryAgent
from citevet.claims.types import DocumentCitations
from citevet.config import Settings
from citevet.llm.client import GroqClient
from citevet.models import CheckResult, Reference, Report, RunStats, SourceStats
from citevet.net.http import HttpClient
from citevet.net.types import Fetcher
from citevet.pipeline.cascade import CacheTrackingFetcher, Cascade, Prefetched, prefetch
from citevet.pipeline.claims import ClaimRun, OnClaims, check_claims, claim_settings
from citevet.pipeline.duplicates import mark_duplicates
from citevet.pipeline.parse import parse_printed, parse_with_llm
from citevet.sources import build_sources

__all__ = ["OnClaims", "OnResult", "run"]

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
    llm: GroqClient | None = None,
    rules: bool = True,
    agent: bool = True,
    citations: DocumentCitations | None = None,
    on_claims: OnClaims | None = None,
    claims_llm: GroqClient | None = None,
) -> Report:
    """Check every reference and return the report, with results in input order.

    Without ``http``, an :class:`~citevet.net.http.HttpClient` is built from ``settings`` and
    closed at the end; a fetcher passed in is left open. References are checked
    ``settings.concurrency`` at a time, and each source still keeps to its own limits. A
    reference whose check fails unexpectedly gets an "incomplete" result and the run goes on.
    An exception raised by ``on_result`` stops the run and propagates.

    References taken from text (without an entry type or a title) are read by the rules parser
    first, unless ``rules`` is false. With ``settings.llm`` on, a Groq client is built (or
    ``llm`` is used and left open) to parse the strings the rules could not read and, unless
    ``agent`` is false, to run the recovery agent on references left without a match. With
    ``settings.llm`` off, ``llm`` is ignored and nothing is sent to a language model.

    With ``settings.claims`` on and the document's ``citations`` given, the sentences citing
    each verified or mismatched reference are checked against its abstract once every
    reference is checked, ``on_claims`` reporting progress. Judging uses a Groq client of its
    own, limited to ``settings.max_claim_calls`` requests (or ``claims_llm``, left open).
    Without ``citations``, or with the claim check off, no claim is checked.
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
                llm=llm,
                rules=rules,
                agent=agent,
                citations=citations,
                on_claims=on_claims,
                claims_llm=claims_llm,
            )
    if settings.llm and llm is None:
        async with GroqClient.from_settings(settings) as groq:
            return await run(
                references,
                settings=settings,
                http=http,
                input_name=input_name,
                warnings=warnings,
                on_result=on_result,
                llm=groq,
                rules=rules,
                agent=agent,
                citations=citations,
                on_claims=on_claims,
                claims_llm=claims_llm,
            )
    started = time.perf_counter()
    model = llm if settings.llm else None
    refs = parse_printed(references) if rules else list(references)
    if model is not None:
        refs = await parse_with_llm(refs, model)
    sources = build_sources(CacheTrackingFetcher(http), settings)
    prefetched = await prefetch(sources, refs)
    recovery = RecoveryAgent(model, sources) if model is not None and agent else None
    cascade = Cascade(sources, settings, recovery=recovery)
    results = await _check_all(cascade, prefetched, refs, settings.concurrency, on_result)
    mark_duplicates(results)
    claim_run: ClaimRun | None = None
    if settings.claims and citations is not None:
        results, claim_run = await _check_claims(
            results, citations, settings, http, claims_llm, on_claims
        )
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
            **_llm_stats(model),
            **_claim_stats(claim_run),
        ),
    )


async def _check_claims(
    results: list[CheckResult],
    citations: DocumentCitations,
    settings: Settings,
    http: Fetcher,
    client: GroqClient | None,
    on_claims: OnClaims | None,
) -> tuple[list[CheckResult], ClaimRun]:
    """The claim check, with a Groq client of its own unless ``client`` is given."""
    if client is not None:
        return await check_claims(
            results, citations, http=http, client=client, settings=settings, on_claims=on_claims
        )
    async with GroqClient.from_settings(claim_settings(settings)) as groq:
        return await check_claims(
            results, citations, http=http, client=groq, settings=settings, on_claims=on_claims
        )


def _claim_stats(claim_run: ClaimRun | None) -> dict[str, Any]:
    """The claim-check figures of :class:`~citevet.models.RunStats`."""
    if claim_run is None:
        return {}
    return {
        "claims": claim_run.claims,
        "claims_judged": claim_run.judged,
        "claims_left_out": claim_run.left_out,
        "claim_llm_calls": claim_run.llm_calls,
        "claim_llm_tokens": claim_run.llm_tokens,
        "claim_llm_cache_hits": claim_run.llm_cache_hits,
        "claims_unavailable": claim_run.unavailable,
    }


def _llm_stats(model: GroqClient | None) -> dict[str, Any]:
    """The language-model figures of :class:`~citevet.models.RunStats`."""
    if model is None:
        return {}
    stats = model.stats()
    return {
        "llm_calls": stats.requests,
        "llm_tokens": stats.tokens,
        "llm_cache_hits": stats.cache_hits,
        "llm_unavailable": stats.unavailable,
    }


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
