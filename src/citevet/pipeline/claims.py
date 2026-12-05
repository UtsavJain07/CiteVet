"""The claim check of a run: does the abstract of each cited paper support the sentences citing it?

It runs after the references are checked, and only for references with a verified or
mismatched match: a reference not found has no abstract to judge against. For each, the sentences
citing it are taken in document order, each once, within the per-document limit
(``Settings.max_claim_sentences``), which is shared out so that every reference keeps its first
sentences before any reference gets more. The abstract of the matched record comes from the
scholarly sources (:mod:`citevet.claims.abstracts`); with one, the judge
(:mod:`citevet.claims.judge`) labels the sentences, one request per reference for up to eight
sentences; without one, every sentence is ``cant_tell`` and nothing is sent.

References are judged in the order the document first cites them. Once the model cannot answer
(the run's limit of ``Settings.max_claim_calls`` requests used up, the key refused, rate limits
too long), the remaining sentences are ``cant_tell``, "not judged", and no more abstracts are
fetched. Verdicts taken from the language-model cache cost no request.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from citevet.claims.abstracts import AbstractFinder
from citevet.claims.judge import ClaimJudge, ClaimVerdict
from citevet.claims.types import Citation, DocumentCitations
from citevet.config import Settings
from citevet.llm.client import GroqClient
from citevet.models import CheckResult, ClaimCheck, Reference, Verdict, Work
from citevet.net.types import Fetcher
from citevet.text import collapse_ws

__all__ = [
    "JUDGED_VERDICTS",
    "ClaimRun",
    "OnClaims",
    "check_claims",
    "citation_warnings",
    "claim_settings",
]

logger = logging.getLogger(__name__)

OnClaims = Callable[[int, int], None]
"""Called after the claims of each reference are judged, with how many references are done and
how many have claims to judge."""

JUDGED_VERDICTS = frozenset({Verdict.VERIFIED, Verdict.MISMATCH})
"""Verdicts whose matched record is the cited work, so its abstract can judge the citations."""

_LISTED_KEYS = 10


@dataclass(frozen=True, slots=True)
class ClaimRun:
    """What the claim check of one run did."""

    claims: int = 0
    judged: int = 0
    left_out: int = 0
    llm_calls: int = 0
    llm_tokens: int = 0
    llm_cache_hits: int = 0
    unavailable: str | None = None


@dataclass
class _Plan:
    """One reference to judge: its result and its citing sentences, each once."""

    position: int
    """Where the result sits in the run's results."""
    work: Work
    """The matched record, whose abstract judges the sentences."""
    citations: list[Citation]
    first_cited: int
    """Position of its first citation in the document."""


def claim_settings(settings: Settings) -> Settings:
    """Settings for the claim check's Groq client: language-model requests allowed, and the
    run's limit on them set to ``max_claim_calls``."""
    return settings.model_copy(update={"llm": True, "max_llm_calls": settings.max_claim_calls})


async def check_claims(
    results: Sequence[CheckResult],
    citations: DocumentCitations,
    *,
    http: Fetcher,
    client: GroqClient,
    settings: Settings,
    on_claims: OnClaims | None = None,
) -> tuple[list[CheckResult], ClaimRun]:
    """``results`` with the claims of every verified or mismatched reference, and what it took.

    ``citations`` are the document's citations, ``http`` the run's fetcher and ``client`` the
    Groq client for judging, whose run limit is the claim check's. Never raises for source or
    language-model failures.
    """
    plans, left_out = _plan(results, citations, settings.max_claim_sentences)
    finder = AbstractFinder(http, settings)
    await finder.prefetch(plan.work for plan in plans)
    judge = ClaimJudge(client, stop_when_unavailable=not settings.offline)
    updated = list(results)
    for done, plan in enumerate(plans, start=1):
        result = results[plan.position]
        sentences = [citation.sentence for citation in plan.citations]
        if client.stats().requests >= settings.max_claim_calls:
            # Checked before the abstract is fetched: the client would only refuse the request.
            judge.stop(
                f"the claim check's limit of {settings.max_claim_calls} requests is used up "
                "(CITEVET_MAX_CLAIM_CALLS)"
            )
        # Once the judge has stopped, the abstract would go unused: it is not fetched.
        abstract = None if judge.stopped is not None else await finder.find(plan.work)
        verdicts = await judge.judge(sentences, abstract.text if abstract else None)
        claims = [
            _claim_check(citation, verdict)
            for citation, verdict in zip(plan.citations, verdicts, strict=True)
        ]
        updated[plan.position] = result.model_copy(update={"claims": claims})
        if on_claims is not None:
            on_claims(done, len(plans))
    stats = client.stats()
    checked = [claim for result in updated for claim in result.claims]
    return updated, ClaimRun(
        claims=len(checked),
        judged=sum(claim.model is not None for claim in checked),
        left_out=left_out,
        llm_calls=stats.requests,
        llm_tokens=stats.tokens,
        llm_cache_hits=stats.cache_hits,
        unavailable=judge.stopped or stats.unavailable,
    )


def citation_warnings(
    citations: DocumentCitations, references: Sequence[Reference], *, bibliography: str
) -> list[str]:
    """Warnings for the person running the check: the reader's own, and cited keys that no
    entry of ``bibliography`` (a file name, or a description of several) holds."""
    warnings = list(citations.warnings)
    missing = citations.unresolved_keys(references)
    if missing:
        listed = ", ".join(missing[:_LISTED_KEYS])
        more = f" and {len(missing) - _LISTED_KEYS} more" if len(missing) > _LISTED_KEYS else ""
        subject = "1 cited key has" if len(missing) == 1 else f"{len(missing)} cited keys have"
        warnings.append(f"{subject} no entry in {bibliography}: {listed}{more}.")
    return warnings


def _plan(
    results: Sequence[CheckResult], citations: DocumentCitations, limit: int
) -> tuple[list[_Plan], int]:
    """The references to judge, in the order the document first cites them, each with its
    citing sentences within ``limit``, and how many sentences the limit left out."""
    order = {id(citation): position for position, citation in enumerate(citations.citations)}
    cited = citations.by_reference([result.reference for result in results])
    plans: list[_Plan] = []
    for position, result in enumerate(results):
        found = cited.get(result.reference.id)
        if not found or result.verdict not in JUDGED_VERDICTS or result.match is None:
            continue
        unique = _distinct(found)
        first = min(order.get(id(citation), 0) for citation in unique)
        plans.append(_Plan(position, result.match.work, unique, first))
    plans.sort(key=lambda plan: plan.first_cited)
    total = sum(len(plan.citations) for plan in plans)
    kept = _share_out([len(plan.citations) for plan in plans], limit)
    for plan, count in zip(plans, kept, strict=True):
        plan.citations = plan.citations[:count]
    plans = [plan for plan in plans if plan.citations]
    left_out = total - sum(len(plan.citations) for plan in plans)
    if left_out:
        logger.info(
            "the claim check is limited to %d citing sentences; %d more are not checked",
            limit,
            left_out,
        )
    return plans, left_out


def _distinct(citations: Sequence[Citation]) -> list[Citation]:
    """``citations`` without repeated sentences (up to case and spacing), first place kept."""
    seen: dict[str, Citation] = {}
    for citation in citations:
        seen.setdefault(collapse_ws(citation.sentence).casefold(), citation)
    return list(seen.values())


def _share_out(sizes: Sequence[int], limit: int) -> list[int]:
    """How many of each group to keep so at most ``limit`` are kept in all: one from every group
    in turn, then a second, and so on."""
    kept = [0] * len(sizes)
    remaining = max(0, limit)
    depth = 0
    while remaining > 0:
        added = False
        for index, size in enumerate(sizes):
            if remaining == 0:
                break
            if size > depth:
                kept[index] += 1
                remaining -= 1
                added = True
        if not added:
            break
        depth += 1
    return kept


def _claim_check(citation: Citation, verdict: ClaimVerdict) -> ClaimCheck:
    return ClaimCheck(
        sentence=citation.sentence,
        location=citation.location,
        label=verdict.label,
        quote=verdict.quote,
        reason=verdict.reason,
        model=verdict.model,
    )
