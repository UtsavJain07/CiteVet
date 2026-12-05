"""Evaluate the claim check's judge on public labelled data.

Usage::

    uv run --env-file .env python -m bench.claims_eval run [--dataset NAME|all] [--version V]
        [--max-calls N] [--max-tokens N] [--max-batches N] [--tokens-per-minute N]
        [--offline] [--fresh]
    uv run python -m bench.claims_eval metrics [--version V]

``run`` judges the items of ``bench/data/claims/`` (written by ``python -m bench.import_claims``)
with :class:`citevet.claims.judge.ClaimJudge` on Groq, as ``citevet check --claims`` does: the
claims that cite one paper go together with its abstract, at most
:data:`~citevet.claims.judge.MAX_SENTENCES_PER_CALL` to a request. Batches run in an order that
alternates between labels (see :func:`run_order`), so a run cut short by a cap still covers the
labels evenly. One result line per claim goes to ``bench/results/<V>/claims_<dataset>.jsonl``
after every batch, so a run that stops resumes where it stopped, and ``claims_run_meta.json``
records the judge (model, SHA-256 of its instructions, schema and source), the item files'
hashes, and the requests and tokens of every session. ``metrics`` recomputes
``claims_metrics.json`` and ``claims_tables.md`` from those files without any request; ``run``
does the same when it ends.

The Groq key comes from ``GROQ_API_KEY`` in the environment (for instance
``uv run --env-file .env ...``) and is never logged. Answers are cached in
``bench/.cache/claims/``, so running again costs nothing. Two caps hold over all the sessions
recorded in ``claims_run_meta.json``: ``--max-calls`` requests and ``--max-tokens`` tokens; a
request is sent only while its upper estimate still fits. The client may use the judge's model
only (:class:`OneModelBudget`), so every verdict comes from one model (each result records which),
and requests are paced to stay inside that model's per-minute token window (:class:`TokenWindow`).
A claim whose request could not be answered (a cap reached, Groq unavailable) is not stored and
is tried again by the next run.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import math
import os
import sys
import time
from collections import Counter, defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bench.common import RESULTS, sha256_file
from bench.import_claims import (
    CITATION_INTEGRITY,
    CLAIMS_CACHE,
    CLAIMS_DATA,
    DATASETS,
    SCIFACT,
    SEED,
    ClaimItem,
    items_path,
    read_claim_items,
)
from bench.import_external import seeded_order
from bench.metrics import (
    CLAIMS_METRICS_JSON,
    ClaimCost,
    ClaimsMetrics,
    JudgedClaim,
    before_guard,
    claim_label_metrics,
    integrity_metrics,
)
from bench.run import BenchError, LLMUsage, setup_logging, version_tag, write_atomic
from bench.tables import claims_tables
from citevet import __version__
from citevet.claims import judge as judge_module
from citevet.claims.abstracts import MAX_ABSTRACT_CHARS
from citevet.claims.judge import (
    JUDGE_MODEL,
    MAX_SENTENCES_PER_CALL,
    SYSTEM_PROMPT,
    VERDICT_SCHEMA,
    ClaimJudge,
    ClaimVerdict,
    JudgeClient,
    user_prompt,
)
from citevet.config import Settings
from citevet.errors import LLMUnavailable
from citevet.llm.budget import LLMBudget, llm_budget_path
from citevet.llm.cache import LLMCache
from citevet.llm.client import MODELS, GroqClient, LLMCall
from citevet.text import collapse_ws

__all__ = [
    "DEFAULT_MAX_CALLS",
    "DEFAULT_MAX_TOKENS",
    "SCIFACT_EXPECTED",
    "Batch",
    "ClaimResult",
    "ClaimsRunMeta",
    "Judge",
    "JudgeInfo",
    "OneModelBudget",
    "PacedClient",
    "SessionLimits",
    "TokenWindow",
    "compute_metrics",
    "estimated_tokens",
    "judge_info",
    "main",
    "make_batches",
    "open_judge_client",
    "run_order",
    "run_session",
    "write_metrics",
]

logger = logging.getLogger(__name__)

USER_AGENT = "citevet-bench"
RESULTS_PREFIX = "claims_"
META_NAME = "claims_run_meta.json"
TABLES_NAME = "claims_tables.md"
DEFAULT_MAX_CALLS = 160
"""Requests to Groq over every session: the evaluation shares the free quota with other work."""
DEFAULT_MAX_TOKENS = 120_000
"""Tokens over every session (Groq's free tier gives each model 200,000 a day)."""
TOKENS_PER_MINUTE = 7_000
"""Tokens that requests may reserve within one minute: under the 8,000 a minute that Groq's free
tier gives ``openai/gpt-oss-120b``."""
WINDOW_SECONDS = 60.0
MIN_INTERVAL = 3.0
"""Seconds between the starts of two requests sent to Groq (the client keeps two)."""

_CHARS_PER_TOKEN = 3.0
"""A low estimate, so that prompts are counted high."""
_PROMPT_OVERHEAD = 200
"""Tokens Groq wraps around the messages and the schema."""
_ANSWER_ALLOWANCE = (512, 128)
"""The answer allowance the judge asks for: reasoning, then tokens per sentence. Only used to
estimate a batch before it is sent; the requests themselves carry the judge's own figure."""

SCIFACT_EXPECTED = {
    "SUPPORT": "supported",
    "CONTRADICT": "not_supported",
    "NOT_ENOUGH_INFO": "cant_tell",
}
"""The label the judge should give for each SciFact label."""


# --- results and provenance ---------------------------------------------------------------------


class ClaimResult(BaseModel):
    """The judge's verdict on one item."""

    model_config = ConfigDict(extra="forbid")

    id: str
    dataset: str
    paper: str
    gold: str
    fine: str | None = None
    evidence_in_abstract: bool | None = None
    label: str
    """After the quote guard."""
    model_label: str | None = None
    """The label the model gave, before the guard."""
    quote: str | None = None
    quote_found: bool | None = None
    """Whether the model's quote is in the abstract; ``None`` when it gave none."""
    reason: str
    model: str | None = None
    """The model that answered; ``None`` when the answer gave no usable verdict for the claim."""
    batch: int
    batch_size: int
    abstract_cut: bool = False
    """Whether the abstract was longer than the judge reads (it is cut at a sentence end)."""

    @classmethod
    def of(cls, item: ClaimItem, verdict: ClaimVerdict, batch: Batch) -> ClaimResult:
        evidence = item.meta.get("evidence_in_abstract")
        return cls(
            id=item.id,
            dataset=item.dataset,
            paper=item.paper,
            gold=item.gold,
            fine=item.fine,
            evidence_in_abstract=evidence if isinstance(evidence, bool) else None,
            label=verdict.label.value,
            model_label=verdict.model_label.value if verdict.model_label is not None else None,
            quote=verdict.quote,
            quote_found=verdict.quote_found,
            reason=verdict.reason,
            model=verdict.model,
            batch=batch.number,
            batch_size=len(batch.items),
            abstract_cut=len(collapse_ws(item.abstract)) > MAX_ABSTRACT_CHARS,
        )


class JudgeInfo(BaseModel):
    """What judged the claims."""

    model_config = ConfigDict(extra="forbid")

    module: str
    model: str
    fallback: str | None = None
    prompt_sha256: str
    """SHA-256 of the instructions (the system message)."""
    schema_sha256: str
    """SHA-256 of the answer schema, keys sorted."""
    source_sha256: str
    """SHA-256 of the judge's source file, which also builds the user message and the guard."""
    max_sentences_per_call: int
    max_abstract_chars: int
    requested: dict[str, int] = Field(default_factory=dict)
    """Requests by what they asked for: ``model, reasoning effort, answer allowance``."""


class ClaimsSession(BaseModel):
    """One invocation of ``run``."""

    model_config = ConfigDict(extra="forbid")

    started: datetime
    finished: datetime
    datasets: list[str]
    batches: int = 0
    """Batches judged in this session."""
    claims: int = 0
    """Results stored in this session."""
    usage: dict[str, LLMUsage] = Field(default_factory=dict)
    """Requests, cache hits and tokens by dataset."""
    judge_source_sha256: str = ""
    stopped: str | None = None
    """Why the session ended before every claim was judged, if it did."""


class ClaimsRunMeta(BaseModel):
    """``claims_run_meta.json``: what produced the claim results of one version."""

    model_config = ConfigDict(extra="forbid")

    version: str
    judge: JudgeInfo
    data: dict[str, str] = Field(default_factory=dict)
    """SHA-256 of each item file the results come from."""
    sessions: list[ClaimsSession] = Field(default_factory=list)

    def usage(self, dataset: str | None = None) -> LLMUsage:
        """Requests and tokens over every session, for one dataset or all of them."""
        total = LLMUsage()
        for session in self.sessions:
            for name, usage in session.usage.items():
                if dataset is None or name == dataset:
                    total.add(usage)
        return total


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def judge_info() -> JudgeInfo:
    """The judge as it is now: model, hashes and limits."""
    source = Path(judge_module.__file__)
    others = [model for model in MODELS if model != JUDGE_MODEL]
    return JudgeInfo(
        module=judge_module.__name__,
        model=JUDGE_MODEL,
        fallback=others[0] if JUDGE_MODEL in MODELS and others else None,
        prompt_sha256=_sha256_text(SYSTEM_PROMPT),
        schema_sha256=_sha256_text(json.dumps(VERDICT_SCHEMA, sort_keys=True)),
        source_sha256=sha256_file(source),
        max_sentences_per_call=MAX_SENTENCES_PER_CALL,
        max_abstract_chars=MAX_ABSTRACT_CHARS,
    )


def read_run_meta(path: Path) -> ClaimsRunMeta | None:
    if not path.is_file():
        return None
    try:
        return ClaimsRunMeta.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise BenchError(f"{path} cannot be read: {exc}") from exc


def results_path(version: str, dataset: str, root: Path = RESULTS) -> Path:
    return root / version / f"{RESULTS_PREFIX}{dataset}.jsonl"


def read_claim_results(path: Path) -> dict[str, ClaimResult]:
    """The stored results by item id; a damaged line is an error, not a missing result."""
    if not path.is_file():
        return {}
    results: dict[str, ClaimResult] = {}
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                result = ClaimResult.model_validate_json(line)
            except ValidationError as exc:
                raise BenchError(f"{path.name} line {number} cannot be read: {exc}") from exc
            results[result.id] = result
    return results


def write_claim_results(path: Path, results: Mapping[str, ClaimResult]) -> None:
    lines = [results[key].model_dump_json() for key in sorted(results)]
    write_atomic(path, "".join(line + "\n" for line in lines))


# --- order and batches ----------------------------------------------------------------------------


def run_order(items: Sequence[ClaimItem], seed: int = SEED) -> list[ClaimItem]:
    """``items`` with the labels interleaved in proportion, each label's items in a seeded order.

    Each item is placed at ``(rank + 0.5) / count`` within its label, so the first part of the
    order holds every label in about its share of the dataset.
    """
    groups: dict[str, list[ClaimItem]] = defaultdict(list)
    for item in sorted(items, key=lambda item: item.id):
        groups[item.gold].append(item)
    keyed: list[tuple[float, str, str, ClaimItem]] = []
    for label, members in sorted(groups.items()):
        ordered = seeded_order(members, seed)
        keyed += [
            ((rank + 0.5) / len(ordered), label, item.id, item) for rank, item in enumerate(ordered)
        ]
    keyed.sort(key=lambda entry: entry[:3])
    return [entry[3] for entry in keyed]


@dataclass(frozen=True, slots=True)
class Batch:
    """Claims of one paper judged in one request."""

    number: int
    """1-based, in run order; stable for a given item file."""
    dataset: str
    paper: str
    items: tuple[ClaimItem, ...]

    @property
    def abstract(self) -> str:
        return self.items[0].abstract

    @property
    def sentences(self) -> list[str]:
        return [item.sentence for item in self.items]


def make_batches(
    items: Sequence[ClaimItem], size: int = MAX_SENTENCES_PER_CALL, seed: int = SEED
) -> list[Batch]:
    """The items of each paper in the fewest groups of at most ``size``, of near-equal length,
    ordered by the position of their first item in :func:`run_order`."""
    ordered = run_order(items, seed)
    position = {item.id: index for index, item in enumerate(ordered)}
    papers: dict[tuple[str, str], list[ClaimItem]] = defaultdict(list)
    for item in ordered:
        papers[(item.dataset, item.paper)].append(item)
    groups: list[list[ClaimItem]] = []
    for (_, paper), members in papers.items():
        if len({member.abstract for member in members}) > 1:
            raise BenchError(f"the items of {paper} disagree about its abstract")
        count = math.ceil(len(members) / size)
        step = math.ceil(len(members) / count)
        groups += [members[start : start + step] for start in range(0, len(members), step)]
    groups.sort(key=lambda group: position[group[0].id])
    return [
        Batch(number=number, dataset=group[0].dataset, paper=group[0].paper, items=tuple(group))
        for number, group in enumerate(groups, start=1)
    ]


def estimated_tokens(abstract: str, sentences: Sequence[str]) -> int:
    """An upper estimate of what one request counts against Groq's token limits: the prompt
    counted high, plus the whole answer allowance."""
    characters = (
        len(SYSTEM_PROMPT) + len(user_prompt(abstract, sentences)) + len(json.dumps(VERDICT_SCHEMA))
    )
    base, per_sentence = _ANSWER_ALLOWANCE
    answer = base + per_sentence * len(sentences)
    return math.ceil(characters / _CHARS_PER_TOKEN) + _PROMPT_OVERHEAD + answer


# --- pacing and caps ------------------------------------------------------------------------------


class TokenWindow:
    """Spaces requests: at least ``min_interval`` seconds apart, and with the tokens they reserve
    within any minute under ``per_minute``, so that the client seldom has to wait for Groq's
    per-minute limits itself (it gives up on waits longer than ``Settings.max_retry_wait``)."""

    def __init__(
        self,
        per_minute: int = TOKENS_PER_MINUTE,
        *,
        min_interval: float = MIN_INTERVAL,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._per_minute = per_minute
        self._min_interval = min_interval
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[tuple[float, int]] = deque()
        self._last: float | None = None

    async def wait_for(self, tokens: int) -> None:
        """Return once a request reserving ``tokens`` may be sent."""
        while True:
            now = self._clock()
            while self._sent and self._sent[0][0] <= now - WINDOW_SECONDS:
                self._sent.popleft()
            delay = 0.0
            if self._last is not None:
                delay = self._last + self._min_interval - now
            used = sum(reserved for _, reserved in self._sent)
            if self._sent and used + tokens > self._per_minute:
                delay = max(delay, self._sent[0][0] + WINDOW_SECONDS - now)
            if delay <= 0:
                return
            logger.debug("waiting %.1f s before the next request", delay)
            await self._sleep(delay)

    def record(self, tokens: int, at: float) -> None:
        """Count ``tokens`` reserved by a request sent at ``at`` (a time of the clock)."""
        self._sent.append((at, tokens))
        self._last = at if self._last is None else max(self._last, at)


class PacedClient:
    """Passes the judge's requests to a client, within the evaluation's limits.

    Before a request it waits for room in the per-minute window (:class:`TokenWindow`) and
    refuses with :class:`~citevet.errors.LLMUnavailable` a request whose upper estimate would
    take the tokens used past ``tokens_left``. It counts what each request asked for (model,
    reasoning effort and answer allowance), for the run's record.
    """

    def __init__(
        self,
        client: JudgeClient,
        *,
        tokens_left: int,
        window: TokenWindow | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._tokens_left = tokens_left
        self._window = window or TokenWindow(clock=clock)
        self._clock = clock
        self._start = len(client.history)
        self.requested: Counter[str] = Counter()

    @property
    def history(self) -> tuple[LLMCall, ...]:
        return self._client.history

    def tokens_used(self) -> int:
        """Tokens of the requests sent through this client so far."""
        return sum(call.tokens for call in self._client.history[self._start :])

    async def complete_json(
        self,
        model: str,
        system: str,
        user: str,
        schema: Mapping[str, Any],
        *,
        max_tokens: int,
        reasoning_effort: str = "low",
        schema_name: str = "answer",
        prefer_model: bool = False,
    ) -> dict[str, Any]:
        prompt = len(system) + len(user) + len(json.dumps(schema))
        estimate = math.ceil(prompt / _CHARS_PER_TOKEN) + _PROMPT_OVERHEAD + max_tokens
        if self.tokens_used() + estimate > self._tokens_left:
            raise LLMUnavailable("the evaluation's token cap would be passed")
        await self._window.wait_for(estimate)
        self.requested[f"{model}, {reasoning_effort}, {max_tokens}"] += 1
        before = len(self._client.history)
        started = self._clock()
        try:
            return await self._client.complete_json(
                model,
                system,
                user,
                schema,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                schema_name=schema_name,
                prefer_model=prefer_model,
            )
        finally:
            sent = sum(1 for call in self._client.history[before:] if call.outcome != "cached")
            if sent:
                self._window.record(estimate * sent, started)


class OneModelBudget(LLMBudget):
    """The client's request budget, refusing every model but the judge's.

    The client sends a request to whichever of its models can take it soonest, so on its own it
    would hand some of the judge's requests to the fallback model. Refusing that model keeps
    every verdict of the evaluation from one model; the client waits for the judge's model
    instead, up to ``Settings.max_retry_wait``.
    """

    def __init__(self, path: str | Path | None, *, model: str, max_calls: int) -> None:
        super().__init__(path, max_calls=max_calls)
        self.model = model

    def model_refusal(self, model: str) -> str | None:
        if model != self.model:
            return f"the evaluation uses {self.model} only"
        return super().model_refusal(model)

    def acquire(self, model: str) -> None:
        refusal = self.model_refusal(model)
        if refusal is not None:
            raise LLMUnavailable(refusal)
        super().acquire(model)


@contextlib.asynccontextmanager
async def open_judge_client(settings: Settings) -> AsyncIterator[GroqClient]:
    """The session's Groq client: the judge's model only, the daily counts and the answer cache
    next to ``settings.cache_path``."""
    budget = OneModelBudget(
        llm_budget_path(settings), model=JUDGE_MODEL, max_calls=settings.max_llm_calls
    )
    cache = LLMCache.from_settings(settings)
    try:
        async with GroqClient(settings, budget=budget, cache=cache) as client:
            yield client
    finally:
        budget.close()
        if cache is not None:
            cache.close()


# --- running ------------------------------------------------------------------------------------


class Judge(Protocol):
    """What the run needs from a judge (:class:`~citevet.claims.judge.ClaimJudge`)."""

    stopped: str | None

    async def judge(self, claims: Sequence[str], abstract: str | None) -> list[ClaimVerdict]: ...


class CallLog(Protocol):
    @property
    def history(self) -> tuple[LLMCall, ...]: ...


def usage_of(calls: Sequence[LLMCall]) -> LLMUsage:
    """Requests, cache hits and tokens of ``calls``."""
    sent = [call for call in calls if call.outcome != "cached"]
    return LLMUsage(
        requests=len(sent),
        answered=sum(1 for call in sent if call.outcome == "answered"),
        cache_hits=len(calls) - len(sent),
        prompt_tokens=sum(call.prompt_tokens for call in sent),
        completion_tokens=sum(call.completion_tokens for call in sent),
        reasoning_tokens=sum(call.reasoning_tokens for call in sent),
    )


@dataclass(frozen=True, slots=True)
class SessionLimits:
    max_batches: int | None = None
    """Batches to judge in this session at most (``None``: all that remain)."""


@dataclass(slots=True)
class SessionOutcome:
    batches: int = 0
    claims: int = 0
    usage: dict[str, LLMUsage] = field(default_factory=dict)
    stopped: str | None = None


async def run_session(
    batches: Sequence[Batch],
    judge: Judge,
    log: CallLog,
    results: dict[str, dict[str, ClaimResult]],
    *,
    save: Callable[[str], None],
    progress: Callable[[SessionOutcome], None] | None = None,
    limits: SessionLimits = SessionLimits(),
) -> SessionOutcome:
    """Judge every batch that has an unjudged item, storing results after each one.

    ``results`` holds the stored results by dataset, then item id; ``save(dataset)`` writes one
    dataset's results, and ``progress`` sees the session's outcome after every batch sent. A
    verdict no model gave is stored only when the batch's request was answered and the judge
    carries on: an answer that holds no usable verdict for a claim is the judge's real outcome.
    A failed request, or a judge that has stopped (a cap reached, Groq unavailable), leaves the
    claims for the next run, which tries again.
    """
    outcome = SessionOutcome()
    for batch in batches:
        stored = results.setdefault(batch.dataset, {})
        if all(item.id in stored for item in batch.items):
            continue
        if limits.max_batches is not None and outcome.batches >= limits.max_batches:
            outcome.stopped = f"the session's limit of {limits.max_batches} batches was reached"
            break
        before = len(log.history)
        verdicts = await judge.judge(batch.sentences, batch.abstract)
        calls = log.history[before:]
        outcome.usage.setdefault(batch.dataset, LLMUsage()).add(usage_of(calls))
        answered = any(call.outcome in ("answered", "cached") for call in calls)
        kept = 0
        for item, verdict in zip(batch.items, verdicts, strict=True):
            if verdict.model is None and (judge.stopped is not None or not answered):
                continue
            stored[item.id] = ClaimResult.of(item, verdict, batch)
            kept += 1
        if kept:
            save(batch.dataset)
            outcome.batches += 1
            outcome.claims += kept
            logger.info(
                "batch %d (%s, %s): %s",
                batch.number,
                batch.dataset,
                batch.paper,
                ", ".join(f"{verdict.label.value}" for verdict in verdicts),
            )
        if judge.stopped is not None:
            outcome.stopped = judge.stopped
        if progress is not None:
            progress(outcome)
        if outcome.stopped is not None:
            break
    return outcome


def judge_settings(*, offline: bool, max_calls: int, cache_dir: Path = CLAIMS_CACHE) -> Settings:
    """Settings for the Groq client: the evaluation's cache folder and User-Agent, and the
    request cap. The key and everything else come from the environment, never a ``.env`` file."""
    return Settings(
        _env_file=None,
        cache_path=cache_dir / "http-cache.sqlite3",
        use_cache=True,
        offline=offline,
        user_agent=os.environ.get("CITEVET_USER_AGENT") or USER_AGENT,
        llm=True,
        max_llm_calls=max_calls,
    )


@dataclass(frozen=True, slots=True)
class RunOptions:
    datasets: tuple[str, ...] = DATASETS
    version: str = __version__
    max_calls: int = DEFAULT_MAX_CALLS
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_batches: int | None = None
    tokens_per_minute: int = TOKENS_PER_MINUTE
    offline: bool = False
    fresh: bool = False


def _load_items(datasets: Sequence[str], data_dir: Path) -> dict[str, list[ClaimItem]]:
    items: dict[str, list[ClaimItem]] = {}
    for dataset in datasets:
        path = items_path(dataset, data_dir)
        if not path.is_file():
            raise BenchError(f"{path} does not exist; run python -m bench.import_claims first")
        items[dataset] = read_claim_items(path)
    return items


def _checked_meta(
    meta: ClaimsRunMeta | None,
    options: RunOptions,
    current: JudgeInfo,
    hashes: Mapping[str, str],
) -> ClaimsRunMeta:
    """The run metadata to continue, refusing to mix results of another judge or other items."""
    if meta is None:
        return ClaimsRunMeta(version=options.version, judge=current, data=dict(hashes))
    if not options.fresh:
        before = meta.judge
        if (before.model, before.prompt_sha256, before.schema_sha256) != (
            current.model,
            current.prompt_sha256,
            current.schema_sha256,
        ):
            raise BenchError(
                "the stored results come from another judge (model, instructions or schema); "
                "rerun with --fresh to judge every claim again"
            )
        for name, digest in hashes.items():
            if meta.data.get(name, digest) != digest:
                raise BenchError(
                    f"{name} changed since its results were stored; rerun with --fresh"
                )
    requested = dict(meta.judge.requested)
    meta.judge = current.model_copy(update={"requested": requested})
    meta.data.update(hashes)
    return meta


async def run(
    options: RunOptions,
    *,
    results_root: Path = RESULTS,
    data_dir: Path = CLAIMS_DATA,
    open_client: Callable[
        [Settings], contextlib.AbstractAsyncContextManager[GroqClient]
    ] = open_judge_client,
    window: TokenWindow | None = None,
) -> SessionOutcome:
    """One session of ``run``: judge what is left within the caps and record the session.

    ``open_client`` builds the Groq client from the session's settings; ``window`` paces the
    requests (by default :data:`MIN_INTERVAL` apart and ``options.tokens_per_minute``).
    """
    items = _load_items(options.datasets, data_dir)
    folder = results_root / options.version
    meta_path = folder / META_NAME
    hashes = {
        items_path(name, data_dir).name: sha256_file(items_path(name, data_dir)) for name in items
    }
    meta = _checked_meta(read_run_meta(meta_path), options, judge_info(), hashes)
    results = {
        name: {}
        if options.fresh
        else read_claim_results(results_path(options.version, name, results_root))
        for name in items
    }
    used = meta.usage()
    calls_left = options.max_calls - used.requests
    tokens_left = options.max_tokens - used.tokens
    if calls_left <= 0 or tokens_left <= 0:
        raise BenchError(
            f"the caps are used up: {used.requests} requests and {used.tokens:,} tokens so far"
        )
    batches = [batch for name in items for batch in make_batches(items[name])]
    pending = [
        batch
        for batch in batches
        if not all(item.id in results[batch.dataset] for item in batch.items)
    ]
    logger.info(
        "%d of %d batches to judge, at most about %s tokens; caps left: %d requests, %s tokens",
        len(pending),
        len(batches),
        f"{sum(estimated_tokens(batch.abstract, batch.sentences) for batch in pending):,}",
        calls_left,
        f"{tokens_left:,}",
    )
    started = datetime.now(UTC)
    session = ClaimsSession(
        started=started,
        finished=started,
        datasets=list(items),
        judge_source_sha256=meta.judge.source_sha256,
    )
    requested_before = Counter(meta.judge.requested)

    def save(dataset: str) -> None:
        write_claim_results(results_path(options.version, dataset, results_root), results[dataset])

    def record(outcome: SessionOutcome, requested: Mapping[str, int]) -> None:
        """Write the session so far, so that the caps still count it if the run is killed."""
        session.finished = datetime.now(UTC)
        session.batches = outcome.batches
        session.claims = outcome.claims
        session.usage = {name: usage.model_copy() for name, usage in outcome.usage.items()}
        session.stopped = outcome.stopped
        if outcome.usage and not any(kept is session for kept in meta.sessions):
            meta.sessions.append(session)
        meta.judge.requested = dict(requested_before + Counter(requested))
        write_atomic(meta_path, meta.model_dump_json(indent=2) + "\n")

    settings = judge_settings(offline=options.offline, max_calls=calls_left)
    async with open_client(settings) as client:
        paced = PacedClient(
            client,
            tokens_left=tokens_left,
            window=window or TokenWindow(options.tokens_per_minute),
        )
        judge = ClaimJudge(paced, model=JUDGE_MODEL, stop_when_unavailable=True)
        outcome = await run_session(
            batches,
            judge,
            paced,
            results,
            save=save,
            progress=lambda current: record(current, paced.requested),
            limits=SessionLimits(max_batches=options.max_batches),
        )
    for dataset in items:
        if options.fresh and not results[dataset]:
            results_path(options.version, dataset, results_root).unlink(missing_ok=True)
    record(outcome, paced.requested)
    total = meta.usage()
    logger.info(
        "judged %d claim(s) in %d batch(es); %d request(s), %d cache hit(s), %s tokens this "
        "session; %d requests and %s tokens over all sessions%s",
        outcome.claims,
        outcome.batches,
        sum(usage.requests for usage in outcome.usage.values()),
        sum(usage.cache_hits for usage in outcome.usage.values()),
        f"{sum(usage.tokens for usage in outcome.usage.values()):,}",
        total.requests,
        f"{total.tokens:,}",
        f"; stopped: {outcome.stopped}" if outcome.stopped else "",
    )
    return outcome


# --- metrics ------------------------------------------------------------------------------------


def judged_claim(result: ClaimResult) -> JudgedClaim:
    """A result as the claim metrics read it: SciFact's labels become the expected labels."""
    expected = (
        SCIFACT_EXPECTED.get(result.gold, result.gold) if result.dataset == SCIFACT else result.gold
    )
    return JudgedClaim(
        expected=expected,
        label=result.label,
        model_label=result.model_label,
        quote_found=result.quote_found,
        evidence_in_abstract=result.evidence_in_abstract,
        fine=result.fine,
    )


def _cost(
    dataset: str, results: Mapping[str, ClaimResult], meta: ClaimsRunMeta | None
) -> ClaimCost:
    usage = meta.usage(dataset) if meta is not None else LLMUsage()
    models = Counter(result.model or "none" for result in results.values())
    return ClaimCost(
        claims=len(results),
        batches=len({result.batch for result in results.values()}),
        requests=usage.requests,
        cache_hits=usage.cache_hits,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        models=dict(sorted(models.items())),
    )


def compute_metrics(version: str, results_root: Path = RESULTS) -> ClaimsMetrics:
    """The claim metrics of ``version`` from its stored results; nothing is fetched."""
    meta = read_run_meta(results_root / version / META_NAME)
    stored = {
        name: read_claim_results(results_path(version, name, results_root)) for name in DATASETS
    }
    if not any(stored.values()):
        raise BenchError(f"no claim results in {results_root / version}")
    judge = meta.judge.model_dump(exclude={"requested"}) if meta is not None else {}
    if meta is not None:
        judge["requested"] = meta.judge.requested
        judge["reasoning_effort"] = _reasoning_effort(meta.judge.requested)
    scifact = [judged_claim(result) for result in stored[SCIFACT].values()]
    integrity = [judged_claim(result) for result in stored[CITATION_INTEGRITY].values()]
    return ClaimsMetrics(
        version=version,
        judge=judge,
        scifact=claim_label_metrics(scifact) if scifact else None,
        scifact_before_guard=claim_label_metrics(before_guard(scifact)) if scifact else None,
        citation_integrity=integrity_metrics(integrity) if integrity else None,
        citation_integrity_before_guard=(
            integrity_metrics(before_guard(integrity)) if integrity else None
        ),
        cost={name: _cost(name, results, meta) for name, results in stored.items() if results},
    )


def _reasoning_effort(requested: Mapping[str, int]) -> str | None:
    """The reasoning effort the requests asked for, when they all asked for the same."""
    efforts = {key.split(", ")[1] for key in requested if key.count(", ") == 2}
    return efforts.pop() if len(efforts) == 1 else None


def write_metrics(version: str, results_root: Path = RESULTS) -> ClaimsMetrics:
    """Compute the metrics of ``version`` and write ``claims_metrics.json`` and the tables."""
    metrics = compute_metrics(version, results_root)
    folder = results_root / version
    write_atomic(folder / CLAIMS_METRICS_JSON, metrics.model_dump_json(indent=2) + "\n")
    write_atomic(folder / TABLES_NAME, claims_tables(metrics))
    return metrics


# --- command line -------------------------------------------------------------------------------


def _count(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = -1
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive whole number, got {value!r}")
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m bench.claims_eval",
        description="Evaluate the claim check's judge on SciFact and Citation-Integrity.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="judge the claims not judged yet")
    run_parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    run_parser.add_argument("--max-calls", type=_count, default=DEFAULT_MAX_CALLS)
    run_parser.add_argument("--max-tokens", type=_count, default=DEFAULT_MAX_TOKENS)
    run_parser.add_argument("--max-batches", type=_count, default=None)
    run_parser.add_argument("--tokens-per-minute", type=_count, default=TOKENS_PER_MINUTE)
    run_parser.add_argument("--offline", action="store_true", help="use cached answers only")
    run_parser.add_argument(
        "--fresh", action="store_true", help="discard the stored results of these datasets"
    )
    metrics_parser = commands.add_parser("metrics", help="recompute the metrics and tables")
    for sub in (run_parser, metrics_parser):
        sub.add_argument("--version", type=version_tag, default=__version__)
        sub.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(verbose=args.verbose)
    try:
        if args.command == "run":
            options = RunOptions(
                datasets=DATASETS if args.dataset == "all" else (args.dataset,),
                version=args.version,
                max_calls=args.max_calls,
                max_tokens=args.max_tokens,
                max_batches=args.max_batches,
                tokens_per_minute=args.tokens_per_minute,
                offline=args.offline,
                fresh=args.fresh,
            )
            asyncio.run(run(options))
        metrics = write_metrics(args.version)
    except BenchError as exc:
        logger.error("%s", exc)
        return 2
    sys.stdout.write(claims_tables(metrics))
    logger.info("wrote %s and %s", CLAIMS_METRICS_JSON, TABLES_NAME)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
