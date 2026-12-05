"""Check one benchmark dataset with CiteVet and store one result line per item.

Usage::

    uv run python -m bench.run --dataset real [--split dev|test|all]
        [--config full|raw|llm|agent|crossref|ids] [--offline] [--limit N]
        [--retry-incomplete | --fresh] [--max-llm-calls N] [--version-tag V]

Items are read from ``bench/data/<dataset>/*.jsonl``, or from
``bench/data/external/<dataset>.jsonl`` for imported datasets; the seeded faults are
``bench/data/seeded/{dev,test}.jsonl``. Results go to
``bench/results/<version>/<dataset>__<config>.jsonl``, written a chunk of items at a time, so a
run that stops part-way resumes where it stopped. ``--retry-incomplete`` checks again only the
items whose stored verdict is "incomplete" (a source was out of reach), and ``--fresh`` discards
the stored results of the selected split first. ``--limit N`` checks at most N items, which
keeps a run within a source's daily budget. ``run_meta.json`` beside the results records what
produced them.

A raw item (a reference as printed) becomes a reference the way a pasted list's entries do,
with the identifiers found in its text. The configs differ in what reads its fields before the
lookups (see :data:`CONFIGS`): nothing (``raw``), the rules parser (``full``, the default
behaviour), the rules then a language model on Groq (``llm``), and the same with the recovery
agent searching again for references left without a match (``agent``). BibTeX items need no
parsing, so for them only the agent changes anything.

Test-split items are frozen: they run only while their file still has the sha256 recorded in
``bench/data/hashes.json``.

Settings come from the options and the process environment, never from a ``.env`` file, so a
run cannot pick up local configuration unnoticed. ``CITEVET_USER_AGENT`` replaces the
``citevet-bench`` User-Agent; a contact address (``CITEVET_CONTACT_EMAIL``) and API keys are
used only when set in the environment, and ``run_meta.json`` records whether they were, never
their values. The ``llm`` and ``agent`` configs need ``GROQ_API_KEY`` in the environment (for
instance ``uv run --env-file .env python -m bench.run ...``). One Groq client serves a whole
session, so ``--max-llm-calls`` (default 40, at most :data:`MAX_LLM_CALLS`) caps the requests
of the session, and ``run_meta.json`` records the requests and tokens each session used. Answers
are cached next to the HTTP cache, so a repeated question costs nothing. Run one dataset at a
time: rate limits are kept per process.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import re
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bench.common import (
    DATA,
    HTTP_CACHE,
    RESULTS,
    Item,
    Label,
    Split,
    git_commit,
    read_items,
    sha256_file,
)
from citevet import __version__
from citevet.config import ALL_SOURCES, Settings
from citevet.extract.bib import parse_bib
from citevet.extract.split import RawEntry, make_reference
from citevet.llm.client import GroqClient, LLMStats
from citevet.match.score import DEFAULT as THRESHOLDS
from citevet.models import (
    Attempt,
    AttemptStatus,
    CheckResult,
    FieldName,
    Flag,
    Issue,
    Reference,
    Report,
    Severity,
    SourceStats,
    Verdict,
    Work,
)
from citevet.net.http import HttpClient
from citevet.net.types import Fetcher
from citevet.pipeline.runner import run as check_references

__all__ = [
    "CONFIGS",
    "FLAGGED",
    "MAX_LLM_CALLS",
    "BenchError",
    "CheckReferences",
    "Config",
    "Dataset",
    "LLMUsage",
    "MatchedRecord",
    "ResultLine",
    "ResultsFile",
    "RunMeta",
    "RunOptions",
    "RunSummary",
    "bench_settings",
    "check_with_pipeline",
    "load_dataset",
    "main",
    "open_groq",
    "read_meta",
    "read_results",
    "result_files",
    "result_line",
    "run_dataset",
    "setup_logging",
    "to_reference",
]

logger = logging.getLogger(__name__)

CHUNK_SIZE = 25
"""Items checked per call to the pipeline; each finished chunk is written before the next."""
USER_AGENT = "citevet-bench"
META_NAME = "run_meta.json"
SPLITS: tuple[Split, ...] = ("dev", "test")
SEEDED = "seeded"
EXTERNAL = "external"
FLAGGED = frozenset({Verdict.NOT_FOUND, Verdict.MISMATCH})
"""Verdicts that tell the user a reference is wrong."""
AUTHORS_KEPT = 3
"""Family names of a matched record kept in a result line."""
DEFAULT_LLM_CALLS: int = Settings.model_fields["max_llm_calls"].default
MAX_LLM_CALLS = 120
"""The most language-model requests a session may be allowed. Groq's free tier gives each model
1,000 requests and 200,000 tokens a day; a few sessions of this size stay well within that."""

SplitChoice = Literal["dev", "test", "all"]
Mode = Literal["resume", "retry", "fresh"]

_DATASET_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_]*")
_VERSION_TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")


class BenchError(Exception):
    """A problem with the benchmark's data, stored results or options. The run stops."""


# --- configurations ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Config:
    """One way of running CiteVet over a dataset."""

    description: str
    sources: tuple[str, ...] = ALL_SOURCES
    lookup: Literal["full", "identifiers"] = "full"
    rules: bool = True
    """Whether the rules parser reads printed references before the lookups."""
    llm: bool = False
    """Whether a language model parses the printed references the rules could not read."""
    agent: bool = False
    """Whether the recovery agent searches again for references left without a match (it
    needs ``llm``)."""

    def describe(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "sources": list(self.sources),
            "lookup": self.lookup,
            "rules": self.rules,
            "llm": self.llm,
            "agent": self.agent,
        }


CONFIGS: dict[str, Config] = {
    "raw": Config(
        "Every source; printed references are searched as printed, without the rules parser.",
        rules=False,
    ),
    "full": Config(
        "Every source: identifier lookups, then searches; printed references are read by the "
        "rules parser first."
    ),
    "llm": Config(
        "As full, and a language model on Groq parses the printed references the rules cannot.",
        llm=True,
    ),
    "agent": Config(
        "As llm, and the recovery agent searches again for references left without a match.",
        llm=True,
        agent=True,
    ),
    "crossref": Config(
        "Crossref, DataCite and doi.org only.", sources=("crossref", "datacite", "doiorg")
    ),
    "ids": Config(
        "DOI, arXiv id and ISBN lookups only; nothing is searched.", lookup="identifiers"
    ),
}
"""Listed in the order tables show them."""


def bench_settings(
    config: str,
    *,
    offline: bool = False,
    cache_path: Path = HTTP_CACHE,
    max_llm_calls: int = DEFAULT_LLM_CALLS,
) -> Settings:
    """Settings for one configuration, with the benchmark's cache and User-Agent.

    A ``.env`` file is ignored; everything not set here (contact address, API keys, the Groq
    key, timeouts, concurrency) comes from the process environment or the defaults. Language-
    model help and its request cap follow the config and ``max_llm_calls`` only.
    """
    if config not in CONFIGS:
        raise BenchError(f"unknown config {config!r}; choose from {', '.join(CONFIGS)}")
    if not 0 <= max_llm_calls <= MAX_LLM_CALLS:
        raise BenchError(f"max_llm_calls must be between 0 and {MAX_LLM_CALLS}")
    spec = CONFIGS[config]
    return Settings(
        _env_file=None,
        cache_path=cache_path,
        use_cache=True,
        offline=offline,
        user_agent=os.environ.get("CITEVET_USER_AGENT") or USER_AGENT,
        sources=spec.sources,
        lookup=spec.lookup,
        llm=spec.llm,
        max_llm_calls=max_llm_calls,
    )


def describe_settings(settings: Settings) -> dict[str, Any]:
    """What a run used, for ``run_meta.json``: credentials only as present or absent."""
    described: dict[str, Any] = {
        "sources": list(settings.sources),
        "lookup": settings.lookup,
        "offline": settings.offline,
        "concurrency": settings.concurrency,
        "timeout": settings.timeout,
        "max_retry_wait": settings.max_retry_wait,
        # A custom User-Agent may carry a contact address, so only its default is written out.
        "user_agent": USER_AGENT if settings.user_agent == USER_AGENT else "custom",
        "contact_email": settings.contact_email is not None,
        "openalex_api_key": settings.openalex_api_key is not None,
        "semantic_scholar_api_key": settings.semantic_scholar_api_key is not None,
    }
    if settings.llm:
        described["llm"] = True
        described["groq_api_key"] = settings.groq_api_key is not None
        described["max_llm_calls"] = settings.max_llm_calls
    return described


# --- datasets ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Dataset:
    """The items of one dataset, by the file they come from."""

    name: str
    data_dir: Path
    files: Mapping[Path, Sequence[Item]]

    @property
    def items(self) -> list[Item]:
        """Every item: the dev split first, each split in id order."""
        every = [item for items in self.files.values() for item in items]
        return sorted(every, key=lambda item: (SPLITS.index(item.split), item.id))

    def key(self, path: Path) -> str:
        """``path`` as ``bench/data/hashes.json`` names it: relative to the data folder."""
        return path.relative_to(self.data_dir).as_posix()

    def hashes(self) -> dict[str, str]:
        return {self.key(path): sha256_file(path) for path in self.files}

    def counts(self) -> dict[str, int]:
        """Items per split."""
        totals = Counter(item.split for item in self.items)
        return {split: totals[split] for split in SPLITS if totals[split]}

    def file_keys(self) -> dict[str, str]:
        """The file (as :meth:`key` names it) of every item, by item id."""
        return {item.id: self.key(path) for path, items in self.files.items() for item in items}


def dataset_files(name: str, data_dir: Path = DATA) -> list[Path]:
    """The item files of dataset ``name``.

    A folder ``<data>/<name>/`` holds the dataset's ``*.jsonl`` files, except for the seeded
    faults, whose folder also keeps their raw material, so only ``dev.jsonl`` and ``test.jsonl``
    count there. Without a folder, ``<data>/external/<name>.jsonl`` is the dataset.
    """
    if not _DATASET_NAME_RE.fullmatch(name) or name == EXTERNAL:
        raise BenchError(f"{name!r} is not a dataset name")
    folder = data_dir / name
    if name == SEEDED:
        return [path for split in SPLITS if (path := folder / f"{split}.jsonl").is_file()]
    if folder.is_dir():
        return sorted(path for path in folder.glob("*.jsonl") if path.is_file())
    external = data_dir / EXTERNAL / f"{name}.jsonl"
    return [external] if external.is_file() else []


def load_dataset(name: str, data_dir: Path = DATA) -> Dataset:
    """Read every item of dataset ``name``; raises :class:`BenchError` on bad or missing data."""
    files = dataset_files(name, data_dir)
    if not files:
        raise BenchError(f"no item files for dataset {name!r} under {data_dir}")
    loaded: dict[Path, list[Item]] = {}
    seen: set[str] = set()
    for path in files:
        where = path.relative_to(data_dir).as_posix()
        try:
            items = read_items(path)
        except ValueError as exc:
            raise BenchError(f"{where} is not a file of benchmark items: {exc}") from exc
        for item in items:
            if item.dataset != name:
                raise BenchError(f"{where}: item {item.id} belongs to dataset {item.dataset!r}")
            if item.id in seen:
                raise BenchError(f"{where}: item id {item.id} appears more than once")
            seen.add(item.id)
        loaded[path] = items
    return Dataset(name=name, data_dir=data_dir, files=loaded)


def read_hashes(data_dir: Path = DATA) -> dict[str, str]:
    """The frozen hashes in ``<data>/hashes.json``, by path relative to the data folder."""
    path = data_dir / "hashes.json"
    if not path.is_file():
        return {}
    try:
        hashes = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise BenchError(f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(hashes, dict) or not all(isinstance(v, str) for v in hashes.values()):
        raise BenchError(f"{path.name} must map file paths to sha256 strings")
    return {str(key): str(value) for key, value in hashes.items()}


def check_frozen(dataset: Dataset, items: Iterable[Item], hashes: Mapping[str, str]) -> None:
    """Refuse to run test items whose file differs from its frozen hash, or has none."""
    wanted = {item.id for item in items if item.split == "test"}
    for path, file_items in dataset.files.items():
        if not any(item.id in wanted for item in file_items):
            continue
        key = dataset.key(path)
        frozen = hashes.get(key)
        if frozen is None:
            raise BenchError(
                f"{key} holds test items but hashes.json has no hash for it; "
                "freeze the file before running its test split"
            )
        actual = sha256_file(path)
        if actual != frozen:
            raise BenchError(
                f"{key} has changed since its test split was frozen "
                f"(sha256 {actual[:12]}, frozen {frozen[:12]}); its test items are not run"
            )


def to_reference(item: Item, index: int = 0) -> Reference:
    """The reference CiteVet checks for ``item``; its id is the item's id.

    A raw item becomes what an entry of a pasted list becomes: its text, with the DOI, arXiv id
    and ISBN found in it as the list reader finds them. Its other fields are left to the
    pipeline's parsers.
    """
    if item.kind == "bibtex":
        if not item.bibtex:
            raise BenchError(f"item {item.id} has no BibTeX entry")
        parsed = parse_bib(item.bibtex)
        if len(parsed.references) != 1:
            raise BenchError(
                f"item {item.id}: expected one BibTeX entry, found {len(parsed.references)}"
            )
        return parsed.references[0].model_copy(update={"id": item.id, "index": index})
    raw = item.raw
    if not raw or not raw.strip():
        raise BenchError(f"item {item.id} has no reference text")
    reference = make_reference(RawEntry(raw, None), index)
    return reference.model_copy(update={"id": item.id, "location": None})


# --- result lines -------------------------------------------------------------------------------


class MatchedRecord(BaseModel):
    """The record a reference was matched to, trimmed to what the benchmark reads."""

    model_config = ConfigDict(extra="forbid")

    source: str
    id: str
    doi: str | None = None
    title: str | None = None
    year: int | None = None
    years: list[int] = Field(default_factory=list)
    venue: str | None = None
    authors: list[str] = Field(default_factory=list)
    """Family names of the first three authors."""
    url: str | None = None
    """Where a person can see the record."""
    method: str | None = None
    """How it was found: ``doi``, ``arxiv_id``, ``isbn``, ``search``, ``title`` or ``agent``."""


class ResultLine(BaseModel):
    """What one item's check produced, as stored in a results file."""

    model_config = ConfigDict(extra="forbid")

    id: str
    dataset: str
    split: Split
    label: Label
    fault: str | None = None
    config: str
    verdict: Verdict
    flags: list[Flag] = Field(default_factory=list)
    major: list[FieldName] = Field(default_factory=list)
    """Fields with a major issue, in the order the issues were reported."""
    minor: list[FieldName] = Field(default_factory=list)
    summary: str = ""
    matched: MatchedRecord | None = None
    sources: dict[str, AttemptStatus] = Field(default_factory=dict)
    """The status of the last attempt made to each source consulted."""
    seconds: float = 0.0
    """Time spent waiting for sources on this item (rate-limit waits included)."""
    parsed_by: Literal["rules", "llm"] | None = None
    """For a printed reference: what read its fields before the lookups, if anything did."""
    agent_steps: int = 0
    """Actions the recovery agent took for this item."""

    @property
    def flagged(self) -> bool:
        """Whether the verdict tells the user the reference is wrong."""
        return self.verdict in FLAGGED


def result_line(item: Item, config: str, result: CheckResult) -> ResultLine:
    """The stored form of ``result``, the check of ``item`` under ``config``."""
    return ResultLine(
        id=item.id,
        dataset=item.dataset,
        split=item.split,
        label=item.label,
        fault=item.fault,
        config=config,
        verdict=result.verdict,
        # Items are checked in chunks of unrelated references, so a duplicate flag would only
        # say that two items of one chunk cite the same work, which depends on the chunking.
        flags=[flag for flag in result.flags if flag is not Flag.DUPLICATE],
        major=_issue_fields(result.issues, Severity.MAJOR),
        minor=_issue_fields(result.issues, Severity.MINOR),
        summary=result.summary,
        matched=matched_record(result.match.work, result.match.method) if result.match else None,
        sources=final_statuses(result.attempts),
        seconds=round(sum(attempt.elapsed_ms for attempt in result.attempts) / 1000, 3),
        parsed_by=result.reference.parsed_by,
        agent_steps=len(result.agent_trace),
    )


def matched_record(work: Work, method: str | None = None) -> MatchedRecord:
    return MatchedRecord(
        source=work.source,
        id=work.id,
        doi=work.doi,
        title=work.full_title,
        year=work.year,
        years=list(work.years),
        venue=work.venue,
        authors=[author.family for author in work.authors[:AUTHORS_KEPT]],
        url=work.url,
        method=method,
    )


def final_statuses(attempts: Iterable[Attempt]) -> dict[str, AttemptStatus]:
    """Each source's status after its last attempt, sources in the order first asked."""
    statuses: dict[str, AttemptStatus] = {}
    for attempt in attempts:
        statuses[attempt.source] = attempt.status
    return statuses


def _issue_fields(issues: Iterable[Issue], severity: Severity) -> list[FieldName]:
    return list(dict.fromkeys(issue.field for issue in issues if issue.severity is severity))


class ResultsFile:
    """The stored result lines of one dataset and config, in the order they were written.

    A line cut short when a run was interrupted can only be the last one; it is skipped when
    reading and removed by :meth:`repair`. Any other line that cannot be read is an error, so a
    change of format never silently drops results.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: dict[str, ResultLine] = {}
        self._texts: dict[str, str] = {}
        self.damaged = False
        """Whether the file needs :meth:`repair` before lines can be appended."""
        if path.is_file():
            self._read()

    def _read(self) -> None:
        text = self.path.read_text(encoding="utf-8")
        lines = text.split("\n")
        last = max((n for n, line in enumerate(lines) if line.strip()), default=-1)
        for number, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                record = ResultLine.model_validate_json(line)
            except ValidationError as exc:
                if number == last and not text.endswith("\n"):
                    logger.warning("%s: dropping a line cut short by an interruption", self.path)
                    self.damaged = True
                    continue
                raise BenchError(
                    f"{self.path} line {number + 1} is not a result line: {exc}"
                ) from exc
            if record.id in self.records:
                logger.warning(
                    "%s: %s is stored twice; the later line is kept", self.path, record.id
                )
                self.damaged = True
            self.records[record.id] = record
            self._texts[record.id] = line
        if text and not text.endswith("\n"):
            self.damaged = True

    def __len__(self) -> int:
        return len(self.records)

    def repair(self) -> None:
        """Rewrite the file without a cut-short last line or repeated ids."""
        if self.damaged:
            self._rewrite()

    def append(self, lines: Sequence[ResultLine]) -> None:
        """Add new lines at the end. Ids already stored are replaced in place instead."""
        if self.damaged or any(line.id in self.records for line in lines):
            self.replace(lines)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            for line in lines:
                text = line.model_dump_json()
                handle.write(text + "\n")
                self.records[line.id] = line
                self._texts[line.id] = text
            handle.flush()
            os.fsync(handle.fileno())

    def replace(self, lines: Sequence[ResultLine]) -> None:
        """Store ``lines``, replacing those with the same ids where they stand."""
        for line in lines:
            self.records[line.id] = line
            self._texts[line.id] = line.model_dump_json()
        self._rewrite()

    def discard(self, ids: Iterable[str]) -> int:
        """Forget the lines of ``ids``; returns how many were stored."""
        gone = [item_id for item_id in dict.fromkeys(ids) if item_id in self.records]
        for item_id in gone:
            del self.records[item_id]
            del self._texts[item_id]
        if gone or self.damaged:
            self._rewrite()
        return len(gone)

    def _rewrite(self) -> None:
        body = "".join(self._texts[item_id] + "\n" for item_id in self.records)
        write_atomic(self.path, body)
        self.damaged = False


def write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one step, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    partial.replace(path)


def result_files(version: str, root: Path = RESULTS) -> list[Path]:
    """Every ``<dataset>__<config>.jsonl`` file of a version, sorted by name."""
    folder = root / version
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.glob("*__*.jsonl") if path.is_file())


def read_results(path: Path) -> list[ResultLine]:
    """The lines of one results file, in the order they were written."""
    return list(ResultsFile(path).records.values())


# --- run provenance -------------------------------------------------------------------------------


class SourceTotals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requests: int = 0
    """Network requests, retries included."""
    cache_hits: int = 0
    errors: int = 0


class LLMUsage(BaseModel):
    """What the language model was asked in a session, or in all sessions of a run."""

    model_config = ConfigDict(extra="forbid")

    requests: int = 0
    """Requests sent to Groq, whatever their outcome."""
    answered: int = 0
    cache_hits: int = 0
    """Answers taken from the cache instead of being asked for again."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    """The model's reasoning included."""
    reasoning_tokens: int = 0
    unavailable: str | None = None
    """Why language-model help stopped during the session, if it did (the last reason seen)."""

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def calls(self) -> int:
        """Requests and cache hits: what the session would have sent with an empty cache."""
        return self.requests + self.cache_hits

    @classmethod
    def of(cls, stats: LLMStats) -> LLMUsage:
        return cls(
            requests=stats.requests,
            answered=stats.answered,
            cache_hits=stats.cache_hits,
            prompt_tokens=stats.prompt_tokens,
            completion_tokens=stats.completion_tokens,
            reasoning_tokens=stats.reasoning_tokens,
            unavailable=stats.unavailable,
        )

    def add(self, other: LLMUsage) -> None:
        self.requests += other.requests
        self.answered += other.answered
        self.cache_hits += other.cache_hits
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.unavailable = other.unavailable or self.unavailable


class Session(BaseModel):
    """One invocation of the runner for a dataset and config."""

    model_config = ConfigDict(extra="forbid")

    started: datetime
    finished: datetime
    git_commit: str
    mode: Mode
    split: SplitChoice
    limit: int | None = None
    checks: int = 0
    """Items checked, each time it was checked."""
    seconds: float = 0.0
    """Wall-clock time spent checking, setup excluded."""
    data: dict[str, str] = Field(default_factory=dict)
    """The sha256 of each item file when the session started."""
    settings: dict[str, Any] = Field(default_factory=dict)
    sources: dict[str, SourceStats] = Field(default_factory=dict)
    """The HTTP client's counters at the end of the session."""
    llm: LLMUsage | None = None
    """The Groq client's counters at the end of the session, for configs that use it."""


class RunTotals(BaseModel):
    """Every session of one dataset and config, and their sums."""

    model_config = ConfigDict(extra="forbid")

    dataset: str
    config: str
    checks: int = 0
    seconds: float = 0.0
    sources: dict[str, SourceTotals] = Field(default_factory=dict)
    llm: LLMUsage | None = None
    """Language-model use summed over the sessions that had any."""
    sessions: list[Session] = Field(default_factory=list)

    def record(self, session: Session) -> None:
        """Add ``session``, or update it if it is already listed, and recompute the sums."""
        others = [kept for kept in self.sessions if kept.started != session.started]
        self.sessions = sorted([*others, session], key=lambda kept: kept.started)
        self.checks = sum(kept.checks for kept in self.sessions)
        self.seconds = round(sum(kept.seconds for kept in self.sessions), 3)
        totals: dict[str, SourceTotals] = {}
        llm: LLMUsage | None = None
        for kept in self.sessions:
            for name, stats in kept.sources.items():
                total = totals.setdefault(name, SourceTotals())
                total.requests += stats.requests
                total.cache_hits += stats.cache_hits
                total.errors += stats.errors
            if kept.llm is not None:
                llm = llm or LLMUsage()
                llm.add(kept.llm)
        self.sources = totals
        self.llm = llm


class DatasetInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    files: dict[str, str] = Field(default_factory=dict)
    """The sha256 of each item file, by path relative to ``bench/data``."""
    items: dict[str, int] = Field(default_factory=dict)
    """Items per split."""


class RunMeta(BaseModel):
    """``run_meta.json``: what produced the results of one version."""

    model_config = ConfigDict(extra="forbid")

    version: str
    git_commit: str = "unknown"
    """The commit of the latest session."""
    started: datetime | None = None
    finished: datetime | None = None
    thresholds: dict[str, float | int] = Field(default_factory=dict)
    configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    datasets: dict[str, DatasetInfo] = Field(default_factory=dict)
    runs: dict[str, RunTotals] = Field(default_factory=dict)
    """By ``<dataset>__<config>``."""


def read_meta(path: Path) -> RunMeta | None:
    if not path.is_file():
        return None
    try:
        return RunMeta.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise BenchError(f"{path} cannot be read: {exc}") from exc


def record_session(
    path: Path, *, version: str, dataset: Dataset, config: str, session: Session
) -> None:
    """Merge ``session`` into the run metadata at ``path``.

    The file is read again right before writing, so sessions of other datasets that finished in
    the meantime are kept.
    """
    meta = read_meta(path) or RunMeta(version=version)
    meta.version = version
    meta.git_commit = session.git_commit
    meta.started = min(meta.started or session.started, session.started)
    meta.finished = max(meta.finished or session.finished, session.finished)
    meta.thresholds = dataclasses.asdict(THRESHOLDS)
    meta.configs[config] = CONFIGS[config].describe()
    meta.datasets[dataset.name] = DatasetInfo(files=session.data, items=dataset.counts())
    key = f"{dataset.name}__{config}"
    run = meta.runs.setdefault(key, RunTotals(dataset=dataset.name, config=config))
    run.record(session)
    meta.configs = dict(sorted(meta.configs.items()))
    meta.datasets = dict(sorted(meta.datasets.items()))
    meta.runs = dict(sorted(meta.runs.items()))
    write_atomic(path, meta.model_dump_json(indent=2) + "\n")


# --- running ------------------------------------------------------------------------------------


class CheckReferences(Protocol):
    """Checks one chunk of references and returns the report, results in input order."""

    async def __call__(
        self,
        references: Sequence[Reference],
        settings: Settings,
        http: Fetcher,
        *,
        config: Config,
        llm: GroqClient | None,
    ) -> Report: ...


OpenClient = Callable[[Settings], contextlib.AbstractAsyncContextManager[Fetcher]]
OpenModel = Callable[[Settings], contextlib.AbstractAsyncContextManager[GroqClient | None]]


@runtime_checkable
class _ReportsStats(Protocol):
    def stats(self) -> dict[str, SourceStats]: ...


async def check_with_pipeline(
    references: Sequence[Reference],
    settings: Settings,
    http: Fetcher,
    *,
    config: Config = CONFIGS["full"],
    llm: GroqClient | None = None,
) -> Report:
    """Check ``references`` with CiteVet's pipeline over the shared clients ``http`` and
    ``llm`` (the session's Groq client, used only when ``settings.llm`` is on)."""
    return await check_references(
        references,
        settings=settings,
        http=http,
        llm=llm,
        rules=config.rules,
        agent=config.agent,
    )


@contextlib.asynccontextmanager
async def open_groq(settings: Settings) -> AsyncIterator[GroqClient | None]:
    """The session's Groq client when ``settings.llm`` is on, else ``None``.

    The client keeps its answer cache and the daily request counts next to the HTTP cache,
    and its per-run cap (``settings.max_llm_calls``) applies to the whole session.
    """
    if not settings.llm:
        yield None
        return
    async with GroqClient.from_settings(settings) as client:
        yield client


@dataclass(frozen=True, slots=True)
class RunOptions:
    dataset: str
    config: str = "full"
    split: SplitChoice = "all"
    offline: bool = False
    limit: int | None = None
    mode: Mode = "resume"
    version: str = __version__
    git_commit: str = "unknown"
    data_dir: Path = DATA
    results_root: Path = RESULTS
    cache_path: Path = HTTP_CACHE
    chunk_size: int = CHUNK_SIZE
    max_llm_calls: int = DEFAULT_LLM_CALLS

    @property
    def name(self) -> str:
        return f"{self.dataset}__{self.config}"


@dataclass(frozen=True, slots=True)
class RunSummary:
    selected: int
    """Items of the chosen split(s)."""
    checked: int
    """Items checked by this run."""
    stored: int
    """Items of the chosen split(s) with a stored result after the run."""
    verdicts: dict[str, int]
    """Verdicts of the items checked by this run."""
    path: Path


async def run_dataset(
    options: RunOptions,
    *,
    check: CheckReferences = check_with_pipeline,
    open_client: OpenClient = HttpClient.from_settings,
    open_model: OpenModel = open_groq,
) -> RunSummary:
    """Check the items ``options`` select and store their result lines.

    Data problems (a frozen file that changed, an entry that does not parse, stored results
    older than the data) and a config that needs a Groq key the environment lacks stop the run
    before the first request and before any stored result is discarded.
    """
    if options.config not in CONFIGS:
        raise BenchError(f"unknown config {options.config!r}; choose from {', '.join(CONFIGS)}")
    config = CONFIGS[options.config]
    settings = bench_settings(
        options.config,
        offline=options.offline,
        cache_path=options.cache_path,
        max_llm_calls=options.max_llm_calls,
    )
    if settings.llm and settings.groq_api_key is None and not settings.offline:
        raise BenchError(
            f"the {options.config} config asks a language model on Groq: set GROQ_API_KEY in "
            "the environment (uv run --env-file .env ...)"
        )
    dataset = load_dataset(options.dataset, options.data_dir)
    selected = [item for item in dataset.items if options.split in ("all", item.split)]
    folder = options.results_root / options.version
    results = ResultsFile(folder / f"{options.name}.jsonl")
    meta_path = folder / META_NAME
    hashes = dataset.hashes()
    stale = _stale(results, dataset, read_meta(meta_path), options.name, hashes)
    if stale and options.mode != "fresh":
        raise BenchError(
            f"{len(stale)} stored result(s) of {options.name} predate changes to the dataset; "
            "run again with --fresh"
        )
    to_check = (
        list(selected) if options.mode == "fresh" else _to_check(selected, results, options.mode)
    )
    if options.limit is not None:
        to_check = to_check[: options.limit]
    if not to_check:
        stored = _stored(selected, results)
        logger.info(
            "%s: nothing to check; %d of %d selected items have results",
            options.name,
            stored,
            len(selected),
        )
        return RunSummary(len(selected), 0, stored, {}, results.path)
    check_frozen(dataset, to_check, read_hashes(options.data_dir))
    for item in to_check:
        to_reference(item)
    if options.mode == "fresh":
        dropped = results.discard([*sorted(stale), *(item.id for item in selected)])
        logger.info("%s: discarded %d stored result(s)", options.name, dropped)
    results.repair()
    now = datetime.now(UTC)
    session = Session(
        started=now,
        finished=now,
        git_commit=options.git_commit,
        mode=options.mode,
        split=options.split,
        limit=options.limit,
        data=hashes,
        settings=describe_settings(settings),
    )
    tally: Counter[str] = Counter()
    logger.info(
        "%s: checking %d item(s) of %d selected", options.name, len(to_check), len(selected)
    )
    async with open_client(settings) as http, open_model(settings) as model:
        for chunk in _chunks(to_check, options.chunk_size):
            began = time.perf_counter()
            references = [to_reference(item, index) for index, item in enumerate(chunk)]
            report = await check(references, settings, http, config=config, llm=model)
            lines = _result_lines(chunk, options.config, report)
            if options.mode == "retry":
                results.replace(lines)
            else:
                results.append(lines)
            elapsed = time.perf_counter() - began
            session.checks += len(lines)
            session.seconds = round(session.seconds + elapsed, 3)
            session.finished = datetime.now(UTC)
            session.sources = http.stats() if isinstance(http, _ReportsStats) else {}
            session.llm = LLMUsage.of(model.stats()) if model is not None else None
            record_session(
                meta_path,
                version=options.version,
                dataset=dataset,
                config=options.config,
                session=session,
            )
            tally.update(line.verdict.value for line in lines)
            logger.info(
                "%s: %d/%d stored (+%d in %.1f s) · %s%s",
                options.name,
                _stored(selected, results),
                len(selected),
                len(lines),
                elapsed,
                _describe_tally(tally),
                _describe_llm(session.llm),
            )
    return RunSummary(
        selected=len(selected),
        checked=session.checks,
        stored=_stored(selected, results),
        verdicts=dict(tally),
        path=results.path,
    )


def _stale(
    results: ResultsFile,
    dataset: Dataset,
    meta: RunMeta | None,
    name: str,
    hashes: Mapping[str, str],
) -> set[str]:
    """Ids of stored results whose item file changed since the last session, or is gone.

    Without a recorded session there is nothing to compare with, and nothing is stale.
    """
    run = meta.runs.get(name) if meta else None
    previous = run.sessions[-1].data if run and run.sessions else None
    if not results.records or previous is None:
        return set()
    changed = {key for key in hashes if previous.get(key) != hashes[key]}
    file_of = dataset.file_keys()
    return {
        item_id
        for item_id in results.records
        if item_id not in file_of or file_of[item_id] in changed
    }


def _to_check(selected: Sequence[Item], results: ResultsFile, mode: Mode) -> list[Item]:
    if mode == "retry":
        return [
            item
            for item in selected
            if item.id in results.records and results.records[item.id].verdict is Verdict.INCOMPLETE
        ]
    return [item for item in selected if item.id not in results.records]


def _stored(selected: Sequence[Item], results: ResultsFile) -> int:
    return sum(1 for item in selected if item.id in results.records)


def _chunks(items: Sequence[Item], size: int) -> Iterator[Sequence[Item]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _result_lines(chunk: Sequence[Item], config: str, report: Report) -> list[ResultLine]:
    if [result.reference.id for result in report.results] != [item.id for item in chunk]:
        raise BenchError("the pipeline returned results that do not match the items checked")
    return [
        result_line(item, config, result)
        for item, result in zip(chunk, report.results, strict=True)
    ]


def _describe_tally(tally: Mapping[str, int]) -> str:
    return ", ".join(f"{verdict} {tally[verdict]}" for verdict in Verdict if tally.get(verdict))


def _describe_llm(usage: LLMUsage | None) -> str:
    if usage is None:
        return ""
    text = (
        f" · language model: {usage.requests} request(s), {usage.cache_hits} cached, "
        f"{usage.tokens:,} tokens"
    )
    return f"{text} (stopped: {usage.unavailable})" if usage.unavailable else text


# --- command line -------------------------------------------------------------------------------


_HANDLER_NAME = "bench"


class _OwnRecords(logging.Filter):
    """Lets through the benchmark's and CiteVet's records only: libraries such as httpx log
    full request URLs, which may carry API keys."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name == "__main__" or record.name.split(".", 1)[0] in ("bench", "citevet")


def setup_logging(*, verbose: bool = False) -> None:
    """Progress on standard error: the benchmark's messages, and CiteVet's warnings."""
    root = logging.getLogger()
    if not any(handler.get_name() == _HANDLER_NAME for handler in root.handlers):
        handler = logging.StreamHandler()
        handler.set_name(_HANDLER_NAME)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler.addFilter(_OwnRecords())
        root.addHandler(handler)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    logging.getLogger("citevet").setLevel(logging.DEBUG if verbose else logging.WARNING)


def version_tag(value: str) -> str:
    """An argparse type: a version that is safe as a folder name."""
    if not _VERSION_TAG_RE.fullmatch(value) or ".." in value:
        raise argparse.ArgumentTypeError(f"{value!r} is not a usable version tag")
    return value


def _positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive whole number, got {value!r}")
    return number


def _llm_calls(value: str) -> int:
    number = _positive(value)
    if number > MAX_LLM_CALLS:
        raise argparse.ArgumentTypeError(f"at most {MAX_LLM_CALLS} language-model requests a run")
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m bench.run", description="Check one benchmark dataset with CiteVet."
    )
    parser.add_argument("--dataset", required=True, help="e.g. real, seeded, iclr2026")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--config", choices=tuple(CONFIGS), default="full")
    parser.add_argument("--offline", action="store_true", help="answer from the HTTP cache only")
    parser.add_argument("--limit", type=_positive, help="check at most this many items")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="check again only the items whose stored verdict is incomplete",
    )
    mode.add_argument(
        "--fresh", action="store_true", help="discard the stored results of the split first"
    )
    parser.add_argument(
        "--max-llm-calls",
        type=_llm_calls,
        default=DEFAULT_LLM_CALLS,
        help=f"language-model requests this run may send (default {DEFAULT_LLM_CALLS}, at most "
        f"{MAX_LLM_CALLS}); cached answers are free",
    )
    parser.add_argument(
        "--version-tag", type=version_tag, default=__version__, help="results folder name"
    )
    parser.add_argument("--verbose", action="store_true", help="show CiteVet's debug messages")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(verbose=args.verbose)
    mode: Mode = "retry" if args.retry_incomplete else "fresh" if args.fresh else "resume"
    options = RunOptions(
        dataset=args.dataset,
        config=args.config,
        split=args.split,
        offline=args.offline,
        limit=args.limit,
        mode=mode,
        version=args.version_tag,
        git_commit=git_commit(),
        max_llm_calls=args.max_llm_calls,
    )
    try:
        summary = asyncio.run(run_dataset(options))
    except BenchError as exc:
        logger.error("%s", exc)
        return 2
    logger.info(
        "%s: %d of %d selected items have results in %s",
        options.name,
        summary.stored,
        summary.selected,
        summary.path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
