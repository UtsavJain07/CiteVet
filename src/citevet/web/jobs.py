"""Checks waiting their turn, running one at a time, and kept for an hour afterwards.

The server has a tenth of a CPU, so checks run one after another: :class:`Jobs` keeps a queue
of submissions and a single worker takes them in order. Anyone watching a job (its event
stream) hears its place in the queue, then its progress, one result at a time, and finally that
it is done or why it failed.

A job first reads its references from the upload, then drops the upload. The reading happens in
a worker process with capped memory, processor time and duration (see
:mod:`citevet.web.extract_worker`), which hands back at most ``max_references`` references; a PDF
is written to a private temporary folder for its text to be read, and the folder is deleted as
soon as that is done. A BibTeX input with more than twice ``max_references`` entries is refused
before it is read. The report says when references were left out, and lists the first
``max_warnings`` warnings about the input with a count of the rest.

Each client address may have one job waiting or running at a time. A finished job keeps its
report, rendered once (see :mod:`citevet.web.reports`), for ``result_ttl`` seconds and is then
forgotten. Everything lives in memory, so a restart loses the queue and the results.

Job ids are random 128-bit tokens: a check's results can only be found through its link.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import secrets
import shutil
import tempfile
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Any

from citevet.errors import InputError
from citevet.models import CheckResult, Reference, Report
from citevet.pipeline.runner import OnResult
from citevet.report.html import VERDICT_CLASSES
from citevet.report.labels import (
    VERDICT_LABELS,
    location_text,
    needs_attention,
    plural,
    printable,
    title_text,
)
from citevet.text import collapse_ws
from citevet.web.extract_worker import Extracted, extract
from citevet.web.limits import Refusal
from citevet.web.reports import StoredReport, render_report
from citevet.web.settings import WebSettings
from citevet.web.uploads import InputKind, Payload, Submission, decode_text, too_many_entries

__all__ = [
    "CheckRequest",
    "Checker",
    "ClientBusy",
    "Event",
    "Extracted",
    "Extractor",
    "Job",
    "JobStatus",
    "Jobs",
    "QueueFull",
    "TooManyWatchers",
    "extract_references",
    "result_item",
    "short_id",
]

logger = logging.getLogger(__name__)

_RETRY_WHEN_BUSY = 60
"""Seconds a refused client is asked to wait when the queue is full."""
_TITLE_LIMIT = 160
_INTERNAL_ERROR = "Something went wrong on our side. Please try again later."


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Event:
    """One message on a job's event stream: ``queued``, ``progress``, ``result``, ``done`` or
    ``failed``, with a JSON object as its data."""

    name: str
    data: Mapping[str, Any]

    @property
    def final(self) -> bool:
        """Whether nothing follows this event."""
        return self.name in ("done", "failed")

    def encode(self) -> str:
        """The event in the ``text/event-stream`` format; the JSON data stays on one line."""
        payload = json.dumps(self.data, ensure_ascii=False, separators=(",", ":"))
        return f"event: {self.name}\ndata: {payload}\n\n"


@dataclass(frozen=True, slots=True)
class CheckRequest:
    """What the worker hands to the checking pipeline for one job."""

    references: Sequence[Reference]
    warnings: Sequence[str]
    input_name: str
    llm: bool
    on_result: OnResult


Checker = Callable[[CheckRequest], Awaitable[Report]]
"""Checks the references of a request and returns the report (the scholarly lookups)."""
Extractor = Callable[[Submission, WebSettings], Awaitable[Extracted]]
"""Reads the references of a submission, with warnings about reading them."""


class QueueFull(Exception):
    """The queue cannot take another job now."""

    def __init__(self, refusal: Refusal) -> None:
        super().__init__(refusal.message)
        self.refusal = refusal


class ClientBusy(Exception):
    """The client already has a job waiting or running: ``job``."""

    def __init__(self, job: Job) -> None:
        super().__init__("a check from this address is already waiting or running")
        self.job = job


class TooManyWatchers(Exception):
    """As many event streams as allowed are open on the job."""


@dataclass(eq=False, slots=True)
class Job:
    """One submitted check and everything known about it so far."""

    id: str
    kind: InputKind
    input_name: str
    llm: bool
    size: int
    """Bytes of the upload, counted against the queue's limit while it waits."""
    created_at: float
    status: JobStatus = JobStatus.QUEUED
    upload: Payload | None = None
    """The submitted bytes, dropped once the references are read."""
    client: str | None = None
    """The address that submitted the job, forgotten as soon as it finishes."""
    started_at: float | None = None
    finished_at: float | None = None
    done: int = 0
    total: int | None = None
    """How many references are being checked, once they have been read."""
    results: list[dict[str, Any]] = field(default_factory=list)
    """A short form of each result so far (see :func:`result_item`), for the live page."""
    report: StoredReport | None = None
    error: str | None = None
    notices: list[str] = field(default_factory=list)
    """Things the person should know about this check, such as references left out."""
    watchers: set[asyncio.Queue[Event]] = field(default_factory=set)

    @property
    def finished(self) -> bool:
        return self.status in (JobStatus.DONE, JobStatus.FAILED)


class Jobs:
    """The jobs of the last hour, the queue, and the worker that runs them one at a time.

    ``checker`` runs the lookups and ``extractor`` reads the references (tests replace
    either); ``clock`` gives Unix time.
    """

    def __init__(
        self,
        settings: WebSettings,
        checker: Checker,
        *,
        extractor: Extractor | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._settings = settings
        self._checker = checker
        self._extractor = extractor if extractor is not None else extract_references
        self._clock = clock
        self._jobs: dict[str, Job] = {}
        self._waiting: deque[Job] = deque()
        self._running: Job | None = None
        self._wakeup: asyncio.Event | None = None
        self._active: dict[str, Job] = {}

    # --- submitting and looking up ----------------------------------------------------------

    def busy(self, size: int = 0) -> Refusal | None:
        """Why the queue cannot take a job of ``size`` bytes now, or ``None`` when it can.

        The cap on bytes only applies behind other waiting jobs: alone, any accepted upload
        may wait.
        """
        waiting = len(self._waiting)
        held = sum(job.size for job in self._waiting)
        too_many_bytes = waiting > 0 and held + size > self._settings.queue_bytes
        if waiting >= self._settings.queue_size or too_many_bytes:
            message = (
                f"The demo is busy: {plural(waiting, 'check is', 'checks are')} waiting already. "
                "Please try again in a few minutes."
            )
            return Refusal(503, message, _RETRY_WHEN_BUSY)
        return None

    def active(self, client: str) -> Job | None:
        """The job ``client`` submitted that is waiting or running, if any."""
        return self._active.get(client)

    def submit(
        self,
        submission: Submission,
        *,
        llm: bool,
        notices: Sequence[str] = (),
        client: str | None = None,
    ) -> Job:
        """Queue a check of ``submission`` for ``client``; raises :class:`ClientBusy` when that
        client already has a job waiting or running, and :class:`QueueFull` when the queue is
        full. Without ``client``, the job counts against nobody."""
        current = self._active.get(client) if client is not None else None
        if current is not None:
            raise ClientBusy(current)
        refusal = self.busy(len(submission.data))
        if refusal is not None:
            raise QueueFull(refusal)
        job = Job(
            id=secrets.token_urlsafe(16),
            kind=submission.kind,
            input_name=submission.name,
            llm=llm,
            size=len(submission.data),
            created_at=self._clock(),
            upload=submission.data,
            client=client,
            notices=list(notices),
        )
        self._jobs[job.id] = job
        if client is not None:
            self._active[client] = job
        self._waiting.append(job)
        if self._wakeup is not None:
            self._wakeup.set()
        logger.info("check %s queued (%s%s)", short_id(job.id), job.kind, ", LLM" if llm else "")
        return job

    def get(self, job_id: str) -> Job | None:
        """The job with this id, or ``None`` when there is none or its results expired."""
        job = self._jobs.get(job_id)
        if job is not None and self._expired(job, self._clock()):
            del self._jobs[job_id]
            return None
        return job

    def position(self, job: Job) -> int:
        """How many checks run before ``job``: 0 once it is running or about to start."""
        if job.status is not JobStatus.QUEUED:
            return 0
        try:
            ahead = self._waiting.index(job)
        except ValueError:
            return 0
        return ahead + (1 if self._running is not None else 0)

    def expires_at(self, job: Job) -> float | None:
        """When a finished job's results are deleted (Unix time)."""
        if job.finished_at is None:
            return None
        return job.finished_at + self._settings.result_ttl

    def purge(self) -> int:
        """Forget every job whose results expired; returns how many."""
        now = self._clock()
        expired = [job_id for job_id, job in self._jobs.items() if self._expired(job, now)]
        for job_id in expired:
            del self._jobs[job_id]
        return len(expired)

    def _expired(self, job: Job, now: float) -> bool:
        expires = self.expires_at(job)
        return expires is not None and now >= expires

    # --- watching ---------------------------------------------------------------------------

    def watching(self, job: Job) -> int:
        """How many event streams are open on ``job``."""
        return len(job.watchers)

    def watch(self, job: Job) -> tuple[list[Event], asyncio.Queue[Event]]:
        """The events that tell a new watcher where ``job`` stands, and a queue that receives
        every later event (nothing more once the job has finished).

        Raises :class:`TooManyWatchers` when ``max_watchers`` streams are open on an unfinished
        job; the count and the new watcher's registration happen in one step.
        """
        queue: asyncio.Queue[Event] = asyncio.Queue()
        if not job.finished:
            if len(job.watchers) >= self._settings.max_watchers:
                raise TooManyWatchers
            job.watchers.add(queue)
        return self._snapshot(job), queue

    def unwatch(self, job: Job, queue: asyncio.Queue[Event]) -> None:
        job.watchers.discard(queue)

    def _snapshot(self, job: Job) -> list[Event]:
        if job.status is JobStatus.QUEUED:
            return [Event("queued", {"position": self.position(job)})]
        if job.status is JobStatus.RUNNING:
            replay = [
                Event("result", {"done": number, "total": job.total, "result": item})
                for number, item in enumerate(job.results, start=1)
            ]
            return [Event("progress", _progress(job)), *replay]
        if job.status is JobStatus.DONE:
            return [Event("done", _outcome(job))]
        return [Event("failed", {"message": job.error or ""})]

    def _publish(self, job: Job, event: Event) -> None:
        for queue in job.watchers:
            queue.put_nowait(event)

    def _announce_positions(self) -> None:
        for job in self._waiting:
            self._publish(job, Event("queued", {"position": self.position(job)}))

    # --- running ----------------------------------------------------------------------------

    async def work(self) -> None:
        """Run queued jobs one at a time until cancelled."""
        self._wakeup = asyncio.Event()
        while True:
            while not self._waiting:
                self._wakeup.clear()
                await self._wakeup.wait()
            job = self._waiting.popleft()
            self._running = job
            try:
                await self._run(job)
            except Exception:
                # A bug: the job fails, and the worker keeps serving the queue regardless.
                logger.exception("check %s could not be completed", short_id(job.id))
                if not job.finished:
                    self._fail(job, _INTERNAL_ERROR)
            finally:
                job.upload = None
                self._running = None

    async def _run(self, job: Job) -> None:
        job.status = JobStatus.RUNNING
        job.started_at = self._clock()
        self._publish(job, Event("progress", _progress(job)))
        self._announce_positions()
        limit = self._settings.job_timeout
        try:
            async with asyncio.timeout(limit) as deadline:
                references, warnings = await self._read(job)
                report = await self._check(job, references, warnings)
            # Rendering a long report takes a while; the server keeps answering meanwhile.
            stored = await asyncio.to_thread(render_report, report, job.input_name)
        except InputError as exc:
            self._fail(job, str(exc))
        except Exception as exc:
            if isinstance(exc, TimeoutError) and deadline.expired():
                self._fail(
                    job,
                    f"The check took longer than {_duration(limit)} and was stopped. Try a "
                    "shorter list, or the command-line tool, which has no time limit.",
                )
            else:
                logger.exception("check %s failed", short_id(job.id))
                self._fail(job, _INTERNAL_ERROR)
        else:
            self._finish(job, stored)

    async def _read(self, job: Job) -> tuple[list[Reference], list[str]]:
        """The references to check (at most ``max_references``) and the warnings for the
        report (at most ``max_warnings`` about the input, and a line counting the rest); the
        upload is dropped as soon as they are read."""
        submission = Submission(job.kind, job.input_name, job.upload or b"", job.llm)
        job.upload = None
        extracted = await self._extractor(submission, self._settings)
        limit = self._settings.max_references
        total = max(extracted.total, len(extracted.references))
        if total > limit:
            job.notices.append(
                f"Only the first {limit} of {total} references were checked: the online demo "
                f"checks at most {limit} at a time. The command-line tool has no such limit."
            )
        shown = extracted.warnings[: self._settings.max_warnings]
        hidden = len(extracted.warnings) - len(shown) + extracted.more_warnings
        warnings = [*job.notices, *shown]
        if hidden:
            warnings.append(f"And {plural(hidden, 'more warning')} about the input, not shown.")
        return extracted.references[:limit], warnings

    async def _check(self, job: Job, references: list[Reference], warnings: list[str]) -> Report:
        job.total = len(references)
        self._publish(job, Event("progress", _progress(job)))
        logger.info("check %s: %s", short_id(job.id), plural(job.total, "reference"))
        request = CheckRequest(
            references=references,
            warnings=warnings,
            input_name=job.input_name,
            llm=job.llm,
            on_result=partial(self._on_result, job),
        )
        return await self._checker(request)

    def _on_result(self, job: Job, result: CheckResult, done: int, total: int) -> None:
        item = result_item(result)
        job.done = done
        job.total = total
        job.results.append(item)
        self._publish(job, Event("result", {"done": done, "total": total, "result": item}))

    def _finish(self, job: Job, report: StoredReport) -> None:
        job.report = report
        job.done = report.references
        self._close(job, JobStatus.DONE)
        self._publish(job, Event("done", _outcome(job)))
        job.watchers.clear()
        elapsed = (job.finished_at or 0.0) - (job.started_at or 0.0)
        logger.info("check %s done in %.1f s", short_id(job.id), elapsed)

    def _fail(self, job: Job, message: str) -> None:
        job.error = message
        self._close(job, JobStatus.FAILED)
        self._publish(job, Event("failed", {"message": message}))
        job.watchers.clear()
        logger.info("check %s failed", short_id(job.id))

    def _close(self, job: Job, status: JobStatus) -> None:
        job.status = status
        job.finished_at = self._clock()
        # The live list is only needed until the report, or the failure, replaces it.
        job.results = []
        if job.client is not None:
            if self._active.get(job.client) is job:
                del self._active[job.client]
            job.client = None


# --- reading references -----------------------------------------------------------------------


async def extract_references(submission: Submission, settings: WebSettings) -> Extracted:
    """The references in a submission (at most ``max_references``, with the count of all of
    them), and warnings about reading them.

    They are read in a worker process (see :mod:`citevet.web.extract_worker`), so the server
    keeps answering meanwhile and a hostile input cannot exhaust its memory. Raises
    :class:`~citevet.errors.InputError` when the input holds no references, or BibTeX holds more
    than twice ``max_references`` entries.
    """
    name = submission.name
    if submission.kind == "pdf":
        return await _read_pdf(submission.data, name, settings)
    text, warnings = decode_text(submission.data, name)
    if "\x00" in text:
        raise InputError(f"{name} is not a text file.")
    if submission.kind == "bib":
        refusal = too_many_entries(text, name, settings.max_references)
        if refusal is not None:
            raise InputError(refusal)
    extracted = await extract(submission.kind, name, settings, text=text)
    return dataclasses.replace(extracted, warnings=[*warnings, *extracted.warnings])


async def _read_pdf(data: Payload, name: str, settings: WebSettings) -> Extracted:
    """The references of a PDF given as bytes.

    The bytes are written to a folder only this process can read and the folder is removed
    as soon as the references have been read, whatever happens.
    """
    folder = Path(tempfile.mkdtemp(prefix="citevet-"))
    try:
        path = folder / name
        await asyncio.to_thread(path.write_bytes, data)
        return await extract("pdf", name, settings, path=path)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# --- what watchers are told -------------------------------------------------------------------


def result_item(result: CheckResult) -> dict[str, Any]:
    """The short form of a result shown on the live page while a check runs."""
    label = VERDICT_LABELS.get(result.verdict)
    return {
        "index": result.reference.index,
        "id": printable(result.reference.id),
        "verdict": result.verdict.value,
        "label": str(label) if label is not None else result.verdict.value,
        "tone": VERDICT_CLASSES.get(result.verdict, ""),
        "title": title_text(result.reference, _TITLE_LIMIT),
        "where": location_text(result.reference),
        "summary": printable(collapse_ws(result.summary)),
        "attention": needs_attention(result),
    }


def _progress(job: Job) -> dict[str, Any]:
    stage = "reading" if job.total is None else "checking"
    return {"stage": stage, "done": job.done, "total": job.total}


def _outcome(job: Job) -> dict[str, Any]:
    """The data of the final ``done`` event: how many references got each verdict."""
    if job.report is None:
        return {}
    return {"references": job.report.references, "counts": dict(job.report.counts)}


def _duration(seconds: float) -> str:
    """``45 seconds`` or ``20 minutes``."""
    if seconds < 120:
        return plural(round(seconds), "second")
    return plural(round(seconds / 60), "minute")


def short_id(job_id: str) -> str:
    """The start of a job id, enough to follow a job in the logs without revealing its link."""
    return job_id[:6]
