"""Helpers for the web app tests: a stand-in for the lookups, a clock, and form builders."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from citevet.config import Settings
from citevet.models import CheckResult, Reference, Report, Verdict
from citevet.web.app import create_app
from citevet.web.extract_worker import Extracted, read
from citevet.web.jobs import CheckRequest
from citevet.web.settings import WebSettings

with warnings.catch_warnings():
    # Starlette's test client prefers its own fork of httpx; this project uses httpx itself.
    warnings.filterwarnings("ignore", "Using `httpx` with `starlette.testclient`", UserWarning)
    from fastapi.testclient import TestClient

__all__ = [
    "START",
    "Clock",
    "FakeChecker",
    "TestClient",
    "app_client",
    "bib_entries",
    "events_of",
    "parse_events",
    "read_inline",
    "submit",
    "wait_for",
    "web_settings",
]

START = datetime(2026, 12, 4, 9, 0, tzinfo=UTC).timestamp()
"""09:00 UTC on a Friday: far enough from midnight for daily limits not to roll over."""
FINISHED = frozenset({"done", "failed"})


@dataclass
class Clock:
    """Unix time that only moves when a test says so."""

    now: float = START

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class FakeChecker:
    """Stands in for the scholarly lookups.

    Every reference comes back verified (or with the verdict named for its id), one result at a
    time. While ``gate`` is not set the check waits before each result after the first
    ``free`` ones, so tests can hold a job in the running state; ``error`` makes every check
    fail with that exception.
    """

    verdicts: dict[str, Verdict] = field(default_factory=dict)
    gate: threading.Event | None = None
    free: int = 0
    delay: float = 0.0
    error: Exception | None = None
    requests: list[CheckRequest] = field(default_factory=list)

    async def __call__(self, request: CheckRequest) -> Report:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        results: list[CheckResult] = []
        for done, reference in enumerate(request.references, start=1):
            # The gate is set from the test's own thread, so it is polled rather than awaited.
            while self.gate is not None and done > self.free and not self.gate.is_set():  # noqa: ASYNC110
                await asyncio.sleep(0.01)
            if self.delay:
                await asyncio.sleep(self.delay)
            verdict = self.verdicts.get(reference.id, Verdict.VERIFIED)
            result = CheckResult(
                reference=reference, verdict=verdict, summary=f"Checked {reference.id}"
            )
            results.append(result)
            request.on_result(result, done, len(request.references))
        return Report(
            version="0.4.0",
            created_at=datetime(2026, 12, 4, 9, 30, tzinfo=UTC),
            input=request.input_name,
            results=results,
            warnings=list(request.warnings),
        )


async def read_inline(
    kind: str,
    name: str,
    settings: WebSettings,
    *,
    text: str = "",
    path: Path | None = None,
) -> Extracted:
    """What :func:`citevet.web.extract_worker.extract` returns, read in this process."""
    result = read(
        kind,
        name,
        text=text,
        path=str(path) if path is not None else None,
        max_references=settings.max_references,
        max_warnings=settings.max_warnings,
        pdf_timeout=settings.pdf_timeout,
        max_pages=settings.max_pdf_pages,
        max_bytes=settings.max_pdf_bytes,
        pdf_memory_limit=settings.pdf_memory_limit,
    )
    return Extracted(
        references=[Reference.model_validate(item) for item in result["references"]],
        warnings=list(result["warnings"]),
        total=result["total"],
        more_warnings=result["more_warnings"],
    )


def web_settings(**values: Any) -> WebSettings:
    """Web settings that ignore the environment and any .env file, with ``values`` on top."""
    return WebSettings(_env_file=None, **values)  # type: ignore[call-arg]


@contextmanager
def app_client(
    core: Settings,
    checker: FakeChecker | None = None,
    *,
    clock: Clock | None = None,
    **values: Any,
) -> Iterator[TestClient]:
    """A running app (its worker started) with ``checker`` in place of the lookups."""
    app = create_app(
        settings=web_settings(**values),
        core=core,
        checker=checker if checker is not None else FakeChecker(),
        clock=clock if clock is not None else Clock(),
    )
    with TestClient(app) as client:
        yield client


def bib_entries(count: int, *, title: str = "A study of things") -> str:
    """``count`` small BibTeX entries keyed ``ref1``, ``ref2``..."""
    return "\n".join(
        f"@article{{ref{number},\n  title = {{{title} {number}}},\n  year = {{2020}}\n}}\n"
        for number in range(1, count + 1)
    )


def submit(
    client: TestClient,
    *,
    text: str | None = None,
    file: tuple[str, bytes] | None = None,
    llm: bool = False,
    forwarded: str | None = None,
    path: str = "/api/checks",
) -> Any:
    """Post the start form with pasted ``text`` or a ``(name, bytes)`` file."""
    data: dict[str, str] = {}
    if text is not None:
        data["text"] = text
    if llm:
        data["llm"] = "on"
    files = {"file": (file[0], file[1], "application/octet-stream")} if file else None
    headers = {"X-Forwarded-For": forwarded} if forwarded else {}
    if not files:
        # A browser sends the empty file input too, which also makes the body multipart.
        files = {"file": ("", b"", "application/octet-stream")}
    return client.post(path, data=data, files=files, headers=headers, follow_redirects=False)


def wait_for(
    client: TestClient, job_id: str, statuses: frozenset[str] = FINISHED, timeout: float = 10.0
) -> dict[str, Any]:
    """Poll the status of ``job_id`` until it is one of ``statuses``; returns the last answer."""
    deadline = time.monotonic() + timeout
    while True:
        answer: dict[str, Any] = client.get(f"/api/checks/{job_id}").json()
        if answer.get("status") in statuses:
            return answer
        if time.monotonic() > deadline:
            raise AssertionError(f"{job_id} is still {answer.get('status')}")
        time.sleep(0.01)


def parse_events(text: str) -> list[tuple[str, Any]]:
    """The events of an event-stream body as ``(name, data)``; comments become
    ``(":", text)`` and the reconnection hint ``("retry", milliseconds)``."""
    events: list[tuple[str, Any]] = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        name = "message"
        data: list[str] = []
        for line in block.split("\n"):
            if line.startswith(":"):
                events.append((":", line[1:].strip()))
            elif line.startswith("retry: "):
                events.append(("retry", int(line.removeprefix("retry: "))))
            elif line.startswith("event: "):
                name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data.append(line.removeprefix("data: "))
        if data:
            events.append((name, json.loads("\n".join(data))))
    return events


def events_of(client: TestClient, job_id: str) -> list[tuple[str, Any]]:
    """Every event of ``job_id``'s stream, read until the server ends it."""
    with client.stream("GET", f"/api/checks/{job_id}/events") as response:
        assert response.status_code == 200
        return parse_events(response.read().decode("utf-8"))
