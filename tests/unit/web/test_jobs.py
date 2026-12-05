"""Running checks: reading the input, the worker, failures, and what is kept in memory."""

from __future__ import annotations

import asyncio
import io
import json
import os
import platform
import resource
import runpy
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from pdfgen import Document
from unit.web.support import (
    FakeChecker,
    app_client,
    bib_entries,
    events_of,
    submit,
    wait_for,
    web_settings,
)

from citevet.config import Settings
from citevet.errors import InputError
from citevet.models import CheckResult, Reference, Verdict
from citevet.web import extract_worker, jobs
from citevet.web.jobs import (
    CheckRequest,
    ClientBusy,
    Event,
    Jobs,
    TooManyWatchers,
    extract_references,
    result_item,
)
from citevet.web.settings import WebSettings
from citevet.web.uploads import Submission

REFERENCES = [
    'Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," Nature, vol. 521, pp. 436-444, '
    "2015, doi: 10.1038/nature14539.",
    'A. Vaswani et al., "Attention is all you need," in Advances in Neural Information '
    "Processing Systems, 2017, arXiv:1706.03762.",
    'J. Smith and J. Doe, "Quantum gradient descent for sparse hypergraph transformers," '
    "Journal of Imaginary Results, vol. 12, pp. 1-20, 2021.",
]
PASTED = "1. Y. LeCun, Y. Bengio and G. Hinton. Deep learning. Nature, 2015.\n"


def paper() -> bytes:
    doc = Document(header="A paper about references, page {page}", footer="{page}")
    doc.heading("1 Introduction")
    doc.paragraph("References are easy to get wrong and slow to check by hand. " * 60)
    doc.heading("References")
    for number, text in enumerate(REFERENCES, start=1):
        doc.paragraph(f"[{number}] {text}", hanging=14)
    return doc.to_bytes()


@pytest.fixture
def private_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The temporary directory everything in this process uses during the test."""
    folder = tmp_path / "tmp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


# --- PDFs -------------------------------------------------------------------------------------


def test_pdf_references_come_with_pages_and_the_temporary_file_is_deleted(
    core: Settings, private_tmp: Path, real_worker: None
) -> None:
    checker = FakeChecker()
    with app_client(core, checker) as client:
        job = submit(client, file=("my paper.pdf", paper())).json()["id"]
        status = wait_for(client, job)
        page = client.get(f"/checks/{job}").text
    assert status["status"] == "done", status.get("error")
    assert status["kind"] == "pdf"
    request = checker.requests[0]
    assert request.input_name == "my paper.pdf"
    assert len(request.references) == 3
    locations = [ref.location for ref in request.references if ref.location is not None]
    # The list starts at the foot of page 1 and runs over to page 2.
    assert [location.page for location in locations] == [1, 1, 2]
    assert {location.file for location in locations} == {"my paper.pdf"}
    assert "Smith and J. Doe" in request.references[2].raw
    assert '<span class="cv-where">page 2</span>' in page
    assert list(private_tmp.iterdir()) == []


def test_a_damaged_pdf_fails_with_the_reason(core: Settings, private_tmp: Path) -> None:
    with app_client(core) as client:
        job = submit(client, file=("broken.pdf", b"%PDF-1.7\nthis is not really a pdf")).json()
        status = wait_for(client, job["id"])
    assert status["status"] == "failed"
    assert "broken.pdf" in status["error"] or "text layer" in status["error"]
    assert "Traceback" not in status["error"]
    assert list(private_tmp.iterdir()) == []


def test_a_pdf_without_a_reference_list_fails_with_the_reason(core: Settings) -> None:
    doc = Document()
    doc.heading("Notes")
    doc.paragraph("Nothing here is a reference, only plain prose about other matters. " * 20)
    with app_client(core) as client:
        job = submit(client, file=("notes.pdf", doc.to_bytes())).json()["id"]
        status = wait_for(client, job)
    assert status["status"] == "failed"
    assert status["error"].startswith("No reference section found in notes.pdf")


# --- memory -------------------------------------------------------------------------------------


def test_uploads_are_never_written_to_disk(core: Settings, private_tmp: Path) -> None:
    gate = threading.Event()
    # Larger than the 1 MB after which the usual form parsers spool a part to a file.
    big = (bib_entries(1) + "%" + "x" * 1_500_000 + "\n").encode()
    with app_client(core, FakeChecker(gate=gate)) as client:
        job = submit(client, file=("big.bib", big)).json()["id"]
        wait_for(client, job, frozenset({"running"}))
        during = list(private_tmp.iterdir())
        gate.set()
        wait_for(client, job)
    assert during == []
    assert list(private_tmp.iterdir()) == []


def test_the_upload_is_dropped_once_references_are_read(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate)) as client:
        jobs: Jobs = client.app.state.site.jobs  # type: ignore[attr-defined]
        queued = submit(client, text=PASTED).json()["id"]
        held = jobs.get(queued)
        assert held is not None
        wait_for(client, queued, frozenset({"running"}))
        assert held.upload is None
        gate.set()
        wait_for(client, queued)
    assert held.results == []
    assert held.report is not None


# --- failures -----------------------------------------------------------------------------------


def test_an_unexpected_error_is_reported_without_details_and_the_worker_goes_on(
    core: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    checker = FakeChecker(error=RuntimeError("secret detail at /srv/app/citevet.py line 3"))
    with app_client(core, checker) as client:
        failed = wait_for(client, submit(client, text=PASTED).json()["id"])
        events = events_of(client, failed["id"])
        checker.error = None
        succeeded = wait_for(client, submit(client, text=PASTED).json()["id"])
        page = client.get(f"/checks/{failed['id']}").text
    message = "Something went wrong on our side. Please try again later."
    assert failed["status"] == "failed"
    assert failed["error"] == message
    assert events[-1] == ("failed", {"message": message})
    assert "secret detail" not in json.dumps(failed) + page
    assert succeeded["status"] == "done"
    assert "secret detail" in caplog.text


def test_a_bug_while_finishing_still_fails_the_job(core: Settings) -> None:
    class Broken(FakeChecker):
        async def __call__(self, request: CheckRequest) -> Any:
            await super().__call__(request)
            return None

    with app_client(core, Broken()) as client:
        failed = wait_for(client, submit(client, text=PASTED).json()["id"])
    assert failed["status"] == "failed"
    assert failed["error"] == "Something went wrong on our side. Please try again later."


def test_a_check_that_runs_too_long_is_stopped(core: Settings) -> None:
    checker = FakeChecker(delay=5)
    with app_client(core, checker, job_timeout=0.2) as client:
        failed = wait_for(client, submit(client, text=PASTED).json()["id"])
        checker.delay = 0
        after = wait_for(client, submit(client, text=PASTED).json()["id"])
    assert failed["status"] == "failed"
    assert failed["error"] == (
        "The check took longer than 0 seconds and was stopped. Try a shorter list, or the "
        "command-line tool, which has no time limit."
    )
    assert after["status"] == "done"


# --- reading references directly ----------------------------------------------------------------


async def test_extract_references_from_bibtex_and_text(real_worker: None) -> None:
    settings = WebSettings(_env_file=None)  # type: ignore[call-arg]
    bib = Submission("bib", "refs.bib", bib_entries(2).encode())
    extracted = await extract_references(bib, settings)
    assert [ref.id for ref in extracted.references] == ["ref1", "ref2"]
    assert (extracted.warnings, extracted.total, extracted.more_warnings) == ([], 2, 0)
    text = Submission("text", "pasted text", PASTED.encode())
    extracted = await extract_references(text, settings)
    assert len(extracted.references) == 1
    assert extracted.references[0].location is not None
    assert extracted.references[0].location.file == "pasted text"


async def test_extract_references_refuses_binary_text() -> None:
    settings = WebSettings(_env_file=None)  # type: ignore[call-arg]
    with pytest.raises(InputError, match="is not a text file"):
        await extract_references(Submission("text", "x.txt", b"a\x00b"), settings)


# --- the reading worker -------------------------------------------------------------------------


def fake_reader(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    """Run ``code`` in place of the reading worker."""
    monkeypatch.setattr(extract_worker, "_command", lambda *_: [sys.executable, "-c", code])


def test_a_check_reads_its_references_in_the_worker(core: Settings, real_worker: None) -> None:
    checker = FakeChecker()
    with app_client(core, checker, max_references=2) as client:
        job = submit(client, file=("refs.bib", bib_entries(3).encode())).json()["id"]
        status = wait_for(client, job)
    assert status["status"] == "done", status.get("error")
    assert [ref.id for ref in checker.requests[0].references] == ["ref1", "ref2"]
    assert status["notices"][0].startswith("Only the first 2 of 3 references were checked")


async def test_the_worker_hands_back_the_first_references_and_warnings(real_worker: None) -> None:
    text = "".join(f"@misc{{same, title = {{Title {n}}}}}\n" for n in range(5))
    settings = web_settings(max_references=3, max_warnings=1)
    extracted = await extract_references(Submission("bib", "dup.bib", text.encode()), settings)
    assert [ref.id for ref in extracted.references] == ["same", "same#2", "same#3"]
    assert [ref.title for ref in extracted.references] == ["Title 0", "Title 1", "Title 2"]
    assert (extracted.total, len(extracted.warnings), extracted.more_warnings) == (5, 1, 3)


async def test_a_file_name_that_looks_like_an_option(real_worker: None) -> None:
    for name in ("-h.bib", "--help.bib", "--name=x.bib"):
        submission = Submission("bib", name, bib_entries(1).encode())
        extracted = await extract_references(submission, web_settings())
        location = extracted.references[0].location
        assert location is not None
        assert location.file == name


async def test_bibtex_with_too_many_entries_is_refused_unread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a worker was started")

    monkeypatch.setattr(jobs, "extract", never)
    big = Submission("bib", "big.bib", ("@misc{,title={x}}" * 301).encode())
    with pytest.raises(InputError, match=r"^big\.bib holds more than 300 BibTeX entries\."):
        await extract_references(big, web_settings())


def test_the_worker_command_carries_the_limits(tmp_path: Path) -> None:
    path = tmp_path / "paper.pdf"
    command = extract_worker._command("pdf", "paper.pdf", web_settings(), path, 150)

    def value(flag: str) -> str:
        return command[command.index(flag) + 1]

    assert command[:4] == [sys.executable, "-P", "-m", "citevet.web.extract_worker"]
    assert "--name=paper.pdf" in command
    assert value("--memory-limit") == value("--pdf-memory-limit") == str(256 * 1024 * 1024)
    assert value("--cpu-limit") == "150"
    assert (value("--max-references"), value("--max-warnings")) == ("150", "50")
    assert (value("--pdf-timeout"), value("--max-pages")) == ("90.0", "200")
    assert command[-2:] == ["--", str(path)]
    assert "--" not in extract_worker._command("bib", "refs.bib", web_settings(), None, 60)


def test_the_worker_program_caps_itself_before_reading(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[int, tuple[int, int]]] = []
    unlimited = resource.RLIM_INFINITY
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(resource, "getrlimit", lambda which: (unlimited, unlimited))
    monkeypatch.setattr(resource, "setrlimit", lambda which, limits: calls.append((which, limits)))
    argv = ["extract_worker", "--kind", "bib", "--name", "refs.bib"]
    argv += ["--memory-limit", "300000000", "--cpu-limit", "9"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(bib_entries(2).encode())))
    with pytest.raises(SystemExit) as exited:
        runpy.run_path(extract_worker.__file__, run_name="__main__")
    assert exited.value.code == 0
    assert calls == [
        (resource.RLIMIT_AS, (300_000_000, unlimited)),
        (resource.RLIMIT_CPU, (9, 10)),
    ]
    result = json.loads(capsys.readouterr().out)
    assert [ref["id"] for ref in result["references"]] == ["ref1", "ref2"]
    assert (result["total"], result["warnings"], result["more_warnings"]) == (2, [], 0)


def test_the_worker_reports_running_out_of_memory(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def exhausted(*args: Any, **kwargs: Any) -> Any:
        raise MemoryError

    monkeypatch.setattr(extract_worker, "read", exhausted)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"@misc{a,}")))
    assert extract_worker.main(["--kind", "bib", "--name", "refs.bib"]) == 0
    assert json.loads(capsys.readouterr().out) == {"error": "memory"}


def test_the_worker_gives_the_pdf_reader_its_memory_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    def reader(path: Path, **options: Any) -> tuple[list[Reference], list[str]]:
        seen.update(options)
        return [Reference(id="ref-1", index=0, raw="A reference")], []

    monkeypatch.setattr(extract_worker, "references_from_pdf", reader)
    result = extract_worker.read(
        "pdf",
        "paper.pdf",
        path=str(tmp_path / "paper.pdf"),
        max_references=150,
        max_warnings=50,
        pdf_memory_limit=123_000_000,
    )
    assert result["total"] == 1
    assert seen == {
        "timeout": 90.0,
        "max_pages": 200,
        "max_bytes": 15_000_000,
        "memory_limit": 123_000_000,
    }


async def test_a_worker_that_takes_too_long_is_killed_with_what_it_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    started, survived = tmp_path / "started", tmp_path / "survived"
    child = (
        f"import pathlib, time; pathlib.Path({str(started)!r}).touch(); time.sleep(2); "
        f"pathlib.Path({str(survived)!r}).touch()"
    )
    fake_reader(
        monkeypatch,
        f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); "
        "time.sleep(30)",
    )
    begun = time.monotonic()
    with pytest.raises(InputError, match=r"took longer than 1 seconds and was stopped"):
        await extract_worker.extract("bib", "refs.bib", web_settings(parse_timeout=1), text="x")
    assert time.monotonic() - begun < 10
    await asyncio.sleep(max(0.0, begun + 3.5 - time.monotonic()))
    assert started.exists()
    if os.name == "posix":
        assert not survived.exists()


@pytest.mark.skipif(os.name != "posix", reason="processor time limits are a POSIX feature")
async def test_a_worker_past_its_cpu_cap_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_reader(
        monkeypatch,
        "from citevet.extract.pdf_worker import limit_cpu\nlimit_cpu(1)\nwhile True:\n    pass\n",
    )
    with pytest.raises(InputError, match=r"took more processing time than allowed"):
        await extract_worker.extract("bib", "refs.bib", web_settings(parse_timeout=30), text="x")


@pytest.mark.parametrize(
    ("code", "error", "message"),
    [
        ('print(\'{"error": "memory"}\')', InputError, "needed more memory than allowed"),
        (
            'print(\'{"error": "input", "message": "No references found in x."}\')',
            InputError,
            "No references found in x.",
        ),
        (
            "import os, signal; os.kill(os.getpid(), signal.SIGKILL)",
            InputError,
            "needed more memory or time than allowed",
        ),
        ("import os; os.abort()", RuntimeError, "stopped unexpectedly"),
        ("print('not json')", RuntimeError, "stopped unexpectedly"),
        ("print('{\"references\": [1]}')", RuntimeError, "unexpected output"),
    ],
)
async def test_what_a_worker_says_or_does_becomes_an_answer(
    monkeypatch: pytest.MonkeyPatch, code: str, error: type[Exception], message: str
) -> None:
    fake_reader(monkeypatch, code)
    with pytest.raises(error, match=message):
        await extract_worker.extract("text", "x", web_settings(), text="x")


async def test_the_worker_gets_no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk-not-for-the-reader")
    monkeypatch.setenv("CITEVET_OPENALEX_API_KEY", "not-for-the-reader")
    fake_reader(
        monkeypatch,
        "import json, os; print(json.dumps({'error': 'input', 'message': ' '.join(os.environ)}))",
    )
    with pytest.raises(InputError) as caught:
        await extract_worker.extract("text", "x", web_settings(), text="x")
    names = str(caught.value).split()
    assert "GROQ_API_KEY" not in names
    assert "CITEVET_OPENALEX_API_KEY" not in names


# --- one job per address, and watchers -----------------------------------------------------------


async def test_a_client_may_have_one_job_waiting_or_running() -> None:
    queue = Jobs(web_settings(), FakeChecker())
    first = queue.submit(Submission("text", "a", PASTED.encode()), llm=False, client="a")
    with pytest.raises(ClientBusy) as busy:
        queue.submit(Submission("text", "b", PASTED.encode()), llm=False, client="a")
    assert busy.value.job is first
    assert queue.active("a") is first
    other = queue.submit(Submission("text", "c", PASTED.encode()), llm=False, client="b")
    worker = asyncio.create_task(queue.work())
    try:
        for _ in range(500):
            if other.finished:
                break
            await asyncio.sleep(0.01)
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
    assert first.finished
    # A finished job no longer counts against its client, nor remembers it.
    assert (queue.active("a"), first.client) == (None, None)
    queue.submit(Submission("text", "d", PASTED.encode()), llm=False, client="a")


def test_watchers_are_counted_as_they_register() -> None:
    queue = Jobs(web_settings(max_watchers=2), FakeChecker())
    job = queue.submit(Submission("text", "a", PASTED.encode()), llm=False)
    queue.watch(job)
    _, second = queue.watch(job)
    with pytest.raises(TooManyWatchers):
        queue.watch(job)
    queue.unwatch(job, second)
    queue.watch(job)
    assert queue.watching(job) == 2


# --- events -------------------------------------------------------------------------------------


def test_event_encoding_keeps_data_on_one_line() -> None:
    event = Event("result", {"title": "Two\nlines and “quotes” <b>"})
    assert event.encode() == ('event: result\ndata: {"title":"Two\\nlines and “quotes” <b>"}\n\n')
    assert not event.final
    assert Event("done", {}).final
    assert Event("failed", {}).final


def test_result_item() -> None:
    reference = Reference(id="key\x1b]0;x\x07", index=4, raw="@misc{key}", key="key", title="T")
    result = CheckResult(
        reference=reference, verdict=Verdict.CANT_CHECK, summary="  Outside   coverage "
    )
    assert result_item(result) == {
        "index": 4,
        "id": "key]0;x",
        "verdict": "cant_check",
        "label": "– Can't check",
        "tone": "cv-cant-check",
        "title": "T",
        "where": None,
        "summary": "Outside coverage",
        "attention": True,
    }


async def test_jobs_wait_their_turn_without_a_server() -> None:
    settings = WebSettings(_env_file=None)  # type: ignore[call-arg]
    gate = threading.Event()
    jobs = Jobs(settings, FakeChecker(gate=gate))
    first = jobs.submit(Submission("text", "a", PASTED.encode()), llm=False)
    second = jobs.submit(Submission("text", "b", PASTED.encode()), llm=False)
    assert (jobs.position(first), jobs.position(second)) == (0, 1)
    worker = asyncio.create_task(jobs.work())
    try:
        for _ in range(200):
            if first.status == "running":
                break
            await asyncio.sleep(0.01)
        assert (jobs.position(first), jobs.position(second)) == (0, 1)
        gate.set()
        for _ in range(500):
            if second.finished:
                break
            await asyncio.sleep(0.01)
        assert first.status == second.status == "done"
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
