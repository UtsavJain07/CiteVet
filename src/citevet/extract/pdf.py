"""Reading references from PDF files.

PDFium (through pypdfium2) does the reading, in a child process running
:mod:`citevet.extract.pdf_worker`: a malformed or hostile file can then crash it, or keep it
busy, without harming the caller, which kills it after a timeout. The child caps its own address
space (``memory_limit`` bytes, enforced on Linux) and its processor time (the timeout, rounded
up), so it ends by itself even when nobody waits for it any more. It gets only the environment
variables an interpreter needs, so credentials such as API keys never reach the process that
parses the file. The file's size, its page count and the amount of text read are capped as well.

:func:`clean_text`, which runs in the child, repairs what PDF text extraction leaves behind:
PDFium's mark for a word hyphenated across lines, accents printed as separate characters,
ligatures and other compatibility characters.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

from citevet.errors import InputError
from citevet.extract.pdf_worker import MAX_TOTAL_CHARS, MEMORY_LIMIT
from citevet.extract.pdf_worker import clean_text as clean_text
from citevet.extract.sections import ReferenceSection, find_references
from citevet.extract.split import long_entry_warnings, split_entries, to_references
from citevet.models import Reference

logger = logging.getLogger(__name__)

WORKER_MODULE = "citevet.extract.pdf_worker"
DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_PAGES = 400
DEFAULT_MAX_BYTES = 50_000_000
DEFAULT_MAX_CHARS = MAX_TOTAL_CHARS
DEFAULT_MEMORY_LIMIT = MEMORY_LIMIT
_WORKER_ENV = frozenset({"PATH", "HOME", "LANG", "TMPDIR"})
"""Environment variables the worker keeps, with ``LC_*`` and, on Windows, ``SYSTEMROOT``."""

NO_TEXT_LAYER = "This PDF has no text layer (scanned?); OCR it first."
_MIN_TEXT_CHARS = 50
"""Fewer letters and digits than this in the whole file means there is no text layer."""
_HEADER_BYTES = 1024
"""PDF readers accept the ``%PDF-`` header anywhere in the first kilobyte."""
_OUT_OF_TIME: frozenset[int] = (
    frozenset({-signal.SIGXCPU}) if hasattr(signal, "SIGXCPU") else frozenset()
)
"""Exit codes of a worker stopped by its cap on processor time."""


@dataclass(frozen=True, slots=True)
class _PdfText:
    pages: list[str]
    failed: list[int]
    """1-based numbers of pages PDFium could not read."""
    reordered: list[int]
    """1-based numbers of two-column pages whose lines were put in order by their position,
    as their reference numbers ran out of order in drawing order."""


def extract_pages(
    path: str | os.PathLike[str],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
    memory_limit: int = DEFAULT_MEMORY_LIMIT,
) -> list[str]:
    """The cleaned text of each page of the PDF at ``path``, in reading order.

    Raises :class:`~citevet.errors.InputError` when the file cannot be read, is not a PDF, is
    larger than ``max_bytes``, longer than ``max_pages`` or holds more than ``max_chars``
    characters of text, needs a password, takes longer than ``timeout`` seconds to read and
    clean (or as many seconds of processor time), needs more than ``memory_limit`` bytes of
    address space where that is enforced, or has no text layer.
    """
    return _read(Path(path), timeout, max_pages, max_bytes, max_chars, memory_limit).pages


def references_from_pdf(
    path: str | os.PathLike[str],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    max_pages: int = DEFAULT_MAX_PAGES,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
    memory_limit: int = DEFAULT_MEMORY_LIMIT,
) -> tuple[list[Reference], list[str]]:
    """The references listed in the PDF at ``path``, and warnings about reading them.

    Each reference holds the printed entry as ``raw``, the identifiers found in it and the page
    it starts on. A document with several reference lists (a paper and its supplement, a thesis
    with one per chapter) gives the entries of all of them, an entry repeated in a later list
    once. Raises :class:`~citevet.errors.InputError` as :func:`extract_pages` does; a PDF
    without a reference list gives no references and a warning.
    """
    source = Path(path)
    text = _read(source, timeout, max_pages, max_bytes, max_chars, memory_limit)
    warnings: list[str] = []
    if text.failed:
        warnings.append(f"Could not read the text of {_pages(text.failed)} of {source.name}.")
    section = find_references(text.pages)
    if section is None:
        blank = [
            number
            for number, page in enumerate(text.pages, start=1)
            if not _letters(page) and number not in text.failed
        ]
        hint = ""
        if blank:
            verb = "has" if len(blank) == 1 else "have"
            hint = f"; {len(blank)} of {len(text.pages)} pages {verb} no text layer (scanned?)"
        warnings.append(f"No reference section found in {source.name}{hint}.")
        return [], warnings
    references = to_references(split_entries(section), file=source.name)
    if not references:
        warnings.append(
            f"The reference section of {source.name} (page {section.first_page}) "
            "has no readable entries."
        )
    warnings += _section_warnings(section, source.name)
    return references, warnings + long_entry_warnings(references)


def _section_warnings(section: ReferenceSection, name: str) -> list[str]:
    """Warnings about several lists found, and about lists that seem to end too early."""
    warnings: list[str] = []
    if section.parts:
        starts = _pages([part.first_page for part in section.parts])
        warnings.append(
            f"{name} has {len(section.parts)} reference lists (starting on {starts}); all of "
            "them are checked, and an entry repeated in a later list only once."
        )
    warnings += [
        f'The reference list in {name} ends at "{line.text}" (page {line.page}), but what '
        "follows looks like more entries; they were not checked."
        for line in section.cut_short
    ]
    return warnings


# --- Running the worker --------------------------------------------------------------------------


def _read(
    source: Path, timeout: float, max_pages: int, max_bytes: int, max_chars: int, memory_limit: int
) -> _PdfText:
    name = source.name
    _check_file(source, max_bytes)
    command = _worker_command(source, max_pages, max_chars, memory_limit, _cpu_seconds(timeout))
    started = time.monotonic()
    completed = _run_worker(command, timeout, name)
    text = _parse_output(completed, name, max_pages, max_chars)
    logger.debug("Read %d pages of %s in %.2f s", len(text.pages), name, time.monotonic() - started)
    if text.reordered:
        logger.debug(
            "Put the lines of %s of %s in order by position: their reference numbers ran out "
            "of order",
            _pages(text.reordered),
            name,
        )
    if text.pages and len(text.failed) == len(text.pages):
        raise InputError(f"{name} is damaged: no page could be read.")
    if sum(_letters(page) for page in text.pages) < _MIN_TEXT_CHARS:
        raise InputError(NO_TEXT_LAYER)
    return text


def _run_worker(
    command: list[str], timeout: float, name: str
) -> subprocess.CompletedProcess[bytes]:
    """Run the worker, waiting at most ``timeout`` seconds for it to finish.

    Past the timeout, or if waiting is interrupted, the worker is killed; on POSIX systems it
    runs in a process group of its own, which is killed whole.
    """
    try:
        # The command is this interpreter and a fixed module; the path is one argument.
        process = subprocess.Popen(  # noqa: S603
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_worker_env(),
            start_new_session=os.name == "posix",
        )
    except OSError as exc:
        raise InputError(f"Cannot start the PDF reader for {name}: {exc}") from exc
    with process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise InputError(
                f"Reading {name} took longer than {timeout:g} seconds; the file may be damaged."
            ) from exc
        finally:
            if process.returncode is None:
                _kill(process)
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _kill(process: subprocess.Popen[bytes]) -> None:
    """Kill the worker, with whatever it started on POSIX systems, and wait for it to end."""
    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
    process.kill()
    process.wait()


def _worker_env() -> dict[str, str]:
    """The variables of this process's environment that the worker keeps."""
    env = {
        name: value
        for name, value in os.environ.items()
        if name in _WORKER_ENV or name.startswith("LC_")
    }
    if os.name == "nt" and "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def _check_file(source: Path, max_bytes: int) -> None:
    try:
        size = source.stat().st_size
        with source.open("rb") as handle:
            head = handle.read(_HEADER_BYTES)
    except OSError as exc:
        raise InputError(f"Cannot read {source.name}: {exc.strerror or exc}") from exc
    if size > max_bytes:
        raise InputError(f"{source.name} is larger than {max_bytes / 1_000_000:g} MB.")
    if b"%PDF-" not in head:
        raise InputError(f"{source.name} is not a PDF file.")


def _cpu_seconds(timeout: float) -> int:
    """The worker's cap on processor time: the timeout, in whole seconds rounded up. A process
    on one core cannot use more in that time, so the cap only stops a worker left running."""
    return max(1, math.ceil(timeout))


def _worker_command(
    source: Path, max_pages: int, max_chars: int, memory_limit: int, cpu_seconds: int
) -> list[str]:
    """The child process: this interpreter, with ``-P`` so that Python files in the current
    directory cannot shadow the modules it imports."""
    return [
        sys.executable,
        "-P",
        "-m",
        WORKER_MODULE,
        "--max-pages",
        str(max_pages),
        "--max-chars",
        str(max_chars),
        "--memory-limit",
        str(memory_limit),
        "--cpu-limit",
        str(cpu_seconds),
        "--",
        str(source.resolve()),
    ]


def _parse_output(
    completed: subprocess.CompletedProcess[bytes], name: str, max_pages: int, max_chars: int
) -> _PdfText:
    payload = _last_json_object(completed.stdout)
    if completed.returncode != 0 or payload is None:
        logger.debug(
            "PDF worker for %s exited with %s: %s",
            name,
            completed.returncode,
            completed.stderr[-2000:].decode("utf-8", "replace"),
        )
        code = completed.returncode
        if code in _OUT_OF_TIME:
            raise InputError(
                f"Reading {name} took more processing time than allowed; the file may be damaged."
            )
        how = f"signal {-code}" if code < 0 else f"exit status {code}"
        raise InputError(f"Cannot read {name}: the PDF reader stopped unexpectedly ({how}).")
    error = payload.get("error")
    if error == "encrypted":
        raise InputError(
            f"{name} is protected by a password; save a copy without it and try again."
        )
    if error == "security":
        raise InputError(f"{name} is encrypted with a method that cannot be read.")
    if error == "too_many_pages":
        count = payload.get("count")
        raise InputError(f"{name} has {count} pages; at most {max_pages} can be read.")
    if error == "too_much_text":
        raise _too_much_text(name, max_chars)
    if error == "memory":
        raise InputError(f"Reading {name} needs more memory than allowed; the file may be damaged.")
    if error is not None:
        raise InputError(f"{name} is damaged or not a valid PDF.")
    pages = payload.get("pages")
    failed = payload.get("failed", [])
    reordered = payload.get("reordered", [])
    if not (
        isinstance(pages, list)
        and all(isinstance(page, str) for page in pages)
        and _page_numbers(failed)
        and _page_numbers(reordered)
    ):
        raise InputError(f"Cannot read {name}: the PDF reader returned unexpected output.")
    if sum(len(page) for page in pages) > max_chars:
        raise _too_much_text(name, max_chars)
    return _PdfText(pages, failed, reordered)


def _page_numbers(value: object) -> TypeGuard[list[int]]:
    return isinstance(value, list) and all(isinstance(number, int) for number in value)


def _too_much_text(name: str, max_chars: int) -> InputError:
    return InputError(
        f"{name} has more than {max_chars:,} characters of text; at most {max_chars:,} can be read."
    )


def _last_json_object(stdout: bytes) -> dict[str, Any] | None:
    lines = stdout.decode("utf-8", "replace").strip().splitlines()
    if not lines:
        return None
    try:
        value = json.loads(lines[-1])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _pages(numbers: list[int]) -> str:
    if len(numbers) == 1:
        return f"page {numbers[0]}"
    return "pages " + ", ".join(str(number) for number in numbers)


def _letters(text: str) -> int:
    return sum(ch.isalnum() for ch in text)
