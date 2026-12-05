"""Reading the references of one submission in a process of its own.

``python -m citevet.web.extract_worker --kind bib|text|pdf --name NAME [options] [-- PATH]``
reads a .bib file or a text, given as UTF-8 on stdin, or the PDF at ``PATH``, and prints one
line of JSON: ``{"references": [...], "total": N, "warnings": [...], "more_warnings": M}`` with
the first ``--max-references`` references (``total`` counts them all) and the first
``--max-warnings`` warnings (``more_warnings`` counts the rest); or ``{"error": "input",
"message": ...}`` when the input holds no references; or ``{"error": "memory"}`` when reading it
needed more memory than allowed. Before it reads anything, the process caps its own address
space at ``--memory-limit`` bytes (enforced on Linux) and its processor time at ``--cpu-limit``
seconds (on POSIX systems). A PDF's text is read by :mod:`citevet.extract.pdf`, which starts a
worker of its own with ``--pdf-memory-limit``; the references are found in that text here.

:func:`extract` runs this module for the web app. Whatever a file makes the parser do, it does in
this process: one built to take a lot of memory or time stops this process, never the server,
which also kills it when ``timeout`` seconds have passed. Like the PDF reader, the process gets
only the environment variables an interpreter needs, so the server's API keys never reach it.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import math
import os
import signal
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from citevet.errors import InputError
from citevet.extract.bib import BibProblem, parse_bib
from citevet.extract.pdf import _worker_env, references_from_pdf
from citevet.extract.pdf_worker import limit_cpu, limit_memory
from citevet.extract.text import references_from_text
from citevet.models import Reference

if TYPE_CHECKING:
    from citevet.web.settings import WebSettings

__all__ = ["WORKER_MODULE", "Extracted", "extract", "main", "read"]

logger = logging.getLogger(__name__)

WORKER_MODULE = "citevet.web.extract_worker"
_KINDS = ("bib", "text", "pdf")
_OUT_OF_TIME: frozenset[int] = (
    frozenset({-signal.SIGXCPU}) if hasattr(signal, "SIGXCPU") else frozenset()
)
"""Exit codes of a process stopped by its cap on processor time."""
_KILLED = -int(getattr(signal, "SIGKILL", 9))
"""The exit code of a process killed outright: by its hard cap on processor time, or by a system
that ran out of memory."""


@dataclass(frozen=True, slots=True)
class Extracted:
    """The references read from a submission, and what to say about reading them."""

    references: list[Reference]
    """The first references of the input (all of them, unless the reader was told a limit)."""
    warnings: list[str] = field(default_factory=list)
    total: int = 0
    """How many references the input holds."""
    more_warnings: int = 0
    """Warnings left out of :attr:`warnings`."""


# --- Running the worker (in the server) --------------------------------------------------------


async def extract(
    kind: str,
    name: str,
    settings: WebSettings,
    *,
    text: str = "",
    path: Path | None = None,
) -> Extracted:
    """The references of ``text`` (a .bib file or a pasted list, by ``kind``) or of the PDF at
    ``path``, read in a worker process with the limits in ``settings``.

    Raises :class:`~citevet.errors.InputError` when the input holds no references, or reading
    it took longer than allowed (``parse_timeout`` seconds, plus ``pdf_timeout`` for a PDF) or
    more memory or processor time than the worker may use. The worker is killed, with anything
    it started, when the time is up or the caller is cancelled.
    """
    timeout = settings.parse_timeout + (settings.pdf_timeout if kind == "pdf" else 0.0)
    command = _command(kind, name, settings, path, math.ceil(timeout))
    # The command is this interpreter and a fixed module; the file name is one argument.
    process = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=_worker_env(),
        start_new_session=os.name == "posix",
    )
    try:
        async with asyncio.timeout(timeout):
            stdout, stderr = await process.communicate(text.encode("utf-8"))
    except TimeoutError:
        raise InputError(
            f"Reading the references in {name} took longer than {timeout:g} seconds and was "
            "stopped. Try a smaller file, or the command-line tool, which has no such limit."
        ) from None
    finally:
        if process.returncode is None:
            _kill(process)
            await process.wait()
    return _outcome(process.returncode, stdout, stderr, name)


def _command(
    kind: str, name: str, settings: WebSettings, path: Path | None, cpu_seconds: int
) -> list[str]:
    """The worker process: this interpreter, with ``-P`` so that Python files in the current
    directory cannot shadow the modules it imports."""
    command = [
        sys.executable,
        "-P",
        "-m",
        WORKER_MODULE,
        "--kind",
        kind,
        # One argument, so that a name starting with "-" is not taken for an option.
        f"--name={name}",
        "--max-references",
        str(settings.max_references),
        "--max-warnings",
        str(settings.max_warnings),
        "--memory-limit",
        str(settings.parse_memory_limit),
        "--cpu-limit",
        str(cpu_seconds),
    ]
    if path is not None:
        command += [
            "--pdf-timeout",
            str(settings.pdf_timeout),
            "--max-pages",
            str(settings.max_pdf_pages),
            "--max-bytes",
            str(settings.max_pdf_bytes),
            "--pdf-memory-limit",
            str(settings.pdf_memory_limit),
            "--",
            str(path),
        ]
    return command


def _kill(process: asyncio.subprocess.Process) -> None:
    """Kill the worker and, on POSIX systems, the process group it leads."""
    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        process.kill()


def _outcome(code: int | None, stdout: bytes, stderr: bytes, name: str) -> Extracted:
    payload = _last_json_object(stdout)
    if code != 0 or payload is None:
        logger.debug(
            "reference reader exited with %s: %s",
            code,
            stderr[-2000:].decode("utf-8", "replace"),
        )
        if code in _OUT_OF_TIME:
            raise InputError(
                f"Reading the references in {name} took more processing time than allowed. "
                "Try a smaller file, or the command-line tool, which has no such limit."
            )
        if code == _KILLED:
            raise InputError(
                f"Reading the references in {name} needed more memory or time than allowed. "
                "Try a smaller file, or the command-line tool, which has no such limit."
            )
        raise RuntimeError(f"the reference reader stopped unexpectedly (exit status {code})")
    error = payload.get("error")
    if error == "input":
        raise InputError(str(payload.get("message") or f"No references found in {name}."))
    if error == "memory":
        raise InputError(
            f"Reading the references in {name} needed more memory than allowed. Try a smaller "
            "file, or the command-line tool, which has no such limit."
        )
    try:
        return Extracted(
            references=[Reference.model_validate(item) for item in payload["references"]],
            warnings=[str(warning) for warning in payload["warnings"]],
            total=int(payload["total"]),
            more_warnings=int(payload["more_warnings"]),
        )
    except (KeyError, TypeError, ValueError, ValidationError) as exc:
        raise RuntimeError("the reference reader returned unexpected output") from exc


def _last_json_object(stdout: bytes) -> dict[str, Any] | None:
    lines = stdout.decode("utf-8", "replace").strip().splitlines()
    if not lines:
        return None
    try:
        value = json.loads(lines[-1])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


# --- Reading (in the worker) -------------------------------------------------------------------


def read(
    kind: str,
    name: str,
    *,
    text: str = "",
    path: str | None = None,
    max_references: int,
    max_warnings: int,
    pdf_timeout: float = 90.0,
    max_pages: int = 200,
    max_bytes: int = 15_000_000,
    pdf_memory_limit: int = 256 * 1024 * 1024,
) -> dict[str, Any]:
    """The JSON-ready result for an input (see the module docstring); raises
    :class:`~citevet.errors.InputError` when it holds no references."""
    if kind == "bib":
        parsed = parse_bib(text, file=name)
        warnings = [_problem_text(problem) for problem in parsed.problems]
        if not parsed.references:
            detail = f" ({warnings[0]})" if warnings else ""
            raise InputError(f"No BibTeX entries could be read from {name}{detail}.")
        references = parsed.references
    elif kind == "text":
        references, warnings = references_from_text(text, file=name)
        if not references:
            raise InputError(f"No references found in {name}.")
    else:
        if path is None:
            raise InputError(f"No references found in {name}.")
        references, warnings = references_from_pdf(
            Path(path),
            timeout=pdf_timeout,
            max_pages=max_pages,
            max_bytes=max_bytes,
            memory_limit=pdf_memory_limit,
        )
        if not references:
            raise InputError(" ".join(warnings[:3]) or f"No references found in {name}.")
    return {
        "references": [ref.model_dump(mode="json") for ref in references[:max_references]],
        "total": len(references),
        "warnings": warnings[:max_warnings],
        "more_warnings": max(0, len(warnings) - max_warnings),
    }


def _problem_text(problem: BibProblem) -> str:
    """``line 42: <message>``, or the message alone when the line is unknown."""
    return f"line {problem.line}: {problem.message}" if problem.line else problem.message


def main(argv: Sequence[str] | None = None, *, limit: bool = False) -> int:
    """Print the JSON result for the input described by ``argv``, the text coming from stdin;
    with ``limit``, first cap this process's memory and processor time."""
    parser = argparse.ArgumentParser(
        prog=f"python -m {WORKER_MODULE}",
        description="Print the references of a .bib file, a text or a PDF as JSON.",
    )
    parser.add_argument("--kind", choices=_KINDS, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--max-references", type=int, default=150)
    parser.add_argument("--max-warnings", type=int, default=50)
    parser.add_argument("--memory-limit", type=int, default=256 * 1024 * 1024)
    parser.add_argument("--cpu-limit", type=int, default=60)
    parser.add_argument("--pdf-timeout", type=float, default=90.0)
    parser.add_argument("--max-pages", type=int, default=200)
    parser.add_argument("--max-bytes", type=int, default=15_000_000)
    parser.add_argument("--pdf-memory-limit", type=int, default=256 * 1024 * 1024)
    parser.add_argument("path", nargs="?")
    args = parser.parse_args(argv)
    if limit:
        limit_memory(args.memory_limit)
        limit_cpu(args.cpu_limit)
    result: dict[str, Any]
    try:
        text = "" if args.kind == "pdf" else sys.stdin.buffer.read().decode("utf-8")
        result = read(
            args.kind,
            args.name,
            text=text,
            path=args.path,
            max_references=args.max_references,
            max_warnings=args.max_warnings,
            pdf_timeout=args.pdf_timeout,
            max_pages=args.max_pages,
            max_bytes=args.max_bytes,
            pdf_memory_limit=args.pdf_memory_limit,
        )
    except MemoryError:
        result = {"error": "memory"}
    except InputError as exc:
        result = {"error": "input", "message": str(exc)}
    # ASCII-only JSON survives any stdout encoding the platform picks.
    sys.stdout.write(json.dumps(result, ensure_ascii=True) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(limit=True))
