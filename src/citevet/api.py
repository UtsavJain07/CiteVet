"""Checking .bib files from Python.

The ``a``-prefixed functions are coroutines for code that already runs an event loop; the
others wrap them with :func:`asyncio.run`. Each returns a :class:`~citevet.models.Report` whose
results are in input order. Problems reading the input (an entry that could not be parsed,
say) are listed in :attr:`Report.warnings` with their line numbers; a file that cannot be read
at all, or holds no entries, raises :class:`~citevet.errors.InputError`.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from citevet.config import Settings
from citevet.errors import InputError
from citevet.extract.bib import BibParseResult, BibProblem, load_bib, parse_bib
from citevet.models import Report
from citevet.net.types import Fetcher
from citevet.pipeline.runner import OnResult, run

__all__ = ["OnResult", "acheck_bib_text", "acheck_path", "check_bib_text", "check_path"]

SUPPORTED_SUFFIXES = frozenset({".bib"})


async def acheck_bib_text(
    text: str,
    *,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
    http: Fetcher | None = None,
) -> Report:
    """Check every entry of BibTeX ``text``.

    ``input_name`` labels the report and each entry's location (only its file name is kept).
    ``settings`` defaults to ``Settings()``, which reads the environment and a ``.env`` file.
    ``http`` replaces the HTTP client the run would otherwise create, and is left open.
    """
    name = Path(input_name).name if input_name else None
    parsed = parse_bib(text, file=name)
    return await _check(parsed, name, settings, on_result, http)


async def acheck_path(
    path: str | os.PathLike[str],
    *,
    settings: Settings | None = None,
    on_result: OnResult | None = None,
    http: Fetcher | None = None,
) -> Report:
    """Check every entry of the ``.bib`` file at ``path``.

    Raises :class:`~citevet.errors.InputError` for other file types and for files that cannot
    be read.
    """
    source = Path(path)
    if source.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise InputError(f"Cannot check {source.name}: only .bib files are supported.")
    parsed = load_bib(source)
    return await _check(parsed, source.name, settings, on_result, http)


def check_bib_text(
    text: str,
    *,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
) -> Report:
    """Blocking form of :func:`acheck_bib_text`; call it where no event loop is running."""
    return asyncio.run(
        acheck_bib_text(text, settings=settings, input_name=input_name, on_result=on_result)
    )


def check_path(
    path: str | os.PathLike[str],
    *,
    settings: Settings | None = None,
    on_result: OnResult | None = None,
) -> Report:
    """Blocking form of :func:`acheck_path`; call it where no event loop is running."""
    return asyncio.run(acheck_path(path, settings=settings, on_result=on_result))


async def _check(
    parsed: BibParseResult,
    name: str | None,
    settings: Settings | None,
    on_result: OnResult | None,
    http: Fetcher | None,
) -> Report:
    if not parsed.references:
        detail = f" ({_warning(parsed.problems[0])})" if parsed.problems else ""
        raise InputError(f"no references found in {name or 'the input'}{detail}")
    return await run(
        parsed.references,
        settings=settings if settings is not None else Settings(),
        http=http,
        input_name=name,
        warnings=[_warning(problem) for problem in parsed.problems],
        on_result=on_result,
    )


def _warning(problem: BibProblem) -> str:
    """``line 42: <message>``, or the message alone when the line is unknown."""
    return f"line {problem.line}: {problem.message}" if problem.line else problem.message
