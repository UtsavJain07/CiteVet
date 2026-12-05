"""Checking references from Python: BibTeX, pasted reference lists and PDFs.

The ``a``-prefixed functions are coroutines for code that already runs an event loop; the
others wrap them with :func:`asyncio.run`. Each returns a :class:`~citevet.models.Report` whose
results are in input order. Problems reading the input (an entry that could not be parsed,
say) are listed in :attr:`Report.warnings`; an input that cannot be read at all, or holds no
references, raises :class:`~citevet.errors.InputError`.

:func:`check_path` reads ``.bib`` files as BibTeX, ``.pdf`` files as papers whose reference
list is extracted, and ``.txt``, ``.md`` and ``.text`` files as pasted reference lists.
References taken from PDFs and text are parsed by rules and, with ``Settings.llm`` on, by a
language model on Groq, which only ever receives the reference strings.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, get_args

from citevet.config import Settings
from citevet.errors import InputError
from citevet.extract.bib import MAX_FILE_BYTES, BibParseResult, BibProblem, load_bib, parse_bib
from citevet.extract.pdf import references_from_pdf
from citevet.extract.text import references_from_text
from citevet.llm.client import GroqClient
from citevet.models import Location, Reference, Report
from citevet.net.types import Fetcher
from citevet.pipeline.runner import OnResult, run

__all__ = [
    "INPUT_FORMATS",
    "InputFormat",
    "OnResult",
    "acheck_bib_text",
    "acheck_path",
    "acheck_pdf",
    "acheck_text",
    "check_bib_text",
    "check_path",
    "check_pdf",
    "check_text",
    "input_format_for",
]

InputFormat = Literal["bib", "text", "pdf"]
INPUT_FORMATS: tuple[InputFormat, ...] = get_args(InputFormat)
SUFFIX_FORMATS: dict[str, InputFormat] = {
    ".bib": "bib",
    ".pdf": "pdf",
    ".txt": "text",
    ".md": "text",
    ".text": "text",
}
"""The input format each file suffix stands for (compared in lower case)."""
SUPPORTED_SUFFIXES = frozenset(SUFFIX_FORMATS)


def input_format_for(path: str | os.PathLike[str]) -> InputFormat | None:
    """The input format the name of ``path`` stands for, or ``None`` for other suffixes."""
    return SUFFIX_FORMATS.get(Path(path).suffix.lower())


# --- BibTeX -------------------------------------------------------------------------------------


async def acheck_bib_text(
    text: str,
    *,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
    http: Fetcher | None = None,
    llm: GroqClient | None = None,
) -> Report:
    """Check every entry of BibTeX ``text``.

    ``input_name`` labels the report and each entry's location (only its file name is kept).
    ``settings`` defaults to ``Settings()``, which reads the environment and a ``.env`` file.
    ``http`` replaces the HTTP client the run would otherwise create, and ``llm`` the Groq
    client (used only with ``Settings.llm`` on); both are left open.
    """
    name = _name(input_name)
    parsed = parse_bib(text, file=name)
    return await _check_bib(parsed, name, settings, on_result, http, llm)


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


# --- pasted lists -------------------------------------------------------------------------------


async def acheck_text(
    text: str,
    *,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
    http: Fetcher | None = None,
    llm: GroqClient | None = None,
) -> Report:
    """Check every reference of a pasted list: numbered items, paragraphs or one per line.

    Each reference keeps the lines it spans in ``text``. Raises
    :class:`~citevet.errors.InputError` when no reference can be told apart. The other
    arguments are as for :func:`acheck_bib_text`.
    """
    name = _name(input_name)
    references, warnings = references_from_text(text, file=name)
    if not references:
        raise InputError(f"no references found in {name or 'the input'}")
    return await _check(references, warnings, name, settings, on_result, http, llm)


def check_text(
    text: str,
    *,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
) -> Report:
    """Blocking form of :func:`acheck_text`; call it where no event loop is running."""
    return asyncio.run(
        acheck_text(text, settings=settings, input_name=input_name, on_result=on_result)
    )


# --- PDFs ---------------------------------------------------------------------------------------


async def acheck_pdf(
    path: str | os.PathLike[str],
    *,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
    http: Fetcher | None = None,
    llm: GroqClient | None = None,
) -> Report:
    """Check every reference in the reference list of the PDF at ``path``.

    The text is read in a separate process with time, size and page limits. Each reference
    keeps the page it starts on. Raises :class:`~citevet.errors.InputError` when the file
    cannot be read (damaged, encrypted, scanned without a text layer) or has no reference list.
    ``input_name`` labels the report instead of the file's name, for a PDF saved from a stream.
    The other arguments are as for :func:`acheck_bib_text`.
    """
    source = Path(path)
    references, warnings = await asyncio.to_thread(references_from_pdf, source)
    name = _name(input_name) or source.name
    if not references:
        raise InputError(" ".join(warnings) or f"no references found in {name}")
    if input_name:
        references = [_relabelled(ref, name) for ref in references]
    return await _check(references, warnings, name, settings, on_result, http, llm)


def check_pdf(
    path: str | os.PathLike[str],
    *,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
) -> Report:
    """Blocking form of :func:`acheck_pdf`; call it where no event loop is running."""
    return asyncio.run(
        acheck_pdf(path, settings=settings, input_name=input_name, on_result=on_result)
    )


# --- files --------------------------------------------------------------------------------------


async def acheck_path(
    path: str | os.PathLike[str],
    *,
    settings: Settings | None = None,
    on_result: OnResult | None = None,
    http: Fetcher | None = None,
    llm: GroqClient | None = None,
    input_format: InputFormat | None = None,
) -> Report:
    """Check every reference in the file at ``path``.

    The format follows the suffix (see :data:`SUFFIX_FORMATS`) unless ``input_format`` names
    one. Raises :class:`~citevet.errors.InputError` for other suffixes and for files that
    cannot be read.
    """
    source = Path(path)
    chosen = input_format or input_format_for(source)
    if chosen is None:
        raise InputError(
            f"Cannot check {source.name}: only .bib, .pdf, .txt and .md files are supported."
        )
    if chosen not in INPUT_FORMATS:
        raise ValueError(f"input_format must be one of {', '.join(INPUT_FORMATS)}")
    if chosen == "pdf":
        return await acheck_pdf(source, settings=settings, on_result=on_result, http=http, llm=llm)
    if chosen == "text":
        text, warnings = _read_text(source)
        references, found = references_from_text(text, file=source.name)
        if not references:
            raise InputError(f"no references found in {source.name}")
        return await _check(
            references, [*warnings, *found], source.name, settings, on_result, http, llm
        )
    parsed = load_bib(source)
    return await _check_bib(parsed, source.name, settings, on_result, http, llm)


def check_path(
    path: str | os.PathLike[str],
    *,
    settings: Settings | None = None,
    on_result: OnResult | None = None,
    input_format: InputFormat | None = None,
) -> Report:
    """Blocking form of :func:`acheck_path`; call it where no event loop is running."""
    return asyncio.run(
        acheck_path(path, settings=settings, on_result=on_result, input_format=input_format)
    )


# --- helpers ------------------------------------------------------------------------------------


def _name(input_name: str | None) -> str | None:
    return Path(input_name).name if input_name else None


async def _check_bib(
    parsed: BibParseResult,
    name: str | None,
    settings: Settings | None,
    on_result: OnResult | None,
    http: Fetcher | None,
    llm: GroqClient | None,
) -> Report:
    if not parsed.references:
        detail = f" ({_warning(parsed.problems[0])})" if parsed.problems else ""
        raise InputError(f"no references found in {name or 'the input'}{detail}")
    warnings = [_warning(problem) for problem in parsed.problems]
    return await _check(parsed.references, warnings, name, settings, on_result, http, llm)


async def _check(
    references: Sequence[Reference],
    warnings: Sequence[str],
    name: str | None,
    settings: Settings | None,
    on_result: OnResult | None,
    http: Fetcher | None,
    llm: GroqClient | None,
) -> Report:
    return await run(
        references,
        settings=settings if settings is not None else Settings(),
        http=http,
        input_name=name,
        warnings=warnings,
        on_result=on_result,
        llm=llm,
    )


def _warning(problem: BibProblem) -> str:
    """``line 42: <message>``, or the message alone when the line is unknown."""
    return f"line {problem.line}: {problem.message}" if problem.line else problem.message


def _read_text(source: Path) -> tuple[str, list[str]]:
    """The text of a reference list file, and a warning when it had to be read as Latin-1.

    UTF-8 (with or without a byte-order mark) and UTF-16 with its byte-order mark are read as
    they are. Raises :class:`~citevet.errors.InputError` for files that cannot be read, are
    larger than 10 MB, or are not text.
    """
    try:
        if source.stat().st_size > MAX_FILE_BYTES:
            raise InputError(f"{source.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
        data = source.read_bytes()
    except OSError as exc:
        raise InputError(f"Cannot read {source.name}: {exc.strerror or exc}") from exc
    warnings: list[str] = []
    text: str | None = None
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        with contextlib.suppress(UnicodeDecodeError):
            text = data.decode("utf-16")
    if text is None:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
            warnings.append(
                f"{source.name} is not valid UTF-8, so it was read as Latin-1; accents may be "
                "wrong."
            )
    if "\x00" in text:
        raise InputError(f"{source.name} is not a text file.")
    return text, warnings


def _relabelled(ref: Reference, name: str) -> Reference:
    """``ref`` with ``name`` as the file of its location."""
    location = ref.location or Location()
    return ref.model_copy(update={"location": location.model_copy(update={"file": name})})
