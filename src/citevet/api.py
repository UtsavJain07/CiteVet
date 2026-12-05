"""Checking references from Python: BibTeX, LaTeX documents, pasted reference lists and PDFs.

The ``a``-prefixed functions are coroutines for code that already runs an event loop; the
others wrap them with :func:`asyncio.run`. Each returns a :class:`~citevet.models.Report` whose
results are in input order. Problems reading the input (an entry that could not be parsed,
say) are listed in :attr:`Report.warnings`; an input that cannot be read at all, or holds no
references, raises :class:`~citevet.errors.InputError`.

:func:`check_path` reads ``.bib`` files as BibTeX, ``.tex`` files as LaTeX documents whose
bibliography is checked, ``.pdf`` files as papers whose reference list is extracted, and
``.txt``, ``.md`` and ``.text`` files as pasted reference lists. References taken from PDFs and
text are parsed by rules and, with ``Settings.llm`` on, by a language model on Groq, which only
ever receives the reference strings.

With ``Settings.claims`` on, LaTeX documents and PDFs also get the claim check: every sentence
citing a verified or mismatched reference is checked against that reference's abstract by a
language model on Groq, which then receives the citing sentences and the abstracts (see
:mod:`citevet.pipeline.claims`).
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import os
import re
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Literal, get_args

from citevet.claims.markers import citations_from_pdf
from citevet.claims.tex import citations_from_tex
from citevet.claims.types import DocumentCitations, PdfCitations, TexCitations
from citevet.config import Settings
from citevet.errors import InputError
from citevet.extract.bib import MAX_FILE_BYTES, BibParseResult, BibProblem, load_bib, parse_bib
from citevet.extract.latex import matching_brace
from citevet.extract.pdf import references_from_pdf
from citevet.extract.text import references_from_text
from citevet.llm.client import GroqClient
from citevet.models import Location, Reference, Report
from citevet.net.types import Fetcher
from citevet.pipeline.claims import OnClaims, citation_warnings
from citevet.pipeline.runner import OnResult, run

__all__ = [
    "INPUT_FORMATS",
    "InputFormat",
    "OnClaims",
    "OnResult",
    "acheck_bib_text",
    "acheck_path",
    "acheck_pdf",
    "acheck_tex",
    "acheck_text",
    "check_bib_text",
    "check_path",
    "check_pdf",
    "check_tex",
    "check_text",
    "input_format_for",
]

InputFormat = Literal["bib", "text", "pdf", "tex"]
INPUT_FORMATS: tuple[InputFormat, ...] = get_args(InputFormat)
SUFFIX_FORMATS: dict[str, InputFormat] = {
    ".bib": "bib",
    ".pdf": "pdf",
    ".tex": "tex",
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


# --- LaTeX documents ----------------------------------------------------------------------------


async def acheck_tex(
    path: str | os.PathLike[str],
    *,
    bib: str | os.PathLike[str] | None = None,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
    on_claims: OnClaims | None = None,
    http: Fetcher | None = None,
    llm: GroqClient | None = None,
    claims_llm: GroqClient | None = None,
) -> Report:
    r"""Check the bibliography of the LaTeX document whose main file is ``path``.

    The references come from ``bib`` when given; else from the ``.bib`` files the source names
    with ``\bibliography`` or ``\addbibresource`` (found in the main file's folder); else from
    a bibliography written into the source or the ``.bbl`` file named after the main file,
    whose ``\bibitem`` entries are read as printed references. Entries keep the file (relative
    to the main file's folder; for ``bib``, its name) and lines they sit on. Cited keys with no
    entry are listed in :attr:`Report.warnings`.

    With ``Settings.claims`` on, the sentences citing each verified or mismatched reference are
    checked against its abstract, ``on_claims`` reporting progress, and the judging uses
    ``claims_llm`` when given (left open). Raises :class:`~citevet.errors.InputError` when the
    main file cannot be read or no bibliography is found. The other arguments are as for
    :func:`acheck_bib_text`.
    """
    source = Path(path)
    citations = await asyncio.to_thread(citations_from_tex, source)
    name = _name(input_name) or source.name
    references, warnings, bibliography = _tex_references(source, citations, bib)
    warnings += citation_warnings(citations, references, bibliography=bibliography)
    return await _check(
        references,
        warnings,
        name,
        settings,
        on_result,
        http,
        llm,
        citations=citations,
        on_claims=on_claims,
        claims_llm=claims_llm,
    )


def check_tex(
    path: str | os.PathLike[str],
    *,
    bib: str | os.PathLike[str] | None = None,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
    on_claims: OnClaims | None = None,
) -> Report:
    """Blocking form of :func:`acheck_tex`; call it where no event loop is running."""
    return asyncio.run(
        acheck_tex(
            path,
            bib=bib,
            settings=settings,
            input_name=input_name,
            on_result=on_result,
            on_claims=on_claims,
        )
    )


def _tex_references(
    source: Path, citations: TexCitations, bib: str | os.PathLike[str] | None
) -> tuple[list[Reference], list[str], str]:
    """The references of a LaTeX document, warnings about reading them, and how to name where
    they come from ("refs.bib", "the bibliography of paper.tex")."""
    if bib is not None:
        parsed = load_bib(bib)
        if not parsed.references:
            raise InputError(f"no references found in {Path(bib).name}")
        return parsed.references, [_warning(problem) for problem in parsed.problems], Path(bib).name
    warnings = [
        f"{source.name} names a bibliography file that was not found or lies outside its "
        f"folder: {missing}."
        for missing in citations.missing_bib_files
    ]
    if citations.bib_files:
        cited = {key for citation in citations.citations for key in citation.keys}
        references, problems, names = _merged_bibs(source, citations.bib_files, cited)
        return references, warnings + problems, " and ".join(names)
    if citations.bibitems:
        return list(citations.bibitems), warnings, f"the bibliography of {source.name}"
    missing = ", ".join(citations.missing_bib_files)
    named = f" (it names {missing}, which was not found)" if missing else ""
    raise InputError(
        f"No bibliography found for {source.name}{named}: no .bib file next to it and no "
        "\\bibitem entries; name the .bib file with --bib"
    )


def _merged_bibs(
    source: Path, files: Sequence[Path], cited: Collection[str] = ()
) -> tuple[list[Reference], list[str], list[str]]:
    """The entries of several .bib files as one list, each located by its path relative to the
    main file's folder; keys repeated across files get ``#2``, ``#3``, as within one file.

    A file over the usual size limit (shared bibliographies such as the ACL Anthology's run to
    tens of megabytes) is read for the ``cited`` keys only."""
    root = source.absolute().parent.resolve()
    references: list[Reference] = []
    problems: list[str] = []
    names: list[str] = []
    used: set[str] = set()
    for file in files:
        try:
            shown = file.resolve().relative_to(root).as_posix()
        except ValueError:
            shown = file.name
        names.append(shown)
        parsed = _load_bib_for(file, cited)
        problems += [f"{shown}: {_warning(problem)}" for problem in parsed.problems]
        for ref in parsed.references:
            ref_id = ref.id
            repeat = 1
            while ref_id in used:
                repeat += 1
                ref_id = f"{ref.key or ref.id}#{repeat}"
            used.add(ref_id)
            location = (ref.location or Location()).model_copy(update={"file": shown})
            references.append(
                ref.model_copy(
                    update={"id": ref_id, "index": len(references), "location": location}
                )
            )
    if not references:
        raise InputError(f"no references found in {' and '.join(names)}")
    return references, problems, names


_LARGE_BIB_LIMIT = 200 * 1024 * 1024
_ENTRY_START_RE = re.compile(r"@\s*([A-Za-z]+)\s*[{(]\s*([^,\s{}()]+)\s*,")
_STRING_START_RE = re.compile(r"@\s*string\s*[{(]", re.IGNORECASE)


def _load_bib_for(file: Path, cited: Collection[str]) -> BibParseResult:
    """``load_bib(file)``, or for a file over its size limit, just the cited entries (and the
    ``@string`` macros they may use), at their original line numbers."""
    try:
        size = file.stat().st_size
    except OSError:
        return load_bib(file)
    if size <= MAX_FILE_BYTES or not cited:
        return load_bib(file)
    if size > _LARGE_BIB_LIMIT:
        raise InputError(f"{file.name} is larger than {_LARGE_BIB_LIMIT // (1024 * 1024)} MB.")
    try:
        text = file.read_bytes().decode("utf-8-sig", errors="replace")
    except OSError as exc:
        raise InputError(f"Cannot read {file.name}: {exc.strerror or exc}") from exc
    wanted = {key.lower() for key in cited}
    spans: list[tuple[int, int]] = []
    for match in _STRING_START_RE.finditer(text):
        end = matching_brace(text, match.end() - 1)
        if end > 0:
            spans.append((match.start(), end + 1))
    for match in _ENTRY_START_RE.finditer(text):
        if match.group(2).lower() not in wanted:
            continue
        brace = match.group(0).find("{")
        if brace < 0:
            # Parenthesis-delimited entries are rare in shared bibliographies; they are skipped.
            continue
        end = matching_brace(text, match.start() + brace)
        if end > 0:
            spans.append((match.start(), end + 1))
    kept: list[str] = []
    position = 0
    for start, end in sorted(spans):
        if start < position:
            continue
        kept.append("\n" * text.count("\n", position, start))
        kept.append(text[start:end])
        position = end
    result = parse_bib("".join(kept), file=file.name)
    note = BibProblem(
        line=None,
        message=(
            f"{file.name} is large, so only the {len(result.references)} cited entries were read."
        ),
    )
    return BibParseResult(references=result.references, problems=[note, *result.problems])


# --- PDFs ---------------------------------------------------------------------------------------


async def acheck_pdf(
    path: str | os.PathLike[str],
    *,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
    on_claims: OnClaims | None = None,
    http: Fetcher | None = None,
    llm: GroqClient | None = None,
    claims_llm: GroqClient | None = None,
) -> Report:
    """Check every reference in the reference list of the PDF at ``path``.

    The text is read in a separate process with time, size and page limits. Each reference
    keeps the page it starts on. Raises :class:`~citevet.errors.InputError` when the file
    cannot be read (damaged, encrypted, scanned without a text layer) or has no reference list.
    ``input_name`` labels the report instead of the file's name, for a PDF saved from a stream.

    With ``Settings.claims`` on, the citation markers of the body (``[3]``, ``(Smith, 2020)``)
    are matched to the references, and the sentences citing each verified or mismatched
    reference are checked against its abstract (see :func:`acheck_tex`). The other arguments
    are as for :func:`acheck_bib_text`.
    """
    source = Path(path)
    settings = settings if settings is not None else Settings()
    references, warnings = await asyncio.to_thread(references_from_pdf, source)
    name = _name(input_name) or source.name
    if not references:
        raise InputError(" ".join(warnings) or f"no references found in {name}")
    citations: PdfCitations | None = None
    if settings.claims:
        citations = await asyncio.to_thread(citations_from_pdf, source, references)
        warnings = [*warnings, *_marker_warnings(citations, name)]
        if input_name:
            citations = _relabelled_citations(citations, name)
    if input_name:
        references = [_relabelled(ref, name) for ref in references]
    return await _check(
        references,
        warnings,
        name,
        settings,
        on_result,
        http,
        llm,
        citations=citations,
        on_claims=on_claims,
        claims_llm=claims_llm,
    )


def check_pdf(
    path: str | os.PathLike[str],
    *,
    settings: Settings | None = None,
    input_name: str | None = None,
    on_result: OnResult | None = None,
    on_claims: OnClaims | None = None,
) -> Report:
    """Blocking form of :func:`acheck_pdf`; call it where no event loop is running."""
    return asyncio.run(
        acheck_pdf(
            path,
            settings=settings,
            input_name=input_name,
            on_result=on_result,
            on_claims=on_claims,
        )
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
    on_claims: OnClaims | None = None,
    claims_llm: GroqClient | None = None,
) -> Report:
    """Check every reference in the file at ``path``.

    The format follows the suffix (see :data:`SUFFIX_FORMATS`) unless ``input_format`` names
    one. Raises :class:`~citevet.errors.InputError` for other suffixes and for files that
    cannot be read. ``on_claims`` and ``claims_llm`` serve the claim check of LaTeX documents
    and PDFs (see :func:`acheck_tex`).
    """
    source = Path(path)
    chosen = input_format or input_format_for(source)
    if chosen is None:
        raise InputError(
            f"Cannot check {source.name}: only .bib, .pdf, .txt and .md files and LaTeX "
            "sources (.tex) are supported."
        )
    if chosen not in INPUT_FORMATS:
        raise ValueError(f"input_format must be one of {', '.join(INPUT_FORMATS)}")
    if chosen == "tex":
        return await acheck_tex(
            source,
            settings=settings,
            on_result=on_result,
            on_claims=on_claims,
            http=http,
            llm=llm,
            claims_llm=claims_llm,
        )
    if chosen == "pdf":
        return await acheck_pdf(
            source,
            settings=settings,
            on_result=on_result,
            on_claims=on_claims,
            http=http,
            llm=llm,
            claims_llm=claims_llm,
        )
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
    on_claims: OnClaims | None = None,
) -> Report:
    """Blocking form of :func:`acheck_path`; call it where no event loop is running."""
    return asyncio.run(
        acheck_path(
            path,
            settings=settings,
            on_result=on_result,
            input_format=input_format,
            on_claims=on_claims,
        )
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
    *,
    citations: DocumentCitations | None = None,
    on_claims: OnClaims | None = None,
    claims_llm: GroqClient | None = None,
) -> Report:
    return await run(
        references,
        settings=settings if settings is not None else Settings(),
        http=http,
        input_name=name,
        warnings=warnings,
        on_result=on_result,
        llm=llm,
        citations=citations,
        on_claims=on_claims,
        claims_llm=claims_llm,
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


def _marker_warnings(citations: PdfCitations, name: str) -> list[str]:
    """The reader's warnings, and what became of citation markers no claim can be checked for."""
    warnings = list(citations.warnings)
    if not citations.markers:
        warnings.append(
            f"No citation markers such as [3] or (Smith, 2020) were found in the text of {name}, "
            "so no claim was checked."
        )
    dropped = [
        f"{count} fit {what}"
        for count, what in ((citations.unmatched, "no reference"), (citations.ambiguous, "several"))
        if count
    ]
    if dropped:
        warnings.append(
            f"Of the citation markers in {name}, {' and '.join(dropped)}; the sentences around "
            "them were not checked against those references."
        )
    return warnings


def _relabelled_citations(citations: PdfCitations, name: str) -> PdfCitations:
    """``citations`` with ``name`` as the file of each location."""
    relabelled = [
        citation.model_copy(
            update={"location": citation.location.model_copy(update={"file": name})}
        )
        for citation in citations.citations
    ]
    return citations.model_copy(update={"citations": relabelled})


def _relabelled(ref: Reference, name: str) -> Reference:
    """``ref`` with ``name`` as the file of its location."""
    location = ref.location or Location()
    return ref.model_copy(update={"location": location.model_copy(update={"file": name})})
