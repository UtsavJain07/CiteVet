"""The ``citevet`` command line.

``citevet check refs.bib`` checks every entry and prints a report; ``paper.tex`` (its
bibliography), ``paper.pdf``, ``refs.txt`` and ``refs.md`` work the same way, and ``-`` reads
BibTeX or a pasted list from standard input. ``--llm`` lets a language model on Groq parse the
references the rules cannot read and search again for those not found. ``--claims`` checks, for
a LaTeX source or a PDF, that the abstract of each cited paper supports the sentences citing it,
which sends those sentences and abstracts to Groq. ``citevet cache`` inspects or clears the HTTP
cache. Results go to standard output (or ``--output``) as a table, JSON, Markdown, a
self-contained HTML page or annotations for GitHub Actions, while the progress bar, log
messages, notes and errors go to standard error, so the report can be piped or redirected.

Exit status: 0 when no entry matches ``--fail-on``, 1 when some do, 2 when the check could not
run (bad options, unreadable input, no scholarly source reachable, or an internal error).

``citevet fix refs.bib`` checks a .bib file the same way and rewrites what the check proves
wrong (see :mod:`citevet.fix`): it shows the fixes as a diff, or writes them with
``--in-place`` or ``--output``, and exits with 0 when there is nothing to fix, 1 when there
are fixes, 2 on errors.
"""

from __future__ import annotations

import codecs
import difflib
import io
import logging
import os
import re
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import IO, TYPE_CHECKING, Annotated, Any, Literal, NoReturn

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)
from rich.text import Text

from citevet import PROJECT_URL, __version__
from citevet.config import ALL_SOURCES, Settings
from citevet.errors import CiteVetError
from citevet.models import CheckResult, ClaimLabel, Flag, Report, Verdict
from citevet.net.cache import NotACacheError, SqliteCache, read_info
from citevet.report import table
from citevet.report.github import to_github, write_step_files
from citevet.report.html import to_html
from citevet.report.json import to_json
from citevet.report.labels import claims_note, llm_note, needs_attention, plural, printable
from citevet.report.markdown import to_markdown

if TYPE_CHECKING:
    from citevet.fix import BibFile

__all__ = ["EXIT_ERROR", "EXIT_FINDINGS", "EXIT_OK", "InputFormat", "OutputFormat", "app", "main"]

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_ERROR = 2

DEFAULT_FAIL_ON = "not_found,mismatch"
FAIL_ON_VALUES: tuple[str, ...] = (
    *(v.value for v in Verdict),
    *(f.value for f in Flag),
    ClaimLabel.NOT_SUPPORTED.value,
)
CLAIMS_NOTE = "Note: with --claims, citing sentences and abstracts are sent to Groq."
STDIN_NAME = "<stdin>"
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Settings fields that come from command-line flags, for naming the flag in error messages.
_FLAGS = {
    "sources": "--sources",
    "contact_email": "--email",
    "cache_path": "--cache-path",
    "concurrency": "--concurrency",
}

OnResult = Callable[[CheckResult, int, int], None]
OnClaims = Callable[[int, int], None]


class OutputFormat(StrEnum):
    """Report formats for ``citevet check``."""

    TABLE = "table"
    JSON = "json"
    MARKDOWN = "markdown"
    HTML = "html"
    GITHUB = "github"
    """Annotations for GitHub Actions, plus the Markdown report in the job summary."""


_SUFFIX_FORMATS = {
    ".json": OutputFormat.JSON,
    ".md": OutputFormat.MARKDOWN,
    ".markdown": OutputFormat.MARKDOWN,
    ".html": OutputFormat.HTML,
    ".htm": OutputFormat.HTML,
}


class InputFormat(StrEnum):
    """What ``citevet check`` reads: BibTeX, a pasted reference list, a PDF or a LaTeX source."""

    BIB = "bib"
    TEXT = "text"
    PDF = "pdf"
    TEX = "tex"


_API_FORMATS: dict[InputFormat, Literal["bib", "text", "pdf", "tex"]] = {
    InputFormat.BIB: "bib",
    InputFormat.TEXT: "text",
    InputFormat.PDF: "pdf",
    InputFormat.TEX: "tex",
}
_SUFFIX_INPUTS = {".bib": InputFormat.BIB, ".pdf": InputFormat.PDF, ".tex": InputFormat.TEX}
"""Inputs whose suffix decides whether citing sentences can be read from them."""
_CLAIM_INPUTS = frozenset({InputFormat.PDF, InputFormat.TEX})
_STDIN_PDF_NAME = "stdin.pdf"

app = typer.Typer(
    name="citevet",
    no_args_is_help=True,
    add_completion=False,
    # Plain help and one-line "Error: ..." messages, which also read well when piped.
    rich_markup_mode=None,
    # Locals could include settings, and so credentials.
    pretty_exceptions_show_locals=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)
cache_app = typer.Typer(
    name="cache", help="Inspect or clear the HTTP response cache.", no_args_is_help=True
)
app.add_typer(cache_app)


# --- errors and settings --------------------------------------------------------------------


def _fail(message: str) -> NoReturn:
    """Print a one-line error to standard error and stop with exit status 2.

    Control characters are removed first: the message can quote entry keys, file names or a
    server's reply, and an escape sequence among them could retitle or clear the terminal.
    """
    line = Text("Error: ", style="bold red")
    line.append(" ".join(printable(message).split()))
    Console(stderr=True).print(line, soft_wrap=True)
    raise typer.Exit(EXIT_ERROR)


def _settings(**overrides: Any) -> Settings:
    """Settings from the environment and ``.env``, with the flags that were given on top."""
    values = {name: value for name, value in overrides.items() if value is not None}
    try:
        return Settings(**values)
    except ValidationError as exc:
        _fail(_settings_problem(exc))


def _settings_problem(exc: ValidationError) -> str:
    # Inputs are left out of the message: an environment value may be a credential.
    error = exc.errors(include_input=False, include_url=False)[0]
    where = ".".join(str(part) for part in error["loc"])
    message = str(error["msg"]).removeprefix("Value error, ")
    if where in _FLAGS:
        return f"{_FLAGS[where]}: {message}"
    return f"invalid setting {where}: {message}"


def _suggestion(value: str, choices: tuple[str, ...]) -> str:
    close = difflib.get_close_matches(value, choices, n=1)
    return f" (did you mean {close[0]}?)" if close else ""


def _parse_fail_on(value: str) -> frozenset[str]:
    """The verdicts and flags named in a ``--fail-on`` list; ``none`` gives an empty set.

    Spelling is forgiving (``Not-Found``, ``can't check``); unknown names stop with an error
    that lists the valid ones.
    """
    names = [_normalise_choice(part) for part in value.split(",")]
    names = [name for name in names if name]
    choices = f"choose from {', '.join(FAIL_ON_VALUES)}, or none"
    if not names:
        _fail(f"--fail-on needs at least one value; {choices}")
    if "none" in names:
        if len(names) > 1:
            _fail("--fail-on: none cannot be combined with other values")
        return frozenset()
    for name in names:
        if name not in FAIL_ON_VALUES:
            _fail(f"--fail-on: unknown value {name}{_suggestion(name, FAIL_ON_VALUES)}; {choices}")
    return frozenset(names)


def _parse_sources(value: str) -> tuple[str, ...]:
    """Source names from a ``--sources`` list, accepting labels such as ``Semantic Scholar``."""
    names = [re.sub(r"[^a-z0-9]", "", part.lower()) for part in value.split(",")]
    names = [name for name in names if name]
    choices = f"choose from {', '.join(ALL_SOURCES)}"
    if not names:
        _fail(f"--sources needs at least one source; {choices}")
    for name in names:
        if name not in ALL_SOURCES:
            _fail(f"--sources: unknown source {name}{_suggestion(name, ALL_SOURCES)}; {choices}")
    return tuple(dict.fromkeys(names))


def _normalise_choice(value: str) -> str:
    return re.sub(r"[\s-]+", "_", value.strip().lower().replace("'", ""))


def _format_for(output: Path | None) -> OutputFormat:
    """The format a file name asks for: ``.json``, ``.md`` and ``.html`` files get JSON,
    Markdown and HTML."""
    if output is None:
        return OutputFormat.TABLE
    return _SUFFIX_FORMATS.get(output.suffix.lower(), OutputFormat.TABLE)


# --- logging and progress -------------------------------------------------------------------


class _PrintableFormatter(logging.Formatter):
    """The default log format, without control characters other than tab and newline.

    Log messages quote entry keys, titles and server replies, and an escape sequence among them
    could retitle or clear the terminal; tracebacks are cleaned the same way.
    """

    def format(self, record: logging.LogRecord) -> str:
        return printable(super().format(record))


@contextmanager
def _logging_to(console: Console, *, verbose: bool, quiet: bool) -> Iterator[None]:
    """Show CiteVet's log messages on ``console`` while a command runs.

    Only the ``citevet`` logger gets a handler: libraries such as httpx log full request URLs,
    which may carry API keys.
    """
    level = logging.DEBUG if verbose else logging.ERROR if quiet else logging.WARNING
    package = logging.getLogger("citevet")
    handler = RichHandler(
        console=console, level=level, show_time=False, show_path=False, markup=False
    )
    handler.setFormatter(_PrintableFormatter())
    previous = package.level
    package.addHandler(handler)
    package.setLevel(level)
    try:
        yield
    finally:
        package.removeHandler(handler)
        package.setLevel(previous)


@contextmanager
def _progress(console: Console, label: str, *, enabled: bool) -> Iterator[OnResult | None]:
    """A progress bar on ``console`` and the callback that advances it (None when disabled)."""
    with _progress_bars(console, label, enabled=enabled) as (on_result, _):
        yield on_result


@contextmanager
def _progress_bars(
    console: Console, label: str, *, enabled: bool
) -> Iterator[tuple[OnResult | None, OnClaims | None]]:
    """Progress bars on ``console`` for the references and then the claim check, with the
    callbacks that advance them (both None when disabled). The claims bar appears when the
    claim check starts."""
    if not enabled:
        yield None, None
        return
    columns = (
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    )
    with Progress(*columns, console=console, transient=True) as progress:
        description = f"Checking {label}"
        # The total is unknown until the input has been read; the bar pulses until then.
        task = progress.add_task(description, total=None)
        claims_task: TaskID | None = None
        flagged = 0

        def on_result(result: CheckResult, done: int, total: int) -> None:
            nonlocal flagged
            if needs_attention(result):
                flagged += 1
            note = f" ({flagged} to look at)" if flagged else ""
            progress.update(task, completed=done, total=total, description=description + note)

        def on_claims(done: int, total: int) -> None:
            nonlocal claims_task
            if claims_task is None:
                claims_task = progress.add_task("Checking claims", total=total)
            progress.update(claims_task, completed=done, total=total)

        yield on_result, on_claims


# --- check ----------------------------------------------------------------------------------


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"citevet {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            callback=_show_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = None,
) -> None:
    """Check the references of a .bib file, a LaTeX source, a PDF or a pasted list against
    scholarly databases.

    Each reference gets a verdict (verified, mismatch, not found, can't check or incomplete)
    with the differences found and a link to the matching record.
    """


@app.command(
    epilog=(
        "Exit status: 0 nothing matched --fail-on, 1 something did, 2 error (including no "
        "scholarly source reachable)."
    )
)
def check(
    path: Annotated[
        str,
        typer.Argument(
            metavar="PATH",
            help=(
                "The file to check (.bib, .tex, .pdf, .txt or .md), or - to read standard "
                "input: BibTeX when it starts with @, otherwise a pasted reference list."
            ),
            show_default=False,
        ),
    ],
    input_format: Annotated[
        InputFormat | None,
        typer.Option(
            "--input-format",
            "-i",
            case_sensitive=False,
            metavar="FORMAT",
            help=(
                "bib, tex, text or pdf: how to read PATH. Default: from its name (.bib; .tex; "
                ".pdf; .txt, .md), or for standard input from its first character."
            ),
            show_default=False,
        ),
    ] = None,
    output_format: Annotated[
        OutputFormat | None,
        typer.Option(
            "--format",
            "-f",
            case_sensitive=False,
            metavar="FORMAT",
            help=(
                "table, json, markdown or html; github prints annotations for GitHub Actions "
                "and adds the report to the job summary. Default: table, or what the --output "
                "file name ends with (.json, .md, .html)."
            ),
            show_default=False,
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            metavar="FILE",
            help="Write the report to FILE instead of standard output (- for standard output).",
            show_default=False,
        ),
    ] = None,
    fail_on: Annotated[
        str,
        typer.Option(
            "--fail-on",
            metavar="LIST",
            help=(
                "Comma-separated verdicts and flags that make the exit status 1: "
                f"{', '.join(FAIL_ON_VALUES)}; or none."
            ),
        ),
    ] = DEFAULT_FAIL_ON,
    sources: Annotated[
        str | None,
        typer.Option(
            "--sources",
            metavar="LIST",
            help=f"Comma-separated sources to consult. Default: all ({', '.join(ALL_SOURCES)}).",
            show_default=False,
        ),
    ] = None,
    offline: Annotated[
        bool, typer.Option("--offline", help="Answer only from the cache; no network requests.")
    ] = False,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Neither read nor write the HTTP cache.")
    ] = False,
    cache_path: Annotated[
        Path | None,
        typer.Option(
            "--cache-path", metavar="FILE", help="The HTTP cache file.", show_default=False
        ),
    ] = None,
    concurrency: Annotated[
        int | None,
        typer.Option(
            "--concurrency",
            metavar="N",
            help="References checked at the same time (1-16, default 4).",
            show_default=False,
        ),
    ] = None,
    email: Annotated[
        str | None,
        typer.Option(
            "--email",
            metavar="ADDRESS",
            help="Contact address sent to Crossref; unlocks its faster pool.",
            show_default=False,
        ),
    ] = None,
    llm: Annotated[
        bool | None,
        typer.Option(
            "--llm/--no-llm",
            help=(
                "Let a language model on Groq read the references the rules cannot and search "
                "again for references not found. Needs GROQ_API_KEY; the reference strings "
                "(nothing else from the document) are sent to Groq. Default: CITEVET_LLM, off."
            ),
            show_default=False,
        ),
    ] = None,
    claims: Annotated[
        bool | None,
        typer.Option(
            "--claims/--no-claims",
            help=(
                "Also check that the abstract of each cited paper supports the sentences that "
                "cite it (LaTeX sources and PDFs). Needs GROQ_API_KEY; the citing sentences "
                "and the cited abstracts are sent to Groq. Default: CITEVET_CLAIMS, off."
            ),
            show_default=False,
        ),
    ] = None,
    bib: Annotated[
        Path | None,
        typer.Option(
            "--bib",
            metavar="FILE",
            help=(
                "For a LaTeX source: the .bib file to check. Default: the .bib files the "
                "source names, else the bibliography written into it."
            ),
            show_default=False,
        ),
    ] = None,
    only_problems: Annotated[
        bool,
        typer.Option("--only-problems", help="Leave out verified entries with nothing to fix."),
    ] = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", "-q", help="Only the report: no progress bar or notes.")
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Show minor notes and every source request; log debug messages to stderr.",
        ),
    ] = False,
) -> None:
    """Check every reference of a .bib file, a LaTeX source, a PDF or a pasted list and report
    what needs fixing."""
    if quiet and verbose:
        _fail("--quiet and --verbose cannot be used together")
    if output is not None and str(output) == "-":
        output = None
    fail_values = _parse_fail_on(fail_on)
    chosen = _parse_sources(sources) if sources is not None else None
    if email is not None and not _EMAIL_RE.match(email.strip()):
        _fail("--email needs an address such as name@example.org")
    source = None if path == "-" else _input_file(path)
    if source is not None and output is not None and _same_file(source, output):
        _fail(f"--output {output} would overwrite the input file")
    kind = _input_kind(source, input_format)
    if bib is not None:
        if kind is not InputFormat.TEX:
            _fail("--bib applies only to LaTeX sources (.tex)")
        bib = _input_file(str(bib))
    if claims and kind not in _CLAIM_INPUTS:
        _fail(
            "--claims needs a LaTeX source (.tex) or a PDF: a .bib file or a reference list "
            "holds no citing sentences"
        )
    settings = _settings(
        sources=chosen,
        offline=True if offline else None,
        use_cache=False if no_cache else None,
        cache_path=cache_path,
        concurrency=concurrency,
        contact_email=email.strip() if email else None,
        llm=llm,
        claims=claims,
    )
    # With CITEVET_CLAIMS set, inputs without citing sentences are checked as usual.
    judge_claims = settings.claims and kind in _CLAIM_INPUTS
    if settings.offline and not settings.use_cache:
        first = "--offline" if offline else "CITEVET_OFFLINE"
        second = "--no-cache" if no_cache else "CITEVET_CACHE=0"
        _fail(
            f"{first} and {second} cannot be used together: an offline run answers only "
            "from the cache"
        )
    if settings.llm and not settings.offline and not _has_groq_key(settings):
        flag = "--llm" if llm else "CITEVET_LLM"
        _fail(
            f"{flag} needs a Groq API key: set GROQ_API_KEY in the environment or in a .env "
            "file (free at console.groq.com)"
        )
    if judge_claims and not settings.offline and not _has_groq_key(settings):
        flag = "--claims" if claims else "CITEVET_CLAIMS"
        _fail(
            f"{flag} needs a Groq API key: set GROQ_API_KEY in the environment or in a .env "
            "file (free at console.groq.com)"
        )
    errors = Console(stderr=True)
    if judge_claims and not quiet:
        errors.print(Text(CLAIMS_NOTE), soft_wrap=True)
    with _logging_to(errors, verbose=verbose, quiet=quiet):
        logger.debug(
            "sources %s; cache %s; offline %s; concurrency %d; language model %s; claims %s",
            ", ".join(settings.sources),
            settings.cache_path if settings.use_cache else "off",
            settings.offline,
            settings.concurrency,
            "on" if settings.llm else "off",
            "on" if judge_claims else "off",
        )
        report = _run(
            source,
            settings,
            errors,
            progress=not quiet and errors.is_terminal,
            input_format=input_format,
            bib=bib,
            claims=judge_claims,
        )
        report_format = output_format or _format_for(output)
        _emit(
            report,
            report_format,
            output,
            only_problems=only_problems,
            verbose=verbose,
            source=source,
            fail_on=fail_values,
            latex=kind is InputFormat.TEX,
            bib=bib,
        )
    if settings.llm and not quiet:
        errors.print(Text(llm_note(report.stats)), soft_wrap=True)
    if judge_claims and not quiet:
        errors.print(Text(f"Claim check: {claims_note(report.stats)}"), soft_wrap=True)
    if output is not None and not quiet:
        errors.print(Text(f"Wrote the {report_format} report to {output}"), soft_wrap=True)
    if _nothing_checked(report):
        _fail(_unreachable_message(settings))
    failing = report.failing(fail_values)
    if failing:
        if not quiet:
            listed = ",".join(sorted(fail_values))
            errors.print(
                Text(f"{plural(len(failing), 'entry', 'entries')} matched --fail-on {listed}"),
                soft_wrap=True,
            )
        raise typer.Exit(EXIT_FINDINGS)


def _nothing_checked(report: Report) -> bool:
    """Whether some entry could have been checked but every such entry is incomplete.

    That happens when no scholarly source could be reached (no network, or ``--offline`` with
    nothing cached), and the report then says nothing about the references.
    """
    checkable = [result for result in report.results if result.verdict is not Verdict.CANT_CHECK]
    return bool(checkable) and all(result.verdict is Verdict.INCOMPLETE for result in checkable)


def _unreachable_message(settings: Settings) -> str:
    if settings.offline:
        hint = (
            "--offline answers only from the cache, and it lacks the answers these entries "
            "need; run once without --offline to fill it"
        )
    else:
        hint = "check the network connection and run again (--verbose shows each request)"
    return f"couldn't reach the scholarly sources; nothing was checked — {hint}"


def _input_kind(source: Path | None, input_format: InputFormat | None) -> InputFormat | None:
    """How the input will be read, as far as its name or ``--input-format`` tells: standard
    input and unknown suffixes give ``None``, reference lists ``text``."""
    if input_format is not None:
        return input_format
    if source is None:
        return None
    suffix = source.suffix.lower()
    if suffix in _SUFFIX_INPUTS:
        return _SUFFIX_INPUTS[suffix]
    return InputFormat.TEXT if suffix in (".txt", ".md", ".text") else None


def _has_groq_key(settings: Settings) -> bool:
    key = settings.groq_api_key
    return key is not None and bool(key.get_secret_value().strip())


def _input_file(path: str) -> Path:
    source = Path(path)
    if not source.exists():
        _fail(f"{path}: no such file")
    if source.is_dir():
        _fail(f"{path} is a directory; give the path of a .bib, .tex, .pdf, .txt or .md file")
    return source


def _same_file(first: Path, second: Path) -> bool:
    try:
        return first.resolve() == second.resolve()
    except OSError:
        return False


def _run(
    source: Path | None,
    settings: Settings,
    console: Console,
    *,
    progress: bool,
    input_format: InputFormat | None,
    bib: Path | None = None,
    claims: bool = False,
) -> Report:
    """Check the input file, or standard input when ``source`` is None. ``bib`` is the
    ``--bib`` file of a LaTeX source; ``claims`` shows the claim check's progress."""
    # Loaded only when a check runs, so --help, --version and the cache commands start quickly.
    from citevet import api

    try:
        if source is None:
            return _run_stdin(settings, console, progress=progress, input_format=input_format)
        if input_format is None and api.input_format_for(source) is None:
            _fail(
                f"Cannot check {source.name}: only .bib, .tex, .pdf, .txt and .md files are "
                "supported; name the format with --input-format bib, tex, text or pdf"
            )
        chosen = _API_FORMATS[input_format] if input_format is not None else None
        with _progress_bars(console, source.name, enabled=progress) as (on_result, on_claims):
            if (chosen or api.input_format_for(source)) == "tex":
                return api.check_tex(
                    source,
                    bib=bib,
                    settings=settings,
                    on_result=on_result,
                    on_claims=on_claims if claims else None,
                )
            # Passed only when the claim check runs, so the call is otherwise unchanged.
            extra = {"on_claims": on_claims} if claims and on_claims is not None else {}
            return api.check_path(
                source, settings=settings, on_result=on_result, input_format=chosen, **extra
            )
    except CiteVetError as exc:
        _fail(str(exc))


def _run_stdin(
    settings: Settings, console: Console, *, progress: bool, input_format: InputFormat | None
) -> Report:
    """Check standard input: BibTeX when it starts with ``@``, else a pasted reference list,
    unless ``input_format`` says otherwise. A PDF is saved to a temporary file first."""
    from citevet import api

    if input_format is InputFormat.TEX:
        _fail(
            "a LaTeX source cannot be read from standard input: pass the path of its main "
            ".tex file, next to which its included files and bibliography are found"
        )
    if input_format is InputFormat.PDF:
        data = _read_stdin_bytes()
        with tempfile.TemporaryDirectory(prefix="citevet-") as folder:
            pdf = Path(folder) / _STDIN_PDF_NAME
            pdf.write_bytes(data)
            with _progress(console, "standard input", enabled=progress) as on_result:
                return api.check_pdf(
                    pdf, settings=settings, input_name=STDIN_NAME, on_result=on_result
                )
    text = _read_stdin(console)
    if input_format is None:
        input_format = InputFormat.BIB if text.lstrip().startswith("@") else InputFormat.TEXT
    check = api.check_bib_text if input_format is InputFormat.BIB else api.check_text
    with _progress(console, "standard input", enabled=progress) as on_result:
        return check(text, settings=settings, input_name=STDIN_NAME, on_result=on_result)


def _read_stdin(console: Console) -> str:
    """Standard input as text; more than a .bib or text file may hold is refused unread."""
    from citevet.extract.bib import MAX_FILE_BYTES

    stream = sys.stdin
    if stream is None:
        _fail("there is no standard input to read references from")
    if stream.isatty():
        end = "Ctrl-Z then Enter" if os.name == "nt" else "Ctrl-D"
        console.print(
            Text(
                f"Reading BibTeX or a reference list from standard input; end with {end}.",
                style="dim",
            )
        )
    # One byte (or character, for a stream without bytes underneath) past the limit is enough
    # to know the input is too large.
    buffer = getattr(stream, "buffer", None)
    try:
        if buffer is None:
            text = stream.read(MAX_FILE_BYTES + 1)
            size = len(text)
        else:
            data: bytes = buffer.read(MAX_FILE_BYTES + 1)
            size = len(data)
            text = data.decode(stream.encoding or "utf-8", stream.errors or "strict")
    except UnicodeDecodeError:
        _fail("standard input is not UTF-8 text; save it as a file and pass its path")
    if size > MAX_FILE_BYTES:
        _fail(f"standard input is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    return text


def _read_stdin_bytes() -> bytes:
    """Standard input as bytes; more than a PDF file may hold is refused unread."""
    from citevet.extract.pdf import DEFAULT_MAX_BYTES

    stream = sys.stdin
    buffer = getattr(stream, "buffer", None) if stream is not None else None
    if buffer is None:
        _fail("there is no standard input to read a PDF from")
    if stream.isatty():
        _fail("standard input is a terminal; pipe the PDF in or pass its path")
    data = buffer.read(DEFAULT_MAX_BYTES + 1)
    if not isinstance(data, bytes) or not data:
        _fail("standard input is empty; pass the PDF's path instead")
    if len(data) > DEFAULT_MAX_BYTES:
        _fail(f"standard input is larger than {DEFAULT_MAX_BYTES / 1_000_000:g} MB")
    return data


def _emit(
    report: Report,
    report_format: OutputFormat,
    output: Path | None,
    *,
    only_problems: bool,
    verbose: bool,
    source: Path | None = None,
    fail_on: frozenset[str] = frozenset(),
    latex: bool = False,
    bib: Path | None = None,
) -> None:
    """Write the report to standard output or to ``output``.

    ``source`` is the input file as given on the command line (``None`` for standard input)
    and ``fail_on`` the parsed ``--fail-on`` list; the github format names the file in its
    annotations and marks the entries that fail the check as errors. ``latex`` says the input
    is a LaTeX source, whose entries sit in its bibliography files (in ``bib``, the ``--bib``
    file, when given) and whose claims are annotated at their citing lines.
    """
    if report_format is OutputFormat.TABLE:
        if output is None:
            table.render(report, Console(), show_verified=not only_problems, verbose=verbose)
            return
        try:
            with output.open("w", encoding="utf-8") as handle:
                console = Console(file=handle, width=table.TABLE_MIN_WIDTH, color_system=None)
                table.render(report, console, show_verified=not only_problems, verbose=verbose)
        except OSError as exc:
            _fail(f"cannot write {output}: {exc.strerror or exc}")
        return
    if report_format is OutputFormat.JSON:
        if only_problems:
            kept = [result for result in report.results if needs_attention(result)]
            report = report.model_copy(update={"results": kept})
        text = to_json(report) + "\n"
    elif report_format is OutputFormat.HTML:
        text = to_html(report, show_verified=not only_problems)
    elif report_format is OutputFormat.GITHUB:
        workspace = os.environ.get("GITHUB_WORKSPACE")
        text = to_github(
            report, path=source, fail_on=fail_on, workspace=workspace, latex=latex, bib_path=bib
        )
        write_step_files(
            report,
            path=source,
            fail_on=fail_on,
            show_verified=not only_problems,
            environ=os.environ,
            latex=latex,
            bib_path=bib,
        )
    else:
        text = to_markdown(report, show_verified=not only_problems)
    if output is None:
        typer.echo(text, nl=False)
        return
    try:
        output.write_text(text, encoding="utf-8")
    except OSError as exc:
        _fail(f"cannot write {output}: {exc.strerror or exc}")


# --- fix ------------------------------------------------------------------------------------

FIX_KINDS: tuple[str, ...] = ("authors", "year", "venue", "doi", "comments")
"""What ``citevet fix --only`` can name; ``mismatch`` stands for the four field kinds."""
_FIELD_FIX_KINDS = ("authors", "year", "venue", "doi")
_HEADER_STYLES = (("+++", "bold"), ("---", "bold"))
_HUNK_STYLES = (("@@", "cyan"), ("+", "green"), ("-", "red"), ("\\", "dim"))


def _parse_only(value: str) -> frozenset[str]:
    """The kinds of change named in an ``--only`` list, singular or plural."""
    names = [_normalise_choice(part) for part in value.split(",")]
    names = [name for name in names if name]
    choices = f"choose from {', '.join(FIX_KINDS)}, or mismatch for the first four"
    if not names:
        _fail(f"--only needs at least one kind of change; {choices}")
    kinds: set[str] = set()
    for name in names:
        if name.rstrip("es") == "mismatch":
            kinds.update(_FIELD_FIX_KINDS)
            continue
        kind = next((kind for kind in FIX_KINDS if kind.rstrip("s") == name.rstrip("s")), None)
        if kind is None:
            _fail(f"--only: unknown kind {name}{_suggestion(name, FIX_KINDS)}; {choices}")
        kinds.add(kind)
    return frozenset(kinds)


def _fix_input(path: str) -> Path:
    """The .bib file to fix; other files and standard input are refused."""
    if path == "-":
        _fail("citevet fix needs the path of a .bib file; it does not read standard input")
    if Path(path).suffix.lower() != ".bib":
        _fail(
            f"citevet fix rewrites .bib files only, and {Path(path).name} is not one; "
            "citevet check reads PDFs and reference lists"
        )
    return _input_file(path)


def _lookup_settings(
    *,
    sources: str | None,
    offline: bool,
    no_cache: bool,
    cache_path: Path | None,
    concurrency: int | None,
    email: str | None,
    llm: bool | None,
) -> Settings:
    """Settings for the lookups of ``citevet fix``, from the same flags ``check`` takes."""
    if email is not None and not _EMAIL_RE.match(email.strip()):
        _fail("--email needs an address such as name@example.org")
    settings = _settings(
        sources=_parse_sources(sources) if sources is not None else None,
        offline=True if offline else None,
        use_cache=False if no_cache else None,
        cache_path=cache_path,
        concurrency=concurrency,
        contact_email=email.strip() if email else None,
        llm=llm,
    )
    if settings.offline and not settings.use_cache:
        first = "--offline" if offline else "CITEVET_OFFLINE"
        second = "--no-cache" if no_cache else "CITEVET_CACHE=0"
        _fail(
            f"{first} and {second} cannot be used together: an offline run answers only "
            "from the cache"
        )
    if settings.llm and not settings.offline and not _has_groq_key(settings):
        flag = "--llm" if llm else "CITEVET_LLM"
        _fail(
            f"{flag} needs a Groq API key: set GROQ_API_KEY in the environment or in a .env "
            "file (free at console.groq.com)"
        )
    return settings


def _show_diff(diff: str, console: Console, data: bytes | None = None) -> None:
    """Print a unified diff: coloured on a terminal, else exactly as is, so it can be saved
    and applied with ``patch`` or ``git apply``. ``data`` is the diff as bytes in the file's
    own encoding; it is what is written when the output is not a terminal."""
    if not console.is_terminal:
        _write_exactly(console.file, diff, diff.encode() if data is None else data)
        return
    in_hunk = False
    for line in diff.split("\n"):
        if not line:
            continue
        in_hunk = in_hunk or line.startswith("@@")
        # File names come before the first hunk; inside hunks a line starting with "---" is a
        # removed line that began with "--".
        styles = _HUNK_STYLES if in_hunk else _HEADER_STYLES
        style = next((style for prefix, style in styles if line.startswith(prefix)), "")
        console.print(Text(printable(line), style=style), soft_wrap=True)


@app.command(
    epilog=(
        "Exit status: 0 nothing to fix, 1 fixes were shown or written, 2 error (including "
        "no scholarly source reachable)."
    )
)
def fix(
    path: Annotated[
        str,
        typer.Argument(metavar="FILE", help="The .bib file to fix.", show_default=False),
    ],
    diff: Annotated[
        bool,
        typer.Option(
            "--diff", help="Show the fixes as a unified diff and change no file (the default)."
        ),
    ] = False,
    in_place: Annotated[
        bool,
        typer.Option(
            "--in-place", help="Write the fixes into FILE, keeping the original as FILE.bak."
        ),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            metavar="FILE",
            help="Write the fixed .bib file to FILE (- for standard output).",
            show_default=False,
        ),
    ] = None,
    only: Annotated[
        str | None,
        typer.Option(
            "--only",
            metavar="LIST",
            help=(
                f"Comma-separated kinds of change to make: {', '.join(FIX_KINDS)} (the "
                "% CiteVet: lines above entries); mismatch stands for the first four. "
                "Default: all."
            ),
            show_default=False,
        ),
    ] = None,
    sources: Annotated[
        str | None,
        typer.Option(
            "--sources",
            metavar="LIST",
            help=f"Comma-separated sources to consult. Default: all ({', '.join(ALL_SOURCES)}).",
            show_default=False,
        ),
    ] = None,
    offline: Annotated[
        bool, typer.Option("--offline", help="Answer only from the cache; no network requests.")
    ] = False,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Neither read nor write the HTTP cache.")
    ] = False,
    cache_path: Annotated[
        Path | None,
        typer.Option(
            "--cache-path", metavar="FILE", help="The HTTP cache file.", show_default=False
        ),
    ] = None,
    concurrency: Annotated[
        int | None,
        typer.Option(
            "--concurrency",
            metavar="N",
            help="References checked at the same time (1-16, default 4).",
            show_default=False,
        ),
    ] = None,
    email: Annotated[
        str | None,
        typer.Option(
            "--email",
            metavar="ADDRESS",
            help="Contact address sent to Crossref; unlocks its faster pool.",
            show_default=False,
        ),
    ] = None,
    llm: Annotated[
        bool | None,
        typer.Option(
            "--llm/--no-llm",
            help=(
                "Let a language model on Groq search again for references not found. Needs "
                "GROQ_API_KEY. Default: CITEVET_LLM, off."
            ),
            show_default=False,
        ),
    ] = None,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="No progress bar, list of fixes or notes."),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose", "-v", help="Log every source request and debug messages to stderr."
        ),
    ] = False,
) -> None:
    """Check a .bib file and rewrite it to correct what the check finds.

    Fields with a major issue get the matched record's value (authors, year, journal or
    booktitle, DOI), missing DOIs are added, and "% CiteVet:" comment lines mark entries that
    need a person: not found, incomplete, can't check, published version available. Minor
    differences and everything else in the file stay exactly as they are. Without --in-place
    or --output, the fixes are shown as a diff and no file changes.
    """
    if quiet and verbose:
        _fail("--quiet and --verbose cannot be used together")
    modes = [
        flag
        for flag, given in (("--diff", diff), ("--in-place", in_place), ("--output", output))
        if given
    ]
    if len(modes) > 1:
        _fail(f"{' and '.join(modes)} cannot be used together; choose one")
    selected = _parse_only(only) if only is not None else frozenset(FIX_KINDS)
    source = _fix_input(path)
    to_stdout = output is not None and str(output) == "-"
    if output is not None and not to_stdout and _same_file(source, output):
        _fail(f"--output {output} is the input file; use --in-place to rewrite it")
    settings = _lookup_settings(
        sources=sources,
        offline=offline,
        no_cache=no_cache,
        cache_path=cache_path,
        concurrency=concurrency,
        email=email,
        llm=llm,
    )
    # Loaded only when a fix runs, so --help, --version and the cache commands start quickly.
    from citevet import api
    from citevet.fix import FixKind, fix_bib_text, read_bib_file, summary_lines

    errors = Console(stderr=True)
    try:
        bib = read_bib_file(source)
        with (
            _logging_to(errors, verbose=verbose, quiet=quiet),
            _progress(errors, source.name, enabled=not quiet and errors.is_terminal) as on_result,
        ):
            report = api.check_bib_text(
                bib.text, settings=settings, input_name=source.name, on_result=on_result
            )
    except CiteVetError as exc:
        _fail(str(exc))
    if _nothing_checked(report):
        _fail(_unreachable_message(settings))
    result = fix_bib_text(
        bib.text, report, kinds={FixKind(kind) for kind in selected}, encoding=bib.encoding
    )
    # Written first, so a file that cannot be written gets one error line and no list of fixes.
    if output is not None:
        _write_fixed(result.text, bib.encode(result.text), output, to_stdout=to_stdout)
    elif in_place:
        if result.changed:
            _write_in_place(source, bib.data, bib.encode(result.text))
    else:
        _show_diff(
            result.diff(source.name),
            Console(highlight=False),
            _diff_bytes(bib, result.original, result.text, source.name),
        )
    if not quiet:
        for warning in (*bib.warnings, *report.warnings, *result.warnings):
            errors.print(Text(f"Warning: {printable(warning)}", style="yellow"), soft_wrap=True)
        lines = summary_lines(result)
        if lines:
            errors.print(Text(f"Fixes for {source.name}:", style="bold"), soft_wrap=True)
        for line in lines:
            errors.print(Text(f"  {printable(line)}"), soft_wrap=True)
        errors.print(Text(_fix_outcome(result.changed, source, output, in_place)), soft_wrap=True)
    if result.changed:
        raise typer.Exit(EXIT_FINDINGS)


def _write_fixed(text: str, data: bytes, output: Path, *, to_stdout: bool) -> None:
    """Write the fixed file to ``output``, or to standard output; byte for byte either way."""
    if to_stdout:
        _write_exactly(sys.stdout, text, data)
        return
    try:
        output.write_bytes(data)
    except OSError as exc:
        _fail(f"cannot write {output}: {exc.strerror or exc}")


def _write_exactly(stream: IO[str], text: str, data: bytes) -> None:
    """Write ``data`` to the byte stream beneath ``stream``, so the output is exactly those bytes
    whatever the stream's encoding and newline translation; ``text`` when it has no such
    stream."""
    stream.flush()
    binary = getattr(stream, "buffer", None)
    if binary is None:
        stream.write(text)
    else:
        binary.write(data)
        binary.flush()
    stream.flush()


def _diff_bytes(bib: BibFile, before: str, after: str, name: str) -> bytes:
    """The diff as bytes that ``patch`` can apply to the file: in its encoding, with its UTF-8
    byte-order mark on the first line when it has one. A UTF-16 file, which ``patch`` cannot
    read anyway, gets a UTF-8 diff."""
    from citevet.fix import unified_diff

    if bib.encoding not in ("utf-8", "latin-1"):
        return unified_diff(before, after, name).encode()
    mark = "\ufeff" if bib.bom else ""
    # Only the file name can hold a character Latin-1 lacks; the lines come from the file.
    return unified_diff(mark + before, mark + after, name).encode(bib.encoding, "replace")


def _write_in_place(source: Path, original: bytes, data: bytes) -> None:
    """Save the original as ``<name>.bak``, then replace the file with the fixed one.

    The file is read again first: if it changed while the check ran, nothing is written, so
    edits made meanwhile are never lost. The backup is written to a new file that replaces any
    old one, never through a symbolic link, and one that is a link is refused: in a cloned
    repository it could point anywhere. A file that is a link to its own backup is refused too:
    the fixed file would be written over the original just saved.
    """
    from citevet.fix import backup_path, write_atomically, write_backup

    backup = backup_path(source)
    try:
        if source.read_bytes() != original:
            _fail(f"{source} changed while it was being checked; nothing was written")
        if backup.is_symlink():
            _fail(
                f"{backup} is a symbolic link; remove it, or write the fixed file elsewhere with "
                "-o FILE. Nothing was written"
            )
        if _same_file(source, backup):
            _fail(
                f"{source} is a symbolic link to {backup}, where the original would be saved; "
                "write the fixed file elsewhere with -o FILE. Nothing was written"
            )
        write_backup(backup, original, like=source)
        # Through a symbolic link to the file it points to, so the link stays a link.
        write_atomically(source.resolve(), data)
    except OSError as exc:
        _fail(f"cannot write {exc.filename or source}: {exc.strerror or exc}")


def _fix_outcome(changed: bool, source: Path, output: Path | None, in_place: bool) -> str:
    """The closing line of ``citevet fix``: what was written, or how to write it."""
    name = source.name
    if output is not None:
        to_stdout = str(output) == "-"
        if changed:
            return f"Wrote the fixed {name} to {'standard output' if to_stdout else output}"
        return f"Nothing to fix in {name}" + ("" if to_stdout else f"; copied it to {output}")
    if not changed:
        return f"Nothing to fix in {name}"
    if in_place:
        return f"Fixed {name}; the original is in {name}.bak"
    return (
        f"Nothing was written; run again with --in-place to fix {name}, or with -o FILE to "
        "write the fixed file elsewhere"
    )


# --- cache ----------------------------------------------------------------------------------

CachePathOption = Annotated[
    Path | None,
    typer.Option("--cache-path", metavar="FILE", help="The HTTP cache file.", show_default=False),
]


@cache_app.command("info")
def cache_info(cache_path: CachePathOption = None) -> None:
    """Show where the HTTP cache is and how much it holds.

    The file is only read: a file that is not a CiteVet cache is reported, never changed.
    """
    path = _settings(cache_path=cache_path).cache_path
    console = Console()
    if not path.exists():
        console.print(Text(f"No HTTP cache at {path} yet."), soft_wrap=True)
        return
    try:
        info = read_info(path)
    except CiteVetError as exc:
        _fail(str(exc))
    console.print(Text(f"Path:     {info['path']}"), soft_wrap=True)
    entries = plural(info["entries"], "response")
    if info["expired"]:
        entries += f" ({info['expired']} expired)"
    console.print(Text(f"Entries:  {entries}"))
    console.print(Text(f"Size:     {_size(info['size_bytes'])}"))


@cache_app.command("clear")
def cache_clear(cache_path: CachePathOption = None) -> None:
    """Delete every cached response.

    A file that is not a CiteVet cache is refused and left as it is.
    """
    path = _settings(cache_path=cache_path).cache_path
    console = Console()
    if not path.exists():
        console.print(Text(f"No HTTP cache at {path}; nothing to clear."), soft_wrap=True)
        return
    try:
        cache = SqliteCache(path)
    except NotACacheError as exc:
        _fail(f"{exc}; it was left as it is")
    except CiteVetError as exc:
        _fail(str(exc))
    try:
        removed = cache.clear()
    except CiteVetError as exc:
        _fail(str(exc))
    finally:
        cache.close()
    console.print(
        Text(f"Removed {plural(removed, 'cached response')} from {path}."), soft_wrap=True
    )


def _size(size: int) -> str:
    if size < 1024:
        return plural(size, "byte")
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


# --- entry point ----------------------------------------------------------------------------


def _utf8_output() -> None:
    """Write UTF-8 even where the locale asks for another encoding (Windows pipes).

    Reports contain symbols and accented names that legacy code pages cannot encode.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and codecs.lookup(stream.encoding).name != "utf-8":
            stream.reconfigure(encoding="utf-8")


def main() -> None:
    """Run the ``citevet`` command line."""
    _utf8_output()
    try:
        app()
    except Exception:
        # A bug: show the traceback, but keep exit status 1 meaning "findings" for scripts.
        errors = Console(stderr=True)
        errors.print_exception(show_locals=False)
        errors.print(
            Text(
                f"Internal error in CiteVet {__version__}; please report it at {PROJECT_URL}/issues"
            ),
            soft_wrap=True,
        )
        sys.exit(EXIT_ERROR)
