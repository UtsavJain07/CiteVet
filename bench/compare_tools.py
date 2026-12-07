"""Head-to-head: CiteVet and three open-source reference checkers on the same BibTeX files.

Usage::

    uv run python -m bench.compare_tools install
    uv run python -m bench.compare_tools prepare [--version-tag V]
    uv run python -m bench.compare_tools run [TOOL ...] [--dataset NAME ...] [--again]
        [--timeout-minutes N] [--version-tag V]
    uv run python -m bench.compare_tools rescore [--version-tag V]
    uv run python -m bench.compare_tools note TOOL TEXT [--version-tag V]

``install`` puts each tool, at its pinned version (:data:`TOOLS`), in an environment of its own
under ``bench/.cache/tools/``, never in CiteVet's: RefChecker (``academic-refchecker``) and
check-hallucinations in a virtual environment each, made with ``uv venv`` and filled with
``uv pip install``; Hallucinator as the command-line program of its GitHub release, checked
against the SHA-256 the release publishes (the PyPI package of the same version holds only
Python bindings, no program). Hallucinator is AGPL-licensed and only ever runs as a separate
program; nothing here imports it.

``prepare`` writes each dataset's entries to ``bench/.cache/compare/``: a fixed-seed subset of
the dataset's test split (:data:`SUBSET`, seed 0), in a seeded order so that a source failing
part-way through a run does not hit one kind of entry only. Each entry is written as it is in
the benchmark except for its key, which becomes a neutral unique one (``real001``) mapped back to
the item id in ``<dataset>.keys.json``. A dataset whose test split is no larger than its quota is
taken whole; ``real`` is sampled per paper, in proportion to the papers' sizes. An entry whose
title repeats an earlier one's goes to a further file (``<dataset>.part2.bib``...), because
RefChecker checks a title once per file; every tool checks every file.

``run`` checks those files with each tool named (default: all four), one run at a time, each tool as
a separate process with a clean environment: no API key, no contact address, a home folder of its
own under ``bench/.cache/tools/`` so that no personal configuration is read, and the tool's own
cache turned on (``--fresh`` empties it before each run). CiteVet runs with its default settings,
the User-Agent ``citevet-bench`` and an HTTP cache of its own. Every tool checks a dataset before
the next dataset starts, and the order of the tools rotates from one dataset to the next (the report
lists the order the runs actually had). A tool and dataset already run are skipped unless
``--again`` is given. Raw outputs and logs stay under ``bench/.cache/compare/out/<tool>/``; the
outcome of every entry goes to ``bench/results/<version>/compare_<tool>.jsonl``, and the conditions
(versions, commands, start times, durations, exit status, refused or failed requests) to
``compare_meta.json``. ``rescore`` maps the stored raw outputs again without running anything;
``note`` adds an observation to a tool's entry in ``compare_meta.json``. ``python -m
bench.compare_tables`` computes the metrics.

Each entry gets one of three outcomes: ``flagged`` (the tool reports the reference as wrong or
not found), ``not_flagged``, or ``unchecked`` (the tool could not check it: its lookups failed, it
skipped the entry, or the run produced no output). Unchecked is counted on its own, never as a
pass or a flag. Each tool keeps its own verdict when only some of its lookups failed; every
result line lists the parts of the output that decided its outcome, plus ``failed:<source>`` for
each source the tool reports as failed for that entry (Hallucinator's ``failed_dbs`` and failing
``db_results``, the checkers named in RefChecker's "checker failures", the service named by
check-hallucinations' ``unchecked`` findings, CiteVet's attempts with status ``error`` or
``unavailable``). Parts of the output that could not change the outcome (RefChecker's warnings,
for example) are kept apart as context. The outputs are read as follows.

RefChecker 3.1.17 (``--paper F --report-file R --report-format json``)
    ``records`` holds one record per reference with something to report; its entry is
    ``record["original_reference"]["bibtex_key"]``. Its issues are the dicts in
    ``record["_original_errors"]``, each an error (key ``error_type``), a warning
    (``warning_type``) or a note (``info_type``). Flagged: ``hallucination_assessment.verdict``
    is ``LIKELY``; or an error of a type other than ``unverified``, ``processing_failed`` and
    ``api_failure``; or an ``unverified`` issue (error or warning: the reference was not found)
    on which some checker answered. An ``unverified`` issue on which no checker answered
    (``error_details`` starting "All available checkers failed", or ``sources_negative`` of 0),
    or whose title was too short to search, and a ``processing_failed`` or ``api_failure`` error
    (RefChecker failed itself) make the entry unchecked when nothing flags it. An ``unverified``
    issue saying "URL references paper" is what RefChecker prints as "Verified via URL": not
    flagged. Warnings and notes alone: not flagged. RefChecker
    drops an entry whose title (ignoring case) repeats an earlier entry's before checking: such
    an entry is unchecked. Any other entry without a record was verified: not flagged. When
    ``summary.total_references_processed`` does not match the entries left after that rule,
    every entry without a record counts as unchecked.

Hallucinator 0.2.2 (``check --json R``)
    The report is a list with one object per input file; its ``references`` each have an
    ``index`` (0-based position in the file, cross-checked against the entry's title) and an
    ``effective_status`` (``status`` when absent). Flagged: ``not_found`` and ``mismatch``.
    Unchecked: ``skipped`` (for BibTeX input, a title under four words or none: see its
    ``skip_reason``), and a ``not_found`` reference that no database answered (every
    ``db_results`` status ``error``, ``rate_limited``, ``timeout`` or ``skipped``, the offline
    ``Standards`` list aside). Not flagged: ``verified``. An entry the report does not list:
    unchecked.

check-hallucinations 0.23.0 (``--json F``)
    Standard output is a JSON array of findings ``{file, key, line, rule, message}``. Flagged: a
    finding with rule ``not-found``, ``doi-not-found``, ``arxiv-not-found``, ``web-not-found`` or
    one ending in ``-mismatch`` (title, authors, year, DOI, arXiv, web page). Unchecked: findings
    ``unchecked``, ``no-url``, ``no-title`` and ``unparsed`` (whose ``key`` is empty: its
    ``line`` locates the entry), when no rule flags the entry. An entry without findings was
    confirmed: not flagged. Exit status 2, or output that is not a JSON array: all unchecked.

CiteVet (``check F --format json``)
    ``results[i].reference.key`` and ``results[i].verdict``: ``not_found`` and ``mismatch`` are
    flagged, ``verified`` not flagged. ``cant_check`` is not flagged when a source answered
    (a book or report searched for and not found is reported without a warning) and unchecked
    when none was asked (a web page); ``incomplete`` (a source it needed failed) is unchecked.
    An entry without a result is unchecked.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rapidfuzz import fuzz

from bench.common import CACHE, REPO, RESULTS, Item, Label, sha256_file
from bench.import_external import allocate, seeded_order
from bench.run import (
    BenchError,
    check_frozen,
    load_dataset,
    read_hashes,
    setup_logging,
    version_tag,
    write_atomic,
)
from citevet import PROJECT_URL, __version__
from citevet.extract.bib import parse_bib

__all__ = [
    "COMPARE_DIR",
    "DATASETS",
    "FAILED_PREFIX",
    "FLAGGED",
    "NOT_FLAGGED",
    "RESULT_PREFIX",
    "SUBSET",
    "TOOLS",
    "TOOLS_DIR",
    "TOOL_ORDER",
    "UNCHECKED",
    "CompareLine",
    "CompareMeta",
    "Entry",
    "Mapped",
    "OutputError",
    "PreparedFile",
    "ToolRun",
    "ToolSpec",
    "command",
    "compare_lines",
    "environment",
    "main",
    "map_check_hallucinations",
    "map_citevet",
    "map_hallucinator",
    "map_output",
    "map_refchecker",
    "prepare_dataset",
    "read_compare_lines",
    "read_meta",
    "read_prepared",
    "refchecker_checked",
    "rekey",
    "request_counts",
    "rotate",
    "select_items",
]

logger = logging.getLogger(__name__)

Outcome = Literal["flagged", "not_flagged", "unchecked"]
FLAGGED: Outcome = "flagged"
NOT_FLAGGED: Outcome = "not_flagged"
UNCHECKED: Outcome = "unchecked"
FAILED_PREFIX = "failed:"
"""Signals naming a source whose lookup failed for the entry (timeout, error, rate limit)."""

SEED = 0
SUBSET: dict[str, int] = {"check_hallucinations": 47, "iclr2026": 40, "seeded": 70, "real": 120}
"""Entries taken from each dataset's test split, datasets in the order they run."""
DATASETS: tuple[str, ...] = tuple(SUBSET)
KEY_PREFIXES: dict[str, str] = {
    "check_hallucinations": "chk",
    "iclr2026": "iclr",
    "seeded": "seeded",
    "real": "real",
}
COMPARE_DIR = CACHE / "compare"
"""The ``.bib`` files, key maps, raw outputs and logs. Never committed."""
TOOLS_DIR = CACHE / "tools"
"""One environment per tool. Never committed."""
META_NAME = "compare_meta.json"
RESULT_PREFIX = "compare_"
USER_AGENT = "citevet-bench"
RUN_TIMEOUT_MINUTES = 240
"""A run still going after this long is stopped and its entries count as unchecked."""
BASE_PATH = "/usr/bin:/bin"


# --- the tools ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """One checker in the comparison."""

    name: str
    label: str
    package: str
    version: str
    licence: str
    url: str
    install: str
    """How the comparison installs it."""
    settings: str
    """What it runs with, beyond its defaults."""


HALLUCINATOR_RELEASE = "https://github.com/gianlucasb/hallucinator/releases/download/v0.2.2"
HALLUCINATOR_ASSETS: dict[tuple[str, str], str] = {
    ("Darwin", "arm64"): "hallucinator-cli-aarch64-apple-darwin",
    ("Darwin", "x86_64"): "hallucinator-cli-x86_64-apple-darwin",
    ("Linux", "x86_64"): "hallucinator-cli-x86_64-unknown-linux-gnu",
}
"""The release's command-line archive (``<name>.tar.xz``) for each system and machine."""

TOOLS: dict[str, ToolSpec] = {
    "citevet": ToolSpec(
        name="citevet",
        label="CiteVet",
        package="citevet",
        version=__version__,
        licence="MIT",
        url=PROJECT_URL,
        install="this repository (uv sync)",
        settings="default settings; CITEVET_USER_AGENT=citevet-bench; no contact address; an "
        "HTTP cache of its own, empty at the start, in bench/.cache/tools/citevet/"
        "http-cache.sqlite3",
    ),
    "hallucinator": ToolSpec(
        name="hallucinator",
        label="Hallucinator",
        package="hallucinator",
        version="0.2.2",
        licence="AGPL-3.0-or-later",
        url="https://github.com/gianlucasb/hallucinator",
        install="the command-line program of GitHub release v0.2.2 (the PyPI package 0.2.2 holds "
        "only Python bindings), SHA-256 checked against the release's checksum file",
        settings="no API key, no offline databases, query cache in bench/.cache/tools/"
        "hallucinator/cache.sqlite3",
    ),
    "refchecker": ToolSpec(
        name="refchecker",
        label="RefChecker",
        package="academic-refchecker",
        version="3.1.17",
        licence="MIT",
        url="https://github.com/markrussinovich/refchecker",
        install="uv venv + uv pip install academic-refchecker==3.1.17 (no extras: no LLM)",
        settings="no API key, no LLM provider, no local databases, --cache bench/.cache/tools/"
        "refchecker/cache",
    ),
    "check_hallucinations": ToolSpec(
        name="check_hallucinations",
        label="check-hallucinations",
        package="check-hallucinations",
        version="0.23.0",
        licence="MIT",
        url="https://github.com/ASSERT-KTH/check-hallucinations",
        install="uv venv + uv pip install check-hallucinations==0.23.0",
        settings="no Semantic Scholar key (null keyring backend, no environment variable); its "
        "file cache under the tool's own home folder",
    ),
}
TOOL_ORDER: tuple[str, ...] = ("citevet", "hallucinator", "refchecker", "check_hallucinations")
"""The order of the tools on the first dataset; it rotates by one for each later dataset."""


def tool_dir(tool: str) -> Path:
    return TOOLS_DIR / tool


def tool_home(tool: str) -> Path:
    """The home folder a tool runs with: it reads no configuration of the person running it,
    and whatever it writes under ``~`` stays in the benchmark's cache."""
    return tool_dir(tool) / "home"


def work_dir(tool: str) -> Path:
    """The (empty) working directory a tool runs in: no ``.env`` or config file to pick up."""
    return COMPARE_DIR / "work" / tool


def citevet_cache() -> Path:
    """CiteVet's HTTP cache in the comparison: its own, like every other tool's, and not the
    benchmark's, whose answers were fetched before the comparison started."""
    return tool_dir("citevet") / "http-cache.sqlite3"


def hallucinator_program() -> Path:
    return tool_dir("hallucinator") / "bin" / "hallucinator-cli"


def venv_program(tool: str, program: str) -> Path:
    return tool_dir(tool) / "bin" / program


def command(tool: str, bib: Path, report: Path) -> list[str]:
    """The command that checks ``bib`` with ``tool`` and writes its JSON report to ``report``
    (check-hallucinations prints its report on standard output instead)."""
    if tool == "citevet":
        return [
            *(sys.executable, "-m", "citevet", "check", str(bib)),
            *("--format", "json", "--output", str(report), "--quiet"),
            *("--cache-path", str(citevet_cache())),
        ]
    if tool == "hallucinator":
        return [
            *(str(hallucinator_program()), "check", "--no-color", "--json", str(report)),
            *("--cache-path", str(tool_dir(tool) / "cache.sqlite3"), str(bib)),
        ]
    if tool == "refchecker":
        return [
            *(str(venv_program(tool, "academic-refchecker")), "--paper", str(bib)),
            *("--report-file", str(report), "--report-format", "json"),
            *("--cache", str(tool_dir(tool) / "cache")),
        ]
    if tool == "check_hallucinations":
        return [str(venv_program(tool, "check-hallucinations")), "--json", str(bib)]
    raise BenchError(f"unknown tool {tool!r}; choose from {', '.join(TOOLS)}")


def environment(tool: str) -> dict[str, str]:
    """The whole environment a tool runs with. Nothing is inherited, so no API key, contact
    address or LLM setting of the person running the benchmark reaches it."""
    env = {
        "PATH": BASE_PATH,
        "HOME": str(tool_home(tool)),
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "NO_COLOR": "1",
    }
    if tool == "citevet":
        env["CITEVET_USER_AGENT"] = USER_AGENT
    if tool == "check_hallucinations":
        # Without this, the tool asks the system keychain for a Semantic Scholar key.
        env["PYTHON_KEYRING_BACKEND"] = "keyring.backends.null.Keyring"
    return env


def report_to_stdout(tool: str) -> bool:
    return tool == "check_hallucinations"


def installed_version(tool: str) -> str | None:
    """The version of ``tool`` found in its environment, or ``None`` when it is missing."""
    if tool == "citevet":
        return __version__
    try:
        if tool == "hallucinator":
            program = hallucinator_program()
            if not program.is_file():
                return None
            output = _quiet_run([str(program), "--version"], tool)
            match = re.search(r"(\d+\.\d+\.\d+\S*)", output)
            return match.group(1) if match else None
        python = venv_program(tool, "python")
        if not python.is_file():
            return None
        # importlib.metadata reads the installed distribution's metadata; the tool itself is
        # not imported.
        script = "import importlib.metadata as m, sys; print(m.version(sys.argv[1]))"
        return _quiet_run([str(python), "-I", "-c", script, TOOLS[tool].package], tool).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _quiet_run(argv: Sequence[str], tool: str) -> str:
    tool_home(tool).mkdir(parents=True, exist_ok=True)
    return subprocess.run(  # noqa: S603 - fixed argument lists, no shell
        list(argv),
        env=environment(tool),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
    ).stdout


# --- installation -------------------------------------------------------------------------------


def install(tools: Iterable[str]) -> None:
    """Install every tool of ``tools`` that is missing or at another version."""
    for tool in tools:
        spec = TOOLS[tool]
        if tool == "citevet":
            continue
        found = installed_version(tool)
        if found == spec.version:
            logger.info("%s %s is installed", spec.label, found)
            continue
        if tool == "hallucinator":
            _install_hallucinator()
        else:
            _install_venv(tool)
        found = installed_version(tool)
        if found != spec.version:
            raise BenchError(f"{spec.label}: expected version {spec.version}, found {found}")
        logger.info("installed %s %s", spec.label, found)


def _install_venv(tool: str) -> None:
    uv = shutil.which("uv")
    if uv is None:
        raise BenchError("uv is needed to install the tools (https://docs.astral.sh/uv/)")
    spec = TOOLS[tool]
    folder = tool_dir(tool)
    if folder.exists():
        shutil.rmtree(folder)
    steps = [
        [uv, "venv", "--quiet", "--python", "3.12", str(folder)],
        [
            *(uv, "pip", "install", "--quiet"),
            *("--python", str(venv_program(tool, "python")), f"{spec.package}=={spec.version}"),
        ],
    ]
    for step in steps:
        subprocess.run(step, check=True, stdin=subprocess.DEVNULL)  # noqa: S603


def _install_hallucinator() -> None:
    asset = HALLUCINATOR_ASSETS.get((platform.system(), platform.machine()))
    if asset is None:
        raise BenchError(
            f"Hallucinator's release has no program for {platform.system()} {platform.machine()}"
        )
    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(follow_redirects=True, timeout=120, headers=headers) as client:
        archive = client.get(f"{HALLUCINATOR_RELEASE}/{asset}.tar.xz")
        archive.raise_for_status()
        listed = client.get(f"{HALLUCINATOR_RELEASE}/{asset}.tar.xz.sha256")
        listed.raise_for_status()
    expected = listed.text.split()[0].lower() if listed.text.split() else ""
    actual = hashlib.sha256(archive.content).hexdigest()
    if actual != expected:
        raise BenchError(f"{asset}.tar.xz has SHA-256 {actual}, the release lists {expected!r}")
    member_name = f"{asset}/hallucinator-cli"
    with tarfile.open(fileobj=io.BytesIO(archive.content), mode="r:xz") as bundle:
        member = bundle.getmember(member_name)
        handle = bundle.extractfile(member)
        if handle is None:
            raise BenchError(f"{member_name} is not a file in the release archive")
        program = hallucinator_program()
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_bytes(handle.read())
    program.chmod(0o755)
    (tool_dir("hallucinator") / "archive.sha256").write_text(f"{actual}  {asset}.tar.xz\n")


# --- preparing the files ------------------------------------------------------------------------


class Entry(BaseModel):
    """One entry of a prepared ``.bib`` file."""

    model_config = ConfigDict(extra="forbid")

    key: str
    id: str
    """The benchmark item it was written from."""
    line: int
    """The 1-based line the entry starts on."""
    title: str = ""
    """Its title as CiteVet reads it, to cross-check outputs that give positions."""
    part: int = 1
    """The file of the dataset it is in (see :func:`assign_parts`)."""


class PreparedFile(BaseModel):
    """``<dataset>.keys.json``: what ``prepare`` wrote for one dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset: str
    seed: int
    sha256: str
    """Of the ``.bib`` file (the first, when there are several)."""
    part_sha256: list[str] = Field(default_factory=list)
    """Of each further file (parts 2, 3...)."""
    data: dict[str, str] = Field(default_factory=dict)
    """The sha256 of each item file the entries come from, by path relative to ``bench/data``."""
    labels: dict[str, int] = Field(default_factory=dict)
    entries: list[Entry] = Field(default_factory=list)


def select_items(items: Mapping[str, Sequence[Item]], size: int, seed: int = SEED) -> list[Item]:
    """``size`` test items from ``items`` (grouped by the file they come from), in a seeded order.

    All test items are taken when there are no more than ``size``; otherwise each file gives a
    share in proportion to its test items (largest remainders), drawn in a seeded order.
    """
    groups = {
        name: sorted((item for item in group if item.split == "test"), key=lambda i: i.id)
        for name, group in items.items()
    }
    groups = {name: group for name, group in groups.items() if group}
    available = sum(len(group) for group in groups.values())
    if size > available:
        raise BenchError(f"cannot take {size} test items from {available}")
    if size == available:
        chosen = [item for group in groups.values() for item in group]
    else:
        shares = allocate({name: len(group) for name, group in groups.items()}, size)
        chosen = [
            item
            for name, group in groups.items()
            for item in seeded_order(group, seed)[: shares[name]]
        ]
    return seeded_order(sorted(chosen, key=lambda item: item.id), seed)


_ENTRY_HEAD = re.compile(r"\A\s*@\s*([A-Za-z]+)\s*([{(])\s*([^,\s]*)\s*,")


def rekey(bibtex: str, key: str) -> str:
    """``bibtex`` (one entry) with its key replaced by ``key``, otherwise as written."""
    match = _ENTRY_HEAD.match(bibtex)
    if match is None:
        raise BenchError(f"not a BibTeX entry: {bibtex[:60]!r}")
    return f"@{match.group(1)}{match.group(2)}{key}," + bibtex[match.end() :].rstrip()


def _entry_title(bibtex: str) -> str:
    references = parse_bib(bibtex).references
    return (references[0].title or "") if references else ""


def prepare_dataset(name: str, size: int, *, seed: int = SEED) -> tuple[list[str], PreparedFile]:
    """The ``.bib`` text of each file of dataset ``name``'s subset (one, unless titles repeat:
    see :func:`assign_parts`) and what they hold."""
    dataset = load_dataset(name)
    by_file = {dataset.key(path): items for path, items in dataset.files.items()}
    chosen = select_items(by_file, size, seed)
    check_frozen(dataset, chosen, read_hashes())
    prefix = KEY_PREFIXES.get(name, name.replace("_", ""))
    rekeyed: list[tuple[Item, str, str]] = []
    for number, item in enumerate(chosen, start=1):
        if item.kind != "bibtex" or not item.bibtex:
            raise BenchError(f"item {item.id} has no BibTeX entry")
        key = f"{prefix}{number:03d}"
        rekeyed.append((item, key, rekey(item.bibtex, key)))
    titles = [_entry_title(block) for _, _, block in rekeyed]
    blocks: dict[int, list[str]] = {}
    next_line: dict[int, int] = {}
    entries: list[Entry] = []
    for (item, key, block), title, part in zip(rekeyed, titles, assign_parts(titles), strict=True):
        line = next_line.get(part, 1)
        blocks.setdefault(part, []).append(block)
        entries.append(Entry(key=key, id=item.id, line=line, title=title, part=part))
        next_line[part] = line + block.count("\n") + 2
    texts = ["\n\n".join(blocks[part]) + "\n" for part in sorted(blocks)]
    chosen_ids = {item.id for item in chosen}
    used = {
        dataset.key(path)
        for path, items in dataset.files.items()
        if any(item.id in chosen_ids for item in items)
    }
    digests = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
    prepared = PreparedFile(
        dataset=name,
        seed=seed,
        sha256=digests[0],
        part_sha256=digests[1:],
        data={key: value for key, value in dataset.hashes().items() if key in used},
        labels=dict(sorted(Counter(item.label for item in chosen).items())),
        entries=entries,
    )
    return texts, prepared


def assign_parts(titles: Sequence[str]) -> list[int]:
    """The file (1, 2...) each entry goes to: an entry whose title repeats an earlier one's goes
    to a later file. RefChecker checks a title once per file and drops the entries that repeat
    it, so a dataset that holds a real reference and an invented variant with the same title
    would otherwise lose the variant there. Titles are compared by their letters and digits."""
    seen: Counter[str] = Counter()
    parts: list[int] = []
    for title in titles:
        normal = _normal_title(title)
        seen[normal] += 1
        parts.append(seen[normal] if normal else 1)
    return parts


def part_numbers(prepared: PreparedFile) -> list[int]:
    return list(range(1, 2 + len(prepared.part_sha256)))


def bib_path(dataset: str, part: int = 1) -> Path:
    return COMPARE_DIR / (f"{dataset}.bib" if part == 1 else f"{dataset}.part{part}.bib")


def keys_path(dataset: str) -> Path:
    return COMPARE_DIR / f"{dataset}.keys.json"


def prepare(datasets: Iterable[str], *, version: str) -> None:
    """Write every dataset's ``.bib`` files and key map, and record them in the run metadata."""
    meta = read_meta(version) or CompareMeta(version=version)
    for name in datasets:
        texts, prepared = prepare_dataset(name, SUBSET[name])
        for stale in COMPARE_DIR.glob(f"{name}.part*.bib"):
            stale.unlink()
        for part, text in enumerate(texts, start=1):
            write_atomic(bib_path(name, part), text)
        write_atomic(keys_path(name), prepared.model_dump_json(indent=2) + "\n")
        meta.datasets[name] = DatasetInfo(
            file=_shown(bib_path(name)),
            more_files=[_shown(bib_path(name, part)) for part in part_numbers(prepared)[1:]],
            entries=len(prepared.entries),
            labels=prepared.labels,
            sha256=prepared.sha256,
            part_sha256=prepared.part_sha256,
            data=prepared.data,
        )
        logger.info("%s: %d entries in %d file(s)", name, len(prepared.entries), len(texts))
    meta.seed = SEED
    write_meta(meta)


def read_prepared(dataset: str) -> PreparedFile:
    """The key map of a prepared dataset, after checking its ``.bib`` file is unchanged."""
    path = keys_path(dataset)
    if not path.is_file():
        raise BenchError(f"{_shown(path)} is missing; run python -m bench.compare_tools prepare")
    prepared = PreparedFile.model_validate_json(path.read_text(encoding="utf-8"))
    for part, digest in zip(
        part_numbers(prepared), [prepared.sha256, *prepared.part_sha256], strict=True
    ):
        if sha256_file(bib_path(dataset, part)) != digest:
            raise BenchError(f"{_shown(bib_path(dataset, part))} changed since it was prepared")
    return prepared


# --- reading the outputs ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Mapped:
    """What a tool's output says about one entry."""

    outcome: Outcome
    signals: tuple[str, ...] = ()
    """The parts of the output that decided it (rule names, issue types, statuses), and
    ``failed:<source>`` for each source the tool reports as failed for the entry."""
    context: tuple[str, ...] = ()
    """Other parts of the output about the entry, which could not change its outcome (a
    RefChecker warning, for example)."""


class OutputError(Exception):
    """A tool's output cannot be read."""


def _load_json(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError as exc:
        raise OutputError(f"not JSON: {exc}") from exc


def map_citevet(text: str, entries: Sequence[Entry]) -> dict[str, Mapped]:
    """CiteVet's JSON report (see the module docstring)."""
    data = _load_json(text)
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list):
        raise OutputError("no results list")
    found: dict[str, Mapped] = {}
    for result in results:
        if not isinstance(result, dict):
            continue
        reference = result.get("reference")
        key = reference.get("key") if isinstance(reference, dict) else None
        verdict = str(result.get("verdict", ""))
        if not isinstance(key, str):
            continue
        attempts = [item for item in result.get("attempts") or [] if isinstance(item, dict)]
        searched = any(item.get("status") in ("match", "no_match") for item in attempts)
        if verdict in ("not_found", "mismatch"):
            outcome = FLAGGED
        elif verdict == "verified" or (verdict == "cant_check" and searched):
            # A reference CiteVet searched for and then reported as "can't check" (a book or
            # report that isn't found) carries no warning: the person sees no flag.
            outcome = NOT_FLAGGED
        else:
            outcome = UNCHECKED
        majors = [
            f"major:{issue.get('field')}"
            for issue in result.get("issues") or []
            if isinstance(issue, dict) and issue.get("severity") == "major"
        ]
        failed = [
            f"{FAILED_PREFIX}{attempt.get('source')}"
            for attempt in attempts
            if attempt.get("status") in ("error", "unavailable")
        ]
        searched_signal = ["searched"] if verdict == "cant_check" and searched else []
        signals = [f"verdict:{verdict}", *searched_signal, *majors, *failed]
        found[key] = Mapped(outcome, tuple(dict.fromkeys(signals)))
    return _complete(found, entries, Mapped(UNCHECKED, ("not-in-report",)))


_ALL_FAILED = "all available checkers failed"
_TOO_SHORT = re.compile(r"title too short|normalized title too short", re.IGNORECASE)
_URL_REFERENCES_PAPER = re.compile(r"url references paper", re.IGNORECASE)
_RC_NOT_EVIDENCE = frozenset({"processing_failed", "api_failure"})
"""Error types RefChecker gives when it failed itself, not evidence about the reference."""


def map_refchecker(text: str, entries: Sequence[Entry]) -> dict[str, Mapped]:
    """RefChecker's JSON report (see the module docstring)."""
    data = _load_json(text)
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        raise OutputError("no records list")
    found: dict[str, Mapped] = {}
    for record in data["records"]:
        if not isinstance(record, dict):
            continue
        original = record.get("original_reference")
        key = original.get("bibtex_key") if isinstance(original, dict) else None
        if isinstance(key, str):
            found[key] = _refchecker_record(record)
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    processed = summary.get("total_references_processed") if summary else None
    checked = refchecker_checked(entries)
    if isinstance(processed, int) and processed == len(checked):
        skipped = Mapped(UNCHECKED, ("skipped:repeated-title",))
        return {
            entry.key: found.get(
                entry.key, Mapped(NOT_FLAGGED) if entry.key in checked else skipped
            )
            for entry in entries
        }
    covered = isinstance(processed, int) and processed >= len(entries)
    absent = Mapped(NOT_FLAGGED) if covered else Mapped(UNCHECKED, ("not-in-report",))
    return _complete(found, entries, absent)


def refchecker_checked(entries: Sequence[Entry]) -> set[str]:
    """The keys of the entries RefChecker checks. Before checking a ``.bib`` file it drops every
    entry whose title, ignoring case, repeats an earlier entry's (a missing title counts as
    "Unknown Title", as it does there)."""
    seen: set[str] = set()
    keys: set[str] = set()
    for entry in entries:
        title = " ".join(entry.title.lower().split()) or "unknown title"
        if title not in seen:
            seen.add(title)
            keys.add(entry.key)
    return keys


def _refchecker_issues(record: Mapping[str, Any]) -> list[tuple[str, str, Mapping[str, Any]]]:
    """``(kind, type, issue)`` for each issue of a record: kind ``error``, ``warning`` or
    ``info``."""
    raw = record.get("_original_errors")
    if not isinstance(raw, list) or not raw:
        raw = [
            {"error_type": record.get("error_type"), "error_details": record.get("error_details")}
        ]
    issues: list[tuple[str, str, Mapping[str, Any]]] = []
    for issue in raw:
        if not isinstance(issue, dict):
            continue
        for kind in ("error", "warning", "info"):
            value = issue.get(f"{kind}_type")
            if value:
                issues.append((kind, str(value), issue))
                break
    return issues


def _nobody_answered(issue: Mapping[str, Any]) -> bool:
    """Whether an ``unverified`` issue means that no checker could be asked, rather than that
    the checkers asked found nothing."""
    details = str(issue.get("error_details") or issue.get("warning_details") or "")
    if details.strip().lower().startswith(_ALL_FAILED) or _TOO_SHORT.search(details):
        return True
    negative = issue.get("sources_negative")
    try:
        return negative is not None and int(negative) == 0
    except (TypeError, ValueError):
        return False


def _refchecker_failures(issue: Mapping[str, Any]) -> list[str]:
    """The checkers an ``unverified`` issue says failed ("Semantic Scholar API failed: ...")."""
    details = str(issue.get("error_details") or issue.get("warning_details") or "")
    match = _RC_FAILURES.search(details)
    if match is None:
        return []
    names: list[str] = []
    for failure in (match.group(1) or match.group(2) or "").split(";"):
        name = re.split(r"\s+API\b|:", failure.strip(), maxsplit=1)[0].strip()
        if name:
            names.append(name)
    return names


def _refchecker_record(record: Mapping[str, Any]) -> Mapped:
    signals: list[str] = []
    context: list[str] = []
    flagged = unchecked = False
    assessment = record.get("hallucination_assessment")
    if isinstance(assessment, dict) and assessment.get("verdict"):
        verdict = str(assessment["verdict"])
        flagged = verdict == "LIKELY"
        (signals if flagged else context).append(f"hallucination:{verdict}")
    for kind, kind_type, issue in _refchecker_issues(record):
        details = str(issue.get(f"{kind}_details") or "")
        if kind_type == "unverified" and kind != "info":
            if _URL_REFERENCES_PAPER.search(details):
                # RefChecker prints "Verified via URL" for these: the cited page shows the title.
                context.append(f"{kind}:unverified:url-references-paper")
            elif _nobody_answered(issue):
                signals.append(f"{kind}:unverified:no-checker-answered")
                unchecked = True
            else:
                signals.append(f"{kind}:unverified")
                flagged = True
            signals += [f"{FAILED_PREFIX}{name}" for name in _refchecker_failures(issue)]
            continue
        if kind == "error" and kind_type in _RC_NOT_EVIDENCE:
            signals.append(f"{kind}:{kind_type}")
            unchecked = True
            continue
        if kind != "error":
            context.append(f"{kind}:{kind_type}")
            continue
        signals.append(f"{kind}:{kind_type}")
        if kind_type == "author" and details.lower().startswith("author count mismatch"):
            # The cited list is shorter or longer than the record's, names otherwise matching.
            signals.append(f"{kind}:author:count-mismatch")
        flagged = True
    outcome = FLAGGED if flagged else UNCHECKED if unchecked else NOT_FLAGGED
    return Mapped(outcome, tuple(dict.fromkeys(signals)), tuple(dict.fromkeys(context)))


_HALLUCINATOR_FLAGGED = frozenset({"not_found", "mismatch"})
_HALLUCINATOR_UNCHECKED = frozenset({"skipped"})
_HALLUCINATOR_FAILED = frozenset({"error", "rate_limited", "timeout", "timed_out"})
_HALLUCINATOR_NOT_ASKED = frozenset({"skipped"})
_HALLUCINATOR_OFFLINE = frozenset({"Standards"})
"""Checks that run without a request, left out when asking whether every lookup failed."""
TITLE_AGREEMENT = 80
"""Least ``token_set_ratio`` between an entry's title and the title an output gives at its
position for the position to be trusted."""


def map_hallucinator(text: str, entries: Sequence[Entry]) -> dict[str, Mapped]:
    """Hallucinator's JSON report (see the module docstring)."""
    data = _load_json(text)
    papers = data if isinstance(data, list) else [data]
    if not papers or not all(isinstance(paper, dict) for paper in papers):
        raise OutputError("not a list of checked files")
    references = [
        reference
        for paper in papers
        if isinstance(paper.get("references"), list)
        for reference in paper["references"]
        if isinstance(reference, dict)
    ]
    found: dict[str, Mapped] = {}
    for reference in references:
        entry = _entry_at(reference, entries)
        if entry is not None:
            found[entry.key] = _hallucinator_reference(reference)
    return _complete(found, entries, Mapped(UNCHECKED, ("not-in-report",)))


def _normal_title(title: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", title.lower()).split())


def _entry_at(reference: Mapping[str, Any], entries: Sequence[Entry]) -> Entry | None:
    """The entry a reference of the report stands for: the one at its ``index`` when the titles
    agree, else the only entry with the same title."""
    title = _normal_title(str(reference.get("title") or ""))
    index = reference.get("index")
    if isinstance(index, int) and 0 <= index < len(entries):
        entry = entries[index]
        if not title or fuzz.token_set_ratio(title, _normal_title(entry.title)) >= TITLE_AGREEMENT:
            return entry
    same = [entry for entry in entries if title and _normal_title(entry.title) == title]
    return same[0] if len(same) == 1 else None


def _hallucinator_reference(reference: Mapping[str, Any]) -> Mapped:
    status = str(reference.get("effective_status") or reference.get("status") or "")
    lookups = [
        result
        for result in reference.get("db_results") or []
        if isinstance(result, dict) and result.get("db") not in _HALLUCINATOR_OFFLINE
    ]
    failed = {
        str(name) for name in reference.get("failed_dbs") or [] if name not in _HALLUCINATOR_OFFLINE
    }
    failed |= {
        str(result.get("db")) for result in lookups if result.get("status") in _HALLUCINATOR_FAILED
    }
    signals = [f"status:{status}", *(f"{FAILED_PREFIX}{name}" for name in sorted(failed))]
    if status in _HALLUCINATOR_UNCHECKED:
        return Mapped(UNCHECKED, tuple(signals))
    if status in _HALLUCINATOR_FLAGGED:
        answered = [
            result
            for result in lookups
            if result.get("status") not in _HALLUCINATOR_FAILED | _HALLUCINATOR_NOT_ASKED
        ]
        if status == "not_found" and not answered:
            return Mapped(UNCHECKED, (*signals, "no-lookup-answered"))
        return Mapped(FLAGGED, tuple(signals))
    return Mapped(NOT_FLAGGED, tuple(signals))


_CH_FLAGGED_RULES = frozenset({"not-found", "doi-not-found", "arxiv-not-found", "web-not-found"})
_CH_UNCHECKED_RULES = frozenset({"unchecked", "no-url", "no-title", "unparsed"})


def map_check_hallucinations(text: str, entries: Sequence[Entry]) -> dict[str, Mapped]:
    """check-hallucinations' JSON findings (see the module docstring)."""
    data = _load_json(text)
    if not isinstance(data, list):
        raise OutputError("not a JSON array of findings")
    by_line = {entry.line: entry.key for entry in entries}
    rules: dict[str, list[str]] = {}
    failures: dict[str, list[str]] = {}
    for finding in data:
        if not isinstance(finding, dict):
            continue
        key = finding.get("key")
        line = finding.get("line")
        if not key and isinstance(line, int):
            key = by_line.get(line)
        if not isinstance(key, str):
            continue
        rule = str(finding.get("rule", ""))
        rules.setdefault(key, []).append(rule)
        service = _CH_SERVICE.search(str(finding.get("message", "")))
        if rule == "unchecked" and service is not None:
            failures.setdefault(key, []).append(f"{FAILED_PREFIX}{service.group(1)}")
    found: dict[str, Mapped] = {}
    for key, names in rules.items():
        failed = tuple(dict.fromkeys(failures.get(key, [])))
        flagging = [
            name for name in names if name in _CH_FLAGGED_RULES or name.endswith("-mismatch")
        ]
        unchecking = [name for name in names if name in _CH_UNCHECKED_RULES]
        deciding = flagging or unchecking
        rest = tuple(dict.fromkeys(f"rule:{name}" for name in names if name not in deciding))
        decided = tuple(dict.fromkeys(f"rule:{name}" for name in deciding))
        outcome = FLAGGED if flagging else UNCHECKED if unchecking else NOT_FLAGGED
        found[key] = Mapped(outcome, decided + failed, rest)
    return _complete(found, entries, Mapped(NOT_FLAGGED))


def _complete(
    found: Mapping[str, Mapped], entries: Sequence[Entry], absent: Mapped
) -> dict[str, Mapped]:
    """An outcome for every entry, in file order: ``absent`` for those the output leaves out."""
    return {entry.key: found.get(entry.key, absent) for entry in entries}


MAPPERS: dict[str, Callable[[str, Sequence[Entry]], dict[str, Mapped]]] = {
    "citevet": map_citevet,
    "hallucinator": map_hallucinator,
    "refchecker": map_refchecker,
    "check_hallucinations": map_check_hallucinations,
}


def map_output(
    tool: str,
    text: str | None,
    entries: Sequence[Entry],
    *,
    exit_code: int | None = None,
    timed_out: bool = False,
) -> dict[str, Mapped]:
    """Every entry's outcome from a run's report text (``None`` when the run wrote none)."""
    if timed_out:
        reason = "run:timed-out"
    elif text is None or not text.strip():
        reason = "run:no-report"
    elif tool == "check_hallucinations" and exit_code == 2:
        reason = "run:exit-2"
    else:
        try:
            return MAPPERS[tool](text, entries)
        except OutputError as exc:
            logger.warning("%s: unreadable output: %s", tool, exc)
            reason = "run:unreadable-report"
    return {entry.key: Mapped(UNCHECKED, (reason,)) for entry in entries}


# --- what the runs asked for ----------------------------------------------------------------------

_CH_SERVICE = re.compile(
    r"(Semantic Scholar|OpenAlex|doi\.org handle API|doi\.org|arXiv)\b.*?"
    r"(HTTP \d{3}|unreachable|not reached)",
    re.IGNORECASE,
)
_RC_FAILURES = re.compile(
    r"checker failures: (.*)$|all available checkers failed: (.*)$", re.IGNORECASE | re.MULTILINE
)
_LOG_RATE_LIMIT = re.compile(r"\b429\b|too many requests|rate[ _-]?limit", re.IGNORECASE)


def request_counts(tool: str, text: str | None, log: str = "") -> dict[str, int]:
    """Failed or refused lookups a run reports, by source and reason, from its report and log.

    Hallucinator: database results other than a match, no match or skip; RefChecker: the
    checker failures named by its "not found" issues, and log lines about rate limits;
    check-hallucinations: the services named by its ``unchecked`` findings; CiteVet: requests,
    cache hits and errors per source.
    """
    counts: Counter[str] = Counter()
    data: Any = None
    if text and text.strip():
        try:
            data = json.loads(text)
        except ValueError:
            data = None
    if tool == "hallucinator" and isinstance(data, list):
        for paper in data:
            for reference in (paper.get("references") or []) if isinstance(paper, dict) else []:
                for result in reference.get("db_results") or []:
                    status = str(result.get("status"))
                    if status not in ("match", "no_match", "skipped", "author_mismatch"):
                        counts[f"{result.get('db')}: {status}"] += 1
    elif tool == "refchecker" and isinstance(data, dict):
        for record in data.get("records") or []:
            for _, kind_type, issue in _refchecker_issues(record):
                if kind_type != "unverified":
                    continue
                details = str(issue.get("error_details") or issue.get("warning_details") or "")
                match = _RC_FAILURES.search(details)
                if match:
                    for failure in (match.group(1) or match.group(2) or "").split(";"):
                        if failure.strip():
                            counts[f"checker failure: {failure.strip()}"] += 1
        counts["log lines about rate limits"] += sum(
            1 for line in log.splitlines() if _LOG_RATE_LIMIT.search(line)
        )
    elif tool == "check_hallucinations" and isinstance(data, list):
        for finding in data:
            if isinstance(finding, dict) and finding.get("rule") == "unchecked":
                match = _CH_SERVICE.search(str(finding.get("message", "")))
                counts[f"{match.group(1)}: {match.group(2)}" if match else "other"] += 1
    elif tool == "citevet" and isinstance(data, dict):
        sources = (data.get("stats") or {}).get("sources") or {}
        for name, stats in sources.items():
            for field in ("requests", "cache_hits", "errors"):
                if stats.get(field):
                    counts[f"{name}: {field.replace('_', ' ')}"] += int(stats[field])
    return {name: count for name, count in sorted(counts.items()) if count}


def unavailable_sources(tool: str, text: str | None) -> list[str]:
    """For CiteVet: each source that became unavailable during the run, with the reason."""
    if tool != "citevet" or not text:
        return []
    try:
        data = json.loads(text)
    except ValueError:
        return []
    sources = (data.get("stats") or {}).get("sources") or {} if isinstance(data, dict) else {}
    return [
        f"{name}: {stats['unavailable']}"
        for name, stats in sources.items()
        if isinstance(stats, dict) and stats.get("unavailable")
    ]


# --- results and metadata -------------------------------------------------------------------------


class CompareLine(BaseModel):
    """One entry's outcome under one tool."""

    model_config = ConfigDict(extra="forbid")

    id: str
    dataset: str
    label: Label
    fault: str | None = None
    tool: str
    key: str
    outcome: Outcome
    signals: list[str] = Field(default_factory=list)
    context: list[str] = Field(default_factory=list)


class ToolRun(BaseModel):
    """One run of one tool on one dataset (its files one after the other)."""

    model_config = ConfigDict(extra="forbid")

    tool: str
    dataset: str
    started: datetime
    finished: datetime
    seconds: float
    """Wall-clock time of the process, start-up included."""
    entries: int
    exit_code: int | None = None
    """Of the first (or only) file."""
    exit_codes: list[int | None] = Field(default_factory=list)
    """Of every file, when the dataset has more than one."""
    cache: Literal["kept", "emptied"] = "kept"
    """Whether the tool's cache was emptied before the run."""
    timed_out: bool = False
    error: str | None = None
    command: list[str] = Field(default_factory=list)
    """Paths shown relative to the repository."""
    outcomes: dict[str, int] = Field(default_factory=dict)
    requests: dict[str, int] = Field(default_factory=dict)
    """See :func:`request_counts`."""
    unavailable: list[str] = Field(default_factory=list)


class ToolInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    package: str
    version: str
    installed: str | None = None
    licence: str
    url: str
    install: str
    settings: str
    notes: list[str] = Field(default_factory=list)


class DatasetInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str
    more_files: list[str] = Field(default_factory=list)
    """Further files, when titles repeat (see :func:`assign_parts`)."""
    entries: int
    labels: dict[str, int] = Field(default_factory=dict)
    sha256: str
    part_sha256: list[str] = Field(default_factory=list)
    data: dict[str, str] = Field(default_factory=dict)


class CompareMeta(BaseModel):
    """``compare_meta.json``: what produced the comparison's results."""

    model_config = ConfigDict(extra="forbid")

    version: str
    seed: int = SEED
    machine: dict[str, str] = Field(default_factory=dict)
    environment: dict[str, str] = Field(default_factory=dict)
    """What every tool ran with, by variable (values that are not paths)."""
    datasets: dict[str, DatasetInfo] = Field(default_factory=dict)
    tools: dict[str, ToolInfo] = Field(default_factory=dict)
    runs: list[ToolRun] = Field(default_factory=list)
    """Every run in the order they started; the last run of a tool and dataset is the one
    scored."""

    def last_run(self, tool: str, dataset: str) -> ToolRun | None:
        runs = [run for run in self.runs if run.tool == tool and run.dataset == dataset]
        return runs[-1] if runs else None

    def scored_runs(self) -> list[ToolRun]:
        """The runs whose outcomes are scored (the last of each tool and dataset), in the order
        they started."""
        return [run for run in self.runs if self.last_run(run.tool, run.dataset) is run]

    def replaced_runs(self) -> list[ToolRun]:
        """The runs a later run of the same tool on the same dataset replaced."""
        return [run for run in self.runs if self.last_run(run.tool, run.dataset) is not run]


def meta_path(version: str, root: Path = RESULTS) -> Path:
    return root / version / META_NAME


def read_meta(version: str, root: Path = RESULTS) -> CompareMeta | None:
    """``compare_meta.json`` of ``version``, or ``None`` when there is none yet."""
    path = meta_path(version, root)
    if not path.is_file():
        return None
    try:
        return CompareMeta.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise BenchError(f"{_shown(path)} cannot be read: {exc}") from exc


def write_meta(meta: CompareMeta) -> None:
    write_atomic(meta_path(meta.version), meta.model_dump_json(indent=2) + "\n")


def results_path(version: str, tool: str) -> Path:
    return RESULTS / version / f"{RESULT_PREFIX}{tool}.jsonl"


def read_compare_lines(path: Path) -> list[CompareLine]:
    """The lines of one ``compare_<tool>.jsonl`` file."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        return [CompareLine.model_validate_json(line) for line in handle if line.strip()]


def write_compare_lines(
    version: str, tool: str, dataset: str, lines: Sequence[CompareLine]
) -> None:
    """Replace ``dataset``'s lines in the tool's results file, keeping the other datasets."""
    path = results_path(version, tool)
    kept = [line for line in read_compare_lines(path) if line.dataset != dataset]
    order = {name: index for index, name in enumerate(DATASETS)}
    every = sorted(
        [*kept, *lines], key=lambda line: (order.get(line.dataset, len(order)), line.key)
    )
    write_atomic(path, "".join(line.model_dump_json() + "\n" for line in every))


def compare_lines(
    tool: str, dataset: str, entries: Sequence[Entry], mapped: Mapping[str, Mapped]
) -> list[CompareLine]:
    """The result lines of one run, from its outcomes by key."""
    items = {item.id: item for item in load_dataset(dataset).items}
    lines: list[CompareLine] = []
    for entry in entries:
        item = items.get(entry.id)
        if item is None:
            raise BenchError(f"{dataset}: item {entry.id} is gone from the dataset")
        result = mapped[entry.key]
        lines.append(
            CompareLine(
                id=item.id,
                dataset=dataset,
                label=item.label,
                fault=item.fault,
                tool=tool,
                key=entry.key,
                outcome=result.outcome,
                signals=list(result.signals),
                context=list(result.context),
            )
        )
    return lines


def machine() -> dict[str, str]:
    """The system the runs used (no host or user names)."""
    info = {
        "system": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    if platform.system() == "Darwin":
        for name, key in (("cpu", "machdep.cpu.brand_string"), ("memory_bytes", "hw.memsize")):
            try:
                value = subprocess.run(  # noqa: S603
                    ["/usr/sbin/sysctl", "-n", key],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=10,
                ).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                continue
            if value:
                info[name] = value
    return info


def shared_environment() -> dict[str, str]:
    """The variables every tool gets, for the record; ``HOME`` is each tool's own folder."""
    return {
        "PATH": BASE_PATH,
        "HOME": "bench/.cache/tools/<tool>/home",
        "LANG": "en_US.UTF-8",
        "LC_ALL": "en_US.UTF-8",
        "NO_COLOR": "1",
        "CITEVET_USER_AGENT (CiteVet only)": USER_AGENT,
        "PYTHON_KEYRING_BACKEND (check-hallucinations only)": "keyring.backends.null.Keyring",
    }


def _shown(path: Path | str) -> str:
    """``path`` relative to the repository when it is inside it (no user names in records).

    The path is tried as written before symbolic links are followed, so a cache folder that links
    elsewhere is still shown where the repository has it.
    """
    candidate = Path(path)
    if candidate == Path(sys.executable):
        return "python"
    for form in (candidate.absolute(), candidate.resolve()):
        try:
            return form.relative_to(REPO).as_posix()
        except ValueError:
            continue
    return candidate.name if candidate.is_absolute() else str(path)


def shown_command(argv: Sequence[str]) -> list[str]:
    return [_shown(part) if part.startswith("/") else part for part in argv]


# --- running --------------------------------------------------------------------------------------


def output_paths(tool: str, dataset: str, part: int = 1) -> tuple[Path, Path]:
    """Where the report and log of a run on one file of a dataset go."""
    folder = COMPARE_DIR / "out" / tool
    stem = dataset if part == 1 else f"{dataset}.part{part}"
    return folder / f"{stem}.json", folder / f"{stem}.log"


def cache_paths(tool: str) -> list[Path]:
    """What a tool keeps from one run to the next: its home folder and its cache."""
    paths = [tool_home(tool)]
    if tool == "citevet":
        paths.append(citevet_cache())
    elif tool == "hallucinator":
        paths.append(tool_dir(tool) / "cache.sqlite3")
    elif tool == "refchecker":
        paths.append(tool_dir(tool) / "cache")
    return paths


def empty_cache(tool: str) -> None:
    """Delete everything ``tool`` keeps between runs (SQLite journals included)."""
    for path in cache_paths(tool):
        for candidate in (
            path,
            path.with_name(f"{path.name}-wal"),
            path.with_name(f"{path.name}-shm"),
        ):
            if candidate.is_dir() and not candidate.is_symlink():
                shutil.rmtree(candidate)
            elif candidate.exists() or candidate.is_symlink():
                candidate.unlink()
    tool_home(tool).mkdir(parents=True, exist_ok=True)


def _run_file(
    tool: str, argv: Sequence[str], report: Path, log: Path, *, timeout: float
) -> tuple[int | None, bool, str | None]:
    """Run one command; returns its exit status, whether it timed out, and an error."""
    with log.open("w", encoding="utf-8") as log_handle:
        out_handle = report.open("w", encoding="utf-8") if report_to_stdout(tool) else None
        try:
            completed = subprocess.run(  # noqa: S603 - fixed argument lists, no shell
                list(argv),
                cwd=work_dir(tool),
                env=environment(tool),
                stdin=subprocess.DEVNULL,
                stdout=out_handle or log_handle,
                stderr=log_handle if out_handle else subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, True, None
        except OSError as exc:
            return None, False, str(exc)
        finally:
            if out_handle is not None:
                out_handle.close()
    return completed.returncode, False, None


def _read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None


def map_files(
    tool: str,
    dataset: str,
    prepared: PreparedFile,
    exit_codes: Sequence[int | None],
    *,
    timed_out: Sequence[bool] = (),
) -> tuple[dict[str, Mapped], dict[str, int], list[str]]:
    """Every entry's outcome from the stored reports of a run on each file of ``dataset``, with
    the failed lookups and unavailable sources they report."""
    mapped: dict[str, Mapped] = {}
    requests: Counter[str] = Counter()
    unavailable: list[str] = []
    for index, part in enumerate(part_numbers(prepared)):
        entries = [entry for entry in prepared.entries if entry.part == part]
        report, log = output_paths(tool, dataset, part)
        text = _read(report)
        exit_code = exit_codes[index] if index < len(exit_codes) else None
        stopped = timed_out[index] if index < len(timed_out) else False
        mapped.update(map_output(tool, text, entries, exit_code=exit_code, timed_out=stopped))
        requests.update(request_counts(tool, text, _read(log) or ""))
        unavailable += unavailable_sources(tool, text)
    ordered = {entry.key: mapped[entry.key] for entry in prepared.entries}
    return ordered, dict(sorted(requests.items())), unavailable


def run_tool(
    tool: str, dataset: str, *, timeout: float, fresh: bool = False
) -> tuple[ToolRun, dict[str, Mapped]]:
    """Run ``tool`` on each file of ``dataset`` once, one after the other, and read what it said
    about each entry. ``fresh`` empties the tool's cache first."""
    prepared = read_prepared(dataset)
    if fresh:
        empty_cache(tool)
    work_dir(tool).mkdir(parents=True, exist_ok=True)
    tool_home(tool).mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC)
    began = time.perf_counter()
    logger.info("%s on %s: %d entries", TOOLS[tool].label, dataset, len(prepared.entries))
    exit_codes: list[int | None] = []
    timeouts: list[bool] = []
    errors: list[str] = []
    commands: list[list[str]] = []
    for part in part_numbers(prepared):
        report, log = output_paths(tool, dataset, part)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.unlink(missing_ok=True)
        argv = command(tool, bib_path(dataset, part), report)
        commands.append(argv)
        exit_code, timed_out, error = _run_file(tool, argv, report, log, timeout=timeout)
        exit_codes.append(exit_code)
        timeouts.append(timed_out)
        if error:
            errors.append(error)
    seconds = round(time.perf_counter() - began, 3)
    mapped, requests, unavailable = map_files(
        tool, dataset, prepared, exit_codes, timed_out=timeouts
    )
    run = ToolRun(
        tool=tool,
        dataset=dataset,
        started=started,
        finished=datetime.now(UTC),
        seconds=seconds,
        entries=len(prepared.entries),
        exit_code=exit_codes[0],
        exit_codes=exit_codes if len(exit_codes) > 1 else [],
        cache="emptied" if fresh else "kept",
        timed_out=any(timeouts),
        error="; ".join(errors) or None,
        command=shown_command(commands[0]),
        outcomes=dict(sorted(Counter(result.outcome for result in mapped.values()).items())),
        requests=requests,
        unavailable=unavailable,
    )
    logger.info(
        "%s on %s: %.0f s, exit %s, %s",
        TOOLS[tool].label,
        dataset,
        seconds,
        "timeout" if run.timed_out else ", ".join(str(code) for code in exit_codes),
        ", ".join(f"{name} {count}" for name, count in run.outcomes.items()),
    )
    return run, mapped


def rotate[T](values: Sequence[T], steps: int) -> list[T]:
    """``values`` rotated left by ``steps``."""
    if not values:
        return []
    shift = steps % len(values)
    return [*values[shift:], *values[:shift]]


def tool_info(tool: str, meta: CompareMeta | None = None) -> ToolInfo:
    spec = TOOLS[tool]
    notes = meta.tools[tool].notes if meta and tool in meta.tools else []
    return ToolInfo(
        label=spec.label,
        package=spec.package,
        version=spec.version,
        installed=installed_version(tool),
        licence=spec.licence,
        url=spec.url,
        install=spec.install,
        settings=spec.settings,
        notes=notes,
    )


def run_all(
    tools: Sequence[str],
    datasets: Sequence[str],
    *,
    version: str,
    timeout: float,
    again: bool = False,
    fresh: bool = False,
) -> None:
    """Run every tool on every dataset, one run at a time (see the module docstring)."""
    meta = read_meta(version) or CompareMeta(version=version)
    for tool in tools:
        info = tool_info(tool, meta)
        if info.installed != info.version:
            raise BenchError(
                f"{info.label} {info.version} is not installed (found {info.installed}); "
                "run python -m bench.compare_tools install"
            )
        meta.tools[tool] = info
    for dataset in datasets:
        read_prepared(dataset)
    meta.machine = machine()
    meta.environment = shared_environment()
    write_meta(meta)
    for step, dataset in enumerate(datasets):
        prepared = read_prepared(dataset)
        for tool in rotate(tools, step):
            if not again and meta.last_run(tool, dataset) is not None:
                logger.info("%s on %s: already run; skipped", TOOLS[tool].label, dataset)
                continue
            run, mapped = run_tool(tool, dataset, timeout=timeout, fresh=fresh)
            write_compare_lines(
                version, tool, dataset, compare_lines(tool, dataset, prepared.entries, mapped)
            )
            meta = read_meta(version) or meta
            meta.runs.append(run)
            write_meta(meta)


def rescore(version: str) -> None:
    """Map every scored run's stored reports again and rewrite the results files."""
    meta = read_meta(version)
    if meta is None:
        raise BenchError(f"no {META_NAME} for version {version}")
    for tool in TOOLS:
        for dataset in DATASETS:
            run = meta.last_run(tool, dataset)
            if run is None:
                continue
            prepared = read_prepared(dataset)
            codes = run.exit_codes or [run.exit_code]
            mapped, run.requests, run.unavailable = map_files(
                tool, dataset, prepared, codes, timed_out=[run.timed_out] * len(codes)
            )
            run.outcomes = dict(
                sorted(Counter(result.outcome for result in mapped.values()).items())
            )
            write_compare_lines(
                version, tool, dataset, compare_lines(tool, dataset, prepared.entries, mapped)
            )
            logger.info("%s on %s: %s", TOOLS[tool].label, dataset, run.outcomes)
    write_meta(meta)


def add_note(version: str, tool: str, text: str) -> None:
    meta = read_meta(version) or CompareMeta(version=version)
    info = meta.tools.get(tool) or tool_info(tool)
    info.notes.append(text.strip())
    meta.tools[tool] = info
    write_meta(meta)


# --- command line ---------------------------------------------------------------------------------


def _tool_name(value: str) -> str:
    name = value.replace("-", "_")
    if name not in TOOLS:
        raise argparse.ArgumentTypeError(f"unknown tool {value!r}; choose from {', '.join(TOOLS)}")
    return name


def _dataset_name(value: str) -> str:
    if value not in SUBSET:
        raise argparse.ArgumentTypeError(
            f"unknown dataset {value!r}; choose from {', '.join(SUBSET)}"
        )
    return value


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m bench.compare_tools",
        description="Run CiteVet and three other reference checkers on the same BibTeX files.",
    )
    parser.add_argument(
        "--version-tag", type=version_tag, default=__version__, help="results folder name"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    install_cmd = commands.add_parser("install", help="install the tools at their pinned versions")
    install_cmd.add_argument("tools", nargs="*", type=_tool_name, default=list(TOOL_ORDER))
    prepare_cmd = commands.add_parser("prepare", help="write the .bib files of the subsets")
    prepare_cmd.add_argument("--dataset", action="append", type=_dataset_name, dest="datasets")
    run_cmd = commands.add_parser("run", help="run the tools on the prepared files")
    run_cmd.add_argument("tools", nargs="*", type=_tool_name, default=list(TOOL_ORDER))
    run_cmd.add_argument("--dataset", action="append", type=_dataset_name, dest="datasets")
    run_cmd.add_argument("--again", action="store_true", help="run pairs already run again")
    run_cmd.add_argument(
        "--fresh", action="store_true", help="empty each tool's cache before each of its runs"
    )
    run_cmd.add_argument(
        "--timeout-minutes",
        type=float,
        default=RUN_TIMEOUT_MINUTES,
        help=f"stop a run after this long (default {RUN_TIMEOUT_MINUTES})",
    )
    commands.add_parser("rescore", help="map the stored outputs again")
    note_cmd = commands.add_parser("note", help="record an observation about a tool")
    note_cmd.add_argument("tool", type=_tool_name)
    note_cmd.add_argument("text")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()
    version: str = args.version_tag
    try:
        if args.command == "install":
            install(args.tools)
        elif args.command == "prepare":
            prepare(args.datasets or DATASETS, version=version)
        elif args.command == "run":
            run_all(
                args.tools,
                args.datasets or DATASETS,
                version=version,
                timeout=args.timeout_minutes * 60,
                again=args.again,
                fresh=args.fresh,
            )
        elif args.command == "rescore":
            rescore(version)
        else:
            add_note(version, args.tool, args.text)
    except BenchError as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
