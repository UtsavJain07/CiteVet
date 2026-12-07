"""The head-to-head tables: CiteVet and three other reference checkers on the same entries.

Usage::

    uv run python -m bench.compare_tables [--version V]

Reads ``bench/results/<V>/compare_<tool>.jsonl`` and ``compare_meta.json`` (written by
``python -m bench.compare_tools``) and ``bench/data/adjudications.csv``, then writes
``compare.md`` beside them and prints it. Nothing is fetched.

Definitions, per tool, for each dataset and for the four datasets pooled, with problems as the
positive class (see ``bench/compare_tools.py`` for how each tool's output becomes an outcome):

- checked entries: those ``flagged`` or ``not_flagged``. Unchecked entries are counted on their
  own (unchecked share: unchecked entries / entries) and left out of every rate below, so that
  an entry a tool could not check counts neither as a pass nor as a flag;
- recall: flagged problems / checked problems;
- false alarms: flagged real references / checked real references;
- precision and F1 over the pooled checked entries, with the benchmark's labels: the same
  labels for every tool;
- adjudicated, in a table of its own: real items judged ``citation_error`` in the adjudication
  sheet count as problems and those judged ``unclear`` are left out. The sheet was filled in for
  the references CiteVet flagged, so another tool's flag on a real reference without a decision
  stays a false alarm; those flags are reported as "pending". These figures favour CiteVet and
  are never the headline;
- seconds per entry: the wall-clock time of the tool's process over the entries of its file.

Rates come with 95% Wilson score intervals.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from bench.adjudicate import ADJUDICATIONS, CITATION_ERROR, UNCLEAR, read_decisions
from bench.common import RESULTS
from bench.compare_tools import (
    FAILED_PREFIX,
    FLAGGED,
    META_NAME,
    RESULT_PREFIX,
    TOOLS,
    UNCHECKED,
    CompareLine,
    CompareMeta,
    Outcome,
    ToolRun,
    read_compare_lines,
    read_meta,
)
from bench.metrics import (
    DASH,
    Confusion,
    Rate,
    confusion,
    format_count,
    format_number,
    format_rate,
    markdown_table,
    ordered_datasets,
    percent,
)
from bench.run import BenchError, setup_logging, version_tag, write_atomic
from citevet import __version__

__all__ = [
    "ALL",
    "DISPLAY_ORDER",
    "CompareMetrics",
    "GroupScores",
    "Judged",
    "Scores",
    "adjudicated_table",
    "compute",
    "failed_sources",
    "failures_table",
    "fault_table",
    "group_scores",
    "judge",
    "load_lines",
    "main",
    "readme_table",
    "reasons_table",
    "render_markdown",
    "scores",
    "signal_counts",
]

logger = logging.getLogger(__name__)

COMPARE_MD = "compare.md"
ALL = "all"
"""The name of the pooled group."""
WITHOUT_OWN = "without_own"
"""The pooled group without the datasets one of the tools was built and tested against."""
TOOL_CORPORA: dict[str, str] = {"check_hallucinations": "check_hallucinations"}
"""Datasets that one of the compared tools was built and tested against, and that tool."""
DATASET_ORIGINS: dict[str, str] = {
    "real": "CiteVet's benchmark: real references from the bibliographies of arXiv papers, "
    "test split, frozen by hash before any tuning",
    "seeded": "CiteVet's benchmark: real references with one field altered, invented or spliced "
    "with another, test split, frozen by hash before any tuning",
    "iclr2026": "a third party's collection: hallucinated citations from ICLR 2026 desk "
    "rejections (the ICLR 2026 set of the CiteTracer dataset)",
    "check_hallucinations": "check-hallucinations' own regression corpus (its `scripts/corpus/`), "
    "which that tool is tested against; its code handles several of these entries specially",
}
DISPLAY_ORDER: tuple[str, ...] = ("citevet", "refchecker", "hallucinator", "check_hallucinations")
"""How tools are listed in tables; tools not named here follow in alphabetical order."""


# --- scoring ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Judged:
    """One entry's outcome, with its label after the adjudication decisions."""

    id: str
    is_problem: bool
    outcome: Outcome
    fault: str | None = None


class Scores(BaseModel):
    """Counts and rates of one group of entries (see the module docstring)."""

    model_config = ConfigDict(extra="forbid")

    entries: int
    flagged: int
    not_flagged: int
    unchecked: int
    problems: int
    """Problem entries, unchecked ones included."""
    real: int
    """Real entries, unchecked ones included."""
    recall: Rate | None = None
    false_alarms: Rate | None = None
    unchecked_share: Rate
    confusion: Confusion | None = None
    """On the checked entries, when they include both labels."""
    flagged_of_all_problems: Rate | None = None
    """Flagged problems / every problem, unchecked ones counted as missed."""


class GroupScores(BaseModel):
    """One tool on one dataset, or on all of them (``dataset == "all"``)."""

    model_config = ConfigDict(extra="forbid")

    tool: str
    dataset: str
    raw: Scores
    adjudicated: Scores
    citation_errors: int = 0
    """Real entries counted as problems after adjudication."""
    unclear: int = 0
    """Real entries left out after adjudication."""
    pending: int = 0
    """Real entries this tool flagged that have no adjudication decision."""
    by_fault: dict[str, Rate] = Field(default_factory=dict)
    """Recall per fault on the checked problems (raw labels)."""
    unchecked_by_fault: dict[str, int] = Field(default_factory=dict)
    seconds: float | None = None
    """Wall-clock seconds of the runs that produced the outcomes."""
    seconds_per_entry: float | None = None
    flagged_with_failures: int = 0
    """Flagged entries for which the tool reports at least one failed lookup."""
    failures_behind_flags: dict[str, int] = Field(default_factory=dict)
    """Flagged entries by source whose lookup failed, most frequent first."""
    unchecked_signals: dict[str, int] = Field(default_factory=dict)
    """Unchecked entries by signal (failed lookups aside), most frequent first."""
    real_flag_signals: dict[str, int] = Field(default_factory=dict)
    """Flagged real entries by signal (failed lookups aside), most frequent first."""


class CompareMetrics(BaseModel):
    """Every group's scores."""

    model_config = ConfigDict(extra="forbid")

    version: str
    tools: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    adjudications: dict[str, int] = Field(default_factory=dict)
    groups: dict[str, dict[str, GroupScores]] = Field(default_factory=dict)
    """By tool, then dataset (``all`` for the pooled entries)."""


def judge(
    lines: Iterable[CompareLine], decisions: Mapping[str, str] | None = None
) -> tuple[list[Judged], int, int]:
    """The entries with their labels after ``decisions`` (none: the raw labels), and how many
    real entries became problems and how many were left out."""
    decisions = decisions or {}
    judged: list[Judged] = []
    became_problems = left_out = 0
    for line in lines:
        is_problem = line.label == "problem"
        if not is_problem and decisions:
            decision = decisions.get(line.id)
            if decision == UNCLEAR:
                left_out += 1
                continue
            if decision == CITATION_ERROR:
                became_problems += 1
                is_problem = True
        judged.append(Judged(line.id, is_problem, line.outcome, line.fault))
    return judged, became_problems, left_out


def scores(entries: Sequence[Judged]) -> Scores:
    """Counts and rates of ``entries``, unchecked ones left out of the rates."""
    outcomes = Counter(entry.outcome for entry in entries)
    checked = [entry for entry in entries if entry.outcome != UNCHECKED]
    problems = [entry for entry in entries if entry.is_problem]
    real = [entry for entry in entries if not entry.is_problem]
    checked_problems = [entry for entry in checked if entry.is_problem]
    checked_real = [entry for entry in checked if not entry.is_problem]
    flagged_problems = sum(1 for entry in problems if entry.outcome == FLAGGED)
    flagged_real = sum(1 for entry in real if entry.outcome == FLAGGED)
    mixed = bool(checked_problems) and bool(checked_real)
    return Scores(
        entries=len(entries),
        flagged=outcomes[FLAGGED],
        not_flagged=len(checked) - outcomes[FLAGGED],
        unchecked=outcomes[UNCHECKED],
        problems=len(problems),
        real=len(real),
        recall=Rate.of(flagged_problems, len(checked_problems)) if problems else None,
        false_alarms=Rate.of(flagged_real, len(checked_real)) if real else None,
        unchecked_share=Rate.of(outcomes[UNCHECKED], len(entries)),
        confusion=(
            confusion((entry.is_problem, entry.outcome == FLAGGED) for entry in checked)
            if mixed
            else None
        ),
        flagged_of_all_problems=Rate.of(flagged_problems, len(problems)) if problems else None,
    )


def group_scores(
    tool: str,
    dataset: str,
    lines: Sequence[CompareLine],
    decisions: Mapping[str, str],
    *,
    seconds: float | None = None,
) -> GroupScores:
    """The raw and adjudicated scores of one tool on ``lines``."""
    raw, _, _ = judge(lines)
    adjudicated, citation_errors, unclear = judge(lines, decisions)
    pending = sum(
        1
        for line in lines
        if line.label == "real" and line.outcome == FLAGGED and line.id not in decisions
    )
    faults: dict[str, list[Judged]] = defaultdict(list)
    for entry in raw:
        if entry.is_problem and entry.fault:
            faults[entry.fault].append(entry)
    by_fault = {
        fault: Rate.of(
            sum(1 for entry in members if entry.outcome == FLAGGED),
            sum(1 for entry in members if entry.outcome != UNCHECKED),
        )
        for fault, members in sorted(faults.items())
    }
    unchecked_by_fault = {
        fault: sum(1 for entry in members if entry.outcome == UNCHECKED)
        for fault, members in sorted(faults.items())
    }
    behind: Counter[str] = Counter()
    with_failures = 0
    for line in lines:
        failed = failed_sources(line)
        if line.outcome == FLAGGED and failed:
            with_failures += 1
            behind.update(failed)
    return GroupScores(
        tool=tool,
        dataset=dataset,
        raw=scores(raw),
        adjudicated=scores(adjudicated),
        citation_errors=citation_errors,
        unclear=unclear,
        pending=pending,
        by_fault=by_fault,
        unchecked_by_fault=unchecked_by_fault,
        seconds=round(seconds, 3) if seconds is not None else None,
        seconds_per_entry=round(seconds / len(lines), 3) if seconds is not None and lines else None,
        flagged_with_failures=with_failures,
        failures_behind_flags=dict(behind.most_common()),
        unchecked_signals=signal_counts(line for line in lines if line.outcome == UNCHECKED),
        real_flag_signals=signal_counts(
            line for line in lines if line.outcome == FLAGGED and line.label == "real"
        ),
    )


def signal_counts(lines: Iterable[CompareLine]) -> dict[str, int]:
    """Entries by signal, each signal counted once per entry, failed lookups left out."""
    counts: Counter[str] = Counter()
    for line in lines:
        counts.update({signal for signal in line.signals if not signal.startswith(FAILED_PREFIX)})
    return dict(counts.most_common())


def failed_sources(line: CompareLine) -> list[str]:
    """The sources whose lookup failed for the entry, as the tool reported them."""
    return list(
        dict.fromkeys(
            signal.removeprefix(FAILED_PREFIX)
            for signal in line.signals
            if signal.startswith(FAILED_PREFIX)
        )
    )


def ordered_tools(names: Iterable[str]) -> list[str]:
    known = {name: index for index, name in enumerate(DISPLAY_ORDER)}
    return sorted(set(names), key=lambda name: (known.get(name, len(known)), name))


def run_seconds(meta: CompareMeta | None, tool: str, dataset: str) -> float | None:
    """The wall-clock time of the run that produced a tool's outcomes on a dataset."""
    run = meta.last_run(tool, dataset) if meta else None
    return run.seconds if run else None


def _sum_seconds(values: Iterable[float | None]) -> float | None:
    total = 0.0
    for value in values:
        if value is None:
            return None
        total += value
    return total


def check_coverage(lines: Iterable[CompareLine]) -> None:
    """Refuse results in which the tools did not all check the same entries."""
    covered: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for line in lines:
        covered[line.tool].add((line.dataset, line.id))
    every = set().union(*covered.values()) if covered else set()
    short = {tool: len(every - entries) for tool, entries in covered.items() if entries != every}
    if short:
        missing = ", ".join(f"{_label(tool)} lacks {n}" for tool, n in sorted(short.items()))
        raise BenchError(f"the tools' results do not cover the same entries: {missing}")


def group_name(group: str) -> str:
    """How a group of entries is named in the tables."""
    if group == ALL:
        return "all four"
    if group == WITHOUT_OWN:
        return "all but " + ", ".join(sorted(TOOL_CORPORA))
    return group


def compute(
    lines: Sequence[CompareLine],
    *,
    version: str,
    decisions: Mapping[str, str] | None = None,
    meta: CompareMeta | None = None,
) -> CompareMetrics:
    """Every tool's scores on each dataset and on all datasets pooled."""
    decisions = decisions or {}
    by_tool: dict[str, list[CompareLine]] = defaultdict(list)
    for line in lines:
        by_tool[line.tool].append(line)
    tools = ordered_tools(by_tool)
    datasets = ordered_datasets({line.dataset for line in lines})
    groups: dict[str, dict[str, GroupScores]] = {}
    for tool in tools:
        own = by_tool[tool]
        groups[tool] = {}
        total: float | None = 0.0
        for dataset in datasets:
            members = [line for line in own if line.dataset == dataset]
            if not members:
                continue
            seconds = run_seconds(meta, tool, dataset)
            total = None if total is None or seconds is None else total + seconds
            groups[tool][dataset] = group_scores(tool, dataset, members, decisions, seconds=seconds)
        groups[tool][ALL] = group_scores(tool, ALL, own, decisions, seconds=total)
        kept = [line for line in own if line.dataset not in TOOL_CORPORA]
        if kept and len(kept) < len(own):
            seconds = _sum_seconds(
                run_seconds(meta, tool, dataset)
                for dataset in datasets
                if dataset not in TOOL_CORPORA
            )
            groups[tool][WITHOUT_OWN] = group_scores(
                tool, WITHOUT_OWN, kept, decisions, seconds=seconds
            )
    used = {line.id for line in lines}
    return CompareMetrics(
        version=version,
        tools=tools,
        datasets=datasets,
        adjudications=dict(
            sorted(Counter(value for key, value in decisions.items() if key in used).items())
        ),
        groups=groups,
    )


# --- Markdown -------------------------------------------------------------------------------------


def _label(tool: str) -> str:
    spec = TOOLS.get(tool)
    return spec.label if spec else tool


def _version(tool: str, meta: CompareMeta | None) -> str:
    info = meta.tools.get(tool) if meta else None
    if info is not None:
        return info.installed or info.version
    spec = TOOLS.get(tool)
    return spec.version if spec else DASH


def _unchecked(scores_: Scores) -> str:
    return f"{percent(scores_.unchecked_share.rate)} ({scores_.unchecked}/{scores_.entries})"


def _f1(scores_: Scores) -> str:
    return format_number(scores_.confusion.f1) if scores_.confusion else DASH


def _precision(scores_: Scores) -> str:
    return format_rate(scores_.confusion.precision) if scores_.confusion else DASH


def readme_table(
    metrics: CompareMetrics, meta: CompareMeta | None = None, group_name_: str = ALL
) -> str:
    """One row per tool over the pooled entries (or another group), for the README."""
    header = (
        "Tool",
        "Version",
        "Recall (95% CI)",
        "False alarms (95% CI)",
        "Precision",
        "F1",
        "Unchecked",
        "Seconds per entry",
    )
    rows: list[list[str]] = []
    for tool in metrics.tools:
        group = metrics.groups[tool].get(group_name_)
        if group is None:
            continue
        rows.append(
            [
                _label(tool),
                _version(tool, meta),
                format_rate(group.raw.recall),
                format_rate(group.raw.false_alarms),
                _precision(group.raw),
                _f1(group.raw),
                _unchecked(group.raw),
                format_number(group.seconds_per_entry, 1),
            ]
        )
    return markdown_table(header, rows, text_columns=2) if rows else ""


def adjudicated_table(metrics: CompareMetrics) -> str:
    """One row per tool over the pooled entries, with the adjudication sheet's decisions."""
    header = (
        "Tool",
        "Real references judged citation errors",
        "Left out (unclear)",
        "False alarms, adjudicated (95% CI)",
        "Flags on real references without a decision",
        "Precision, adjudicated",
        "F1, adjudicated",
    )
    rows: list[list[str]] = []
    for tool in metrics.tools:
        group = metrics.groups[tool].get(ALL)
        if group is None:
            continue
        rows.append(
            [
                _label(tool),
                str(group.citation_errors),
                str(group.unclear),
                format_rate(group.adjudicated.false_alarms),
                str(group.pending),
                _precision(group.adjudicated),
                _f1(group.adjudicated),
            ]
        )
    return markdown_table(header, rows, text_columns=1) if rows else ""


ADJUDICATED_NOTE = (
    "The benchmark's adjudication sheet (`bench/data/adjudications.csv`) records, for real "
    "references that CiteVet flagged in earlier runs, whether the reference really holds a "
    "citation error. Applying it turns those references into problems (or leaves them out when "
    "unclear). Nobody reviewed the other tools' flags on real references, so they stay false "
    "alarms here: these figures favour CiteVet, and the table above, with the same labels for "
    "every tool, is the one to compare."
)


def dataset_table(metrics: CompareMetrics) -> str:
    """Every tool on every dataset: outcomes, recall, false alarms and time."""
    header = (
        "Dataset",
        "Tool",
        "Entries",
        "Flagged",
        "Not flagged",
        "Unchecked",
        "Recall (95% CI)",
        "Flagged of all problems",
        "False alarms (95% CI)",
        "Seconds per entry",
    )
    rows: list[list[str]] = []
    for dataset in [*metrics.datasets, ALL, WITHOUT_OWN]:
        for tool in metrics.tools:
            group = metrics.groups[tool].get(dataset)
            if group is None:
                continue
            raw = group.raw
            rows.append(
                [
                    group_name(dataset),
                    _label(tool),
                    str(raw.entries),
                    str(raw.flagged),
                    str(raw.not_flagged),
                    str(raw.unchecked),
                    format_rate(raw.recall),
                    format_count(raw.flagged_of_all_problems),
                    format_rate(raw.false_alarms),
                    format_number(group.seconds_per_entry, 1),
                ]
            )
    return markdown_table(header, rows, text_columns=2) if rows else ""


def fault_table(metrics: CompareMetrics) -> str:
    """Recall of each tool per fault type (seeded faults and the external datasets' own
    categories): flagged / checked, with the unchecked count."""
    faults: dict[tuple[str, str], int] = {}
    for tool in metrics.tools:
        for dataset in metrics.datasets:
            group = metrics.groups[tool].get(dataset)
            if group is None:
                continue
            for fault, rate in group.by_fault.items():
                total = rate.n + group.unchecked_by_fault.get(fault, 0)
                faults[(dataset, fault)] = max(faults.get((dataset, fault), 0), total)
    if not faults:
        return ""
    header = ("Dataset", "Fault", "n", *(_label(tool) for tool in metrics.tools))
    rows: list[list[str]] = []
    for (dataset, fault), total in sorted(
        faults.items(), key=lambda pair: (metrics.datasets.index(pair[0][0]), pair[0][1])
    ):
        cells = [dataset, fault, str(total)]
        for tool in metrics.tools:
            group = metrics.groups[tool].get(dataset)
            caught = group.by_fault.get(fault) if group else None
            if group is None or caught is None:
                cells.append(DASH)
                continue
            unchecked = group.unchecked_by_fault.get(fault, 0)
            cell = f"{caught.k}/{caught.n}"
            cells.append(f"{cell} ({unchecked} unchecked)" if unchecked else cell)
        rows.append(cells)
    return markdown_table(header, rows, text_columns=2)


def failures_table(metrics: CompareMetrics, *, top: int = 4) -> str:
    """Per tool, over the pooled entries: flags that came with failed lookups, and which."""
    header = ("Tool", "Failed lookups behind flags", "Flagged", "Flagged with a failed lookup")
    rows: list[list[str]] = []
    for tool in metrics.tools:
        group = metrics.groups[tool].get(ALL)
        if group is None:
            continue
        sources = ", ".join(
            f"{name} {count}" for name, count in list(group.failures_behind_flags.items())[:top]
        )
        rows.append(
            [
                _label(tool),
                sources or DASH,
                str(group.raw.flagged),
                str(group.flagged_with_failures),
            ]
        )
    return markdown_table(header, rows, text_columns=2) if rows else ""


def reasons_table(metrics: CompareMetrics, *, top: int = 4) -> str:
    """Per tool, over the pooled entries: what made entries unchecked, and what the flags on
    real references said (the output signals recorded in the result lines)."""
    header = ("Tool", "Unchecked entries: signals", "Flags on real references: signals")
    rows: list[list[str]] = []
    for tool in metrics.tools:
        group = metrics.groups[tool].get(ALL)
        if group is None:
            continue
        rows.append(
            [
                _label(tool),
                _top(group.unchecked_signals, group.raw.unchecked, top),
                _top(group.real_flag_signals, _flagged_real(group), top),
            ]
        )
    return markdown_table(header, rows, text_columns=3) if rows else ""


def _flagged_real(group: GroupScores) -> int:
    alarms = group.raw.false_alarms
    return alarms.k if alarms else 0


def _top(counts: Mapping[str, int], total: int, top: int) -> str:
    if not total:
        return DASH
    shown = ", ".join(f"`{name}` {count}" for name, count in list(counts.items())[:top])
    return f"{total}: {shown}" if shown else str(total)


REASONS_NOTE = (
    "The signals are the parts of each tool's output that decided the outcome (see "
    "`bench/compare_tools.py`): CiteVet's verdicts and major issues, RefChecker's issue types "
    "(`error:author:count-mismatch`: the cited author list is shorter or longer than the "
    "record's), Hallucinator's statuses, check-hallucinations' rules. An entry can carry several."
)


FAILURES_NOTE = (
    "Each tool keeps its own verdict when some of its lookups fail. Hallucinator and RefChecker "
    "report a reference as not found when the sources that answered had no match, whatever "
    "failed; CiteVet reports a reference without a match as `incomplete` when a source it needed "
    "could not be reached, and check-hallucinations reports `unchecked` when Semantic Scholar "
    "fails: both count as unchecked here. The table shows how many flags came with a failed "
    "lookup, by source, so the effect of the throttling during the runs on each tool's flags "
    "can be judged."
)


def _when(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M UTC")


def runs_table(meta: CompareMeta) -> str:
    """The scored runs in the order they started."""
    header = (
        "Started",
        "Tool",
        "Dataset",
        "Cache",
        "Exit status",
        "Outcomes",
        "Entries",
        "Wall time",
    )
    rows = [
        [
            _when(run.started),
            _label(run.tool),
            run.dataset,
            run.cache,
            _exit_status(run),
            ", ".join(f"{name.replace('_', ' ')} {count}" for name, count in run.outcomes.items()),
            str(run.entries),
            _duration(run.seconds),
        ]
        for run in meta.scored_runs()
    ]
    return markdown_table(header, rows, text_columns=6) if rows else ""


def _exit_status(run: ToolRun) -> str:
    """``0``, ``1, 0`` (one per file), ``timed out`` or the error."""
    if run.timed_out:
        return "timed out"
    if run.error:
        return run.error
    codes = run.exit_codes if len(run.exit_codes) > 1 else [run.exit_code]
    return ", ".join(DASH if code is None else str(code) for code in codes)


def _duration(seconds: float) -> str:
    """``42 s``, ``7 min 05 s`` or ``2 h 03 min``."""
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    return f"{minutes} min {rest:02d} s" if minutes else f"{rest} s"


def tools_table(meta: CompareMeta, tools: Sequence[str]) -> str:
    header = ("Tool", "Version", "Licence", "Installed as", "Settings")
    rows = [
        [info.label, info.installed or info.version, info.licence, info.install, info.settings]
        for tool in tools
        if (info := meta.tools.get(tool)) is not None
    ]
    return markdown_table(header, rows, text_columns=5) if rows else ""


def commands_list(meta: CompareMeta, tools: Sequence[str]) -> list[str]:
    """The command of each tool's first scored run, with the dataset's file names generalised."""
    lines: list[str] = []
    for tool in tools:
        run = next((run for run in meta.scored_runs() if run.tool == tool), None)
        if run is None:
            continue
        name = re.compile(rf"(^|/){re.escape(run.dataset)}(?=(?:\.part\d+)?\.(?:bib|json|log)$)")
        shown = " ".join(name.sub(r"\1<dataset>", part) for part in run.command)
        lines.append(f"- {_label(tool)}: `{shown}`")
    return lines


def requests_list(meta: CompareMeta, tools: Sequence[str], *, top: int = 6) -> list[str]:
    """What each tool's runs report about failed or refused lookups (most frequent first)."""
    lines: list[str] = []
    for tool in tools:
        totals: Counter[str] = Counter()
        unavailable: list[str] = []
        for run in meta.runs:
            if run.tool != tool or meta.last_run(tool, run.dataset) is not run:
                continue
            totals.update(run.requests)
            for reason in run.unavailable:
                said = f"{run.dataset}: {reason}"
                if said not in unavailable:
                    unavailable.append(said)
        if not totals and not unavailable:
            continue
        common = ", ".join(f"{name} {count}" for name, count in totals.most_common(top))
        text = f"- {_label(tool)}: {common or 'nothing reported'}"
        if unavailable:
            text += f"; unavailable during the run: {'; '.join(unavailable)}"
        lines.append(text + ".")
    return lines


def notes_list(meta: CompareMeta, tools: Sequence[str]) -> list[str]:
    return [
        f"- {info.label}: {note}"
        for tool in tools
        if (info := meta.tools.get(tool)) is not None
        for note in info.notes
    ]


DEFINITIONS_NOTE = (
    "Flagged: the tool reports the reference as wrong or not found (the mapping of each tool's "
    "output is documented in `bench/compare_tools.py`). Recall is the share of checked problem "
    "entries flagged, false alarms the share of checked real entries flagged; unchecked entries "
    "(lookups failed, entry skipped) are counted apart and left out of both. Precision and F1 "
    "are over the checked entries. Every figure uses the benchmark's labels, the same for every "
    "tool, so a genuine error in a real reference counts as a false alarm for any tool that "
    "flags it. Parentheses hold 95% Wilson intervals. Seconds per entry: wall-clock time of the "
    "tool's process divided by the entries of its file."
)


def _possessive(name: str) -> str:
    return f"{name}'" if name.endswith("s") else f"{name}'s"


WITHOUT_NOTE = (
    "The same figures without the datasets one of the tools is tested against: "
    + "; ".join(
        f"`{dataset}` is {_possessive(_label(tool))} own regression corpus"
        for dataset, tool in TOOL_CORPORA.items()
    )
    + ". That tool's code handles several of these entries specially, which the other tools "
    "cannot do, so this table is the fairer one for it."
)


def _replaced_line(meta: CompareMeta) -> str | None:
    replaced = meta.replaced_runs()
    if not replaced:
        return None
    runs = "; ".join(
        f"{_label(run.tool)} on {run.dataset}, {_when(run.started)}" for run in replaced
    )
    return (
        f"Runs replaced by a later run of the same tool on the same dataset, and not scored: "
        f"{runs} (kept in `{META_NAME}`)."
    )


def _dates(meta: CompareMeta) -> str:
    runs = meta.scored_runs()
    if not runs:
        return "not run yet"
    first = min(run.started for run in runs)
    last = max(run.finished for run in runs)
    span = _duration((last - first).total_seconds())
    if first.date() == last.date():
        return f"{first:%Y-%m-%d}, {first:%H:%M} to {last:%H:%M} UTC ({span} in all)"
    return f"{_when(first)} to {_when(last)} ({span} in all)"


def _machine(meta: CompareMeta) -> str:
    info = meta.machine
    parts = [info.get("cpu", ""), info.get("machine", ""), info.get("system", "")]
    memory = info.get("memory_bytes")
    if memory and memory.isdigit():
        parts.append(f"{int(memory) / 2**30:.0f} GB memory")
    if info.get("python"):
        parts.append(f"Python {info['python']} for the benchmark")
    return ", ".join(part for part in parts if part) or DASH


def _order_line(meta: CompareMeta) -> str:
    """How the scored runs were ordered, as the run records show it."""
    runs = meta.scored_runs()
    order: dict[str, list[str]] = {}
    for run in runs:
        order.setdefault(run.dataset, []).append(_label(run.tool))
    listed = "; ".join(f"{name}: {', '.join(tools)}" for name, tools in order.items())
    sequence = [run.dataset for run in runs]
    blocks = [
        name for index, name in enumerate(sequence) if not index or sequence[index - 1] != name
    ]
    text = "- Order: one run at a time (the tools share per-IP rate limits)"
    if len(blocks) == len(set(blocks)):
        text += f"; each dataset's runs one after the other, the tools in this order: {listed}"
    else:
        text += (
            f"; the tools on each dataset in the order they ran: {listed}; some of these runs "
            "were made again after runs on other datasets"
        )
    return text + " (table below)."


def _subset_lines(meta: CompareMeta) -> list[str]:
    lines: list[str] = []
    for name in ordered_datasets(meta.datasets):
        info = meta.datasets[name]
        labels = ", ".join(f"{count} {label}" for label, count in info.labels.items())
        text = f"- `{name}`: {info.entries} entries ({labels}), sha256 `{info.sha256[:12]}`"
        files = 1 + len(info.more_files)
        if files > 1:
            text += (
                f", in {files} files (an entry whose title repeats an earlier one's goes to a "
                "later file, because RefChecker drops entries that repeat a title in one file)"
            )
        origin = DATASET_ORIGINS.get(name)
        lines.append(f"{text}; {origin}." if origin else f"{text}.")
    return lines


def _cache_caveat(metrics: CompareMetrics, meta: CompareMeta) -> str | None:
    hits = requests = 0
    for run in meta.runs:
        if run.tool != "citevet" or meta.last_run("citevet", run.dataset) is not run:
            continue
        for name, count in run.requests.items():
            if name.endswith("cache hits"):
                hits += count
            elif name.endswith("requests"):
                requests += count
    emptied = [run for run in meta.scored_runs() if run.cache == "emptied"]
    text = (
        "Each tool has a cache of its own, kept from one of its runs to the next unless the run "
        "table marks the run `emptied` (the cache was emptied just before it), so a run could "
        "answer from the cache what an earlier run of the same tool had looked up."
    )
    if emptied and len(emptied) == len(meta.scored_runs()):
        text = "Every scored run started with the tool's cache emptied."
    if hits or requests:
        share = hits / (hits + requests) if hits + requests else 0.0
        text += (
            f" CiteVet answered {hits} of its {hits + requests} lookups ({percent(share)}) from "
            "its cache: the same lookup made again, within a file or by an entry of a later "
            "dataset. The other tools do not report their cache hits."
        )
    return text


def _pending_caveat(metrics: CompareMetrics) -> str | None:
    pending = {
        tool: metrics.groups[tool][ALL].pending
        for tool in metrics.tools
        if ALL in metrics.groups[tool] and metrics.groups[tool][ALL].pending
    }
    if not pending:
        return None
    counts = ", ".join(f"{_label(tool)} {count}" for tool, count in pending.items())
    return (
        "The adjudication sheet holds decisions for the real references CiteVet flagged in "
        f"earlier runs. Flags on real references without a decision ({counts}) were not reviewed "
        "and count as false alarms, so the adjudicated rates favour CiteVet: some of the other "
        "tools' pending flags may be genuine citation errors."
    )


UNCHECKED_CAVEAT_SHARE = 0.10
"""A tool leaving at least this share of the entries unchecked gets a caveat of its own."""


def _unchecked_caveat(metrics: CompareMetrics) -> str | None:
    many = [
        (tool, metrics.groups[tool][ALL].raw)
        for tool in metrics.tools
        if ALL in metrics.groups[tool]
        and (share := metrics.groups[tool][ALL].raw.unchecked_share.rate) is not None
        and share >= UNCHECKED_CAVEAT_SHARE
    ]
    if not many:
        return None
    counts = "; ".join(
        f"{_label(tool)} {raw.unchecked} of {raw.entries} ({percent(raw.unchecked_share.rate)}), "
        f"so its rates rest on the other {raw.entries - raw.unchecked}"
        for tool, raw in many
    )
    return (
        f"Many entries left unchecked: {counts}. Those are not a random sample: an entry is "
        "checked only when the lookups it needs succeed, so these rates are less comparable "
        "than the others' (`Flagged of all problems` in the table per dataset counts the "
        "unchecked problem entries as missed)."
    )


def caveats(metrics: CompareMetrics, meta: CompareMeta | None) -> list[str]:
    """What limits the comparison, from the results and the run metadata."""
    items: list[str] = []
    if meta is not None:
        cache = _cache_caveat(metrics, meta)
        if cache:
            items.append(cache)
    unchecked = _unchecked_caveat(metrics)
    if unchecked:
        items.append(unchecked)
    pending = _pending_caveat(metrics)
    if pending:
        items.append(pending)
    items += [
        "Every tool ran without API keys and with its default settings. Several tools are "
        "designed to run with free keys (Semantic Scholar, OpenAlex) or offline database "
        "snapshots, and do better with them; keyless public endpoints throttle by IP and by time "
        "of day, so a rerun on another day or network can move every tool's unchecked share.",
        "Each tool's own notion of a problem decides what it flags: a year or venue that differs "
        "from the record is only a warning for some tools and a flag for others, and the mapping "
        "keeps each tool's own classification.",
        "No dataset is neutral. `real` and `seeded` come from CiteVet's own benchmark, whose "
        "seeded faults and adjudication were designed while building CiteVet (its test split "
        "was frozen before any tuning, but the kinds of fault are ones CiteVet was built to "
        "catch); `check_hallucinations` is check-hallucinations' own regression corpus, which "
        "that tool is tested against (hence the table without it); only `iclr2026` comes from "
        "a third party, and it holds problem entries only.",
        "One run per tool and dataset: no repeated runs, so the intervals cover sampling of "
        "entries, not run-to-run variation in what the services answered.",
    ]
    return items


def _count_word(number: int) -> str:
    words = ("No", "One", "Two", "Three", "Four", "Five", "Six")
    return words[number] if number < len(words) else str(number)


def render_markdown(metrics: CompareMetrics, meta: CompareMeta | None = None) -> str:
    """``compare.md``: the README table, the details per dataset and fault, and the conditions."""
    tools = metrics.tools
    entries = max(
        (metrics.groups[tool][ALL].raw.entries for tool in tools if ALL in metrics.groups[tool]),
        default=0,
    )
    datasets = len(metrics.datasets)
    parts = [
        "# Head-to-head: CiteVet and three other open-source reference checkers",
        "",
        f"<!-- Generated by `python -m bench.compare_tables` from bench/results/{metrics.version}/"
        f"{RESULT_PREFIX}*.jsonl and {META_NAME}. -->",
        "",
        f"{_count_word(len(tools))} tools checked the same {entries} BibTeX entries from "
        f"{_count_word(datasets).lower()} datasets (listed under Conditions), on one machine, "
        "one tool at a time, all without API keys. " + (f"Runs: {_dates(meta)}." if meta else ""),
        "",
        "## Results, all datasets pooled",
        "",
        readme_table(metrics, meta),
        "",
        DEFINITIONS_NOTE,
        "",
    ]
    without = readme_table(metrics, meta, WITHOUT_OWN)
    if without:
        corpora = ", ".join(f"`{dataset}`" for dataset in TOOL_CORPORA)
        parts += [f"## Results without {corpora}", "", WITHOUT_NOTE, "", without, ""]
    parts += [
        "## Per dataset",
        "",
        dataset_table(metrics),
        "",
        "`Flagged of all problems` counts unchecked problem entries as missed.",
    ]
    adjudicated = adjudicated_table(metrics)
    if adjudicated and metrics.adjudications:
        parts += ["", "## With the adjudication sheet", "", ADJUDICATED_NOTE, "", adjudicated]
    failures = failures_table(metrics)
    if failures:
        parts += ["", "## Flags that came with failed lookups", "", FAILURES_NOTE, "", failures]
    reasons = reasons_table(metrics)
    if reasons:
        parts += ["", "## What decided the outcomes", "", REASONS_NOTE, "", reasons]
    faults = fault_table(metrics)
    if faults:
        parts += [
            "",
            "## Recall per fault type",
            "",
            "Flagged / checked problem entries of each kind (unchecked ones in parentheses). "
            "Seeded faults: CiteVet's own benchmark alters one field of a real entry, or invents "
            "the entry (`invented`) or splices two real ones (`chimera`).",
            "",
            faults,
        ]
    if meta is not None:
        parts += ["", "## Conditions", ""]
        parts += [
            f"- Dates: {_dates(meta)}.",
            f"- Machine: {_machine(meta)}.",
            _order_line(meta),
            "- Requests: no API key, no contact e-mail address and no LLM for any tool; each tool "
            "ran with an environment of its own (nothing inherited) and a home folder under "
            "`bench/.cache/tools/`, so no personal configuration or credential was read; each "
            "tool's own cache on. CiteVet's User-Agent was `citevet-bench`; the other tools used "
            "their built-in User-Agents (check-hallucinations sends its own no-reply address as "
            "OpenAlex's `mailto`).",
            f"- Entries: seed {meta.seed}, written in a seeded order with neutral keys "
            "(`real001`...) mapped back to the benchmark's item ids:",
        ]
        parts += [f"  {line}" for line in _subset_lines(meta)]
        tools_md = tools_table(meta, tools)
        if tools_md:
            parts += ["", "### Tools", "", tools_md]
        commands = commands_list(meta, tools)
        if commands:
            parts += ["", "### Commands", "", *commands]
        runs = runs_table(meta)
        if runs:
            parts += ["", "### Runs", "", runs]
            replaced = _replaced_line(meta)
            if replaced:
                parts += ["", replaced]
        requests = requests_list(meta, tools)
        if requests:
            parts += [
                "",
                "### Failed or refused lookups",
                "",
                "As each tool reports them in its output and log (counts of lookups or log "
                "lines; for CiteVet, requests and cache hits per source):",
                "",
                *requests,
            ]
        notes = notes_list(meta, tools)
        if notes:
            parts += ["", "### Observations", "", *notes]
    parts += ["", "## Caveats", "", *(f"- {item}" for item in caveats(metrics, meta))]
    return "\n".join(parts) + "\n"


# --- inputs and command line --------------------------------------------------------------------


def load_lines(version: str, results_root: Path = RESULTS) -> list[CompareLine]:
    """Every ``compare_<tool>.jsonl`` line of ``version``."""
    folder = results_root / version
    files = sorted(folder.glob(f"{RESULT_PREFIX}*.jsonl")) if folder.is_dir() else []
    if not files:
        raise BenchError(f"no {RESULT_PREFIX}*.jsonl files in {folder}")
    lines: list[CompareLine] = []
    for path in files:
        lines.extend(read_compare_lines(path))
    return lines


def write_tables(
    version: str, *, results_root: Path = RESULTS, adjudications: Path = ADJUDICATIONS
) -> str:
    """Compute the comparison of ``version`` and write ``compare.md``; returns its text."""
    lines = load_lines(version, results_root)
    check_coverage(lines)
    meta = read_meta(version, results_root)
    metrics = compute(lines, version=version, decisions=read_decisions(adjudications), meta=meta)
    text = render_markdown(metrics, meta)
    write_atomic(results_root / version / COMPARE_MD, text)
    return text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.compare_tables",
        description="Compute the head-to-head comparison's tables offline.",
    )
    parser.add_argument("--version", type=version_tag, default=__version__)
    args = parser.parse_args(argv)
    setup_logging()
    try:
        text = write_tables(args.version)
    except BenchError as exc:
        logger.error("%s", exc)
        return 2
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
