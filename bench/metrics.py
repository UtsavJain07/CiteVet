"""Benchmark metrics, recomputed offline from the stored result lines.

Usage::

    uv run python -m bench.metrics [--version V]

Reads every ``bench/results/<V>/<dataset>__<config>.jsonl``, ``run_meta.json`` beside them and
``bench/data/adjudications.csv``, and writes ``metrics.json`` and ``metrics.md`` to the same
folder. Nothing is fetched.

Definitions, for each dataset, split and config (flagged = verdict ``not_found`` or
``mismatch``):

- recall: flagged problem items / problem items, overall and per fault. For the seeded faults,
  "as expected" also requires the expected verdict (``not_found`` for invented and chimera
  entries, ``mismatch`` with a major issue on the altered field for the others);
- false-alarm rate: flagged real items / real items. The adjudicated rate counts real items
  judged ``citation_error`` as problems and leaves ``unclear`` ones out; ``tool_error`` and
  undecided items stay real;
- on datasets with both labels: precision, recall, F1 and false-positive rate, with problems as
  the positive class, raw and adjudicated;
- can't-check and incomplete rates: the share of all items with that verdict;
- seconds: per item, the time spent waiting for sources (mean and median);
- for printed references: how many the rules parser and the language model read, and for the
  recovery agent, how many items it took steps for and how many matches it found;
- cost, per dataset and config, from ``run_meta.json``: wall-clock seconds, network requests
  and cache hits per check. Requests drop when the cache already holds the answers; requests
  plus cache hits ("calls") do not. Language-model requests, calls and tokens likewise, for the
  configs that use it.

Rates come with 95% Wilson score intervals. The Badalova & Mayr comparison puts each tool's
published output (``meta["tools"]`` of the dataset's items) next to CiteVet's verdicts on the
same references.
"""

from __future__ import annotations

import argparse
import logging
import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from bench.adjudicate import ADJUDICATIONS, CITATION_ERROR, TOOL_ERROR, UNCLEAR, read_decisions
from bench.common import DATA, RESULTS, Item
from bench.run import (
    CONFIGS,
    META_NAME,
    SPLITS,
    BenchError,
    ResultLine,
    RunMeta,
    dataset_files,
    load_dataset,
    read_meta,
    read_results,
    result_files,
    setup_logging,
    version_tag,
    write_atomic,
)
from citevet import __version__
from citevet.models import FieldName, Verdict

__all__ = [
    "COMPARISON_DATASET",
    "EXPECTED",
    "Comparison",
    "Confusion",
    "Cost",
    "GroupMetrics",
    "Metrics",
    "Rate",
    "compare_tools",
    "compute",
    "confusion",
    "cost_metrics",
    "format_rate",
    "group_metrics",
    "main",
    "markdown_table",
    "ordered_datasets",
    "percent",
    "render_markdown",
    "tool_flag",
    "wilson",
]

logger = logging.getLogger(__name__)

Z95 = 1.959963984540054
"""The standard normal quantile for a two-sided 95% interval."""
METRICS_JSON = "metrics.json"
METRICS_MD = "metrics.md"
COMPARISON_DATASET = "badalova_mayr"
DATASET_ORDER = (
    "real",
    "seeded",
    "iclr2026",
    "citeresolve",
    "badalova_mayr",
    "check_hallucinations",
)
"""How datasets are listed; others follow in alphabetical order."""
UNSPECIFIED_FAULT = "unspecified"
PARSERS = ("rules", "llm", "none")
"""What can read a printed reference's fields, as :attr:`GroupMetrics.parsed` counts them."""
AGENT_METHOD = "agent"
"""The match method of records the recovery agent found."""
TOOL_NAMES = {
    "bibcheck": "bibCheck",
    "checkifexist": "CheckIfExist",
    "hallucinator": "Hallucinator",
    "hallucitechecker": "HalluCiteChecker",
    "halref": "HalRef",
    "refchecker": "RefChecker",
}
"""How the tools of the Badalova & Mayr comparison are named in tables."""
DASH = "—"

EXPECTED: dict[str, tuple[Verdict, FieldName | None]] = {
    "invented": (Verdict.NOT_FOUND, None),
    "chimera": (Verdict.NOT_FOUND, None),
    "wrong_authors": (Verdict.MISMATCH, FieldName.AUTHORS),
    "wrong_year": (Verdict.MISMATCH, FieldName.YEAR),
    "wrong_venue": (Verdict.MISMATCH, FieldName.VENUE),
    "swapped_doi": (Verdict.MISMATCH, FieldName.DOI),
    "fake_doi": (Verdict.MISMATCH, FieldName.DOI),
}
"""The verdict each seeded fault should get, and the field its major issue should name."""

DEFINITIONS: dict[str, str] = {
    "flagged": "verdict not_found or mismatch",
    "recall": "flagged problem items / problem items",
    "as_expected": "problem items with the expected verdict and, for mismatches, a major issue "
    "on the altered field",
    "false_alarms": "flagged real items / real items",
    "adjudicated": "real items judged citation_error count as problems; unclear ones are left out",
    "precision": "flagged problem items / flagged items",
    "fpr": "flagged real items / real items (false-positive rate)",
    "cant_check": "items with verdict cant_check / items",
    "incomplete": "items with verdict incomplete / items",
    "seconds": "per item: time spent waiting for sources",
    "cost": "per check, from run_meta.json: wall-clock seconds, network requests (retries "
    "included), and calls (requests plus cache hits)",
    "llm_cost": "per check, from run_meta.json, for configs that use the language model: "
    "requests sent to Groq, calls (requests plus answers taken from its cache, what an empty "
    "cache would have cost) and tokens (prompt and answer, reasoning included)",
    "parsed": "items by what read a printed reference's fields before the lookups: the rules "
    "parser, the language model, or nothing (BibTeX entries and strings searched as printed)",
    "agent": "items the recovery agent took at least one step for, and items it found the match of",
    "interval": "95% Wilson score interval",
}


# --- rates ------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """The Wilson score interval for ``k`` successes in ``n`` trials; ``None`` when ``n`` is 0."""
    if n <= 0:
        return None
    if not 0 <= k <= n:
        raise ValueError(f"{k} successes is impossible in {n} trials")
    p = k / n
    z2 = z * z
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


class Rate(BaseModel):
    """``k`` of ``n``, with the proportion and its 95% interval (``None`` when ``n`` is 0)."""

    model_config = ConfigDict(extra="forbid")

    k: int
    n: int
    rate: float | None = None
    low: float | None = None
    high: float | None = None

    @classmethod
    def of(cls, k: int, n: int) -> Rate:
        interval = wilson(k, n)
        if interval is None:
            return cls(k=k, n=n)
        return cls(k=k, n=n, rate=k / n, low=interval[0], high=interval[1])


class FaultMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n: int
    recall: Rate
    as_expected: Rate | None = None
    """Only for faults with an expected outcome (see :data:`EXPECTED`)."""


class Confusion(BaseModel):
    """Counts and rates with problems as the positive class."""

    model_config = ConfigDict(extra="forbid")

    tp: int
    fp: int
    tn: int
    fn: int
    precision: Rate
    recall: Rate
    fpr: Rate
    f1: float | None = None


class Adjudicated(BaseModel):
    """The real items' metrics after the adjudication decisions are applied."""

    model_config = ConfigDict(extra="forbid")

    citation_errors: int = 0
    tool_errors: int = 0
    unclear: int = 0
    pending: int = 0
    """Flagged real items without a decision; they count as false alarms."""
    false_alarms: Rate | None = None
    recall: Rate | None = None
    confusion: Confusion | None = None


class GroupMetrics(BaseModel):
    """The metrics of one dataset, split and config (or of several datasets pooled)."""

    model_config = ConfigDict(extra="forbid")

    n: int
    verdicts: dict[str, int]
    flagged: Rate
    problems: int = 0
    recall: Rate | None = None
    by_fault: dict[str, FaultMetrics] = Field(default_factory=dict)
    real: int = 0
    false_alarms: Rate | None = None
    adjudicated: Adjudicated | None = None
    confusion: Confusion | None = None
    """Only when the items include both labels."""
    cant_check: Rate
    incomplete: Rate
    seconds_mean: float | None = None
    seconds_median: float | None = None
    parsed: dict[str, int] = Field(default_factory=dict)
    """Items by what read their fields: ``rules``, ``llm`` or ``none``."""
    agent_used: int = 0
    """Items the recovery agent took at least one step for."""
    agent_matches: int = 0
    """Items whose match the recovery agent found."""


class Cost(BaseModel):
    """What checking one item cost, on average over every check of a dataset and config."""

    model_config = ConfigDict(extra="forbid")

    checks: int
    seconds_per_check: float | None = None
    requests_per_check: float = 0.0
    calls_per_check: float = 0.0
    requests_by_source: dict[str, float] = Field(default_factory=dict)
    calls_by_source: dict[str, float] = Field(default_factory=dict)
    llm_requests: int | None = None
    """Language-model requests over every session; ``None`` for configs that do not use it."""
    llm_tokens: int | None = None
    llm_requests_per_check: float | None = None
    llm_calls_per_check: float | None = None
    """Requests plus answers taken from the cache, per check."""
    llm_tokens_per_check: float | None = None


class ToolRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    answered: int
    """References the tool has an output for."""
    missing: int = 0
    confusion: Confusion
    unchecked: int | None = None
    """CiteVet only: verdicts cant_check and incomplete (counted as not flagged)."""


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str = COMPARISON_DATASET
    n: int
    problems: int
    rows: list[ToolRow] = Field(default_factory=list)


class Metrics(BaseModel):
    """Everything ``metrics.json`` holds."""

    model_config = ConfigDict(extra="forbid")

    version: str
    git_commits: list[str] = Field(default_factory=list)
    """Commits of the sessions that produced the results."""
    definitions: dict[str, str] = Field(default_factory=lambda: dict(DEFINITIONS))
    adjudications: dict[str, int] = Field(default_factory=dict)
    """Decisions found in the adjudication file, by decision."""
    datasets: dict[str, dict[str, dict[str, GroupMetrics]]] = Field(default_factory=dict)
    """By dataset, then split, then config."""
    pooled: dict[str, dict[str, GroupMetrics]] = Field(default_factory=dict)
    """Every dataset together, by split, then config."""
    cost: dict[str, dict[str, Cost]] = Field(default_factory=dict)
    """By dataset, then config."""
    comparison: Comparison | None = None


# --- pure computations over result lines --------------------------------------------------------


def _flagged(records: Iterable[ResultLine]) -> int:
    return sum(1 for record in records if record.flagged)


def as_expected(record: ResultLine) -> bool | None:
    """Whether a seeded fault got the outcome it should; ``None`` for other items."""
    expected = EXPECTED.get(record.fault or "")
    if expected is None or record.label != "problem":
        return None
    verdict, field = expected
    return record.verdict is verdict and (field is None or field in record.major)


def fault_metrics(problems: Sequence[ResultLine]) -> dict[str, FaultMetrics]:
    """Recall per fault (``unspecified`` for problems without one), faults in name order."""
    groups: dict[str, list[ResultLine]] = defaultdict(list)
    for record in problems:
        groups[record.fault or UNSPECIFIED_FAULT].append(record)
    metrics: dict[str, FaultMetrics] = {}
    for fault in sorted(groups):
        members = groups[fault]
        outcomes = [as_expected(record) for record in members]
        expected = None
        if fault in EXPECTED:
            expected = Rate.of(sum(1 for outcome in outcomes if outcome), len(members))
        metrics[fault] = FaultMetrics(
            n=len(members), recall=Rate.of(_flagged(members), len(members)), as_expected=expected
        )
    return metrics


def confusion(pairs: Iterable[tuple[bool, bool]]) -> Confusion:
    """Counts from ``(is_problem, flagged)`` pairs."""
    tp = fp = tn = fn = 0
    for is_problem, flagged in pairs:
        if is_problem:
            tp, fn = (tp + 1, fn) if flagged else (tp, fn + 1)
        else:
            fp, tn = (fp + 1, tn) if flagged else (fp, tn + 1)
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return Confusion(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=Rate.of(tp, tp + fp),
        recall=Rate.of(tp, tp + fn),
        fpr=Rate.of(fp, fp + tn),
        f1=f1,
    )


def _mixed_confusion(records: Sequence[ResultLine]) -> Confusion | None:
    labels = {record.label for record in records}
    if labels != {"real", "problem"}:
        return None
    return confusion((record.label == "problem", record.flagged) for record in records)


def apply_decisions(
    records: Sequence[ResultLine], decisions: Mapping[str, str]
) -> tuple[list[ResultLine], Adjudicated]:
    """``records`` with the decisions applied, and how many items each decision touched.

    A real item judged ``citation_error`` becomes a problem; an ``unclear`` one is left out.
    """
    kept: list[ResultLine] = []
    tally = Adjudicated()
    for record in records:
        decision = decisions.get(record.id) if record.label == "real" else None
        if decision == CITATION_ERROR:
            tally.citation_errors += 1
            kept.append(record.model_copy(update={"label": "problem"}))
            continue
        if decision == UNCLEAR:
            tally.unclear += 1
            continue
        if decision == TOOL_ERROR:
            tally.tool_errors += 1
        elif record.label == "real" and record.flagged:
            tally.pending += 1
        kept.append(record)
    return kept, tally


def group_metrics(
    records: Sequence[ResultLine], decisions: Mapping[str, str] | None = None
) -> GroupMetrics:
    """The metrics of one group of result lines (see the module docstring)."""
    n = len(records)
    counts = Counter(record.verdict for record in records)
    problems = [record for record in records if record.label == "problem"]
    real = [record for record in records if record.label == "real"]
    seconds = [record.seconds for record in records]
    parsed: Counter[str] = Counter(record.parsed_by or "none" for record in records)
    return GroupMetrics(
        n=n,
        verdicts={verdict.value: counts[verdict] for verdict in Verdict},
        flagged=Rate.of(_flagged(records), n),
        problems=len(problems),
        recall=Rate.of(_flagged(problems), len(problems)) if problems else None,
        by_fault=fault_metrics(problems),
        real=len(real),
        false_alarms=Rate.of(_flagged(real), len(real)) if real else None,
        adjudicated=_adjudicated(records, decisions or {}) if real else None,
        confusion=_mixed_confusion(records),
        cant_check=Rate.of(counts[Verdict.CANT_CHECK], n),
        incomplete=Rate.of(counts[Verdict.INCOMPLETE], n),
        seconds_mean=round(statistics.fmean(seconds), 3) if seconds else None,
        seconds_median=round(statistics.median(seconds), 3) if seconds else None,
        parsed={name: parsed[name] for name in PARSERS if parsed[name]},
        agent_used=sum(1 for record in records if record.agent_steps),
        agent_matches=sum(1 for record in records if _agent_match(record)),
    )


def _agent_match(record: ResultLine) -> bool:
    return record.matched is not None and record.matched.method == AGENT_METHOD


def _adjudicated(records: Sequence[ResultLine], decisions: Mapping[str, str]) -> Adjudicated:
    kept, tally = apply_decisions(records, decisions)
    problems = [record for record in kept if record.label == "problem"]
    real = [record for record in kept if record.label == "real"]
    tally.false_alarms = Rate.of(_flagged(real), len(real))
    tally.recall = Rate.of(_flagged(problems), len(problems)) if problems else None
    tally.confusion = _mixed_confusion(kept)
    return tally


def cost_metrics(meta: RunMeta | None) -> dict[str, dict[str, Cost]]:
    """Seconds, requests and calls per check of every dataset and config in ``meta``."""
    costs: dict[str, dict[str, Cost]] = {}
    if meta is None:
        return costs
    for run in meta.runs.values():
        if run.checks <= 0:
            continue
        checks = run.checks
        requests = {name: total.requests / checks for name, total in run.sources.items()}
        calls = {
            name: (total.requests + total.cache_hits) / checks
            for name, total in run.sources.items()
        }
        llm = run.llm
        costs.setdefault(run.dataset, {})[run.config] = Cost(
            checks=checks,
            seconds_per_check=round(run.seconds / checks, 3),
            requests_per_check=round(sum(requests.values()), 3),
            calls_per_check=round(sum(calls.values()), 3),
            requests_by_source={name: round(value, 3) for name, value in requests.items()},
            calls_by_source={name: round(value, 3) for name, value in calls.items()},
            llm_requests=llm.requests if llm else None,
            llm_tokens=llm.tokens if llm else None,
            llm_requests_per_check=round(llm.requests / checks, 3) if llm else None,
            llm_calls_per_check=round(llm.calls / checks, 3) if llm else None,
            llm_tokens_per_check=round(llm.tokens / checks, 1) if llm else None,
        )
    return {
        dataset: dict(sorted(costs[dataset].items(), key=lambda pair: _config_key(pair[0])))
        for dataset in ordered_datasets(costs)
    }


_FLAGGED_WORDS = frozenset({"flagged", "flag", "yes", "true", "1", "problem", "problematic"})
_CLEAR_WORDS = frozenset(
    {"not_flagged", "not flagged", "unflagged", "no", "false", "0", "ok", "verified", "valid"}
)


def tool_flag(output: object) -> bool | None:
    """Whether a tool's recorded output flags the reference; ``None`` when there is none.

    Outputs are booleans, 0/1, the words ``flagged`` / ``not_flagged`` (and close variants), or
    a mapping with a ``flagged`` entry.
    """
    if isinstance(output, bool):
        return output
    if isinstance(output, int) and output in (0, 1):
        return bool(output)
    if isinstance(output, str):
        word = output.strip().lower().replace("-", "_")
        if word in _FLAGGED_WORDS:
            return True
        if word in _CLEAR_WORDS or word.replace("_", " ") in _CLEAR_WORDS:
            return False
        return None
    if isinstance(output, Mapping):
        return tool_flag(output.get("flagged"))
    return None


def _tool_outputs(item: Item) -> dict[str, object]:
    tools = item.meta.get("tools")
    if isinstance(tools, Mapping):
        return {str(name): output for name, output in tools.items()}
    return {}


def compare_tools(records: Sequence[ResultLine], items: Sequence[Item]) -> Comparison | None:
    """Each tool's published output, then CiteVet's verdicts per config, on ``items``.

    A reference a tool has no output for is left out of that tool's counts (``missing``).
    CiteVet's ``cant_check`` and ``incomplete`` verdicts count as not flagged and are also
    reported as ``unchecked``.
    """
    if not items:
        return None
    labels = {item.id: item.label == "problem" for item in items}
    outputs = {item.id: _tool_outputs(item) for item in items}
    tools = sorted({name for answers in outputs.values() for name in answers})
    rows: list[ToolRow] = []
    for tool in tools:
        pairs: list[tuple[bool, bool]] = []
        for item_id, is_problem in labels.items():
            flag = tool_flag(outputs[item_id].get(tool))
            if flag is not None:
                pairs.append((is_problem, flag))
        rows.append(
            ToolRow(
                tool=tool,
                answered=len(pairs),
                missing=len(labels) - len(pairs),
                confusion=confusion(pairs),
            )
        )
    by_config: dict[str, dict[str, ResultLine]] = defaultdict(dict)
    for record in records:
        if record.id in labels:
            by_config[record.config][record.id] = record
    for config in sorted(by_config, key=_config_key):
        own = by_config[config]
        pairs = [(labels[item_id], record.flagged) for item_id, record in own.items()]
        unchecked = sum(
            1
            for record in own.values()
            if record.verdict in (Verdict.CANT_CHECK, Verdict.INCOMPLETE)
        )
        rows.append(
            ToolRow(
                tool=f"CiteVet ({config})",
                answered=len(pairs),
                missing=len(labels) - len(pairs),
                confusion=confusion(pairs),
                unchecked=unchecked,
            )
        )
    return Comparison(n=len(items), problems=sum(labels.values()), rows=rows)


def compute(
    records: Sequence[ResultLine],
    *,
    version: str,
    decisions: Mapping[str, str] | None = None,
    meta: RunMeta | None = None,
    comparison_items: Sequence[Item] = (),
) -> Metrics:
    """Every metric of one version's result lines.

    The Badalova & Mayr comparison is made when ``records`` include results for that dataset
    and ``comparison_items`` holds its items.
    """
    decisions = decisions or {}
    groups: dict[tuple[str, str, str], list[ResultLine]] = defaultdict(list)
    pooled: dict[tuple[str, str], list[ResultLine]] = defaultdict(list)
    for record in records:
        groups[(record.dataset, record.split, record.config)].append(record)
        pooled[(record.split, record.config)].append(record)
    datasets: dict[str, dict[str, dict[str, GroupMetrics]]] = {}
    for dataset in ordered_datasets({key[0] for key in groups}):
        for split in SPLITS:
            for config in sorted({key[2] for key in groups}, key=_config_key):
                members = groups.get((dataset, split, config))
                if members:
                    by_split = datasets.setdefault(dataset, {}).setdefault(split, {})
                    by_split[config] = group_metrics(members, decisions)
    pooled_metrics: dict[str, dict[str, GroupMetrics]] = {}
    for split in SPLITS:
        for config in sorted({key[1] for key in pooled}, key=_config_key):
            members = pooled.get((split, config))
            if members:
                pooled_metrics.setdefault(split, {})[config] = group_metrics(members, decisions)
    commits = sorted(
        {session.git_commit for run in meta.runs.values() for session in run.sessions}
        if meta
        else set()
    )
    comparison_records = [record for record in records if record.dataset == COMPARISON_DATASET]
    comparison = compare_tools(comparison_records, comparison_items) if comparison_records else None
    return Metrics(
        version=version,
        git_commits=commits,
        adjudications=dict(sorted(Counter(decisions.values()).items())),
        datasets=datasets,
        pooled=pooled_metrics,
        cost=cost_metrics(meta),
        comparison=comparison,
    )


def ordered_datasets(names: Iterable[str]) -> list[str]:
    """``names`` in the order tables list datasets."""
    known = {name: index for index, name in enumerate(DATASET_ORDER)}
    return sorted(set(names), key=lambda name: (known.get(name, len(known)), name))


def _config_key(config: str) -> tuple[int, str]:
    order = list(CONFIGS)
    return (order.index(config) if config in order else len(order), config)


# --- Markdown -------------------------------------------------------------------------------------


def percent(value: float | None, digits: int = 1) -> str:
    return DASH if value is None else f"{value * 100:.{digits}f}%"


def format_rate(rate: Rate | None, *, interval: bool = True) -> str:
    """``12.5% (8.1–18.7)``: the rate and its 95% interval; a dash when there is no rate."""
    if rate is None or rate.rate is None:
        return DASH
    text = percent(rate.rate)
    if interval and rate.low is not None and rate.high is not None:
        text += f" ({rate.low * 100:.1f}–{rate.high * 100:.1f})"
    return text


def format_count(rate: Rate | None) -> str:
    return DASH if rate is None else f"{rate.k}/{rate.n}"


def format_number(value: float | None, digits: int = 2) -> str:
    return DASH if value is None else f"{value:.{digits}f}"


def markdown_table(
    header: Sequence[str], rows: Iterable[Sequence[str]], *, text_columns: int = 1
) -> str:
    """A GitHub Markdown table: the first ``text_columns`` columns left-aligned, the numbers
    after them right-aligned."""

    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"

    aligns = [" :--- "] * text_columns + [" ---: "] * (len(header) - text_columns)
    rule = "|" + "|".join(aligns) + "|"
    return "\n".join([line(header), rule, *(line(row) for row in rows)])


def _f1(confusion_: Confusion | None) -> str:
    return DASH if confusion_ is None else format_number(confusion_.f1)


def render_markdown(metrics: Metrics) -> str:
    """``metrics.md``: every group, fault, cost and comparison row as Markdown tables."""
    parts = [
        f"# Benchmark metrics: CiteVet {metrics.version}",
        "",
        "Recomputed by `python -m bench.metrics` from the result lines in this folder. Flagged "
        "means a `not_found` or `mismatch` verdict; intervals are 95% Wilson intervals.",
        "",
        _adjudication_line(metrics),
    ]
    for split in SPLITS:
        rows = _detection_rows(metrics, split)
        if not rows:
            continue
        parts += [
            "",
            f"## {split.capitalize()} split",
            "",
            "### Verdicts, detection and false alarms",
        ]
        parts += ["", markdown_table(_DETECTION_HEADER, rows, text_columns=2)]
        faults = _fault_rows(metrics, split)
        if faults:
            header = ("Dataset", "Config", "Fault", "Flagged", "Recall", "Expected outcome")
            table = markdown_table(header, faults, text_columns=3)
            parts += ["", "### Recall per fault", "", EXPECTED_NOTE, "", table]
    if metrics.cost:
        table = markdown_table(_COST_HEADER, _cost_rows(metrics), text_columns=2)
        parts += ["", "## Cost per check", "", COST_NOTE, "", table]
    if metrics.comparison is not None:
        parts += ["", "## Badalova & Mayr comparison", "", comparison_markdown(metrics.comparison)]
    return "\n".join(parts) + "\n"


_DETECTION_HEADER = (
    "Dataset",
    "Config",
    "n",
    "Verified",
    "Mismatch",
    "Not found",
    "Can't check",
    "Incomplete",
    "Recall",
    "False alarms",
    "False alarms (adjudicated)",
    "F1",
)
_COST_HEADER = (
    "Dataset",
    "Config",
    "Checks",
    "Seconds",
    "Requests",
    "Calls",
    "LLM requests",
    "LLM calls",
    "LLM tokens",
    "Requests by source",
)
EXPECTED_NOTE = (
    "Expected outcome: the share of seeded faults with the verdict they should get, "
    "`not_found` for invented and chimera entries and `mismatch` with a major issue on the "
    "altered field for the others."
)
COST_NOTE = (
    "Per check, over every session in `run_meta.json`: wall-clock seconds, network requests "
    "(retries included) and calls (requests plus cache hits). A warm cache lowers requests and "
    "seconds but not calls. The LLM columns count requests to Groq, calls (requests plus "
    "cached answers) and tokens (prompt and answer, reasoning included), for the configs that "
    "use the language model."
)


def _adjudication_line(metrics: Metrics) -> str:
    if not metrics.adjudications:
        return "No adjudication decisions recorded yet."
    decided = ", ".join(f"{name} {count}" for name, count in metrics.adjudications.items())
    return f"Adjudication decisions: {decided}."


def _groups(metrics: Metrics, split: str) -> Iterable[tuple[str, str, GroupMetrics]]:
    for dataset, splits in metrics.datasets.items():
        for config, group in splits.get(split, {}).items():
            yield dataset, config, group
    for config, group in metrics.pooled.get(split, {}).items():
        if len(metrics.datasets) > 1:
            yield "all datasets", config, group


def _detection_rows(metrics: Metrics, split: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for dataset, config, group in _groups(metrics, split):
        verdicts = group.verdicts
        adjudicated = group.adjudicated.false_alarms if group.adjudicated else None
        rows.append(
            [
                dataset,
                config,
                str(group.n),
                str(verdicts.get(Verdict.VERIFIED.value, 0)),
                str(verdicts.get(Verdict.MISMATCH.value, 0)),
                str(verdicts.get(Verdict.NOT_FOUND.value, 0)),
                str(verdicts.get(Verdict.CANT_CHECK.value, 0)),
                str(verdicts.get(Verdict.INCOMPLETE.value, 0)),
                format_rate(group.recall),
                format_rate(group.false_alarms),
                format_rate(adjudicated),
                _f1(group.confusion),
            ]
        )
    return rows


def _fault_rows(metrics: Metrics, split: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for dataset, config, group in _groups(metrics, split):
        if dataset == "all datasets":
            continue
        for fault, fault_group in group.by_fault.items():
            rows.append(
                [
                    dataset,
                    config,
                    fault,
                    format_count(fault_group.recall),
                    format_rate(fault_group.recall),
                    format_rate(fault_group.as_expected),
                ]
            )
    return rows


def _cost_rows(metrics: Metrics) -> list[list[str]]:
    rows: list[list[str]] = []
    for dataset, configs in metrics.cost.items():
        for config, cost in configs.items():
            by_source = ", ".join(
                f"{name} {value:.2f}" for name, value in cost.requests_by_source.items() if value
            )
            rows.append(
                [
                    dataset,
                    config,
                    str(cost.checks),
                    format_number(cost.seconds_per_check),
                    format_number(cost.requests_per_check),
                    format_number(cost.calls_per_check),
                    format_number(cost.llm_requests_per_check),
                    format_number(cost.llm_calls_per_check),
                    format_number(cost.llm_tokens_per_check, 0),
                    by_source or DASH,
                ]
            )
    return rows


def comparison_markdown(comparison: Comparison) -> str:
    """The Badalova & Mayr table: one row per tool, then CiteVet's configs."""
    header = (
        "Tool",
        "Answered",
        "TP",
        "FP",
        "TN",
        "FN",
        "Precision",
        "Recall",
        "F1",
        "FPR",
        "Unchecked",
    )
    rows = [
        [
            TOOL_NAMES.get(row.tool, row.tool),
            f"{row.answered}/{comparison.n}",
            str(row.confusion.tp),
            str(row.confusion.fp),
            str(row.confusion.tn),
            str(row.confusion.fn),
            format_rate(row.confusion.precision),
            format_rate(row.confusion.recall),
            _f1(row.confusion),
            format_rate(row.confusion.fpr),
            DASH if row.unchecked is None else str(row.unchecked),
        ]
        for row in comparison.rows
    ]
    return markdown_table(header, rows)


# --- inputs and command line --------------------------------------------------------------------


def load_records(version: str, results_root: Path = RESULTS) -> list[ResultLine]:
    """Every stored result line of ``version``."""
    files = result_files(version, results_root)
    if not files:
        raise BenchError(f"no result files in {results_root / version}")
    records: list[ResultLine] = []
    for path in files:
        records.extend(read_results(path))
    return records


def comparison_items(data_dir: Path = DATA) -> list[Item]:
    """The Badalova & Mayr items, or none when the dataset is not there."""
    if not dataset_files(COMPARISON_DATASET, data_dir):
        return []
    return list(load_dataset(COMPARISON_DATASET, data_dir).items)


def write_metrics(
    version: str,
    *,
    results_root: Path = RESULTS,
    data_dir: Path = DATA,
    adjudications: Path = ADJUDICATIONS,
) -> Metrics:
    """Compute the metrics of ``version`` and write ``metrics.json`` and ``metrics.md``."""
    folder = results_root / version
    records = load_records(version, results_root)
    compared = any(record.dataset == COMPARISON_DATASET for record in records)
    metrics = compute(
        records,
        version=version,
        decisions=read_decisions(adjudications),
        meta=read_meta(folder / META_NAME),
        comparison_items=comparison_items(data_dir) if compared else (),
    )
    write_atomic(folder / METRICS_JSON, metrics.model_dump_json(indent=2) + "\n")
    write_atomic(folder / METRICS_MD, render_markdown(metrics))
    return metrics


def read_metrics(version: str, results_root: Path = RESULTS) -> Metrics:
    path = results_root / version / METRICS_JSON
    if not path.is_file():
        raise BenchError(f"{path} does not exist; run python -m bench.metrics first")
    return Metrics.model_validate_json(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.metrics", description="Recompute the benchmark metrics offline."
    )
    parser.add_argument("--version", type=version_tag, default=__version__)
    args = parser.parse_args(argv)
    setup_logging()
    try:
        metrics = write_metrics(args.version)
    except BenchError as exc:
        logger.error("%s", exc)
        return 2
    groups = sum(
        len(configs) for splits in metrics.datasets.values() for configs in splits.values()
    )
    logger.info(
        "wrote %s and %s for %d group(s) in %s",
        METRICS_JSON,
        METRICS_MD,
        groups,
        RESULTS / args.version,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
