"""The benchmark's Markdown tables for the README, from ``metrics.json``.

Usage::

    uv run python -m bench.tables [--version V] [--split test] [--config full]

Prints the tables and writes them to ``bench/results/<V>/tables.md``. Run
``python -m bench.metrics`` first: the tables only format what it computed.

- Main table: per dataset, the number of items, recall on problems and the false-alarm rate on
  real items (raw and adjudicated) with 95% intervals, and the can't-check and incomplete rates.
- Recall per fault type, with how often the seeded faults got the expected verdict.
- Ablation: the configs side by side.
- The Badalova & Mayr comparison: CiteVet next to the tools they evaluated.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence

from bench.common import RESULTS
from bench.metrics import (
    DASH,
    EXPECTED_NOTE,
    Cost,
    GroupMetrics,
    Metrics,
    comparison_markdown,
    format_count,
    format_number,
    format_rate,
    markdown_table,
    read_metrics,
)
from bench.run import CONFIGS, BenchError, setup_logging, version_tag, write_atomic
from citevet import __version__

__all__ = [
    "ablation_table",
    "comparison_table",
    "fault_table",
    "main",
    "main_table",
    "readme_tables",
]

logger = logging.getLogger(__name__)

TABLES_MD = "tables.md"


def _group(metrics: Metrics, dataset: str, split: str, config: str) -> GroupMetrics | None:
    return metrics.datasets.get(dataset, {}).get(split, {}).get(config)


def main_table(metrics: Metrics, *, split: str = "test", config: str = "full") -> str:
    """One row per dataset that has results for ``split`` and ``config``."""
    header = (
        "Dataset",
        "n",
        "Recall (95% CI)",
        "False alarms (95% CI)",
        "Adjudicated false alarms",
        "Can't check",
        "Incomplete",
    )
    rows: list[list[str]] = []
    for dataset in metrics.datasets:
        group = _group(metrics, dataset, split, config)
        if group is None:
            continue
        rows.append(
            [
                dataset,
                str(group.n),
                format_rate(group.recall),
                format_rate(group.false_alarms),
                _adjudicated(group),
                format_rate(group.cant_check, interval=False),
                format_rate(group.incomplete, interval=False),
            ]
        )
    return markdown_table(header, rows) if rows else ""


def _adjudicated(group: GroupMetrics) -> str:
    """The adjudicated false-alarm rate, saying how many flags still await a decision."""
    adjudicated = group.adjudicated
    if adjudicated is None:
        return DASH
    text = format_rate(adjudicated.false_alarms)
    return f"{text}, {adjudicated.pending} pending" if adjudicated.pending else text


def fault_table(metrics: Metrics, *, split: str = "test", config: str = "full") -> str:
    """Recall per fault type of every dataset with problem items."""
    header = ("Fault", "Dataset", "Flagged", "Recall (95% CI)", "Expected outcome")
    rows: list[list[str]] = []
    for dataset in metrics.datasets:
        group = _group(metrics, dataset, split, config)
        if group is None:
            continue
        for fault, faults in group.by_fault.items():
            rows.append(
                [
                    fault,
                    dataset,
                    format_count(faults.recall),
                    format_rate(faults.recall),
                    format_rate(faults.as_expected, interval=False),
                ]
            )
    return markdown_table(header, rows, text_columns=2) if rows else ""


Measure = Callable[[GroupMetrics | None, Cost | None], str]

_MEASURES: tuple[tuple[str, Measure], ...] = (
    ("Recall", lambda group, _: format_rate(group.recall) if group else DASH),
    ("False alarms", lambda group, _: format_rate(group.false_alarms) if group else DASH),
    (
        "Can't check",
        lambda group, _: format_rate(group.cant_check, interval=False) if group else DASH,
    ),
    (
        "Incomplete",
        lambda group, _: format_rate(group.incomplete, interval=False) if group else DASH,
    ),
    ("Calls per reference", lambda _, cost: format_number(cost.calls_per_check) if cost else DASH),
    (
        "Seconds per reference",
        lambda _, cost: format_number(cost.seconds_per_check) if cost else DASH,
    ),
)


def ablation_table(metrics: Metrics, *, split: str = "test") -> str:
    """Each measure under every config, one block of rows per dataset."""
    configs = [
        config
        for config in _configs(metrics)
        if any(_group(metrics, dataset, split, config) for dataset in metrics.datasets)
    ]
    if not configs:
        return ""
    rows: list[list[str]] = []
    for dataset in metrics.datasets:
        groups = [_group(metrics, dataset, split, config) for config in configs]
        if not any(groups):
            continue
        costs = [metrics.cost.get(dataset, {}).get(config) for config in configs]
        for label, measure in _MEASURES:
            cells = [measure(group, cost) for group, cost in zip(groups, costs, strict=True)]
            if all(cell == DASH for cell in cells):
                continue
            rows.append([dataset, label, *cells])
    return markdown_table(("Dataset", "Measure", *configs), rows, text_columns=2) if rows else ""


def _configs(metrics: Metrics) -> list[str]:
    present = {
        config
        for splits in metrics.datasets.values()
        for groups in splits.values()
        for config in groups
    }
    known = [config for config in CONFIGS if config in present]
    return known + sorted(present - set(known))


def comparison_table(metrics: Metrics) -> str:
    """CiteVet next to the tools Badalova & Mayr evaluated, on their references."""
    return comparison_markdown(metrics.comparison) if metrics.comparison else ""


ABLATION_NOTE = (
    "`full`: every source, identifier lookups then searches; `crossref`: Crossref, DataCite and "
    "doi.org only; `ids`: identifier lookups only, nothing searched. Calls per reference count "
    "HTTP requests and cache hits alike."
)


def _with_note(note: str, table: str) -> str:
    return f"{note}\n\n{table}" if table else ""


def readme_tables(metrics: Metrics, *, split: str = "test", config: str = "full") -> str:
    """Every table with a heading and a line saying what the numbers are."""
    sections = [
        (
            f"Results ({split} split, `{config}` config)",
            main_table(metrics, split=split, config=config),
        ),
        (
            "Recall per fault type",
            _with_note(EXPECTED_NOTE, fault_table(metrics, split=split, config=config)),
        ),
        (
            "Ablation: what each source adds",
            _with_note(ABLATION_NOTE, ablation_table(metrics, split=split)),
        ),
        ("Comparison with the tools evaluated by Badalova & Mayr", comparison_table(metrics)),
    ]
    parts = [
        f"<!-- Generated by `python -m bench.tables` from bench/results/{metrics.version}/"
        "metrics.json. -->",
        "",
        "Flagged means a `not_found` or `mismatch` verdict. Recall is the share of problem "
        "references flagged, false alarms the share of real references flagged; parentheses hold "
        "95% Wilson intervals.",
    ]
    for title, table in sections:
        if table:
            parts += ["", f"### {title}", "", table]
    return "\n".join(parts) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.tables", description="Format the benchmark tables for the README."
    )
    parser.add_argument("--version", type=version_tag, default=__version__)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--config", choices=tuple(CONFIGS), default="full")
    args = parser.parse_args(argv)
    setup_logging()
    try:
        metrics = read_metrics(args.version)
    except BenchError as exc:
        logger.error("%s", exc)
        return 2
    text = readme_tables(metrics, split=args.split, config=args.config)
    path = RESULTS / args.version / TABLES_MD
    write_atomic(path, text)
    sys.stdout.write(text)
    logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
