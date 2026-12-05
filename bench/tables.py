"""The benchmark's Markdown tables for the README, from ``metrics.json``.

Usage::

    uv run python -m bench.tables [--version V] [--split test] [--config full]

Prints the tables and writes them to ``bench/results/<V>/tables.md``. Run
``python -m bench.metrics`` first: the tables only format what it computed, and what
``python -m bench.build_pdf`` measured when ``pdf_extraction.json`` is there.

- Main table: per dataset, the number of items, recall on problems and the false-alarm rate on
  real items (raw and adjudicated) with 95% intervals, and the can't-check and incomplete rates.
- Recall per fault type, with how often the seeded faults got the expected verdict.
- Ablation: the configs side by side, with what the parsers and the recovery agent did and the
  language-model calls they cost.
- The Badalova & Mayr comparison: CiteVet next to the tools they evaluated.
- Reading reference lists from PDFs: per paper and overall.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from bench.build_pdf import PdfExtraction, read_extraction
from bench.common import RESULTS
from bench.metrics import (
    DASH,
    EXPECTED_NOTE,
    Cost,
    GroupMetrics,
    Metrics,
    Rate,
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
    "pdf_table",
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


Measure = Callable[[str, GroupMetrics | None, Cost | None], str]


@dataclass(frozen=True, slots=True)
class _Row:
    label: str
    measure: Measure
    parsing: bool = False
    """Shown only for datasets whose references some config parsed or searched again."""


def _share(group: GroupMetrics | None, parser: str) -> str:
    if group is None:
        return DASH
    return format_rate(Rate.of(group.parsed.get(parser, 0), group.n), interval=False)


def _uses(config: str, feature: str) -> bool:
    spec = CONFIGS.get(config)
    return spec is not None and bool(getattr(spec, feature))


def _agent(config: str, group: GroupMetrics | None) -> str:
    if group is None or not _uses(config, "agent"):
        return DASH
    return f"{group.agent_matches} of {group.agent_used}"


def _llm_calls(cost: Cost | None) -> str:
    if cost is None or cost.llm_calls_per_check is None:
        return DASH
    return format_number(cost.llm_calls_per_check)


_ROWS: tuple[_Row, ...] = (
    _Row("Recall", lambda _, group, __: format_rate(group.recall) if group else DASH),
    _Row("False alarms", lambda _, group, __: format_rate(group.false_alarms) if group else DASH),
    _Row(
        "Can't check",
        lambda _, group, __: format_rate(group.cant_check, interval=False) if group else DASH,
    ),
    _Row(
        "Incomplete",
        lambda _, group, __: format_rate(group.incomplete, interval=False) if group else DASH,
    ),
    _Row(
        "Read by the rules parser",
        lambda config, group, _: _share(group, "rules") if _uses(config, "rules") else DASH,
        parsing=True,
    ),
    _Row(
        "Read by the language model",
        lambda config, group, _: _share(group, "llm") if _uses(config, "llm") else DASH,
        parsing=True,
    ),
    _Row(
        "Matched by the agent (of references it searched for)",
        lambda config, group, _: _agent(config, group),
        parsing=True,
    ),
    _Row(
        "Calls per reference",
        lambda _, __, cost: format_number(cost.calls_per_check) if cost else DASH,
    ),
    _Row("LLM calls per reference", lambda _, __, cost: _llm_calls(cost)),
    _Row(
        "Seconds per reference",
        lambda _, __, cost: format_number(cost.seconds_per_check) if cost else DASH,
    ),
)


def ablation_table(metrics: Metrics, *, split: str = "test") -> str:
    """Each measure under every config, one block of rows per dataset.

    Rows about parsing and the recovery agent appear for datasets where some config read a
    printed reference or searched again; a row with nothing but dashes is left out.
    """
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
        parsing = any(
            group is not None
            and (group.parsed.get("rules") or group.parsed.get("llm") or group.agent_used)
            for group in groups
        )
        for row in _ROWS:
            if row.parsing and not parsing:
                continue
            cells = [
                row.measure(config, group, cost)
                for config, group, cost in zip(configs, groups, costs, strict=True)
            ]
            if all(cell == DASH for cell in cells):
                continue
            rows.append([dataset, row.label, *cells])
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


CONFIG_NOTES: dict[str, str] = {
    "raw": "`raw`: printed references are searched as printed, without the rules parser",
    "full": "`full` (the default): every source, identifier lookups then searches, printed "
    "references read by the rules parser first",
    "llm": "`llm`: as `full`, and a language model on Groq reads the references the rules cannot",
    "agent": "`agent`: as `llm`, and the recovery agent searches again for references left "
    "without a match",
    "crossref": "`crossref`: Crossref, DataCite and doi.org only",
    "ids": "`ids`: identifier lookups only, nothing searched",
}
ABLATION_COUNTS = (
    "Calls per reference count HTTP requests and cache hits alike, LLM calls per reference "
    "language-model requests and cached answers alike (what an empty cache would cost)."
)


def ablation_note(metrics: Metrics, *, split: str = "test") -> str:
    """What each config shown in the ablation does, and how calls are counted."""
    shown = [
        config
        for config in _configs(metrics)
        if any(_group(metrics, dataset, split, config) for dataset in metrics.datasets)
    ]
    described = "; ".join(CONFIG_NOTES.get(config, f"`{config}`") for config in shown)
    return f"{described}. {ABLATION_COUNTS}" if described else ABLATION_COUNTS


PDF_NOTE = (
    "The PDFs of the `real` dataset's papers (arXiv, pinned versions) read with "
    "`references_from_pdf`, against each paper's cited BibTeX entries. A title counts as found "
    "when its normalised form has `partial_ratio` ≥ 90 with some extracted entry. Printed "
    "titles are those the PDF's reference pages show at all (astronomy and physics styles leave "
    "article titles out). A merged entry holds two or more references, located by title or, "
    "where no title is printed, by first author and year."
)


def pdf_table(extraction: PdfExtraction) -> str:
    """One row per paper, then all papers together."""
    header = (
        "Paper",
        "Field",
        "List",
        "Expected",
        "Extracted",
        "Titles found",
        "Title recall (95% CI)",
        "Printed titles found (95% CI)",
        "Merged entries (references)",
        "Warnings",
    )
    rows = [
        [
            paper.id,
            paper.category,
            paper.style.replace("_", "-") if paper.style else (paper.error or DASH),
            str(paper.expected),
            str(paper.extracted),
            f"{paper.found}/{paper.titled}",
            format_rate(paper.title_recall),
            format_rate(paper.printed_recall),
            f"{paper.merged} ({paper.merged_references})",
            str(len(paper.warnings)),
        ]
        for paper in extraction.papers
    ]
    overall = extraction.overall
    rows.append(
        [
            f"All {overall.papers} papers",
            "",
            "",
            str(overall.expected),
            str(overall.extracted),
            f"{overall.found}/{overall.titled}",
            format_rate(overall.title_recall),
            format_rate(overall.printed_recall),
            f"{overall.merged} ({overall.merged_references})",
            str(overall.warnings),
        ]
    )
    return markdown_table(header, rows, text_columns=3)


def _with_note(note: str, table: str) -> str:
    return f"{note}\n\n{table}" if table else ""


def readme_tables(
    metrics: Metrics,
    *,
    split: str = "test",
    config: str = "full",
    pdf: PdfExtraction | None = None,
) -> str:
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
            "Ablation: configurations side by side",
            _with_note(ablation_note(metrics, split=split), ablation_table(metrics, split=split)),
        ),
        ("Comparison with the tools evaluated by Badalova & Mayr", comparison_table(metrics)),
        (
            "Reading reference lists from PDFs",
            _with_note(PDF_NOTE, pdf_table(pdf)) if pdf is not None else "",
        ),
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
        pdf = read_extraction(args.version)
    except BenchError as exc:
        logger.error("%s", exc)
        return 2
    text = readme_tables(metrics, split=args.split, config=args.config, pdf=pdf)
    path = RESULTS / args.version / TABLES_MD
    write_atomic(path, text)
    sys.stdout.write(text)
    logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
