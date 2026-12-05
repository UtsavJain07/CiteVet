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
- The claim check, when ``python -m bench.claims_eval`` has written ``claims_metrics.json``:
  the judge on SciFact (summary, per label, confusion matrix) and on Citation-Integrity
  (false alarms, misses and abstentions, by citation label and by where the evidence is), and
  what it cost.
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
    CLAIM_LABELS,
    DASH,
    EXPECTED_NOTE,
    ClaimLabelMetrics,
    ClaimsMetrics,
    Cost,
    GroupMetrics,
    IntegrityMetrics,
    Metrics,
    Rate,
    comparison_markdown,
    format_count,
    format_number,
    format_rate,
    markdown_table,
    read_claims_metrics,
    read_metrics,
)
from bench.run import CONFIGS, BenchError, setup_logging, version_tag, write_atomic
from citevet import __version__

__all__ = [
    "ablation_table",
    "claims_tables",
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


# --- the claim check ------------------------------------------------------------------------------

SCIFACT_GOLD = {
    "supported": "SUPPORT",
    "not_supported": "CONTRADICT",
    "cant_tell": "NOT ENOUGH INFO",
}
"""SciFact's label for each label the judge should give."""
EVIDENCE_PLACES = {"abstract": "in the abstract", "body": "only in the body"}


def _rate_cells(rate: Rate | None) -> list[str]:
    return [format_rate(rate), format_count(rate)]


def _with_before(
    rows: Sequence[tuple[str, Rate | None, Rate | None]], before: bool, *, header: str
) -> str:
    """Rows of a measure, its rate and count, and the rate before the quote guard if wanted."""
    cells = [
        [label, *_rate_cells(rate), *([format_rate(earlier)] if before else [])]
        for label, rate, earlier in rows
    ]
    columns = ("Measure", header, "Count", *(("Before the guard",) if before else ()))
    return markdown_table(columns, cells)


def scifact_summary_table(
    metrics: ClaimLabelMetrics, before: ClaimLabelMetrics | None = None
) -> str:
    """Accuracy, abstentions, ``not_supported`` precision and recall, and the quote measures on
    SciFact; with ``before``, the same rates on the model's labels before the quote guard."""
    flagged = metrics.per_label.get("not_supported")
    flagged_before = before.per_label.get("not_supported") if before is not None else None
    rows: list[tuple[str, Rate | None, Rate | None]] = [
        ("Accuracy", metrics.accuracy, before.accuracy if before else None),
        ("Abstained (`cant_tell`)", metrics.abstain, before.abstain if before else None),
        (
            "`not_supported` precision",
            flagged.precision if flagged else None,
            flagged_before.precision if flagged_before else None,
        ),
        (
            "`not_supported` recall",
            flagged.recall if flagged else None,
            flagged_before.recall if flagged_before else None,
        ),
        ("Model quotes found verbatim in the abstract", metrics.quotes_found, None),
        ("Labels the quote guard turned into `cant_tell`", metrics.guard_changed, None),
    ]
    table = _with_before(rows, before is not None, header="Value (95% CI)")
    macro = f"Macro-F1: {format_number(metrics.macro_f1)}"
    if before is not None:
        macro += f" ({format_number(before.macro_f1)} before the guard)"
    return f"{table}\n\n{macro}."


def scifact_label_table(metrics: ClaimLabelMetrics) -> str:
    """Precision and recall of each label on SciFact."""
    rows = [
        [
            f"`{label}`",
            str(scores.expected),
            str(scores.predicted),
            format_rate(scores.precision),
            format_rate(scores.recall),
            format_number(scores.f1),
        ]
        for label, scores in metrics.per_label.items()
    ]
    header = ("Label", "Expected", "Given", "Precision (95% CI)", "Recall (95% CI)", "F1")
    return markdown_table(header, rows)


def scifact_confusion_table(metrics: ClaimLabelMetrics) -> str:
    """SciFact's labels down, the judge's labels across."""
    rows = [
        [
            f"{SCIFACT_GOLD.get(expected, expected)} (`{expected}`)",
            *(str(row.get(label, 0)) for label in CLAIM_LABELS),
            str(sum(row.values())),
        ]
        for expected, row in metrics.confusion.items()
    ]
    header = ("SciFact label (expected)", *(f"`{label}`" for label in CLAIM_LABELS), "Total")
    return markdown_table(header, rows)


def integrity_rates_table(metrics: IntegrityMetrics, before: IntegrityMetrics | None = None) -> str:
    """False alarms, misses and abstentions on Citation-Integrity; with ``before``, the same
    rates on the model's labels before the quote guard."""
    rows: list[tuple[str, Rate | None, Rate | None]] = [
        (
            "False alarms: `not_supported` on ACCURATE",
            metrics.false_alarms,
            before.false_alarms if before else None,
        ),
        (
            "Misses: `supported` on NOT_ACCURATE or IRRELEVANT",
            metrics.misses,
            before.misses if before else None,
        ),
    ]
    rows += [
        (f"Misses on {label}", rate, before.misses_by_label.get(label) if before else None)
        for label, rate in metrics.misses_by_label.items()
    ]
    rows.append(
        (
            "Abstained (`cant_tell`), all citations",
            metrics.abstain,
            before.abstain if before else None,
        )
    )
    rows += [
        (f"Abstained on {label}", rate, before.abstain_by_label.get(label) if before else None)
        for label, rate in metrics.abstain_by_label.items()
    ]
    rows += [
        (
            "`not_supported` that fall on NOT_ACCURATE or IRRELEVANT",
            metrics.flag_precision,
            before.flag_precision if before else None,
        ),
        (
            "Labels other than `cant_tell` that agree",
            metrics.answered_correct,
            before.answered_correct if before else None,
        ),
        ("Model quotes found verbatim in the abstract", metrics.quotes_found, None),
        ("Labels the quote guard turned into `cant_tell`", metrics.guard_changed, None),
    ]
    return _with_before(rows, before is not None, header="Rate (95% CI)")


def _label_rows(table: dict[str, dict[str, int]], name: str = "") -> list[list[str]]:
    return [
        [
            label,
            *([name] if name else []),
            str(sum(row.values())),
            *(str(row.get(judged, 0)) for judged in CLAIM_LABELS),
        ]
        for label, row in table.items()
    ]


def integrity_counts_table(metrics: IntegrityMetrics) -> str:
    """The judge's labels for each citation label, then for each error type."""
    rows = _label_rows(metrics.counts)
    rows += [
        [f"NOT_ACCURATE: {fine}", *cells[1:]]
        for fine, cells in zip(metrics.by_type, _label_rows(metrics.by_type), strict=True)
    ]
    header = ("Citation label", "n", *(f"`{label}`" for label in CLAIM_LABELS))
    return markdown_table(header, rows)


def integrity_evidence_table(metrics: IntegrityMetrics) -> str:
    """The judge's labels by where the annotators found the evidence."""
    rows: list[list[str]] = []
    for key, row in metrics.by_evidence.items():
        label, _, place = key.partition("/")
        rows.append(
            [
                label,
                EVIDENCE_PLACES.get(place, place),
                str(sum(row.values())),
                *(str(row.get(judged, 0)) for judged in CLAIM_LABELS),
            ]
        )
    header = ("Citation label", "Evidence", "n", *(f"`{label}`" for label in CLAIM_LABELS))
    return markdown_table(header, rows, text_columns=2) if rows else ""


def claims_cost_table(metrics: ClaimsMetrics) -> str:
    """Requests, cache hits and tokens per dataset."""
    rows = [
        [
            dataset,
            str(cost.claims),
            str(cost.batches),
            str(cost.requests),
            str(cost.cache_hits),
            f"{cost.prompt_tokens:,}",
            f"{cost.completion_tokens:,}",
            f"{cost.tokens:,}",
            ", ".join(f"{model} {count}" for model, count in cost.models.items()) or DASH,
        ]
        for dataset, cost in metrics.cost.items()
    ]
    header = (
        "Dataset",
        "Claims",
        "Batches",
        "Requests",
        "Cache hits",
        "Prompt tokens",
        "Answer tokens",
        "Tokens",
        "Claims judged by",
    )
    return markdown_table(header, rows, text_columns=1) if rows else ""


GUARD_NOTE = (
    '"Before the guard" gives the labels the model chose, before the quote guard turned those '
    "without a usable verbatim quote into `cant_tell`."
)
SCIFACT_NOTE = (
    "SciFact dev claims, each with one abstract it cites (30 pairs per label, seed 0). "
    "SUPPORT is expected as `supported`, CONTRADICT as `not_supported` and NOT ENOUGH INFO "
    "(a cited abstract without rationale) as `cant_tell`."
)
CLAIMS_COST_NOTE = (
    "Over every session: requests sent to Groq (including those of sessions whose results were "
    "discarded and judged again), answers taken from the local cache instead, and tokens "
    "(prompt and answer, reasoning included). Batches are the requests the results come from."
)
INTEGRITY_NOTE = (
    "Citation-Integrity dev citing sentences against the abstract of the cited article (30 "
    "ACCURATE, the other half NOT_ACCURATE and IRRELEVANT in proportion, seed 0). The labels "
    "were made against the full text, so `cant_tell` counts as abstaining, not as an error."
)


def _judge_line(metrics: ClaimsMetrics) -> str:
    judge = metrics.judge
    if not judge:
        return ""
    model = judge.get("model", DASH)
    prompt = str(judge.get("prompt_sha256", ""))[:12] or DASH
    return (
        f"Judge: `{model}` on Groq, reasoning effort {judge.get('reasoning_effort', DASH)}, "
        f"instructions sha256 `{prompt}`, up to {judge.get('max_sentences_per_call', DASH)} "
        "sentences per request."
    )


def _guard_note(note: str, before: bool) -> str:
    return f"{note} {GUARD_NOTE}" if before else note


def claims_tables(metrics: ClaimsMetrics) -> str:
    """The claim check's tables with headings and a line saying what the numbers are."""
    sections: list[tuple[str, str]] = []
    if metrics.scifact is not None:
        sections += [
            (
                f"Claim check on SciFact ({metrics.scifact.n} claim–abstract pairs)",
                _with_note(
                    _guard_note(SCIFACT_NOTE, metrics.scifact_before_guard is not None),
                    scifact_summary_table(metrics.scifact, metrics.scifact_before_guard),
                ),
            ),
            ("SciFact: per label", scifact_label_table(metrics.scifact)),
            ("SciFact: confusion matrix", scifact_confusion_table(metrics.scifact)),
        ]
    if metrics.citation_integrity is not None:
        integrity = metrics.citation_integrity
        sections += [
            (
                f"Claim check on Citation-Integrity ({integrity.n} citing sentences)",
                _with_note(
                    _guard_note(
                        INTEGRITY_NOTE, metrics.citation_integrity_before_guard is not None
                    ),
                    integrity_rates_table(integrity, metrics.citation_integrity_before_guard),
                ),
            ),
            (
                "Citation-Integrity: labels given per citation label",
                integrity_counts_table(integrity),
            ),
            ("Citation-Integrity: by where the evidence is", integrity_evidence_table(integrity)),
        ]
    sections.append(("Claim check: cost", _with_note(CLAIMS_COST_NOTE, claims_cost_table(metrics))))
    parts = [
        f"<!-- Generated by `python -m bench.claims_eval metrics` from bench/results/"
        f"{metrics.version}/claims_*.jsonl. -->",
        "",
        "Parentheses hold 95% Wilson intervals. " + _judge_line(metrics),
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
    claims = read_claims_metrics(args.version)
    if claims is not None:
        text += "\n" + claims_tables(claims)
    path = RESULTS / args.version / TABLES_MD
    write_atomic(path, text)
    sys.stdout.write(text)
    logger.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
