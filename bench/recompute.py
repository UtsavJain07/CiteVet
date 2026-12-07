"""Recompute every metric and table from the committed results, offline.

    uv run python -m bench.recompute [--version V]

For each folder under ``bench/results/`` (or only ``--version``), the reference metrics and tables
are rebuilt when it holds per-reference results, the claim-check metrics when it holds claim
results, and the head-to-head tables when it holds comparison results. Nothing is fetched; only
the files in that folder (and the adjudication sheet) are read, and the derived files rewritten.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import logging
from collections.abc import Sequence

from bench import claims_eval, compare_tables, metrics, tables
from bench.common import RESULTS
from bench.compare_tools import RESULT_PREFIX
from bench.run import BenchError, setup_logging

logger = logging.getLogger(__name__)


def _ran(code: int, what: str) -> None:
    if code != 0:
        raise BenchError(f"the {what} could not be rebuilt (see above)")


def recompute(version: str) -> list[str]:
    """Rebuild one result folder's derived files; returns what was rebuilt."""
    folder = RESULTS / version
    done: list[str] = []
    if any(folder.glob("*__*.jsonl")):
        _ran(metrics.main(["--version", version]), "reference metrics")
        with contextlib.redirect_stdout(io.StringIO()):
            _ran(tables.main(["--version", version]), "reference tables")
        done.append("references")
    if any(folder.glob("claims_*.jsonl")):
        with contextlib.redirect_stdout(io.StringIO()):
            code = claims_eval.main(["metrics", "--version", version])
        _ran(code, "claim-check metrics")
        done.append("claim check")
    if any(folder.glob(f"{RESULT_PREFIX}*.jsonl")):
        compare_tables.write_tables(version, results_root=folder.parent)
        done.append("head-to-head")
    return done


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.recompute", description=__doc__)
    parser.add_argument("--version", help="only this results folder (default: every folder)")
    args = parser.parse_args(argv)
    folders = sorted(path.name for path in RESULTS.iterdir() if path.is_dir())
    versions = [args.version] if args.version else folders
    setup_logging()
    for version in versions:
        try:
            rebuilt = recompute(version)
        except BenchError as exc:
            logger.error("%s: %s", version, exc)
            return 2
        print(f"{version}: {', '.join(rebuilt) if rebuilt else 'nothing to recompute'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
