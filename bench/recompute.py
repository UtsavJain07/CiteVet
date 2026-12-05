"""Recompute every metric and table from the committed results, offline.

    uv run python -m bench.recompute [--version V]

For each folder under ``bench/results/`` (or only ``--version``), the reference metrics and tables
are rebuilt when it holds per-reference results, and the claim-check metrics when it holds claim
results. Nothing is fetched; only the files in that folder are read and the derived files rewritten.
"""

from __future__ import annotations

import argparse
import contextlib
import io
from collections.abc import Sequence

from bench import claims_eval, metrics, tables
from bench.common import RESULTS


def recompute(version: str) -> list[str]:
    """Rebuild one result folder's derived files; returns what was rebuilt."""
    folder = RESULTS / version
    done: list[str] = []
    if any(folder.glob("*__*.jsonl")):
        metrics.main(["--version", version])
        with contextlib.redirect_stdout(io.StringIO()):
            tables.main(["--version", version])
        done.append("references")
    if any(folder.glob("claims_*.jsonl")):
        with contextlib.redirect_stdout(io.StringIO()):
            claims_eval.main(["metrics", "--version", version])
        done.append("claim check")
    return done


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.recompute", description=__doc__)
    parser.add_argument("--version", help="only this results folder (default: every folder)")
    args = parser.parse_args(argv)
    folders = sorted(path.name for path in RESULTS.iterdir() if path.is_dir())
    versions = [args.version] if args.version else folders
    for version in versions:
        rebuilt = recompute(version)
        print(f"{version}: {', '.join(rebuilt) if rebuilt else 'nothing to recompute'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
