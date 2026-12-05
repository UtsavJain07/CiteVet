"""Shared pieces of the benchmark: the item format, file locations and provenance."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
DATA = BENCH / "data"
RESULTS = BENCH / "results"
CACHE = BENCH / ".cache"
"""Downloads and the HTTP cache. Never committed."""
HTTP_CACHE = CACHE / "http-cache.sqlite3"
HASHES = DATA / "hashes.json"

Split = Literal["dev", "test"]
Label = Literal["real", "problem"]
Kind = Literal["bibtex", "raw"]


class Item(BaseModel):
    """One reference to check, with what the benchmark knows about it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    """Unique across the benchmark: ``<dataset>:<origin or split>:<n>``."""
    dataset: str
    split: Split
    label: Label
    """``real``: the reference describes an existing work correctly (as far as anyone checked).
    ``problem``: invented, or a real work cited with a wrong author list, year, venue or DOI."""
    kind: Kind
    bibtex: str | None = None
    """One BibTeX entry (``kind == "bibtex"``)."""
    raw: str | None = None
    """The reference as printed (``kind == "raw"``)."""
    fault: str | None = None
    """For problems: the seeded fault type, or the external dataset's own category."""
    origin: str | None = None
    """Where it came from: an arXiv id, an external dataset's record id."""
    meta: dict[str, Any] = Field(default_factory=dict)


def read_items(path: Path) -> list[Item]:
    """Every item of a JSON Lines file."""
    with path.open(encoding="utf-8") as handle:
        return [Item.model_validate_json(line) for line in handle if line.strip()]


def write_items(path: Path, items: Iterable[Item]) -> int:
    """Write items sorted by id, one JSON object per line. Returns how many were written."""
    ordered = sorted(items, key=lambda item: item.id)
    ids = [item.id for item in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate item ids in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in ordered:
            handle.write(item.model_dump_json(exclude_defaults=True) + "\n")
    return len(ordered)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_hashes() -> dict[str, str]:
    """Frozen dataset hashes, keyed by path relative to ``bench/data``."""
    if not HASHES.exists():
        return {}
    data: dict[str, str] = json.loads(HASHES.read_text(encoding="utf-8"))
    return data


def save_hashes(hashes: dict[str, str]) -> None:
    HASHES.write_text(json.dumps(dict(sorted(hashes.items())), indent=2) + "\n", encoding="utf-8")


def git_commit() -> str:
    """The checked-out commit (``abc1234``, ``+dirty`` when files changed), or ``unknown``."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],  # noqa: S607
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{commit}+dirty" if dirty else commit
