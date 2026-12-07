from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

HOOKS = Path(__file__).parents[2] / ".pre-commit-hooks.yaml"


def hook_entry() -> str:
    """The hook's ``entry``, folded as YAML folds a ``>-`` block: lines joined by spaces."""
    lines = HOOKS.read_text(encoding="utf-8").splitlines()
    start = lines.index("  entry: >-") + 1
    block: list[str] = []
    for line in lines[start:]:
        if not line.startswith("    "):
            break
        block.append(line.strip())
    return " ".join(block)


def runs(*args: str) -> list[list[str]]:
    """The ``citevet`` command lines the hook starts for ``args``, without running them."""
    command = shlex.split(hook_entry())
    assert command[:2] == ["python", "-c"]
    stand_in = (
        "import json, subprocess\n"
        "subprocess.call = lambda command: print(json.dumps(command[3:])) or 0\n"
    )
    result = subprocess.run(  # noqa: S603 - this interpreter, with the hook's own code
        [sys.executable, "-c", stand_in + command[2], *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return [json.loads(line) for line in result.stdout.splitlines()]


def test_each_bib_file_is_checked_with_every_option(tmp_path: Path) -> None:
    cache = tmp_path / "cache.sqlite3"
    cache.write_bytes(b"")
    first, second = tmp_path / "a.bib", tmp_path / "b.bib"
    options = ["--cache-path", str(cache), "--fail-on", "not_found"]
    assert runs(*options, str(first), str(second)) == [
        ["check", "--quiet", *options, "--", str(first)],
        ["check", "--quiet", *options, "--", str(second)],
    ]


def test_no_files_no_runs() -> None:
    assert runs("--fail-on", "not_found") == []
