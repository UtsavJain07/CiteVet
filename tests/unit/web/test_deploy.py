"""The image and the Render Blueprint: how uvicorn is started in front of the app."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[3]


def uvicorn_command() -> str:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    commands = [line for line in dockerfile.splitlines() if line.startswith("CMD ")]
    assert len(commands) == 1
    return str(json.loads(commands[0].removeprefix("CMD "))[-1])


def test_uvicorn_does_not_trust_forwarded_headers_and_caps_connections() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    command = uvicorn_command()
    # The app reads X-Forwarded-For itself; uvicorn must not hand it a client-chosen address.
    assert "FORWARDED_ALLOW_IPS" not in dockerfile
    assert "--no-proxy-headers" in command
    assert re.search(r"(?<!no-)--proxy-headers", command) is None
    limit = re.search(r"--limit-concurrency (\d+)", command)
    assert limit is not None
    assert 16 <= int(limit.group(1)) <= 256
    for option in ("--workers 1", "--no-access-log", "--no-server-header"):
        assert option in command


def test_the_blueprint_names_the_trusted_proxies() -> None:
    blueprint = (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert re.search(r"- key: CITEVET_WEB_TRUSTED_PROXIES\n\s+value: \"1\"", blueprint)
