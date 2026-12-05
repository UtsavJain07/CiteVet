"""Shared fixtures. Tests never use the network unless marked ``live`` and CITEVET_LIVE=1."""

from __future__ import annotations

import os
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from citevet.config import Settings

FIXTURES = Path(__file__).parent / "fixtures"
LIVE = os.environ.get("CITEVET_LIVE") == "1"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if LIVE:
        return
    skip_live = pytest.mark.skip(reason="calls real APIs; set CITEVET_LIVE=1 to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture(autouse=True)
def _block_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if an offline test tries to open a real connection."""
    if "live" in request.keywords:
        return

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("an offline test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings that ignore the developer's .env and environment credentials."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        cache_path=tmp_path / "cache.sqlite3",
        user_agent="citevet-tests",
        contact_email=None,
        openalex_api_key=None,
        semantic_scholar_api_key=None,
        llm=False,
        groq_api_key=None,
    )


@pytest.fixture
def fixture_text() -> Callable[[str], str]:
    """Read a file under tests/fixtures by relative path."""

    def read(name: str) -> str:
        return (FIXTURES / name).read_text(encoding="utf-8")

    return read
