"""Fixtures for the web app tests. Without the web extra installed, only the test that the
rest of the package works without it is collected."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

from citevet.config import Settings

WEB_EXTRA = all(
    importlib.util.find_spec(name) for name in ("fastapi", "jinja2", "python_multipart")
)
ALWAYS = "test_optional_extra.py"


def pytest_ignore_collect(collection_path: Path) -> bool | None:
    if WEB_EXTRA or collection_path.name == ALWAYS or collection_path.suffix != ".py":
        return None
    return True


@pytest.fixture(autouse=True)
def _no_web_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The developer's own CITEVET_WEB_* variables must not change the limits under test."""
    for name in list(os.environ):
        if name.startswith("CITEVET_WEB_"):
            monkeypatch.delenv(name)


@pytest.fixture
def core(settings: Settings) -> Settings:
    """Check settings without credentials or language-model key, cache under the test's
    directory."""
    return settings


@pytest.fixture
def real_worker() -> None:
    """Read references in a worker process, as the app does, instead of in the test's own."""


@pytest.fixture(autouse=True)
def _read_in_process(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """References are read in this process, unless the test asks for :func:`real_worker`:
    starting a worker for every check would slow the tests down."""
    if not WEB_EXTRA or "real_worker" in request.fixturenames:
        return
    from unit.web.support import read_inline

    from citevet.web import jobs

    monkeypatch.setattr(jobs, "extract", read_inline)
