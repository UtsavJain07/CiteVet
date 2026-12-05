from __future__ import annotations

import re
from pathlib import Path

import pytest
from fakes import FakeFetcher

from citevet import api
from citevet.config import Settings
from citevet.errors import InputError
from citevet.models import CheckResult, Verdict

WEB_PAGES = """@online{pytorch,
  title   = {PyTorch documentation},
  url     = {https://pytorch.org/docs/stable/},
  urldate = {2024-05-01}
}

@online{pytorch,
  title   = {PyTorch documentation, again},
  url     = {https://pytorch.org/},
  urldate = {2024-05-01}
}

@article{broken
  title = {Unfinished,
"""
BROKEN_ONLY = "@article{broken\n  title = {Unfinished,\n"


async def test_text_is_checked_and_reading_problems_become_warnings(settings: Settings) -> None:
    seen: list[tuple[str, int, int]] = []
    fetcher = FakeFetcher()

    report = await api.acheck_bib_text(
        WEB_PAGES,
        settings=settings,
        input_name="/home/someone/paper/refs.bib",
        on_result=lambda result, done, total: seen.append((result.reference.id, done, total)),
        http=fetcher,
    )

    assert [result.reference.id for result in report.results] == ["pytorch", "pytorch#2"]
    assert {result.verdict for result in report.results} == {Verdict.CANT_CHECK}
    assert report.results[0].reference.location is not None
    assert report.results[0].reference.location.file == "refs.bib"
    assert report.input == "refs.bib"
    assert report.warnings == [
        "line 7: The key 'pytorch' is used more than once (first on line 1); "
        "this copy is checked as 'pytorch#2'.",
        "line 13: Could not read @article entry 'broken': the citation key is not followed by "
        "a comma; it was skipped.",
    ]
    assert sorted(done for _, done, _ in seen) == [1, 2]
    assert fetcher.calls == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param("no entries here", "no references found in notes.bib", id="empty"),
        pytest.param(
            BROKEN_ONLY,
            "no references found in notes.bib (line 1: Could not read @article entry 'broken'",
            id="all-broken",
        ),
    ],
)
async def test_text_without_entries_is_an_input_error(
    settings: Settings, text: str, message: str
) -> None:
    with pytest.raises(InputError) as raised:
        await api.acheck_bib_text(text, settings=settings, input_name="notes.bib")

    assert str(raised.value).startswith(message)


async def test_unnamed_text_without_entries(settings: Settings) -> None:
    with pytest.raises(InputError, match=r"^no references found in the input$"):
        await api.acheck_bib_text("", settings=settings)


async def test_path_is_read_and_checked(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    path.write_text(WEB_PAGES, encoding="utf-8")

    report = await api.acheck_path(path, settings=settings, http=FakeFetcher())

    assert report.input == "refs.bib"
    assert len(report.results) == 2
    assert len(report.warnings) == 2


@pytest.mark.parametrize("name", ["paper.pdf", "refs.txt", "refs"])
async def test_only_bib_files_are_accepted(settings: Settings, tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text(WEB_PAGES, encoding="utf-8")

    with pytest.raises(InputError, match=rf"Cannot check {re.escape(name)}: only \.bib files"):
        await api.acheck_path(path, settings=settings)


async def test_suffix_check_ignores_case(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "REFS.BIB"
    path.write_text(WEB_PAGES, encoding="utf-8")

    report = await api.acheck_path(str(path), settings=settings, http=FakeFetcher())

    assert report.input == "REFS.BIB"


async def test_missing_file_is_an_input_error(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(InputError, match=r"Cannot read missing\.bib"):
        await api.acheck_path(tmp_path / "missing.bib", settings=settings)


async def test_file_without_entries_is_an_input_error(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "empty.bib"
    path.write_text("% nothing yet\n", encoding="utf-8")

    with pytest.raises(InputError, match=r"^no references found in empty\.bib$"):
        await api.acheck_path(path, settings=settings)


def test_blocking_wrappers(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    path.write_text(WEB_PAGES, encoding="utf-8")
    seen: list[CheckResult] = []

    from_text = api.check_bib_text(WEB_PAGES, settings=settings, input_name="refs.bib")
    from_path = api.check_path(
        path, settings=settings, on_result=lambda result, done, total: seen.append(result)
    )

    assert [r.verdict for r in from_text.results] == [Verdict.CANT_CHECK, Verdict.CANT_CHECK]
    assert [r.reference.id for r in from_path.results] == ["pytorch", "pytorch#2"]
    assert len(seen) == 2
