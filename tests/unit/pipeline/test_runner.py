from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from datetime import timedelta

import pytest
from fakes import FakeFetcher
from unit.pipeline.doubles import (
    ATTENTION_PREPRINT,
    NATURE,
    NATURE_DOI,
    VASWANI,
    FakeArxiv,
    FakeCrossref,
    Fakes,
    entry,
    every_source,
    later,
    nature_entry,
)

from citevet import __version__
from citevet.config import Settings
from citevet.models import CheckResult, Flag, Reference, SourceStats, Verdict, Work
from citevet.net.http import HttpClient
from citevet.pipeline import runner
from citevet.pipeline.cascade import INTERNAL_ERROR
from citevet.pipeline.runner import run
from citevet.sources import SourceSet
from citevet.sources.base import SearchQuery


@pytest.fixture
def fakes(settings: Settings) -> Fakes:
    return Fakes(settings)


@pytest.fixture
def use_sources(monkeypatch: pytest.MonkeyPatch) -> Callable[[SourceSet], None]:
    """Make the runner check against the given fake sources."""

    def install(sources: SourceSet) -> None:
        monkeypatch.setattr(runner, "build_sources", lambda http, settings: sources)

    return install


def paper(key: str, title: str, index: int = 0, **fields: object) -> Reference:
    return entry(key, title=title, year=2020, index=index, **fields)


def web_page(key: str, index: int = 0) -> Reference:
    return entry(key, entry_type="online", title="Project home page", index=index)


async def test_results_keep_input_order_and_progress_comes_as_each_finishes(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    delays = {"A slow study of turtles": 0.05, "A quick study of hares": 0.0}

    async def search(query: SearchQuery) -> Sequence[Work]:
        return await later(delays[query.title or ""], [])

    use_sources(every_source(fakes, crossref=FakeCrossref(fakes, results=search)))
    refs = [
        paper("slow", "A slow study of turtles", 0),
        paper("fast", "A quick study of hares", 1),
        web_page("web", 2),
    ]
    progress: list[tuple[str, int, int]] = []

    report = await run(
        refs,
        settings=settings,
        http=fakes.fetcher,
        on_result=lambda result, done, total: progress.append((result.reference.id, done, total)),
    )

    assert [result.reference.id for result in report.results] == ["slow", "fast", "web"]
    assert [(done, total) for _, done, total in progress] == [(1, 3), (2, 3), (3, 3)]
    assert progress[-1][0] == "slow"
    assert sorted(key for key, _, _ in progress) == ["fast", "slow", "web"]


async def test_concurrency_follows_the_settings(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    in_flight = 0
    most = 0

    async def search(query: SearchQuery) -> Sequence[Work]:
        nonlocal in_flight, most
        in_flight += 1
        most = max(most, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return []

    use_sources(every_source(fakes, crossref=FakeCrossref(fakes, results=search)))
    refs = [paper(f"ref{n}", f"Independent study number {n}", n) for n in range(6)]

    report = await run(
        refs, settings=settings.model_copy(update={"concurrency": 2}), http=fakes.fetcher
    )

    assert most == 2
    assert len(report.results) == 6


async def test_arxiv_ids_are_fetched_in_one_batch(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    arxiv = FakeArxiv(fakes, ids={"1706.03762": ATTENTION_PREPRINT})
    use_sources(every_source(fakes, arxiv=arxiv))
    attention = {"title": "Attention Is All You Need", "authors": VASWANI, "year": 2017}
    refs = [
        entry("a", index=0, arxiv_id="1706.03762", **attention),
        entry("b", index=1, arxiv_id="1706.03762", **attention),
        web_page("c", 2),
    ]

    report = await run(refs, settings=settings, http=fakes.fetcher)

    assert fakes.log == [("arxiv", "by_ids", "1706.03762")]
    assert [result.verdict for result in report.results] == [
        Verdict.VERIFIED,
        Verdict.VERIFIED,
        Verdict.CANT_CHECK,
    ]
    assert report.results[1].flags == [Flag.DUPLICATE]
    assert report.results[1].duplicate_of == "a"


async def test_one_failing_entry_does_not_stop_the_run(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    async def search(query: SearchQuery) -> Sequence[Work]:
        if query.title == "Broken":
            raise KeyError("unexpected field")
        return [NATURE]

    use_sources(every_source(fakes, crossref=FakeCrossref(fakes, results=search)))
    refs = [paper("broken", "Broken", 0), nature_entry(index=1)]

    report = await run(refs, settings=settings, http=fakes.fetcher)

    assert [(r.verdict, r.summary) for r in report.results] == [
        (Verdict.INCOMPLETE, INTERNAL_ERROR),
        (Verdict.VERIFIED, f"Matches Crossref {NATURE_DOI}"),
    ]


class _StatsFetcher(FakeFetcher):
    def stats(self) -> dict[str, SourceStats]:
        return {"crossref": SourceStats(requests=3, cache_hits=1)}


async def test_report_describes_the_run(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    use_sources(every_source(fakes))

    report = await run(
        [web_page("web")],
        settings=settings,
        http=_StatsFetcher(),
        input_name="/home/someone/thesis/refs.bib",
        warnings=["line 3: entry has no key"],
    )

    assert report.version == __version__
    assert report.created_at.utcoffset() == timedelta(0)
    assert report.input == "refs.bib"
    assert report.warnings == ["line 3: entry has no key"]
    assert report.stats.references == 1
    assert report.stats.seconds >= 0
    assert report.stats.sources == {"crossref": SourceStats(requests=3, cache_hits=1)}


async def test_fetcher_without_statistics_reports_none(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    use_sources(every_source(fakes))

    report = await run([], settings=settings, http=fakes.fetcher)

    assert report.results == []
    assert report.stats.references == 0
    assert report.stats.sources == {}
    assert report.input is None


async def test_client_built_for_the_run_is_closed(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[HttpClient] = []
    original = HttpClient.aclose

    async def aclose(self: HttpClient) -> None:
        closed.append(self)
        await original(self)

    monkeypatch.setattr(HttpClient, "aclose", aclose)
    offline = settings.model_copy(update={"offline": True})

    report = await run([nature_entry()], settings=offline)

    assert len(closed) == 1
    [result] = report.results
    assert result.verdict is Verdict.INCOMPLETE
    assert result.summary.startswith("Couldn't reach Crossref (offline")
    assert "crossref" in report.stats.sources


async def test_fetcher_passed_in_is_left_open(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    class Unclosable(FakeFetcher):
        async def aclose(self) -> None:
            raise AssertionError("the caller's fetcher must stay open")

    use_sources(every_source(fakes))

    report = await run([web_page("web")], settings=settings, http=Unclosable())

    assert report.results[0].verdict is Verdict.CANT_CHECK


async def test_failing_callback_stops_the_run_and_cancels_the_rest(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    cancelled: list[str] = []

    async def search(query: SearchQuery) -> Sequence[Work]:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(query.title or "")
            raise
        return []

    use_sources(every_source(fakes, crossref=FakeCrossref(fakes, results=search)))
    refs = [web_page("web", 0), paper("slow", "A very slow search", 1)]

    def explode(result: CheckResult, done: int, total: int) -> None:
        raise ValueError("progress display failed")

    with pytest.raises(ValueError, match="progress display failed"):
        await asyncio.wait_for(
            run(refs, settings=settings, http=fakes.fetcher, on_result=explode), timeout=5
        )

    assert cancelled == ["A very slow search"]
