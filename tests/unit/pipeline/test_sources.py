from __future__ import annotations

from fakes import FakeFetcher

from citevet.config import ALL_SOURCES, Settings
from citevet.sources import (
    ArxivSource,
    CrossrefSource,
    DblpSource,
    SourceSet,
    build_sources,
)


def test_every_source_is_built_by_default(settings: Settings) -> None:
    fetcher = FakeFetcher()

    sources = build_sources(fetcher, settings)

    assert [source.name for source in sources.enabled()] == list(ALL_SOURCES)
    assert all(source.http is fetcher for source in sources.enabled())
    assert all(source.settings is settings for source in sources.enabled())
    assert isinstance(sources.crossref, CrossrefSource)
    assert isinstance(sources.arxiv, ArxivSource)


def test_sources_left_out_of_the_settings_are_none(settings: Settings) -> None:
    chosen = settings.model_copy(update={"sources": ("dblp", "crossref")})

    sources = build_sources(FakeFetcher(), chosen)

    assert [source.name for source in sources.enabled()] == ["crossref", "dblp"]
    assert sources.openalex is None
    assert sources.semanticscholar is None
    assert isinstance(sources.dblp, DblpSource)


def test_get_finds_enabled_sources_by_name(settings: Settings) -> None:
    sources = build_sources(FakeFetcher(), settings.model_copy(update={"sources": ("arxiv",)}))

    assert isinstance(sources.get("arxiv"), ArxivSource)
    assert sources.get("crossref") is None
    assert sources.get("nonsense") is None
    assert SourceSet().enabled() == []
