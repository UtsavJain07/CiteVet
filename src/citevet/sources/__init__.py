"""Clients for the scholarly sources CiteVet consults, and the set of them one run uses."""

from __future__ import annotations

from dataclasses import dataclass

from citevet.config import Settings
from citevet.net.types import Fetcher
from citevet.sources.arxiv import ArxivSource
from citevet.sources.base import SearchQuery, Source
from citevet.sources.crossref import CrossrefSource
from citevet.sources.datacite import DataCiteSource
from citevet.sources.dblp import DblpSource
from citevet.sources.doiorg import DoiOrgSource
from citevet.sources.openalex import OpenAlexSource
from citevet.sources.openlibrary import OpenLibrarySource
from citevet.sources.semanticscholar import SemanticScholarSource

__all__ = [
    "ArxivSource",
    "CrossrefSource",
    "DataCiteSource",
    "DblpSource",
    "DoiOrgSource",
    "OpenAlexSource",
    "OpenLibrarySource",
    "SearchQuery",
    "SemanticScholarSource",
    "Source",
    "SourceSet",
    "build_sources",
]


@dataclass(frozen=True, slots=True)
class SourceSet:
    """One client per source enabled for a run; ``None`` for each source the settings leave out."""

    crossref: CrossrefSource | None = None
    datacite: DataCiteSource | None = None
    doiorg: DoiOrgSource | None = None
    openalex: OpenAlexSource | None = None
    semanticscholar: SemanticScholarSource | None = None
    arxiv: ArxivSource | None = None
    openlibrary: OpenLibrarySource | None = None
    dblp: DblpSource | None = None

    def enabled(self) -> list[Source]:
        """The enabled clients, in the order of :data:`citevet.config.ALL_SOURCES`."""
        clients: tuple[Source | None, ...] = (
            self.crossref,
            self.datacite,
            self.doiorg,
            self.openalex,
            self.semanticscholar,
            self.arxiv,
            self.openlibrary,
            self.dblp,
        )
        return [client for client in clients if client is not None]

    def get(self, name: str) -> Source | None:
        """The enabled client called ``name``, or ``None``."""
        return next((client for client in self.enabled() if client.name == name), None)


def _client[S: Source](cls: type[S], http: Fetcher, settings: Settings) -> S | None:
    return cls(http, settings) if settings.source_enabled(cls.name) else None


def build_sources(http: Fetcher, settings: Settings) -> SourceSet:
    """A client for every source enabled in ``settings.sources``, all sharing ``http``."""
    return SourceSet(
        crossref=_client(CrossrefSource, http, settings),
        datacite=_client(DataCiteSource, http, settings),
        doiorg=_client(DoiOrgSource, http, settings),
        openalex=_client(OpenAlexSource, http, settings),
        semanticscholar=_client(SemanticScholarSource, http, settings),
        arxiv=_client(ArxivSource, http, settings),
        openlibrary=_client(OpenLibrarySource, http, settings),
        dblp=_client(DblpSource, http, settings),
    )
