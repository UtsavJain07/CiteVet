"""Fake sources for the pipeline tests: canned answers, and one log of every call made."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from fakes import FakeFetcher

from citevet.config import Settings
from citevet.models import Author, Reference, Work, WorkType
from citevet.sources import (
    ArxivSource,
    CrossrefSource,
    DataCiteSource,
    DblpSource,
    DoiOrgSource,
    OpenAlexSource,
    OpenLibrarySource,
    SemanticScholarSource,
    SourceSet,
)
from citevet.sources.base import SearchQuery
from citevet.text import split_display_name

Answer = Work | None | BaseException
Results = Sequence[Work] | BaseException | Callable[[SearchQuery], Awaitable[Sequence[Work]]]


class Fakes:
    """Builds fake sources that share one fetcher (for availability) and one call log."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.fetcher = FakeFetcher()
        self.log: list[tuple[str, str, str]] = []

    def calls(self, source: str | None = None) -> list[tuple[str, str]]:
        """``(method, argument)`` of every call, optionally for one source only."""
        return [(method, arg) for name, method, arg in self.log if source in (None, name)]

    def asked(self) -> list[str]:
        """Source names in the order they were asked about a reference, one entry per lookup or
        search; ``details`` calls on an accepted record are left out."""
        return [name for name, method, _ in self.log if method != "details"]


class _Canned:
    """Answers lookups from the tables given to the constructor and logs every call."""

    name: str

    def __init__(
        self,
        fakes: Fakes,
        *,
        dois: Mapping[str, Answer] | None = None,
        ids: Mapping[str, Answer] | None = None,
        isbns: Mapping[str, Answer] | None = None,
        registered: bool | BaseException = False,
        results: Results = (),
        details: Answer = None,
        batch_error: BaseException | None = None,
    ) -> None:
        super().__init__(fakes.fetcher, fakes.settings)  # type: ignore[call-arg]
        self._fakes = fakes
        self.dois = dict(dois or {})
        self.ids = dict(ids or {})
        self.isbns = dict(isbns or {})
        self.registered = registered
        self.results = results
        self.detailed = details
        self.batch_error = batch_error

    def _log(self, method: str, arg: str) -> None:
        self._fakes.log.append((self.name, method, arg))

    async def by_doi(self, doi: str) -> Work | None:
        self._log("by_doi", doi)
        return _answer(self.dois.get(doi))

    async def by_id(self, arxiv_id: str) -> Work | None:
        self._log("by_id", arxiv_id)
        return _answer(self.ids.get(arxiv_id))

    async def by_ids(self, ids: Sequence[str]) -> dict[str, Work]:
        self._log("by_ids", ",".join(ids))
        if self.batch_error is not None:
            raise self.batch_error
        found = {key: self.ids.get(key) for key in ids}
        return {key: work for key, work in found.items() if isinstance(work, Work)}

    async def by_isbn(self, isbn: str) -> Work | None:
        self._log("by_isbn", isbn)
        return _answer(self.isbns.get(isbn))

    async def exists(self, doi: str) -> bool:
        self._log("exists", doi)
        if isinstance(self.registered, BaseException):
            raise self.registered
        return self.registered

    async def search(self, query: SearchQuery, *, limit: int = 5) -> list[Work]:
        self._log("search", query.raw if self.name == "crossref" else query.title or query.raw)
        results = self.results
        if isinstance(results, BaseException):
            raise results
        if callable(results):
            return list(await results(query))[:limit]
        return list(results)[:limit]

    async def details(self, work: Work) -> Work:
        self._log("details", work.id)
        return _answer(self.detailed) or work


def _answer(answer: Answer) -> Work | None:
    if isinstance(answer, BaseException):
        raise answer
    return answer


class FakeCrossref(_Canned, CrossrefSource):
    pass


class FakeDataCite(_Canned, DataCiteSource):
    pass


class FakeDoiOrg(_Canned, DoiOrgSource):
    pass


class FakeOpenAlex(_Canned, OpenAlexSource):
    pass


class FakeSemanticScholar(_Canned, SemanticScholarSource):
    pass


class FakeArxiv(_Canned, ArxivSource):
    pass


class FakeOpenLibrary(_Canned, OpenLibrarySource):
    pass


class FakeDblp(_Canned, DblpSource):
    pass


def every_source(fakes: Fakes, **overrides: Any) -> SourceSet:
    """A source set with every source enabled and answering "nothing", except ``overrides``."""
    defaults = {
        "crossref": FakeCrossref,
        "datacite": FakeDataCite,
        "doiorg": FakeDoiOrg,
        "openalex": FakeOpenAlex,
        "semanticscholar": FakeSemanticScholar,
        "arxiv": FakeArxiv,
        "openlibrary": FakeOpenLibrary,
        "dblp": FakeDblp,
    }
    clients = {name: overrides.get(name, cls(fakes)) for name, cls in defaults.items()}
    return SourceSet(**clients)


# --- references and records ---------------------------------------------------------------------


def names(*display_names: str) -> list[Author]:
    authors = [split_display_name(name) for name in display_names]
    return [author for author in authors if author is not None]


def entry(
    key: str = "ref", *, entry_type: str = "article", index: int = 0, **fields: Any
) -> Reference:
    """A BibTeX-style reference; ``raw`` is a plausible source text for it."""
    shown = {
        name: " and ".join(map(str, value)) if name == "authors" else value
        for name, value in fields.items()
    }
    body = ", ".join(f"{name} = {{{value}}}" for name, value in shown.items())
    raw = f"@{entry_type}{{{key}, {body}}}"
    return Reference(id=key, index=index, raw=raw, key=key, entry_type=entry_type, **fields)


def record(
    title: str,
    *,
    source: str = "crossref",
    id: str | None = None,
    **fields: Any,
) -> Work:
    identifier = id or fields.get("doi") or fields.get("arxiv_id") or title
    return Work(source=source, id=identifier, title=title, **fields)


LECUN = names("Yann LeCun", "Yoshua Bengio", "Geoffrey Hinton")
NATURE_DOI = "10.1038/nature14539"
NATURE = record(
    "Deep learning",
    doi=NATURE_DOI,
    authors=LECUN,
    year=2015,
    years=[2015],
    venue="Nature",
    type=WorkType.ARTICLE,
)
VASWANI = names("Ashish Vaswani", "Noam Shazeer", "Niki Parmar")
ATTENTION_PREPRINT = record(
    "Attention Is All You Need",
    source="arxiv",
    arxiv_id="1706.03762",
    doi="10.48550/arxiv.1706.03762",
    authors=VASWANI,
    year=2017,
    years=[2017, 2023],
    venue="arXiv",
    type=WorkType.PREPRINT,
)
UNRELATED = record(
    "A survey of protein folding kinetics",
    doi="10.1000/unrelated",
    authors=names("Maria Garcia"),
    year=2011,
    years=[2011],
    venue="Journal of Molecular Biology",
    type=WorkType.ARTICLE,
)


def nature_entry(key: str = "lecun2015", **fields: Any) -> Reference:
    values: dict[str, Any] = {
        "title": "Deep learning",
        "authors": LECUN,
        "year": 2015,
        "venue": "Nature",
    }
    values.update(fields)
    return entry(key, **values)


async def later(delay: float, works: Sequence[Work]) -> Sequence[Work]:
    await asyncio.sleep(delay)
    return works
