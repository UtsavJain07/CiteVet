"""The lookup cascade: how one reference is checked against the scholarly sources.

A reference is looked up by its identifiers first (DOI, then arXiv id, then a book's ISBN),
because a record fetched by identifier is cheap and almost always the cited work. Without an
accepted record, the sources are searched one after another until one returns a record that
passes verification. The order spends the scarce budgets last: Crossref answers searches freely,
Semantic Scholar's public pool is often throttled, OpenAlex allows about a hundred keyless
title searches a day, and arXiv throttles after a couple of dozen requests.

Every question to a source becomes an :class:`~citevet.models.Attempt`, including the ones
skipped because the source is known to be unavailable, so the verdict can say which sources
answered and which could not be reached. Source failures never escape :meth:`Cascade.check`.

With language-model help on, a reference that would end "not found" or "incomplete" gets a
last chance: the recovery agent (:mod:`citevet.agent.recover`) searches again as the model
directs, and a record it finds must pass the same verification as any other. Its searches are
recorded in the result's agent trace rather than as attempts, so a verdict without a match
still rests on the cascade's own questions.
"""

from __future__ import annotations

import contextvars
import functools
import logging
import time
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from citevet.agent.recover import RecoveryAgent
from citevet.config import SOURCE_LABELS, Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.extract.classify import Classification, Kind, classify
from citevet.ids import arxiv_id_from_doi, normalize_arxiv_id
from citevet.match.compare import ArxivCheck, DoiCheck, compare
from citevet.match.rank import is_preprint, rank
from citevet.match.score import DEFAULT, Thresholds, Verification, verify
from citevet.match.verdict import BROAD_SOURCES, REQUIRED_SOURCES, decide
from citevet.models import (
    Attempt,
    AttemptStatus,
    CheckResult,
    FieldName,
    Flag,
    Issue,
    Match,
    Reference,
    Severity,
    Verdict,
    Work,
)
from citevet.net.types import Expect, Fetcher, HttpResponse, Params
from citevet.pipeline.query import build_query, looks_like_preprint
from citevet.sources import SourceSet
from citevet.sources.base import SearchQuery, Source
from citevet.text import truncate

__all__ = ["INTERNAL_ERROR", "CacheTrackingFetcher", "Cascade", "Prefetched", "prefetch"]

logger = logging.getLogger(__name__)

SEARCH_LIMIT = 5
"""Candidates requested from each source searched."""
INTERNAL_ERROR = "Internal error while checking this entry"
DATACITE_PREFIXES: tuple[str, ...] = (
    "10.48550/",  # arXiv
    "10.5281/",  # Zenodo
    "10.6084/",  # figshare
    "10.5061/",  # Dryad
    "10.17605/",  # OSF
    "10.7910/",  # Harvard Dataverse
)
"""DOI prefixes registered with DataCite, which is asked before Crossref for them."""

_QUERY_CHARS = 300
_RECORDLESS_SOURCES = frozenset({"doiorg"})
"""Sources that hold no bibliographic records. doi.org only says whether a DOI is registered, so
"not found in doi.org" would mislead and it is left out of verdict summaries."""
_IDENTIFIER_NAMES = {"doi": "DOI", "arxiv_id": "arXiv id", "isbn": "ISBN"}
_REGISTERED_ELSEWHERE = (
    "The DOI is registered, but not with Crossref or DataCite, so its record could not be read."
)
_DIFFERENT_WORK = "resolves to a different work"
_TOO_LITTLE_TEXT = "There is too little text to search for."
_RECOVERABLE = frozenset({Verdict.NOT_FOUND, Verdict.INCOMPLETE})
"""Verdicts the recovery agent may still change. A reference that cannot be checked, or whose
kind of work the databases cover poorly, is not searched again."""
_BOOK_KINDS = frozenset({Kind.BOOK, Kind.CHAPTER})

_cache_hits: contextvars.ContextVar[list[bool] | None] = contextvars.ContextVar(
    "citevet_cache_hits", default=None
)
"""For the source call in progress: whether each response behind it came from the cache.

Every check runs in its own task, and each task works on a copy of the context, so concurrent
checks never see each other's list."""


class CacheTrackingFetcher(Fetcher):
    """A fetcher that passes every request on and notes whether its answer came from the cache.

    An attempt is marked ``cached`` when every response behind it was a cache hit. Build the
    sources over this wrapper to get that; with any other fetcher ``cached`` stays False.
    """

    def __init__(self, inner: Fetcher) -> None:
        self.inner = inner

    async def get(
        self,
        bucket: str,
        url: str,
        *,
        params: Params | None = None,
        headers: Mapping[str, str] | None = None,
        accept: Collection[int] = (200, 404),
        expect: Expect = "json",
        cache: bool = True,
        kind: Literal["lookup", "search"] = "lookup",
    ) -> HttpResponse:
        response = await self.inner.get(
            bucket,
            url,
            params=params,
            headers=headers,
            accept=accept,
            expect=expect,
            cache=cache,
            kind=kind,
        )
        return _noted(response)

    async def post_json(
        self,
        bucket: str,
        url: str,
        *,
        body: Any,
        params: Params | None = None,
        headers: Mapping[str, str] | None = None,
        accept: Collection[int] = (200, 404),
        expect: Expect = "json",
        cache: bool = True,
        kind: Literal["lookup", "search"] = "lookup",
    ) -> HttpResponse:
        response = await self.inner.post_json(
            bucket,
            url,
            body=body,
            params=params,
            headers=headers,
            accept=accept,
            expect=expect,
            cache=cache,
            kind=kind,
        )
        return _noted(response)

    def mark_unavailable(self, source: str, reason: str, *, seconds: float | None = None) -> None:
        self.inner.mark_unavailable(source, reason, seconds=seconds)

    def unavailable_reason(self, source: str) -> str | None:
        return self.inner.unavailable_reason(source)


def _noted(response: HttpResponse) -> HttpResponse:
    hits = _cache_hits.get()
    if hits is not None:
        hits.append(response.from_cache)
    return response


# --- asking a source -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Reply[T]:
    """A source's answer to one call."""

    value: T
    elapsed_ms: int
    cached: bool


@dataclass(frozen=True, slots=True)
class _Failure:
    """A call that got no answer: the source failed, or was skipped as unavailable."""

    status: AttemptStatus
    detail: str
    elapsed_ms: int = 0


async def _ask[T](source: Source, call: Callable[[], Awaitable[T]]) -> _Reply[T] | _Failure:
    """Run ``call`` against ``source``, turning source errors into a :class:`_Failure`.

    A source the fetcher already knows to be unavailable is not asked at all.
    """
    reason = source.http.unavailable_reason(source.name)
    if reason is not None:
        return _Failure(AttemptStatus.UNAVAILABLE, reason)
    hits: list[bool] = []
    token = _cache_hits.set(hits)
    started = time.perf_counter()
    try:
        value = await call()
    except SourceUnavailable as exc:
        return _Failure(AttemptStatus.UNAVAILABLE, exc.message, _elapsed_ms(started))
    except SourceError as exc:
        return _Failure(AttemptStatus.ERROR, exc.message, _elapsed_ms(started))
    finally:
        _cache_hits.reset(token)
    return _Reply(value, _elapsed_ms(started), bool(hits) and all(hits))


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _failed(source: str, method: str, query: str | None, failure: _Failure) -> Attempt:
    return Attempt(
        source=source,
        method=method,
        status=failure.status,
        query=query,
        detail=failure.detail,
        elapsed_ms=failure.elapsed_ms,
    )


def _answered(
    source: str,
    method: str,
    query: str | None,
    reply: _Reply[Any],
    status: AttemptStatus,
    *,
    candidates: int = 0,
    detail: str | None = None,
) -> Attempt:
    return Attempt(
        source=source,
        method=method,
        status=status,
        query=query,
        candidates=candidates,
        detail=detail,
        cached=reply.cached,
        elapsed_ms=reply.elapsed_ms,
    )


# --- arXiv prefetch ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Prefetched:
    """arXiv records for a whole input, fetched in one batched request before the checks run."""

    arxiv: Mapping[str, Work] = field(default_factory=dict)
    """Records by normalised arXiv id. A requested id that is missing is unknown to arXiv."""
    arxiv_failure: Attempt | None = None
    """The failed attempt when the batch could not be fetched; every reference with an arXiv id
    gets a copy."""
    arxiv_requested: frozenset[str] = frozenset()
    """The ids the batch asked for. A reference whose id is not here is looked up on its own."""
    arxiv_elapsed_ms: int = 0
    arxiv_cached: bool = False


def _arxiv_key(ref: Reference) -> str | None:
    return normalize_arxiv_id(ref.arxiv_id) if ref.arxiv_id else None


async def prefetch(sources: SourceSet, refs: Iterable[Reference]) -> Prefetched:
    """Fetch the arXiv record of every arXiv id in ``refs`` with one batched call.

    Never raises for source failures: they are returned as :attr:`Prefetched.arxiv_failure`.
    """
    arxiv = sources.arxiv
    ids = list(dict.fromkeys(key for ref in refs if (key := _arxiv_key(ref)) is not None))
    if arxiv is None or not ids:
        return Prefetched()
    requested = frozenset(ids)
    outcome = await _ask(arxiv, functools.partial(arxiv.by_ids, ids))
    if isinstance(outcome, _Failure):
        logger.info("arXiv lookup of %d id(s) failed: %s", len(ids), outcome.detail)
        failure = _failed(arxiv.name, "arxiv_id", None, outcome)
        return Prefetched(arxiv_failure=failure, arxiv_requested=requested)
    logger.debug("arXiv knows %d of %d requested id(s)", len(outcome.value), len(ids))
    return Prefetched(
        arxiv=outcome.value,
        arxiv_requested=requested,
        arxiv_elapsed_ms=outcome.elapsed_ms,
        arxiv_cached=outcome.cached,
    )


# --- one check --------------------------------------------------------------------------------


@dataclass
class _Lookup:
    """What one check has learned so far."""

    ref: Reference
    attempts: list[Attempt] = field(default_factory=list)
    match: Match | None = None
    versions: list[Work] = field(default_factory=list)
    """Other accepted records of the cited work: the preprint, the conference version."""
    doi_check: DoiCheck | None = None
    arxiv_check: ArxivCheck | None = None
    registered_without_record: bool = False
    """doi.org knows the cited DOI, but neither Crossref nor DataCite has its record."""
    untitled_method: str | None = None
    """The identifier whose record could not be compared because the entry has no title."""
    unsearchable: bool = False
    """The reference has no title and too few letters to search for."""

    @property
    def comparable(self) -> bool:
        """Whether a failed verification proves the record is another work.

        A BibTeX entry without a title can only be verified through its raw source text, which
        rarely contains the record's title, so a failure there proves nothing. A reference
        taken from text is the reference as printed, so the title is in it.
        """
        return bool(self.ref.title) or not self.ref.entry_type

    def accept(self, work: Work, method: str, verification: Verification) -> None:
        """Take ``work`` as the match, or as another version when a match is already known."""
        if self.match is not None:
            self.versions.append(work)
            return
        self.match = Match(
            work=work,
            method=method,
            title_score=verification.title_score,
            author_match=verification.author_match,
        )


_VERSION_FIELDS = frozenset({FieldName.YEAR, FieldName.VENUE, FieldName.AUTHORS, FieldName.TITLE})
"""Fields that can legitimately differ between versions of one work (preprint, proceedings,
journal extension, reprint), so a major issue in one of them is worth a second opinion."""


def _differs_by_version(issues: Iterable[Issue]) -> bool:
    return any(
        issue.severity is Severity.MAJOR and issue.field in _VERSION_FIELDS for issue in issues
    )


@dataclass
class _Candidate:
    """A record accepted from one source's search results, with how well it fits the citation."""

    work: Work
    verification: Verification
    others: list[Work]
    """Other accepted records from the same results."""
    issues: list[Issue]
    order: int

    def preference(self, ref: Reference) -> tuple[int, int, int, int]:
        major = sum(1 for issue in self.issues if issue.severity is Severity.MAJOR)
        minor = len(self.issues) - major
        return (major, minor, _year_gap(ref, self.work), self.order)


def _year_gap(ref: Reference, work: Work) -> int:
    years = set(work.years)
    if work.year is not None:
        years.add(work.year)
    if ref.year is None or not years:
        return 0
    return min(abs(ref.year - year) for year in years)


class Cascade:
    """Checks references one at a time against a set of sources.

    ``thresholds`` decides which records are accepted, both for identifier lookups and for
    search results. ``recovery`` is the recovery agent, when language-model help is on; it
    searches again for references the lookups did not find.
    """

    def __init__(
        self,
        sources: SourceSet,
        settings: Settings,
        thresholds: Thresholds = DEFAULT,
        *,
        recovery: RecoveryAgent | None = None,
    ) -> None:
        self.sources = sources
        self.settings = settings
        self.thresholds = thresholds
        self.recovery = recovery

    async def check(self, ref: Reference, prefetched: Prefetched | None = None) -> CheckResult:
        """Look ``ref`` up and decide its verdict.

        ``prefetched`` holds the arXiv records of the whole input (see :func:`prefetch`);
        without it, an arXiv id is looked up on its own. Never raises for source failures, and
        an unexpected error becomes an "incomplete" result so that a run can go on.
        """
        lookup = _Lookup(ref)
        try:
            return await self._check(lookup, prefetched or Prefetched())
        except Exception:
            logger.exception("Internal error while checking %s", ref.id)
            return CheckResult(
                reference=ref,
                verdict=Verdict.INCOMPLETE,
                summary=INTERNAL_ERROR,
                attempts=list(lookup.attempts),
            )

    async def _check(self, lookup: _Lookup, prefetched: Prefetched) -> CheckResult:
        ref = lookup.ref
        classification = classify(ref)
        if not classification.checkable:
            verdict, summary = decide(
                checkable=False,
                low_coverage=classification.low_coverage,
                reason=classification.reason,
                match=None,
                issues=(),
                attempts=(),
            )
            return CheckResult(reference=ref, verdict=verdict, summary=summary)
        if ref.doi:
            await self._lookup_doi(lookup, ref.doi)
        arxiv_id = _arxiv_key(ref)
        if arxiv_id is not None:
            await self._lookup_arxiv(lookup, arxiv_id, prefetched)
        # A chapter's or a paper's ISBN is its volume's, whose title is never the cited one.
        if ref.isbn and lookup.match is None and classification.kind is Kind.BOOK:
            await self._lookup_isbn(lookup, ref.isbn)
        if lookup.match is None and lookup.untitled_method is None:
            if self.settings.lookup == "identifiers":
                if not lookup.attempts:
                    return _without_identifier(ref)
            else:
                query = build_query(ref)
                if query is None:
                    lookup.unsearchable = True
                else:
                    await self._search(lookup, query, classification)
        return await self._recover(lookup, classification, self._result(lookup, classification))

    # --- identifiers ---------------------------------------------------------------------------

    def _doi_sources(self, doi: str) -> list[Source]:
        crossref, datacite = self.sources.crossref, self.sources.datacite
        order = (datacite, crossref) if doi.startswith(DATACITE_PREFIXES) else (crossref, datacite)
        return [source for source in order if source is not None]

    async def _lookup_doi(self, lookup: _Lookup, doi: str) -> None:
        """Crossref and DataCite until one has the record; doi.org when neither has."""
        record: Work | None = None
        asked = failed = False
        for source in self._doi_sources(doi):
            asked = True
            outcome = await _ask(source, functools.partial(source.by_doi, doi))
            if isinstance(outcome, _Failure):
                lookup.attempts.append(_failed(source.name, "doi", doi, outcome))
                failed = True
                continue
            if outcome.value is None:
                lookup.attempts.append(
                    _answered(
                        source.name,
                        "doi",
                        doi,
                        outcome,
                        AttemptStatus.NO_MATCH,
                        detail="no record for this DOI",
                    )
                )
                continue
            record = outcome.value
            self._identified(lookup, source.name, "doi", doi, outcome, record)
            break
        registered = True if record is not None else await self._registered(lookup, doi)
        lookup.doi_check = DoiCheck(cited=doi, registered=registered, resolved_to=record)
        # Only an answer of "no record" from each agency shows the record is held elsewhere; a
        # failed lookup leaves open that it is with the agency that failed.
        lookup.registered_without_record = (
            record is None and registered is True and asked and not failed
        )

    async def _registered(self, lookup: _Lookup, doi: str) -> bool | None:
        """Whether doi.org knows ``doi``; ``None`` when it is disabled or did not answer."""
        doiorg = self.sources.doiorg
        if doiorg is None:
            return None
        outcome = await _ask(doiorg, functools.partial(doiorg.exists, doi))
        if isinstance(outcome, _Failure):
            lookup.attempts.append(_failed(doiorg.name, "doi", doi, outcome))
            return None
        detail = "the DOI is registered" if outcome.value else "the DOI is not registered"
        lookup.attempts.append(
            _answered(doiorg.name, "doi", doi, outcome, AttemptStatus.NO_MATCH, detail=detail)
        )
        return outcome.value

    async def _lookup_arxiv(self, lookup: _Lookup, arxiv_id: str, prefetched: Prefetched) -> None:
        arxiv = self.sources.arxiv
        if arxiv is None:
            return
        outcome: _Reply[Work | None] | _Failure
        if arxiv_id in prefetched.arxiv_requested:
            if prefetched.arxiv_failure is not None:
                lookup.attempts.append(
                    prefetched.arxiv_failure.model_copy(update={"query": arxiv_id})
                )
                return
            outcome = _Reply(
                prefetched.arxiv.get(arxiv_id),
                prefetched.arxiv_elapsed_ms,
                prefetched.arxiv_cached,
            )
        else:
            outcome = await _ask(arxiv, functools.partial(arxiv.by_id, arxiv_id))
            if isinstance(outcome, _Failure):
                lookup.attempts.append(_failed(arxiv.name, "arxiv_id", arxiv_id, outcome))
                return
        record = outcome.value
        if record is None:
            lookup.attempts.append(
                _answered(
                    arxiv.name,
                    "arxiv_id",
                    arxiv_id,
                    outcome,
                    AttemptStatus.NO_MATCH,
                    detail="arXiv has no paper with this id",
                )
            )
            lookup.arxiv_check = ArxivCheck(cited=arxiv_id, exists=False)
            return
        self._identified(lookup, arxiv.name, "arxiv_id", arxiv_id, outcome, record)
        lookup.arxiv_check = ArxivCheck(cited=arxiv_id, resolved_to=record, exists=True)

    async def _lookup_isbn(self, lookup: _Lookup, isbn: str) -> None:
        openlibrary = self.sources.openlibrary
        if openlibrary is None:
            return
        outcome = await _ask(openlibrary, functools.partial(openlibrary.by_isbn, isbn))
        if isinstance(outcome, _Failure):
            lookup.attempts.append(_failed(openlibrary.name, "isbn", isbn, outcome))
            return
        if outcome.value is None:
            lookup.attempts.append(
                _answered(
                    openlibrary.name,
                    "isbn",
                    isbn,
                    outcome,
                    AttemptStatus.NO_MATCH,
                    detail="no record for this ISBN",
                )
            )
            return
        self._identified(lookup, openlibrary.name, "isbn", isbn, outcome, outcome.value)

    def _identified(
        self,
        lookup: _Lookup,
        source: str,
        method: str,
        query: str,
        reply: _Reply[Any],
        record: Work,
    ) -> None:
        """Verify a record fetched by a cited identifier and record the attempt."""
        verification = verify(lookup.ref, record, via_identifier=True, thresholds=self.thresholds)
        if verification.accepted:
            lookup.attempts.append(
                _answered(source, method, query, reply, AttemptStatus.MATCH, candidates=1)
            )
            lookup.accept(record, method, verification)
            return
        logger.debug("%s %s of %s rejected: %s", source, method, lookup.ref.id, verification.reason)
        if lookup.comparable:
            detail = _DIFFERENT_WORK
        else:
            detail = "the entry has no title to compare with this record"
            lookup.untitled_method = lookup.untitled_method or method
        lookup.attempts.append(
            _answered(
                source, method, query, reply, AttemptStatus.NO_MATCH, candidates=1, detail=detail
            )
        )

    # --- search --------------------------------------------------------------------------------

    def _search_order(self, *, preprint: bool, book: bool) -> list[Source]:
        """Crossref, Open Library for books, Semantic Scholar, OpenAlex, arXiv, DBLP.

        arXiv moves up to second place for a citation of a preprint.
        """
        sources = self.sources
        order: list[Source | None] = [sources.crossref]
        if book:
            order.append(sources.openlibrary)
        if preprint:
            order.append(sources.arxiv)
        order += [sources.semanticscholar, sources.openalex]
        if not preprint:
            order.append(sources.arxiv)
        order.append(sources.dblp)
        return [source for source in order if source is not None]

    async def _search(
        self, lookup: _Lookup, query: SearchQuery, classification: Classification
    ) -> None:
        """Search the sources in order until one returns a record that fits the citation.

        A reference without a title that gives its volume, first page and year is looked up in
        OpenAlex by those numbers, and not searched for in Semantic Scholar, whose word search
        has nothing to match in it.

        The first record that passes verification usually ends the search. When it disagrees
        with the citation on a field that differs between versions of a work (year, venue,
        authors), the remaining sources are asked too: a search can surface a reprint, a journal
        extension or a third-party re-deposit before the version that was cited. Among every
        accepted record, the one with the fewest major issues, then the fewest minor issues,
        then the closest year is kept, and the others become versions.
        """
        preprint = looks_like_preprint(lookup.ref)
        book = classification.kind in _BOOK_KINDS
        broad_answered = False
        candidates: list[_Candidate] = []
        for source in self._search_order(preprint=preprint, book=book):
            if source.name == "openalex" and query.title is None and not query.located:
                # OpenAlex's full-text search needs every term of a raw string to match. A work
                # located by its volume, first page and year is looked up by those instead.
                continue
            if source.name == "semanticscholar" and query.located:
                # Its search matches words, and a reference printed without a title has none to
                # match: finding nothing there would pass for an answer that the work is
                # missing. OpenAlex looks such a work up by its numbers.
                continue
            if source.name == "arxiv" and not preprint and broad_answered:
                # Semantic Scholar and OpenAlex both index arXiv fully; it is only a fallback.
                continue
            text = _query_text(source.name, query)
            outcome = await _ask(
                source, functools.partial(source.search, query, limit=SEARCH_LIMIT)
            )
            if isinstance(outcome, _Failure):
                lookup.attempts.append(_failed(source.name, "search", text, outcome))
                continue
            broad_answered = broad_answered or source.name in BROAD_SOURCES
            works = outcome.value
            ranked = rank(lookup.ref, works, thresholds=self.thresholds)
            status = AttemptStatus.MATCH if ranked else AttemptStatus.NO_MATCH
            lookup.attempts.append(
                _answered(source.name, "search", text, outcome, status, candidates=len(works))
            )
            if not ranked:
                continue
            best, verification = ranked[0]
            best = await _details(source, best)
            others = [work for work, _ in ranked[1:]]
            issues = compare(
                lookup.ref,
                best,
                versions=others,
                doi_check=lookup.doi_check,
                arxiv_check=lookup.arxiv_check,
            )
            candidates.append(_Candidate(best, verification, others, issues, len(candidates)))
            if not _differs_by_version(issues):
                break
        if not candidates:
            return
        chosen = min(candidates, key=lambda candidate: candidate.preference(lookup.ref))
        lookup.accept(chosen.work, "search", chosen.verification)
        lookup.versions.extend(chosen.others)
        for candidate in candidates:
            if candidate is not chosen:
                lookup.versions.append(candidate.work)
                lookup.versions.extend(candidate.others)

    # --- recovery --------------------------------------------------------------------------

    async def _recover(
        self, lookup: _Lookup, classification: Classification, result: CheckResult
    ) -> CheckResult:
        """Let the recovery agent search again for a reference nothing matched.

        Only "not found" and "incomplete" results are searched again, and only after a full
        lookup: an entry whose identifier points at a record it cannot be compared with is
        left alone. A record the agent finds becomes the match (method ``agent``) and the
        verdict is decided again from it; otherwise the summary says how many more searches
        found nothing. Either way the agent's steps go into the result.
        """
        agent = self.recovery
        if (
            agent is None
            or result.match is not None
            or result.verdict not in _RECOVERABLE
            or lookup.untitled_method is not None
            or self.settings.lookup != "full"
            or agent.unavailable_reason is not None
        ):
            return result
        recovery = await agent.recover(lookup.ref, list(lookup.attempts))
        if recovery.work is not None and recovery.verification is not None:
            lookup.accept(recovery.work, "agent", recovery.verification)
            lookup.versions.extend(recovery.versions)
            result = self._result(lookup, classification)
        elif recovery.searches:
            more = (
                "1 more search" if recovery.searches == 1 else f"{recovery.searches} more searches"
            )
            summary = f"{result.summary}; {more} by the recovery agent found no match"
            result = result.model_copy(update={"summary": summary})
        return result.model_copy(update={"agent_trace": recovery.trace})

    # --- verdict ---------------------------------------------------------------------------

    def _result(self, lookup: _Lookup, classification: Classification) -> CheckResult:
        ref, match = lookup.ref, lookup.match
        if match is not None:
            issues = compare(
                ref,
                match.work,
                versions=lookup.versions,
                doi_check=lookup.doi_check,
                arxiv_check=lookup.arxiv_check,
            )
        else:
            issues = _standalone_issues(ref, lookup)
        checkable = True
        low_coverage, reason = classification.low_coverage, classification.reason
        if match is None and lookup.untitled_method is not None:
            identifier = _IDENTIFIER_NAMES.get(lookup.untitled_method, "identifier")
            checkable = False
            reason = f"There is no title to compare with the record its {identifier} points to."
        elif match is None and lookup.registered_without_record:
            low_coverage, reason = True, _REGISTERED_ELSEWHERE
        elif match is None and lookup.unsearchable and not lookup.attempts:
            checkable, reason = False, _TOO_LITTLE_TEXT
        verdict, summary = decide(
            checkable=checkable,
            low_coverage=low_coverage,
            reason=reason,
            match=match,
            issues=issues,
            attempts=[a for a in lookup.attempts if a.source not in _RECORDLESS_SOURCES],
            required=_required_sources(lookup),
        )
        if (
            verdict is Verdict.MISMATCH
            and match is not None
            and match.method == "search"
            and _differs_by_version(issues)
        ):
            unreached = _unreached_broad_sources(lookup.attempts)
            if unreached:
                summary += f" ({unreached} couldn't be reached to look for another version)"
        flags, published, suggested = _flags(ref, match, lookup.versions)
        return CheckResult(
            reference=ref,
            verdict=verdict,
            summary=summary,
            match=match,
            issues=issues,
            flags=flags,
            attempts=lookup.attempts,
            suggested_doi=suggested,
            published_version=published,
        )


def _unreached_broad_sources(attempts: Sequence[Attempt]) -> str | None:
    """The broad indexes that failed, in the order they were asked ("Semantic Scholar and
    OpenAlex"), or ``None`` when each of them answered or was not asked."""
    matched = {a.source for a in attempts if a.status is AttemptStatus.MATCH}
    failed = [
        a.source
        for a in attempts
        if a.source in BROAD_SOURCES
        and a.status in (AttemptStatus.ERROR, AttemptStatus.UNAVAILABLE)
        and a.source not in matched
    ]
    labels = [SOURCE_LABELS.get(name, name) for name in dict.fromkeys(failed)]
    return " and ".join(labels) if labels else None


def _without_identifier(ref: Reference) -> CheckResult:
    """The result for an entry with nothing to look up when searching is turned off."""
    return CheckResult(
        reference=ref,
        verdict=Verdict.CANT_CHECK,
        summary="No DOI, arXiv id or ISBN to look up, and searching is turned off",
    )


def _required_sources(lookup: _Lookup) -> tuple[str, ...]:
    """Sources that must answer before "not found" can be said.

    Besides Crossref: arXiv for a cited arXiv id, because only arXiv can say an id does not
    exist and very recent preprints are often missing from the broad indexes; and DataCite for a
    cited DOI whose record was not found, unless doi.org has said the DOI is not registered,
    because the record may be one DataCite holds.
    """
    required = list(REQUIRED_SOURCES)
    if lookup.ref.arxiv_id:
        required.append("arxiv")
    doi_check = lookup.doi_check
    if (
        doi_check is not None
        and doi_check.resolved_to is None
        and doi_check.registered is not False
    ):
        required.append("datacite")
    return tuple(required)


def _query_text(source: str, query: SearchQuery) -> str:
    """What a source was asked, for the attempt list: Crossref gets the bibliographic string,
    and OpenAlex the volume, first page and year of a work they locate."""
    if source == "openalex" and query.located and query.year is not None:
        years = f"{query.year - 1}–{query.year + 1}"
        return f"volume {query.volume}, first page {query.first_page}, {years}"
    text = query.raw if source == "crossref" else (query.title or query.raw)
    return truncate(text, _QUERY_CHARS)


async def _details(source: Source, work: Work) -> Work:
    """The fuller record of a search match; the search record when the source cannot say more."""
    try:
        return await source.details(work)
    except SourceError as exc:
        logger.debug("keeping the search record of %s %s: %s", source.name, work.id, exc)
        return work


def _describe(work: Work) -> str:
    return truncate(work.full_title or work.title or work.id, 80)


def _standalone_issues(ref: Reference, lookup: _Lookup) -> list[Issue]:
    """Identifier problems that stand without a matched record.

    An unregistered DOI, an unknown arXiv id, or an identifier whose record is another work.
    The wording follows :func:`citevet.match.compare.compare`.
    """
    issues: list[Issue] = []
    doi_check, arxiv_check = lookup.doi_check, lookup.arxiv_check
    if ref.doi and doi_check is not None:
        if doi_check.registered is False:
            message = f"DOI {ref.doi} is not registered"
            issues.append(_major(FieldName.DOI, message, ref.doi))
        elif doi_check.resolved_to is not None and lookup.comparable:
            other = doi_check.resolved_to
            message = f"DOI {ref.doi} belongs to another work: {_describe(other)}"
            issues.append(_major(FieldName.DOI, message, ref.doi, other.doi))
    if ref.arxiv_id and arxiv_check is not None:
        if arxiv_check.exists is False:
            message = f"arXiv id {ref.arxiv_id} does not exist"
            issues.append(_major(FieldName.ARXIV_ID, message, ref.arxiv_id))
        elif arxiv_check.resolved_to is not None and lookup.comparable:
            other = arxiv_check.resolved_to
            message = f"arXiv id {ref.arxiv_id} belongs to another work: {_describe(other)}"
            issues.append(_major(FieldName.ARXIV_ID, message, ref.arxiv_id, other.arxiv_id))
    return issues


def _major(field: FieldName, message: str, cited: str, found: str | None = None) -> Issue:
    return Issue(field=field, severity=Severity.MAJOR, message=message, cited=cited, found=found)


def _flags(
    ref: Reference, match: Match | None, versions: Sequence[Work]
) -> tuple[list[Flag], str | None, str | None]:
    """Flags for a matched reference, with the published-version DOI and the suggested DOI."""
    if match is None:
        return [], None, None
    work = match.work
    flags: list[Flag] = []
    if work.is_retracted:
        flags.append(Flag.RETRACTED)
    cited_doi = ref.doi.lower() if ref.doi else None
    published = _published_doi(work, versions) if looks_like_preprint(ref) else None
    if published is not None and published != cited_doi:
        flags.append(Flag.PUBLISHED_VERSION)
    else:
        published = None
    suggested: str | None = None
    # A citation of a preprint should not be given its journal version's DOI: that DOI is
    # reported as the published version instead.
    if not ref.doi and _plain_doi(work.doi) and work.doi != published:
        suggested = work.doi
        flags.append(Flag.DOI_SUGGESTED)
    return flags, published, suggested


def _plain_doi(doi: str | None) -> str | None:
    """``doi`` unless it is one of the DOIs arXiv registers for its preprints."""
    return doi if doi and arxiv_id_from_doi(doi) is None else None


def _published_doi(work: Work, versions: Sequence[Work]) -> str | None:
    """The DOI of the version of record: a preprint's recorded journal DOI, or the DOI of an
    accepted record that is not a preprint. The matched record is consulted first."""
    for record in (work, *versions):
        candidate = record.published_doi or (None if is_preprint(record) else record.doi)
        if _plain_doi(candidate):
            return candidate
    return None
