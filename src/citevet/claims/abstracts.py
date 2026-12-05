"""The abstracts of matched works, for checking what citing sentences say about them.

An abstract is taken from the first source that has one:

1. arXiv's summary, for a work with an arXiv identifier. Identifiers are looked up in batches of
   up to :data:`ARXIV_BATCH`, one request per batch, since arXiv asks for few requests.
2. OpenAlex's ``abstract_inverted_index``, turned back into text, from a single-work lookup by
   OpenAlex id or DOI. Lookups draw nothing from OpenAlex's daily search budget.
3. Crossref's ``abstract`` from the DOI lookup, without its JATS markup. The request is the one
   the reference check makes, so the HTTP cache usually answers it.
4. Semantic Scholar's ``abstract``, by paper id, DOI or arXiv identifier.

Every request goes through the run's fetcher: answers are cached, each source keeps to its rate
limit, and a source that is turned off or unavailable is skipped. A source that fails is skipped
for that work, and nothing here raises for source failures. Text too short to be an abstract
("No abstract available.") counts as none, and a long abstract is cut at a sentence end before
:data:`MAX_ABSTRACT_CHARS`.
"""

from __future__ import annotations

import asyncio
import html
import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from citevet.config import Settings
from citevet.errors import SourceError
from citevet.ids import normalize_arxiv_id, normalize_doi
from citevet.models import Work
from citevet.net.types import Fetcher, HttpResponse, ParamValue
from citevet.text import strip_markup

__all__ = [
    "ARXIV_BATCH",
    "MAX_ABSTRACT_CHARS",
    "MIN_ABSTRACT_WORDS",
    "Abstract",
    "AbstractFinder",
    "abstract_from_inverted_index",
    "clean_abstract",
    "cut_abstract",
    "find_abstracts",
    "parse_arxiv_summaries",
    "parse_crossref_abstract",
    "parse_openalex_abstract",
    "parse_semanticscholar_abstract",
]

logger = logging.getLogger(__name__)

ARXIV_BATCH = 100
"""Most identifiers in one arXiv request."""
MAX_ABSTRACT_CHARS = 3000
"""Longest abstract kept, in characters; abstracts run 1,000 to 2,000."""
MIN_ABSTRACT_WORDS = 20
"""Fewer words than this is a placeholder or a fragment, not an abstract."""

ARXIV_URL = "https://export.arxiv.org/api/query"
OPENALEX_URL = "https://api.openalex.org/works"
CROSSREF_URL = "https://api.crossref.org/works"
SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper"

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV_ERROR = "/api/errors#"
_ARXIV_DOI_PREFIX = "10.48550/"
"""arXiv's own DOIs, registered with DataCite: Crossref holds no record for them."""
_OPENALEX_ID_RE = re.compile(r"W\d+")
_MAX_POSITION = 5000
"""Positions in an inverted index beyond this are ignored: no abstract has that many words."""
_BLOCK_TAG_RE = re.compile(
    r"</?(?:jats:)?(?:p|sec|title|list|list-item|label|break|br|abstract|trans-abstract)\b"
    r"[^<>]*>",
    re.IGNORECASE,
)
"""Tags that separate blocks of text, replaced by a space so paragraphs do not run together."""
_HEADING_RE = re.compile(r"^(?i:abstract)\s*[:.\-–—]?\s*(?=[A-Z0-9(\"“])")
"""A leading "Abstract" heading, which JATS and some deposits put before the text."""
_SENTENCE_END_RE = re.compile(r"[.!?][\"”')\]]?\s")


@dataclass(frozen=True, slots=True)
class Abstract:
    """An abstract and the source it came from."""

    text: str
    source: str
    """``arxiv``, ``openalex``, ``crossref`` or ``semanticscholar``, or the source of the
    matched record when the record carried its abstract."""


def clean_abstract(text: str) -> str | None:
    """``text`` as one line of plain text, or ``None`` when it is too short to be an abstract.

    Markup is removed (block tags become spaces, so paragraphs stay apart), entities decoded,
    whitespace collapsed and a leading "Abstract" heading dropped. Text longer than
    :data:`MAX_ABSTRACT_CHARS` is cut at the last sentence end before the limit.
    """
    for _ in range(3):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    plain = strip_markup(_BLOCK_TAG_RE.sub(" ", text))
    plain = _HEADING_RE.sub("", plain).strip()
    if len(plain.split()) < MIN_ABSTRACT_WORDS:
        return None
    return cut_abstract(plain)


def cut_abstract(text: str) -> str:
    """``text`` cut at the last sentence end before :data:`MAX_ABSTRACT_CHARS` (at a space when
    no sentence ends in its second half); shorter text is returned as it is."""
    if len(text) <= MAX_ABSTRACT_CHARS:
        return text
    head = text[: MAX_ABSTRACT_CHARS + 1]
    ends = [match.end() for match in _SENTENCE_END_RE.finditer(head)]
    if ends and ends[-1] > MAX_ABSTRACT_CHARS // 2:
        return head[: ends[-1]].strip()
    return head[:MAX_ABSTRACT_CHARS].rsplit(" ", 1)[0]


def parse_arxiv_summaries(text: str) -> dict[str, str]:
    """The abstracts in an arXiv Atom feed, keyed by normalised identifier (no version).

    Error entries, entries without an identifier and summaries too short to be abstracts are
    left out. Raises :class:`~citevet.errors.SourceError` for a body that is not an Atom feed.
    """
    try:
        root = ET.fromstring(text)  # noqa: S314 - stdlib expat refuses entity expansion
    except ET.ParseError as exc:
        raise SourceError("arxiv", "unexpected response shape") from exc
    if root.tag != f"{_ATOM}feed":
        raise SourceError("arxiv", "unexpected response shape")
    summaries: dict[str, str] = {}
    for entry in root.findall(f"{_ATOM}entry"):
        entry_id = entry.findtext(f"{_ATOM}id") or ""
        if _ARXIV_ERROR in entry_id:
            continue
        arxiv_id = normalize_arxiv_id(entry_id.strip())
        summary = clean_abstract(entry.findtext(f"{_ATOM}summary") or "")
        if arxiv_id is not None and summary is not None:
            summaries.setdefault(arxiv_id, summary)
    return summaries


def abstract_from_inverted_index(index: Any) -> str | None:
    """The text of an OpenAlex ``abstract_inverted_index`` (each word mapped to its positions),
    or ``None`` when it is missing, malformed or too short to be an abstract."""
    if not isinstance(index, Mapping):
        return None
    words: dict[int, str] = {}
    for word, positions in index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        for position in positions:
            if (
                isinstance(position, int)
                and not isinstance(position, bool)
                and 0 <= position <= _MAX_POSITION
            ):
                words.setdefault(position, word)
    if not words:
        return None
    return clean_abstract(" ".join(words[position] for position in sorted(words)))


def parse_openalex_abstract(payload: Any) -> str | None:
    """The abstract in an OpenAlex work, or ``None``."""
    if not isinstance(payload, Mapping):
        raise SourceError("openalex", "unexpected response shape")
    return abstract_from_inverted_index(payload.get("abstract_inverted_index"))


def parse_crossref_abstract(payload: Any) -> str | None:
    """The abstract in a Crossref ``GET /works/{doi}`` body, without JATS markup, or ``None``."""
    message = payload.get("message") if isinstance(payload, Mapping) else None
    if not isinstance(message, Mapping):
        raise SourceError("crossref", "unexpected response shape")
    abstract = message.get("abstract")
    return clean_abstract(abstract) if isinstance(abstract, str) else None


def parse_semanticscholar_abstract(payload: Any) -> str | None:
    """The abstract in a Semantic Scholar paper object, or ``None``."""
    if not isinstance(payload, Mapping):
        raise SourceError("semanticscholar", "unexpected response shape")
    abstract = payload.get("abstract")
    return clean_abstract(abstract) if isinstance(abstract, str) else None


def _json(response: HttpResponse, source: str) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError(source, "unexpected response shape") from exc


_Step = Callable[[Work], Awaitable[str | None]]


class AbstractFinder:
    """Finds the abstracts of matched works through one run's fetcher.

    Call :meth:`prefetch` with every work first, so that arXiv identifiers are looked up in
    batches, then :meth:`find` for each work.
    """

    def __init__(self, http: Fetcher, settings: Settings) -> None:
        self._http = http
        self._settings = settings
        self._summaries: dict[str, str] = {}
        self._asked_arxiv: set[str] = set()

    async def prefetch(self, works: Iterable[Work]) -> None:
        """Look up the arXiv summaries of ``works`` in as few requests as possible."""
        ids = [
            arxiv_id
            for arxiv_id in dict.fromkeys(_arxiv_id(work) for work in works)
            if arxiv_id is not None and arxiv_id not in self._asked_arxiv
        ]
        if not ids or not self._usable("arxiv"):
            return
        for start in range(0, len(ids), ARXIV_BATCH):
            await self._arxiv_batch(ids[start : start + ARXIV_BATCH])

    async def find(self, work: Work) -> Abstract | None:
        """The abstract of ``work`` from the first source that has one, or ``None``."""
        if work.abstract:
            own = clean_abstract(work.abstract)
            if own is not None:
                return Abstract(own, work.source)
        steps: tuple[tuple[str, _Step], ...] = (
            ("arxiv", self._from_arxiv),
            ("openalex", self._from_openalex),
            ("crossref", self._from_crossref),
            ("semanticscholar", self._from_semanticscholar),
        )
        for source, step in steps:
            if not self._usable(source):
                continue
            try:
                text = await step(work)
            except SourceError as exc:
                logger.debug("no abstract from %s for %s: %s", source, work.id, exc.message)
                continue
            if text is not None:
                logger.debug("abstract of %s from %s (%d characters)", work.id, source, len(text))
                return Abstract(text, source)
        return None

    def _usable(self, source: str) -> bool:
        return (
            self._settings.source_enabled(source) and self._http.unavailable_reason(source) is None
        )

    # --- the sources ----------------------------------------------------------------------

    async def _arxiv_batch(self, ids: Sequence[str]) -> None:
        self._asked_arxiv.update(ids)
        try:
            response = await self._http.get(
                "arxiv",
                ARXIV_URL,
                params={"id_list": ",".join(ids), "max_results": len(ids)},
                accept=(200, 400),
                expect="xml",
                kind="search",
            )
            if response.status != 200:
                logger.debug("arXiv refused a batch of %d identifier(s)", len(ids))
                return
            self._summaries.update(parse_arxiv_summaries(response.text))
        except SourceError as exc:
            logger.debug("arXiv summaries of %d identifier(s) failed: %s", len(ids), exc.message)

    async def _from_arxiv(self, work: Work) -> str | None:
        arxiv_id = _arxiv_id(work)
        if arxiv_id is None:
            return None
        if arxiv_id not in self._asked_arxiv:
            await self._arxiv_batch([arxiv_id])
        return self._summaries.get(arxiv_id)

    async def _from_openalex(self, work: Work) -> str | None:
        if work.source == "openalex" and _OPENALEX_ID_RE.fullmatch(work.id):
            url = f"{OPENALEX_URL}/{work.id}"
        else:
            doi = _doi(work.doi)
            if doi is None:
                return None
            url = f"{OPENALEX_URL}/doi:{quote(doi)}"
        params: dict[str, ParamValue] = {"select": "id,abstract_inverted_index"}
        key = self._settings.openalex_api_key
        if key is not None:
            params["api_key"] = key.get_secret_value()
        response = await self._http.get("openalex.lookup", url, params=params, accept=(200, 404))
        if response.status == 404:
            return None
        return parse_openalex_abstract(_json(response, "openalex"))

    async def _from_crossref(self, work: Work) -> str | None:
        email = self._settings.contact_email
        params: dict[str, ParamValue] = {"mailto": email} if email else {}
        for doi in _crossref_dois(work):
            # The same request as the reference check's DOI lookup, so usually a cache hit.
            response = await self._http.get(
                "crossref.lookup", f"{CROSSREF_URL}/{quote(doi)}", params=params, accept=(200, 404)
            )
            if response.status == 404:
                continue
            abstract = parse_crossref_abstract(_json(response, "crossref"))
            if abstract is not None:
                return abstract
        return None

    async def _from_semanticscholar(self, work: Work) -> str | None:
        paper = _semanticscholar_id(work)
        if paper is None:
            return None
        key = self._settings.semantic_scholar_api_key
        headers = {"x-api-key": key.get_secret_value()} if key is not None else {}
        response = await self._http.get(
            "semanticscholar",
            f"{SEMANTIC_SCHOLAR_URL}/{quote(paper, safe=':/')}",
            params={"fields": "abstract"},
            headers=headers,
            accept=(200, 404),
        )
        if response.status == 404:
            return None
        return parse_semanticscholar_abstract(_json(response, "semanticscholar"))


def _arxiv_id(work: Work) -> str | None:
    return normalize_arxiv_id(work.arxiv_id) if work.arxiv_id else None


def _doi(value: str | None) -> str | None:
    return normalize_doi(value) if value else None


def _crossref_dois(work: Work) -> list[str]:
    """The work's DOI and its published version's, without arXiv DOIs, which Crossref lacks."""
    dois = [_doi(work.doi), _doi(work.published_doi)]
    return [
        doi
        for doi in dict.fromkeys(dois)
        if doi is not None and not doi.startswith(_ARXIV_DOI_PREFIX)
    ]


def _semanticscholar_id(work: Work) -> str | None:
    """How Semantic Scholar names the work: its own id, else ``DOI:...``, else ``ARXIV:...``."""
    if work.source == "semanticscholar" and work.id:
        return work.id
    doi = _doi(work.doi)
    if doi is not None and not doi.startswith(_ARXIV_DOI_PREFIX):
        return f"DOI:{doi}"
    arxiv_id = _arxiv_id(work)
    return f"ARXIV:{arxiv_id}" if arxiv_id is not None else None


async def find_abstracts(
    works: Sequence[Work], http: Fetcher, settings: Settings, *, concurrency: int = 4
) -> list[Abstract | None]:
    """The abstract of each of ``works`` (``None`` where no source has one), in order."""
    finder = AbstractFinder(http, settings)
    await finder.prefetch(works)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def find(work: Work) -> Abstract | None:
        async with semaphore:
            return await finder.find(work)

    return list(await asyncio.gather(*(find(work) for work in works)))
