"""arXiv client: batched lookups by identifier and title search over the export API.

arXiv asks for at most one request every three seconds, which the HTTP layer enforces. Answers are
Atom feeds parsed with the standard library; its expat parser refuses entity-expansion attacks and
never fetches external entities.

How the API behaves with ``id_list``:

- Unknown but well-formed identifiers are left out of the feed silently (HTTP 200).
- A malformed identifier makes arXiv reject the whole request with HTTP 400 and a single error
  entry naming it, such as ``.../api/errors#incorrect_id_format_for_notanid``.
- Entries come back in arXiv's order, not the order requested, and ``max_results`` defaults to 10
  even for identifier lists.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence

from citevet.errors import SourceError
from citevet.ids import arxiv_doi, find_doi, normalize_arxiv_id
from citevet.models import Author, Work, WorkType
from citevet.sources.base import SearchQuery, Source
from citevet.text import collapse_ws, split_display_name

logger = logging.getLogger(__name__)

NAME = "arxiv"
API_URL = "https://export.arxiv.org/api/query"
ABS_URL = "https://arxiv.org/abs/"
MAX_BATCH = 100
MAX_QUERY_WORDS = 8

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"
_ERROR_MARKER = "/api/errors#"
_BAD_ID_CODE = "incorrect_id_format_for_"
_WORD_RE = re.compile(r"[^\W_]+")
# Common English stopwords plus arXiv's boolean operators, which must never appear as terms.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "andnot", "are", "as", "at", "be", "but", "by", "for", "from", "if",
        "in", "into", "is", "it", "its", "no", "not", "of", "on", "or", "our", "such", "that",
        "the", "their", "then", "there", "these", "they", "this", "to", "via", "was", "we",
        "will", "with", "you", "your",
    }
)  # fmt: skip


def parse_feed(text: str) -> list[Work]:
    """Every paper in an Atom feed from the arXiv API, in feed order; error entries are skipped."""
    works: list[Work] = []
    for entry in _feed_root(text).findall(f"{_ATOM}entry"):
        work = parse_work(entry)
        if work is not None:
            works.append(work)
    return works


def parse_work(entry: ET.Element) -> Work | None:
    """Normalise one Atom ``<entry>``; ``None`` for error entries and entries without a title."""
    entry_id = _child_text(entry, f"{_ATOM}id")
    if entry_id is None or _ERROR_MARKER in entry_id:
        return None
    arxiv_id = normalize_arxiv_id(entry_id)
    title = _child_text(entry, f"{_ATOM}title")
    if arxiv_id is None or title is None:
        return None
    published = _year(_child_text(entry, f"{_ATOM}published"))
    updated = _year(_child_text(entry, f"{_ATOM}updated"))
    journal_doi = _child_text(entry, f"{_ARXIV}doi")
    return Work(
        source=NAME,
        id=arxiv_id,
        url=ABS_URL + arxiv_id,
        title=title,
        authors=_authors(entry),
        # A citation of an arXiv paper normally gives the year of its first version.
        year=published if published is not None else updated,
        years=sorted({year for year in (published, updated) if year is not None}),
        venue="arXiv",
        doi=arxiv_doi(arxiv_id),
        arxiv_id=arxiv_id,
        type=WorkType.PREPRINT,
        published_doi=find_doi(journal_doi) if journal_doi else None,
    )


def parse_errors(text: str) -> list[tuple[str, str]]:
    """``(code, message)`` for each error entry in a feed.

    For example ``("incorrect_id_format_for_notanid", "incorrect id format for notanid")``.
    """
    errors: list[tuple[str, str]] = []
    for entry in _feed_root(text).findall(f"{_ATOM}entry"):
        entry_id = _child_text(entry, f"{_ATOM}id") or ""
        if _ERROR_MARKER in entry_id:
            code = entry_id.split(_ERROR_MARKER, 1)[1]
            errors.append((code, _child_text(entry, f"{_ATOM}summary") or code))
    return errors


def significant_words(text: str, limit: int = MAX_QUERY_WORDS) -> list[str]:
    """The first ``limit`` distinct words of ``text`` worth requiring in an arXiv query.

    Stopwords, single letters and bare numbers are skipped, and so are words with non-ASCII
    characters: arXiv may spell a title in plain ASCII or TeX ("Renyi", "16x16"), so a decoded
    "Rényi" or "16×16" in the citation would make the whole query miss.
    """
    words: list[str] = []
    seen: set[str] = set()
    for word in _WORD_RE.findall(text):
        lowered = word.lower()
        if (
            not word.isascii()
            or len(word) < 2
            or word.isdigit()
            or lowered in _STOPWORDS
            or lowered in seen
        ):
            continue
        seen.add(lowered)
        words.append(word)
        if len(words) == limit:
            break
    return words


def search_query(query: SearchQuery) -> str | None:
    """The ``search_query`` for a reference: each significant title word required (``ti:``).

    An exact phrase (``ti:"..."``) ranks exact titles slightly higher, but it misses any title
    whose decoded LaTeX differs from arXiv's spelling, which requiring individual words survives.
    Without a title, words from the raw reference may match any field (``all:``). Returns
    ``None`` when nothing is worth searching for.
    """
    field, text = ("ti", query.title) if query.title else ("all", query.raw)
    words = significant_words(text)
    if not words:
        return None
    return " AND ".join(f"{field}:{word}" for word in words)


class ArxivSource(Source):
    """arXiv: lookups by identifier, in batches, and title search. DOIs are not supported."""

    name = NAME
    supports_search = True

    async def by_ids(self, ids: Sequence[str]) -> dict[str, Work]:
        """Records for ``ids``, keyed by normalised identifier; unknown ids are simply absent.

        Identifiers are normalised and deduplicated, then requested up to 100 at a time.
        Invalid ones are never sent, because a single malformed identifier makes arXiv reject
        the whole batch.
        """
        wanted = _unique_ids([ids] if isinstance(ids, str) else ids)
        found: dict[str, Work] = {}
        for start in range(0, len(wanted), MAX_BATCH):
            await self._fetch_batch(wanted[start : start + MAX_BATCH], found)
        return found

    async def by_id(self, arxiv_id: str) -> Work | None:
        """The record for one identifier, or ``None`` if arXiv does not hold it."""
        normalized = normalize_arxiv_id(arxiv_id)
        if normalized is None:
            logger.debug("not looking up %r: not an arXiv identifier", arxiv_id)
            return None
        return (await self.by_ids([normalized])).get(normalized)

    async def search(self, query: SearchQuery, *, limit: int = 5) -> list[Work]:
        """Up to ``limit`` papers whose titles contain the reference's significant words."""
        text = search_query(query)
        if text is None or limit < 1:
            return []
        response = await self.http.get(
            NAME,
            API_URL,
            params={"search_query": text, "max_results": limit},
            accept=(200,),
            expect="xml",
            kind="search",
        )
        return parse_feed(response.text)[:limit]

    async def _fetch_batch(self, batch: list[str], found: dict[str, Work]) -> None:
        # A batch answer leaves unknown identifiers out instead of saying they are missing, so it
        # is cached as briefly as a search: an identifier can appear in arXiv later.
        response = await self.http.get(
            NAME,
            API_URL,
            params={"id_list": ",".join(batch), "max_results": len(batch)},
            accept=(200, 400),
            expect="xml",
            kind="search",
        )
        if response.status != 400:
            for work in parse_feed(response.text):
                found[work.id] = work
            return
        errors = parse_errors(response.text)
        rejected = {
            code.removeprefix(_BAD_ID_CODE) for code, _ in errors if code.startswith(_BAD_ID_CODE)
        }
        if not rejected:
            detail = errors[0][1] if errors else "HTTP 400"
            raise SourceError(NAME, f"request rejected: {detail}")
        logger.debug("arXiv rejected identifier(s): %s", ", ".join(sorted(rejected)))
        if len(batch) == 1:
            return
        remaining = [arxiv_id for arxiv_id in batch if arxiv_id not in rejected]
        if len(remaining) < len(batch):
            if remaining:
                await self._fetch_batch(remaining, found)
            return
        # The rejected identifier is spelled differently from anything sent: halve the batch
        # until it is isolated.
        middle = len(batch) // 2
        await self._fetch_batch(batch[:middle], found)
        await self._fetch_batch(batch[middle:], found)


def _feed_root(text: str) -> ET.Element:
    try:
        root = ET.fromstring(text)  # noqa: S314 - stdlib expat refuses entity expansion
    except ET.ParseError as exc:
        raise SourceError(NAME, "unexpected response shape") from exc
    if root.tag != f"{_ATOM}feed":
        raise SourceError(NAME, "unexpected response shape")
    return root


def _child_text(element: ET.Element, tag: str) -> str | None:
    text = element.findtext(tag)
    if not text:
        return None
    return collapse_ws(text) or None


def _year(timestamp: str | None) -> int | None:
    """The year of an Atom timestamp such as ``2017-06-12T17:57:34Z``."""
    if timestamp and len(timestamp) >= 4 and timestamp[:4].isdigit():
        return int(timestamp[:4])
    return None


def _authors(entry: ET.Element) -> list[Author]:
    authors: list[Author] = []
    for element in entry.findall(f"{_ATOM}author/{_ATOM}name"):
        author = split_display_name(element.text or "")
        if author is not None:
            authors.append(author)
    return authors


def _unique_ids(ids: Sequence[str]) -> list[str]:
    """Normalised identifiers in first-seen order, without duplicates or invalid values."""
    unique: dict[str, None] = {}
    for value in ids:
        normalized = normalize_arxiv_id(value)
        if normalized is None:
            logger.debug("skipping %r: not an arXiv identifier", value)
        else:
            unique.setdefault(normalized, None)
    return list(unique)
