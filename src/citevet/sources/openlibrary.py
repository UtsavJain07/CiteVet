"""Open Library client: book lookup by ISBN and search by title and author.

Open Library holds books, not articles, so it is not a core source. How its APIs answer:

- ``/api/books`` keys its result by the bibkey requested and answers ``{}`` for an unknown ISBN.
- ``search.json`` matches ``title`` against the main title only, since subtitles are a separate
  field: a "Title: Subtitle" query finds nothing, so the client searches with the main title.
- ``publish_year`` lists the year of every edition, unsorted. ``first_publish_year`` can predate the
  real first edition when one catalogue record is wrong, so matching should consider every year.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from citevet.errors import SourceError
from citevet.ids import normalize_isbn
from citevet.models import Author, Work, WorkType
from citevet.net.types import HttpResponse, ParamValue
from citevet.sources.base import SearchQuery, Source
from citevet.text import collapse_ws, split_display_name, strip_markup

logger = logging.getLogger(__name__)

NAME = "openlibrary"
BASE_URL = "https://openlibrary.org"
BOOKS_URL = f"{BASE_URL}/api/books"
SEARCH_URL = f"{BASE_URL}/search.json"
SEARCH_FIELDS = (
    "key,title,subtitle,author_name,first_publish_year,publish_year,isbn,publisher,edition_count"
)
MAX_ISBNS = 10
MAX_QUERY_CHARS = 300

_YEAR_RE = re.compile(r"(?<!\d)(1[4-9]\d\d|20\d\d)(?!\d)")


def parse_edition(record: Any) -> Work | None:
    """Normalise one ``/api/books`` record (``jscmd=data``); ``None`` when it has no title."""
    if not isinstance(record, dict):
        raise SourceError(NAME, "unexpected response shape")
    title = _title(record.get("title"))
    if title is None:
        return None
    key = _text(record.get("key"))
    identifiers = _object(record.get("identifiers"))
    isbns = _isbns(_strings(identifiers.get("isbn_13")) + _strings(identifiers.get("isbn_10")))
    fallback_ids = _strings(identifiers.get("openlibrary")) + isbns
    work_id = _ol_id(key) or (fallback_ids[0] if fallback_ids else None)
    if work_id is None:
        return None
    year = _year_in(_text(record.get("publish_date")))
    names = [_text(_object(item).get("name")) for item in _list(record.get("authors"))]
    publishers = [_text(_object(item).get("name")) for item in _list(record.get("publishers"))]
    return Work(
        source=NAME,
        id=work_id,
        url=_page_url(key, record.get("url")),
        title=title,
        subtitle=_title(record.get("subtitle")),
        authors=book_authors([name for name in names if name]),
        year=year,
        years=[year] if year is not None else [],
        publisher=next((name for name in publishers if name), None),
        isbns=isbns,
        type=WorkType.BOOK,
    )


def parse_work(doc: Any) -> Work | None:
    """Normalise one ``search.json`` document: an Open Library work with all its editions.

    ``year`` is the first publication year; ``years`` holds every edition's year.
    """
    if not isinstance(doc, dict):
        raise SourceError(NAME, "unexpected response shape")
    title = _title(doc.get("title"))
    key = _text(doc.get("key"))
    work_id = _ol_id(key)
    if title is None or key is None or work_id is None:
        return None
    first_year = _year_number(doc.get("first_publish_year"))
    years = {_year_number(value) for value in _list(doc.get("publish_year"))}
    years.add(first_year)
    known_years = sorted(year for year in years if year is not None)
    publishers = _strings(doc.get("publisher"))
    return Work(
        source=NAME,
        id=work_id,
        url=BASE_URL + key if key.startswith("/") else None,
        title=title,
        subtitle=_title(doc.get("subtitle")),
        authors=book_authors(_strings(doc.get("author_name"))),
        year=first_year if first_year is not None else next(iter(known_years), None),
        years=known_years,
        publisher=publishers[0] if publishers else None,
        isbns=_isbns(_strings(doc.get("isbn")))[:MAX_ISBNS],
        type=WorkType.BOOK,
    )


def parse_search(payload: Any) -> list[Work]:
    """The works in a ``search.json`` response, in Open Library's order."""
    if not isinstance(payload, dict) or not isinstance(payload.get("docs"), list):
        raise SourceError(NAME, "unexpected response shape")
    works: list[Work] = []
    for doc in payload["docs"]:
        work = parse_work(doc)
        if work is not None:
            works.append(work)
    return works


def book_authors(names: list[str]) -> list[Author]:
    """Authors from catalogue name strings.

    A few records pack several people into one string, either separated by semicolons or as
    ``"Goodfellow, Ian, Bengio, Yoshua, Courville, Aaron"``; those are split into one author per
    person so that co-authors are not reported missing.
    """
    authors: list[Author] = []
    for name in names:
        for part in name.split(";"):
            authors.extend(_packed_names(part))
    return authors


def main_title(title: str) -> str:
    """The part of a cited title before its subtitle, which is what ``search.json`` matches."""
    head, colon, _ = title.partition(":")
    head = collapse_ws(head)
    return head if colon and len(head) >= 3 else collapse_ws(title)


class OpenLibrarySource(Source):
    """Open Library: books by ISBN and by title and author."""

    name = NAME
    core = False
    supports_search = True

    async def by_isbn(self, isbn: str) -> Work | None:
        """The edition registered under ``isbn`` (ISBN-10 or ISBN-13), or ``None``."""
        normalized = normalize_isbn(isbn)
        if normalized is None:
            logger.debug("not looking up %r: not a valid ISBN", isbn)
            return None
        bibkey = f"ISBN:{normalized}"
        # An unknown ISBN is answered with 200 and an empty object, like a search that found
        # nothing, so the answer is cached as briefly as one.
        response = await self.http.get(
            NAME,
            BOOKS_URL,
            params={"bibkeys": bibkey, "format": "json", "jscmd": "data"},
            accept=(200,),
            kind="search",
        )
        payload = _json(response)
        if not isinstance(payload, dict):
            raise SourceError(NAME, "unexpected response shape")
        record = payload.get(bibkey)
        return None if record is None else parse_edition(record)

    async def search(self, query: SearchQuery, *, limit: int = 5) -> list[Work]:
        """Up to ``limit`` works matching the main title and first cited author."""
        if limit < 1:
            return []
        params: dict[str, ParamValue] = {"limit": limit, "fields": SEARCH_FIELDS}
        if query.title:
            params["title"] = main_title(query.title)
            if query.authors:
                params["author"] = query.authors[0]
        else:
            text = _clip(query.raw, MAX_QUERY_CHARS)
            if not text:
                return []
            params["q"] = text
        response = await self.http.get(
            NAME, SEARCH_URL, params=params, accept=(200,), kind="search"
        )
        return parse_search(_json(response))[:limit]


def _json(response: HttpResponse) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError(NAME, "unexpected response shape") from exc


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _text(value: Any) -> str | None:
    """A non-empty, whitespace-collapsed string, or ``None``."""
    if isinstance(value, str):
        return collapse_ws(value) or None
    return None


def _strings(value: Any) -> list[str]:
    return [text for text in (_text(item) for item in _list(value)) if text]


def _title(value: Any) -> str | None:
    text = _text(value)
    if text is None:
        return None
    return strip_markup(text) or None


def _year_number(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 1000 <= value <= 9999:
        return int(value)
    return None


def _year_in(text: str | None) -> int | None:
    """The first plausible year in a free-form date such as ``3 January 2017`` or ``c1995``."""
    match = _YEAR_RE.search(text) if text else None
    return int(match.group(1)) if match else None


def _isbns(values: list[str]) -> list[str]:
    """Valid ISBNs as ISBN-13, deduplicated, in the order given."""
    unique: dict[str, None] = {}
    for value in values:
        isbn = normalize_isbn(value)
        if isbn is not None:
            unique.setdefault(isbn, None)
    return list(unique)


def _ol_id(key: str | None) -> str | None:
    """``/works/OL3259254W`` → ``OL3259254W``."""
    if not key:
        return None
    return key.rstrip("/").rsplit("/", 1)[-1] or None


def _page_url(key: str | None, url: Any) -> str | None:
    if key and key.startswith("/"):
        return BASE_URL + key
    text = _text(url)
    return text.replace("http://", "https://", 1) if text else None


def _packed_names(name: str) -> list[Author]:
    parts = [part.strip() for part in name.split(",")]
    # Parts without letters are life dates, as in "Kuhn, Thomas S., 1922-1996".
    named = [part for part in parts if any(char.isalpha() for char in part)]
    if len(named) >= 4 and len(named) % 2 == 0:
        pairs = zip(named[::2], named[1::2], strict=True)
        return [Author(family=family, given=given) for family, given in pairs]
    author = split_display_name(", ".join(named))
    return [author] if author is not None else []


def _clip(text: str, limit: int) -> str:
    """Collapse whitespace and cut ``text`` to at most ``limit`` characters at a word boundary."""
    text = collapse_ws(text)
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    return cut[:space] if space > limit // 2 else cut
