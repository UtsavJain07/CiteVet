"""What the sources are asked when a reference has to be found by searching."""

from __future__ import annotations

import re

from citevet.extract.rules import first_page
from citevet.match.authors import is_truncation_marker
from citevet.match.rank import cites_preprint
from citevet.models import Reference
from citevet.sources.base import SearchQuery
from citevet.text import collapse_ws

MIN_LETTERS = 15
"""A reference without a title needs at least this many letters to be worth searching for."""
MAX_QUERY_AUTHORS = 6
"""Family names put in the bibliographic string. Further names add little to a search but noise:
physics papers can list hundreds of authors."""

_ARXIV_MENTION_RE = re.compile(r"\barxiv\b", re.IGNORECASE)
_ARXIV_MENTION_FIELDS = ("journal", "howpublished", "note")


def build_query(ref: Reference) -> SearchQuery | None:
    """The search query for ``ref``, or ``None`` when there is too little to search for.

    For a BibTeX entry, ``raw`` is a bibliographic string built from its fields (family names,
    title, venue, year), the form Crossref's ``query.bibliographic`` matcher expects. For a
    reference taken from text it is the reference as printed. A reference without a title needs
    at least :data:`MIN_LETTERS` letters in that string, unless its authors, volume and page
    locate it (``A. K. Geim, Science 324, 1530 (2009).``). The volume and the first page (or
    article number) go along for the sources that can look a work up by them.
    """
    families = tuple(
        collapse_ws(author.family)
        for author in ref.authors
        if author.family.strip() and not is_truncation_marker(author)
    )
    title = collapse_ws(ref.title) if ref.title else None
    raw = _bibliographic(ref, families, title) if ref.entry_type else collapse_ws(ref.raw)
    located = bool(ref.authors and ref.volume and ref.pages)
    if not title and not located and sum(char.isalpha() for char in raw) < MIN_LETTERS:
        return None
    venue = collapse_ws(ref.venue) if ref.venue else None
    volume = collapse_ws(ref.volume) if ref.volume else None
    page = first_page(ref.pages) if ref.pages else None
    return SearchQuery(
        raw=raw or title or "",
        title=title or None,
        authors=families,
        year=ref.year,
        venue=venue or None,
        volume=volume or None,
        first_page=page or None,
    )


def _bibliographic(ref: Reference, families: tuple[str, ...], title: str | None) -> str:
    parts = [", ".join(families[:MAX_QUERY_AUTHORS]), title, ref.venue, ref.year]
    return ", ".join(collapse_ws(str(part)) for part in parts if part)


def looks_like_preprint(ref: Reference) -> bool:
    """Whether ``ref`` cites a preprint: a preprint server as its venue, or no venue at all and
    either an arXiv id or a mention of arXiv in ``journal``, ``howpublished`` or ``note``.

    A named journal or proceedings wins over an arXiv id: ``@inproceedings{..., booktitle =
    {NeurIPS}, eprint = {1706.03762}}`` cites the published paper and links the preprint for
    convenience.
    """
    if cites_preprint(ref):
        return True
    if ref.venue:
        return False
    return any(_ARXIV_MENTION_RE.search(ref.fields.get(name, "")) for name in _ARXIV_MENTION_FIELDS)
