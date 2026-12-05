"""Seed known faults into real references that CiteVet verified.

Usage::

    uv run python -m bench.seed_faults [--per-type 10] [--version V] [--force]

The raw material is the ``real`` items that the ``full`` run of version V
(``bench/results/<V>/real__full.jsonl``) verified with no major issue and a matched record. For
each split, up to ``--per-type`` items of each fault type are made from entries of that split,
deterministically (seed 0):

- ``invented``: entries from ``bench/data/seeded/invented_candidates.jsonl``, when that file
  exists;
- ``wrong_authors``: the author field of another verified entry with no surname in common;
- ``wrong_year``: a year at least 3 away from every year the matched record knows (and from the
  cited one), never in the future;
- ``wrong_venue``: another well-known venue of the same kind (conference or journal) from
  CiteVet's venue table, for entries whose venue is a well-known one;
- ``swapped_doi``: the DOI of another verified entry that cites a different work;
- ``chimera``: the first half of the entry's title words and the second half of another entry's,
  with the entry's other fields; its identifiers are removed so the title alone carries the
  fault;
- ``fake_doi``: the matched DOI with its suffix altered, once doi.org's handle API confirms the
  result is not registered (at most one request a second).

Fields are rewritten in the entry's text and the rest of the entry is kept as written. Items go
to ``bench/data/seeded/{dev,test}.jsonl``, each with ``meta`` naming its source item and what
changed, and their hashes to ``bench/data/hashes.json``. A frozen test file that would change is
left alone unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import random
import re
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from bench.common import DATA, RESULTS, Item, Split, sha256_file, write_items
from bench.run import (
    SEEDED,
    SPLITS,
    USER_AGENT,
    BenchError,
    MatchedRecord,
    ResultLine,
    load_dataset,
    read_hashes,
    read_results,
    setup_logging,
    to_reference,
    version_tag,
    write_atomic,
)
from citevet import __version__
from citevet.config import BucketPolicy, Settings, SourcePolicy
from citevet.errors import SourceError
from citevet.extract.bib import parse_bib
from citevet.extract.latex import matching_brace
from citevet.ids import arxiv_id_from_doi, arxiv_year, normalize_doi
from citevet.match import venues
from citevet.match.authors import author_key
from citevet.match.normalize import normalize_title
from citevet.match.venues import VenueRelation, canonical_venue, compare_venues, venue_kind
from citevet.models import Author, Reference, Verdict
from citevet.net.http import HttpClient
from citevet.sources.doiorg import DoiOrgSource

__all__ = [
    "FAULTS",
    "Change",
    "EntryError",
    "FieldSpan",
    "Verified",
    "canonical_venues",
    "chimera",
    "fake_doi",
    "field_spans",
    "get_field",
    "invented_items",
    "main",
    "mutate_doi",
    "remove_field",
    "seed_faults",
    "set_field",
    "swapped_doi",
    "title_words",
    "verified_sources",
    "write_seeded",
    "wrong_authors",
    "wrong_venue",
    "wrong_year",
]

logger = logging.getLogger(__name__)

SEED = 0
PER_TYPE = 10
FAULTS = (
    "invented",
    "wrong_authors",
    "wrong_year",
    "wrong_venue",
    "swapped_doi",
    "chimera",
    "fake_doi",
)
CANDIDATES = DATA / SEEDED / "invented_candidates.jsonl"
MIN_YEAR_GAP = 3
YEAR_WINDOW = 10
"""Wrong years are drawn from this many years either side of the cited one."""
EARLIEST_YEAR = 1800
MIN_TITLE_WORDS = 4
MUTATION_TRIES = 5
HANDLE_POLICY = SourcePolicy(
    concurrency=1, buckets={"doiorg": BucketPolicy(rate=1.0)}, max_retries=2
)
"""doi.org's handle API is asked one DOI at a time, at most once a second."""
VENUE_FIELDS = ("journal", "journaltitle", "booktitle")
"""Where the venue is read from, in the order :func:`citevet.extract.bib.parse_bib` reads it."""
IDENTIFIER_FIELDS = (
    "doi",
    "eprint",
    "archiveprefix",
    "eprinttype",
    "primaryclass",
    "eprintclass",
    "isbn",
    "url",
)
_SEEDABLE_KINDS = ("conference", "journal")

Registered = Callable[[str], Awaitable[bool]]
"""Whether a DOI is registered, as doi.org's handle API says."""


# --- editing BibTeX entries ---------------------------------------------------------------------


class EntryError(ValueError):
    """An entry whose fields cannot be told apart."""


@dataclass(frozen=True, slots=True)
class FieldSpan:
    """Where one ``name = value`` assignment sits in an entry's text."""

    name: str
    """Lower-case."""
    start: int
    """Where the name starts."""
    value_start: int
    end: int
    """Just past the value."""


_ENTRY_OPEN_RE = re.compile(r"\s*@\s*(\w+)\s*([{(])")
_FIELD_NAME_RE = re.compile(r"([A-Za-z][\w:.+-]*)\s*=\s*")
_BARE_VALUE_RE = re.compile(r"[^\s,#{}\"()=]+")
_GAP_RE = re.compile(r"[\s,]*")
_SPACE_RE = re.compile(r"\s*")
_LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def field_spans(entry: str) -> list[FieldSpan]:
    """Every top-level field of a BibTeX entry, in order.

    Values may be braced, quoted, bare numbers or macros, or ``#`` concatenations of them.
    Raises :class:`EntryError` when the text is not a well-formed entry.
    """
    opening = _ENTRY_OPEN_RE.match(entry)
    if opening is None:
        raise EntryError("not a BibTeX entry")
    closer = "}" if opening.group(2) == "{" else ")"
    position = opening.end()
    comma = entry.find(",", position)
    if comma < 0:
        return []
    if "=" not in entry[position:comma]:
        position = comma + 1
    spans: list[FieldSpan] = []
    while True:
        gap = _GAP_RE.match(entry, position)
        position = gap.end() if gap else position
        if position >= len(entry):
            raise EntryError("the entry is not closed")
        if entry[position] == closer:
            return spans
        name = _FIELD_NAME_RE.match(entry, position)
        if name is None:
            raise EntryError(f"unexpected text at offset {position}")
        end = _value_end(entry, name.end())
        spans.append(FieldSpan(name.group(1).lower(), position, name.end(), end))
        position = end


def _value_end(entry: str, position: int) -> int:
    while True:
        position = _skip_space(entry, position)
        if position >= len(entry):
            raise EntryError("a value runs to the end of the entry")
        char = entry[position]
        if char == "{":
            close = matching_brace(entry, position)
        elif char == '"':
            close = _closing_quote(entry, position)
        else:
            bare = _BARE_VALUE_RE.match(entry, position)
            if bare is None:
                raise EntryError(f"missing value at offset {position}")
            close = bare.end() - 1
        if close < 0:
            raise EntryError("unbalanced braces or quotes")
        after = _skip_space(entry, close + 1)
        if after < len(entry) and entry[after] == "#":
            position = after + 1
            continue
        return close + 1


def _skip_space(text: str, position: int) -> int:
    space = _SPACE_RE.match(text, position)
    return space.end() if space else position


def _closing_quote(text: str, start: int) -> int:
    """Index of the ``"`` closing the one at ``start``; quotes inside braces do not count."""
    depth = 0
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif char == '"' and depth == 0:
            return index
        index += 1
    return -1


def _span(entry: str, name: str) -> FieldSpan | None:
    wanted = name.lower()
    return next((span for span in field_spans(entry) if span.name == wanted), None)


def get_field(entry: str, name: str) -> str | None:
    """The value of field ``name`` as written (braces or quotes included), or ``None``."""
    span = _span(entry, name)
    return None if span is None else entry[span.value_start : span.end]


def set_field(entry: str, name: str, value: str) -> str:
    """``entry`` with field ``name`` set to ``value`` (BibTeX, e.g. ``{2012}``).

    An existing value is replaced where it stands; a new field goes after the last one, with
    the same indentation.
    """
    spans = field_spans(entry)
    span = next((span for span in spans if span.name == name.lower()), None)
    if span is not None:
        return entry[: span.value_start] + value + entry[span.end :]
    if spans:
        last = spans[-1]
        line_start = entry.rfind("\n", 0, last.start) + 1
        indent = entry[line_start : last.start]
        indent = indent if not indent.strip() else "  "
        separator = f",\n{indent}" if line_start else ", "
        return entry[: last.end] + f"{separator}{name} = {value}" + entry[last.end :]
    opening = _ENTRY_OPEN_RE.match(entry)
    if opening is None:
        raise EntryError("not a BibTeX entry")
    comma = entry.find(",", opening.end())
    if comma < 0:
        closer = "}" if opening.group(2) == "{" else ")"
        close = entry.rfind(closer)
        return entry[:close].rstrip() + f",\n  {name} = {value}\n" + entry[close:]
    return entry[: comma + 1] + f"\n  {name} = {value}," + entry[comma + 1 :]


def remove_field(entry: str, name: str) -> str:
    """``entry`` without field ``name``: its lines when it has them to itself, else the
    assignment and its comma."""
    span = _span(entry, name)
    if span is None:
        return entry
    start, end = span.start, span.end
    comma = re.compile(r"[ \t]*,").match(entry, end)
    if comma is not None:
        end = comma.end()
    line_start = entry.rfind("\n", 0, start) + 1
    line_end = entry.find("\n", end)
    line_end = len(entry) if line_end < 0 else line_end
    if not entry[line_start:start].strip() and not entry[end:line_end].strip():
        return entry[:line_start] + entry[min(line_end + 1, len(entry)) :]
    return entry[:start] + entry[end:].lstrip(" \t")


def braced(text: str) -> str:
    return "{" + text + "}"


def latex_escape(text: str) -> str:
    """Plain text made safe inside a braced BibTeX value."""
    return "".join(_LATEX_SPECIALS.get(char, char) for char in text)


def _unwrap(value: str) -> tuple[str, int] | None:
    """The text inside a value's braces or quotes, and how many brace levels wrapped it.

    ``None`` for bare values and ``#`` concatenations.
    """
    value = value.strip()
    quoted = len(value) >= 2 and value[0] == '"' and _closing_quote(value, 0) == len(value) - 1
    grouped = value.startswith("{") and matching_brace(value, 0) == len(value) - 1
    if not (quoted or grouped):
        return None
    value, levels = value[1:-1].strip(), 1
    while value.startswith("{") and matching_brace(value, 0) == len(value) - 1:
        value, levels = value[1:-1].strip(), levels + 1
    return value, levels


def title_words(value: str) -> tuple[list[str], int]:
    """The words of a title value at brace depth 0, and its brace levels.

    ``{{BERT}: Pre-training of Deep Bidirectional Transformers}`` gives ``["{BERT}:",
    "Pre-training", "of", ...]`` and 1. A value that is not braced or quoted gives no words.
    """
    unwrapped = _unwrap(value)
    if unwrapped is None:
        return [], 0
    text, levels = unwrapped
    words: list[str] = []
    current: list[str] = []
    depth = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            current.append(text[index : index + 2])
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        if char.isspace() and depth == 0:
            if current:
                words.append("".join(current))
                current = []
        else:
            current.append(char)
        index += 1
    if current:
        words.append("".join(current))
    return words, levels


# --- sources ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Verified:
    """A real entry that the full run verified, with its parsed form and matched record."""

    item: Item
    reference: Reference
    matched: MatchedRecord

    @property
    def id(self) -> str:
        return self.item.id

    @property
    def bibtex(self) -> str:
        return self.item.bibtex or ""


@dataclass(frozen=True, slots=True)
class Change:
    """A seeded entry and what was changed to make it."""

    bibtex: str
    meta: dict[str, Any]


def verified_sources(items: Iterable[Item], results: Mapping[str, ResultLine]) -> list[Verified]:
    """The BibTeX items whose result is verified, with no major issue and a matched record."""
    sources: list[Verified] = []
    for item in items:
        result = results.get(item.id)
        if (
            result is None
            or result.verdict is not Verdict.VERIFIED
            or result.major
            or result.matched is None
            or item.kind != "bibtex"
            or not item.bibtex
        ):
            continue
        try:
            reference = to_reference(item)
            field_spans(item.bibtex)
        except (BenchError, EntryError) as exc:
            logger.debug("%s cannot be seeded: %s", item.id, exc)
            continue
        sources.append(Verified(item, reference, result.matched))
    return sorted(sources, key=lambda source: source.id)


def _surnames(authors: Iterable[Author]) -> set[str]:
    return {key for author in authors if (key := author_key(author))}


def _record_surnames(names: Iterable[str]) -> set[str]:
    return _surnames(Author(family=name) for name in names if name.strip())


def _same_work(a: Verified, b: Verified) -> bool:
    if a.matched.id == b.matched.id and a.matched.source == b.matched.source:
        return True
    if a.matched.doi and a.matched.doi == b.matched.doi:
        return True
    title_a = normalize_title(a.reference.title or "")
    return bool(title_a) and title_a == normalize_title(b.reference.title or "")


def _plain_doi(doi: str | None) -> str | None:
    """``doi`` unless it is missing or one of the DOIs arXiv registers for its preprints."""
    return doi if doi and arxiv_id_from_doi(doi) is None else None


def _parses(bibtex: str) -> Reference | None:
    references = parse_bib(bibtex).references
    return references[0] if len(references) == 1 else None


# --- fault types --------------------------------------------------------------------------------


def wrong_authors(source: Verified, pool: Sequence[Verified], rng: random.Random) -> Change | None:
    """The author field of another verified entry that shares no surname with this one."""
    current = get_field(source.bibtex, "author")
    if current is None or not source.reference.authors:
        return None
    own = _surnames(source.reference.authors) | _record_surnames(source.matched.authors)
    donors = [
        donor
        for donor in pool
        if donor.id != source.id
        and not _same_work(source, donor)
        and donor.reference.authors
        and get_field(donor.bibtex, "author") is not None
        and own.isdisjoint(_surnames(donor.reference.authors))
    ]
    if not donors:
        return None
    donor = rng.choice(donors)
    value = get_field(donor.bibtex, "author") or ""
    meta = {"field": "author", "from": current, "to": value, "donor": donor.id}
    return Change(set_field(source.bibtex, "author", value), meta)


def wrong_year(
    source: Verified, pool: Sequence[Verified], rng: random.Random, *, this_year: int
) -> Change | None:
    """A year at least :data:`MIN_YEAR_GAP` from every year known for the work."""
    cited = source.reference.year
    name = next((n for n in ("year", "date") if get_field(source.bibtex, n) is not None), None)
    if cited is None or name is None:
        return None
    known = {cited, *source.matched.years}
    if source.matched.year is not None:
        known.add(source.matched.year)
    if source.reference.arxiv_id and (preprint := arxiv_year(source.reference.arxiv_id)):
        known.add(preprint)
    choices = [
        year
        for year in range(cited - YEAR_WINDOW, cited + YEAR_WINDOW + 1)
        if EARLIEST_YEAR <= year <= this_year
        and all(abs(year - other) >= MIN_YEAR_GAP for other in known)
    ]
    if not choices:
        return None
    year = rng.choice(choices)
    meta = {"field": name, "from": cited, "to": year, "known_years": sorted(known)}
    return Change(set_field(source.bibtex, name, braced(str(year))), meta)


def canonical_venues(kind: str) -> list[str]:
    """Canonical names of the well-known venues of one kind, in the venue table's order.

    Only names that CiteVet maps back to themselves are kept, so a seeded venue is always
    recognised as the well-known venue it names.
    """
    # The venue table is internal to the matcher; reading it keeps this list in step with it.
    names = [venue.name for venue in venues._VENUES if venue.kind == kind]
    return [name for name in names if canonical_venue(name) == name and venue_kind(name) == kind]


def wrong_venue(source: Verified, pool: Sequence[Verified], rng: random.Random) -> Change | None:
    """Another well-known venue of the same kind, unrelated to the cited and matched ones."""
    cited = source.reference.venue
    field = next((name for name in VENUE_FIELDS if source.reference.fields.get(name)), None)
    if not cited or field is None or get_field(source.bibtex, field) is None:
        return None
    kind = venue_kind(cited)
    if kind not in _SEEDABLE_KINDS or canonical_venue(cited) is None:
        return None
    found = source.matched.venue
    choices = [
        name
        for name in canonical_venues(kind)
        if compare_venues(name, cited) is VenueRelation.DIFFERENT_KNOWN
        and (
            not found
            or compare_venues(name, found) not in (VenueRelation.SAME, VenueRelation.ALIAS)
        )
    ]
    if not choices:
        return None
    name = rng.choice(choices)
    meta = {"field": field, "from": cited, "to": name, "matched_venue": found}
    return Change(set_field(source.bibtex, field, braced(latex_escape(name))), meta)


def swapped_doi(source: Verified, pool: Sequence[Verified], rng: random.Random) -> Change | None:
    """The DOI of another verified entry that cites a different work."""
    own = {doi for doi in (source.reference.doi, source.matched.doi) if doi}
    donors = [
        donor
        for donor in pool
        if donor.id != source.id
        and not _same_work(source, donor)
        and _plain_doi(donor.matched.doi)
        and donor.matched.doi not in own
    ]
    if not donors:
        return None
    donor = rng.choice(donors)
    doi = donor.matched.doi or ""
    meta = {"field": "doi", "from": source.reference.doi, "to": doi, "donor": donor.id}
    return Change(set_field(source.bibtex, "doi", braced(doi)), meta)


def strip_identifiers(bibtex: str) -> tuple[str, list[str]]:
    """``bibtex`` without the fields that hold identifiers, and the names of those removed."""
    removed = [name for name in IDENTIFIER_FIELDS if get_field(bibtex, name) is not None]
    for name in removed:
        bibtex = remove_field(bibtex, name)
    return bibtex, removed


def chimera(source: Verified, pool: Sequence[Verified], rng: random.Random) -> Change | None:
    """The first half of this title's words and the second half of another entry's.

    The entry's identifiers are removed: they would lead straight to the real work.
    """
    title = get_field(source.bibtex, "title")
    words, levels = title_words(title or "")
    if title is None or len(words) < MIN_TITLE_WORDS:
        return None
    stripped, removed = strip_identifiers(remove_field(source.bibtex, "subtitle"))
    kept = _parses(stripped)
    if kept is None or kept.doi or kept.arxiv_id or kept.isbn:
        return None
    known = {normalize_title(other.reference.title or "") for other in pool}
    donors = [
        donor
        for donor in pool
        if donor.id != source.id
        and not _same_work(source, donor)
        and len(title_words(get_field(donor.bibtex, "title") or "")[0]) >= MIN_TITLE_WORDS
    ]
    rng.shuffle(donors)
    for donor in donors:
        donor_words, _ = title_words(get_field(donor.bibtex, "title") or "")
        mixed = " ".join([*words[: (len(words) + 1) // 2], *donor_words[len(donor_words) // 2 :]])
        bibtex = set_field(stripped, "title", "{" * levels + mixed + "}" * levels)
        seeded = _parses(bibtex)
        if seeded is None or not seeded.title or normalize_title(seeded.title) in known:
            continue
        meta = {
            "field": "title",
            "from": title,
            "to": get_field(bibtex, "title"),
            "donor": donor.id,
            "removed": removed,
        }
        return Change(bibtex, meta)
    return None


def mutate_doi(doi: str, rng: random.Random) -> str | None:
    """``doi`` with two characters of its suffix changed (digits stay digits, letters letters).

    ``None`` when the suffix has nothing to change.
    """
    prefix, _, suffix = doi.partition("/")
    positions = [index for index, char in enumerate(suffix) if char.isdigit()]
    alphabet = "0123456789"
    if len(positions) < 2:
        positions = [
            index for index, char in enumerate(suffix) if char.isascii() and char.isalpha()
        ]
        alphabet = "abcdefghijklmnopqrstuvwxyz"
    if not positions:
        return None
    chosen = sorted(rng.sample(positions, min(2, len(positions))))
    characters = list(suffix)
    for index in chosen:
        current = characters[index].lower()
        characters[index] = rng.choice([char for char in alphabet if char != current])
    return normalize_doi(f"{prefix}/{''.join(characters)}")


async def fake_doi(source: Verified, rng: random.Random, registered: Registered) -> Change | None:
    """The matched DOI with an altered suffix that doi.org says is not registered."""
    doi = _plain_doi(source.matched.doi)
    if doi is None:
        return None
    for _ in range(MUTATION_TRIES):
        candidate = mutate_doi(doi, rng)
        if candidate is None:
            return None
        if candidate == doi:
            continue
        try:
            if await registered(candidate):
                logger.debug("%s is registered; trying another", candidate)
                continue
        except SourceError as exc:
            raise BenchError(f"doi.org could not say whether {candidate} exists: {exc}") from exc
        meta = {"field": "doi", "from": source.reference.doi, "to": candidate, "record_doi": doi}
        return Change(set_field(source.bibtex, "doi", braced(candidate)), meta)
    return None


# --- invented entries ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Candidate:
    key: str
    bibtex: str
    split: Split | None
    origin: str | None
    meta: dict[str, Any]


def _read_candidates(path: Path) -> list[_Candidate]:
    candidates: list[_Candidate] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except ValueError as exc:
                raise BenchError(f"{path.name} line {number} is not JSON: {exc}") from exc
            bibtex = data.get("bibtex") if isinstance(data, dict) else None
            if not isinstance(bibtex, str) or not bibtex.strip():
                logger.warning("%s line %d has no BibTeX entry; skipped", path.name, number)
                continue
            split = data.get("split")
            origin = data.get("origin")
            meta = data.get("meta")
            candidates.append(
                _Candidate(
                    key=str(data.get("id") or f"line-{number}"),
                    bibtex=bibtex.strip(),
                    split=split if split in SPLITS else None,
                    origin=origin if isinstance(origin, str) else None,
                    meta=meta if isinstance(meta, dict) else {},
                )
            )
    return candidates


def invented_items(
    path: Path,
    per_type: int,
    *,
    split_of_origin: Mapping[str, Split],
    seed: int = SEED,
) -> dict[Split, list[Item]]:
    """Up to ``per_type`` invented entries per split from the candidates file at ``path``.

    A candidate's split is its own ``split``, else that of the real paper named by its
    ``origin``; the others are dealt to the splits in turn. Candidates that are not exactly one
    BibTeX entry are skipped.
    """
    if not path.is_file():
        logger.warning("%s does not exist; no invented items", path)
        return {}
    candidates = sorted(_read_candidates(path), key=lambda candidate: candidate.key)
    by_split: dict[Split, list[_Candidate]] = {split: [] for split in SPLITS}
    unplaced: list[_Candidate] = []
    for candidate in candidates:
        split = candidate.split or split_of_origin.get(candidate.origin or "")
        if split is None:
            unplaced.append(candidate)
        else:
            by_split[split].append(candidate)
    _rng(seed, "invented", "deal").shuffle(unplaced)
    for index, candidate in enumerate(unplaced):
        by_split[SPLITS[index % len(SPLITS)]].append(candidate)
    chosen: dict[Split, list[Item]] = {}
    for split in SPLITS:
        pool = by_split[split]
        _rng(seed, split, "invented").shuffle(pool)
        items: list[Item] = []
        for candidate in pool:
            if len(items) == per_type:
                break
            if _parses(candidate.bibtex) is None:
                logger.warning("invented candidate %s is not one BibTeX entry", candidate.key)
                continue
            items.append(
                Item(
                    id=_item_id(split, "invented", len(items) + 1),
                    dataset=SEEDED,
                    split=split,
                    label="problem",
                    kind="bibtex",
                    bibtex=candidate.bibtex,
                    fault="invented",
                    origin=candidate.origin,
                    meta={**candidate.meta, "source": candidate.key},
                )
            )
        chosen[split] = items
    return chosen


# --- seeding ------------------------------------------------------------------------------------


def _rng(*parts: object) -> random.Random:
    """A generator seeded by ``parts``: the same draws on every run and every platform."""
    # Reproducible sampling for building a dataset; nothing here needs to be unpredictable.
    return random.Random(":".join(map(str, parts)))  # noqa: S311


def _item_id(split: str, fault: str, number: int) -> str:
    return f"{SEEDED}:{split}:{fault}-{number:02d}"


async def seed_faults(
    items: Sequence[Item],
    results: Mapping[str, ResultLine],
    *,
    registered: Registered,
    per_type: int = PER_TYPE,
    candidates: Path = CANDIDATES,
    this_year: int | None = None,
    seed: int = SEED,
) -> list[Item]:
    """Seeded items for both splits, ``per_type`` of each fault type where enough sources allow.

    ``items`` are the real items and ``results`` their ``full`` results by id. Each fault type
    prefers source entries no other type of the split has used; the types that fewest entries
    can take choose first.
    """
    year = this_year if this_year is not None else datetime.now(UTC).year
    sources = verified_sources(items, results)
    split_of_origin = {item.origin: item.split for item in items if item.origin}
    invented = invented_items(candidates, per_type, split_of_origin=split_of_origin, seed=seed)
    seeded: list[Item] = []
    for split in SPLITS:
        pool = [source for source in sources if source.item.split == split]
        seeded += invented.get(split, [])
        used: set[str] = set()
        for fault in _scarcest_first(pool):
            rng = _rng(seed, split, fault)
            made = await _seed_one_type(fault, pool, used, rng, per_type, registered, year)
            if len(made) < per_type:
                logger.warning("%s %s: %d of %d made", split, fault, len(made), per_type)
            seeded += [
                _seeded_item(split, fault, number, source, change)
                for number, (source, change) in enumerate(made, start=1)
            ]
    return seeded


async def _seed_one_type(
    fault: str,
    pool: Sequence[Verified],
    used: set[str],
    rng: random.Random,
    per_type: int,
    registered: Registered,
    this_year: int,
) -> list[tuple[Verified, Change]]:
    order = list(pool)
    rng.shuffle(order)
    order = [s for s in order if s.id not in used] + [s for s in order if s.id in used]
    made: list[tuple[Verified, Change]] = []
    for source in order:
        if len(made) == per_type:
            break
        if fault == "fake_doi":
            change = await fake_doi(source, rng, registered)
        elif fault == "wrong_year":
            change = wrong_year(source, pool, rng, this_year=this_year)
        else:
            change = _MAKERS[fault](source, pool, rng)
        if change is None or _parses(change.bibtex) is None:
            continue
        made.append((source, change))
        used.add(source.id)
    return made


_ELIGIBLE: dict[str, Callable[[Verified], bool]] = {
    "wrong_authors": lambda source: bool(source.reference.authors),
    "wrong_year": lambda source: source.reference.year is not None,
    "wrong_venue": lambda source: venue_kind(source.reference.venue) in _SEEDABLE_KINDS,
    "swapped_doi": lambda source: True,
    "chimera": lambda source: (
        len(title_words(get_field(source.bibtex, "title") or "")[0]) >= MIN_TITLE_WORDS
    ),
    "fake_doi": lambda source: _plain_doi(source.matched.doi) is not None,
}
"""A quick first check of which entries a fault type could use."""


def _scarcest_first(pool: Sequence[Verified]) -> list[str]:
    """The fault types made from real entries, those fewest entries can take first.

    Choosing in that order leaves the entries a picky type needs to it, so every type can
    keep to entries no other type used whenever the pool allows.
    """
    faults = FAULTS[1:]
    eligible = {fault: sum(1 for source in pool if _ELIGIBLE[fault](source)) for fault in faults}
    return sorted(faults, key=lambda fault: (eligible[fault], faults.index(fault)))


_MAKERS: dict[str, Callable[[Verified, Sequence[Verified], random.Random], Change | None]] = {
    "wrong_authors": wrong_authors,
    "wrong_venue": wrong_venue,
    "swapped_doi": swapped_doi,
    "chimera": chimera,
}


def _seeded_item(split: Split, fault: str, number: int, source: Verified, change: Change) -> Item:
    return Item(
        id=_item_id(split, fault, number),
        dataset=SEEDED,
        split=split,
        label="problem",
        kind="bibtex",
        bibtex=change.bibtex,
        fault=fault,
        origin=source.item.origin,
        meta={"source": source.id, **change.meta},
    )


def write_seeded(items: Sequence[Item], data_dir: Path = DATA, *, force: bool = False) -> None:
    """Write ``seeded/{dev,test}.jsonl`` and record their hashes in ``hashes.json``.

    The test file is frozen once its hash is recorded: if it would change, nothing is written
    unless ``force`` is set.
    """
    folder = data_dir / SEEDED
    hashes = read_hashes(data_dir)
    staged: dict[Split, tuple[Path, Path, str]] = {}
    try:
        for split in SPLITS:
            path = folder / f"{split}.jsonl"
            partial = folder / f".{split}.jsonl.partial"
            write_items(partial, [item for item in items if item.split == split])
            staged[split] = (partial, path, sha256_file(partial))
        key = f"{SEEDED}/test.jsonl"
        frozen = hashes.get(key)
        if frozen is not None and frozen != staged["test"][2] and not force:
            raise BenchError(
                f"{key} is frozen and would change; run again with --force to replace it"
            )
        for split, (partial, path, digest) in staged.items():
            partial.replace(path)
            hashes[f"{SEEDED}/{split}.jsonl"] = digest
    finally:
        for partial, _, _ in staged.values():
            partial.unlink(missing_ok=True)
    write_atomic(
        data_dir / "hashes.json", json.dumps(dict(sorted(hashes.items())), indent=2) + "\n"
    )


@contextlib.asynccontextmanager
async def handle_checker(
    *, transport: httpx.AsyncBaseTransport | None = None
) -> AsyncIterator[Registered]:
    """Asks doi.org's handle API whether a DOI is registered, one request a second at most.

    Answers are not cached: each run confirms its fake DOIs afresh. ``transport`` replaces
    the network, for tests.
    """
    settings = Settings(
        _env_file=None,
        user_agent=USER_AGENT,
        use_cache=False,
        contact_email=None,
        openalex_api_key=None,
        semantic_scholar_api_key=None,
        sources=("doiorg",),
    )
    policies = {"doiorg": HANDLE_POLICY}
    async with HttpClient(settings, policies=policies, transport=transport) as http:
        yield DoiOrgSource(http, settings).exists


def _summary(items: Sequence[Item]) -> str:
    counts = Counter((item.split, item.fault) for item in items)
    return "; ".join(
        f"{split} " + ", ".join(f"{fault} {counts[(split, fault)]}" for fault in FAULTS)
        for split in SPLITS
    )


async def _seed_from_results(version: str, per_type: int, force: bool) -> list[Item]:
    path = RESULTS / version / "real__full.jsonl"
    if not path.is_file():
        raise BenchError(
            f"{path} does not exist; run python -m bench.run --dataset real --config full first"
        )
    real = load_dataset("real", DATA)
    results = {record.id: record for record in read_results(path)}
    async with handle_checker() as registered:
        items = await seed_faults(real.items, results, registered=registered, per_type=per_type)
    write_seeded(items, DATA, force=force)
    return items


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive whole number")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.seed_faults",
        description="Seed known faults into verified real references.",
    )
    parser.add_argument("--per-type", type=_positive, default=PER_TYPE)
    parser.add_argument("--version", type=version_tag, default=__version__)
    parser.add_argument("--force", action="store_true", help="replace a frozen test file")
    args = parser.parse_args(argv)
    setup_logging()
    try:
        items = asyncio.run(_seed_from_results(args.version, args.per_type, args.force))
    except BenchError as exc:
        logger.error("%s", exc)
        return 2
    logger.info("wrote %d seeded item(s): %s", len(items), _summary(items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
