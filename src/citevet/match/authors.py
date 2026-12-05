"""Comparing author names between a citation and a database record.

Names rarely match character for character. Databases and citation styles disagree about accents
and initials ("Schölkopf", "Scholkopf" and "Schoelkopf" are one person), file "van der Maaten"
under M or under V, write "LeCun" or "Le Cun", swap given and family names for Chinese, Japanese
and Korean authors, and treat organisations as authors in several ways. The rules here forgive
spelling and stay strict only where two names clearly belong to different people: the same
surname with conflicting first initials.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from citevet.match.normalize import fold, normalize_text, spell_out, tokens
from citevet.models import Author

_PARTICLES = frozenset(
    {
        "al",
        "bin",
        "da",
        "das",
        "de",
        "dei",
        "del",
        "della",
        "der",
        "des",
        "di",
        "do",
        "dos",
        "du",
        "el",
        "ibn",
        "la",
        "le",
        "st",
        "ten",
        "ter",
        "van",
        "vom",
        "von",
        "y",
        "zu",
    }
)
_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})
_APOSTROPHES_RE = re.compile(r"['‘’ʼ`]")

# Words that mark a name as an organisation rather than a person.
_ORGANISATION_WORDS = frozenset(
    {
        "agency",
        "association",
        "collaboration",
        "commission",
        "committee",
        "consortium",
        "corporation",
        "council",
        "department",
        "federation",
        "foundation",
        "gmbh",
        "group",
        "inc",
        "initiative",
        "institute",
        "laboratories",
        "laboratory",
        "llc",
        "ltd",
        "ministry",
        "network",
        "organisation",
        "organization",
        "project",
        "society",
        "team",
        "university",
    }
)
_ORGANISATION_STOPWORDS = frozenset({"the", "of", "for", "and", "on", "in", "at", "to", "a", "an"})
_TRUNCATION_MARKERS = (("others",), ("and", "others"), ("et", "al"), ("etal",))


@dataclass(frozen=True, slots=True)
class _Name:
    """An author name split into folded words, ready for comparison."""

    family: tuple[str, ...]
    """Family-name words without particles or suffixes ("van der Maaten" → ("maaten",))."""
    joined: str
    """The whole family name, particles included, without spaces ("Le Cun" → "lecun")."""
    given: tuple[str, ...]
    """Given-name words; a run of capital initials such as "JP" is split into letters."""
    ordered: tuple[str, ...]
    """Every word of the name, given names first."""
    organisation: bool

    @property
    def key(self) -> str:
        return self.family[-1] if self.family else ""

    @property
    def words(self) -> frozenset[str]:
        return frozenset(self.ordered)

    @property
    def significant(self) -> frozenset[str]:
        """The words that identify an organisation, without "the", "of"...; all if none are left."""
        return self.words - _ORGANISATION_STOPWORDS or self.words

    @property
    def acronym(self) -> str:
        """Initials of the significant words: "World Health Organization" → "who"."""
        significant = [word for word in self.ordered if word not in _ORGANISATION_STOPWORDS]
        return "".join(word[0] for word in significant) if len(significant) > 1 else ""


@dataclass(frozen=True, slots=True)
class AuthorComparison:
    """How the cited author list lines up with the record's."""

    first_match: bool
    """The record's first author is among the cited authors."""
    first_position: int | None
    """0-based position of the cited first author in the record's list; None when absent."""
    matched: int
    """Cited authors found in the record."""
    cited: int
    """Cited authors, not counting an "et al." marker."""
    found: int
    """Authors in the record."""
    unmatched_cited: tuple[Author, ...]
    """Cited authors the record does not list, in cited order."""
    missing: tuple[Author, ...]
    """Record authors the citation leaves out; empty when the citation ends with "et al."."""


def _words(text: str, *, spelled: bool = False) -> list[str]:
    if spelled:
        text = spell_out(text)
    return normalize_text(_APOSTROPHES_RE.sub("", fold(text))).split()


def _given_words(given: str, *, spelled: bool = False) -> list[str]:
    words: list[str] = []
    for part in re.findall(r"\w+", given):
        if 2 <= len(part) <= 3 and part.isalpha() and part.isupper():
            words.extend(_words(" ".join(part)))
        else:
            # An initial stays one letter: "Ö." stands for an O name however it is spelled.
            words.extend(_words(part, spelled=spelled and len(part) > 1))
    return words


def _build(author: Author, *, spelled: bool) -> _Name:
    family = _words(author.family, spelled=spelled)
    given = _given_words(author.given, spelled=spelled) if author.given else []
    if not family:
        # A mononym or a badly split record ("", "Plato"): the given name is all there is.
        family, given = given, []
    while len(family) > 1 and family[-1] in _SUFFIXES:
        family.pop()
    # Keep the particles when they are the whole name: "Le" is also a Vietnamese family name.
    core = [word for word in family if word not in _PARTICLES] or family
    ordered = (*given, *family)
    organisation = (not given and len(core) > 1) or not _ORGANISATION_WORDS.isdisjoint(ordered)
    return _Name(tuple(core), "".join(family), tuple(given), ordered, organisation)


@functools.lru_cache(maxsize=8192)
def _name(author: Author) -> _Name:
    """The name with accents dropped: "Schölkopf" → "scholkopf"."""
    return _build(author, spelled=False)


# An umlaut written out as two letters ("ue") whose "e" was later dropped by a database that
# strips accents: "Mueller" is "Müller" is "Muller". Only long words are collapsed, so short
# names that really differ by that letter ("Yue" and "Yu", "Hue" and "Hu") stay apart.
_SPELLED_UMLAUT_RE = re.compile(r"(?<=[aou])e")
_COLLAPSE_MIN_LETTERS = 5


def _collapse_umlauts(text: str) -> str:
    """``"Mueller"`` → ``"muller"``, ``"Schoelkopf"`` → ``"scholkopf"``; short words unchanged."""
    words = []
    for word in fold(text).split():
        if len(word) >= _COLLAPSE_MIN_LETTERS:
            word = _SPELLED_UMLAUT_RE.sub("", word)
        words.append(word)
    return " ".join(words)


@functools.lru_cache(maxsize=8192)
def _spellings(author: Author) -> tuple[_Name, ...]:
    """:func:`_name`, then the name with umlauts spelled out, then with spelled-out umlauts
    collapsed, each only when it differs.

    "Müller" is "muller" and "mueller"; "Mueller" is "mueller" and "muller". So "Müller",
    "Mueller" and "Muller" all match one another, the way databases spell the same person. Two
    names agree when any of their spellings do.
    """
    spellings = [_name(author), _build(author, spelled=True)]
    collapsed = _collapse_umlauts(author.family)
    if collapsed != fold(author.family):
        spellings.append(_build(author.model_copy(update={"family": collapsed}), spelled=False))
    return tuple(dict.fromkeys(spellings))


def author_key(author: Author) -> str:
    """The folded last word of the family name, without particles or suffixes.

    ``van der Maaten`` → ``maaten``; ``Schölkopf`` → ``scholkopf``; ``King Jr.`` → ``king``.
    """
    return _name(author).key


def is_organisation(author: Author) -> bool:
    """Whether the name looks like an organisation ("ATLAS Collaboration", "OpenAI Team")."""
    return _name(author).organisation


def is_truncation_marker(author: Author) -> bool:
    """Whether ``author`` is an "et al." or "and others" entry rather than a person."""
    return not author.given and tuple(tokens(author.family)) in _TRUNCATION_MARKERS


def same_family(a: Author, b: Author) -> bool:
    """Whether the two names share a family name, whatever their given names say."""
    x, y = _name(a), _name(b)
    if not x.family or not y.family:
        return False
    if x.organisation or y.organisation:
        return _same_organisation(x, y)
    return _families_agree(a, b)


def same_author(a: Author, b: Author) -> bool:
    """Whether two names can be the same person or organisation.

    Family names are compared accent-, case- and particle-insensitively, also with particles
    written together ("Le Cun" = "LeCun") and with umlauts spelled out ("Müller" = "Mueller").
    If they differ, a given/family swap is accepted: the family name of one is a given name of
    the other and vice versa ("He Kaiming" = "Kaiming He"). Matching family names with
    conflicting first initials are different people ("Yoshua Bengio" ≠ "Samy Bengio"); a missing
    given name never conflicts. Organisations match when their significant words agree or one
    is the acronym of the other.
    """
    x, y = _name(a), _name(b)
    if not x.ordered or not y.ordered:
        return False
    if x.organisation or y.organisation:
        return _same_organisation(x, y)
    if _families_agree(a, b):
        return _initials_agree(x.given, y.given)
    return any(_swapped(p, q) or _swapped(q, p) for p in _spellings(a) for q in _spellings(b))


def _families_agree(a: Author, b: Author) -> bool:
    """Whether the family names agree in some spelling of each (see :func:`_spellings`)."""
    return any(_same_family_words(x, y) for x in _spellings(a) for y in _spellings(b))


def _same_family_words(x: _Name, y: _Name) -> bool:
    if not set(x.family).isdisjoint(y.family):
        return True
    return bool(x.joined) and (x.joined == y.joined or "".join(x.family) == "".join(y.family))


def _initials_agree(given_a: Sequence[str], given_b: Sequence[str]) -> bool:
    # Either first initial may stand for a middle name the other side spells out:
    # "J. Robert Oppenheimer" and "Robert Oppenheimer" agree.
    if not given_a or not given_b:
        return True
    initials_a = {word[0] for word in given_a}
    initials_b = {word[0] for word in given_b}
    return given_a[0][0] in initials_b or given_b[0][0] in initials_a


def _word_agrees(word: str, other: str) -> bool:
    if word == other:
        return True
    if len(word) == 1:
        return other.startswith(word)
    return len(other) == 1 and word.startswith(other)


def _swapped(x: _Name, y: _Name) -> bool:
    """Whether ``y`` is ``x`` with given and family names exchanged."""
    if not x.key or x.key not in y.given:
        return False
    if not x.given:
        return True
    return any(_word_agrees(word, y.key) for word in x.given)


def _same_organisation(x: _Name, y: _Name) -> bool:
    a, b = x.significant, y.significant
    if not a or not b:
        return False
    if a == b:
        return True
    smaller, larger = (a, b) if len(a) < len(b) else (b, a)
    # "OpenAI" is "OpenAI Team", but a bare generic word is no evidence: "Collaboration" does
    # not identify "ATLAS Collaboration".
    if smaller < larger and not smaller <= _ORGANISATION_WORDS:
        return True
    return _is_acronym_of(x, y) or _is_acronym_of(y, x)


def _is_acronym_of(short: _Name, long: _Name) -> bool:
    return (
        len(short.ordered) == 1 and len(short.ordered[0]) > 1 and short.ordered[0] == long.acronym
    )


def surname_in_text(author: Author, text: str) -> bool:
    """Whether the author's family name appears as a word in ``text`` (a printed reference).

    Particles may be written apart or together ("Le Cun" / "LeCun"), and umlauts with or
    without their letters spelled out ("Schölkopf" / "Schoelkopf"), on either side. For
    organisations every significant word must appear, or the acronym. If the record has swapped
    given and family names, the given name counts when an initial of the family name stands
    next to it ("K. He" for a record with family "Kaiming" and given "He").
    """
    name = _name(author)
    words = tokens(text)
    if not name.ordered or not words:
        return False
    if name.organisation:
        present = set(words)
        significant = name.significant
        return (bool(significant) and significant <= present) or (
            bool(name.acronym) and name.acronym in present
        )
    texts = [words]
    for variant in (tokens(spell_out(text)), tokens(_collapse_umlauts(text))):
        if variant not in texts:
            texts.append(variant)
    spellings = _spellings(author)
    for text_words in texts:
        spans = _spans(text_words)
        if any(spelling.key in spans or spelling.joined in spans for spelling in spellings):
            return True
    return any(
        _given_beside_initial(spelling, text_words)
        for spelling in spellings
        for text_words in texts
    )


def _spans(words: list[str]) -> set[str]:
    """Every word, and every two or three neighbouring words written together."""
    spans = set(words) | {a + b for a, b in pairwise(words)}
    spans |= {a + b + c for a, b, c in zip(words, words[1:], words[2:], strict=False)}
    return spans


def _given_beside_initial(name: _Name, words: list[str]) -> bool:
    initial = name.key[:1]
    if not initial:
        return False
    for index, word in enumerate(words):
        if len(word) > 1 and word in name.given:
            neighbours = words[max(0, index - 1) : index] + words[index + 1 : index + 2]
            if any(neighbour.startswith(initial) for neighbour in neighbours):
                return True
    return False


def _family_keys(name: _Name) -> set[str]:
    """The family-side keys of a name; organisations add every significant word and acronym."""
    keys = set(name.family)
    keys.update(key for key in (name.joined, "".join(name.family)) if key)
    if name.organisation:
        keys |= name.significant
        if name.acronym:
            keys.add(name.acronym)
    return keys


@dataclass(frozen=True, slots=True)
class _Index:
    """Positions of a record's authors by family-side key and by given name.

    Lets a record with thousands of authors (large physics collaborations) be searched with a
    few lookups per cited author rather than a full scan. Initials are never family-side keys,
    so a shared initial does not make every author a candidate. Every spelling of a name is
    indexed and looked up (see :func:`_spellings`).
    """

    by_family: dict[str, list[int]]
    by_given: dict[str, list[int]]

    @classmethod
    def build(cls, authors: Sequence[Author]) -> _Index:
        by_family: dict[str, list[int]] = {}
        by_given: dict[str, list[int]] = {}
        for position, author in enumerate(authors):
            spellings = _spellings(author)
            for key in {key for name in spellings for key in _family_keys(name)}:
                by_family.setdefault(key, []).append(position)
            for key in {word for name in spellings for word in name.given}:
                by_given.setdefault(key, []).append(position)
        return cls(by_family, by_given)

    def candidates(self, author: Author) -> list[int]:
        """Every position :func:`same_author` or :func:`same_family` could accept, in order."""
        spellings = _spellings(author)
        name = spellings[0]
        # A given/family swap pairs this family name with a record given name, and this given
        # name with a record family name; organisations may share any significant word.
        family_queries = {key for each in spellings for key in (*_family_keys(each), *each.given)}
        given_queries = {each.key for each in spellings}
        if name.organisation:
            given_queries |= name.significant
        positions = {p for key in family_queries for p in self.by_family.get(key, ())}
        positions.update(p for key in given_queries if key for p in self.by_given.get(key, ()))
        return sorted(positions)


_INDEX_FROM = 50
"""Record author lists at least this long are searched through an index; shorter ones are
scanned in full, which also catches pairings the index can't predict (swapped given and family
names)."""


def _pair_up(cited: Sequence[Author], found: Sequence[Author]) -> dict[int, int]:
    """Pair each cited author with the earliest unused record author naming the same person."""
    candidates: Callable[[Author], Iterable[int]]
    if len(found) >= _INDEX_FROM:
        candidates = _Index.build(found).candidates
    else:
        everyone = range(len(found))

        def candidates(_author: Author) -> Iterable[int]:
            return everyone

    pairs: dict[int, int] = {}
    used: set[int] = set()
    for cited_position, author in enumerate(cited):
        for position in candidates(author):
            if position not in used and same_author(author, found[position]):
                pairs[cited_position] = position
                used.add(position)
                break
    return pairs


def compare_authors(
    cited: Sequence[Author], found: Sequence[Author], *, cited_truncated: bool
) -> AuthorComparison:
    """Line up the cited authors with the record's, one to one, in cited order.

    An "et al." or "and others" entry left in ``cited`` is treated like ``cited_truncated``.
    """
    people = [author for author in cited if not is_truncation_marker(author)]
    truncated = cited_truncated or len(people) < len(cited)
    record = list(found)
    pairs = _pair_up(people, record)
    paired = set(pairs.values())
    return AuthorComparison(
        first_match=bool(record) and any(same_author(record[0], person) for person in people),
        first_position=pairs.get(0) if people else None,
        matched=len(pairs),
        cited=len(people),
        found=len(record),
        unmatched_cited=tuple(person for i, person in enumerate(people) if i not in pairs),
        missing=()
        if truncated
        else tuple(author for j, author in enumerate(record) if j not in paired),
    )


def families_in_record(authors: Sequence[Author], record: Sequence[Author]) -> list[bool]:
    """For each of ``authors``, whether some record author has the same family name."""
    if len(record) < _INDEX_FROM:
        return [any(same_family(author, other) for other in record) for author in authors]
    index = _Index.build(record)
    return [
        any(same_family(author, record[p]) for p in index.candidates(author)) for author in authors
    ]
