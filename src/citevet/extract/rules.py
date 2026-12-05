"""Reading the title, authors, year and venue out of a printed reference.

References taken from PDFs and pasted lists arrive as one string each. The rules here recognise
the printed styles in common use:

- APA and Harvard: ``Author, A. B., & Author, C. (2020). Title. Journal, 1(2), 3–4.``
- Chicago and MLA: ``Author, Given, and Given Author. 2020. “Title.” Journal 1 (2): 3–4.``
- IEEE: ``[3] A. Author and B. Author, “Title,” in Proc. X, 2019, pp. 1–9.``
- ACM: ``Given Author and Given Author. 2019. Title. In Proc. X. 1–9.``
- Vancouver and AMA: ``Author AB, Author C. Title. J Abbrev. 2020;1(2):3-4.``
- Nature: ``Author, A. B. & Author, C. Title. J. Abbrev. 1, 3–4 (2020).``
- Springer LNCS: ``Author, A., Author, B.: Title. In: Venue, pp. 1–9. Springer (2019)``
- Elsevier, physics and mathematics journals: ``A. Author, Title, J. Abbrev. 1 (2020) 3–4.``
- LaTeX styles such as plainnat: ``A. Author and B. Author. Title. In Venue, pages 1–9, 2019.``

Many physics and chemistry styles, and Science, print journal articles without their title:
an author list, then the journal's name, volume, first page (or article number) and year.

- APS, AIP, Science: ``K. S. Novoselov et al., Science 306, 666 (2004).``
- Nature, short form: ``Novoselov, K. S. et al. Nature 438, 197–200 (2005).``
- ACS: ``Kohn, W.; Sham, L. J. Phys. Rev. 1965, 140, A1133.``
- RSC: ``J. A. Smith and B. C. Jones, J. Am. Chem. Soc., 2010, 132, 1234.``
- Elsevier: ``[1] G. Aad, et al., Phys. Lett. B 716 (2012) 1–29.``
- IOP: ``Giannozzi P et al 2009 J. Phys.: Condens. Matter 21 395502``

For these the parser returns no title, and the journal as the venue with its volume and pages.

Each style is recognised from its author list, what follows the list (a year in parentheses, a
year between full stops, a colon, an opening quote), and what follows the title (``In``, a
journal name with a volume, a publisher, an arXiv identifier...). Every result carries a
confidence built from that evidence. Below :data:`MIN_CONFIDENCE` only the identifiers are
kept: a wrong title would send the searches after another work, while the reference string
itself still serves to search for the work and to verify what is found.

The parser works on character offsets of the string it is given, so a title it returns is
always an exact substring of that string.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

from citevet.ids import find_arxiv_id, find_doi, find_isbn
from citevet.models import Author

__all__ = [
    "MIN_CONFIDENCE",
    "Form",
    "Identifiers",
    "ParsedFields",
    "author_from_name",
    "find_identifiers",
    "first_page",
    "mask_identifiers",
    "parse_reference",
    "printed_as_chapter",
    "printed_with_identifier_only",
    "printed_without_title",
]

MIN_CONFIDENCE = 0.6
"""Results below this confidence keep only the identifiers found in the string."""

_MAX_CHARS = 2_000
"""Only this much of a string is parsed; a longer one is several references run together."""
_MAX_TITLE_CHARS = 400
_MAX_TITLE_ENDS = 12
"""Possible title ends examined per reference; real titles hold a few full stops at most."""

Form = Literal["titled", "journal", "chapter", "identifier"]
"""How a reference prints the work it cites (see :attr:`ParsedFields.form`)."""


@dataclass(frozen=True, slots=True)
class ParsedFields:
    """What could be read from one reference string.

    ``title`` is an exact substring of the string. ``authors_truncated`` is set when the list
    ends with "et al." or "and others". ``volume`` and ``pages`` (the page range, first page or
    article number as printed) are read only from references printed without a title, where
    they identify the article (or, for a chapter, its pages in the book). Identifiers are
    normalised as in :mod:`citevet.ids`. ``confidence`` (0–1) is how much evidence supported
    the title (or what stands in its place), the authors and the year.

    ``form`` says how the string prints the work: ``"titled"``, with its title; ``"journal"``,
    a journal article without its title (authors, journal, volume, page and year);
    ``"chapter"``, a chapter without a title of its own (authors, then the book it is in, as
    the venue); ``"identifier"``, authors followed only by an arXiv id, a DOI or a link, or by
    a note such as "(unpublished)". ``None`` when the string was not read with
    :data:`MIN_CONFIDENCE`.
    """

    title: str | None = None
    authors: tuple[Author, ...] = ()
    authors_truncated: bool = False
    year: int | None = None
    venue: str | None = None
    volume: str | None = None
    pages: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    isbn: str | None = None
    url: str | None = None
    confidence: float = 0.0
    form: Form | None = None

    def reference_fields(self) -> dict[str, Any]:
        """These fields as keyword arguments for :class:`~citevet.models.Reference`."""
        return {
            "title": self.title,
            "authors": list(self.authors),
            "authors_truncated": self.authors_truncated,
            "year": self.year,
            "venue": self.venue,
            "volume": self.volume,
            "pages": self.pages,
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            "isbn": self.isbn,
            "url": self.url,
        }


def parse_reference(raw: str) -> ParsedFields:
    """Read the title, authors, year, venue and identifiers from a printed reference.

    Identifiers (DOI, arXiv id, ISBN after an "ISBN" label, URL) are always returned when
    present. The title, authors, year and venue are returned only when the evidence reaches
    :data:`MIN_CONFIDENCE`; the confidence is returned either way. A reference printed without
    a title (``A. Einstein, Ann. Phys. 17, 891 (1905).``) gets no title, and its journal as the
    venue with the volume and pages; a chapter printed without one (``R. W. P. Drever, in
    Gravitational Radiation, edited by N. Deruelle and T. Piran (North-Holland, Amsterdam,
    1983).``) gets the book as the venue. A page footer that text extraction left at the end
    (``... (1988). 061102-9``) is ignored. Never raises.
    """
    found = find_identifiers(raw)
    text = raw[:_MAX_CHARS]
    footer = _PAGE_FOOTER_RE.search(text)
    if footer is not None:
        text = text[: footer.start()]
    start = _marker_end(text)
    # A reading without a title leaves no room for one: what follows the authors is all journal
    # name and numbers, a book, or identifiers. It wins over the readings below, which would
    # take part of the journal name or the book for a title.
    best = _without_title(text, start)
    if best is None or best.confidence < MIN_CONFIDENCE:
        for candidate in _candidates(text, start):
            if best is None or candidate.rank > best.rank:
                best = candidate
    if best is None or best.confidence < MIN_CONFIDENCE:
        confidence = best.confidence if best is not None else 0.0
        return ParsedFields(
            doi=found.doi,
            arxiv_id=found.arxiv_id,
            isbn=found.isbn,
            url=found.url,
            confidence=confidence,
        )
    return ParsedFields(
        title=best.title,
        authors=best.authors,
        authors_truncated=best.truncated,
        year=best.year,
        venue=best.venue,
        volume=best.volume,
        pages=best.pages,
        doi=found.doi,
        arxiv_id=found.arxiv_id,
        isbn=found.isbn,
        url=found.url,
        confidence=best.confidence,
        form=best.form,
    )


@functools.lru_cache(maxsize=1024)
def _parsed(raw: str) -> ParsedFields:
    return parse_reference(raw)


def printed_without_title(raw: str) -> ParsedFields | None:
    """The fields of ``raw`` when it is read as a journal article printed without its title.

    ``K. S. Novoselov et al., Science 306, 666 (2004).`` gives the authors, the venue
    ``Science``, volume ``306``, pages ``666`` and year 2004. ``None`` when ``raw`` is not read
    that way with :data:`MIN_CONFIDENCE`, which includes every string that prints a title: the
    reading leaves no room for one between the authors and the journal.
    """
    parsed = _parsed(raw)
    return parsed if parsed.form == "journal" else None


def printed_as_chapter(raw: str) -> ParsedFields | None:
    """The fields of ``raw`` when it is read as a chapter printed without a title of its own.

    ``R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and T. Piran
    (North-Holland, Amsterdam, 1983), p. 321.`` gives the author, the book ``Gravitational
    Radiation`` as the venue, year 1983 and pages ``321``. ``None`` otherwise.
    """
    parsed = _parsed(raw)
    return parsed if parsed.form == "chapter" else None


def printed_with_identifier_only(raw: str) -> ParsedFields | None:
    """The fields of ``raw`` when it prints only its authors and an arXiv id, a DOI or a link
    (``S. A. Usman et al., arXiv:1508.02357.``), or a note such as "(unpublished)". ``None``
    otherwise."""
    parsed = _parsed(raw)
    return parsed if parsed.form == "identifier" else None


def first_page(pages: str) -> str:
    """The first page or article number of a page range: ``"1234–1240"`` → ``"1234"``."""
    return _PAGE_RANGE_SEPARATOR_RE.split(pages.strip(), maxsplit=1)[0].strip()


# --- identifiers ------------------------------------------------------------------------------

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"“”‘’]+", re.IGNORECASE)
_DOI_RESOLVER_RE = re.compile(r"^(?:https?://)?(?:dx\.)?doi\.org/", re.IGNORECASE)
_ISBN_LABEL_RE = re.compile(r"\bISBN(?:-1[03])?\b", re.IGNORECASE)
_CLOSERS = {")": "(", "]": "[", "}": "{", ">": "<"}


@dataclass(frozen=True, slots=True)
class Identifiers:
    """The identifiers printed in a reference string, normalised."""

    doi: str | None
    arxiv_id: str | None
    isbn: str | None
    url: str | None


def find_identifiers(raw: str) -> Identifiers:
    """The DOI, arXiv id, ISBN (only after an "ISBN" label) and first non-DOI link in ``raw``."""
    # A bare ten-digit number with a valid checksum is too common in page and article numbers,
    # so an ISBN counts only after its label.
    label = _ISBN_LABEL_RE.search(raw)
    return Identifiers(
        doi=find_doi(raw),
        arxiv_id=find_arxiv_id(raw),
        isbn=find_isbn(raw[label.end() :]) if label else None,
        url=_first_url(raw),
    )


def _first_url(raw: str) -> str | None:
    """The first link that is not a DOI resolver link (the DOI is kept on its own)."""
    for match in _URL_RE.finditer(raw):
        url = match.group(0)
        while url and (
            url[-1] in ".,;:'\""
            or (url[-1] in _CLOSERS and url.count(url[-1]) > url.count(_CLOSERS[url[-1]]))
        ):
            url = url[:-1]
        if url and not _DOI_RESOLVER_RE.match(url):
            return url
    return None


# --- character classes and name patterns ------------------------------------------------------


def _class_body(predicate: Callable[[str], bool]) -> str:
    """Character-class ranges for the letters below U+2000 that satisfy ``predicate``."""
    ranges: list[list[int]] = []
    for code in range(0x41, 0x2000):
        char = chr(code)
        if not (char.isalpha() and predicate(char)):
            continue
        if ranges and code == ranges[-1][1] + 1:
            ranges[-1][1] = code
        else:
            ranges.append([code, code])
    return "".join(
        re.escape(chr(low)) if low == high else f"{re.escape(chr(low))}-{re.escape(chr(high))}"
        for low, high in ranges
    )


_UPPER = _class_body(str.isupper)
_LOWER = _class_body(str.islower)
_U = f"[{_UPPER}]"
_LET = f"[{_UPPER}{_LOWER}]"
_YEAR = r"(?:1[5-9]\d\d|20\d\d)"

# A capitalised word of two or more letters: "Smith", "LeCun", "O'Neil", "Smith-Jones", "Łukasz".
_CAP = rf"{_U}(?:{_LET}|['’](?={_LET})|-(?={_U}))+"
# A given name may also continue in lower case after a hyphen: "Wen-tau", "Chih-jen".
_GIVEN = rf"{_U}(?:{_LET}|['’](?={_LET})|-(?={_LET}))+"
_PARTICLE = (
    r"(?:[vV]an|[vV]on|[dD]e[rn]?|del|della|des|di|da|du|dos|das|do|le|la|las|los|ten|ter|bin"
    r"|ibn|al|el|zu|vom|y|v\.|['’][ts])"
)
# Particles printed with a capital, as in "W. Del Pozzo", "C. Van Den Broeck", "T. Dal Canton".
_CAPITAL_PARTICLES = (
    "Van",
    "Von",
    "De",
    "Den",
    "Der",
    "Del",
    "Della",
    "Dal",
    "Di",
    "Da",
    "Du",
    "Dos",
    "Das",
    "Le",
    "La",
    "Las",
    "Los",
    "Ten",
    "Ter",
)
_CAP_PARTICLE = rf"(?:{'|'.join(_CAPITAL_PARTICLES)})"
# A family name: particles, then one or two words, perhaps with a particle between them
# ("van der Maaten", "Portegies Zwart", "Op de Beeck").
_FAMILY = (
    rf"(?:(?:{_PARTICLE}|{_CAP_PARTICLE})\s+){{0,3}}{_CAP}(?:\s+(?:{_PARTICLE}\s+){{0,2}}{_CAP})?"
)
# An inverted first name ("Kuhn, Thomas S.") has a one-word family name; with two words,
# "Jacob Devlin, Ming-Wei Chang" would read as family "Jacob Devlin".
_ONE_FAMILY = rf"(?:{_PARTICLE}\s+){{0,3}}{_CAP}"
_INITIAL = rf"{_U}\.(?:\s?-\s?{_U}\.)?"
_INITIALS = rf"{_INITIAL}(?:\s?{_INITIAL})*"
# A middle initial printed without its full stop: "Matthew E Peters", "Quoc V Le".
_BARE_INITIAL = rf"{_U}(?![{_UPPER}{_LOWER}.'’-])"
_SUFFIX = r"(?:Jr|Sr|II|III|IV)\.?"
# What follows a complete name in a list: a separator, "et al.", a note in parentheses, the end.
_NAME_END = r"(?=\s*(?:[,;&(]|and\s|et\.?\s*al\b|$))"

# Between two names: ", ", " and ", ", & ", "; " and the ellipsis APA puts before the last name.
# A doubled comma is an empty slot left by text extraction: "Denny Zhou, , and Jason Wei".
_SEP = (
    r"(?:\s*,?(?:\s*,)?\s*(?:&|and)\s+|\s*,?\s*(?:\.\s?){3}\s*(?:&\s*)?|\s*…\s*(?:&\s*)?"
    r"|\s*;\s*(?:(?:&|and)\s+)?|\s*,(?:\s*,)?\s*)"
)
_ET_AL_RE = re.compile(r"\s*[,;]?\s*(?:et\.?\s*al(?:ii|ia)?\b\.?|and\s+others\b|\.\.\.|…)")
_ET_AL_TAIL_RE = re.compile(r"[\s,;]+(?:et\.?\s*al(?:ii|ia)?\b\.?|and\s+others)$", re.IGNORECASE)
_EDITOR_RE = re.compile(r"\s*,?\s*\((?:[Ee]ds?|[Ee]ditors?|[Hh]rsg|[Cc]omps?)\.?\)")
# A collaboration named after the list: "B. P. Abbott et al. (LIGO Scientific Collaboration)".
# A note on the work's status, "(unpublished)", is not one.
_STATUS_NOTE = (
    r"(?:unpublished|private\s+communication|in\s+preparation|submitted(?:\s+for\s+publication)?"
    r"|to\s+be\s+published|in\s+press|forthcoming)"
)
_GROUP_NOTE_RE = re.compile(
    rf"\s*\((?!\s*{_STATUS_NOTE}\s*\))(?![^()]*{_YEAR})[^()\d]{{2,150}}\)", re.IGNORECASE
)

# Each author style as the pattern for one name, and a function giving the Author for a match.
# The initials may lack their last full stop before "&", "and" or a comma: "Zeitler, U & Maan".
_FAMILY_GIVEN_INITIALS = rf"(?:{_INITIALS}|(?:{_INITIAL}\s?)*{_U}(?=\s*(?:&|,|and\s)))"
_NAME_FAMILY_INITIALS = rf"{_FAMILY}\s*,\s*{_FAMILY_GIVEN_INITIALS}(?:\s*,?\s*{_SUFFIX})?"
# The family name after initials: particles, then one word, or two when the name ends there
# ("S. F. Portegies Zwart and", "X. Jiménez Forteza,", "C. Van Den Broeck,", "J. M. B. Lopes dos
# Santos,").
_INITIALS_FAMILY_NAME = (
    rf"(?:(?:{_PARTICLE}|{_CAP_PARTICLE})\s+){{0,3}}{_CAP}"
    rf"(?:\s+(?:{_PARTICLE}\s+){{0,2}}(?!(?:Jr|Sr|II|III|IV)\b){_CAP}{_NAME_END})?"
)
_NAME_INITIALS_FAMILY = rf"{_INITIALS}\s?{_INITIALS_FAMILY_NAME}(?:\s+{_SUFFIX})?"
# Initials without full stops, together or spaced as IOP prints them: "Shi ZL", "Geim A K".
_COMPACT_INITIALS = rf"{_U}(?:\s?{_U}){{0,3}}(?!{_LET})"
_NAME_COMPACT = rf"{_FAMILY}\s+{_COMPACT_INITIALS}"
# Given names (initials with or without a full stop after the first), then the family name:
# one word, or particles and up to two words ("Diego de Las Casas", "George van den Driessche").
# A family name of two or three capitals alone is the initials of a "Family AB" name.
_NOT_INITIALS = rf"(?!{_U}{{2,3}}\b)"
_NAME_GIVEN_FAMILY = (
    rf"{_GIVEN}(?:\s+(?:{_GIVEN}|{_INITIAL}|{_BARE_INITIAL})){{0,2}}"
    rf"\s+(?:(?:{_PARTICLE}\s+){{1,3}}{_CAP}(?:\s+{_NOT_INITIALS}{_CAP})?|{_NOT_INITIALS}{_CAP})"
    rf"(?:\s+{_SUFFIX})?"
)
_NAME_INVERTED = rf"{_ONE_FAMILY}\s*,\s*{_CAP}(?:[\s-]+{_CAP})?(?:\s*{_INITIAL}){{0,2}}"
_NAME_FAMILY_DOTTED = rf"{_FAMILY}\s+{_INITIALS}"

_FAMILY_INITIALS_RE = re.compile(
    rf"(?P<family>{_FAMILY})\s*,\s*(?P<given>{_FAMILY_GIVEN_INITIALS})(?:\s*,?\s*{_SUFFIX})?"
)
_INITIALS_FAMILY_RE = re.compile(
    rf"(?P<given>{_INITIALS})\s?(?P<family>{_INITIALS_FAMILY_NAME})(?:\s+{_SUFFIX})?"
)
_COMPACT_RE = re.compile(rf"(?P<family>{_FAMILY})\s+(?P<given>{_COMPACT_INITIALS})")
_GIVEN_FAMILY_RE = re.compile(_NAME_GIVEN_FAMILY)
_INVERTED_RE = re.compile(
    rf"(?P<family>{_ONE_FAMILY})\s*,\s*(?P<given>{_CAP}(?:[\s-]+{_CAP})?(?:\s*{_INITIAL}){{0,2}})"
)
_FAMILY_DOTTED_RE = re.compile(rf"(?P<family>{_FAMILY})\s+(?P<given>{_INITIALS})")

_ORGANISATION_RE = re.compile(
    r"\b(?:organi[sz]ation|association|institute|institution|society|collaboration|consortium"
    r"|group|committee|council|foundation|university|agency|department|ministry|bureau|office"
    r"|cent(?:er|re)|laborator(?:y|ies)|team|network|project|corporation|company|commission"
    r"|federation|academy|academies|board|service|union|programme|program|initiative|alliance"
    r"|forum|panel|authority|administration|trust|fund|bank|congress|government|inc|ltd|llc)\b",
    re.IGNORECASE,
)
_ACRONYM_RE = re.compile(rf"{_U}{{2,}}(?:[\s&-]+{_U}{{2,}})*")


def _organisation(name: str) -> Author | None:
    """``name`` as an organisation author when it reads like one ("World Health Organization",
    "IPCC"), else ``None``."""
    cleaned = name.strip().rstrip(".").strip()
    if not cleaned or len(cleaned.split()) > 10 or any(char.isdigit() for char in cleaned):
        return None
    if "," in cleaned and not _ORGANISATION_RE.search(cleaned):
        return None
    if _ORGANISATION_RE.search(cleaned) or _ACRONYM_RE.fullmatch(cleaned):
        return Author(family=cleaned)
    return None


def _given_family(name: str) -> Author | None:
    organisation = _organisation(name)
    return organisation if organisation is not None else _split_full_name(name)


_LOWER_PARTICLES = frozenset(
    {
        "van",
        "von",
        "de",
        "der",
        "den",
        "del",
        "della",
        "des",
        "di",
        "da",
        "du",
        "dos",
        "das",
        "do",
        "le",
        "la",
        "las",
        "los",
        "ten",
        "ter",
        "bin",
        "ibn",
        "al",
        "el",
        "zu",
        "vom",
        "y",
    }
)


def _split_full_name(name: str) -> Author | None:
    """A name printed given names first, split as BibTeX splits "First von Last".

    The family name starts at the first lower-case particle after a given name ("Laurens van
    der Maaten", "Henrique Ponde de Oliveira Pinto"); without one, it is the last word together
    with the capitalised particles just before it ("Ronan Le Bras"). A suffix such as "Jr." is
    dropped.
    """
    words = " ".join(name.split()).split(" ")
    while len(words) > 1 and words[-1].rstrip(".") in ("Jr", "Sr", "II", "III", "IV"):
        words.pop()
    if not words or not words[0]:
        return None
    if len(words) == 1:
        return Author(family=words[0])
    start = next(
        (index for index in range(1, len(words) - 1) if words[index] in _LOWER_PARTICLES),
        None,
    )
    if start is None:
        start = len(words) - 1
        while start > 1 and words[start - 1] in _CAPITAL_PARTICLES:
            start -= 1
    return Author(family=" ".join(words[start:]), given=" ".join(words[:start]))


def author_from_name(name: str) -> Author | None:
    """An author from a name as printed: "Family, Given", "Family AB", "Family A. B.",
    "Given Family" or an organisation.

    ``"van der Maaten, L."`` → family "van der Maaten", given "L."; ``"Silver D"`` → family
    "Silver", given "D"; ``"Ashish Vaswani"`` → family "Vaswani"; ``"World Health
    Organization"`` → one organisation. A trailing "et al." is dropped. ``None`` for an empty
    name or "et al." alone.
    """
    text = _ET_AL_TAIL_RE.sub("", " ".join(name.split())).strip(" ,;")
    if not text or _ET_AL_RE.fullmatch(text):
        return None
    if "," in text and _organisation(text) is None:
        family, given = (part.strip() for part in text.split(",", 1))
        if family and given:
            return Author(family=family, given=given)
        text = family or given
    for pattern in (_COMPACT_RE, _FAMILY_DOTTED_RE):
        match = pattern.fullmatch(text)
        if match is not None:
            return _parts(match)
    return _given_family(text)


def _parts(match: re.Match[str]) -> Author:
    return Author(family=match.group("family").strip(), given=match.group("given").strip())


@dataclass(frozen=True, slots=True)
class _Style:
    """One way of printing an author list."""

    name: str
    block: re.Pattern[str]
    authors: Callable[[str], list[Author]]
    weight: float
    """Evidence that a match really is an author list."""


def _finder(pattern: re.Pattern[str]) -> Callable[[str], list[Author]]:
    def find(block: str) -> list[Author]:
        return [_parts(match) for match in pattern.finditer(block)]

    return find


def _given_family_authors(block: str) -> list[Author]:
    authors = (_given_family(match.group(0)) for match in _GIVEN_FAMILY_RE.finditer(block))
    return [author for author in authors if author is not None]


def _inverted_authors(block: str) -> list[Author]:
    first = _INVERTED_RE.match(block)
    if first is None:
        return []
    return [_parts(first), *_given_family_authors(block[first.end() :])]


def _block(name: str, *, first: str | None = None) -> re.Pattern[str]:
    return re.compile(rf"(?:{first or name})(?:{_SEP}(?:{name}))*")


_STYLES: tuple[_Style, ...] = (
    _Style("family-initials", _block(_NAME_FAMILY_INITIALS), _finder(_FAMILY_INITIALS_RE), 0.4),
    _Style("initials-family", _block(_NAME_INITIALS_FAMILY), _finder(_INITIALS_FAMILY_RE), 0.4),
    _Style("compact", _block(_NAME_COMPACT), _finder(_COMPACT_RE), 0.4),
    _Style(
        "inverted",
        _block(_NAME_GIVEN_FAMILY, first=_NAME_INVERTED),
        _inverted_authors,
        0.4,
    ),
    _Style("family-dotted", _block(_NAME_FAMILY_DOTTED), _finder(_FAMILY_DOTTED_RE), 0.35),
    _Style("given-family", _block(_NAME_GIVEN_FAMILY), _given_family_authors, 0.3),
)
_GIVEN_FAMILY_BLOCK = _STYLES[-1].block
_SINGLE_FULL_NAME_WEIGHT = 0.2
"""A lone "Given Family" name is weak evidence: "Deep Learning" has the same shape."""
_ORGANISATION_WEIGHT = 0.3


# --- what follows the author list -------------------------------------------------------------

_JOINTS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "paren-year",
        re.compile(
            rf"\s*[.,]?\s*\(\s*(?P<year>{_YEAR})[a-z]?(?:\s*[/–-]\s*\d{{2,4}}[a-z]?)?"
            r"(?:\s*,\s*[^()]{1,40})?\s*\)\s*[.,:]?\s*"
        ),
        0.2,
    ),
    (
        "paren-nodate",
        re.compile(
            r"\s*[.,]?\s*\(\s*(?:n\.\s?d\.?|in\s+press|forthcoming|no\s+date)\s*\)\s*[.,:]?\s*",
            re.IGNORECASE,
        ),
        0.15,
    ),
    ("dot-year", re.compile(rf"(?:\s*[.,]\s*|\s+)(?P<year>{_YEAR})[a-z]?\s*[.,:]\s+"), 0.2),
    ("colon", re.compile(r"\s*:\s+"), 0.15),
    ("period", re.compile(r"\s*\.\s+|(?<=\.)\s+"), 0.1),
    ("comma", re.compile(r"\s*,\s+"), 0.0),
)
_COMMA_STYLES = frozenset({"initials-family", "given-family", "inverted"})
"""Author styles that may be followed by a title set off with commas (Elsevier, APS, AMS)."""


@dataclass(frozen=True, slots=True)
class _Block:
    end: int
    authors: tuple[Author, ...]
    truncated: bool
    weight: float
    style: str


def _marker_end(text: str) -> int:
    match = _MARKER_RE.match(text)
    return match.end() if match else len(text) - len(text.lstrip())


_MARKER_RE = re.compile(
    rf"\s*(?:\[\s*[\w+.\-: ]{{1,12}}\s*\]|\(\s*\d{{1,4}}\s*\)|\d{{1,4}}\s*[.)](?=\s)"
    rf"|\d{{1,3}}\s+(?={_U}))\s*"
)


_SURNAME_FIRST_STYLES = frozenset({"compact", "family-dotted"})
"""Styles that would read "Christopher M. Bishop" as the name "Christopher M." and a title."""
_AFTER_NAMES_RE = re.compile(r"\s*(?:[.,:;(“\"]|et\.?\s*al\b|and\s+others\b)")


def _blocks(text: str, start: int) -> Iterator[_Block]:
    """Every author style that matches at ``start``, with the list's end and its authors."""
    full_names = _GIVEN_FAMILY_BLOCK.match(text, start)
    # Only a list of full names that ends where author lists end counts: in "Kitchin N. Safety
    # and efficacy..." the last "name" runs into the title.
    full_names_end = (
        full_names.end()
        if full_names is not None and _AFTER_NAMES_RE.match(text, full_names.end())
        else -1
    )
    for style in _STYLES:
        match = style.block.match(text, start)
        if match is None:
            continue
        if style.name in _SURNAME_FIRST_STYLES and full_names_end > match.end():
            continue
        end = match.end()
        authors = style.authors(match.group(0))
        if not authors:
            continue
        truncated = False
        et_al = _ET_AL_RE.match(text, end)
        if et_al is not None:
            end, truncated = et_al.end(), True
        for extra in (_EDITOR_RE, _GROUP_NOTE_RE):
            skipped = extra.match(text, end)
            if skipped is not None:
                end = skipped.end()
        weight = style.weight
        if style.name == "given-family" and len(authors) == 1 and not truncated:
            weight = _SINGLE_FULL_NAME_WEIGHT
        if len(authors) == 1 and authors[0].given is None:
            weight = max(weight, _ORGANISATION_WEIGHT)
        yield _Block(end, tuple(authors), truncated, weight, style.name)


# --- titles -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Title:
    start: int
    end: int
    tail: int
    """Where the rest of the reference (venue, numbers, year) starts."""
    kind: str | None
    """What the rest looks like: "in", "journal", "publisher", "preprint", "end"..."""
    weight: float


_STRONG_TAIL_WEIGHT = 0.3
_NAMED_TAIL_WEIGHT = 0.2
_UNKNOWN_TAIL_WEIGHT = 0.05
_END_TAIL_WEIGHT = 0.15
_QUOTE_WEIGHT = 0.35
_QUOTE_TAIL_BONUS = 0.05

_QUOTES = {"“": "”", "„": "“”", '"': '"', "‘": "’", "'": "'", "«": "»", "‹": "›"}
_SINGLE_QUOTES = frozenset("‘'")


def _quoted_title(text: str, pos: int) -> _Title | None:
    """A title in quotation marks starting at ``pos``: “Title,” "Title." 'Title' ``Title''."""
    closers: tuple[str, ...]
    if text.startswith("``", pos):
        opener, closers = "``", ("''",)
    elif pos < len(text) and text[pos] in _QUOTES:
        opener = text[pos]
        closers = tuple(_QUOTES[opener])
    else:
        return None
    begin = pos + len(opener)
    index = begin
    while index < len(text):
        closer = next((c for c in closers if text.startswith(c, index)), None)
        if closer is not None and not _inside_word(text, index, closer, opener):
            return _quoted_span(text, begin, index, index + len(closer), opener)
        index += 1
    return None


def _inside_word(text: str, index: int, closer: str, opener: str) -> bool:
    """Whether a single-quote closer is really an apostrophe ("don't", "Barney's")."""
    if opener not in _SINGLE_QUOTES and opener != "`":
        return False
    after = text[index + len(closer) : index + len(closer) + 1]
    return bool(after) and after.isalpha()


def _quoted_span(text: str, begin: int, close: int, after: int, opener: str) -> _Title | None:
    start, end = _trim(text, begin, close)
    content = text[start:end]
    words = len(content.split())
    if not any(char.isalpha() for char in content) or end - start > _MAX_TITLE_CHARS:
        return None
    if opener in _SINGLE_QUOTES and words < 2:
        return None
    tail = _skip(text, after, " \t\n,.;:")
    kind = _tail_kind(text, tail)
    weight = _QUOTE_WEIGHT + (_QUOTE_TAIL_BONUS if kind is not None else 0.0)
    return _Title(start, end, tail, kind, weight)


def _skip(text: str, pos: int, chars: str) -> int:
    while pos < len(text) and text[pos] in chars:
        pos += 1
    return pos


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """``start`` and ``end`` moved past surrounding spaces and trailing ``,.;:``."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ",.;:"):
        end -= 1
    return start, end


# A full stop, question mark or exclamation mark followed by a space or the end: where a title
# may end. What decides is what comes after it.
_BOUNDARY_RE = re.compile(r"[.?!]+[\"'”’)\]]*(?=\s|$)")
_WORD_BEFORE_RE = re.compile(r"([^\s(\[\"“‘]+)$")
# Abbreviations that end with a full stop inside titles; never the end of a title.
_ABBREVIATIONS = frozenset(
    {
        "vs",
        "e.g",
        "i.e",
        "cf",
        "ca",
        "approx",
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "st",
        "mt",
        "ft",
        "no",
        "nos",
        "vol",
        "vols",
        "fig",
        "figs",
        "eq",
        "eqs",
        "jr",
        "sr",
        "inc",
        "ltd",
        "co",
        "corp",
        "u.s",
        "u.k",
        "e.u",
        "u.n",
        "u.s.a",
        "ph.d",
        "al",
        "bros",
        "dept",
        "univ",
        "gen",
        "gov",
        "op",
        "viz",
        "resp",
        "w.r.t",
        "sp",
        "spp",
        "var",
        "subsp",
    }
)
# Words that may start the rest of a reference although they are not capitalised.
_LOWER_STARTERS_RE = re.compile(
    r"(?:ar[xX]iv|bio[rR]xiv|med[rR]xiv|chem[rR]xiv|in\b|pp?\.|pages?\b|vol\b|doi\b|https?:"
    r"|www\.|e-?print|preprint|available|retrieved|accessed|isbn|url\b)",
    re.IGNORECASE,
)
_LINK_RE = re.compile(r"https?://|www\.|\bdoi\s*:|\b10\.\d{4,9}/", re.IGNORECASE)


def _sentence_title(text: str, start: int) -> _Title | None:
    """A title that ends with a full stop (or ``?``/``!``) followed by a recognisable rest.

    The first end followed by something that looks like the rest of a reference (a venue, a
    publisher, numbers, a link) wins. Failing that, the first plain sentence end is taken with
    little confidence, and a title running to the end of the string with a little more.
    """
    link = _LINK_RE.search(text, start)
    stop = link.start() if link else len(text)
    fallback: tuple[int, int] | None = None
    for count, match in enumerate(_BOUNDARY_RE.finditer(text, start)):
        mark = match.start()
        if mark >= stop or mark - start > _MAX_TITLE_CHARS or count >= _MAX_TITLE_ENDS:
            break
        end = mark + 1 if text[mark] in "?!" else mark
        follow = _skip(text, match.end(), " \t\n")
        if follow >= len(text):
            if fallback is not None:
                break
            title_start, title_end = _trim(text, start, end)
            return _Title(title_start, title_end, follow, "end", _END_TAIL_WEIGHT)
        weak = _boundary_strength(text, start, match, follow)
        if weak is None:
            continue
        kind = _tail_kind(text, follow)
        if kind is not None:
            # "Title. Absolutely Maybe. https://..." – a short capitalised name between the two
            # ends is a blog, series or venue this module does not know, not more of the title.
            if fallback is not None and _looks_like_name(text[fallback[1] : end]):
                title_start, title_end = _trim(text, start, fallback[0])
                return _Title(title_start, title_end, fallback[1], None, _NAMED_TAIL_WEIGHT)
            title_start, title_end = _trim(text, start, end)
            return _Title(title_start, title_end, follow, kind, _STRONG_TAIL_WEIGHT)
        if not weak and fallback is None:
            fallback = (end, follow)
    if fallback is not None:
        title_start, title_end = _trim(text, start, fallback[0])
        return _Title(title_start, title_end, fallback[1], None, _UNKNOWN_TAIL_WEIGHT)
    if link is not None and stop - start <= _MAX_TITLE_CHARS:
        title_start, title_end = _trim(text, start, stop)
        return _Title(title_start, title_end, stop, "locator", _STRONG_TAIL_WEIGHT)
    return None


_SMALL_WORDS = frozenset(
    {"of", "the", "and", "for", "in", "on", "at", "to", "a", "an", "&", "de", "la", "le", "und"}
)


def _looks_like_name(segment: str) -> bool:
    """Whether ``segment`` reads as a proper name ("Absolutely Maybe", "Edinburgh Research
    Archive") rather than a sentence ("III. The role of exact exchange")."""
    words = [word.strip(".,:;()") for word in segment.split()]
    words = [word for word in words if word]
    if not 1 <= len(words) <= 8:
        return False
    return all(
        word.lower() in _SMALL_WORDS or word[0].isupper() or word[0].isdigit() for word in words
    ) and not all(word.isupper() for word in words)


def _boundary_strength(text: str, start: int, match: re.Match[str], follow: int) -> bool | None:
    """``None`` when the mark cannot end a title, ``True`` when it may only if a recognisable
    rest follows (after a lone capital such as "vitamin D."), ``False`` when it may."""
    mark = match.start()
    punctuation = match.group(0)
    if punctuation.startswith(".."):
        return None
    following = text[follow]
    if following.islower() and not _LOWER_STARTERS_RE.match(text, follow):
        return None
    if punctuation[0] != ".":
        return False
    before = _WORD_BEFORE_RE.search(text, start, mark)
    word = before.group(1) if before else ""
    if word.lower() in _ABBREVIATIONS:
        return None
    letters = word.replace(".", "")
    return bool(letters) and len(letters) <= 2 and letters.isalpha() and letters.isupper()


def _comma_title(text: str, start: int) -> _Title | None:
    """A title set off with commas: ``A. Author, Title, J. Abbrev. 1 (2020) 3.``

    A comma inside parentheses does not end a title: in ``A. Author, Title (Publisher, City,
    1976).`` the title ends at the publisher's note. A journal name with its volume (``Science
    306`` in ``A. Author, Science 306, 666 (2004).``) is not a title.
    """
    for match in re.finditer(r"(?<=[^\s,]),\s+", text[start : start + _MAX_TITLE_CHARS]):
        follow = start + match.end()
        title_start, title_end = _trim(text, start, start + match.start())
        value = text[title_start:title_end]
        if value.count("(") > value.count(")"):
            opening = text.rfind("(", start, title_end)
            note = _PUBLISHER_NOTE_RE.match(text, opening)
            if note is not None and _REFERENCE_END_RE.fullmatch(text, note.end()) is not None:
                title_start, title_end = _trim(text, start, opening)
                return _Title(title_start, title_end, opening, "publisher", _STRONG_TAIL_WEIGHT)
            continue
        if _JOURNAL_VOLUME_RE.fullmatch(value):
            continue
        kind = _tail_kind(text, follow)
        if kind is not None and kind != "end":
            return _Title(title_start, title_end, follow, kind, _STRONG_TAIL_WEIGHT)
    return None


# --- what follows the title -------------------------------------------------------------------

_TAIL_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("in", re.compile(r"(?:In|in)\s*:\s*|(?:In|in)\s+(?=[\"“A-Z0-9])")),
    (
        "preprint",
        re.compile(
            r"(?:ar[xX]iv|CoRR|bio[rR]xiv|med[rR]xiv|Chem[rR]xiv|PsyArXiv|SocArXiv|SSRN"
            r"|Research Square|Preprints?\b|preprint\b)"
        ),
    ),
    (
        "thesis",
        re.compile(
            r"(?:Ph\.?\s?D\.?|PhD|Doctoral|Master['’]?s?|M\.?\s?Sc\.?|MSc|Bachelor['’]?s?"
            r"|Diploma|Habilitation)\s+(?:[Tt]hesis|[Dd]issertation)|(?:Thesis|Dissertation)\b"
        ),
    ),
    (
        "report",
        re.compile(
            r"(?:Technical|Tech\.|Research|Internal)\s+[Rr]ep(?:ort|\.)|(?:NBER\s+)?Working\s+"
            r"[Pp]aper|White\s+[Pp]aper|Discussion\s+[Pp]aper|Policy\s+[Bb]rief|Lecture\s+"
            r"[Nn]otes|Report\b|Unpublished|Manuscript\b|Patent\b"
            r"|(?:Quarterly|Progress|Annual|Final|Activity)\s+[Rr]eport\b"
        ),
    ),
    (
        "contributors",
        re.compile(
            r"(?:Translated|Edited|Introduced|Illustrated)\s+by\b|(?:Trans|Ed|Eds)\.\s"
            r"|With\s+an?\s+(?:introduction|foreword)"
        ),
    ),
    (
        "locator",
        re.compile(
            r"(?:pp?\.\s*\d|pages?\s+\d|[Vv]ol(?:ume)?\.?\s*\d|doi\b|DOI\b|https?://|www\."
            r"|Available\b|Retrieved\b|Accessed\b|URL\b|ISBN\b|ISSN\b|\[Online\]|\d)"
        ),
    ),
)
# Words of proceedings and journal names that are abbreviated with a full stop although they
# have more than five letters (shorter capitalised words with a stop count anyway).
_VENUE_ABBREVIATIONS = frozenset(
    {
        "acoust",
        "aerosp",
        "agric",
        "algorithm",
        "allergy",
        "anesth",
        "anesthesiol",
        "anthropol",
        "appl",
        "archaeol",
        "assoc",
        "astron",
        "astrophys",
        "autom",
        "behav",
        "biochem",
        "bioinform",
        "biomed",
        "biotechnol",
        "cardiol",
        "commun",
        "comput",
        "condens",
        "constr",
        "control",
        "crystallogr",
        "dermatol",
        "differ",
        "discov",
        "ecol",
        "econ",
        "educ",
        "electron",
        "endocrinol",
        "entomol",
        "environ",
        "epidemiol",
        "ergon",
        "evol",
        "gastroenterol",
        "genet",
        "geogr",
        "geophys",
        "gynecol",
        "hematol",
        "hepatol",
        "hydrol",
        "immunol",
        "infect",
        "inform",
        "intell",
        "internat",
        "learn",
        "linguist",
        "manag",
        "mater",
        "meteorol",
        "methodol",
        "microbiol",
        "nanotechnol",
        "nephrol",
        "netw",
        "neurol",
        "neuropsychol",
        "neurosci",
        "nutr",
        "obstet",
        "oceanogr",
        "oncol",
        "ophthalmol",
        "optim",
        "pathol",
        "pattern",
        "pediatr",
        "pharmacol",
        "philos",
        "photon",
        "physiol",
        "polit",
        "probab",
        "proceed",
        "process",
        "psychiatr",
        "psychol",
        "radiol",
        "recognit",
        "rehabil",
        "represent",
        "rheumatol",
        "robot",
        "signal",
        "sociol",
        "softw",
        "spectrosc",
        "statist",
        "struct",
        "sustain",
        "symp",
        "technol",
        "theor",
        "toxicol",
        "transp",
        "urol",
        "veterin",
        "virol",
        "workshop",
    }
)
_PUBLISHER_WORDS = (
    r"Press|Publishers?|Publishing|Publications|Verlag|Books|Editions|Éditions|Associates"
    r"|Springer|Elsevier|Wiley|Routledge|Pearson|Prentice[\s-]Hall|McGraw[\s-]Hill"
    r"|Addison[\s-]Wesley|O['’]Reilly|Penguin|Random\s+House|Macmillan|Palgrave|SAGE|Sage"
    r"|Taylor\s*(?:&|and)\s*Francis|CRC|Norton|Knopf|Vintage|Harper(?:Collins)?|Crown|Verso"
    r"|Simon\s*(?:&|and)\s*Schuster|Blackwell|De\s+Gruyter|Brill|Kluwer|Morgan\s+Kaufmann"
    r"|Curran|World\s+Scientific|Dover|ProQuest|Bloomsbury|Hachette|Little,\s+Brown"
)
_PUBLISHER_NAME_WORD = rf"(?:{_U}[\w&'’.-]*|of|and|&|the|for|de)"
_PUBLISHER_RE = re.compile(
    rf"(?:{_U}[\w.&'’-]*\s+){{0,6}}?(?:{_PUBLISHER_WORDS})\b"
    # "City: Publisher" or "City, Region: Publisher", then a year or nothing more. Without that
    # end, a title such as "Adam: A method for..." would read as a place and a publisher.
    rf"|(?:{_U}[\w'’.-]+\s?){{1,3}}(?:,\s*{_U}[\w.]+)?\s*:\s*{_PUBLISHER_NAME_WORD}"
    rf"(?:\s+{_PUBLISHER_NAME_WORD}){{0,6}}\s*(?:[.,;]\s*(?:{_YEAR}\b|$)|$)"
)
# A journal name: capitalised words and abbreviations ("J. Mach. Learn. Res."), the small
# words journal names contain ("of", "the", "&"...), and names such as "eLife". A full stop
# belongs to a name only after an abbreviation: "Learning. Springer" is two sentences.
_ABBREVIATED = "|".join(sorted(_VENUE_ABBREVIATIONS, key=len, reverse=True))
_JOURNAL_WORD = (
    rf"(?:(?:{_U}\.){{2,}}|{_U}[{_LOWER}]{{0,4}}\.|(?i:{_ABBREVIATED})\."
    rf"|{_U}[{_UPPER}{_LOWER}'’-]*|[a-z]{{1,2}}{_U}[{_UPPER}{_LOWER}]*"
    r"|of|the|and|for|in|on|de|des|der|du|di|la|le|für|und|et|y|a|an|to|at|with|&)"
)
_JOURNAL_RE = re.compile(
    rf"(?P<name>{_JOURNAL_WORD}(?:(?:\s+|\s*[:–—]\s*|-)(?:{_JOURNAL_WORD})){{0,20}}?)"
    rf"(?=\.?\s*[,;:]?\s*(?:(?:vol(?:ume)?\.?|no\.)\s*)?(?:\(\d+\)\s*)?\d"
    rf"|[,.;]\s*(?:[A-Z][a-z]{{2,8}}\.?\s+)?{_YEAR}\b|\.?\s*\(\s*{_YEAR}\s*\))"
)
_STRONG_TAILS = frozenset(
    {"in", "preprint", "thesis", "report", "contributors", "publisher", "journal", "locator"}
)


def _tail_kind(text: str, pos: int) -> str | None:
    """What the text at ``pos`` looks like, when it looks like the rest of a reference."""
    if pos >= len(text):
        return "end"
    for kind, pattern in _TAIL_RES:
        if pattern.match(text, pos):
            return kind
    if _PUBLISHER_RE.match(text, pos):
        return "publisher"
    if _journal_name(text, pos) is not None:
        return "journal"
    return None


# A journal name in sentence case, as Google Scholar exports it, then the volume (issue and
# pages) and the year at the end: "Advances in neural information processing systems, 30, 2017."
_SENTENCE_CASE_PAGE = r"[A-Za-z]{0,2}\d{1,7}"
_SENTENCE_CASE_JOURNAL_RE = re.compile(
    rf"(?P<name>{_U}[{_UPPER}{_LOWER}]+(?:\s+(?:[{_LOWER}]+|{_U}[{_UPPER}{_LOWER}]*|&)){{1,11}}),"
    rf"\s*\d{{1,5}}(?:\s*\(\d{{1,5}}\))?"
    rf"(?:\s*:\s*{_SENTENCE_CASE_PAGE}(?:\s*[-–—]+\s*{_SENTENCE_CASE_PAGE})?)?"
    rf"\s*,\s*{_YEAR}[a-z]?"
)


def _journal_name(text: str, pos: int) -> str | None:
    match = _JOURNAL_RE.match(text, pos)
    if match is None:
        sentence_case = _SENTENCE_CASE_JOURNAL_RE.match(text, pos)
        if sentence_case is None or _REFERENCE_END_RE.fullmatch(text, sentence_case.end()) is None:
            return None
        return sentence_case.group("name")
    name = match.group("name").strip()
    words = [word for word in re.split(r"[\s:–—-]+", name) if word]
    # Small words alone are not a journal ("the 2019"); one capitalised word is ("Nature").
    if not any(word[0].isupper() for word in words):
        return None
    return name


def _venue(text: str, pos: int, kind: str | None) -> str | None:
    if kind == "in":
        return _venue_after_in(text, pos)
    if kind == "journal":
        name = _journal_name(text, pos)
        return _clean_venue(name) if name else None
    if kind == "preprint":
        match = re.match(r"[\w ]+?(?=\s+(?:preprint|ar[xX]iv:)|[\s,.:;]|$)", text[pos:])
        return match.group(0) if match else None
    return None


_IN_RE = re.compile(r"(?:In|in)\s*:?\s*")
_EDITORS_BEFORE_VENUE_RE = re.compile(
    r"[^()]{0,250}?\((?:[Ee]ds?|[Ee]ditors?|[Hh]rsg)\.?\)\s*[,.:]?\s*"
)
_VENUE_STOP_RE = re.compile(
    r"[,;]|\s+\((?![A-Z][A-Za-z]*[A-Z])|\s\d+\s*[-–—]+\s*\d+|\.\s+(?=[a-z\d(]|pp\b|Vol\b|doi\b)"
    r"|\.\s+(?=[A-Z])"
)


def _venue_after_in(text: str, pos: int) -> str | None:
    """The container after "In": "In Proc. IEEE Conf. ... (CVPR), Jun. 2016" → the name."""
    match = _IN_RE.match(text, pos)
    begin = match.end() if match else pos
    editors = _EDITORS_BEFORE_VENUE_RE.match(text, begin)
    if editors is not None:
        begin = editors.end()
    index = begin
    while index < len(text):
        stop = _VENUE_STOP_RE.search(text, index)
        if stop is None:
            return _clean_venue(text[begin:])
        if stop.group(0).startswith(".") and _abbreviated_word_before(text, begin, stop.start()):
            index = stop.end()
            continue
        return _clean_venue(text[begin : stop.start()])
    return None


def _abbreviated_word_before(text: str, begin: int, mark: int) -> bool:
    before = _WORD_BEFORE_RE.search(text, begin, mark)
    word = before.group(1) if before else ""
    if not word or not word[0].isupper():
        return False
    letters = word.replace(".", "").lower()
    return len(letters) <= 5 or letters in _VENUE_ABBREVIATIONS


def _clean_venue(name: str) -> str | None:
    venue = name.strip().rstrip(",;:").strip()
    # "JAMA." and "N Engl J Med." end a sentence; "Phys. Rev. Lett." keeps its last stop.
    if venue.endswith(".") and "." not in venue[:-1]:
        venue = venue[:-1].rstrip()
    if len(venue) < 2 or not any(char.isalpha() for char in venue):
        return None
    return venue


# --- years ------------------------------------------------------------------------------------

_MASK_RES = (
    re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE),
    re.compile(r"\b(?:doi|DOI)\s*:?\s*10\.\S+"),
    re.compile(r"\b10\.\d{4,9}/\S+"),
    re.compile(r"\bar[xX]iv\s*:?\s*[\w.\-/]+"),
    re.compile(r"\babs/[\w.\-/]+"),
    re.compile(r"\bISBN[\d\s:Xx-]{10,22}", re.IGNORECASE),
    re.compile(r"\b(?:pp?\.|pages?)\s*[A-Za-z]?\d+(?:\s*[-–—]+\s*[A-Za-z]?\d+)?"),
    re.compile(r"(?<![\d.])\d+\s*[-–—]{1,2}\s*\d+(?![\d.])"),
)
_YEAR_CUES = (
    # (2015), (Jun. 2016), (IEEE, 2016), (July 1978)
    re.compile(rf"\((?:[^()]{{0,40}}?[\s,])?(?P<year>{_YEAR})[a-z]?\)"),
    # Vancouver: 2020;323 and 2017 Feb 2;542
    re.compile(
        rf"(?<![\d.])(?P<year>{_YEAR})[a-z]?(?:\s+[A-Z][a-z]{{2,8}}\.?(?:\s+\d{{1,2}})?)?\s*;"
    ),
    # , 2019. / , Jun. 2017, / , 7 Dec. 1993.
    re.compile(
        rf"[,.;:]\s*(?:(?:\d{{1,2}}\s+)?[A-Z][a-z]{{2,8}}\.?\s+(?:\d{{1,2}},?\s+)?)?"
        rf"(?P<year>{_YEAR})[a-z]?\s*(?=[.,;)]|$)"
    ),
)
_ANY_YEAR_RE = re.compile(rf"(?<![\d./])(?P<year>{_YEAR})[a-z]?(?![\d/])")


def mask_identifiers(text: str) -> str:
    """``text`` with links, identifiers and page ranges blanked out, offsets unchanged.

    What is left of a number is then a volume, an issue or a year, never part of a DOI
    ("10.1103/PhysRevLett.116.061102"), an arXiv id ("2001.08361") or a page range.
    """
    for pattern in _MASK_RES:
        text = pattern.sub(lambda match: " " * len(match.group(0)), text)
    return text


def _tail_year(masked: str, start: int) -> int | None:
    """The year printed after the title, or ``None`` when there is none or several disagree."""
    tail = masked[start:]
    for cue in _YEAR_CUES:
        years = [int(match.group("year")) for match in cue.finditer(tail)]
        if years:
            return years[-1]
    distinct = {int(match.group("year")) for match in _ANY_YEAR_RE.finditer(tail)}
    return distinct.pop() if len(distinct) == 1 else None


# --- references printed without a title -------------------------------------------------------

# Words that journal names abbreviate with a full stop (ISO 4 and CASSI forms), besides the
# longer ones in _VENUE_ABBREVIATIONS. A journal name starts with one of these, a single capital
# ("J.", "Z."), a dotted acronym ("U.S.A.") or a word without a full stop, and another word may
# carry a full stop only after abbreviations alone: a full stop after any other word ("Films.",
# "Easy.") ends a sentence, so a title is never read as part of a name.
_JOURNAL_ABBREVIATIONS = frozenset(
    {
        "abh",
        "acad",
        "acc",
        "accel",
        "adv",
        "akad",
        "am",
        "anal",
        "angew",
        "ann",
        "annu",
        "arch",
        "astropart",
        "atmos",
        "aust",
        "ber",
        "biol",
        "biophys",
        "br",
        "braz",
        "bull",
        "can",
        "catal",
        "chem",
        "chim",
        "chin",
        "cim",
        "class",
        "clin",
        "comp",
        "compd",
        "coord",
        "cosmochim",
        "cosmol",
        "cryst",
        "curr",
        "dev",
        "dokl",
        "dtsch",
        "ed",
        "electr",
        "electrochem",
        "electrochim",
        "eng",
        "engl",
        "eur",
        "exp",
        "fiz",
        "found",
        "fr",
        "funct",
        "fundam",
        "gen",
        "geochim",
        "geol",
        "ges",
        "grav",
        "gravit",
        "helv",
        "inf",
        "inorg",
        "inst",
        "instrum",
        "int",
        "izv",
        "jpn",
        "lect",
        "lett",
        "lond",
        "macromol",
        "magn",
        "mat",
        "math",
        "mech",
        "med",
        "met",
        "metall",
        "meth",
        "mod",
        "mol",
        "mon",
        "nachr",
        "nat",
        "natl",
        "not",
        "nucl",
        "opt",
        "org",
        "pac",
        "part",
        "pharm",
        "phil",
        "photochem",
        "phys",
        "polym",
        "preuss",
        "proc",
        "prog",
        "publ",
        "quant",
        "radiat",
        "rec",
        "rel",
        "relat",
        "relativ",
        "rep",
        "res",
        "rev",
        "riv",
        "roy",
        "russ",
        "sci",
        "sect",
        "semicond",
        "ser",
        "sitzungsber",
        "soc",
        "sov",
        "stat",
        "supercond",
        "suppl",
        "surf",
        "synth",
        "syst",
        "tech",
        "temp",
        "trans",
        "univ",
        "usp",
        "vac",
        "wiss",
        "zh",
    }
)
_LISTED_ABBREVIATIONS = _JOURNAL_ABBREVIATIONS | _VENUE_ABBREVIATIONS
_ALL_JOURNAL_ABBREVIATIONS = "|".join(sorted(_LISTED_ABBREVIATIONS, key=len, reverse=True))
_SHORT_JOURNAL_ABBREVIATIONS = "|".join(sorted(_JOURNAL_ABBREVIATIONS, key=len, reverse=True))
_JOURNAL_SMALL_WORDS = frozenset({"of", "the", "and", "&", "for", "in", "on", "de", "der", "für"})

# One word of an abbreviated journal name, in the order tried: a dotted acronym, an abbreviation,
# a single capital with a full stop, a capitalised word or acronym without one ("Science",
# "JETP", the section letter of "Phys. Rev. B"), a place in parentheses ("(Leipzig)") and the
# small words of names such as "Annalen der Physik".
_JOURNAL_TOKEN = (
    rf"(?:(?:{_U}\.){{2,}}"
    rf"|(?={_U})(?i:{_ALL_JOURNAL_ABBREVIATIONS})\."
    rf"|{_U}\."
    rf"|{_U}[{_UPPER}{_LOWER}]*(?![{_UPPER}{_LOWER}.'’-])"
    rf"|\((?:{_U}[{_LOWER}]+|(?:{_U}\.){{1,3}})\)"
    rf"|(?:{'|'.join(sorted(_JOURNAL_SMALL_WORDS, key=len, reverse=True))})(?![{_LOWER}]))"
)
# The last word may be an abbreviation not listed above ("J. Cheminf."): the numbers must follow
# it directly, so it cannot be the last word of a sentence.
_LAST_JOURNAL_ABBREVIATION = rf"{_U}[{_LOWER}]{{1,12}}\.(?=\s*,?\s*\d)"
# So may a word after the first, when only abbreviations come before it ("Sitzungsber. K.
# Preuss. Akad. Wiss."): :func:`_abbreviated_journal` turns away one that follows a full word,
# as the last word of a title does ("Carbon Films. Science").
_INNER_JOURNAL_ABBREVIATION = rf"{_U}[{_LOWER}]{{1,12}}\.(?=\s)"
# Between two words: a space, a colon ("J. Phys.: Condens. Matter") or the comma before the
# edition or section of a name ("Angew. Chem., Int. Ed.", "Nucl. Instrum. Methods, Sect. A").
_JOURNAL_SEPARATOR = r"(?:\s+|:\s+|,\s+(?=(?:Int|Sect|Ser|Part)\.\s))"
_JOURNAL_NAME = (
    rf"{_JOURNAL_TOKEN}"
    rf"(?:{_JOURNAL_SEPARATOR}(?:{_JOURNAL_TOKEN}|{_INNER_JOURNAL_ABBREVIATION})){{0,11}}"
    rf"(?:{_JOURNAL_SEPARATOR}{_LAST_JOURNAL_ABBREVIATION})?"
)
_JOURNAL_NAME_RE = re.compile(_JOURNAL_NAME)
_JOURNAL_WORD_RE = re.compile(rf"{_JOURNAL_TOKEN}|{_U}[{_LOWER}]{{1,12}}\.")
"""The words of a name that :data:`_JOURNAL_NAME_RE` matched."""
_JOURNAL_MAX_WORDS = 5
"""Most full words (not abbreviations) in a journal name; more read as a title."""
# A book's publisher, place and year in parentheses, as physics styles print them.
_PUBLISHER_NOTE_RE = re.compile(
    rf"\(\s*[^()]{{2,150}}?,\s*(?:[A-Z][a-z]{{2,8}}\.?\s+)?{_YEAR}[a-z]?\s*\)"
)
_JOURNAL_INITIALS = frozenset({"J.", "Z.", "Q.", "C.", "R."})
"""Single letters that start journal names: Journal, Zeitschrift, Quarterly, Comptes, Royal."""
_TWO_INITIALS = frozenset({("J.", "R."), ("C.", "R."), ("Q.", "J.")})
"""J. R. Soc. Interface, C. R. Phys., Q. J. R. Meteorol. Soc."""
# A journal name and its volume ("Science 306", "Phys. Rev. Lett. 116"), or abbreviations alone
# ("Phys", "J. Am"): what a title-less reference leaves where a title would be.
_JOURNAL_VOLUME_RE = re.compile(rf"\A{_JOURNAL_NAME}\s+(?!{_YEAR}\b)\d{{1,5}}[A-Za-z]?\Z")
_JOURNAL_ABBREVIATIONS_ONLY_RE = re.compile(
    rf"\A(?:(?:(?={_U})(?i:{_SHORT_JOURNAL_ABBREVIATIONS})|{_U})\.\s+)*"
    rf"(?={_U})(?i:{_SHORT_JOURNAL_ABBREVIATIONS})\Z"
)

_PAGE = r"[A-Za-z]{0,2}\d{1,7}[a-z]?"
_PAGE_RANGE_SEPARATOR_RE = re.compile(r"\s*[-–—−‐‑]{1,2}\s*")
_PAGES = rf"(?P<pages>(?P<page>{_PAGE})(?:\s*[-–—−‐‑]{{1,2}}\s*{_PAGE})?)"
_VOLUME = r"(?P<volume>\d{1,5})(?:\s*\([^()\s]{1,12}\))?"
_IN_PARENTHESES_YEAR = rf"\(\s*(?:[A-Z][a-z]{{2,8}}\.?\s+)?(?P<year>{_YEAR})\s*\)"
_NUMBERS_WITH_YEAR = (
    # APS, AIP, Science, Nature: "306, 666 (2004)", "521(7553), 436–444 (2015)".
    re.compile(rf"\s+{_VOLUME}\s*,\s*{_PAGES}\s*{_IN_PARENTHESES_YEAR}"),
    # Elsevier, AMS: "716 (2012) 1–29", "9 (8) (1997) 1735–1780", "28 (1949), 656–715".
    re.compile(rf"\s+{_VOLUME}\s*{_IN_PARENTHESES_YEAR}\s*,?\s*{_PAGES}"),
    # ACS: "2010, 132, 1234–1240".
    re.compile(rf"\s+(?P<year>{_YEAR})\s*,\s*{_VOLUME}\s*,\s*{_PAGES}"),
    # RSC: ", 2010, 132, 1234".
    re.compile(rf"\s*,\s*(?P<year>{_YEAR})\s*,\s*{_VOLUME}\s*,\s*{_PAGES}"),
)
# After a year printed before the journal (IOP, Harvard): "21 395502", "306, 666", "306:666–669".
_NUMBERS_WITHOUT_YEAR = re.compile(rf"\s*,?\s+{_VOLUME}\s*(?:[,:]\s*|\s+){_PAGES}")
# What may follow the numbers: links and identifiers, notes in brackets such as
# "[arXiv:hep-th/9711200]", and access dates. Each item is matched atomically and never given
# back, so a string that fails to match is rejected in linear time.
_REFERENCE_END_RE = re.compile(
    r"(?>\s*+(?:[.,;]\s*+)?(?:\[[^\[\]]{1,200}\]|(?:doi|DOI)\s*:?\s*10\.\S++"
    r"|(?:(?:URL|[Aa]vailable(?:\s+(?:at|from|online))?)\s*:?\s*)?(?:https?://|www\.)\S++"
    r"|ar[xX]iv\s*:\s*\S++"
    r"|\(?(?:[Aa]ccessed|[Rr]etrieved|[Vv]isited)(?:\s+on)?\s*:?\s*(?:\d{1,2}\s+)?"
    rf"(?:[A-Z][a-z]{{2,8}}\.?\s+)?(?:\d{{1,2}},?\s+)?(?:{_YEAR}(?:-\d\d-\d\d)?)\)?))*+"
    r"\s*+(?:[.,;]\s*+)?"
)

# Between the authors and the journal: a comma, a space after the initials or "et al.", a full
# stop, or (IOP, Harvard) the year.
_YEAR_GAP_RE = re.compile(
    rf"(?:\s*[.,]?\s*\(\s*(?P<paren>{_YEAR})[a-z]?\s*\)\s*[.,:]?"
    rf"|(?:\s*[.,]\s*|\s+)(?P<bare>{_YEAR})[a-z]?\s*[.,:]?)\s+\Z"
)
_COMMA_GAP_RE = re.compile(r"\s*,\s+\Z")
_SPACE_GAP_RE = re.compile(r"\s+\Z")
_PERIOD_GAP_RE = re.compile(r"\s*\.\s+\Z")
_JOURNAL_START_RE = re.compile(rf"(?<=\s){_U}")
_TRAILING_ET_AL_RE = re.compile(
    r"\s*[,;]?\s*(?:et\.?\s*al(?:ii|ia)?\b\.?|and\s+others\b|\.\.\.|…)\Z"
)
_TRAILING_GROUP_NOTE_RE = re.compile(
    rf"\s*\((?!\s*{_STATUS_NOTE}\s*\))(?![^()]*{_YEAR})[^()\d]{{2,150}}\)\Z", re.IGNORECASE
)
# A page footer that text extraction glued to the last reference on a page: "061102-9".
_PAGE_FOOTER_RE = re.compile(r"(?<=[.)\]])\s+\d{4,7}-\d{1,3}\s*\Z")
# Journals that an author's last initial "J." may precede in an ACS list, where "J." plus the
# name would be no journal: "Kohn, W.; Sham, L. J. Phys. Rev. 1965" is Sham, L. J., in Phys. Rev.
# Any other name after such a "J." starts with it: "Becke, A. D. J. Chem. Phys." is J. Chem. Phys.
_NAMES_AFTER_AN_INITIAL_J_RE = re.compile(
    r"(?:Phys\.\s+(?:Rev|Lett|Rep|Today|Fluids|Plasmas|Scr|Status|Chem\.\s+Chem)"
    r"|Chem\.\s+(?:Rev|Sci|Commun|Mater|Phys\.\s+Lett|Soc\.\s+Rev|Eur|Asian|Rec)"
    r"|Appl\.\s+Phys\.\s+Lett|Org\.\s+Lett|Mol\.\s+Phys|Comput\.\s+Phys\.\s+Commun"
    r"|Nucl\.\s+(?:Phys|Instrum)|Opt\.\s+(?:Lett|Express|Commun)|Rev\.\s+Mod|Am\.\s+J"
    r"|Nat\.\s+(?:Mater|Phys|Chem|Commun|Nanotechnol|Photonics|Catal|Energy|Rev)"
    r"|Nature|Science|Proc\.\s+Natl|Angew\.|Acc\.\s+Chem|Inorg\.|Nano\s|ACS\s|Adv\.\s+Mater)"
)
_UNTITLED_WEIGHT = 0.3
"""A journal name followed by volume, page and year, ending the reference: strong evidence."""


@dataclass(frozen=True, slots=True)
class _Coordinates:
    """A journal name with the numbers that follow it to the end of a reference."""

    venue: str
    volume: str
    pages: str
    year: int | None


def _abbreviated_journal(text: str, pos: int) -> re.Match[str] | None:
    """An abbreviated journal name starting at ``pos``, when the words there can form one."""
    match = _JOURNAL_NAME_RE.match(text, pos)
    if match is None:
        return None
    tokens = _JOURNAL_WORD_RE.findall(match.group(0))
    if not tokens or tokens[0] in _JOURNAL_SMALL_WORDS or tokens[0].startswith("("):
        return None
    if tokens[-1] in _JOURNAL_SMALL_WORDS:
        return None
    initials = [len(token) == 2 and token.endswith(".") for token in tokens]
    # An initial that starts no journal name ("G." in "Parr, R. G. Phys. Rev. B") is the last
    # author's, and so are two in a row ("A. D. J. Chem."), except those of the journals below.
    if initials[0] and tokens[0] not in _JOURNAL_INITIALS:
        return None
    if len(tokens) > 1 and initials[0] and initials[1] and tuple(tokens[:2]) not in _TWO_INITIALS:
        return None
    abbreviated = any(
        token.endswith(".") and not initial for token, initial in zip(tokens, initials, strict=True)
    )
    if any(initials) and not abbreviated:
        return None
    full = [_full_word(token) for token in tokens]
    if any(
        _unlisted_abbreviation(token) and any(full[:index])
        for index, token in enumerate(tokens[:-1])
    ):
        return None
    return match if sum(full) <= _JOURNAL_MAX_WORDS else None


def _full_word(token: str) -> bool:
    """A word of a journal name written out: "Science", "Gravity"; not "Phys." or "JETP"."""
    return len(token) > 1 and token[0].isupper() and token[1:].islower() and not token.endswith(".")


def _unlisted_abbreviation(token: str) -> bool:
    """A capitalised word with a full stop that is not a known abbreviation: "Preuss." would be
    one if it were not listed, as is "Films."."""
    return (
        len(token) > 2
        and token.endswith(".")
        and "." not in token[:-1]
        and token[:-1].lower() not in _LISTED_ABBREVIATIONS
    )


def _coordinates(text: str, pos: int, *, year_printed: bool) -> _Coordinates | None:
    """The journal, volume, pages and year from ``pos`` to the end of the reference.

    ``year_printed`` says that the year came before the journal (IOP, Harvard), so the numbers
    after it may lack one.
    """
    name = _abbreviated_journal(text, pos)
    if name is None:
        return None
    patterns = (*_NUMBERS_WITH_YEAR, _NUMBERS_WITHOUT_YEAR) if year_printed else _NUMBERS_WITH_YEAR
    for pattern in patterns:
        numbers = pattern.match(text, name.end())
        if numbers is None or _REFERENCE_END_RE.fullmatch(text, numbers.end()) is None:
            continue
        year = numbers.groupdict().get("year")
        return _Coordinates(
            venue=name.group(0),
            volume=numbers.group("volume"),
            pages=numbers.group("pages"),
            year=int(year) if year else None,
        )
    return None


def _untitled(text: str, start: int) -> _Candidate | None:
    """``text`` read as an author list followed by a journal, volume, pages and year.

    Every word that can start a journal name is tried from the left; the first that leaves a
    complete author list before it wins. Scanning from the left gives the journal the longest
    name, so "J. Am" in "B. C. Jones, J. Am. Chem. Soc., 2010" is not read as an author.
    """
    for match in _JOURNAL_START_RE.finditer(text, start + 1):
        pos = match.start()
        if _abbreviated_journal(text, pos) is None:
            continue
        candidate = _untitled_at(text, start, pos)
        if candidate is not None:
            return candidate
    return None


def _untitled_at(text: str, start: int, pos: int) -> _Candidate | None:
    """The reading with the journal name starting at ``pos``, when the text before it is a
    whole author list followed by one of the gaps that separate it from the journal."""
    year_gap = _YEAR_GAP_RE.search(text, start, pos)
    gaps: list[re.Match[str]] = [year_gap] if year_gap is not None else []
    gaps += [
        gap
        for pattern in (_COMMA_GAP_RE, _SPACE_GAP_RE, _PERIOD_GAP_RE)
        if (gap := pattern.search(text, start, pos)) is not None
    ]
    for gap in gaps:
        gap_year = gap.group("paren") or gap.group("bare") if gap is year_gap else None
        found = _coordinates(text, pos, year_printed=gap_year is not None)
        if found is None:
            continue
        block = _whole_author_list(text, start, gap.start())
        if block is None:
            continue
        if gap.re is _SPACE_GAP_RE and _initial_j(text, gap.start(), pos):
            return None
        year = found.year if found.year is not None else int(gap_year) if gap_year else None
        return _Candidate(
            title=None,
            authors=block.authors,
            truncated=block.truncated,
            year=year,
            venue=found.venue,
            confidence=round(min(block.weight + _UNTITLED_WEIGHT, 1.0), 2),
            block_end=gap.start(),
            volume=found.volume,
            pages=found.pages,
            form="journal",
        )
    return None


def _without_title(text: str, start: int) -> _Candidate | None:
    """The best reading of ``text`` that leaves no room for a title: a journal article
    (:func:`_untitled`), authors followed only by identifiers (:func:`_identifier_only`), or a
    chapter (:func:`_chapter`). The first that reaches :data:`MIN_CONFIDENCE` wins."""
    best: _Candidate | None = None
    for reading in (_untitled, _identifier_only, _chapter):
        candidate = reading(text, start)
        if candidate is not None and (best is None or candidate.confidence > best.confidence):
            best = candidate
        if best is not None and best.confidence >= MIN_CONFIDENCE:
            break
    return best


# --- references printed as authors and identifiers ---------------------------------------------

_LINK_OR_IDENTIFIER_RE = re.compile(
    r"\bar[xX]iv\s*:|\b(?:doi|DOI)\s*:?\s*10\.|https?://|www\.", re.IGNORECASE
)
_STATUS_NOTE_RE = re.compile(
    rf"\s*[,.]?\s*(?:\(\s*{_STATUS_NOTE}\s*\)|{_STATUS_NOTE}\b)", re.IGNORECASE
)


def _identifier_only(text: str, start: int) -> _Candidate | None:
    """``text`` read as an author list followed only by arXiv ids, DOIs or links (and notes in
    brackets), or by a note on the work's status: "S. A. Usman et al., arXiv:1508.02357.",
    "R. Schilling (unpublished)."."""
    best: _Candidate | None = None
    for block in _blocks(text, start):
        rest = block.end
        note = _STATUS_NOTE_RE.match(text, rest)
        if note is not None:
            rest = note.end()
        elif _LINK_OR_IDENTIFIER_RE.search(text, rest) is None:
            continue
        if _REFERENCE_END_RE.fullmatch(text, rest) is None:
            continue
        candidate = _Candidate(
            title=None,
            authors=block.authors,
            truncated=block.truncated,
            year=None,
            venue=None,
            confidence=round(min(block.weight + _UNTITLED_WEIGHT, 1.0), 2),
            block_end=block.end,
            form="identifier",
        )
        if best is None or candidate.confidence > best.confidence:
            best = candidate
    return best


# --- chapters printed without a title of their own ---------------------------------------------

# After the authors: ", in " (APS, AIP) or ". In " before the book, or a comma alone when the
# editors that follow the book show it is one.
_CHAPTER_IN_RE = re.compile(r"\s*[,.]?\s*(?:in|In)\s*:?\s+(?=[\"“A-Z\d])")
_CHAPTER_COMMA_RE = re.compile(r"\s*,\s+(?=[\"“A-Z\d])")
_EDITED_BY_RE = re.compile(r"(?:,?\s+(?:edited|ed\.)\s+by|,\s+eds?\.)\s+(?=[\"“A-Z])")
_BOOK_VOLUME_RE = re.compile(r",\s+(?:[Vv]ol(?:ume)?\.?|[Ss]er\.)\s*[A-Z\d]")
# The publisher's note that closes the book's part: "(North-Holland, Amsterdam, 1983)".
_BOOK_NOTE_RE = re.compile(
    rf"\s*\(\s*[^()]{{2,150}}?,\s*(?:[A-Z][a-z]{{2,8}}\.?\s+)?(?P<year>{_YEAR})[a-z]?\s*\)"
)
# The same without parentheses, as RSC prints it: ", John Wiley & Sons, Inc., 2007".
_PLAIN_BOOK_NOTE_RE = re.compile(
    rf",\s+(?=[^()]{{0,120}}?\b(?:{_PUBLISHER_WORDS})\b)[^()]{{2,150}}?,\s*(?P<year>{_YEAR})[a-z]?"
)
# Where the chapter is in the book: ", Vol. 2, Chap. 3, pp. 503–514".
_CHAPTER_LOCATOR_RE = re.compile(
    r"(?:\s*,\s*(?:[Vv]ol\.\s*\d+|[Cc]hap(?:\.|ter)\s*\d+|[Ss]ec\.\s*[\d.]+))*"
    rf"(?:\s*,\s*(?:pp?\.|pages?)\s*{_PAGES})?"
)
_CHAPTER_WEIGHT = 0.3
"""Authors, "in" or a comma, a book with its editors or its publisher's note, and nothing
after that but where the chapter is: strong evidence."""


def _chapter(text: str, start: int) -> _Candidate | None:
    """``text`` read as a chapter printed without a title of its own: the authors, the book
    (after "in", or followed by its editors), its editors and its publisher's note.

    ``R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and T. Piran
    (North-Holland, Amsterdam, 1983), p. 321.`` gives the book "Gravitational Radiation" as the
    venue, the year 1983 and pages "321". Without "in", the book must have no comma and its
    editors must follow it: ``R. W. P. Drever, The Detection of Gravitational Waves, edited by
    D. G. Blair (Cambridge University Press, Cambridge, England, 1991).``
    """
    best: _Candidate | None = None
    for block in _blocks(text, start):
        book = _book_after(text, block.end)
        if book is None:
            continue
        venue, year, pages = book
        candidate = _Candidate(
            title=None,
            authors=block.authors,
            truncated=block.truncated,
            year=year,
            venue=venue,
            confidence=round(min(block.weight + _CHAPTER_WEIGHT, 1.0), 2),
            block_end=block.end,
            pages=pages,
            form="chapter",
        )
        if best is None or candidate.confidence > best.confidence:
            best = candidate
    return best


def _book_after(text: str, pos: int) -> tuple[str, int, str | None] | None:
    """The book, year and pages of a chapter whose book starts after the joint at ``pos``."""
    joint = _CHAPTER_IN_RE.match(text, pos)
    after_in = joint is not None
    if joint is None:
        joint = _CHAPTER_COMMA_RE.match(text, pos)
    if joint is None:
        return None
    begin = joint.end()
    limit = min(len(text), begin + _MAX_TITLE_CHARS)
    edited = _EDITED_BY_RE.search(text, begin, limit)
    note = _book_note(text, begin, limit, _BOOK_NOTE_RE, r"\s*\(")
    if note is None and after_in:
        note = _book_note(text, begin, limit, _PLAIN_BOOK_NOTE_RE, r",\s")
    if note is None or (edited is not None and edited.start() > note.start()):
        return None
    if after_in:
        ends = [note.start()]
        if edited is not None:
            ends.append(edited.start())
        volume = _BOOK_VOLUME_RE.search(text, begin, note.start())
        if volume is not None:
            ends.append(volume.start())
        end = min(ends)
    elif edited is not None and "," not in text[begin : edited.start()]:
        end = edited.start()
    else:
        return None
    venue = _clean_venue(text[begin:end])
    if venue is None or "(" in venue or ")" in venue:
        return None
    locator = _CHAPTER_LOCATOR_RE.match(text, note.end())
    pages = locator.group("pages") if locator is not None else None
    return venue, int(note.group("year")), pages


def _book_note(
    text: str, begin: int, limit: int, pattern: re.Pattern[str], opening: str
) -> re.Match[str] | None:
    """The first publisher's note (``pattern``, starting where ``opening`` matches) between
    ``begin`` and ``limit`` that only the chapter's place in the book follows."""
    for start in re.finditer(opening, text[begin:limit]):
        note = pattern.match(text, begin + start.start())
        if note is not None and _chapter_ends(text, note.end()):
            return note
    return None


def _chapter_ends(text: str, pos: int) -> bool:
    """Whether only the chapter's place in the book, and identifiers, follow ``pos``."""
    locator = _CHAPTER_LOCATOR_RE.match(text, pos)
    rest = locator.end() if locator is not None else pos
    return _REFERENCE_END_RE.fullmatch(text, rest) is not None


def _initial_j(text: str, authors_end: int, pos: int) -> bool:
    """Whether the "J." at ``pos`` is the last initial of the authors rather than the start of
    the journal: "Sham, L. J. Phys. Rev." (see :data:`_NAMES_AFTER_AN_INITIAL_J_RE`)."""
    if not text.startswith("J.", pos) or text[authors_end - 1] != ".":
        return False
    after = pos + 2
    while after < len(text) and text[after].isspace():
        after += 1
    return _NAMES_AFTER_AN_INITIAL_J_RE.match(text, after) is not None


def _whole_author_list(text: str, start: int, end: int) -> _Block | None:
    """The author list that takes up exactly ``text[start:end]``, in the style that fits best."""
    stop = end
    note = _TRAILING_GROUP_NOTE_RE.search(text, start, stop)
    if note is not None:
        stop = note.start()
    et_al = _TRAILING_ET_AL_RE.search(text, start, stop)
    truncated = et_al is not None
    if et_al is not None:
        stop = et_al.start()
    best: _Block | None = None
    for style in _STYLES:
        if stop <= start or style.block.fullmatch(text, start, stop) is None:
            continue
        authors = style.authors(text[start:stop])
        if not authors:
            continue
        weight = style.weight
        if style.name == "given-family" and len(authors) == 1 and not truncated:
            weight = _SINGLE_FULL_NAME_WEIGHT
        if len(authors) == 1 and authors[0].given is None:
            weight = max(weight, _ORGANISATION_WEIGHT)
        if best is None or weight > best.weight:
            best = _Block(end, tuple(authors), truncated, weight, style.name)
    return best


def _no_title_at(text: str, pos: int, *, year_printed: bool) -> bool:
    """Whether a journal name and its numbers start at ``pos``, so that no title can."""
    return _coordinates(text, pos, year_printed=year_printed) is not None


# A volume and a page, with or without a year, as printed after a journal name.
_BARE_NUMBERS_RE = re.compile(
    rf"(?:{_YEAR}\s*[,;]\s*)?{_VOLUME}\s*[,:]\s*{_PAGES}(?:\s*{_IN_PARENTHESES_YEAR})?(?![\w-])"
)
_NUMBERS_AFTER_TITLE_PENALTY = 0.6


def _numbers_follow(text: str, pos: int) -> bool:
    """Whether a volume and page (and year) start at ``pos``, with no journal name before."""
    return _BARE_NUMBERS_RE.match(text, pos) is not None


# --- judging a title --------------------------------------------------------------------------

_TITLE_PROBLEMS: tuple[tuple[re.Pattern[str], float], ...] = (
    # Page, volume or date numbers: the end of the title was missed.
    (re.compile(rf"\b{_YEAR}\s*[;:]\s*\d|\(\s*{_YEAR}\s*\)|\bpp?\.\s*\d|\bvol\.\s*\d"), 0.5),
    (re.compile(r"\bpages\s+\d|\d+\s*\(\d+\)\s*[,:]\s*\d"), 0.5),
    (re.compile(rf",\s*(?:[A-Z][a-z]{{2,8}}\.?\s+)?{_YEAR}[a-z]?$"), 0.5),
    (_LINK_RE, 0.6),
    # Names: the end of the author list was missed.
    (re.compile(rf"{_CAP},\s*{_INITIAL}.*{_CAP},\s*{_INITIAL}|\bet\.?\s+al\b"), 0.5),
    (re.compile(rf"(?:^|,\s*){_INITIALS}\s?{_CAP},\s*{_INITIALS}\s?{_CAP}\b"), 0.4),
    # A quoted title of three or more words inside: the real title is the quoted one.
    (re.compile(r"[“\"](?:[^”\"\s]+\s+){2,}[^”\"]*[”\"]"), 0.4),
    # The venue or the publisher instead of the title.
    (re.compile(r"^(?:In\s*:?\s+|Proc(?:eedings|\.)\s)"), 0.5),
    (re.compile(rf"^(?:{_PUBLISHER_WORDS})\b"), 0.4),
    # The book of a chapter: "in Gravitational Radiation, edited by N. Deruelle".
    (re.compile(r"^in\s+[\"“A-Z]|,\s+edited\s+by\b"), 0.5),
    # The venue or a locator after the title: the end of the title was missed.
    (re.compile(r"\bar[xX]iv\s+preprint\b|\bar[xX]iv\s*:\s*(?:\d{4}\.\d|[a-z-]+/\d)"), 0.6),
    (
        re.compile(
            r"(?:^|[.,;?!]\s+)In\s+(?:Advances\s+in\b|Proc(?:eedings|\.)\s|[^.]{2,200},\s+pages\b)"
        ),
        0.6,
    ),
    (re.compile(r",\s+volume\s+\d|\bURL\b"), 0.5),
    # Abbreviations of a journal name from a reference printed without a title: "Phys", "J. Am".
    (_JOURNAL_ABBREVIATIONS_ONLY_RE, 0.6),
    # A parenthesis left open: the title ran into a note such as "(Wiley, New York, 1999)".
    (re.compile(r"\([^()]*$"), 0.5),
    # Cut short after a small word ("Learning of").
    (re.compile(r"\b(?:of|the|and|in|for|on|a|an|with|to|by|from|at|vs|via)$", re.I), 0.3),
)


_JOURNAL_VOLUME_PENALTY = 0.6
_NOT_A_JOURNAL_TAILS = frozenset({"in", "preprint", "thesis", "report"})
"""What follows a title but never a journal's volume: "Mistral 7B. arXiv preprint ..." names a
work, where "Science 306, 666 (2004)" is a journal and its volume."""


def _title_penalty(title: str, kind: str | None = None) -> float:
    if len(title) < 3 or not any(char.isalpha() for char in title):
        return 1.0
    penalty = 0.0
    words = title.split()
    if len(words) > 60 or len(title) > _MAX_TITLE_CHARS:
        penalty += 0.6
    for pattern, cost in _TITLE_PROBLEMS:
        if pattern.search(title):
            penalty += cost
    # A journal name with its volume, from a reference printed without a title: "Science 306",
    # "Phys. Rev. Lett. 116".
    if kind not in _NOT_A_JOURNAL_TAILS and _JOURNAL_VOLUME_RE.search(title):
        penalty += _JOURNAL_VOLUME_PENALTY
    if title[0].islower() and not re.match(r"[a-z]{1,3}[A-Z\d-]", title):
        penalty += 0.1
    return penalty


_TITLE_TRIMS = (
    re.compile(r"\s*\[[^\[\]]{2,100}\]$"),
    re.compile(
        r"\s*\((?:\d+(?:st|nd|rd|th)|[Rr]ev(?:ised)?\.?|[Ss]econd|[Tt]hird|[Ff]ourth|[Ff]ifth)?"
        r"\s*(?:ed|edn|edition)\.?(?:,\s*[^()]{1,30})?\)$"
    ),
    re.compile(r"\s*\((?:[Vv]ols?|[Pp]p)\.?\s*[\d–-]+(?:,\s*[^()]{1,30})?\)$"),
    re.compile(rf"\s*\([^()]{{2,150}}?,\s*(?:[A-Z][a-z]{{2,8}}\.?\s+)?{_YEAR}[a-z]?\s*\)$"),
    re.compile(rf",\s*(?:[A-Z][a-z]{{2,8}}\.?\s+)?{_YEAR}[a-z]?$"),
)


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    """Drop a trailing bracketed description, edition, volume or publisher's note, or a date
    after a comma, from the title span."""
    for pattern in _TITLE_TRIMS:
        match = pattern.search(text, start, end)
        if match is not None and match.end() == end and match.start() > start:
            end = match.start()
    return _trim(text, start, end)


# --- putting a parse together -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Candidate:
    title: str | None
    authors: tuple[Author, ...]
    truncated: bool
    year: int | None
    venue: str | None
    confidence: float
    block_end: int
    volume: str | None = None
    pages: str | None = None
    form: Form = "titled"

    @property
    def rank(self) -> tuple[float, int, int]:
        return (self.confidence, self.block_end, len(self.authors))


def _candidates(text: str, start: int) -> Iterator[_Candidate]:
    masked = mask_identifiers(text)
    for block in _blocks(text, start):
        for name, joint, weight in _JOINTS:
            if name == "comma" and block.style not in _COMMA_STYLES:
                continue
            match = joint.match(text, block.end)
            if match is None:
                continue
            year = int(match.group("year")) if "year" in joint.groupindex else None
            candidate = _complete(text, masked, block, name, match.end(), weight, year)
            if candidate is not None:
                yield candidate
            break
    yield from _organisation_candidates(text, masked, start)
    yield from _quote_anywhere(text, masked, start)


def _complete(
    text: str,
    masked: str,
    block: _Block,
    joint: str,
    pos: int,
    weight: float,
    year: int | None,
) -> _Candidate | None:
    if _no_title_at(text, pos, year_printed=year is not None):
        # The author list runs into the journal name ("A. D. Becke, J. Chem. Phys. 98, ..."
        # read with "J. Chem" as an author): whatever comes next is not a title.
        return None
    title = _quoted_title(text, pos)
    if title is None and joint == "comma":
        # A title set off with commas, or one ending with a full stop as IEEE prints books:
        # "I. Goodfellow, Y. Bengio, and A. Courville, Deep Learning. MIT Press."
        title = _comma_title(text, pos) or _sentence_title(text, pos)
    elif title is None:
        title = _sentence_title(text, pos)
    if title is None:
        return None
    return _candidate(text, masked, block, title, weight, year)


def _candidate(
    text: str,
    masked: str,
    block: _Block,
    title: _Title,
    joint_weight: float,
    year: int | None,
) -> _Candidate | None:
    start, end = _trimmed(text, title.start, title.end)
    if end <= start:
        return None
    value = text[start:end]
    confidence = block.weight + joint_weight + title.weight - _title_penalty(value, title.kind)
    if _numbers_follow(text, title.tail):
        # Volume and page straight after it: a journal name ("J. Cheminf. 2012, 4, 17"), with
        # no title before it.
        confidence -= _NUMBERS_AFTER_TITLE_PENALTY
    # A publisher's note trimmed from the title holds the year: "Title (Publisher, 1996)."
    year_from = title.tail if end >= title.end else end
    return _Candidate(
        title=value,
        authors=block.authors,
        truncated=block.truncated,
        year=year if year is not None else _tail_year(masked, year_from),
        venue=_venue(text, title.tail, title.kind),
        confidence=round(min(max(confidence, 0.0), 1.0), 2),
        block_end=block.end,
    )


_ORGANISATION_YEAR_RE = re.compile(
    rf"(?P<name>[^()\d]{{2,160}}?)\s*\.?\s*\(\s*(?:(?P<year>{_YEAR})[a-z]?|n\.\s?d\.)"
    r"[^()]{0,30}\)\s*[.,:]?\s+"
)
_ORGANISATION_PERIOD_RE = re.compile(rf"(?P<name>{_U}[\w&'’ -]{{1,80}}?)\.\s+")


def _organisation_candidates(text: str, masked: str, start: int) -> Iterator[_Candidate]:
    """APA-style "Organisation. (2020). Title." and "ACRONYM. Title." references."""
    match = _ORGANISATION_YEAR_RE.match(text, start)
    joint_weight = 0.2
    if match is None:
        match = _ORGANISATION_PERIOD_RE.match(text, start)
        joint_weight = 0.1
    if match is None:
        return
    author = _organisation(match.group("name"))
    weight = _ORGANISATION_WEIGHT if author is not None else 0.1
    block = _Block(match.end(), (author,) if author else (), False, weight, "organisation")
    year_text = match.groupdict().get("year")
    if _no_title_at(text, match.end(), year_printed=year_text is not None):
        return
    title = _quoted_title(text, match.end()) or _sentence_title(text, match.end())
    if title is None:
        return
    candidate = _candidate(
        text, masked, block, title, joint_weight, int(year_text) if year_text else None
    )
    if candidate is not None:
        yield candidate


_QUOTE_ANYWHERE_RE = re.compile(r"(?<=[,.:;])\s+(?=[“\"]|``)")
_QUOTE_ANYWHERE_WEIGHT = 0.25
"""A quoted title after an author list the styles above do not know (organisations, odd
spellings): the quotes delimit the title, but nothing vouches for the authors."""


def _quote_anywhere(text: str, masked: str, start: int) -> Iterator[_Candidate]:
    for match in _QUOTE_ANYWHERE_RE.finditer(text, start, start + 300):
        prefix = text[start : match.start()]
        if any(char.isdigit() for char in prefix):
            return
        title = _quoted_title(text, match.end())
        if title is None or len(text[title.start : title.end].split()) < 2:
            continue
        block = _Block(match.end(), (), False, _QUOTE_ANYWHERE_WEIGHT, "unknown")
        candidate = _candidate(text, masked, block, title, 0.0, None)
        if candidate is not None:
            yield candidate
        return
