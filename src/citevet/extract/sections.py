"""Finding the reference lists in the text of a document.

:func:`find_references` takes the text of each page and returns the lines of the reference
lists: each one from its "References" heading (or, without any heading, the longest run of
numbered entries ``[1]``, ``[2]``, ... or ``1.``, ``2.``, ...) up to an appendix or other closing
heading, a page that does not carry the list on, or the next list. A paper with a supplement or
a thesis with a list per chapter has several. Running headers, footers and page numbers are left
out.

The line tests used here (:func:`parse_marker`, :func:`ends_entry`, :func:`starts_author_entry`)
are shared with the splitters in :mod:`citevet.extract.split` and :mod:`citevet.extract.text`.
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal

Style = Literal["numbered", "author_year"]
MarkerKind = Literal["bracket", "paren", "close", "dot", "label", "bare"]
StopKind = Literal["strong", "weak"]


@dataclass(frozen=True, slots=True)
class Line:
    """One line of input text and where it came from."""

    text: str
    page: int | None = None
    """1-based page number, for text read from a PDF."""
    line: int | None = None
    """1-based line number, for text that has lines of its own (a pasted list)."""


@dataclass(frozen=True, slots=True)
class ReferenceSection:
    """The lines of a reference list, in reading order."""

    lines: tuple[Line, ...]
    first_page: int
    """1-based page on which the list starts."""
    style: Style
    """``numbered`` when entries start with ``[1]``, ``1.``, ``(1)``, a label such as
    ``[Vas17]`` or a bare number (``1 K. Kitaura, ...``); ``author_year`` otherwise."""
    parts: tuple[ReferenceSection, ...] = ()
    """The lists, when the document holds more than one (a paper and its supplement, a thesis
    with a list per chapter), each with its own style; ``lines``, ``first_page`` and ``style``
    then describe all of them together, as the first one starts."""
    cut_short: tuple[Line, ...] = ()
    """Lines at which a list was taken to end although lines like its entries follow them."""


@dataclass(frozen=True, slots=True)
class Marker:
    """The label in front of a numbered entry."""

    kind: MarkerKind
    label: str
    """``"12"`` for ``[12]``, ``12.``, ``(12)`` and ``12 ``; ``"VSP+17"`` for ``[VSP+17]``."""
    rest: str
    """The text after the marker."""

    @property
    def number(self) -> int | None:
        return int(self.label) if self.label.isdigit() else None


# --- Markers --------------------------------------------------------------------------------------

_UPPER = "A-ZÀ-ÖØ-ÞĀ-ſ"
_MARKER_RES: tuple[tuple[MarkerKind, re.Pattern[str]], ...] = (
    ("bracket", re.compile(r"\s*\[(\d{1,3})\]\s*(.*)")),
    ("paren", re.compile(r"\s*\((\d{1,3})\)(?:\s+(.*)|\s*$)")),
    ("close", re.compile(r"\s*(\d{1,3})\)(?:\s+(.*)|\s*$)")),
    ("dot", re.compile(r"\s*(\d{1,3})\.(?:\s+(.*)|\s*$)")),
    # Labels printed by alphabetic styles: [Vas17], [VSP+17], [GBC16a].
    ("label", re.compile(r"\s*\[([A-Z][A-Za-z+\-]{0,11}\d{2,4}[a-z]?)\]\s*(.*)")),
    # A bare number before the entry, as Royal Society of Chemistry styles print it:
    # "1 K. Kitaura, E. Ikeo, ...", "41 www.opensmiles.org.". Section headings look alike
    # ("2 Method"), so a list counts as numbered this way only when it opens 1, 2, 3 (see
    # :func:`marker_kind`); a digit after the number makes a row of a table instead.
    ("bare", re.compile(r"\s*(\d{1,3})\s+([^\d\s].*)")),
)
_BARE_RUN_LINES = 20
"""Lines at the start of a list searched for its bare numbers 1, 2 and 3."""


def parse_marker(text: str) -> Marker | None:
    """The entry marker at the start of ``text``, if there is one."""
    for kind, pattern in _MARKER_RES:
        match = pattern.fullmatch(text)
        if match:
            return Marker(kind, match.group(1), (match.group(2) or "").strip())
    return None


# --- Where entries end and start ------------------------------------------------------------------

_NAME = rf"[{_UPPER}][^\W\d_]*(?:['’\-][^\W\d_]+)*"
_INITIALS = rf"[{_UPPER}]\.(?:\s?-?[{_UPPER}]\.)*"
_PARTICLE = r"(?:van|von|der|den|de|del|della|di|da|dos|du|la|le|ter|ten|bin|al|el|y|zu)"
_SURNAME = rf"(?:{_PARTICLE}\s+){{0,3}}{_NAME}"
_YEAR = r"(?:1[5-9]|20)\d\d"

# Author lists that open with surname and initials or initials and surname: nothing else in a
# reference looks like this, so these hold even when the first word is also a publisher's name.
_STRONG_AUTHOR_RES = tuple(
    re.compile(pattern)
    for pattern in (
        # Smith, J. / van der Maaten, L. / Le Cun, Y.
        rf"{_SURNAME}(?:\s+{_NAME})?,\s*{_INITIALS}",
        # J. Smith, / J.-P. Sartre and / A. N. Gomez. Title / A. Emin Orhan, (not "J. Mach.
        # Learn. Res.")
        rf"{_INITIALS}\s*{_SURNAME}(?:\s+{_NAME})?(?:\s*,|\s+and\s|\s*&|\.\s+(?!{_NAME}\.))",
        # Surname and initials, as astronomy styles print them, with the year straight after
        # the authors: Bate M. R., / Press W. H., / Le Fevre O., 2005 / Smith J. et al., 2020
        rf"{_SURNAME}(?:\s+{_NAME}){{0,2}}\s+{_INITIALS}"
        rf"(?:\s*,|\s+and\s|\s*&|\s+et\s+al\b|\s*\(?{_YEAR})",
    )
)
_WEAK_AUTHOR_RES = tuple(
    re.compile(pattern)
    for pattern in (
        # Smith, John
        rf"{_SURNAME}(?:\s+{_NAME})?,\s*{_NAME}(?![\w:])",
        # Ashish Vaswani, Noam ... / Susan Athey and Guido Imbens / Smith & Jones
        rf"{_NAME}(?:\s+(?:{_INITIALS}|{_NAME}|{_PARTICLE})){{1,4}}"
        rf"(?:\s*,\s*(?:{_INITIALS}|{_NAME}|and\b|&)|\s+and\s+{_NAME}|\s*&\s*{_NAME})",
        # Francois Chollet. 2017. / OpenAI. 2023.
        rf"{_NAME}(?:\s+(?:{_INITIALS}|{_NAME})){{0,3}}\.\s+\(?{_YEAR}",
        # Leo Breiman. Random forests. / Rajeev H Dehejia. Program evaluation...
        rf"{_NAME}(?:\s+(?:{_INITIALS}|{_NAME})){{1,3}}\.\s+[{_UPPER}]",
        # Vancouver: LeCun Y, Bengio Y. / Smith JA. / Smith J.A.,
        rf"{_SURNAME}\s+[{_UPPER}]{{1,3}}(?:,|\.(?:\s|$)|\s+and\s)",
        # Smith et al. / OpenAI (2023)
        rf"{_NAME}(?:\s+{_NAME})?\s+(?:et\s+al\b|\({_YEAR}[a-z]?\))",
    )
)
# Author lists whose first word is also an article: an initial without its full stop ("A Emin
# Orhan, Vaibhav V Gupta", "A Vaswani, N Shazeer") or the given name An ("An Yang, Baosong Yang,").
# A title such as "A Simple Framework for ..." does not continue with a second name like these.
_ARTICLE_AUTHOR_RES = tuple(
    re.compile(pattern)
    for pattern in (
        rf"A\s+{_NAME}(?:\s+(?:{_INITIALS}|[{_UPPER}]))?\s+{_NAME}"
        rf"(?:\s*,\s*(?:{_INITIALS}|{_NAME})|\s+and\s+{_NAME}|\s*&\s*{_NAME})",
        rf"A\s+{_NAME}\s*,\s*(?:[{_UPPER}]\.?\s+){{1,2}}{_NAME}\s*(?:,|\s+and\s|\s*&)",
        rf"An\s+{_NAME}\s*,\s*{_NAME}(?:\s+(?:{_INITIALS}|{_NAME})){{1,3}}\s*(?:,|\s+and\s|\s*&)",
    )
)
_DASHES = "—―⸺⸻"
"""Em dash, horizontal bar, two-em and three-em dash."""
# The dash that stands for the authors of the entry above ("———. 1999. Title.", "— (2019a).",
# "---. 2001."): a run of dashes, or a single one before punctuation, "and" or the year. A single
# en dash must come before a full stop, comma or bracketed year, which a wrapped page range does
# not ("–1925.").
_REPEATED_AUTHORS_RE = re.compile(
    rf"[{_DASHES}]{{2,}}|–{{2,}}|-{{3,}}|_{{3,}}"
    rf"|[{_DASHES}](?=\s*[.,;:(]|\s+(?:and\b|&|\(?{_YEAR}))"
    rf"|(?:–|-{{2}})(?=\s*[.,]|\s*\({_YEAR})"
)


def _word_set(words: str) -> frozenset[str]:
    return frozenset(words.split())


# First words that open a venue, publisher or place rather than an author list.
_NOT_AUTHORS = _word_set(
    """
    In Proceedings Proc Journal Trans Transactions Advances Annals Conference International IEEE
    ACM Springer Elsevier Wiley Association Neural Computational Empirical Physical Phys Nature
    Science Annual Statistical Statistics American European Theory Methods Applications Workshop
    Symposium Research Review Letters University Press Technical Report Department Volume Vol Pages
    Available Retrieved Accessed URL The A An On Lecture Notes Biometrika Econometrica MIT Oxford
    Cambridge PMLR Curran Morgan Chapman CRC Stat Mathematical Preprint Preprints New York
    London Berlin Boston Amsterdam Heidelberg Paris Chicago Princeton Cham Singapore Tokyo Beijing
    Edited Eds Editors Chapter Part Section Series Ph PhD Master Thesis Dissertation Online
    Submitted Under Accepted Forthcoming Personal Unpublished Manuscript Supplementary Appendix
    Machine Artificial Pattern Data Knowledge Computer Computing Information Communications
    Behavioral Psychological Cognitive Medical Clinical Frontiers Bioinformatics Genome Cell
    Neuron PLoS BMC Quarterly Foundations Trends Handbook Encyclopedia Bulletin Reports Archives
    Philosophical Royal Society Academy National Institute Laboratory Center Centre Office
    """
)
_ABBREVIATIONS = _word_set(
    """
    proc conf int intl j vol no nos pp p ed eds trans symp assoc comput natl acad sci rev phys
    lett univ dept tech rep jr sr st vs cf fig figs eq eqs sec ch chap pt ser suppl jan feb mar
    apr jun jul aug sep sept oct nov dec mr mrs ms dr prof al am soc biol chem med appl math stat
    theor exp mach learn res neurosci psychol ecol environ geophys astrophys
    """
)
_INITIAL_END_RE = re.compile(rf"(?:^|[\s.(\-])[{_UPPER}]\.$")
_INITIALS_WORD_RE = re.compile(rf"[{_UPPER}](?:\.?-?[{_UPPER}])*")
_YEAR_END_RE = re.compile(rf"\b{_YEAR}[a-z]?\)?[.,;]?$")
_PAGES_END_RE = re.compile(r"\d+\s*[-–—]\s*\d+[.,;]?$")
_PAGE_NUMBER = r"(?:pp?\.\s*)?[A-Za-z]{0,2}\d{1,7}[a-z]?[.;]?"
# Volume and first page, or the page alone, after a comma, as astronomy and physics styles end
# an entry without a full stop: "MNRAS, 288, 1060", "ApJ, 875, L12", "A&A, 641, A6",
# "J. Chem. Phys., 125, 84109", "Vol. 3, 41", "in ASSL Vol. 240: Numerical Astrophysics, 19".
# A line can hold just the volume and page ("346, 731") or the page ("797").
_VOLUME_PAGE_END_RE = re.compile(
    rf"(?:^|,|\b[Vv]ol\.)\s*(?:\d{{1,5}}[A-Za-z]?(?:\s*\(\d{{1,5}}\))?\s*[,:]\s*)?{_PAGE_NUMBER}$"
)
# A page after a page label or after a parenthesis that closes a publisher's details:
# "Kluwer, Dordrecht, p. 101", "ed. P. Shopbell (San Francisco: ASP), 29".
_PAGE_AFTER_LABEL_END_RE = re.compile(rf"(?:\bpp?\.\s*|\)\s*,\s*){_PAGE_NUMBER}$")
# A work not yet published, as astronomy styles end its entry: "MNRAS, submitted".
_UNPUBLISHED_END_RE = re.compile(
    r"\b(?:submitted|in\s+press|in\s+prep(?:aration|\.)?|to\s+appear|accepted|forthcoming"
    r"|unpublished|preprint)\)?[.,;]?$",
    re.IGNORECASE,
)
_IDENTIFIER_END_RE = re.compile(
    r"(?:https?://|www\.|doi:|10\.\d{4,9}/|arxiv:|ascl:|\babs/)\S*$"
    # An arXiv id printed without "arXiv:" ("1807.06209", "[hep-th/9711200]").
    r"|(?:^|(?<=\s))[(\[]?(?:\d{4}\.\d{4,5}|[a-z]+(?:-[a-z]+)*(?:\.[a-z]{2})?/\d{7})(?:v\d+)?"
    r"[)\]]?[.,;]?$",
    re.IGNORECASE,
)
_PAGES_END_CHARS = 64
"""Characters at the end of a text searched for a closing page range, or volume and page:
more than either takes."""
_YEAR_RE = re.compile(rf"\b{_YEAR}[a-z]?\b|\bn\.\s?d\.|\bin press\b|\bforthcoming\b", re.I)
# Authors followed by the year, as author-year styles print them before the title:
# "Polosukhin. 2017.", "Doe, K. (2019).", "Smith, J. (2019)".
_AUTHORS_YEAR_END_RE = re.compile(rf"(?:^|\.\s+)\(?{_YEAR}[a-z]?\)?[.:]?$")


def _ends_with_identifier(text: str) -> bool:
    """Whether ``text``, without trailing spaces, ends with a URL, DOI or arXiv id.

    Only its last word can hold one, so only that word is searched, in time proportional to
    its length.
    """
    words = text.rsplit(None, 1)
    return bool(words) and _IDENTIFIER_END_RE.search(words[-1]) is not None


def _ends_with_pages(text: str) -> bool:
    """Whether ``text``, without trailing spaces, ends with a page range ("770-778.").

    Only its last characters are searched, which keeps the time bounded however long a run of
    digits it holds.
    """
    return _PAGES_END_RE.search(text[-_PAGES_END_CHARS:]) is not None


def _ends_with_volume_page(text: str) -> bool:
    """Whether ``text``, without trailing spaces, ends with a volume and page ("MNRAS, 288,
    1060"), a page after a comma, a label or a publisher's details ("Astrophysics, 19", "p. 101",
    "(Paris: EDP), 29"), or a lone page number.

    Only its last characters are searched, as for :func:`_ends_with_pages`.
    """
    end = text[-_PAGES_END_CHARS:]
    return (
        _VOLUME_PAGE_END_RE.search(end) is not None
        or _PAGE_AFTER_LABEL_END_RE.search(end) is not None
    )


def ends_entry(text: str) -> bool:
    """Whether a line, or an entry so far, can be the end of an entry.

    True for text ending with a URL, DOI or arXiv id, a year, a page range, a volume and page
    ("MNRAS, 288, 1060", as astronomy styles end an entry), a word such as "submitted" or "in
    press", or a full stop that is not part of an initial ("Aidan N.") or a common abbreviation
    ("Proc.", "et al.").
    """
    stripped = text.rstrip()
    if not stripped:
        return False
    if _ends_with_identifier(stripped):
        return True
    if (
        _YEAR_END_RE.search(stripped)
        or _ends_with_pages(stripped)
        or _ends_with_volume_page(stripped)
        or _UNPUBLISHED_END_RE.search(stripped[-_PAGES_END_CHARS:])
    ):
        return True
    if not stripped.endswith("."):
        return False
    if _INITIAL_END_RE.search(stripped):
        return False
    words = stripped[:-1].split()
    last = words[-1].strip("(").casefold() if words else ""
    return last not in _ABBREVIATIONS


def starts_author_entry(text: str) -> bool:
    """Whether a line opens with an author list, as an author-year entry does, or with the
    dash that repeats the authors of the entry above ("———. 1999.")."""
    stripped = text.strip()
    if starts_with_repeated_authors(stripped):
        return True
    if any(pattern.match(stripped) for pattern in _STRONG_AUTHOR_RES):
        return _surname_after_initials(stripped) not in _ABBREVIATIONS
    if any(pattern.match(stripped) for pattern in _ARTICLE_AUTHOR_RES):
        return True
    first = re.split(r"[\s,.:;(]", stripped, maxsplit=1)[0]
    # "Springer-Verlag, New York" and "Morgan-Kaufmann" name a publisher, as their first part does.
    if not first or first in _NOT_AUTHORS or first.split("-", 1)[0] in _NOT_AUTHORS:
        return False
    return any(pattern.match(stripped) for pattern in _WEAK_AUTHOR_RES)


def starts_with_repeated_authors(text: str) -> bool:
    """Whether a line opens with the dash that stands for the authors of the entry above, as
    Chicago, APA and many humanities styles print it ("———. 1999.", "— (2019a).", "---.")."""
    return _REPEATED_AUTHORS_RE.match(text.lstrip()) is not None


_AUTHORS_YEAR_CHARS = 300
"""Characters at the start of a line searched for an author list and the year after it."""
_ONE_INITIAL = rf"[{_UPPER}]\.(?:-?[{_UPPER}]\.)*"
# Surnames, initials, "and", "&" and "et al." up to the year, each word followed by a comma or a
# space: the repetition is possessive, as no word of it can begin the year.
_AUTHORS_YEAR_RE = re.compile(
    rf"(?:(?:{_ONE_INITIAL}|{_NAME}|{_PARTICLE}|and|&|et\s+al\.)(?:\s*,\s*|\s+))++"
    rf"\(?{_YEAR}[a-z]?\b"
)
_ONE_INITIAL_RE = re.compile(rf"(?:^|\s){_ONE_INITIAL}")


# The first author as astronomy styles print it, surname then initials and a comma, and not a
# list of editors ("Shopbell P., Britton M., eds,").
_SURNAME_INITIALS_RE = re.compile(rf"{_SURNAME}(?:\s+{_NAME}){{0,2}}\s+{_INITIALS}\s*,")
_EDITORS_RE = re.compile(r"\beds?\b\.?,|\(eds?\.?\)", re.IGNORECASE)
_EDITORS_CHARS = 120
# Words and marks after which an author list or a title goes on: a line ending with one cannot
# be the last of an entry.
_CONNECTOR_END_RE = re.compile(
    r"(?:[,;:&(]|\b(?:and|in|by|eds?|ed\.|edited|of|the|for|on|with))$", re.IGNORECASE
)


def starts_with_surname_and_initials(text: str) -> bool:
    """Whether a line opens with a surname and initials followed by a comma, as astronomy styles
    print the first author ("Tornatore L., Borgani S., ..."), and is not a list of editors."""
    stripped = text.strip()
    return (
        _SURNAME_INITIALS_RE.match(stripped) is not None
        and _EDITORS_RE.search(stripped[:_EDITORS_CHARS]) is None
    )


def ends_with_connector(text: str) -> bool:
    """Whether ``text`` ends with a word or mark after which the text goes on ("Menci N.,",
    "in", "eds", "Proceedings of")."""
    return _CONNECTOR_END_RE.search(text.rstrip()) is not None


def starts_with_authors_and_year(text: str) -> bool:
    """Whether a line opens with surnames and initials straight followed by the year, as
    astronomy and Harvard styles open an entry ("Bode P., Ostriker J. P., Xu G., 2000, ApJS",
    "Smith, J., & Doe, K. 2019,"). An author list that wraps holds no year on its first line,
    a line of a title is not made of names and initials, and a line that opens with initials
    ("M. L., 2003,") carries on a name broken after the surname."""
    head = text.strip()[:_AUTHORS_YEAR_CHARS]
    if re.match(_ONE_INITIAL, head):
        return False
    match = _AUTHORS_YEAR_RE.match(head)
    return match is not None and _ONE_INITIAL_RE.search(match.group(0)) is not None


def _surname_after_initials(text: str) -> str:
    """The word after leading initials ("phys" in "J. Phys. A"), or ``""``."""
    match = re.match(rf"{_INITIALS}\s*([^\W\d_]+)", text)
    return match.group(1).casefold() if match else ""


def has_year(text: str) -> bool:
    """Whether ``text`` holds a publication year ("2019", "2019a", "n.d.", "in press")."""
    return _YEAR_RE.search(text) is not None


def entry_complete(text: str) -> bool:
    """Whether the text of an author-year entry so far can stand as a whole entry.

    It needs a year, and must not be just the authors and year that precede the title
    ("... Polosukhin. 2017.", "Doe, K. (2019)."); "Jaeckel. The Infinitesimal Jackknife. 1972."
    is whole. An entry ending with a URL, DOI, page range, or volume and page also counts.
    """
    stripped = text.rstrip()
    if (
        _ends_with_identifier(stripped)
        or _ends_with_pages(stripped)
        or _ends_with_volume_page(stripped)
    ):
        return True
    if not has_year(stripped):
        return False
    block = _AUTHORS_YEAR_END_RE.search(stripped)
    return block is None or _has_sentence_break(stripped[: block.start()])


def _has_sentence_break(text: str) -> bool:
    """Whether ``text`` holds a full stop that ends a sentence, not one after an initial
    ("M.-W. Chang") or an abbreviation ("Jr.", "et al.").

    A full stop counts when a space follows it, so the last word counts only if the text ends
    with a space.
    """
    words = text.split()
    if words and not text[-1].isspace():
        words.pop()
    for word in words:
        if len(word) < 2 or not word.endswith("."):
            continue
        before = word[:-1]
        if not _INITIALS_WORD_RE.fullmatch(before) and before.casefold() not in _ABBREVIATIONS:
            return True
    return False


# --- Headings -------------------------------------------------------------------------------------

_HEADINGS = frozenset(
    {
        "references",
        "reference list",
        "list of references",
        "references and notes",
        "references cited",
        "literature cited",
        "cited literature",
        "works cited",
        "bibliography",
        "selected bibliography",
        "bibliographie",
        "bibliografia",
        "bibliografie",
        "literatur",
        "literaturverzeichnis",
        "literatuur",
        "literatuurlijst",
        "referenties",
        "referencias",
        "referencias bibliograficas",
        "references bibliographiques",
        "riferimenti",
        "riferimenti bibliografici",
    }
)
_SECTION_NUMBER_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*\.?|[IVXLC]{1,6}\.|[A-Z]\.)\s+")
_SPACED_LETTERS_RE = re.compile(r"(?:\w ){3,}\w")
_HEADING_WITH_ENTRY_RE = re.compile(
    r"(?:\d{1,2}\.?\s+)?(?:References|REFERENCES|Bibliography|BIBLIOGRAPHY):?\s+(\[1\]\s*\S.*|1\.\s+\S.*)"
)
_STRONG_STOPS = (
    "appendix",
    "appendices",
    "supplementary",
    "supplemental",
    "supporting information",
    "online methods",
    "extended data",
    "paper checklist",
    "neurips paper checklist",
    "checklist",
)
# Closing headings whose words can also open a line inside an entry: they must fill the line.
_WEAK_STOPS = (
    "acknowledgment",
    "acknowledgments",
    "acknowledgement",
    "acknowledgements",
    "author contributions",
    "contributions",
    "author information",
    "additional information",
    "competing interests",
    "conflict of interest",
    "conflicts of interest",
    "declaration of competing interest",
    "data availability",
    "data availability statement",
    "code availability",
    "funding",
    "biography",
    "biographies",
    "about the authors",
    "figure legends",
    "figure captions",
    "figures",
    "tables",
    "index",
    "glossary",
    "abbreviations",
    "nomenclature",
    "methods",
)
_STOP_LABEL_RE = re.compile(r"^(?:[A-Z]|\d{1,2}|[IVX]{1,4})(?:\.\d{1,2})*\.?:?\s+")
# "A Proof of Theorem 1", "B.2 Training details": a lettered appendix section.
_LETTERED_HEADING_RE = re.compile(
    rf"[A-H](?:\.\d{{1,2}})*\.?\s+[{_UPPER}][^\W\d_]*(?:[\s\-]+[\w\-]+){{0,8}}"
)
_PAGE_NUMBER_RE = re.compile(
    r"(?:page\s+)?[-–—]?\s*\d{1,4}\s*[-–—]?(?:\s*(?:of|/)\s*\d{1,4})?", re.IGNORECASE
)
# "This preprint was prepared with the AAS LaTeX macros v5.2.", "This paper has been typeset
# from a TeX/LaTeX file prepared by the author."
_TYPESET_NOTE_RE = re.compile(
    r"This (?:preprint|paper|article|manuscript) (?:was|has been) (?:prepared|typeset)"
    r" (?:with|from|using|in)\b"
)
_ARXIV_STAMP_RE = re.compile(
    r"arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s+\[[\w.\-]+\]\s+\d{1,2}\s+\w{3}\s+\d{4}"
)


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def is_heading(text: str) -> bool:
    """Whether ``text`` is a reference-list heading such as "References" or "7 BIBLIOGRAPHY"."""
    stripped = text.strip()
    if not stripped or len(stripped) > 60:
        return False
    stripped = _SECTION_NUMBER_RE.sub("", stripped, count=1) if " " in stripped else stripped
    stripped = stripped.rstrip(":").strip()
    if _SPACED_LETTERS_RE.fullmatch(stripped):
        stripped = stripped.replace(" ", "")
    return " ".join(_fold(stripped).split()) in _HEADINGS


def _stop_heading(text: str, after_entry: bool) -> StopKind | None:
    """How ``text`` closes the reference list, if it is a closing heading.

    Appendix and supplement headings are ``"strong"``: they always close it, as does the note on
    how the paper was typeset that astronomy templates print after it ("This preprint was
    prepared with the AAS LaTeX macros"). Headings such as "Acknowledgments", "Index" or "A
    Proof of Theorem 1" are ``"weak"``: they count only right after a complete entry, as their
    words can also open a line of an entry (a title in title case can wrap to "A Simple
    Framework for ..."), and :func:`_collect` checks the lines that follow before ending the
    list there.
    """
    stripped = text.strip()
    if not stripped or len(stripped) > 100 or stripped.endswith(","):
        return None
    if _TYPESET_NOTE_RE.match(stripped):
        return "strong"
    body = _STOP_LABEL_RE.sub("", stripped, count=1)
    if not body[:1].isupper():
        return None
    folded = " ".join(_fold(body).rstrip(":.").split())
    if any(_starts_with_word(folded, word) for word in _STRONG_STOPS):
        return "strong"
    if not after_entry or stripped.endswith(".") or len(stripped) > 60:
        return None
    if folded in _WEAK_STOPS or (
        _LETTERED_HEADING_RE.fullmatch(stripped)
        and not starts_author_entry(stripped)
        and not has_year(stripped)
    ):
        return "weak"
    return None


def _starts_with_word(text: str, word: str) -> bool:
    return text == word or (text.startswith(word) and not text[len(word)].isalnum())


# --- Page furniture -------------------------------------------------------------------------------


def _edge_indexes(lines: Sequence[str], count: int) -> set[int]:
    """Indexes of the first and last ``count`` non-blank lines."""
    content = [index for index, text in enumerate(lines) if text.strip()]
    return set(content[:count] + content[-count:])


def _furniture_key(text: str) -> str:
    return re.sub(r"\d+", "#", " ".join(text.split()))


def _repeated_edge_lines(pages: Sequence[Sequence[str]]) -> set[str]:
    """Lines (digits ignored) found at the top or bottom of several pages: running heads, feet."""
    seen: Counter[str] = Counter()
    for lines in pages:
        keys = {_furniture_key(lines[index]) for index in _edge_indexes(lines, 3)}
        seen.update(key for key in keys if sum(ch.isalpha() for ch in key) >= 3)
    needed = 2 if len(pages) <= 4 else 3
    return {key for key, count in seen.items() if count >= needed}


_HEAD_SEPARATOR = r"\s*[|•·:–—]?\s*"
_NUMBER_FIRST_HEAD_RE = re.compile(rf"(\d{{1,4}}){_HEAD_SEPARATOR}(\D.*)")
_NUMBER_LAST_HEAD_RE = re.compile(rf"(.*?\D){_HEAD_SEPARATOR}(\d{{1,4}})")


def _numbered_head(text: str) -> Literal["first", "last"] | None:
    """Whether ``text`` is a reference heading printed with a page number, as a running head
    prints it ("18 REFERENCES", "REFERENCES 19", "References | 19"), and whether the number
    comes first or last. A number that comes first can also be the section number of a real
    heading ("7 References")."""
    stripped = text.strip()
    if not stripped or len(stripped) > 80:
        return None
    match = _NUMBER_LAST_HEAD_RE.fullmatch(stripped)
    if match and is_heading(match.group(1)):
        return "last"
    match = _NUMBER_FIRST_HEAD_RE.fullmatch(stripped)
    if match and " " in stripped and is_heading(match.group(2)):
        return "first"
    return None


@dataclass(frozen=True, slots=True)
class _PageText:
    lines: list[Line]
    furniture: set[int]
    """Indexes of headers, footers, page numbers and arXiv stamps."""
    numbered_heads: set[int]
    """Indexes of lines at the top or bottom of a page that hold a reference heading after a
    number ("18 REFERENCES"): running heads, unless the number is a real heading's section
    number (see :func:`_list_headings`)."""


_FOOTNOTE_MARKS = "†‡§¶"
_FOOTNOTE_LINES = 4
"""Lines at the foot of a page searched for the start of a footnote."""


def _footnote_start(lines: Sequence[str]) -> int | None:
    """Index of the line that starts a footnote at the foot of a page ("‡ The code is at
    ..."): among the last few non-blank lines, the first that opens with a footnote mark."""
    content = [index for index, text in enumerate(lines) if text]
    for index in content[-_FOOTNOTE_LINES:]:
        if lines[index][0] in _FOOTNOTE_MARKS:
            return index
    return None


def _read_lines(pages: Sequence[str]) -> _PageText:
    """Every line of every page, with the indexes of headers, footers and page numbers.

    A reference heading followed by a number at the top or bottom of a page ("REFERENCES 19")
    is a running head: a section number never comes after its heading. A footnote at the foot
    of a page, which can follow the last entry on it, counts as page furniture too.
    """
    split_pages = [[line.strip() for line in text.split("\n")] for text in pages]
    repeated = _repeated_edge_lines(split_pages)
    lines: list[Line] = []
    furniture: set[int] = set()
    numbered_heads: set[int] = set()
    for page_number, page_lines in enumerate(split_pages, start=1):
        edges = _edge_indexes(page_lines, 3)
        number_edges = _edge_indexes(page_lines, 2)
        footnote = _footnote_start(page_lines)
        for index, text in enumerate(page_lines):
            head = _numbered_head(text) if index in edges else None
            if (
                head == "last"
                or (index in number_edges and _PAGE_NUMBER_RE.fullmatch(text))
                or (index in edges and _furniture_key(text) in repeated)
                or _ARXIV_STAMP_RE.fullmatch(text)
                or (footnote is not None and index >= footnote)
            ):
                furniture.add(len(lines))
            if head == "first":
                numbered_heads.add(len(lines))
            lines.append(Line(text, page_number))
    return _PageText(lines, furniture, numbered_heads)


# --- Finding the list -----------------------------------------------------------------------------


def find_references(pages: Sequence[str]) -> ReferenceSection | None:
    """The reference lists in the text of ``pages`` (one string per page), or ``None``.

    Every list under a reference heading is kept, each up to the next one; a list under any
    heading but the last must read as one (see :func:`_looks_like_list`), which leaves out a
    "References" line in a table of contents. Without a heading on a line of its own, the list
    is found under a heading that shares its line with the first entry, or as the longest run
    of numbered entries. Several lists come back as the :attr:`~ReferenceSection.parts` of one
    section.
    """
    read = _read_lines(pages)
    lines, furniture = read.lines, read.furniture
    headings, running = _list_headings(lines, furniture, read.numbered_heads)
    parts: list[ReferenceSection] = []
    if headings:
        skip = furniture | running
        for position, heading in enumerate(headings):
            last = position == len(headings) - 1
            end = len(lines) if last else headings[position + 1]
            part = _list_at(lines, heading + 1, end, skip)
            if part is not None and (last or _looks_like_list(part.lines)):
                parts.append(part)
    else:
        start = _after_heading_with_entry(lines)
        if start is None:
            start = _longest_marker_run(lines, furniture)
        part = None if start is None else _list_at(lines, start, len(lines), furniture)
        if part is not None:
            parts.append(part)
    if len(parts) <= 1:
        return parts[0] if parts else None
    return ReferenceSection(
        tuple(line for part in parts for line in part.lines),
        parts[0].first_page,
        parts[0].style,
        parts=tuple(parts),
        cut_short=tuple(line for part in parts for line in part.cut_short),
    )


def _list_at(
    lines: Sequence[Line], start: int, end: int, skip: Collection[int]
) -> ReferenceSection | None:
    """The list that starts at ``start``, ending at ``end`` at the latest, if it has lines."""
    kept, cut_at = _collect(lines, start, end, skip)
    while kept and not kept[-1].text:
        kept.pop()
    if not kept:
        return None
    cut_short = () if cut_at is None else (cut_at,)
    return ReferenceSection(tuple(kept), kept[0].page or 1, _style(kept), cut_short=cut_short)


def _list_headings(
    lines: Sequence[Line], furniture: set[int], numbered_heads: set[int]
) -> tuple[list[int], set[int]]:
    """Indexes of the reference headings that open a list, and of those that are running heads.

    A heading with nothing but page furniture above it, on the page after another reference
    heading (or on the same page), is a running head of the list that heading opened; the first
    page of a list holds its real heading. A heading printed after a page number at the top or
    bottom of a page ("18 REFERENCES") is a running head up to two pages after the previous
    reference heading, as twoside layouts print it on every other page; one with no reference
    heading before it is taken for a real heading with a section number.
    """
    headings: list[int] = []
    running: set[int] = set()
    previous_page: int | None = None
    page: int | None = None
    at_top = True
    for index, line in enumerate(lines):
        if line.page != page:
            page, at_top = line.page, True
        if is_heading(line.text):
            gap = None if previous_page is None or line.page is None else line.page - previous_page
            numbered = index in numbered_heads
            if gap is not None and ((at_top and gap <= 1) or (numbered and gap <= 2)):
                running.add(index)
            else:
                headings.append(index)
            previous_page = line.page
        if line.text and index not in furniture and index not in numbered_heads:
            at_top = False
    return headings, running


def _looks_like_list(lines: Sequence[Line]) -> bool:
    """Whether lines found under a heading read as a reference list: the first one opens an
    entry, with a marker or an author list, and a year follows within five lines. A bare number
    ("1 Introduction" in a table of contents) counts only when the lines open 1, 2, 3."""
    content = [line.text for line in lines if line.text][:5]
    if not content:
        return False
    marker = parse_marker(content[0])
    numbered = marker is not None and (marker.kind != "bare" or marker_kind(lines) == "bare")
    opens = numbered or starts_author_entry(content[0])
    return opens and any(has_year(text) for text in content)


def _after_heading_with_entry(lines: list[Line]) -> int | None:
    """Index of the last line that holds a reference heading and the first entry together,
    with the heading removed from it."""
    for index in range(len(lines) - 1, -1, -1):
        match = _HEADING_WITH_ENTRY_RE.fullmatch(lines[index].text)
        if match:
            # The heading shares its line with the first entry: keep the entry, drop the heading.
            lines[index] = Line(match.group(1), lines[index].page, lines[index].line)
            return index
    return None


def _longest_marker_run(lines: Sequence[Line], furniture: set[int]) -> int | None:
    """Start of the longest run of entries numbered 1, 2, 3, ... (the later one on a tie).

    Bare numbers are left out: section headings ("1 Introduction", "2 Method") run like them.
    """
    markers = [parse_marker(line.text) for line in lines]
    best: tuple[int, int] | None = None
    for index, marker in enumerate(markers):
        if index in furniture or marker is None or marker.number != 1 or marker.kind == "bare":
            continue
        length = _run_length(markers, index, marker.kind)
        if length >= 3 and (best is None or length >= best[0]):
            best = (length, index)
    return best[1] if best else None


def _run_length(markers: Sequence[Marker | None], start: int, kind: MarkerKind) -> int:
    expected, gap = 2, 0
    for index in range(start + 1, len(markers)):
        gap += 1
        if gap > 40:
            break
        marker = markers[index]
        if marker is not None and marker.kind == kind and marker.number == expected:
            expected += 1
            gap = 0
    return expected - 1


def _style(lines: Sequence[Line]) -> Style:
    return "numbered" if marker_kind(lines, within=3) else "author_year"


def marker_kind(lines: Sequence[Line], *, within: int = 10) -> MarkerKind | None:
    """The kind of marker of a first entry (``[1]``, ``1.``, ``[Vas17]``...) among the first
    ``within`` non-blank lines.

    Bare numbers (``1 K. Kitaura, ...``) count only on the first line, and only when the
    numbers 2 and 3 open later lines in turn.
    """
    content = [line.text for line in lines if line.text.strip()]
    for position, text in enumerate(content[:within]):
        marker = parse_marker(text)
        if marker is None:
            continue
        if marker.kind == "bare":
            if position == 0 and marker.number == 1 and _opens_bare_run(content):
                return "bare"
        elif marker.number in (0, 1) or marker.kind == "label":
            return marker.kind
    return None


_PAGE_AT_END_RE = re.compile(r"\s\d{1,4}$")


def _opens_bare_run(content: Sequence[str]) -> bool:
    """Whether the first lines of ``content`` open with the bare numbers 1, 2 and 3, in turn,
    and are not the lines of a table of contents, most of which end with a page number."""
    found: list[str] = []
    for text in content[:_BARE_RUN_LINES]:
        marker = parse_marker(text)
        if marker is not None and marker.kind == "bare" and marker.number == len(found) + 1:
            found.append(text)
            if len(found) == 3:
                return sum(_PAGE_AT_END_RE.search(line) is not None for line in found) < 2
    return False


_FOLLOW_WINDOW = 40
"""Lines after the end of a list searched for more of its entries."""


def _collect(
    lines: Sequence[Line], start: int, end: int, skip: Collection[int]
) -> tuple[list[Line], Line | None]:
    """Lines of the list from ``start`` until a closing heading, a page that leaves it, or
    ``end``; and the line the list ended at, when lines like more of its entries follow it.

    A weak closing heading (see :func:`_stop_heading`) ends the list only when the lines after
    it do not carry the list on, as :func:`_list_goes_on` judges a new page.
    """
    content = [index for index in range(start, end) if index not in skip]
    first_lines = [lines[index] for index in content[:10] if lines[index].text]
    style = _style(first_lines)
    kind = marker_kind(first_lines) if style == "numbered" else None
    kept: list[Line] = []
    previous: Line | None = None
    last_number = 0

    def ahead(position: int, count: int = 8) -> list[str]:
        return [lines[i].text for i in content[position : position + count] if lines[i].text]

    def ended(at: int, after: int) -> tuple[list[Line], Line | None]:
        """The list ended at ``content[at]``, with what follows from ``content[after]`` on."""
        follows = _entries_follow(ahead(after, _FOLLOW_WINDOW), kind, last_number)
        return kept, lines[content[at]] if follows else None

    for position, index in enumerate(content):
        line = lines[index]
        if not line.text:
            if kept:
                kept.append(line)
            continue
        after_entry = previous is not None and ends_entry(previous.text)
        marker = parse_marker(line.text) if kind else None
        number = marker.number if marker is not None and marker.kind == kind else None
        stop = _stop_heading(line.text, after_entry) if previous is not None else None
        if stop == "strong" or (
            stop == "weak" and not _list_goes_on(ahead(position + 1), kind, last_number)
        ):
            return ended(position, position + 1)
        if number == 1 and last_number > 3:
            break  # a second numbered list starts
        if (
            previous is not None
            and line.page != previous.page
            and after_entry
            and not _list_goes_on(ahead(position), kind, last_number)
        ):
            return ended(position, position)
        if number is not None and (last_number == 0 or number <= last_number + 3):
            last_number = max(last_number, number)
        kept.append(line)
        previous = line
    return kept, None


def _entries_follow(following: Sequence[str], kind: MarkerKind | None, last_number: int) -> bool:
    """Whether ``following``, the lines after the end of a list, look like more of its entries.

    For a list numbered ``1``, ``2``, ..., one of them must start with one of its next three
    numbers; for any other list, the first eight must carry it on as :func:`_list_goes_on`
    judges a new page.
    """
    if kind is None or kind == "label":
        return _list_goes_on(following[:8], kind, last_number)
    for text in following:
        marker = parse_marker(text)
        if (
            marker is not None
            and marker.kind == kind
            and marker.number is not None
            and last_number < marker.number <= last_number + 3
        ):
            return True
    return False


def _list_goes_on(ahead: Sequence[str], kind: MarkerKind | None, last_number: int) -> bool:
    """Whether the first lines of a new page continue the list."""
    if kind is not None:
        for text in ahead:
            marker = parse_marker(text)
            if marker is None or marker.kind != kind:
                continue
            if kind == "label" or marker.number in (last_number + 1, last_number + 2):
                return True
        return False
    if ahead and starts_author_entry(ahead[0]):
        return True
    return any(
        ends_entry(first) and starts_author_entry(second)
        for first, second in itertools.pairwise(ahead)
    )
