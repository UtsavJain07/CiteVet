"""Deciding what kind of work a reference cites and whether scholarly databases can confirm it.

Crossref, OpenAlex, Semantic Scholar and arXiv index papers well, books and theses patchily, and
web pages, software, datasets, standards and patents hardly at all. Searching for the latter
would only produce false "not found" verdicts, so they are marked as not checkable instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlsplit

from citevet.extract.rules import printed_as_chapter, printed_without_title
from citevet.models import Reference


class Kind(StrEnum):
    """What a reference cites."""

    PAPER = "paper"
    BOOK = "book"
    CHAPTER = "chapter"
    THESIS = "thesis"
    REPORT = "report"
    WEB = "web"
    SOFTWARE = "software"
    DATASET = "dataset"
    STANDARD = "standard"
    PATENT = "patent"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class Classification:
    """The outcome of :func:`classify`."""

    kind: Kind
    checkable: bool
    """False when the databases searched do not cover this kind of work."""
    low_coverage: bool
    """True when the databases cover this kind only partly, so "not found" proves little."""
    reason: str | None
    """A short sentence for users, set when the reference is not checkable or has low coverage."""


PAPER_TYPES = frozenset({"article", "inproceedings", "conference"})
BOOK_TYPES = frozenset(
    {
        "book",
        "booklet",
        "proceedings",
        "collection",
        "mvbook",
        "mvcollection",
        "mvproceedings",
        "bookinbook",
        "suppbook",
        "reference",
        "mvreference",
    }
)
CHAPTER_TYPES = frozenset({"inbook", "incollection", "suppcollection", "inreference"})
THESIS_TYPES = frozenset({"phdthesis", "mastersthesis", "thesis"})
REPORT_TYPES = frozenset({"techreport", "report", "manual", "unpublished"})
WEB_TYPES = frozenset({"online", "electronic", "www", "webpage"})
SOFTWARE_TYPES = frozenset({"software", "codemeta"})
DATASET_TYPES = frozenset({"dataset", "data"})
STANDARD_TYPES = frozenset({"standard"})
PATENT_TYPES = frozenset({"patent"})
_KNOWN_TYPES = (
    PAPER_TYPES
    | BOOK_TYPES
    | CHAPTER_TYPES
    | THESIS_TYPES
    | REPORT_TYPES
    | WEB_TYPES
    | SOFTWARE_TYPES
    | DATASET_TYPES
    | STANDARD_TYPES
    | PATENT_TYPES
)

_NOT_COVERED = {
    Kind.PATENT: "Patents are outside the databases searched.",
    Kind.STANDARD: "Standards are outside the databases searched.",
    Kind.SOFTWARE: "Software repositories are outside the databases searched.",
    Kind.DATASET: "Datasets without a DOI are outside the databases searched.",
    Kind.WEB: "Web pages are outside the databases searched.",
}
_LOW_COVERAGE = {
    Kind.BOOK: "Books are often missing from the databases searched.",
    Kind.CHAPTER: "Book chapters are often missing from the databases searched.",
    Kind.THESIS: "Theses are often missing from the databases searched.",
    Kind.REPORT: "Reports are often missing from the databases searched.",
    Kind.OTHER: "Entries of this type are often missing from the databases searched.",
}
_NO_TITLE = "There is no title to search for."
_CONTAINER_FIELDS = ("journal", "journaltitle", "booktitle")

_PATENT_RE = re.compile(
    r"\bpatent\s*(?:no\b|number\b|nr\b|application\b|app\b|appl\b|\#)"
    r"|\b(?:u\.\s?s\.|us|united\s+states|european|japanese|chinese|korean|german|world)\s+pat(?:ent)?\b"
    r"|\bgoogle\s+patents\b",
    re.IGNORECASE,
)
_STANDARD_RE = re.compile(
    r"\bISO(?:/IEC)?(?:/IEEE)?\s*\d{3,5}"
    r"|\bIEC\s*\d{4,5}"
    r"|\bIEEE\s+(?:Std|STD)\b"
    r"|^IEEE\s+(?:Standard|Recommended\s+Practice|Guide)\s+for\b"
    r"|\bANSI(?:/[A-Z]+)*\s+[A-Z]{0,4}\s?\d"
    r"|\bRFC\s?-?\d{3,5}\b"
    r"|\bW3C\b|\bWorld\s+Wide\s+Web\s+Consortium\b"
)
_STANDARD_URL_RE = re.compile(
    r"\bw3\.org/TR/|\bietf\.org/(?:rfc|doc/html/rfc)|\brfc-editor\.org/|\biso\.org/standard/",
    re.IGNORECASE,
)
_CODE_HOST_NAME_RE = re.compile(r"\b(?:github|gitlab|bitbucket)\b", re.IGNORECASE)
# Phrases only: venue names such as "Conference on Software Engineering" must not match.
_SOFTWARE_WORDS_RE = re.compile(
    r"^\s*software\s*$"
    r"|\bsoftware\s+(?:available|release|version|package|library|tool)"
    r"|\bsource\s+code\b|\b(?:R|Python|Julia)\s+(?:package|library)\b"
    r"|\bcomputer\s+(?:software|program)\b",
    re.IGNORECASE,
)
_ACCESS_NOTE_RE = re.compile(
    r"\baccessed\b|\bretrieved\s+(?:from|on)\b|\[online\]|\bvisited\s+on\b|\blast\s+visited\b",
    re.IGNORECASE,
)
_WEB_WORDS_RE = re.compile(
    r"\bblog(?:\s*post)?\b|\bweb\s?(?:site|page)\b|\bhome\s?page\b|\bwikipedia\b|\btweet\b"
    r"|\byoutube\b|\bpodcast\b",
    re.IGNORECASE,
)
# What a printed reference says about the kind of work when there is no entry type to read.
_THESIS_RE = re.compile(r"\b(?:thesis|dissertation|habilitationsschrift)\b", re.IGNORECASE)
_REPORT_RE = re.compile(
    r"\b(?:technical|tech\.?|research|internal)\s+rep(?:ort\b|\.)"
    r"|\b(?:working|white|discussion)\s+paper\b|\bunpublished\b|\bmanuscript\b",
    re.IGNORECASE,
)
# Publishers of books, as printed after a title; capitalised, as names are.
_BOOK_PUBLISHER_RE = re.compile(
    r"\b(?:Press|Publishers?|Publishing|Verlag|Springer|Wiley|Elsevier|Routledge|Pearson"
    r"|Prentice[\s-]Hall|McGraw[\s-]Hill|Addison[\s-]Wesley|O['’]Reilly|Penguin|Macmillan"
    r"|Palgrave|SAGE|Taylor\s*(?:&|and)\s*Francis|CRC|Norton|Blackwell|De\s+Gruyter|Brill"
    r"|Kluwer|Morgan\s+Kaufmann|World\s+Scientific|Dover)\b"
)

_SOFTWARE_HOSTS = (
    "github.com",
    "gitlab.com",
    "bitbucket.org",
    "pypi.org",
    "cran.r-project.org",
    "npmjs.com",
    "huggingface.co",
)
_DATASET_HOSTS = ("kaggle.com", "zenodo.org")
# Sites that host papers: a link to one is not a sign of a web page.
_SCHOLARLY_HOSTS = (
    "openreview.net",
    "aclanthology.org",
    "aclweb.org",
    "proceedings.neurips.cc",
    "papers.nips.cc",
    "proceedings.mlr.press",
    "jmlr.org",
    "openaccess.thecvf.com",
    "ojs.aaai.org",
    "ijcai.org",
    "ieeexplore.ieee.org",
    "dl.acm.org",
    "link.springer.com",
    "sciencedirect.com",
    "onlinelibrary.wiley.com",
    "tandfonline.com",
    "academic.oup.com",
    "cambridge.org",
    "nature.com",
    "science.org",
    "pnas.org",
    "journals.aps.org",
    "iopscience.iop.org",
    "semanticscholar.org",
    "ncbi.nlm.nih.gov",
    "europepmc.org",
    "jstor.org",
    "ssrn.com",
    "biorxiv.org",
    "medrxiv.org",
    "researchgate.net",
    "hal.science",
    "dblp.org",
)


def classify(ref: Reference) -> Classification:
    """Decide the kind of ``ref`` and whether it can be checked.

    The first rule that applies wins:

    1. a DOI or arXiv id: checkable, whatever the entry claims to be;
    2. patents, 3. standards, 4. software, 5. datasets and 6. web pages: not checkable;
    7. books and chapters (or a book's ISBN), 8. theses and reports: checkable with low
       coverage;
    9. no title (and no ISBN of the work itself): not checkable;
    10. ``@misc`` and unknown types without a URL: checkable with low coverage;
    11. everything else is a paper.

    Entry types decide rules 2-6 on their own. Clues in the text (a GitHub link, an access date,
    "U.S. Patent") count only for entries not presented as published works: a journal article
    that links its code, or a Zotero export that stamps ``urldate`` on every entry, is still a
    paper. An ISBN makes a book only of an entry that could be one (see :func:`_isbn_of_book`):
    the ISBN on a paper or chapter is its volume's, as in ACM's exports of conference papers.

    A reference taken from text (no entry type) has only its printed string to go by. Its venue
    presents it as published, the string itself is searched for the clues of rules 2, 3 and 6,
    and rules 7 and 8 read the kind from it (see :func:`_printed_kind`). Rules 9 and 10 do not
    apply: without a title, the string is searched as printed, and the missing type says
    nothing about the work, which is taken for a paper unless the string says otherwise. A
    journal article printed without its title (``A. Einstein, Ann. Phys. 17, 891 (1905).``,
    see :func:`~citevet.extract.rules.printed_without_title`) names its journal, volume and
    page, so it is a published paper whatever links follow it. A chapter printed without a
    title of its own (``R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and
    T. Piran (North-Holland, Amsterdam, 1983).``, see
    :func:`~citevet.extract.rules.printed_as_chapter`) is a chapter, with the low coverage of
    rule 7.
    """
    entry_type = (ref.entry_type or "").lower()
    printed = _printed(ref)
    type_kind = _printed_kind(ref) if printed else _kind_of_type(entry_type)
    if ref.doi or ref.arxiv_id:
        if ref.arxiv_id and (printed or type_kind in (Kind.OTHER, Kind.WEB)):
            type_kind = Kind.PAPER
        elif type_kind is Kind.OTHER and _isbn_of_book(ref, entry_type):
            type_kind = Kind.BOOK
        return Classification(type_kind, checkable=True, low_coverage=False, reason=None)

    clues = not _presented_as_published(ref, entry_type)
    for kind, types, detector in (
        (Kind.PATENT, PATENT_TYPES, _mentions_patent),
        (Kind.STANDARD, STANDARD_TYPES, _mentions_standard),
        (Kind.SOFTWARE, SOFTWARE_TYPES, _looks_like_software),
        (Kind.DATASET, DATASET_TYPES, _looks_like_dataset),
        (Kind.WEB, WEB_TYPES, _looks_like_web_page),
    ):
        if entry_type in types or (clues and detector(ref)):
            return Classification(
                kind, checkable=False, low_coverage=False, reason=_NOT_COVERED[kind]
            )

    if printed:
        if type_kind in _LOW_COVERAGE:
            return Classification(
                type_kind, checkable=True, low_coverage=True, reason=_LOW_COVERAGE[type_kind]
            )
        return Classification(type_kind, checkable=True, low_coverage=False, reason=None)
    if not ref.title and not _isbn_of_book(ref, entry_type):
        return Classification(type_kind, checkable=False, low_coverage=False, reason=_NO_TITLE)
    low_coverage_kind = _low_coverage_kind(ref, entry_type)
    if low_coverage_kind is not None:
        reason = _LOW_COVERAGE[low_coverage_kind]
        return Classification(low_coverage_kind, checkable=True, low_coverage=True, reason=reason)
    return Classification(Kind.PAPER, checkable=True, low_coverage=False, reason=None)


def _printed(ref: Reference) -> bool:
    """Whether ``ref`` was taken from text (a PDF or a pasted list): it has no entry type."""
    return ref.entry_type is None


def _printed_text(ref: Reference) -> tuple[str, ...]:
    """The printed string of a reference taken from text, to search for clues; nothing for a
    BibTeX entry, whose fields are searched instead."""
    return (ref.raw,) if _printed(ref) else ()


def _printed_kind(ref: Reference) -> Kind:
    """The kind of work a printed reference names: a chapter when it names the book it is in
    and no title of its own, a thesis or report when the string says so ("PhD thesis",
    "Technical Report"), a book when it carries the book's ISBN or a publisher and no journal
    or proceedings, otherwise a paper. A clue read wrongly costs little: it can only turn "not
    found" into "can't check"."""
    if _journal_article_without_title(ref):
        return Kind.PAPER
    if _chapter_without_title(ref):
        return Kind.CHAPTER
    if _THESIS_RE.search(ref.raw):
        return Kind.THESIS
    if _REPORT_RE.search(ref.raw):
        return Kind.REPORT
    if not ref.venue and (_isbn_of_book(ref, "") or _BOOK_PUBLISHER_RE.search(ref.raw)):
        return Kind.BOOK
    return Kind.PAPER


def _kind_of_type(entry_type: str) -> Kind:
    for types, kind in (
        (PAPER_TYPES, Kind.PAPER),
        (BOOK_TYPES, Kind.BOOK),
        (CHAPTER_TYPES, Kind.CHAPTER),
        (THESIS_TYPES, Kind.THESIS),
        (REPORT_TYPES, Kind.REPORT),
        (WEB_TYPES, Kind.WEB),
        (SOFTWARE_TYPES, Kind.SOFTWARE),
        (DATASET_TYPES, Kind.DATASET),
        (STANDARD_TYPES, Kind.STANDARD),
        (PATENT_TYPES, Kind.PATENT),
    ):
        if entry_type in types:
            return kind
    return Kind.OTHER


def _low_coverage_kind(ref: Reference, entry_type: str) -> Kind | None:
    """Rules 7, 8 and 10: the kind for works the databases cover only partly.

    The entry type names the kind when it can; otherwise a book's ISBN makes the entry a book.
    """
    for types, kind in (
        (CHAPTER_TYPES, Kind.CHAPTER),
        (BOOK_TYPES, Kind.BOOK),
        (THESIS_TYPES, Kind.THESIS),
        (REPORT_TYPES, Kind.REPORT),
    ):
        if entry_type in types:
            return kind
    if _isbn_of_book(ref, entry_type):
        return Kind.BOOK
    if _is_generic(entry_type) and not ref.url:
        return Kind.OTHER
    return None


def _isbn_of_book(ref: Reference, entry_type: str) -> bool:
    """Whether ``ref`` has an ISBN that identifies the cited work itself, as a book.

    That is so for book types (``@book``, ``@proceedings``...) and for ``@misc``, unknown or
    missing types that name no journal or proceedings. Papers and chapters carry the ISBN of
    the volume they appeared in, and that volume is not the work cited.
    """
    if not ref.isbn:
        return False
    if entry_type in BOOK_TYPES:
        return True
    return _is_generic(entry_type) and not _names_container(ref)


def _names_container(ref: Reference) -> bool:
    """Whether the entry names the journal or proceedings it appeared in.

    A reference without BibTeX fields has only its venue to go by.
    """
    if ref.fields:
        return any(ref.fields.get(name) for name in _CONTAINER_FIELDS)
    return bool(ref.venue)


def _is_generic(entry_type: str) -> bool:
    """``@misc`` and types BibTeX styles do not know, which say nothing about the work."""
    return entry_type == "misc" or entry_type not in _KNOWN_TYPES


def _presented_as_published(ref: Reference, entry_type: str) -> bool:
    """A typed entry, or a reference taken from text, with a journal, proceedings, school or
    publisher that is not a code host or a patent office: it describes a published work,
    whatever its links say."""
    if _is_generic(entry_type) and not _printed(ref):
        return False
    if _journal_article_without_title(ref):
        return True
    containers = [name for name in (ref.venue, ref.publisher) if name]
    return bool(containers) and not any(
        _CODE_HOST_NAME_RE.search(name) or _PATENT_RE.search(name) for name in containers
    )


def _journal_article_without_title(ref: Reference) -> bool:
    """Whether ``ref`` is taken from text and printed as authors, journal, volume, page and year
    without a title: "K. S. Novoselov et al., Science 306, 666 (2004)"."""
    return _printed(ref) and not ref.title and printed_without_title(ref.raw) is not None


def _chapter_without_title(ref: Reference) -> bool:
    """Whether ``ref`` is taken from text and printed as authors, then the book they wrote a
    chapter in, without a title of its own: "R. W. P. Drever, in Gravitational Radiation,
    edited by N. Deruelle and T. Piran (North-Holland, Amsterdam, 1983)"."""
    return _printed(ref) and not ref.title and printed_as_chapter(ref.raw) is not None


def _texts(ref: Reference, *names: str) -> list[str]:
    values = [ref.fields.get(name, "") for name in names]
    return [value for value in values if value]


def _mentions_patent(ref: Reference) -> bool:
    texts = [
        *_texts(ref, "title", "note", "howpublished", "number", "type", "publisher"),
        ref.venue or "",
        *_printed_text(ref),
    ]
    return any(_PATENT_RE.search(text) for text in texts)


def _mentions_standard(ref: Reference) -> bool:
    texts = [
        *_texts(ref, "title", "note", "howpublished", "number", "type", "series"),
        *_texts(ref, "organization", "institution", "publisher"),
        ref.venue or "",
        *(author.family for author in ref.authors),
        *_printed_text(ref),
    ]
    if any(_STANDARD_RE.search(text) for text in texts):
        return True
    return bool(ref.url and _STANDARD_URL_RE.search(ref.url))


def _looks_like_software(ref: Reference) -> bool:
    host, path = _host_and_path(ref.url)
    if _on_host(host, _SOFTWARE_HOSTS) and not (
        _on_host(host, ("huggingface.co",)) and path.startswith("/datasets/")
    ):
        return True
    containers = [ref.venue or "", *_texts(ref, "publisher", "howpublished")]
    if any(_CODE_HOST_NAME_RE.search(text) for text in containers):
        return True
    return any(_SOFTWARE_WORDS_RE.search(text) for text in _texts(ref, "note", "type"))


def _looks_like_dataset(ref: Reference) -> bool:
    host, path = _host_and_path(ref.url)
    if _on_host(host, ("huggingface.co",)) and path.startswith("/datasets/"):
        return True
    return _on_host(host, _DATASET_HOSTS)


def _looks_like_web_page(ref: Reference) -> bool:
    host, _ = _host_and_path(ref.url)
    if _on_host(host, _SCHOLARLY_HOSTS):
        return False
    if _texts(ref, "urldate", "lastchecked"):
        return True
    notes = _texts(ref, "note", "howpublished")
    if any(_ACCESS_NOTE_RE.search(text) for text in (*notes, *_printed_text(ref))):
        return True
    if not _is_generic((ref.entry_type or "").lower()):
        return False
    if any(_WEB_WORDS_RE.search(text) for text in notes):
        return True
    return bool(ref.url) and not ref.venue and not ref.publisher


def _host_and_path(url: str | None) -> tuple[str, str]:
    """Lower-case host without ``www.`` and the path of ``url``; empty strings when absent."""
    if not url:
        return "", ""
    try:
        parts = urlsplit(url if "://" in url else f"http://{url}")
        host = parts.hostname or ""
    except ValueError:  # e.g. an unbalanced "[" read as an IPv6 address
        return "", ""
    return host.removeprefix("www."), parts.path


def _on_host(host: str, domains: tuple[str, ...]) -> bool:
    return bool(host) and any(host == domain or host.endswith(f".{domain}") for domain in domains)
