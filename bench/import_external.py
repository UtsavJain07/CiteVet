"""Import the external labelled datasets as benchmark items.

Each source is downloaded once, at a pinned revision, into ``bench/.cache/external/`` and checked
against the checksum recorded here, so a rerun reads exactly the same bytes. The items go to
``bench/data/external/<name>.jsonl`` and their hashes to ``bench/data/hashes.json``. Samples are
drawn with fixed seeds, so a rerun writes identical files; a file whose recorded hash would change
is left alone unless ``--force`` is given.

    uv run python -m bench.import_external [--only NAME] [--force]

``bench/data/README.md`` describes every source, its licence and how its items were made.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

import httpx

from bench.common import (
    CACHE,
    DATA,
    Item,
    Split,
    load_hashes,
    save_hashes,
    sha256_file,
    write_items,
)
from citevet.extract.bib import parse_bib
from citevet.text import collapse_ws

logger = logging.getLogger(__name__)

USER_AGENT = "citevet-bench"
SEED = 0
EXTERNAL_DATA = DATA / "external"
EXTERNAL_CACHE = CACHE / "external"


# --- Sources -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Download:
    """A file to fetch once and keep in the cache."""

    url: str
    path: str
    """Where the file goes, relative to the cache directory."""
    sha256: str | None = None
    """Expected checksum; a download that differs is an error rather than new data."""


ICLR_REVISION = "0e36cb80c250e76c02a7aff8760823620adf3078"
ICLR_FILE = Download(
    url=(
        "https://huggingface.co/datasets/Afrostnova/Hallucinated_Citation/resolve/"
        f"{ICLR_REVISION}/iclr2026_hallucinated/hallucinated_refs_structured.json"
    ),
    path="iclr2026/hallucinated_refs_structured.json",
    sha256="d8861bbec7e09117b6ae2c8e37b85ea99cbdaa3e7af991151fa504fd6aecca0a",
)
CITERESOLVE_REVISION = "0b0e7ccedbe51a4d6d31827a39efd378943f3b8d"
CITERESOLVE_FILE = Download(
    url=(
        "https://huggingface.co/datasets/cheney777/CiteResolve/resolve/"
        f"{CITERESOLVE_REVISION}/citeresolve.jsonl"
    ),
    path="citeresolve/citeresolve.jsonl",
    sha256="a9b8982200543f960dc152b6d1b364fd4045450432f102b2e9f0a875bb76ec69",
)
BADALOVA_MAYR_FILE = Download(
    url=(
        "https://zenodo.org/api/records/24762550/files/"
        "manual_reference_verification_dataset.csv/content"
    ),
    path="badalova_mayr/manual_reference_verification_dataset.csv",
    sha256="27e9e9da5a729fb78484f8848dab8dc4a2b20d8ec0a953a44067e5ab57285da8",
)
CHECK_HALLUCINATIONS_REPO = "ASSERT-KTH/check-hallucinations"
CHECK_HALLUCINATIONS_COMMIT = "fa86732a33bb249aa771b24a01ca1f1f1feaae59"
CHECK_HALLUCINATIONS_CORPUS = "scripts/corpus"


class SourceChanged(RuntimeError):
    """A downloaded file does not have the checksum recorded for it."""


def fetch(client: httpx.Client, download: Download, cache: Path) -> bytes:
    """The file's bytes, from the cache when it holds a copy with the right checksum."""
    path = cache / download.path
    if path.exists():
        data = path.read_bytes()
        if download.sha256 is None or _sha256(data) == download.sha256:
            logger.debug("Using the cached copy of %s", download.url)
            return data
        logger.warning("The cached %s has the wrong checksum; downloading it again", path.name)
    logger.info("Downloading %s", download.url)
    response = client.get(download.url)
    response.raise_for_status()
    data = response.content
    digest = _sha256(data)
    if download.sha256 is not None and digest != download.sha256:
        raise SourceChanged(
            f"{download.url} has sha256 {digest}, not the recorded {download.sha256}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(data)
    partial.replace(path)
    return data


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob_sha(data: bytes) -> str:
    """The id git gives a file with this content, as listed by GitHub's tree API."""
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


# --- BibTeX ------------------------------------------------------------------------------------

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "%": r"\%",
    "&": r"\&",
    "#": r"\#",
    "$": r"\$",
    "_": r"\_",
    "~": r"\textasciitilde{}",
}
_LATEX_SPECIAL_RE = re.compile(r"[\\{}%&#$_~]")
_KEY_STOPWORDS = frozenset(
    {"a", "an", "the", "on", "of", "in", "for", "to", "and", "with", "towards", "toward"}
)
VERBATIM_FIELDS = frozenset({"doi", "eprint", "url"})


def escape_latex(text: str) -> str:
    """``text`` as a BibTeX value that LaTeX (and CiteVet's reader) turns back into ``text``."""
    return _LATEX_SPECIAL_RE.sub(lambda match: _LATEX_ESCAPES[match.group(0)], text)


def bibtex_entry(entry_type: str, key: str, fields: Sequence[tuple[str, str | None]]) -> str:
    """One BibTeX entry with a field per line. Empty values are left out.

    Values are plain text and escaped here; ``doi``, ``eprint`` and ``url`` are written verbatim
    (minus braces, which no identifier needs).
    """
    present = [(name, value) for name, value in fields if value]
    lines = [f"@{entry_type}{{{key},"]
    for index, (name, value) in enumerate(present):
        if name in VERBATIM_FIELDS:
            text = re.sub(r"[{}\s]", "", value)
        elif name == "author":
            text = value  # already a BibTeX name list, escaped name by name
        else:
            text = escape_latex(collapse_ws(value))
        comma = "," if index < len(present) - 1 else ""
        lines.append(f"  {name} = {{{text}}}{comma}")
    lines.append("}")
    return "\n".join(lines)


def bibtex_names(names: Sequence[str], *, truncated: bool = False) -> str:
    """A BibTeX ``author`` value: names joined by ``and``, ``and others`` when cut short.

    Names that BibTeX would split wrongly (organisations, names holding the word "and") are
    wrapped in braces so they stay one name.
    """
    parts = []
    for name in names:
        escaped = escape_latex(collapse_ws(name))
        if _is_organisation(name) or re.search(r"\band\b", name, re.IGNORECASE):
            escaped = "{" + escaped + "}"
        parts.append(escaped)
    if truncated:
        parts.append("others")
    return " and ".join(parts)


_ORGANISATION_RE = re.compile(
    r"\b(?:administration|agency|association|bureau|center|centre|collaboration|committee|"
    r"consortium|council|department|foundation|group|initiative|institute|ministry|"
    r"organi[sz]ation|project|society|team|university|inc|ltd|llc|corporation)\b",
    re.IGNORECASE,
)


def _is_organisation(name: str) -> bool:
    return _ORGANISATION_RE.search(name) is not None


def bibtex_key(first_author: str | None, year: int | None, title: str) -> str:
    """A key in the usual ``family + year + first title word`` style, ASCII only."""
    family = ""
    if first_author:
        name = first_author.split(",", 1)[0] if "," in first_author else first_author.split()[-1]
        family = _ascii_word(name)
    words = [_ascii_word(word) for word in title.split()]
    word = next((w for w in words if w and w not in _KEY_STOPWORDS), "")
    return f"{family or 'anon'}{year or ''}{word}"


def _ascii_word(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", folded.lower())


# --- Sampling ----------------------------------------------------------------------------------


def seeded_order[T](values: Sequence[T], seed: int | str) -> list[T]:
    """``values`` shuffled into an order fixed by ``seed``.

    Each value gets a key from ``random.Random(seed).random()``, the one part of the module whose
    output Python keeps stable across versions (``shuffle`` and ``sample`` are not promised to).
    """
    rng = random.Random(seed)  # noqa: S311 - sampling a benchmark, not security
    keys = [rng.random() for _ in values]
    order = sorted(range(len(values)), key=keys.__getitem__)
    return [values[index] for index in order]


def allocate[K: Hashable](counts: Mapping[K, int], total: int) -> dict[K, int]:
    """Split ``total`` across groups in proportion to ``counts`` (largest remainders win).

    Ties go to the group listed first. Raises ``ValueError`` when the groups are too small.
    """
    available = sum(counts.values())
    if total > available:
        raise ValueError(f"cannot take {total} from {available}")
    exact = {group: total * count / available for group, count in counts.items()}
    shares = {group: int(value) for group, value in exact.items()}
    ordered = sorted(counts, key=lambda group: shares[group] - exact[group])
    for group in ordered[: total - sum(shares.values())]:
        shares[group] += 1
    return shares


def stratified_split[T](
    groups: Mapping[str, Sequence[T]], sizes: Mapping[Split, int], seed: int
) -> dict[Split, list[T]]:
    """Draw each split from every group in proportion to the group's size, without overlap."""
    orders = {name: seeded_order(members, seed) for name, members in sorted(groups.items())}
    counts = {name: len(members) for name, members in orders.items()}
    taken = dict.fromkeys(orders, 0)
    result: dict[Split, list[T]] = {}
    for split, size in sizes.items():
        remaining = {name: counts[name] - taken[name] for name in orders}
        quotas = allocate({name: counts[name] for name in orders}, size)
        for name, quota in quotas.items():
            if quota > remaining[name]:
                raise ValueError(f"group {name!r} has too few members for the {split} split")
        result[split] = []
        for name, quota in quotas.items():
            start = taken[name]
            result[split].extend(orders[name][start : start + quota])
            taken[name] += quota
    return result


def grouped_split[T](
    groups: Mapping[str, Sequence[T]],
    sizes: Mapping[Split, int],
    seed: int,
    *,
    cap: int | None = None,
) -> dict[Split, list[T]]:
    """Fill each split with whole groups, so no group appears in two splits.

    Groups are visited in a seeded order and go to the first split they still fit in. A group
    larger than ``cap`` contributes a seeded sample of ``cap`` members, which keeps one source
    from crowding out the others.
    """
    remaining = dict(sizes)
    result: dict[Split, list[T]] = {split: [] for split in sizes}
    for name in seeded_order(sorted(groups), seed):
        members = list(groups[name])
        if cap is not None and len(members) > cap:
            members = seeded_order(members, f"{seed}:{name}")[:cap]
        for split in sizes:
            if 0 < len(members) <= remaining[split]:
                result[split].extend(members)
                remaining[split] -= len(members)
                break
        if not any(remaining.values()):
            return result
    short = {split: count for split, count in remaining.items() if count}
    raise ValueError(f"not enough groups to fill the splits; missing {short}")


# --- ICLR 2026 desk rejections -------------------------------------------------------------------

ICLR_SIZES: dict[Split, int] = {"dev": 20, "test": 40}
ICLR_MAX_PER_SUBMISSION = 3

_YEAR_END_RE = re.compile(r"[\s,]*\(?\b((?:19|20)\d{2})[a-z]{0,2}\)?(?=\s*(?:[.;](?!\d)|$))")
_LEAD_IN_RE = re.compile(
    r"^(?:in\s*:|in\b|published\s+(?:at|in)\b|accepted\s+(?:at|to|in)\b|to\s+appear\s+in\b)\s*",
    re.IGNORECASE,
)
_EDITORS_RE = re.compile(r"^.{0,120}?\((?:eds?|editors?)\.?\)\s*,?\s*", re.IGNORECASE)
_EMPTY_PARENS_RE = re.compile(r"\(\s*\)")
_DANGLING_PAGES_RE = re.compile(r",?\s*\b(?:pp?\.|pages?)\s*$", re.IGNORECASE)
_TRAILING_MONTH_RE = re.compile(
    r",?\s*\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s*$",
    re.IGNORECASE,
)
_ABBREVIATION_END_RE = re.compile(r"\b[A-Z][a-z]{0,5}\.$")
_PAGE = r"[A-Za-z]{0,4}\d+[\w.]*"
_PAGES = rf"{_PAGE}(?:\s*[-\u2010-\u2015\u2212]+\s*{_PAGE})?"
_VOLUME_ISSUE_PAGES_RE = re.compile(rf",\s*(\d+)\s*(?:\(\s*([^()]*?)\s*\))?\s*:\s*({_PAGES})\s*$")
_VOLUME_ISSUE_RE = re.compile(r",\s*(\d+)\s*\(\s*([^()]+?)\s*\)\s*$")
_TRAILING_VOLUME_RE = re.compile(r",\s*(\d{1,4})\s*$")
_VOLUME_RE = re.compile(r",?\s*\b(?:vol(?:ume)?\.?)\s*(\d+)(?:\s+of\b\s*([^,.]*))?", re.IGNORECASE)
_NUMBER_RE = re.compile(r",?\s*\b(?:no\.|number|issue)\s*(\d+)", re.IGNORECASE)
_PAGES_RE = re.compile(rf",?\s*\b(?:pp?\.|pages?)\s*({_PAGES})", re.IGNORECASE)
_PUBLISHERS = (
    "IEEE",
    "ACM",
    "Springer",
    "Elsevier",
    "PMLR",
    "AAAI Press",
    "MIT Press",
    "Curran Associates, Inc.",
    "Curran Associates",
    "Association for Computing Machinery",
    "Association for Computational Linguistics",
    "OpenReview.net",
    "Wiley",
    "Cambridge University Press",
    "Oxford University Press",
)
_PUBLISHER_RE = re.compile(
    r"[.,]\s+(" + "|".join(re.escape(name) for name in _PUBLISHERS) + r")\.?\s*$"
)
_DASH_RE = re.compile(r"\s*[-\u2010-\u2015\u2212]+\s*")

_PREPRINT_RE = re.compile(r"\b(?:arxiv|corr|biorxiv|medrxiv|chemrxiv|ssrn|preprint)\b", re.I)
_OTHER_RE = re.compile(
    r"\b(?:thesis|dissertation|technical report|tech\. rep|report|blog|website|online|github|"
    r"hugging\s*face|patent|manuscript)\b|^[\w.-]+/[\w.-]+$",
    re.IGNORECASE,
)
_BOOK_PUBLISHER_RE = re.compile(r"\b(?:press|publishing|publishers?|verlag)\b", re.IGNORECASE)
_JOURNAL_PROCEEDINGS_RE = re.compile(
    r"^(?:proc(?:eedings|\.)?\s+of\s+the\s+)?(?:national academy|vldb endowment|acm on\b|"
    r"royal society)|^proc(?:eedings|\.)?\s+of\s+the\s+ieee$",
    re.IGNORECASE,
)
_JOURNAL_RE = re.compile(
    r"\b(?:journal|transactions|letters|magazine|annals|bulletin|quarterly|jmlr|tmlr|tacl|"
    r"tpami|ijcv)\b",
    re.IGNORECASE,
)
_CONFERENCE_RE = re.compile(
    r"\b(?:proc|conf)\.|\b(?:proceedings|conference|workshop|symposium|meeting|congress|"
    r"neural information processing systems|neurips|nips|icml|iclr|cvpr|iccv|eccv|wacv|bmvc|"
    r"aaai|ijcai|acl|emnlp|naacl|eacl|coling|findings|kdd|sigir|sigmod|www|chi|uist|"
    r"interspeech|icassp|uai|aistats|colt|corl|rss|icra|iros|miccai|usenix|infocom|siggraph|"
    r"cikm|wsdm|recsys|icde|vldb|ccs|ndss|osdi|sosp|nsdi|isca|micro|asplos|fpga|dac|icse|fse|"
    r"ase|issta|pldi|popl)\b",
    re.IGNORECASE,
)
_ACRONYM_RE = re.compile(r"^[A-Z][A-Za-z]*[A-Z][A-Za-z]*(?:[ -]?'?\d{2,4})?$")
_ET_AL_RE = re.compile(r"[,\s]*\bet\.?\s*al\b\.?$", re.IGNORECASE)
_ENUMERATION_RE = re.compile(r"^(?:\(?\d{1,3}[.)]|\[\d{1,3}\]|[-\u2013\u2022*])\s*")
_QUOTES = "\"'“”‘’«»"
_SPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[\W_]+")
_CLOSING_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}[a-z]{0,2}\)?(?=\s*(?:[.;](?!\d)|$))")
# What may follow a reference's closing year without starting another reference: links (PDF
# extraction leaves spaces inside them), DOIs, arXiv ids and the words that introduce them.
_CONTINUATION_RE = re.compile(
    r"https?://\S+(?:\s+\S*/\S*)*|\bdoi:?\s*\S+(?:\s+\S*\d\S*)?|\barxiv:?\s*[\w./-]*|"
    r"\baccessed:?\s*\S+|\b(?:url|available|online|retrieved|from|at|preprint|in|press)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_LINK_RE = re.compile(
    r"(?:\burl:?\s*)?https?:\s*//(?:\\\s|\S)+(?:\s+\S*/\S*)*|\bdoi:?\s*10\.\S+(?:\s+\S*\d\S*)?|"
    r"\bavailable\s+(?:at|online)\b:?",
    re.IGNORECASE,
)
_ARXIV_MENTION = r"(?:arxiv:?|arxiv\.org/(?:abs|pdf)/|abs/)"
_TITLE_YEAR_RE = re.compile(r",\s*(?:19|20)\d{2}[a-z]{0,2}$")
_ABBREVIATIONS = frozenset({"vs", "e.g", "i.e", "cf", "etc", "al", "no", "vol"})
_NAME_PARTICLES = frozenset(
    {"van", "von", "der", "den", "de", "del", "della", "di", "da", "du", "la", "le", "dos", "bin"}
)
_LATEX_ESCAPED_RE = re.compile(r"\\([&%$#_])")
# A DOI that PDF extraction broke over two lines continues with a digit, or with a lower-case
# word that holds digits; a capitalised word after it starts the next sentence.
_DOI_CONTINUATION_RE = re.compile(r"([./-]?)\s+(\d[\w.()/-]*|[a-z][\w.()/-]*\d[\w.()/-]*)")
_COMMENT_HEADER = (
    "The following references in this submission do not refer to real documents and/or have "
    "major errors in bibliographic information:"
)
_REFERENCE_LINE_END_RE = re.compile(r"(?:(?:19|20)\d\d[a-z]?\)?|\S+/\S+)[.\"”]*$")


@dataclass(frozen=True, slots=True)
class Venue:
    """A venue string taken apart."""

    name: str
    volume: str | None = None
    number: str | None = None
    pages: str | None = None
    publisher: str | None = None
    year: int | None = None
    series: str | None = None


def parse_venue(text: str) -> Venue:
    """Split a printed venue such as "In Speech Communication, volume 47, pp. 95-121, 2007".

    Everything after the reference's closing year is dropped: it is a DOI or URL already held
    elsewhere, or the start of the next reference when the source joined two.
    """
    text = collapse_ws(text.replace("$", "")).strip(" ,;" + _QUOTES)
    text = _EDITORS_RE.sub("", _LEAD_IN_RE.sub("", text))
    year = None
    closing = _YEAR_END_RE.search(text)
    if closing is not None:
        year = int(closing.group(1))
        text = text[: closing.start()]
    text = _TRAILING_MONTH_RE.sub("", text)
    publisher = None
    found = _PUBLISHER_RE.search(text)
    if found is not None:
        publisher = found.group(1)
        text = text[: found.start()]
    volume = number = pages = series = None
    found = _PAGES_RE.search(text)
    if found is not None:
        pages = found.group(1)
        text = text[: found.start()] + text[found.end() :]
    found = _VOLUME_RE.search(text)
    if found is not None:
        volume, series = found.group(1), (found.group(2) or "").strip() or None
        text = text[: found.start()] + text[found.end() :]
    found = _NUMBER_RE.search(text)
    if found is not None:
        number = found.group(1)
        text = text[: found.start()] + text[found.end() :]
    text = _DANGLING_PAGES_RE.sub("", _EMPTY_PARENS_RE.sub("", text)).strip(" ,;")
    if pages is None and volume is None:
        found = _VOLUME_ISSUE_PAGES_RE.search(text)
        if found is not None:
            volume, number, pages = found.group(1), found.group(2) or number, found.group(3)
            text = text[: found.start()]
    if volume is None:
        found = _VOLUME_ISSUE_RE.search(text) or _TRAILING_VOLUME_RE.search(text)
        if found is not None:
            volume = found.group(1)
            number = found.group(2) if found.re is _VOLUME_ISSUE_RE else number
            text = text[: found.start()]
    name = _venue_name(text)
    return Venue(name, volume, number or None, page_range(pages), publisher, year, series)


def _venue_name(text: str) -> str:
    """The venue without the separators around it; a final full stop stays on an abbreviation.

    What is left without a word in it (a stray page number) is no venue.
    """
    name = _LEAD_IN_RE.sub("", text.strip(" ,;:" + _QUOTES))
    if name.endswith(".") and not _ABBREVIATION_END_RE.search(name):
        name = name.rstrip(".").rstrip()
    return name if re.search(r"[^\W\d_]{2}", name) else ""


def page_range(pages: str | None) -> str | None:
    """Pages with the BibTeX range dash: ``95-121`` becomes ``95--121``."""
    text = collapse_ws(pages or "").strip(" ,.")
    return _DASH_RE.sub("--", text) if text else None


def entry_type_for(venue: str) -> str:
    """``article``, ``inproceedings``, ``book`` or ``misc``, judged from the venue's name.

    ``book`` is for a venue that is only a publisher ("MIT Press"), which the entry then holds
    as its publisher.
    """
    if not venue or _PREPRINT_RE.search(venue):
        return "misc"
    if _JOURNAL_PROCEEDINGS_RE.search(venue) or _JOURNAL_RE.search(venue):
        return "article"
    if _CONFERENCE_RE.search(venue):
        return "inproceedings"
    if _OTHER_RE.search(venue):
        return "misc"
    if _BOOK_PUBLISHER_RE.search(venue):
        return "book"
    # Venues cited by a bare acronym are almost always conferences ("In ICAIL, 2023").
    return "inproceedings" if _ACRONYM_RE.match(venue) else "article"


@dataclass(frozen=True, slots=True)
class IclrCitation:
    """One desk-rejection citation, cleaned and ready to write as BibTeX."""

    submission: str
    number: int
    title: str
    authors: list[str]
    truncated: bool
    venue: Venue
    year: int | None
    doi: str | None
    arxiv_id: str | None
    url: str | None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def item_id(self) -> str:
        return f"iclr2026:{self.submission}:{self.number:02d}"


def clean_iclr_citation(
    submission: Mapping[str, Any], citation: Mapping[str, Any]
) -> IclrCitation | str:
    """The citation's usable fields, or why it cannot be used.

    The structured records come from a parse of the desk-rejection comments. Some join two or
    more of the listed references into one record, and some lost their title or author list on
    the way; those are left out rather than guessed at.
    """
    raw = _plain(_text(citation.get("raw_text")))
    if not raw:
        return "no reference text"
    title = _clean_title(_plain(_text(citation.get("title"))))
    span = title_span(raw, title) if _usable_title(title) else None
    # A title that follows a colon is only the second half of the printed one.
    if span is None or raw[: span[0]].rstrip(" " + _QUOTES).endswith(":"):
        return "no usable title"
    authors, truncated = _clean_authors(citation.get("authors"), raw[: span[0]], title)
    if authors is None:
        return "no usable author list"
    tail = raw[span[1] :]
    comment = _text(submission.get("desk_reject_comment_raw"))
    if joins_references(tail, raw, comment):
        return "joins several references"
    # The venue is read from the printed text after the title: the record's own venue field
    # sometimes lost words ("Proc. IEEE INFOCOM" became "Proc INFOCOM"). It is the fallback
    # for references printed with the venue before the title.
    venue = parse_venue(_without_links(tail))
    recorded = parse_venue(_without_links(_plain(_text(citation.get("venue")))))
    if not venue.name and recorded.name:
        venue = replace(venue, name=recorded.name)
    # The year closing the printed venue is the reference's own; the record's year field can
    # come from text after it.
    year = venue.year or recorded.year or _year(citation.get("year"))
    meta: dict[str, Any] = {
        "raw_text": _text(citation.get("raw_text")),
        "citation_id": _text(citation.get("citation_id")),
        "submission_title": collapse_ws(_text(submission.get("paper_title"))),
        "openreview": _text(submission.get("url")),
    }
    note = collapse_ws(_text(citation.get("ac_note")))
    if note:
        meta["ac_note"] = note
    return IclrCitation(
        submission=_text(submission.get("paper_id")),
        number=_citation_number(_text(citation.get("citation_id"))),
        title=title,
        authors=authors,
        truncated=truncated,
        venue=venue,
        year=year,
        doi=printed_doi(raw, _text(citation.get("doi"))),
        arxiv_id=_cited_arxiv_id(raw, _text(citation.get("arxiv_id"))),
        url=_cited_url(raw, _text(citation.get("url"))),
        meta=meta,
    )


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _without_links(text: str) -> str:
    """Printed text after the title with URLs and DOIs taken out (they have their own fields)."""
    return _LINK_RE.sub(" ", text).lstrip(" .,;:)]" + _QUOTES)


def _plain(text: str) -> str:
    """Text with whitespace collapsed and LaTeX escapes that leaked from PDFs ("\\&") undone."""
    return _LATEX_ESCAPED_RE.sub(r"\1", collapse_ws(text))


def _year(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and 1000 <= value <= 2100:
        return value
    return None


def _citation_number(citation_id: str) -> int:
    found = re.search(r"\d+", citation_id)
    return int(found.group(0)) if found else 0


def _squash(text: str) -> str:
    """Lower-case letters and digits only, for finding one text inside another."""
    return _NON_WORD_RE.sub("", text.casefold())


def _clean_title(title: str) -> str:
    """The title without surrounding quotes and punctuation, or a year the parser left on it."""
    previous = None
    while previous != title:
        previous = title
        title = collapse_ws(title).strip(" ,;" + _QUOTES).removesuffix(".")
        title = _TITLE_YEAR_RE.sub("", title)
    return title


def _usable_title(title: str) -> bool:
    """At least three words, no author list, and not cut short at an abbreviation ("vs.")."""
    words = title.split()
    return (
        len(words) >= 3
        and " et al" not in f" {title.lower()}"
        and words[-1].lower() not in _ABBREVIATIONS
    )


def title_span(raw: str, title: str) -> tuple[int, int] | None:
    """Start and end of ``title`` in ``raw``, compared on letters and digits only."""
    target = _squash(title)
    if not target:
        return None
    folded: list[str] = []
    origin: list[int] = []
    for index, char in enumerate(raw):
        for piece in _squash(char):
            folded.append(piece)
            origin.append(index)
    found = "".join(folded).find(target)
    if found < 0:
        return None
    return origin[found], origin[found + len(target) - 1] + 1


def _clean_authors(value: object, printed: str, title: str) -> tuple[list[str] | None, bool]:
    """Author names without list numbering, quotes or "et al."; None when the list is unusable.

    ``printed`` is the reference text before the title. A name found only in the title is a
    stray title word and is dropped; any other name missing from ``printed``, or printed text
    that no name accounts for, means the list was parsed wrongly.
    """
    if not isinstance(value, list):
        return None, False
    names: list[str] = []
    truncated = re.search(r"\bet\.?\s*al\b", printed, re.IGNORECASE) is not None
    printed_squashed = _squash(printed)
    for entry in value:
        name = _plain(_text(entry))
        name = _ENUMERATION_RE.sub("", name).strip(" ," + _QUOTES)
        if _ET_AL_RE.search(name) or name.lower() in {"et al", "et al.", "others"}:
            truncated = True
            name = _ET_AL_RE.sub("", name).strip(" ,")
            if name.lower() in {"et al", "et al.", "others", "and", ""}:
                continue
        name = re.sub(r"^and\s+", "", name)
        if not _plausible_name(name):
            return None, False
        if _squash(name) not in printed_squashed:
            if _squash(name) in _squash(title):
                continue
            return None, False
        names.append(name if re.search(r"\b\w\.$", name) else name.removesuffix("."))
    if not names or not _accounts_for(printed, names):
        return None, False
    return names, truncated


def _accounts_for(printed: str, names: Sequence[str]) -> bool:
    """Whether ``names`` cover the printed author list, give or take "and", "et al." and a year.

    Letters left over mean a name was lost, or the title starts later than the record says.
    """
    rest = _squash(printed)
    for name in names:
        piece = _squash(name)
        position = rest.find(piece)
        if position < 0:
            return False
        rest = rest[:position] + rest[position + len(piece) :]
    return len(re.sub(r"and|etal|eds?|\d", "", rest)) < 3


def _plausible_name(name: str) -> bool:
    """A person or organisation, not a stray piece of the reference or of the comment."""
    if not name or len(name) > 60 or re.search(r"[\d;]|https?:|www\.", name):
        return False
    words = name.split()
    if len(words) > 6:
        return False
    # Names are capitalised apart from particles ("van der", "de la") and the odd lower-case
    # given name; a run of lower-case words is a sentence.
    lower = [word for word in words if word[0].islower() and word not in _NAME_PARTICLES]
    return len(lower) <= 1


def joins_references(tail: str, raw: str, comment: str) -> bool:
    """Whether a record holds more than the one reference its title belongs to.

    ``tail`` is the record's text after the title. Two signals: words other than a link, DOI
    or arXiv id after the reference's closing year; or at least two lines of the
    desk-rejection comment that each end like a reference being found in ``raw``.
    """
    closing = _CLOSING_YEAR_RE.search(tail)
    if closing is not None:
        rest = _CONTINUATION_RE.sub(" ", tail[closing.end() :])
        if len(_WORD_RE.findall(rest)) >= 2:
            return True
    lines = [
        collapse_ws(line).lstrip("-\u2022* ").strip()
        for line in comment.split("\n")
        if collapse_ws(line) and collapse_ws(line) != _COMMENT_HEADER
    ]
    whole = [line for line in lines if len(line) > 20 and line in raw]
    return sum(1 for line in whole if _REFERENCE_LINE_END_RE.search(line)) >= 2


def _squeezed(text: str) -> str:
    return _SPACE_RE.sub("", text).lower()


def _cited(raw: str, value: str) -> str | None:
    """``value`` without the spaces PDF extraction leaves in it, if the reference prints it."""
    value = _SPACE_RE.sub("", value).rstrip(".")
    return value if value and value.lower() in _squeezed(raw) else None


def printed_doi(raw: str, doi: str) -> str | None:
    """The DOI as printed in ``raw``, rejoined where a line break split it.

    The records cut such DOIs at the break ("10.1016/j.jcp" for "10.1016/j.jcp. 2022.111264").
    None when ``raw`` does not print ``doi``.
    """
    doi = _SPACE_RE.sub("", doi).rstrip(".")
    if not doi:
        return None
    printed = re.search(r"\s*".join(map(re.escape, doi)), raw, re.IGNORECASE)
    if printed is None:
        return None
    found = _SPACE_RE.sub("", printed.group(0))
    end = printed.end()
    while (more := _DOI_CONTINUATION_RE.match(raw, end)) is not None:
        found += more.group(1) + more.group(2)
        end = more.end()
    return found.rstrip(".")


def _cited_arxiv_id(raw: str, arxiv_id: str) -> str | None:
    """The arXiv id when the reference names it as one (not, say, digits inside a DOI)."""
    arxiv_id = _SPACE_RE.sub("", arxiv_id)
    if not arxiv_id:
        return None
    mention = re.compile(_ARXIV_MENTION + re.escape(arxiv_id.lower()))
    return arxiv_id if mention.search(_squeezed(raw)) else None


def _cited_url(raw: str, url: str) -> str | None:
    """A printed URL that points below a site's root."""
    url = _cited(raw, url) or ""
    found = re.match(r"https?://[^/]+/(.+)", url)
    return url if found and found.group(1).strip("/") else None


def iclr_entry(citation: IclrCitation) -> str:
    """The citation as BibTeX, with the venue in the field its kind of venue uses."""
    venue = citation.venue
    first = citation.authors[0] if citation.authors else None
    key = bibtex_key(first, citation.year, citation.title)
    entry_type = entry_type_for(venue.name)
    fields: list[tuple[str, str | None]] = [
        ("author", bibtex_names(citation.authors, truncated=citation.truncated)),
        ("title", citation.title),
    ]
    arxiv_id = citation.arxiv_id
    publisher = venue.publisher
    if entry_type == "article":
        fields.append(("journal", venue.name))
    elif entry_type == "inproceedings":
        fields += [("booktitle", venue.name), ("series", venue.series)]
    elif entry_type == "book":
        publisher = venue.name
    elif not (arxiv_id and _PREPRINT_RE.search(venue.name)):
        fields.append(("howpublished", venue.name))
    fields += [
        ("volume", venue.volume),
        ("number", venue.number),
        ("pages", venue.pages),
        ("year", str(citation.year) if citation.year else None),
        ("publisher", publisher),
        ("doi", citation.doi),
    ]
    if arxiv_id:
        fields += [("eprint", arxiv_id), ("archiveprefix", "arXiv")]
    fields.append(("url", citation.url))
    return bibtex_entry(entry_type, key, fields)


def iclr_items(
    submissions: Sequence[Mapping[str, Any]],
    seed: int = SEED,
    sizes: Mapping[Split, int] = ICLR_SIZES,
) -> list[Item]:
    """Sample the usable citations, keeping each submission's citations in one split."""
    groups: dict[str, list[IclrCitation]] = defaultdict(list)
    skipped: Counter[str] = Counter()
    for submission in submissions:
        citations = submission.get("hallucinated_citations")
        for citation in citations if isinstance(citations, list) else []:
            cleaned = clean_iclr_citation(submission, citation)
            if isinstance(cleaned, str):
                skipped[cleaned] += 1
            else:
                groups[cleaned.submission].append(cleaned)
    usable = sum(len(members) for members in groups.values())
    logger.info(
        "iclr2026: %d usable citations from %d submissions; left out: %s",
        usable,
        len(groups),
        ", ".join(f"{count} {reason}" for reason, count in skipped.most_common()) or "none",
    )
    splits = grouped_split(groups, sizes, seed, cap=ICLR_MAX_PER_SUBMISSION)
    return [
        Item(
            id=citation.item_id,
            dataset="iclr2026",
            split=split,
            label="problem",
            fault="iclr2026",
            kind="bibtex",
            bibtex=iclr_entry(citation),
            origin=citation.submission,
            meta=citation.meta,
        )
        for split, members in splits.items()
        for citation in members
    ]


# --- CiteResolve -------------------------------------------------------------------------------

CITERESOLVE_SIZES: dict[Split, int] = {"dev": 20, "test": 50}


def citeresolve_items(
    rows: Sequence[Mapping[str, Any]],
    seed: int = SEED,
    sizes: Mapping[Split, int] = CITERESOLVE_SIZES,
) -> list[Item]:
    """A sample stratified by recoverability; the gold source goes into ``meta``."""
    by_label: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in sorted(rows, key=lambda row: _record_id(row)):
        label = _text(row.get("label")).strip()
        if not label or not _text(row.get("citation")).strip():
            raise ValueError(f"CiteResolve row {row.get('id')!r} has no label or citation")
        by_label[label].append(row)
    logger.info(
        "citeresolve: %s",
        ", ".join(f"{len(members)} {label}" for label, members in sorted(by_label.items())),
    )
    splits = stratified_split(by_label, sizes, seed)
    items = []
    for split, members in splits.items():
        for row in members:
            record = _record_id(row)
            items.append(
                Item(
                    id=f"citeresolve:{split}:{record:03d}",
                    dataset="citeresolve",
                    split=split,
                    label="problem",
                    fault=_text(row.get("label")).strip().lower(),
                    kind="raw",
                    raw=collapse_ws(_text(row.get("citation"))),
                    origin=str(record),
                    meta={
                        "source": row.get("source"),
                        "corrected_citation": row.get("corrected_citation"),
                    },
                )
            )
    return items


def _record_id(row: Mapping[str, Any]) -> int:
    value = row.get("id")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError(f"CiteResolve row without an integer id: {value!r}")


# --- Badalova & Mayr ---------------------------------------------------------------------------

BADALOVA_MAYR_TOOLS = (
    "checkifexist",
    "hallucitechecker",
    "hallucinator",
    "halref",
    "refchecker",
    "bibcheck",
)
_TOOL_OUTPUTS = frozenset({"flagged", "not_flagged"})


def badalova_mayr_items(text: str) -> list[Item]:
    """Every reference, labelled by the manual check, with each tool's published output."""
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿"), newline=""))
    items = []
    for row in reader:
        values = {name: (value or "").strip() for name, value in row.items() if name}
        document = values["document_id"]
        number = values["reference_number"]
        found = re.fullmatch(r"[A-Za-z]*(\d+)", number)
        if not document or found is None:
            raise ValueError(f"unexpected reference id {document!r} {number!r}")
        manual = values["manual_label"].lower()
        tools = {tool: values[tool].lower() for tool in BADALOVA_MAYR_TOOLS}
        odd = {output for output in tools.values() if output not in _TOOL_OUTPUTS}
        if not manual or odd:
            raise ValueError(f"unexpected labels for {document} {number}: {manual!r} {odd}")
        real = manual == "verified"
        items.append(
            Item(
                id=f"badalova_mayr:{document}:{int(found.group(1)):03d}",
                dataset="badalova_mayr",
                split="test",
                label="real" if real else "problem",
                fault=None if real else manual,
                kind="raw",
                raw=collapse_ws(values["reference"]),
                origin=f"{document}_{number}",
                meta={
                    "manual_label": manual,
                    "tools": tools,
                    "document_title": values["document_title"],
                    "document_url": values["document_url"],
                    "document_venue": values["document_venue"],
                    "document_year": values["document_year"],
                },
            )
        )
    labels = Counter(item.meta["manual_label"] for item in items)
    logger.info("badalova_mayr: %d references (%s)", len(items), dict(sorted(labels.items())))
    return items


# --- check-hallucinations corpus ---------------------------------------------------------------

CHECK_HALLUCINATIONS_FAULTS = {
    "classics.bib": "invented_field",
    "invented.bib": "invented_title",
}
"""Fault per file of ``corpus/invented/``, after each file's own description: ``classics.bib``
repeats real references with one field invented, ``invented.bib`` holds invented titles."""


def check_hallucinations_items(files: Mapping[str, str]) -> list[Item]:
    """Items from the corpus files, keyed by their path below ``scripts/corpus/``.

    The corpus marks its labels by directory: ``real/`` entries must be confirmed by a checker,
    ``invented/`` entries reported.
    """
    items = []
    for path in sorted(files):
        parts = PurePosixPath(path).parts
        if len(parts) != 2 or parts[0] not in {"real", "invented"}:
            raise ValueError(f"unexpected corpus file {path!r}")
        group, name = parts
        text = files[path]
        result = parse_bib(text, file=name)
        if result.problems:
            raise ValueError(f"{path}: {result.problems[0].message}")
        note = _leading_comment(text)
        for number, reference in enumerate(result.references, start=1):
            real = group == "real"
            meta: dict[str, Any] = {"file": f"{CHECK_HALLUCINATIONS_CORPUS}/{path}"}
            if note:
                meta["note"] = note
            items.append(
                Item(
                    id=f"check_hallucinations:{group}-{PurePosixPath(name).stem}:{number:02d}",
                    dataset="check_hallucinations",
                    split="test",
                    label="real" if real else "problem",
                    fault=None if real else CHECK_HALLUCINATIONS_FAULTS.get(name, "invented"),
                    kind="bibtex",
                    bibtex=reference.raw.strip(),
                    origin=f"{path}:{reference.key}",
                    meta=meta,
                )
            )
    labels = Counter(item.label for item in items)
    logger.info("check_hallucinations: %d entries (%s)", len(items), dict(sorted(labels.items())))
    return items


def _leading_comment(text: str) -> str:
    """The ``%`` comment lines a file starts with, joined into one sentence."""
    lines = []
    for line in text.splitlines():
        if not line.startswith("%"):
            break
        lines.append(line.lstrip("% ").strip())
    return collapse_ws(" ".join(lines))


# --- Importers ---------------------------------------------------------------------------------


def import_iclr2026(client: httpx.Client, cache: Path) -> list[Item]:
    data = json.loads(fetch(client, ICLR_FILE, cache))
    if not isinstance(data, list):
        raise ValueError("the ICLR file is not a list of submissions")
    return iclr_items(data)


def import_citeresolve(client: httpx.Client, cache: Path) -> list[Item]:
    text = fetch(client, CITERESOLVE_FILE, cache).decode("utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    return citeresolve_items(rows)


def import_badalova_mayr(client: httpx.Client, cache: Path) -> list[Item]:
    return badalova_mayr_items(fetch(client, BADALOVA_MAYR_FILE, cache).decode("utf-8"))


def import_check_hallucinations(client: httpx.Client, cache: Path) -> list[Item]:
    """List the corpus through GitHub's tree API, then fetch each file from the raw host."""
    listing = Download(
        url=(
            f"https://api.github.com/repos/{CHECK_HALLUCINATIONS_REPO}/git/trees/"
            f"{CHECK_HALLUCINATIONS_COMMIT}?recursive=1"
        ),
        path=f"check_hallucinations/tree-{CHECK_HALLUCINATIONS_COMMIT}.json",
    )
    tree = json.loads(fetch(client, listing, cache))
    prefix = f"{CHECK_HALLUCINATIONS_CORPUS}/"
    files: dict[str, str] = {}
    for node in tree.get("tree", []):
        path = node.get("path", "")
        if node.get("type") != "blob" or not path.startswith(prefix) or not path.endswith(".bib"):
            continue
        download = Download(
            url=(
                f"https://raw.githubusercontent.com/{CHECK_HALLUCINATIONS_REPO}/"
                f"{CHECK_HALLUCINATIONS_COMMIT}/{path}"
            ),
            path=f"check_hallucinations/{CHECK_HALLUCINATIONS_COMMIT}/{path}",
        )
        data = fetch(client, download, cache)
        if git_blob_sha(data) != node.get("sha"):
            raise SourceChanged(f"{download.url} does not match the tree listing")
        files[path.removeprefix(prefix)] = data.decode("utf-8")
    if not files:
        raise ValueError("no corpus files found in the repository tree")
    return check_hallucinations_items(files)


IMPORTERS: dict[str, Callable[[httpx.Client, Path], list[Item]]] = {
    "iclr2026": import_iclr2026,
    "citeresolve": import_citeresolve,
    "badalova_mayr": import_badalova_mayr,
    "check_hallucinations": import_check_hallucinations,
}


class FrozenDataChanged(RuntimeError):
    """A data file would change although its hash is recorded."""


def store(path: Path, items: Iterable[Item], recorded: str | None, *, force: bool = False) -> str:
    """Write the items to ``path`` and return the file's hash.

    When ``recorded`` (the hash on file) differs from the new one, the old file is kept and
    ``FrozenDataChanged`` raised unless ``force`` is set: test-split hashes are frozen once
    published, so a change has to be deliberate.
    """
    draft = path.with_name(path.name + ".new")
    try:
        count = write_items(draft, items)
        digest = sha256_file(draft)
        if recorded is not None and recorded != digest and not force:
            raise FrozenDataChanged(
                f"{path.name} would change (recorded {recorded[:12]}, new {digest[:12]}); "
                "rerun with --force to replace it"
            )
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)
    logger.info("Wrote %d items to %s", count, path.name)
    return digest


def summarize(items: Sequence[Item]) -> str:
    """Counts per split, label and fault, for the log."""
    counts = Counter((item.split, item.label, item.fault or "-") for item in items)
    return "; ".join(
        f"{split}/{label}/{fault}: {count}"
        for (split, label, fault), count in sorted(counts.items())
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.import_external",
        description="Download the external labelled datasets and write them as benchmark items.",
    )
    parser.add_argument("--only", choices=sorted(IMPORTERS), help="import just this dataset")
    parser.add_argument(
        "--force", action="store_true", help="replace files whose recorded hash would change"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    names = [args.only] if args.only else list(IMPORTERS)
    recorded = load_hashes()
    written: dict[str, str] = {}
    with httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=60.0, follow_redirects=True
    ) as client:
        for name in names:
            items = IMPORTERS[name](client, EXTERNAL_CACHE)
            logger.info("%s: %s", name, summarize(items))
            path = EXTERNAL_DATA / f"{name}.jsonl"
            key = path.relative_to(DATA).as_posix()
            written[key] = store(path, items, recorded.get(key), force=args.force)
    # Read the hashes again right before saving, so entries other scripts wrote meanwhile stay.
    save_hashes(load_hashes() | written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
