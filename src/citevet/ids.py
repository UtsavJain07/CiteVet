"""Identifier parsing: DOIs, arXiv identifiers and ISBNs.

Every ``normalize_*`` function returns the canonical form used throughout CiteVet, or ``None``
when the input is not a valid identifier. Every ``find_*`` function looks for the first valid
identifier inside free text such as a URL, a note field or a printed reference.
"""

from __future__ import annotations

import re
from urllib.parse import unquote

# --- DOIs -----------------------------------------------------------------------------------

_DOI_PREFIX_RE = re.compile(
    r"^(?:https?://)?(?:dx\.|www\.)?doi\.org/|^(?:info:)?doi:\s*|^doi\s+", re.IGNORECASE
)
_DOI_VALID_RE = re.compile(r"^10\.\d{4,9}(?:\.\d+)*/\S+$")
_DOI_IN_TEXT_RE = re.compile(r"10\.\d{4,9}(?:\.\d+)*/[^\s\"<>{}|\\^`]+", re.IGNORECASE)
_TRAILING_PUNCT = ".,;:'\""
_BRACKETS = {")": "(", "]": "[", "}": "{", ">": "<"}


def _trim_doi_tail(doi: str) -> str:
    """Drop trailing punctuation and closing brackets that are not part of the DOI."""
    while doi:
        last = doi[-1]
        if last in _TRAILING_PUNCT or (
            last in _BRACKETS and doi.count(last) > doi.count(_BRACKETS[last])
        ):
            doi = doi[:-1]
        else:
            break
    return doi


def _has_dot_segment(doi: str) -> bool:
    """Whether a ``/``-separated part of ``doi`` is ``.`` or ``..``, also once percent-decoded.

    Sources put DOIs into URL paths (``/works/{doi}``), where such a part is resolved away:
    ``10.1038/../../works/10.1038/nature14539`` would fetch the record of another DOI.
    """
    for segment in doi.split("/"):
        for _ in range(3):
            decoded = unquote(segment)
            if decoded == segment:
                break
            segment = decoded
        if segment in (".", ".."):
            return True
    return False


def normalize_doi(value: str) -> str | None:
    """``https://doi.org/10.1038/NATURE14539.`` → ``10.1038/nature14539``.

    DOIs are case-insensitive, so the canonical form is lower-case. A DOI with a ``.`` or
    ``..`` path segment is rejected: URLs resolve such segments away, so it could not be looked
    up as written.
    """
    text = unquote(value.strip())
    text = _DOI_PREFIX_RE.sub("", text).strip()
    text = _trim_doi_tail(text).lower()
    if not _DOI_VALID_RE.match(text) or _has_dot_segment(text):
        return None
    return text


_URL_QUERY_RE = re.compile(r"(https?://[^\s?#]+)[?#]\S*")
_DOI_URL_SUFFIX_RE = re.compile(
    r"(?:\.pdf|/pdf|/full|/abstract|/epdf|/epub|/meta|\.full|\.abstract|\.html?)+$", re.IGNORECASE
)
_BIORXIV_VERSION_RE = re.compile(r"^(10\.1101/[\d.]+)v\d+$")


def find_doi(text: str) -> str | None:
    """The first DOI in ``text``, normalised.

    Works on links as well as prose: query strings, what publishers append to a DOI in their
    URLs (``.pdf``, ``/full``, ``/abstract``...) and bioRxiv version suffixes are removed, so
    ``https://link.springer.com/content/pdf/10.1007/x.pdf`` gives ``10.1007/x``.
    """
    cleaned = _URL_QUERY_RE.sub(r"\1", unquote(text))
    for match in _DOI_IN_TEXT_RE.finditer(cleaned):
        candidate = _DOI_URL_SUFFIX_RE.sub("", _trim_doi_tail(match.group(0)))
        doi = normalize_doi(candidate)
        if doi:
            return _BIORXIV_VERSION_RE.sub(r"\1", doi)
    return None


# --- arXiv ----------------------------------------------------------------------------------

_ARXIV_NEW = r"(?P<new>(?P<yy>\d{2})(?P<mm>0[1-9]|1[0-2])\.\d{4,5})"
_ARXIV_OLD = (
    r"(?P<old>(?P<archive>[a-z]+(?:-[a-z]+)*)(?:\.[a-z]{2})?/(?P<oyy>\d{2})(?:0[1-9]|1[0-2])\d{3})"
)
_ARXIV_ID_RE = re.compile(rf"^(?:{_ARXIV_NEW}|{_ARXIV_OLD})(?:v\d+)?$", re.IGNORECASE)
_ARXIV_PREFIX_RE = re.compile(
    r"^(?:https?://)?(?:www\.|export\.)?arxiv\.org/(?:abs|pdf|html)/|^arxiv:\s*",
    re.IGNORECASE,
)
_ARXIV_MARKED_RE = re.compile(
    rf"(?:arxiv(?:\.org/(?:abs|pdf|html))?[:/]\s*|\babs/)(?:{_ARXIV_NEW}|{_ARXIV_OLD})(?:v\d+)?",
    re.IGNORECASE,
)
_ARXIV_BARE_NEW_RE = re.compile(rf"(?<![\d.]){_ARXIV_NEW}(?:v\d+)?(?![\d.]*\d)")
_ARXIV_MENTION_RE = re.compile(r"arxiv|\bcorr\b", re.IGNORECASE)


def normalize_arxiv_id(value: str) -> str | None:
    """``arXiv:1706.03762v5`` → ``1706.03762``; ``math.GT/0309136`` → ``math/0309136``.

    The version suffix is dropped. Old-style identifiers lose their subject class, as arXiv's
    canonical form does.
    """
    text = _ARXIV_PREFIX_RE.sub("", value.strip())
    text = re.sub(r"\.pdf$", "", text, flags=re.IGNORECASE)
    match = _ARXIV_ID_RE.match(text)
    if not match:
        return None
    if match.group("new"):
        return match.group("new")
    archive = match.group("archive").lower()
    number = text.split("/", 1)[1]
    number = re.sub(r"v\d+$", "", number, flags=re.IGNORECASE)
    return f"{archive}/{number}"


def find_arxiv_id(text: str) -> str | None:
    """The first arXiv identifier in ``text``.

    Explicitly marked identifiers (``arXiv:...``, ``arxiv.org/abs/...``, CoRR's ``abs/...``) are
    always accepted. A bare new-style number such as ``1706.03762`` is accepted only when the text
    also mentions arXiv or CoRR, because page and report numbers look the same.
    """
    marked = _ARXIV_MARKED_RE.search(text)
    if marked:
        start = marked.start("new") if marked.group("new") else marked.start("old")
        return normalize_arxiv_id(text[start : marked.end()])
    if _ARXIV_MENTION_RE.search(text):
        bare = _ARXIV_BARE_NEW_RE.search(text)
        if bare:
            return normalize_arxiv_id(bare.group(0))
    return None


def arxiv_year(arxiv_id: str) -> int | None:
    """The year an arXiv id was assigned: ``1706.03762`` → 2017, ``hep-th/9901001`` → 1999."""
    match = _ARXIV_ID_RE.match(arxiv_id)
    if not match:
        return None
    if match.group("new"):
        return 2000 + int(match.group("yy"))
    yy = int(match.group("oyy"))
    return 1900 + yy if yy >= 91 else 2000 + yy


def arxiv_doi(arxiv_id: str) -> str:
    """The DataCite DOI arXiv registers for every paper, in normalised (lower-case) form."""
    return f"10.48550/arxiv.{arxiv_id.lower()}"


def arxiv_id_from_doi(doi: str) -> str | None:
    """``10.48550/arXiv.1706.03762`` → ``1706.03762``; ``None`` for other DOIs."""
    prefix = "10.48550/arxiv."
    lowered = doi.lower()
    if not lowered.startswith(prefix):
        return None
    return normalize_arxiv_id(doi[len(prefix) :])


# --- ISBNs ----------------------------------------------------------------------------------

_ISBN_IN_TEXT_RE = re.compile(r"(?<![\dX])(?:97[89][\s-]?)?(?:\d[\s-]?){9}[\dX](?![\dX])", re.I)


def _isbn10_valid(digits: str) -> bool:
    total = sum((10 - i) * (10 if c == "X" else int(c)) for i, c in enumerate(digits))
    return total % 11 == 0


def _isbn13_check(first12: str) -> str:
    total = sum((1 if i % 2 == 0 else 3) * int(c) for i, c in enumerate(first12))
    return str((10 - total % 10) % 10)


def normalize_isbn(value: str) -> str | None:
    """Any valid ISBN-10 or ISBN-13 → its ISBN-13 digits; ``None`` if the checksum fails."""
    text = re.sub(r"^\s*isbn(?:-1[03])?:?\s*", "", value, flags=re.IGNORECASE)
    digits = re.sub(r"[\s-]", "", text).upper()
    if re.fullmatch(r"\d{9}[\dX]", digits) and _isbn10_valid(digits):
        first12 = "978" + digits[:9]
        return first12 + _isbn13_check(first12)
    if re.fullmatch(r"97[89]\d{10}", digits) and _isbn13_check(digits[:12]) == digits[12]:
        return digits
    return None


def find_isbn(text: str) -> str | None:
    """The first valid ISBN in ``text``, as ISBN-13."""
    for match in _ISBN_IN_TEXT_RE.finditer(text):
        isbn = normalize_isbn(match.group(0))
        if isbn:
            return isbn
    return None
