"""Splitting the text of a paper into sentences.

The text comes from LaTeX sources turned into plain text or from the body of a PDF, so it is
full of full stops that end nothing: abbreviations (et al., e.g., Fig. 3, Eq. (2), Sec., Ref.),
initials (J. R. Smith), decimals (0.05), links and dotted forms (U.S., i.i.d.). A full stop
ends a sentence only when the next word cannot continue it; a citation printed after the full
stop (``... is known. [12] We ...``) stays with the sentence it supports. A blank line always
ends a sentence, so headings and paragraphs never run together.
"""

from __future__ import annotations

import re

from citevet.claims.types import Span

__all__ = ["MAX_SENTENCE_CHARS", "excerpt", "split_sentences"]

MAX_SENTENCE_CHARS = 600
"""Longest citing sentence kept whole; longer ones (a table read as text, a run-on list) are cut
down around the citation by :func:`excerpt`."""

_PARAGRAPH_BREAK_RE = re.compile(r"\n[^\S\n]*\n\s*")
# Sentence-final punctuation with the closing quotes and brackets after it, followed by
# whitespace or by a citation printed straight after it ("known.[12]").
_END_RE = re.compile(r"[.!?…]+[\"'”’»)\]]*(?=\s|\[)")
_WORD_RE = re.compile(r"[^\s]+")
_LEADING_PUNCT = "([{\"'“‘«"
# Dotted forms: U.S., Ph.D., e.g., i.i.d., w.r.t., J.-P.
_DOTTED_RE = re.compile(r"(?:[^\W\d_]{1,3}\.-?)+[^\W\d_]{1,3}")
_WINDOW = 48
"""Characters looked at on each side of a full stop: more than any word that decides it."""
_CITATION_CHARS = 120
"""Longest citation in square brackets that is kept with the sentence before it."""

# Abbreviations after which a sentence never ends.
_CONTINUING = frozenset({"e.g", "i.e", "cf", "c.f", "viz", "vs", "resp", "w.r.t", "wrt", "a.k.a"})
# Abbreviations after which a sentence goes on, unless the next word typically starts one.
_ABBREVIATIONS = frozenset(
    {
        "al",
        "alg",
        "app",
        "approx",
        "apps",
        "art",
        "ch",
        "chap",
        "co",
        "col",
        "cols",
        "corp",
        "def",
        "dept",
        "dr",
        "ed",
        "eds",
        "eq",
        "eqn",
        "eqns",
        "eqs",
        "ex",
        "fig",
        "figs",
        "inc",
        "incl",
        "jr",
        "lem",
        "ltd",
        "mr",
        "mrs",
        "ms",
        "no",
        "nos",
        "p",
        "pp",
        "prof",
        "prop",
        "ref",
        "refs",
        "sec",
        "secs",
        "sect",
        "sr",
        "st",
        "suppl",
        "tab",
        "tabs",
        "thm",
        "univ",
        "vol",
        "vols",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)
# Words that open sentences far more often than they follow an abbreviation or an initial:
# "... proposed by Smith et al. We extend ..." ends after "et al.".
_STARTERS = frozenset(
    {
        "a",
        "after",
        "all",
        "also",
        "although",
        "an",
        "another",
        "as",
        "at",
        "because",
        "before",
        "both",
        "but",
        "by",
        "despite",
        "each",
        "finally",
        "first",
        "for",
        "from",
        "furthermore",
        "hence",
        "here",
        "however",
        "if",
        "in",
        "instead",
        "it",
        "its",
        "many",
        "moreover",
        "most",
        "nevertheless",
        "note",
        "on",
        "one",
        "other",
        "our",
        "recently",
        "second",
        "similarly",
        "since",
        "some",
        "such",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "they",
        "third",
        "this",
        "those",
        "thus",
        "to",
        "unlike",
        "we",
        "when",
        "where",
        "while",
        "with",
        "yet",
    }
)


def split_sentences(text: str) -> list[Span]:
    """The sentences of ``text``, in order, each with its offsets in ``text``.

    Spans hold no leading or trailing whitespace and never cross a blank line. Text without a
    sentence end comes back as one span per paragraph; blank text gives no spans.
    """
    spans: list[Span] = []
    start = 0
    for brk in _PARAGRAPH_BREAK_RE.finditer(text):
        _split_paragraph(text, start, brk.start(), spans)
        start = brk.end()
    _split_paragraph(text, start, len(text), spans)
    return spans


def excerpt(
    sentence: str, marker: tuple[int, int], limit: int = MAX_SENTENCE_CHARS
) -> tuple[str, tuple[int, int]]:
    """``sentence`` cut to about ``limit`` characters around ``sentence[marker[0]:marker[1]]``,
    with the marker's offsets in the result.

    The cut falls between words and is shown with "…". A sentence within the limit comes back
    as it is.
    """
    if len(sentence) <= limit:
        return sentence, marker
    start, end = marker
    room = max(0, limit - (end - start))
    left = max(0, start - room // 2)
    right = min(len(sentence), end + room - (start - left))
    left = max(0, min(left, right - limit))
    if left > 0:
        space = sentence.find(" ", left, start)
        left = space + 1 if space != -1 else left
    if right < len(sentence):
        space = sentence.rfind(" ", end, right)
        right = space if space != -1 else right
    prefix = "… " if left > 0 else ""
    suffix = " …" if right < len(sentence) else ""
    shift = len(prefix) - left
    return prefix + sentence[left:right] + suffix, (start + shift, end + shift)


def _split_paragraph(text: str, start: int, end: int, spans: list[Span]) -> None:
    sentence_start = start
    position = start
    while True:
        match = _END_RE.search(text, position, end)
        if match is None:
            break
        boundary = _boundary_after(text, match.start(), match.end(), end)
        position = match.end()
        if boundary is not None:
            _add(text, sentence_start, boundary, spans)
            sentence_start = position = boundary
    _add(text, sentence_start, end, spans)


def _boundary_after(text: str, stop: int, punct_end: int, end: int) -> int | None:
    """Where the sentence ends if the punctuation ``text[stop:punct_end]`` ends it, else None.

    A citation in square brackets right after the punctuation belongs to the sentence when
    the text after it starts a new one (or the paragraph ends); then the sentence ends after
    the citation.
    """
    following = _skip_space(text, punct_end, end)
    if following >= end:
        return punct_end
    if text[following] == "[":
        close = _citation_end(text, following, end)
        if close is not None:
            after = _skip_space(text, close, end)
            if after >= end or not text[after].islower():
                return close if _ends(text, stop, punct_end, after, end) else None
    return punct_end if _ends(text, stop, punct_end, following, end) else None


def _ends(text: str, stop: int, punct_end: int, following: int, end: int) -> bool:
    """Whether the punctuation at ``stop`` ends a sentence, the next word starting at
    ``following`` (``end`` when nothing follows)."""
    if following >= end:
        return True
    first = text[following]
    if first.islower():
        return False
    if "." not in text[stop:punct_end] or text[stop] != ".":
        return True
    word = _word_before(text, stop)
    kind = _abbreviation(word)
    if kind == "continuing":
        return False
    if kind is None:
        return True
    return _is_starter(text, following, end)


def _abbreviation(word: str) -> str | None:
    """``"continuing"`` for e.g. and its kind, ``"abbreviation"`` for other abbreviations,
    initials and dotted forms, ``None`` for any other word."""
    word = word.lstrip(_LEADING_PUNCT)
    lower = word.lower()
    if lower in _CONTINUING:
        return "continuing"
    if lower in _ABBREVIATIONS:
        return "abbreviation"
    if len(word) == 1 and word.isupper():
        return "abbreviation"  # an initial: J. Smith
    if _DOTTED_RE.fullmatch(word):
        return "abbreviation"
    return None


def _is_starter(text: str, start: int, end: int) -> bool:
    """Whether the word at ``start`` usually opens a sentence ("We", "The"), and is not an
    initial such as the "A." of "J. A. Smith"."""
    match = _WORD_RE.match(text, start, min(end, start + _WINDOW))
    if match is None:
        return False
    word = match.group(0)
    bare = word.rstrip(".,;:!?)\"'”’")
    if word.startswith(bare + ".") and len(bare) == 1:
        return False
    return bare.lower() in _STARTERS


def _word_before(text: str, stop: int) -> str:
    window = text[max(0, stop - _WINDOW) : stop]
    if not window or window[-1].isspace():
        return ""
    return window.split()[-1]


def _citation_end(text: str, start: int, end: int) -> int | None:
    """The index after the ``]`` that closes the bracket at ``start``, if it closes soon and
    holds no other bracket or line break."""
    limit = min(end, start + _CITATION_CHARS)
    for index in range(start + 1, limit):
        char = text[index]
        if char == "]":
            return index + 1 if index > start + 1 else None
        if char in "[\n":
            return None
    return None


def _skip_space(text: str, position: int, end: int) -> int:
    while position < end and text[position].isspace():
        position += 1
    return position


def _add(text: str, start: int, end: int, spans: list[Span]) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append(Span(start, end, text[start:end]))
