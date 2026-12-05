"""Small text helpers shared by the source clients and the matcher."""

from __future__ import annotations

import html
import re

from citevet.models import Author

# Only tags that publishers actually put in titles are removed, so text such as
# "x < y and y > z" survives. Namespaced JATS/MathML tags are always markup.
_KNOWN_TAGS = (
    "a|b|i|u|em|strong|sub|sup|sc|scp|span|small|big|br|p|div|font|tt|code|italic|bold|underline|"
    "monospace|roman|sans-serif|overline|strike|inline-formula|disp-formula|tex-math|named-content|"
    "styled-content|alternatives|label|ext-link|uri|title|math|mi|mo|mn|ms|mtext|mrow|msub|msup|"
    "msubsup|mfrac|msqrt|mroot|mover|munder|munderover|mspace|mstyle|mtable|mtr|mtd|semantics|annotation"
)
_TAG_RE = re.compile(
    rf"</?(?:(?:jats|mml|xlink):[\w.-]+|(?:{_KNOWN_TAGS}))(?:\s[^<>]*)?/?>", re.IGNORECASE
)
_MATHML_RE = re.compile(r"<(mml:)?math\b.*?</(mml:)?math>", re.IGNORECASE | re.DOTALL)
_WS_RE = re.compile(r"\s+")


def collapse_ws(text: str) -> str:
    """Replace every run of whitespace with one space and trim the ends."""
    return _WS_RE.sub(" ", text).strip()


def strip_markup(text: str) -> str:
    """Remove JATS/HTML/MathML tags and decode entities, as found in Crossref and DataCite titles.

    Entities are decoded first, repeatedly, because some records escape their markup twice
    (``&amp;lt;i&amp;gt;``). MathML blocks are reduced to their text content rather than dropped,
    so ``<mml:math><mml:mi>α</mml:mi></mml:math>-stable laws`` keeps its ``α``.
    """
    for _ in range(3):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded

    def _math_text(match: re.Match[str]) -> str:
        return _TAG_RE.sub("", match.group(0))

    without_math = _MATHML_RE.sub(_math_text, text)
    return collapse_ws(_TAG_RE.sub("", without_math))


def truncate(text: str, limit: int) -> str:
    """Shorten ``text`` to at most ``limit`` characters, ending with an ellipsis when cut."""
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


_PARTICLES = frozenset(
    {
        "van",
        "von",
        "de",
        "der",
        "den",
        "del",
        "della",
        "di",
        "da",
        "du",
        "le",
        "la",
        "dos",
        "das",
        "do",
        "bin",
        "ibn",
        "al",
        "el",
        "ten",
        "ter",
        "zu",
        "vom",
        "y",
    }
)
_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})


def split_display_name(name: str) -> Author | None:
    """Split a display name such as ``Ludwig van Beethoven`` into family and given names.

    ``Family, Given`` is honoured. Lower-case particles (``van``, ``de``...) stay with the family
    name, and suffixes such as ``Jr.`` are dropped. Returns ``None`` for an empty name.
    """
    text = collapse_ws(name)
    if not text:
        return None
    if "," in text:
        family, given = (part.strip() for part in text.split(",", 1))
        if family and given and given.rstrip(".").lower() not in _SUFFIXES:
            return Author(family=family, given=given)
        text = family or given
    tokens = text.split(" ")
    while len(tokens) > 1 and tokens[-1].rstrip(".").lower() in _SUFFIXES:
        tokens.pop()
    if len(tokens) == 1:
        return Author(family=tokens[0])
    start = len(tokens) - 1
    while start > 1 and tokens[start - 1] in _PARTICLES:
        start -= 1
    return Author(family=" ".join(tokens[start:]), given=" ".join(tokens[:start]))
