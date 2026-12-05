"""Text normalisation used whenever a citation is compared with a database record.

The same title or name reaches CiteVet in many spellings: accents composed, decomposed, or printed
by PDF text extraction as separate glyphs ("Scho¨lkopf"); words split across lines with a hyphen;
ligatures and full-width letters; any mix of capitalisation and punctuation. These functions map
all of them to one lower-case form. The result is only ever compared, never shown to users.
"""

from __future__ import annotations

import re
import unicodedata

# Spacing accents that PDF text extraction prints next to the letter they belong to. Compatibility
# decomposition would turn each into a space plus a combining mark and split the word in two, so
# they are dropped before decomposing, and again afterwards because a few rare characters
# decompose into them.
_DETACHED_ACCENTS = frozenset([0x00A8, 0x00B4, *range(0x02C6, 0x02DE)])
_DROP_DETACHED: dict[int, None] = dict.fromkeys(_DETACHED_ACCENTS)

# Letters that Unicode does not decompose into a base letter plus a mark, mapped to the spelling
# databases use when they drop the diacritic (Łukasz → Lukasz, Søgaard → Sogaard).
_UNDECOMPOSABLE = str.maketrans(
    {
        "ł": "l",
        "ø": "o",
        "đ": "d",
        "ð": "d",
        "ħ": "h",
        "ŧ": "t",
        "ı": "i",
        "æ": "ae",
        "œ": "oe",
        "þ": "th",
    }
)

# Letters with a conventional two-letter spelling, which names take when they are written
# without the diacritic (Müller → Mueller, Søgaard → Soegaard, Ångström → Aangstroem).
_SPELLED_OUT = str.maketrans(
    {
        "ä": "ae",
        "ö": "oe",
        "ü": "ue",
        "Ä": "Ae",
        "Ö": "Oe",
        "Ü": "Ue",
        "ß": "ss",
        "ẞ": "SS",
        "å": "aa",
        "Å": "Aa",
        "ø": "oe",
        "Ø": "Oe",
        "æ": "ae",
        "Æ": "Ae",
    }
)

# A word broken across lines: a hyphen (or soft hyphen, or the U+0002 marker some PDF libraries
# put where they removed one) at the end of a line, directly after a letter.
_BROKEN_WORD_RE = re.compile(r"(?:(?<=\w)[-­‐‑]|\x02)[ \t]*(?:\r\n|\r|\n)[ \t]*(?=\w)|\x02[ \t]*")

_PUBLICATION_STATUS_RE = re.compile(
    r"^\s*(?:\[\s*(?:retracted(?:\s+article)?|withdrawn)\s*\]\s*:?"
    r"|(?:retracted(?:\s+article)?|withdrawn)\s*:)\s*",
    re.IGNORECASE,
)


def _keep(char: str) -> bool:
    """Whether ``char`` survives folding: no combining marks, invisible formatting or controls."""
    if unicodedata.combining(char) or ord(char) in _DETACHED_ACCENTS:
        return False
    category = unicodedata.category(char)
    if category in ("Mn", "Me", "Cf"):
        return False
    return category != "Cc" or char.isspace()


def fold(text: str) -> str:
    """Fold case, accents and character variants: ``"Scho¨lkopf"`` → ``"scholkopf"``.

    Steps: drop detached spacing accents (U+00A8, U+00B4, U+02C6–U+02DD); apply compatibility
    decomposition, which also flattens ligatures, full-width letters and superscripts as NFKC
    would; remove combining marks, invisible formatting characters (soft hyphens, zero-width
    spaces) and control characters such as U+0002; casefold; and spell out letters with strokes
    (``ł``, ``ø``, ``đ``...). Punctuation and whitespace are kept. Idempotent.
    """
    decomposed = unicodedata.normalize("NFKD", text.translate(_DROP_DETACHED))
    kept = "".join(char for char in decomposed if _keep(char))
    return kept.casefold().translate(_UNDECOMPOSABLE)


def spell_out(text: str) -> str:
    """Write umlauts and the Nordic letters out as two letters: ``"Schölkopf"`` → ``"Schoelkopf"``.

    ä, ö and ü become ae, oe and ue; ß becomes ss; å becomes aa; ø and æ become oe and ae,
    capitals included. This is how such names are spelled where the letter is not available,
    whereas :func:`fold` drops the diacritic (``"scholkopf"``); a name may reach CiteVet either
    way. Decomposed accents are composed first. Everything else is left as it is, so
    :func:`fold` the result before comparing it.
    """
    return unicodedata.normalize("NFC", text).translate(_SPELLED_OUT)


def normalize_text(text: str) -> str:
    """Fold ``text``, rejoin words hyphenated across lines, and reduce it to words and spaces.

    ``&`` becomes ``and``; every other character that is not a letter, digit or mark becomes a
    space; runs of spaces collapse. ``"Convolu-\\ntional Nets & More."`` →
    ``"convolutional nets and more"``.
    """
    folded = fold(_BROKEN_WORD_RE.sub("", text)).replace("&", " and ")
    spaced = "".join(char if unicodedata.category(char)[0] in "LNM" else " " for char in folded)
    return " ".join(spaced.split())


def normalize_title(text: str) -> str:
    """Normalise a title for comparison, ignoring a retraction or withdrawal marker.

    Publishers prefix the title of a retracted article with ``RETRACTED:`` or
    ``RETRACTED ARTICLE:`` (``WITHDRAWN:`` for withdrawn ones). The article is still the cited
    work, so the marker is removed; retraction is reported separately. A trailing period goes
    with the rest of the punctuation.
    """
    return normalize_text(_PUBLICATION_STATUS_RE.sub("", text, count=1))


def tokens(text: str) -> list[str]:
    """The words of ``text`` after :func:`normalize_text`."""
    return normalize_text(text).split()
