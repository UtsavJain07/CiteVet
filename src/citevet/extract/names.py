"""Splitting BibTeX name lists such as ``author`` and ``editor`` into authors.

BibTeX separates names with ``and`` and accepts three forms for each name: ``First von Last``,
``von Last, First`` and ``von Last, Jr, First``. The ``von`` part is recognised by its lower-case
first letter, and anything inside braces is protected: ``{Barnes and Noble}`` is one organisation.
"""

from __future__ import annotations

import re

from citevet.extract.latex import latex_to_text, matching_brace
from citevet.models import Author

_OTHERS_RE = re.compile(r"^(?:others|et\.?\s*al\.?)$", re.IGNORECASE)
_TRAILING_ET_AL_RE = re.compile(r"[\s~,;]+et\.?[\s~]*al\.?$", re.IGNORECASE)
_SUFFIX_RE = re.compile(r"^(?:jr|sr|ii|iii|iv)\.?$", re.IGNORECASE)
_SEPARATORS = " \t\r\n~"


def parse_bibtex_names(value: str) -> tuple[list[Author], bool]:
    """Parse a BibTeX name list into authors, and whether the list is truncated.

    ``and others`` and a trailing ``et al.`` mark a truncated list and produce no author. A
    fully braced name such as ``{World Health Organization}`` is an organisation and keeps the
    whole name as its family name. LaTeX is decoded after splitting, so braces still protect
    ``and`` and commas inside names. ``family`` keeps the von part (``van der Maaten``) and drops
    suffixes such as ``Jr.``.
    """
    authors: list[Author] = []
    truncated = False
    for name in _split_on_and(value):
        name, had_et_al = _drop_trailing_et_al(name)
        truncated = truncated or had_et_al
        if not name:
            continue
        if _OTHERS_RE.match(name.strip("{} ")):
            truncated = True
            continue
        for single in _split_inline_list(name):
            author = _parse_name(single)
            if author is not None:
                authors.append(author)
    return authors, truncated


def _words(text: str, separators: str = _SEPARATORS) -> list[str]:
    """Split ``text`` at any of ``separators`` outside braces; empty pieces are dropped."""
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
            depth = max(depth - 1, 0)
        if depth == 0 and char in separators:
            words.append("".join(current))
            current = []
        else:
            current.append(char)
        index += 1
    words.append("".join(current))
    return [word.strip() for word in words if word.strip()]


def _split_on_and(value: str) -> list[str]:
    """Names separated by a whitespace-delimited ``and`` (any case) outside braces."""
    names: list[list[str]] = [[]]
    for word in _words(value):
        if word.lower() == "and":
            names.append([])
        else:
            names[-1].append(word)
    return [" ".join(words) for words in names if words]


def _drop_trailing_et_al(name: str) -> tuple[str, bool]:
    trimmed = name.strip().strip(",;").strip()
    match = _TRAILING_ET_AL_RE.search(trimmed)
    if match is None:
        return trimmed, False
    return trimmed[: match.start()].strip().strip(",;").strip(), True


def _split_inline_list(name: str) -> list[str]:
    """Undo a common mistake: several people separated by commas instead of ``and``.

    ``Ada Lovelace, Alan Turing, Grace Hopper`` and ``Lovelace, Ada, Turing, Alan`` are lists.
    A real BibTeX name has at most two commas, and its middle part is a suffix such as ``Jr.``,
    so names with one comma, or with a suffix, are never split.
    """
    pieces = [piece for piece in _words(name, ",") if piece]
    if len(pieces) < 3 or any(_SUFFIX_RE.match(piece) for piece in pieces[1:]):
        return [name]
    if all(len(_words(piece)) >= 2 for piece in pieces):
        return pieces
    if len(pieces) % 2 == 0:
        return [f"{pieces[i]}, {pieces[i + 1]}" for i in range(0, len(pieces), 2)]
    return [name]


def _parse_name(name: str) -> Author | None:
    name = name.strip().strip(",;").strip()
    if not name:
        return None
    if name.startswith("{") and matching_brace(name, 0) == len(name) - 1:
        organisation = latex_to_text(name)
        return Author(family=organisation) if organisation else None
    parts = [part.strip() for part in _words(name, ",")]
    if len(parts) == 1:
        given_words, family_words = _split_first_von_last(_words(parts[0]))
    else:
        # "von Last, First" or "von Last, Jr, First"; the Jr part is dropped like other suffixes.
        family_words = _words(parts[0])
        given_words = _words(" ".join(parts[2:] if len(parts) > 2 else parts[1:]))
    family = latex_to_text(" ".join(family_words))
    given = latex_to_text(" ".join(given_words)) or None
    if not family:
        return Author(family=given) if given else None
    return Author(family=family, given=given)


def _split_first_von_last(words: list[str]) -> tuple[list[str], list[str]]:
    """Split ``First von Last`` words into given names and family name (von part included)."""
    while len(words) > 1 and _SUFFIX_RE.match(words[-1]):
        words = words[:-1]
    if len(words) <= 1:
        return [], words
    cases = [_starts_lowercase(word) for word in words]
    # A name typed entirely in lower case has no von part to find; read it as "first last".
    if True not in cases or False not in cases:
        return words[:-1], words[-1:]
    for index, lowercase in enumerate(cases[:-1]):
        if lowercase:
            return words[:index], words[index:]
    return words[:-1], words[-1:]


def _starts_lowercase(word: str) -> bool | None:
    """Whether a word starts with a lower-case letter, as BibTeX decides it.

    The first letter outside braces counts. A brace group starting with a command, such as
    ``{\\'E}``, is a special character and counts as its letter; any other brace group makes
    the word caseless (``None``), which is how ``{van} Gogh`` avoids being read as a von part.
    """
    for index, char in enumerate(word):
        if char == "{":
            if not word.startswith("{\\", index):
                return None
            close = matching_brace(word, index)
            return _first_letter_is_lower(word[index : close + 1] if close >= 0 else word[index:])
        if char == "\\":
            return _first_letter_is_lower(word[index:])
        if char.isalpha():
            return char.islower()
    return None


def _first_letter_is_lower(fragment: str) -> bool | None:
    for char in latex_to_text(fragment):
        if char.isalpha():
            return char.islower()
    return None
