"""Turning the LaTeX inside BibTeX values into plain Unicode text.

BibTeX values are LaTeX fragments: ``{\\"o}`` is ö, ``\\&`` is &, ``$\\alpha$`` is α, and braces
only protect capitalisation. :func:`latex_to_text` renders a value as a reader would see it in the
printed bibliography, which is the form the matcher compares with scholarly records.
"""

from __future__ import annotations

import functools
import logging
import re
import unicodedata
from typing import Any

from pylatexenc import latex2text, latexwalker
from pylatexenc.macrospec import MacroSpec

from citevet.text import collapse_ws

logger = logging.getLogger(__name__)

# pylatexenc logs a warning for each macro it cannot render (a \frac without its arguments) and a
# message for each parse error it tolerates. Malformed LaTeX is normal in .bib files and handled
# here, so only pylatexenc's errors are let through.
logging.getLogger("pylatexenc").setLevel(logging.ERROR)

# A value without any of these renders as itself, so it skips pylatexenc (about 0.2 ms a call).
# Bare %, & and # are absent on purpose: the slow path escapes them, so both paths keep them as is.
_NEEDS_LATEX_RE = re.compile(r"[\\{}$~]|--|``|''|[?!]`")

# Link targets are verbatim in LaTeX (url.sty), and pylatexenc would read their % as a comment and
# their ~ as a space. They are swapped for placeholders before rendering and put back afterwards.
_PLACEHOLDER_OPEN = "\ue000"
_PLACEHOLDER_CLOSE = "\ue001"
_PLACEHOLDER_RE = re.compile(f"{_PLACEHOLDER_OPEN}(\\d+){_PLACEHOLDER_CLOSE}")
_LINK_MACRO_RE = re.compile(r"\\(?P<name>url|nolinkurl|path|doi|href)\s*(?=\{)")
_BARE_URL_RE = re.compile(r"(?:https?|ftp)://[^\s{}\\\ue000\ue001]+|\bwww\.[^\s{}\\\ue000\ue001]+")
_URL_ESCAPE_RE = re.compile(r"\\([_%&#$~])")

_BARE_SPECIAL_RE = re.compile(r"(?<!\\)([%&#])")
_BARE_DOLLAR_RE = re.compile(r"(?<!\\)\$")

# Soft hyphens (from \-) and zero-width characters would split words for the matcher.
_FORMAT_CHARS_RE = re.compile("[\u00ad\u200b-\u200f\u2060\ufeff]")
# A combining accent with nothing to sit on, left behind by input such as a lone \".
_DETACHED_MARKS_RE = re.compile(r"(^|\s)[\u0300-\u036f]+")

# Text-style macros the walker knows to take an argument but pylatexenc renders as nothing.
_KEEP_ARGUMENT = (
    "texttt",
    "textsf",
    "textup",
    "textmd",
    "textnormal",
    "mbox",
    "makebox",
    "hbox",
    "fbox",
    "NoCaseChange",
    "nocase",
)
# Sort-only helpers common in .bib files, e.g. ``{\noopsort{1999}}2000``: the argument never prints.
_DROP_ARGUMENT = ("noopsort", "noop", "SortNoop", "sortnoop")
_SYMBOLS = {
    "LaTeX": "LaTeX",
    "LaTeXe": "LaTeX2e",
    "TeX": "TeX",
    "BibTeX": "BibTeX",
    "textbar": "|",
    "slash": "/",
    "space": " ",
    "textunderscore": "_",
    "pounds": "£",
    "textsterling": "£",
    "euro": "€",
    "texteuro": "€",
    "copyright": "©",
    "S": "§",
    "P": "¶",
}


@functools.lru_cache(maxsize=16384)
def latex_to_text(value: str) -> str:
    """Render a BibTeX value as plain text: ``M{\\"u}ller \\& $\\alpha$`` → ``Müller & α``.

    Accents become composed Unicode, math is rendered as text (``$O(n \\log n)$`` → ``O(n log n)``),
    braces and formatting commands disappear, and whitespace is collapsed. A bare ``%`` or ``&``
    is kept as text, because BibTeX itself treats it that way. Never raises: if pylatexenc fails,
    commands and braces are stripped instead. Plain text comes back unchanged apart from
    whitespace and Unicode normalisation (NFC), so the function is idempotent on plain text.
    """
    # Normalise first: removing a soft hyphen from "-\xad-", or composing U+1FEF into a backtick,
    # can produce LaTeX syntax ("--", "?`") that the check below must see.
    value = unicodedata.normalize("NFC", _FORMAT_CHARS_RE.sub("", value))
    if not _NEEDS_LATEX_RE.search(value):
        return _finish(value)
    protected, links = _protect_links(value)
    prepared = _escape_bare_specials(protected)
    try:
        rendered = _render(prepared)
    except Exception:  # pylatexenc has no error hierarchy of its own; any failure falls back
        logger.debug(
            "pylatexenc could not render %r; stripping markup instead", value, exc_info=True
        )
        rendered = _strip_latex(prepared)
    else:
        # A macro missing its arguments (``\frac{a}``) leaves pylatexenc's "%s" template behind.
        if "%s" in rendered and "%s" not in prepared:
            rendered = _strip_latex(prepared)
    return _finish(_restore_links(rendered, links))


def matching_brace(text: str, start: int) -> int:
    """Index of the ``}`` that closes the ``{`` at ``text[start]``, or -1 if it is never closed.

    Braces escaped with a backslash (``\\{``) do not count, as in BibTeX.
    """
    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return -1


def _finish(text: str) -> str:
    # Format characters go first: a soft hyphen between a letter and its accent blocks NFC
    # composition, and removing it afterwards would leave a string that is no longer NFC.
    text = _FORMAT_CHARS_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = _DETACHED_MARKS_RE.sub(r"\1", text)
    return collapse_ws(text)


def _protect_links(text: str) -> tuple[str, list[str]]:
    """Replace link targets with placeholders; ``\\href{url}{label}`` keeps only its label."""
    if _PLACEHOLDER_OPEN in text or _PLACEHOLDER_CLOSE in text:
        return text, []
    links: list[str] = []

    def stash(url: str) -> str:
        links.append(url)
        return f"{_PLACEHOLDER_OPEN}{len(links) - 1}{_PLACEHOLDER_CLOSE}"

    parts: list[str] = []
    position = 0
    for match in _LINK_MACRO_RE.finditer(text):
        if match.start() < position:
            continue
        target_open = match.end()
        target_close = matching_brace(text, target_open)
        if target_close < 0:
            break
        parts.append(text[position : match.start()])
        target = _URL_ESCAPE_RE.sub(r"\1", text[target_open + 1 : target_close])
        position = target_close + 1
        if match.group("name") == "href":
            label_open = len(text) - len(text[position:].lstrip())
            label_close = (
                matching_brace(text, label_open) if text[label_open : label_open + 1] == "{" else -1
            )
            if label_close > 0:
                label = text[label_open + 1 : label_close]
                parts.append(f"{{{label}}}" if label.strip() else stash(target))
                position = label_close + 1
                continue
        parts.append(stash(target))
    parts.append(text[position:])
    joined = "".join(parts)
    return _BARE_URL_RE.sub(lambda found: stash(found.group(0)), joined), links


def _restore_links(text: str, links: list[str]) -> str:
    if not links:
        return text
    return _PLACEHOLDER_RE.sub(lambda found: links[int(found.group(1))], text)


def _escape_bare_specials(text: str) -> str:
    """Escape characters that are text in BibTeX but syntax in LaTeX.

    ``%`` would start a comment and drop the rest of the line, ``&`` would become table spacing.
    An odd number of unescaped ``$`` cannot all be math delimiters, so they are read as text.
    """
    text = _BARE_SPECIAL_RE.sub(r"\\\1", text)
    if len(_BARE_DOLLAR_RE.findall(text)) % 2:
        text = _BARE_DOLLAR_RE.sub(r"\\$", text)
    return text


def _render(text: str) -> str:
    converter, walker_context = _converter()
    walker = latexwalker.LatexWalker(text, latex_context=walker_context, tolerant_parsing=True)
    nodes = walker.get_latex_nodes()[0]
    rendered: str = converter.nodelist_to_text(nodes)
    return rendered


@functools.cache
def _converter() -> tuple[Any, Any]:
    """A pylatexenc converter and parsing context that know the macros found in .bib files."""
    walker_context = latexwalker.get_default_latex_context_db()
    walker_context.add_context_category(
        "citevet-bibtex",
        prepend=True,
        macros=[
            *(MacroSpec(name, "{") for name in (*_KEEP_ARGUMENT, *_DROP_ARGUMENT)),
            MacroSpec("href", "{{"),
        ],
    )
    text_context = latex2text.get_default_latex_context_db()
    text_context.add_context_category(
        "citevet-bibtex",
        prepend=True,
        macros=[
            *(latex2text.MacroTextSpec(name, discard=False) for name in _KEEP_ARGUMENT),
            *(latex2text.MacroTextSpec(name, simplify_repl="") for name in _DROP_ARGUMENT),
            *(
                latex2text.MacroTextSpec(name, simplify_repl=text)
                for name, text in _SYMBOLS.items()
            ),
            # Links normally never get here (see _protect_links), except when malformed, such as
            # an unclosed \url{. pylatexenc's own specs then print "<%s>" or raise IndexError.
            *(
                latex2text.MacroTextSpec(name, simplify_repl=_last_argument_text)
                for name in ("url", "nolinkurl", "path", "href")
            ),
        ],
    )
    converter = latex2text.LatexNodes2Text(latex_context=text_context, math_mode="text")
    return converter, walker_context


def _last_argument_text(node: Any, l2tobj: Any) -> str:
    """The text of a macro's last non-empty argument: the label of an ``\\href``."""
    arguments = node.nodeargd.argnlist if node.nodeargd and node.nodeargd.argnlist else []
    texts = [l2tobj.nodelist_to_text([argument]) for argument in arguments if argument is not None]
    filled = [text for text in texts if text.strip()]
    return str(filled[-1]) if filled else ""


def _strip_latex(text: str) -> str:
    """Last-resort rendering: keep escaped characters, drop every command, brace and ``$``."""
    text = text.replace("\\{", "\ue002").replace("\\}", "\ue003")
    text = re.sub(r"\\([&%$#_~^])", r"\1", text)
    text = re.sub(r"\\[A-Za-z@]+\*?|\\.?", "", text)
    text = re.sub(r"[{}$]", "", text)
    return text.replace("\ue002", "{").replace("\ue003", "}")
