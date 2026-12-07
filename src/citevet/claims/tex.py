r"""Citing sentences from LaTeX sources.

:func:`citations_from_tex` reads a main ``.tex`` file and the files it pulls in with ``\input``,
``\include``, ``\subfile`` and ``\import``. Those must be TeX files (``.tex``, ``.bbl``...) in the
main file's folder, outside hidden folders such as ``.git``, and the total read is capped.
Comments are removed (an escaped ``\%`` stays), and the body of the document becomes plain text:

- citation commands become ``[key1, key2]`` (with their notes: ``[see key, p. 3]``);
- math becomes ``[math]``, except short inline expressions such as ``$92.3\%$`` or ``$k=5$``,
  which are kept as text because citing sentences often state numbers;
- cross-references (``\ref``, ``\cref``, ``\eqref``...) become ``[ref]`` and labels disappear;
- formatting commands keep their text, and simple macros defined in the source are expanded;
- figures, tables and algorithms are left out, apart from their captions; footnotes become
  paragraphs of their own, so they do not split the sentence they are attached to.

The text is split into sentences, and each citation comes back with its sentence, its keys and
the file and line of the command. The bibliography files named by ``\bibliography`` or
``\addbibresource`` are located, and a bibliography written into the source (or a ``.bbl``
file named after the main file) is read as printed references.
"""

from __future__ import annotations

import bisect
import logging
import os
import re
import unicodedata
from array import array
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from citevet.claims.sentences import excerpt, split_sentences
from citevet.claims.types import Citation, TexCitations
from citevet.errors import InputError
from citevet.extract.latex import latex_to_text
from citevet.extract.split import RawEntry, make_reference
from citevet.models import Location, Reference
from citevet.text import collapse_ws

__all__ = ["DEFAULT_MAX_BYTES", "MATH", "REF", "citations_from_tex"]

logger = logging.getLogger(__name__)

DEFAULT_MAX_BYTES = 10_000_000
"""Most bytes read over all the files of one document."""
MAX_FILES = 500
"""Most files read for one document."""
MAX_INCLUDE_DEPTH = 16
MATH = "[math]"
"""What math is written as in the sentences."""
REF = "[ref]"
"""What a cross-reference to a figure, table, section or equation is written as."""

_TEX_SUFFIXES = frozenset({".tex", ".ltx", ".latex", ".bbl", ".pgf", ".tikz"})
"""What an included file may be: TeX sources, a bibliography written out by BibTeX, and the
figures that LaTeX reads as code."""
_MAX_NESTING = 64
"""Environments nested deeper than this are left out, which keeps hostile input from
exhausting the stack."""
_MAX_MACRO_DEPTH = 8
_MAX_EXPANDED_CHARS = 1_000_000
_MAX_ARGUMENT_CHARS = 20_000
_MAX_KEYS_CHARS = 5_000
_MAX_OPTION_CHARS = 2_000
_MAX_VERB_CHARS = 2_000
"""The longest ``\\verb`` text read; a longer one is read as ordinary text."""
_SIMPLE_MATH_CHARS = 40

# --- Commands -------------------------------------------------------------------------------------

_CITE_COMMANDS = frozenset(
    {
        # LaTeX and natbib
        "cite",
        "citep",
        "citet",
        "citealp",
        "citealt",
        "citeauthor",
        "citefullauthor",
        "citeyear",
        "citeyearpar",
        "citenum",
        "Cite",
        "Citep",
        "Citet",
        "Citealp",
        "Citealt",
        "Citeauthor",
        "Citefullauthor",
        # biblatex
        "parencite",
        "Parencite",
        "footcite",
        "Footcite",
        "footcitetext",
        "textcite",
        "Textcite",
        "smartcite",
        "Smartcite",
        "autocite",
        "Autocite",
        "supercite",
        "citetitle",
        "citedate",
        "citeurl",
        "fullcite",
        "footfullcite",
        # REVTeX, apacite, harvard and chicago
        "onlinecite",
        "citeA",
        "citeNP",
        "citeyearNP",
        "fullciteA",
        "fullciteNP",
        "shortcite",
        "shortciteA",
        "shortciteNP",
        "citeasnoun",
        "possessivecite",
        "citeN",
        "shortciteN",
    }
)
# biblatex commands that take several key lists: \cites[pre][post]{a}[pre][post]{b}.
_MULTI_CITE_COMMANDS = frozenset(
    {
        "cites",
        "Cites",
        "parencites",
        "Parencites",
        "footcites",
        "footcitetexts",
        "smartcites",
        "Smartcites",
        "textcites",
        "Textcites",
        "supercites",
        "autocites",
        "Autocites",
    }
)
_AUTHOR_COMMANDS = frozenset({"citeauthor", "Citeauthor", "citefullauthor", "Citefullauthor"})
_YEAR_COMMANDS = frozenset({"citeyear", "citeyearpar", "citeyearNP"})
_REF_COMMANDS: dict[str, str] = dict.fromkeys(
    (
        "ref",
        "eqref",
        "pageref",
        "autoref",
        "Autoref",
        "autopageref",
        "cref",
        "Cref",
        "cpageref",
        "Cpageref",
        "labelcref",
        "namecref",
        "nameref",
        "Nameref",
        "vref",
        "Vref",
        "vpageref",
        "subref",
        "fref",
        "Fref",
    ),
    "m",
) | {"crefrange": "mm", "Crefrange": "mm", "cpagerefrange": "mm", "Cpagerefrange": "mm"}
_HEADINGS = frozenset(
    {
        "part",
        "chapter",
        "section",
        "subsection",
        "subsubsection",
        "paragraph",
        "subparagraph",
        "addsec",
        "addchap",
        "minisec",
    }
)
_CAPTIONS = frozenset({"caption", "subcaption", "captionof", "subcaptionbox", "sidecaption"})
_FOOTNOTES = frozenset({"footnote", "footnotetext", "endnote", "marginpar", "tablefootnote"})
# Commands left out together with their arguments, as argument specifications: "o" an
# optional [argument], "m" a mandatory {argument} (or a single token).
_DROP: dict[str, str] = {
    "label": "m",
    "index": "m",
    "glossary": "m",
    "nocite": "m",
    "bibliographystyle": "m",
    "bibliography": "m",
    "nobibliography": "m",
    "addbibresource": "om",
    "printbibliography": "o",
    "includegraphics": "om",
    "vspace": "m",
    "hspace": "m",
    "addvspace": "m",
    "setlength": "mm",
    "addtolength": "mm",
    "setcounter": "mm",
    "addtocounter": "mm",
    "stepcounter": "m",
    "refstepcounter": "m",
    "fontsize": "mm",
    "color": "om",
    "pagestyle": "m",
    "thispagestyle": "m",
    "pagenumbering": "m",
    "hypersetup": "m",
    "graphicspath": "m",
    "captionsetup": "om",
    "setlist": "om",
    "lstset": "m",
    "todo": "om",
    "thanks": "m",
    "footnotemark": "o",
    "phantom": "m",
    "hphantom": "m",
    "vphantom": "m",
    "rule": "omm",
    "pagebreak": "o",
    "nopagebreak": "o",
    "title": "om",
    "author": "om",
    "date": "m",
    "affiliation": "om",
    "address": "om",
    "email": "om",
    "institute": "m",
    "keywords": "m",
    "orcid": "m",
    "usepackage": "om",
    "RequirePackage": "om",
    "documentclass": "om",
    "input": "m",
    "include": "m",
    "subfile": "m",
    "import": "mm",
    "subimport": "mm",
    "includeonly": "m",
    "addcontentsline": "mmm",
    "markboth": "mm",
    "markright": "m",
    "setcitestyle": "m",
    "xspace": "",
    "selectlanguage": "m",
    # Formatting in .bbl files.
    "BibitemOpen": "",
    "BibitemShut": "m",
    "bibAnnoteFile": "m",
    "bibAnnote": "mm",
    "urlprefix": "",
    "doibase": "",
    "EOS": "",
    "@gobble": "m",
    "@gobbletwo": "mm",
}
# Commands whose first arguments are left out and whose last argument is read as text.
_DROP_FIRST: dict[str, str] = {
    "textcolor": "om",
    "colorbox": "om",
    "fcolorbox": "omm",
    "href": "om",
    "hyperref": "o",
    "hypertarget": "m",
    "hyperlink": "m",
    "raisebox": "moo",
    "scalebox": "mo",
    "resizebox": "mm",
    "rotatebox": "om",
    "foreignlanguage": "om",
    "multicolumn": "mm",
    "multirow": "omom",
    "bibinfo": "m",
    "bibfield": "m",
    "Eprint": "m",
    "@secondoftwo": "m",
}
_DEFINITIONS: dict[str, str] = {
    "newcommand": "moom",
    "renewcommand": "moom",
    "providecommand": "moom",
    "DeclareRobustCommand": "moom",
    "newenvironment": "moomm",
    "renewenvironment": "moomm",
    "newtheorem": "momo",
    "DeclareMathOperator": "mm",
    "newif": "m",
    "definecolor": "ommm",
    "newlength": "m",
    "newcounter": "mo",
    "crefname": "mmm",
    "Crefname": "mmm",
    "newacronym": "ommm",
    "newglossaryentry": "mm",
}
_VERBATIM_ARGUMENT = frozenset({"url", "nolinkurl", "path"})
_ACCENT_SYMBOLS = {
    "'": "\u0301",
    "`": "\u0300",
    "^": "\u0302",
    '"': "\u0308",
    "~": "\u0303",
    "=": "\u0304",
    ".": "\u0307",
}
_ACCENT_WORDS = {
    "u": "\u0306",
    "v": "\u030c",
    "H": "\u030b",
    "c": "\u0327",
    "k": "\u0328",
    "r": "\u030a",
    "d": "\u0323",
    "b": "\u0331",
    "t": "",
}
_LETTERS = {
    "i": "ı",
    "j": "ȷ",
    "l": "ł",
    "L": "Ł",
    "o": "ø",
    "O": "Ø",
    "ss": "ß",
    "aa": "å",
    "AA": "Å",
    "ae": "æ",
    "AE": "Æ",
    "oe": "œ",
    "OE": "Œ",
    "dh": "ð",
    "DH": "Ð",
    "th": "þ",
    "TH": "Þ",
}
_SYMBOLS = {
    "ldots": "…",
    "dots": "…",
    "textellipsis": "…",
    "LaTeX": "LaTeX",
    "LaTeXe": "LaTeX2e",
    "TeX": "TeX",
    "BibTeX": "BibTeX",
    "textbackslash": "\\",
    "textasciitilde": "~",
    "textasciicircum": "^",
    "textunderscore": "_",
    "textbar": "|",
    "textendash": "–",
    "textemdash": "—",
    "textquoteleft": "‘",
    "textquoteright": "’",
    "textquotedblleft": "“",
    "textquotedblright": "”",
    "S": "§",
    "P": "¶",
    "copyright": "©",
    "textregistered": "®",
    "texttrademark": "™",
    "textdegree": "°",
    "pounds": "£",
    "textsterling": "£",
    "euro": "€",
    "texteuro": "€",
    "dag": "†",
    "ddag": "‡",
    "textbullet": "•",
    "bysame": "———",
    "slash": "/",
    "space": " ",
    "quad": " ",
    "qquad": " ",
    "enspace": " ",
    "thinspace": " ",
    "nobreakspace": " ",
    "hfill": " ",
    "newblock": " ",
    "newline": " ",
    "linebreak": " ",
}
# Abbreviation macros that conference templates define in their class files.
_ABBREVIATION_MACROS = {
    "eg": "e.g.",
    "Eg": "E.g.",
    "ie": "i.e.",
    "Ie": "I.e.",
    "cf": "cf.",
    "Cf": "Cf.",
    "etal": "et al.",
    "etc": "etc.",
    "vs": "vs.",
    "wrt": "w.r.t.",
    "dof": "d.o.f.",
    "aka": "a.k.a.",
    "iid": "i.i.d.",
}
# Macros handled here that a definition in the source never replaces.
_PROTECTED = frozenset(
    {
        *_CITE_COMMANDS,
        *_MULTI_CITE_COMMANDS,
        *_REF_COMMANDS,
        *_HEADINGS,
        *_CAPTIONS,
        *_FOOTNOTES,
        "begin",
        "end",
        "item",
        "par",
        "label",
        "input",
        "include",
        "subfile",
        "import",
        "subimport",
        "bibliography",
        "addbibresource",
        "bibitem",
    }
)
# Commands read here, which \providecommand (unlike \newcommand) leaves as they are.
_KNOWN = frozenset(
    {
        *_PROTECTED,
        *_DROP,
        *_DROP_FIRST,
        *_DEFINITIONS,
        *_SYMBOLS,
        *_LETTERS,
        *_ACCENT_WORDS,
        *_ABBREVIATION_MACROS,
        *_VERBATIM_ARGUMENT,
    }
)
# Inline math kept as text: short, and made of these commands and plain characters only.
_SIMPLE_MATH_MACROS = frozenset(
    {
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "varepsilon",
        "zeta",
        "eta",
        "theta",
        "vartheta",
        "iota",
        "kappa",
        "lambda",
        "mu",
        "nu",
        "xi",
        "pi",
        "rho",
        "sigma",
        "tau",
        "upsilon",
        "phi",
        "varphi",
        "chi",
        "psi",
        "omega",
        "Gamma",
        "Delta",
        "Theta",
        "Lambda",
        "Xi",
        "Pi",
        "Sigma",
        "Upsilon",
        "Phi",
        "Psi",
        "Omega",
        "ell",
        "sim",
        "approx",
        "simeq",
        "times",
        "cdot",
        "pm",
        "mp",
        "le",
        "leq",
        "ge",
        "geq",
        "ll",
        "gg",
        "neq",
        "ne",
        "infty",
        "to",
        "rightarrow",
        "leftarrow",
        "prime",
        "circ",
        "degree",
        "log",
        "ln",
        "exp",
        "min",
        "max",
        "ldots",
        "cdots",
        "dots",
        "mathrm",
        "text",
        "textrm",
        "textit",
        "textbf",
        "operatorname",
        "rm",
    }
)
_SIMPLE_MATH_RE = re.compile(r"[\w\s.,:;+\-*/=<>()|!'%^{}~\\]+")
_MATH_MACRO_RE = re.compile(r"\\([A-Za-z]+)")

_THEOREMS = frozenset(
    {
        "theorem",
        "lemma",
        "proposition",
        "corollary",
        "definition",
        "remark",
        "example",
        "assumption",
        "claim",
        "conjecture",
        "proof",
        "hypothesis",
        "fact",
        "observation",
        "problem",
        "question",
        "exercise",
        "axiom",
        "principle",
        "notation",
        "condition",
        "property",
    }
)
# Environments whose content is left out, apart from the captions in it: tables read row by
# row and pseudo-code. Figures and ordinary tables are read like any other block, as their
# tabulars, pictures and graphics are left out on their own, which keeps their captions and
# notes.
_CAPTIONS_ONLY = frozenset({"longtable", "longtable*", "algorithm", "algorithm*", "algorithm2e"})
# Environments left out entirely.
_HIDDEN = frozenset(
    {
        "tabular",
        "tabular*",
        "tabularx",
        "tabulary",
        "tabu",
        "array",
        "algorithmic",
        "tikzpicture",
        "pgfpicture",
        "picture",
        "tikzcd",
        "forest",
        "thebibliography",
        "titlepage",
    }
)
# Environments whose content is not LaTeX: they end at the first \end{name}.
_VERBATIM = frozenset(
    {
        "verbatim",
        "verbatim*",
        "Verbatim",
        "BVerbatim",
        "spverbatim",
        "lstlisting",
        "minted",
        "comment",
        "filecontents",
        "filecontents*",
        "CCSXML",
    }
)
_MATH_ENVIRONMENTS = frozenset(
    {
        "equation",
        "equation*",
        "align",
        "align*",
        "alignat",
        "alignat*",
        "flalign",
        "flalign*",
        "gather",
        "gather*",
        "multline",
        "multline*",
        "eqnarray",
        "eqnarray*",
        "displaymath",
        "math",
        "dmath",
        "dmath*",
        "dgroup",
        "dgroup*",
        "IEEEeqnarray",
        "IEEEeqnarray*",
        "empheq",
    }
)
_ENVIRONMENT_ARGUMENTS = {
    "minipage": "ooom",
    "multicols": "mo",
    "multicols*": "mo",
    "list": "mm",
    "otherlanguage": "m",
    "otherlanguage*": "m",
    "spacing": "m",
    "adjustbox": "m",
    "wrapfigure": "omom",
    "wraptable": "omom",
    "subfigure": "om",
    "subtable": "om",
    "SCfigure": "oo",
    "SCtable": "oo",
}

# --- Patterns -------------------------------------------------------------------------------------

_COMMAND_RE = re.compile(r"\\(?:([A-Za-z@]+)(\*?)|(.))", re.DOTALL)
_CITE_COMMAND_RE = re.compile(
    r"\\(?:"
    + "|".join(sorted(_CITE_COMMANDS | _MULTI_CITE_COMMANDS, key=len, reverse=True))
    + r")(?![A-Za-z@])"
)
_SPECIAL_RE = re.compile(r"[\\{}$~\n&]|--|``|''")
_BRACES_RE = re.compile(r"\\.|[{}]", re.DOTALL)
# The next brace or ``]`` that is not escaped (``\{``). The text before it, escapes included, is
# passed over inside the regex, and the possessive repeats keep a match that fails linear.
_GROUP_TOKEN_RE = re.compile(r"(?:[^\\{}\]]++|\\.)*+([{}\]])", re.DOTALL)
_DOLLARS_RE = re.compile(r"\\.|\$|\n[^\S\n]*\n", re.DOTALL)
_SPACES_RE = re.compile(r"\s+")
_ENVIRONMENT_NAME_RE = re.compile(r"[^\S\n]*\{([^{}\n]*)\}")
_ENVIRONMENT_COMMAND_RE = re.compile(r"\\(begin|end)\s*\{([^{}\n]*)\}")
_CONDITIONAL_RE = re.compile(r"\\(if[a-zA-Z@]*|fi)(?![a-zA-Z@])")
_CAPTION_RE = re.compile(
    r"\\(caption|subcaption|captionof|subcaptionbox|sidecaption)(?![A-Za-z@])\*?"
)
_BEGIN_DOCUMENT_RE = re.compile(r"\\begin\s*\{document\}")
_END_DOCUMENT_RE = re.compile(r"\\end\s*\{document\}")
_ENDINPUT_RE = re.compile(r"\\endinput(?![A-Za-z@])")
_INCLUDE_RE = re.compile(
    r"\\(input|include|subfile|import|subimport|inputfrom|subinputfrom|includefrom|subincludefrom)"
    r"(?![A-Za-z@])\*?"
)
_BARE_INPUT_RE = re.compile(r"[^\S\n]+([^\s{}%\\]+)")
_BIBLIOGRAPHY_RE = re.compile(
    r"\\(bibliography|nobibliography|addbibresource|addglobalbib|addsectionbib)(?![A-Za-z@])\*?"
)
_BIBITEM_RE = re.compile(r"\\bibitem(?![A-Za-z@])")
_THEBIBLIOGRAPHY_RE = re.compile(r"\\begin\s*\{thebibliography\}")
_DEFINITION_RE = re.compile(
    r"\\(?:((?:re)?newcommand|providecommand|DeclareRobustCommand)\*?|([gex]?def))(?![A-Za-z@])"
)
_UNSAFE_BODY_RE = re.compile(
    r"\\(?:if[a-zA-Z@]*|fi|else|expandafter|csname|futurelet|afterassignment|[gex]?def|let|"
    r"(?:re)?newcommand|@ifnextchar|@ifstar|begin|end|begingroup|endgroup)(?![a-zA-Z@])"
)
_PARAMETER_RE = re.compile(r"#(#|[1-9])")
_ALIAS_RE = re.compile(r"\\([A-Za-z@]+)")
_LINK_DEBRIS_RE = re.compile(r"\\[A-Za-z@]+|[{}\s]")
_DOI_BASE = "https://doi.org/"
# What may follow the last punctuation mark of display math: spacing, labels, tags, braces.
_MATH_TAIL_RE = re.compile(
    r"(?:\s|~|\\[,;:!> ]|\\\\|\\(?:quad|qquad|nonumber|notag|hfill)(?![A-Za-z])"
    r"|\\(?:label|tag\*?)\s*\{[^{}]*\}|[{}])*\Z"
)
_COMMENT_RE = re.compile(
    r"(\\(?:url|href|path|nolinkurl)\s*\{[^{}\n]*\})|((?<!\\)(?:\\\\)*)%[^\n]*"
)
_LINE_BREAKS_RE = re.compile(r"\r\n?")
_NEWLINE_RE = re.compile(r"\n")


# --- Reading the files ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Source:
    """The text of a document with its included files in place, and where each piece came from."""

    text: str
    starts: list[int]
    """Offset in :attr:`text` at which each piece starts."""
    origins: list[tuple[str, int]]
    """The file each piece came from and the 1-based line it starts on."""
    breaks: array[int]
    """Offset of each line break in :attr:`text`. Lines are counted by bisection: counted along
    the text, each citation of a long file took time in proportion to its offset."""

    def locate(self, offset: int) -> tuple[str, int]:
        """The file and 1-based line of ``text[offset]``."""
        index = max(0, bisect.bisect_right(self.starts, offset) - 1)
        if not self.origins:
            return "", 1
        file, line = self.origins[index]
        before = bisect.bisect_left(self.breaks, offset)
        return file, line + before - bisect.bisect_left(self.breaks, self.starts[index])


class _Reader:
    """Reads a main file, replacing each include command with the text of the file it names."""

    def __init__(self, root: Path, max_bytes: int, stem: str) -> None:
        self.root = root
        self.stem = stem
        """The main file's name without its extension, which ``\\jobname`` stands for."""
        self.max_bytes = max_bytes
        self.remaining = max_bytes
        self.files: list[str] = []
        self.warnings: list[str] = []
        self._parts: list[str] = []
        self._starts: list[int] = []
        self._origins: list[tuple[str, int]] = []
        self._length = 0
        self._stack: list[Path] = []

    def source(self) -> _Source:
        text = "".join(self._parts)
        breaks = array("q", (match.start() for match in _NEWLINE_RE.finditer(text)))
        return _Source(text, self._starts, self._origins, breaks)

    def read_main(self, path: Path, display: str) -> None:
        resolved = path.resolve()
        try:
            size = resolved.stat().st_size
            if size > self.remaining:
                raise InputError(f"{display} is larger than {self.max_bytes / 1_000_000:g} MB.")
            data = resolved.read_bytes()
        except OSError as exc:
            raise InputError(f"Cannot read {display}: {exc.strerror or exc}") from exc
        self.remaining -= len(data)
        self._add(resolved, data, display, depth=0, body_only=False)

    def read_extra(self, name: str) -> bool:
        """Read one more file of the folder (a ``.bbl`` file) after the document, under the
        rules for included files; False if there is none, or it is refused (with a warning) or
        past the budget."""
        path, problem = self._check(self.root / name)
        if path is None:
            if problem:
                self.warnings.append(f"Skipped {name}: {problem}.")
            return False
        display = path.relative_to(self.root).as_posix()
        data = self._load(path, display, display)
        if data is None:
            return False
        self._add(path, data, display, depth=0, body_only=False)
        return True

    def _add(self, path: Path, data: bytes, display: str, *, depth: int, body_only: bool) -> None:
        text = _strip_comments(_decode(data, display, self.warnings))
        line = 1
        if body_only:
            body = _document_body(text)
            if body is not None:
                line += text.count("\n", 0, body[0])
                text = text[body[0] : body[1]]
        stop = _ENDINPUT_RE.search(text)
        if stop is not None:
            text = text[: stop.start()]
        self.files.append(display)
        self._stack.append(path)
        # The text before ``position`` is placed; include commands are sought from ``search``.
        position = search = 0
        while (match := _INCLUDE_RE.search(text, search)) is not None:
            names, after = _include_arguments(match.group(1), text, match.end())
            if names is not None:
                names = tuple(name.replace("\\jobname", self.stem) for name in names)
            if names is None or any("#" in name or "\\" in name for name in names):
                # Not a file name: a macro parameter (``\input{figs/#1}``) or a command.
                search = match.end()
                continue
            self._emit(text, position, match.start(), display, line)
            line += text.count("\n", position, after)
            self._include(match.group(1), names, path, display, depth)
            position = search = after
        self._emit(text, position, len(text), display, line)
        self._stack.pop()

    def _emit(self, text: str, start: int, end: int, display: str, line: int) -> None:
        if start >= end:
            return
        self._starts.append(self._length)
        self._origins.append((display, line))
        self._parts.append(text[start:end])
        self._length += end - start

    def _include(
        self, command: str, names: tuple[str, ...], current: Path, where: str, depth: int
    ) -> None:
        name = str(PurePosixPath(*[part for part in names if part])) if len(names) > 1 else names[0]
        written = f"\\{command}{{{name}}}"
        if depth >= MAX_INCLUDE_DEPTH:
            self.warnings.append(f"Skipped {written} in {where}: files are nested too deeply.")
            return
        if len(self.files) >= MAX_FILES:
            self.warnings.append(f"Skipped {written} in {where}: more than {MAX_FILES} files.")
            return
        target, problem = self._resolve(name, current.parent)
        if target is None:
            self.warnings.append(f"Skipped {written} in {where}: {problem}.")
            return
        if target in self._stack:
            self.warnings.append(f"Skipped {written} in {where}: the file includes itself.")
            return
        display = target.relative_to(self.root).as_posix()
        data = self._load(target, display, where)
        if data is not None:
            self._add(target, data, display, depth=depth + 1, body_only=command == "subfile")

    def _load(self, path: Path, display: str, where: str) -> bytes | None:
        try:
            size = path.stat().st_size
            if size > self.remaining:
                self.warnings.append(
                    f"Skipped {display} (named in {where}): the sources are larger than "
                    f"{self.max_bytes / 1_000_000:g} MB."
                )
                return None
            data = path.read_bytes()
        except OSError as exc:
            self.warnings.append(f"Cannot read {display}: {exc.strerror or exc}.")
            return None
        self.remaining -= len(data)
        return data

    def _resolve(self, name: str, folder: Path) -> tuple[Path | None, str]:
        """The file an include command names: relative to the main file's folder (as LaTeX
        reads it), else to the including file's folder; never outside the main folder, never
        in a hidden folder or a hidden file (``.git/config``, ``.env``), and only a TeX file:
        what is read can end up in a report and, with the claim check, be sent to a model."""
        name = name.strip().strip('"')
        if not name:
            return None, "no file name"
        candidates = [name] if name.endswith(".tex") else [f"{name}.tex", name]
        problem = "file not found"
        for base in dict.fromkeys((self.root, folder)):
            for candidate in candidates:
                target, refused = self._check(base / candidate)
                if target is not None:
                    return target, ""
                problem = refused or problem
        return None, problem

    def _check(self, path: Path) -> tuple[Path | None, str]:
        """``path`` resolved, if it may be read; else None and why not ("" if there is no such
        file)."""
        target = _inside(self.root, path)
        if target is None:
            return None, "outside the document's folder" if _escapes(self.root, path) else ""
        if not target.is_file():
            return None, ""
        if _hidden(self.root, target):
            return None, "hidden files and folders are not read"
        if target.suffix.lower() not in _TEX_SUFFIXES:
            return None, "not a TeX file"
        return target, ""


def _document_body(text: str) -> tuple[int, int] | None:
    r"""Start and end of the document body: from the first ``\begin{document}`` outside any
    braces (not the one in a macro such as ``\def\bdoc{\begin{document}}``) to the last
    ``\end{document}``. None when the text has no ``\begin{document}``.

    The braces are counted in one pass, carried from each ``\begin{document}`` to the next, so
    a text of many of them is not read again for each."""
    depth = 0
    counted = 0
    for begin in _BEGIN_DOCUMENT_RE.finditer(text):
        for match in _BRACES_RE.finditer(text, counted, begin.start()):
            piece = match.group()
            if piece == "{":
                depth += 1
            elif piece == "}":
                depth = max(0, depth - 1)
        counted = begin.start()
        if depth == 0:
            ends = [match.start() for match in _END_DOCUMENT_RE.finditer(text, begin.end())]
            return begin.end(), ends[-1] if ends else len(text)
    return None


def _include_arguments(
    command: str, text: str, position: int
) -> tuple[tuple[str, ...] | None, int]:
    """The file name (or folder and file name) after an include command, and where it ends."""
    end = len(text)
    count = 2 if "import" in command or command.endswith("from") else 1
    names: list[str] = []
    for _ in range(count):
        start = _skip_space(text, position, end)
        if start < end and text[start] == "{":
            close = _group_end(text, start, end, _MAX_OPTION_CHARS)
            if close < 0:
                return None, position
            names.append(text[start + 1 : close])
            position = close + 1
        elif command == "input" and not names and (bare := _BARE_INPUT_RE.match(text, position)):
            return (bare.group(1),), bare.end()
        else:
            return None, position
    return tuple(names), position


def _inside(root: Path, path: Path) -> Path | None:
    """``path`` resolved, if it lies inside ``root``."""
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        return None
    return resolved if resolved.is_relative_to(root) else None


def _escapes(root: Path, path: Path) -> bool:
    try:
        return not path.resolve().is_relative_to(root)
    except (OSError, RuntimeError):
        return False


def _hidden(root: Path, path: Path) -> bool:
    """Whether ``path`` (resolved, inside ``root``) is a hidden file or lies in a hidden folder
    below ``root``."""
    return any(part.startswith(".") for part in path.relative_to(root).parts)


def _decode(data: bytes, display: str, warnings: list[str]) -> str:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        warnings.append(f"{display} is not UTF-8; it was read as Latin-1.")
        text = data.decode("latin-1")
    return _LINE_BREAKS_RE.sub("\n", text)


def _strip_comments(text: str) -> str:
    r"""``text`` without comments: from an unescaped ``%`` to the end of its line. ``\%`` stays,
    as does a ``%`` inside ``\url{}`` or ``\href{}``; line breaks are kept, so lines keep their
    numbers."""
    return _COMMENT_RE.sub(lambda match: match.group(1) or match.group(2) or "", text)


# --- Small parsing helpers ------------------------------------------------------------------------


def _skip_space(text: str, position: int, end: int) -> int:
    """Skip spaces and a single line break, but stop at a blank line, as TeX does between a
    command and its arguments."""
    breaks = 0
    while position < end and text[position].isspace():
        if text[position] == "\n":
            breaks += 1
            if breaks > 1:
                break
        position += 1
    return position


class _Groups:
    """The braces and ``]`` of a text, read in one pass, so that where a group or an optional
    argument closes is looked up instead of scanned for from each opening: scans that never
    closed ran to their limit at every opening, so a text of unclosed openings took their number
    times the limit.

    The tokens are read from the start of the text. A scan from an opening reads the same tokens
    after it, as an escape (``\\{``) is at most two characters long; when the opening is itself
    the end of an escape, only the opening differs, and the depth after the tokens before it
    still gives the one at which its group closes."""

    def __init__(self, text: str) -> None:
        code = "i" if len(text) < 2**31 else "q"
        # Token 0 stands for the start of the text, at depth 0.
        self._positions = array(code, [-1])
        depths = array(code, [0])
        brackets = bytearray(1)
        depth = 0
        position = 0
        while (match := _GROUP_TOKEN_RE.match(text, position)) is not None:
            piece = match.group(1)
            if piece == "{":
                depth += 1
            elif piece == "}":
                depth -= 1
            self._positions.append(match.start(1))
            depths.append(depth)
            brackets.append(piece == "]")
            position = match.end()
        # From the last token back: the nearest token on the right at each depth, and the
        # nearest ``]``. The depth moves one step at a time, so the first token after another
        # at a lower depth is a ``}`` one step lower.
        low = min(depths)
        nearest = array(code, [-1]) * (max(depths) - low + 2)
        nearest_bracket = array(code, nearest)
        self._bracket = array(code, [-1]) * len(depths)
        for index in range(len(depths) - 1, -1, -1):
            level = depths[index] - low + 1
            closing = nearest[level - 1]
            bracket = nearest_bracket[level]
            if bracket >= 0 and (closing < 0 or bracket < closing):
                self._bracket[index] = bracket
            # The depth is not read again, so its place holds the closing: a text of braces
            # only needs one array less.
            depths[index] = closing
            nearest[level] = index
            if brackets[index]:
                nearest_bracket[level] = index
        self._closing = depths
        """For each token, the first token after it at a lower depth: the ``}`` that closes the
        group it is in."""

    def group_end(self, start: int, end: int) -> int:
        """Index of the ``}`` closing the ``{`` at ``start``, if it is before ``end``; else -1."""
        closing = self._closing[bisect.bisect_right(self._positions, start) - 1]
        if closing < 0 or self._positions[closing] >= end:
            return -1
        return self._positions[closing]

    def bracket_end(self, start: int, end: int) -> int:
        """Index of the first ``]`` after ``start`` at the depth of ``start``, if it is before
        ``end`` and before the group around ``start`` closes; else -1."""
        bracket = self._bracket[bisect.bisect_right(self._positions, start) - 1]
        if bracket < 0 or self._positions[bracket] >= end:
            return -1
        return self._positions[bracket]


class _TextIndex:
    """What is looked up in one text instead of being scanned for each time: where its groups
    close, and where given strings occur."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._groups: _Groups | None = None
        self._places: dict[str, array[int]] = {}

    def groups(self) -> _Groups:
        if self._groups is None:
            self._groups = _Groups(self.text)
        return self._groups

    def find(self, needle: str, start: int, end: int) -> int:
        """``text.find(needle, start, end)``. An environment or math that is never closed would
        otherwise be sought to the end of the text again from each of its openings."""
        places = self._places.get(needle)
        if places is None:
            places = array("q")
            place = self.text.find(needle)
            while place >= 0:
                places.append(place)
                place = self.text.find(needle, place + 1)
            self._places[needle] = places
        found = bisect.bisect_left(places, start)
        if found == len(places) or places[found] + len(needle) > end:
            return -1
        return places[found]


class _Indexes:
    """The indexes of the texts read in one block of :func:`_indexing`, by text."""

    def __init__(self) -> None:
        # Each index keeps its text, so that the text's id cannot pass to another text.
        self._texts: dict[int, _TextIndex] = {}

    def of(self, text: str) -> _TextIndex:
        known = self._texts.get(id(text))
        if known is None:
            known = self._texts[id(text)] = _TextIndex(text)
        return known


_INDEXES: ContextVar[_Indexes | None] = ContextVar("citevet_tex_indexes", default=None)
"""The indexes of the reading in progress. They are found here rather than passed down to every
helper that reads an argument; each thread and task has its own."""


@contextmanager
def _indexing() -> Iterator[None]:
    """Keep the index of each text read in the block until the block ends."""
    token = _INDEXES.set(_Indexes())
    try:
        yield
    finally:
        _INDEXES.reset(token)


def _index(text: str) -> _TextIndex:
    """The index of ``text``: kept within :func:`_indexing`, else made for this lookup only."""
    indexes = _INDEXES.get()
    return _TextIndex(text) if indexes is None else indexes.of(text)


def _group_end(text: str, start: int, end: int, limit: int = _MAX_ARGUMENT_CHARS) -> int:
    """Index of the ``}`` closing the ``{`` at ``text[start]``, or -1 if it is not closed within
    ``limit`` characters (and before ``end``)."""
    return _index(text).groups().group_end(start, min(end, start + limit))


def _bracket_end(text: str, start: int, end: int) -> int:
    """Index of the ``]`` closing the optional argument that opens at ``text[start]``: the first
    one outside braces. -1 if there is none soon."""
    return _index(text).groups().bracket_end(start, min(end, start + _MAX_OPTION_CHARS))


def _argument(text: str, position: int, end: int) -> tuple[int, int, int] | None:
    """A mandatory argument: a braced group or a single token. Returns its content's start and
    end and the position after it, or None if there is none."""
    start = _skip_space(text, position, end)
    if start >= end:
        return None
    char = text[start]
    if char == "{":
        close = _group_end(text, start, end)
        return None if close < 0 else (start + 1, close, close + 1)
    if char == "\\":
        match = _COMMAND_RE.match(text, start, end)
        return None if match is None else (start, match.end(), match.end())
    if char in "}[]\n":
        return None
    return start, start + 1, start + 1


def _optional(text: str, position: int, end: int) -> tuple[int, int, int] | None:
    """An optional ``[argument]``: its content's start and end and the position after it."""
    start = _skip_space(text, position, end)
    if start >= end or text[start] != "[":
        return None
    close = _bracket_end(text, start, end)
    return None if close < 0 else (start + 1, close, close + 1)


def _skip_args(text: str, position: int, end: int, spec: str) -> int:
    """The position after the arguments described by ``spec`` ("o" optional, "m" mandatory)."""
    for kind in spec:
        found = _optional(text, position, end) if kind == "o" else _argument(text, position, end)
        if found is not None:
            position = found[2]
        elif kind == "m":
            break
    return position


@dataclass(frozen=True, slots=True)
class _Commands:
    r"""The ``\begin{name}`` and ``\end{name}`` commands of one environment name in a text."""

    starts: list[int]
    ends: list[int]
    depths: list[int]
    """The nesting depth after each command, counted from the start of the text."""
    reaching: dict[int, list[int]]
    """For each depth, the indexes of the commands after which it is reached, in order."""

    def closing(self, start: int, end: int) -> tuple[int, int] | None:
        """The ``\\end`` that closes an environment whose body starts at ``start``, if it lies
        before ``end``: the first command from ``start`` on after which the depth is one less
        than before ``start``. Depths move one step at a time, so that is an ``\\end``."""
        first = bisect.bisect_left(self.starts, start)
        target = (self.depths[first - 1] if first else 0) - 1
        indexes = self.reaching.get(target, [])
        found = bisect.bisect_left(indexes, first)
        if found == len(indexes) or self.ends[indexes[found]] > end:
            return None
        return self.starts[indexes[found]], self.ends[indexes[found]]


def _environment_commands(text: str) -> dict[str, _Commands]:
    """The environment commands of ``text`` by environment name, found in one pass."""
    found: dict[str, list[tuple[int, int, int]]] = {}
    for match in _ENVIRONMENT_COMMAND_RE.finditer(text):
        step = 1 if match.group(1) == "begin" else -1
        found.setdefault(match.group(2), []).append((match.start(), match.end(), step))
    commands: dict[str, _Commands] = {}
    for name, items in found.items():
        depth = 0
        depths: list[int] = []
        reaching: dict[int, list[int]] = {}
        for index, (_, _, step) in enumerate(items):
            depth += step
            depths.append(depth)
            reaching.setdefault(depth, []).append(index)
        commands[name] = _Commands(
            [item[0] for item in items], [item[1] for item in items], depths, reaching
        )
    return commands


class _Work:
    """What the converters reading one text share: the budget for expanding macros, and where
    environments close (indexed once per text, then looked up), so that neither is spent or
    built again for each bibliography entry or nested piece of text."""

    def __init__(self) -> None:
        self.expanded = 0
        self._texts: dict[int, tuple[str, dict[str, _Commands]]] = {}

    def environment_end(self, text: str, name: str, start: int, end: int) -> tuple[int, int] | None:
        """Start and end of the ``\\end{name}`` that closes an environment whose body starts
        at ``start``, counting nested environments of the same name; None when it does not
        close before ``end``."""
        known = self._texts.get(id(text))
        if known is None or known[0] is not text:
            # The text is kept with its index, so its id cannot pass to another text.
            known = (text, _environment_commands(text))
            self._texts[id(text)] = known
        commands = known[1].get(name)
        return None if commands is None else commands.closing(start, end)


def _keys(raw: str) -> list[str]:
    """The keys of a citation command's argument, without blanks, repeats or macro parameters."""
    keys: dict[str, None] = {}
    for part in raw.split(","):
        key = part.strip()
        if key and key != "*" and "#" not in key and not key.startswith("\\"):
            keys[key] = None
    return list(keys)


def _inline_math(content: str) -> str | None:
    """Short inline math as text (``92.3%``, ``k=5``, ``∼100``), or None when it is not simple
    enough to read as words."""
    stripped = content.strip()
    if not stripped or len(stripped) > _SIMPLE_MATH_CHARS:
        return None
    if not _SIMPLE_MATH_RE.fullmatch(stripped):
        return None
    if any(name not in _SIMPLE_MATH_MACROS for name in _MATH_MACRO_RE.findall(stripped)):
        return None
    rendered = latex_to_text(f"${stripped}$")
    return rendered if rendered and "\\" not in rendered else None


# --- Macros defined in the source -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Macro:
    arity: int
    default: str | None
    """The value of an optional first argument, for macros that have one."""
    body: str


def _collect_macros(text: str) -> dict[str, _Macro]:
    """Simple macros defined with ``\\newcommand`` (and its kin) or ``\\def`` anywhere in the
    text. Definitions that use TeX programming, define environments or redefine a command read
    here (citations, references, sections...) are left alone."""
    macros: dict[str, _Macro] = {}
    end = len(text)
    for match in _DEFINITION_RE.finditer(text):
        found = (
            _parse_newcommand(text, match.end(), end)
            if match.group(1)
            else _parse_def(text, match.end(), end)
        )
        if found is None:
            continue
        name, macro = found
        if name in _PROTECTED or _UNSAFE_BODY_RE.search(macro.body):
            continue
        if match.group(1) == "providecommand" and (name in macros or name in _KNOWN):
            continue  # \providecommand defines only what does not exist yet
        macros[name] = macro
    return macros


def _parse_newcommand(text: str, position: int, end: int) -> tuple[str, _Macro] | None:
    name_arg = _argument(text, position, end)
    if name_arg is None:
        return None
    name_match = _COMMAND_RE.fullmatch(text, name_arg[0], name_arg[1])
    if name_match is None or name_match.group(1) is None:
        return None
    arity = 0
    default: str | None = None
    position = name_arg[2]
    count = _optional(text, position, end)
    if count is not None:
        digits = text[count[0] : count[1]].strip()
        if not digits.isdigit():
            return None
        arity = int(digits)
        position = count[2]
        first = _optional(text, position, end)
        if first is not None:
            default = text[first[0] : first[1]]
            position = first[2]
    body = _argument(text, position, end)
    if body is None or text[body[0] - 1] != "{" or arity > 9:
        return None
    return name_match.group(1), _Macro(arity, default, text[body[0] : body[1]])


def _parse_def(text: str, position: int, end: int) -> tuple[str, _Macro] | None:
    name_match = _COMMAND_RE.match(text, _skip_space(text, position, end), end)
    if name_match is None or name_match.group(1) is None:
        return None
    brace = text.find("{", name_match.end(), min(end, name_match.end() + 40))
    if brace < 0:
        return None
    parameters = text[name_match.end() : brace]
    if parameters.strip() and not re.fullmatch(r"\s*(?:#[1-9]\s*)+", parameters):
        return None  # delimited parameters: not a simple macro
    close = _group_end(text, brace, end)
    if close < 0:
        return None
    arity = parameters.count("#")
    return name_match.group(1), _Macro(arity, None, text[brace + 1 : close])


def _substituted_length(body: str, arguments: list[str]) -> int:
    """The length of :func:`_substitute`'s result, worked out without building it."""
    length = len(body)
    for match in _PARAMETER_RE.finditer(body):
        piece = match.group(1)
        if piece == "#":
            length -= 1
            continue
        index = int(piece) - 1
        length += (len(arguments[index]) if index < len(arguments) else 0) - 2
    return length


def _substitute(body: str, arguments: list[str]) -> str:
    def replace(match: re.Match[str]) -> str:
        piece = match.group(1)
        if piece == "#":
            return "#"
        index = int(piece) - 1
        return arguments[index] if index < len(arguments) else ""

    return _PARAMETER_RE.sub(replace, body)


# --- Writing plain text ---------------------------------------------------------------------------


class _Writer:
    """Plain text written piece by piece, with runs of whitespace collapsed as it goes and
    paragraphs separated by a blank line."""

    def __init__(self) -> None:
        self._chunks: list[str] = []
        self.length = 0
        self._last = "\n"

    def text(self) -> str:
        return "".join(self._chunks)

    def write(self, text: str) -> None:
        text = _SPACES_RE.sub(" ", text)
        if text.startswith(" ") and self._last in " \n":
            text = text[1:]
        if text:
            self._append(text)

    def space(self) -> None:
        if self._last not in " \n":
            self._append(" ")

    def word(self, text: str) -> tuple[int, int]:
        """Write ``text`` as a word of its own and return where it sits."""
        if self._last not in " \n([{“‘/":
            self._append(" ")
        start = self.length
        self._append(text)
        return start, self.length

    def paragraph(self) -> None:
        if self._last == "\n":
            return
        if self._last == " ":
            last = self._chunks[-1][:-1]
            self.length -= 1
            if last:
                self._chunks[-1] = last
            else:
                self._chunks.pop()
            self._last = self._chunks[-1][-1] if self._chunks else "\n"
            if self._last == "\n":
                return
        self._append("\n\n")

    def _append(self, text: str) -> None:
        self._chunks.append(text)
        self.length += len(text)
        self._last = text[-1]


# --- Converting LaTeX to plain text ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Cite:
    start: int
    """Offsets of the citation in the plain text."""
    end: int
    keys: list[str]
    marker: str
    source: int
    """Offset of the command in the document source (the macro call, for citations written by
    a macro)."""


class _Converter:
    """Turns LaTeX into plain text, noting where each citation lands in it."""

    def __init__(
        self,
        macros: Mapping[str, _Macro],
        *,
        record: bool = True,
        links: bool = False,
        work: _Work | None = None,
    ) -> None:
        self.out = _Writer()
        self.cites: list[_Cite] = []
        self._macros = macros
        self._record = record
        self._links = links
        """Whether ``\\href`` keeps its target after its text, as references need it for
        the DOI or arXiv link it often holds."""
        self._work = work if work is not None else _Work()
        self._footnotes: deque[tuple[str, int, int, int | None]] = deque()
        self._macro_depth = 0
        self._nesting = 0
        self.left_out = 0
        """Citations in tables, algorithms and math, which support no sentence."""

    def run(self, text: str, start: int, end: int) -> None:
        """Convert ``text[start:end]``, then the footnotes met on the way, each as a paragraph."""
        self.convert(text, start, end, None)
        while self._footnotes:
            note, note_start, note_end, origin = self._footnotes.popleft()
            self.out.paragraph()
            self.convert(note, note_start, note_end, origin)
        self.out.paragraph()

    def convert(self, text: str, start: int, end: int, origin: int | None) -> None:
        """Convert ``text[start:end]``. ``origin`` is None when ``text`` is the document source;
        for the body of a macro it is the offset of the macro call in the source."""
        position = start
        while position < end:
            match = _SPECIAL_RE.search(text, position, end)
            if match is None:
                self.out.write(text[position:end])
                return
            if match.start() > position:
                self.out.write(text[position : match.start()])
            position = self._special(text, match.start(), end, origin)

    def _special(self, text: str, at: int, end: int, origin: int | None) -> int:
        char = text[at]
        if char == "\\":
            return self._command(text, at, end, origin)
        if char == "$":
            return self._dollar_math(text, at, end)
        if char in "{}":
            return at + 1
        if char in "~&":
            self.out.space()
            return at + 1
        if char == "\n":
            return self._line_break(text, at, end)
        if text.startswith("---", at):
            self.out.write("—")
            return at + 3
        replacement = {"--": "–", "``": "“", "''": "”"}[text[at : at + 2]]
        self.out.write(replacement)
        return at + 2

    def _line_break(self, text: str, at: int, end: int) -> int:
        following = at + 1
        while following < end and text[following] in " \t\f\v":
            following += 1
        if following < end and text[following] == "\n":
            self.out.paragraph()
            while following < end and text[following].isspace():
                following += 1
            return following
        self.out.space()
        return at + 1

    def _command(self, text: str, at: int, end: int, origin: int | None) -> int:
        match = _COMMAND_RE.match(text, at, end)
        if match is None:
            return at + 1
        name = match.group(1)
        if name is None:
            return self._symbol(match.group(3), text, match.end(), end)
        return self._word(name, text, at, match.end(), end, origin)

    def _symbol(self, symbol: str, text: str, position: int, end: int) -> int:
        if symbol == "\\":
            if position < end and text[position] == "*":
                position += 1
            optional = _optional(text, position, end)
            self.out.space()
            return optional[2] if optional is not None else position
        if symbol in _ACCENT_SYMBOLS:
            return self._accent(_ACCENT_SYMBOLS[symbol], text, position, end)
        if symbol in "%&$#_{}":
            self.out.write(symbol)
        elif symbol.isspace() or symbol in ",;:>":
            self.out.space()
        elif symbol == "(":
            return self._delimited_math(text, position, end, "\\)", inline=True)
        elif symbol == "[":
            return self._delimited_math(text, position, end, "\\]", inline=False)
        return position

    def _word(
        self,
        name: str,
        text: str,
        at: int,
        position: int,
        end: int,
        origin: int | None,
        hops: int = 0,
    ) -> int:
        if name == "begin":
            return self._environment(text, position, end, origin)
        if name == "end":
            return _skip_args(text, position, end, "m")
        if name in _CITE_COMMANDS or name in _MULTI_CITE_COMMANDS:
            return self._citation(name, text, at, position, end, origin)
        macro = self._macros.get(name)
        if macro is not None:
            alias = _ALIAS_RE.fullmatch(macro.body.strip()) if macro.arity == 0 else None
            if alias is None:
                return self._expand(macro, text, at, position, end, origin)
            if hops >= _MAX_MACRO_DEPTH:
                return position
            # A macro that stands for another command takes that command's arguments.
            return self._word(alias.group(1), text, at, position, end, origin, hops + 1)
        if name in _REF_COMMANDS:
            self.out.word(REF)
            return _skip_args(text, position, end, _REF_COMMANDS[name])
        if name in _HEADINGS or name in _CAPTIONS:
            return self._heading(name, text, position, end, origin)
        if name in _FOOTNOTES:
            return self._footnote(text, position, end, origin)
        if name == "item":
            return self._item(text, position, end, origin)
        if name == "subfloat":
            return self._subfloat(text, position, end, origin)
        if name == "par":
            self.out.paragraph()
            return position
        if name in _ACCENT_WORDS:
            return self._accent(_ACCENT_WORDS[name], text, position, end)
        if name in _LETTERS:
            self.out.write(_LETTERS[name])
            return position
        if name in _SYMBOLS:
            self.out.write(_SYMBOLS[name])
            return position
        if name in _ABBREVIATION_MACROS:
            value = _ABBREVIATION_MACROS[name]
            if text.startswith(".", position):
                value = value[:-1]
            self.out.write(value)
            return position
        if name in _DROP:
            return _skip_args(text, position, end, _DROP[name])
        if name == "href" and self._links:
            return self._href(text, position, end, origin)
        if name in _DROP_FIRST:
            position = _skip_args(text, position, end, _DROP_FIRST[name])
            following = _skip_space(text, position, end)
            return following if text.startswith("{", following) else position
        if name in _DEFINITIONS:
            return _skip_args(text, position, end, _DEFINITIONS[name])
        return self._other(name, text, position, end, origin)

    def _other(self, name: str, text: str, position: int, end: int, origin: int | None) -> int:
        """Commands with a syntax of their own; any other command is dropped and its arguments
        are read as text."""
        if name in _VERBATIM_ARGUMENT:
            found = _argument(text, position, end)
            if found is None:
                return position
            self.out.write(text[found[0] : found[1]].strip())
            return found[2]
        if name == "verb":
            return self._verb(text, position, end)
        if name == "ensuremath":
            found = _argument(text, position, end)
            if found is None:
                return position
            self._math_token(text[found[0] : found[1]])
            return found[2]
        if name in ("texorpdfstring", "@firstoftwo"):
            found = _argument(text, position, end)
            if found is None:
                return position
            self.convert(text, found[0], found[1], origin)
            return _skip_args(text, found[2], end, "m")
        if name == "iffalse":
            return _skip_false_branch(text, position, end)
        if name in ("def", "gdef", "edef", "xdef"):
            return _skip_def(text, position, end)
        if name == "let":
            return _skip_let(text, position, end)
        if len(name) > 3 and name.endswith("ref"):
            # Reference macros from class files: \figref, \secref, \tabref...
            self.out.word(REF)
            return _skip_args(text, position, end, "m")
        return position

    # --- Citations --------------------------------------------------------------------------

    def _citation(
        self, name: str, text: str, at: int, position: int, end: int, origin: int | None
    ) -> int:
        multi = name in _MULTI_CITE_COMMANDS
        if multi:
            position = _skip_parenthesised(text, position, end, 2)
        group = self._cite_group(text, position, end)
        if group is None:
            return position
        rendered, keys, position = group
        parts = [rendered]
        while multi:
            following = _skip_space(text, position, end)
            if following >= end or text[following] not in "[{":
                break
            group = self._cite_group(text, following, end)
            if group is None:
                break
            parts.append(group[0])
            keys = keys + group[1]
            position = group[2]
        if name in _AUTHOR_COMMANDS:
            position = self._year_after_author(text, position, end, keys)
        keys = list(dict.fromkeys(keys))
        if not keys:
            return position
        start, stop = self.out.word(f"[{'; '.join(parts)}]")
        if self._record:
            marker = collapse_ws(text[at:position])
            source = origin if origin is not None else at
            self.cites.append(_Cite(start, stop, keys, marker, source))
        return position

    def _cite_group(self, text: str, position: int, end: int) -> tuple[str, list[str], int] | None:
        """The notes and keys of one ``[pre][post]{keys}`` group: the group as it is written in
        the plain text, its keys and the position after it."""
        notes: list[str] = []
        while len(notes) < 2 and (found := _optional(text, position, end)) is not None:
            notes.append(self._plain(text, found[0], found[1]))
            position = found[2]
        start = _skip_space(text, position, end)
        if start >= end or text[start] != "{":
            return None
        close = _group_end(text, start, end, _MAX_KEYS_CHARS)
        if close < 0:
            return None
        keys = _keys(text[start + 1 : close])
        pre, post = (notes[0], notes[1]) if len(notes) == 2 else ("", notes[0] if notes else "")
        rendered = ", ".join(keys)
        if pre:
            rendered = f"{pre} {rendered}"
        if post:
            rendered = f"{rendered}, {post}"
        return rendered, keys, close + 1

    def _year_after_author(self, text: str, position: int, end: int, keys: list[str]) -> int:
        r"""The position after a ``\citeyear`` of the same keys that follows ``\citeauthor``
        (``\citeauthor{x}~(\citeyear{x})``), so that the pair counts as one citation; else
        ``position``."""
        following = position
        while following < end and text[following] in " ~\t\n":
            following += 1
        opening = text[following] if following < end and text[following] in "([" else ""
        if opening:
            following += 1
        match = _COMMAND_RE.match(text, following, end)
        if match is None or match.group(1) not in _YEAR_COMMANDS:
            return position
        group = self._cite_group(text, match.end(), end)
        if group is None or set(group[1]) != set(keys):
            return position
        after = group[2]
        if opening:
            close = _skip_space(text, after, end)
            if close >= end or text[close] != {"(": ")", "[": "]"}[opening]:
                return position
            after = close + 1
        return after

    def _plain(self, text: str, start: int, end: int) -> str:
        """``text[start:end]`` as plain text on one line, its citations written but not
        recorded."""
        converter = _Converter(self._macros, record=False, work=self._work)
        converter._macro_depth = self._macro_depth
        converter.convert(text, start, end, None)
        return collapse_ws(converter.out.text())

    # --- Structure --------------------------------------------------------------------------

    def _heading(self, name: str, text: str, position: int, end: int, origin: int | None) -> int:
        """A heading or a caption: a paragraph of its own."""
        if name == "captionof":
            position = _skip_args(text, position, end, "m")
        if name != "subcaptionbox":
            optional = _optional(text, position, end)
            position = optional[2] if optional is not None else position
        found = _argument(text, position, end)
        if found is None:
            return position
        self.out.paragraph()
        self.convert(text, found[0], found[1], origin)
        self.out.paragraph()
        return found[2]

    def _href(self, text: str, position: int, end: int, origin: int | None) -> int:
        position = _skip_args(text, position, end, "o")
        target = _argument(text, position, end)
        if target is None:
            return position
        position = target[2]
        label = _argument(text, position, end)
        if label is not None:
            self.convert(text, label[0], label[1], origin)
            position = label[2]
        link = _LINK_DEBRIS_RE.sub("", text[target[0] : target[1]].replace("\\doibase", _DOI_BASE))
        if link:
            self.out.write(f" {link}")
        return position

    def _subfloat(self, text: str, position: int, end: int, origin: int | None) -> int:
        r"""``\subfloat[caption]{content}``: the caption as a paragraph; the content is read
        on as text (its graphics and tabulars are left out on their own)."""
        caption = _optional(text, position, end)
        if caption is None:
            return position
        self.out.paragraph()
        self.convert(text, caption[0], caption[1], origin)
        self.out.paragraph()
        return caption[2]

    def _footnote(self, text: str, position: int, end: int, origin: int | None) -> int:
        optional = _optional(text, position, end)
        position = optional[2] if optional is not None else position
        found = _argument(text, position, end)
        if found is None:
            return position
        self._footnotes.append((text, found[0], found[1], origin))
        return found[2]

    def _item(self, text: str, position: int, end: int, origin: int | None) -> int:
        self.out.paragraph()
        label = _optional(text, position, end)
        if label is None:
            return position
        self.convert(text, label[0], label[1], origin)
        self.out.space()
        return label[2]

    def _environment(self, text: str, position: int, end: int, origin: int | None) -> int:
        match = _ENVIRONMENT_NAME_RE.match(text, position, end)
        if match is None:
            return position
        name = match.group(1).strip()
        body = match.end()
        if name in _VERBATIM:
            close = _index(text).find(f"\\end{{{name}}}", body, end)
            return body if close < 0 else close + len(name) + 6
        found = self._work.environment_end(text, name, body, end)
        if found is None:
            return body  # never closed: its content is read as ordinary text
        close_start, close_end = found
        if name in _MATH_ENVIRONMENTS:
            self._display_math(text[body:close_start], text, close_end, end)
            self._leave_out(text, body, close_start)
            return close_end
        if name in _CAPTIONS_ONLY:
            before = len(self.cites)
            self._captions(text, body, close_start, origin)
            self._leave_out(text, body, close_start, len(self.cites) - before)
            return close_end
        if name in _HIDDEN or self._nesting >= _MAX_NESTING:
            if name != "thebibliography":
                self._leave_out(text, body, close_start)
            return close_end
        self.out.paragraph()
        if name.rstrip("*") in _THEOREMS:
            title = _optional(text, body, close_start)
            if title is not None:
                self.convert(text, title[0], title[1], origin)
                self.out.paragraph()
                body = title[2]
        else:
            body = _skip_args(text, body, close_start, _ENVIRONMENT_ARGUMENTS.get(name, "o"))
        self._nesting += 1
        try:
            self.convert(text, body, close_start, origin)
        finally:
            self._nesting -= 1
        self.out.paragraph()
        return close_end

    def _leave_out(self, text: str, start: int, end: int, kept: int = 0) -> None:
        """Count the citations in ``text[start:end]``, which is left out, but for ``kept`` of
        them."""
        if self._record:
            self.left_out += max(0, len(_CITE_COMMAND_RE.findall(text, start, end)) - kept)

    def _captions(self, text: str, start: int, end: int, origin: int | None) -> None:
        """The captions of a long table or an algorithm, each as a paragraph."""
        position = start
        while (match := _CAPTION_RE.search(text, position, end)) is not None:
            position = self._heading(match.group(1), text, match.end(), end, origin)

    # --- Macros, accents, math and verbatim --------------------------------------------------

    def _expand(
        self, macro: _Macro, text: str, at: int, position: int, end: int, origin: int | None
    ) -> int:
        arguments: list[str] = []
        if macro.default is not None:
            optional = _optional(text, position, end)
            if optional is None:
                arguments.append(macro.default)
            else:
                arguments.append(text[optional[0] : optional[1]])
                position = optional[2]
        while len(arguments) < macro.arity:
            found = _argument(text, position, end)
            if found is None:
                break
            arguments.append(text[found[0] : found[1]])
            position = found[2]
        work = self._work
        if self._macro_depth >= _MAX_MACRO_DEPTH or work.expanded > _MAX_EXPANDED_CHARS:
            return position
        # Charged before the text is built, for its length or the definition's, whichever is
        # longer: one call of a macro that repeats a long argument thousands of times must not
        # build that text, and a long definition costs time even when little comes out of it.
        cost = max(_substituted_length(macro.body, arguments), len(macro.body))
        if work.expanded + cost > _MAX_EXPANDED_CHARS:
            work.expanded = _MAX_EXPANDED_CHARS + 1  # spent: later calls are left out too
            return position
        work.expanded += cost
        body = _substitute(macro.body, arguments)
        self._macro_depth += 1
        try:
            self.convert(body, 0, len(body), origin if origin is not None else at)
        finally:
            self._macro_depth -= 1
        return position

    def _accent(self, mark: str, text: str, position: int, end: int) -> int:
        start = _skip_space(text, position, end)
        if start >= end:
            return start
        char = text[start]
        if char == "{":
            close = _group_end(text, start, end, 40)
            if close < 0:
                return start + 1
            inner = text[start + 1 : close].strip()
            base = {"\\i": "i", "\\j": "j"}.get(inner, inner)
            if base.startswith("\\"):
                base = _LETTERS.get(base[1:], "")
            position = close + 1
        elif char == "\\":
            match = _COMMAND_RE.match(text, start, end)
            word = match.group(1) if match is not None else None
            if match is None or word is None or word not in _LETTERS:
                return start
            base = {"i": "i", "j": "j"}.get(word, _LETTERS[word])
            position = match.end()
        else:
            base = char
            position = start + 1
        self.out.write(unicodedata.normalize("NFC", base + mark) if len(base) == 1 else base)
        return position

    def _dollar_math(self, text: str, at: int, end: int) -> int:
        display = text.startswith("$$", at)
        start = at + (2 if display else 1)
        close = _math_close(text, start, end, display=display)
        if close < 0:
            self.out.write("$")
            return at + 1
        if display:
            self._display_math(text[start:close], text, close + 2, end)
            return close + 2
        self._math_token(text[start:close])
        return close + 1

    def _delimited_math(
        self, text: str, position: int, end: int, closer: str, *, inline: bool
    ) -> int:
        close = _index(text).find(closer, position, end)
        if close < 0:
            return position
        if inline:
            self._math_token(text[position:close])
        else:
            self._display_math(text[position:close], text, close + len(closer), end)
        return close + len(closer)

    def _display_math(self, content: str, text: str, after: int, end: int) -> None:
        """Display math as ``[math]``, followed by the punctuation it ends with. With none, a
        capital letter after it starts a new sentence, so the equation ends the one before."""
        self.out.word(MATH)
        content = content[-200:]
        tail = _MATH_TAIL_RE.search(content)
        stripped = content[: tail.start()] if tail is not None else content
        if stripped and stripped[-1] in ".,;:":
            self.out.write(stripped[-1])
        elif _next_is_capital(text, after, end):
            self.out.write(".")

    def _math_token(self, content: str) -> None:
        simple = _inline_math(content)
        if simple is None:
            self.out.word(MATH)
        else:
            self.out.write(simple)

    def _verb(self, text: str, position: int, end: int) -> int:
        if position < end and text[position] == "*":
            position += 1
        if position >= end:
            return position
        delimiter = text[position]
        # LaTeX ends \verb at the end of its line; searching to the end of a long line from
        # every \verb on it would take quadratic time.
        limit = min(end, position + 2 + _MAX_VERB_CHARS)
        close = text.find(delimiter, position + 1, limit)
        newline = text.find("\n", position + 1, limit)
        if close < 0 or (0 <= newline < close):
            return position + 1
        self.out.write(text[position + 1 : close])
        return close + 1


def _next_is_capital(text: str, position: int, end: int) -> bool:
    """Whether the text at ``position`` opens with a capital letter, after spaces and
    ``\\noindent``."""
    while True:
        while position < end and text[position].isspace():
            position += 1
        if text.startswith("\\noindent", position) or text.startswith("\\indent", position):
            position = text.index("indent", position) + len("indent")
            continue
        return position < end and text[position].isupper()


def _math_close(text: str, start: int, end: int, *, display: bool) -> int:
    """Index of the ``$`` (``$$`` for display math) that closes math opened before ``start``, or
    -1 if a blank line comes first."""
    for match in _DOLLARS_RE.finditer(text, start, end):
        piece = match.group()
        if piece.startswith("\n"):
            return -1
        if piece == "$" and (not display or text.startswith("$$", match.start())):
            return match.start()
    return -1


def _skip_parenthesised(text: str, position: int, end: int, count: int) -> int:
    """Skip up to ``count`` ``(arguments)``: the notes of biblatex's multi-citation commands."""
    for _ in range(count):
        start = _skip_space(text, position, end)
        if start >= end or text[start] != "(":
            break
        close = text.find(")", start, min(end, start + _MAX_OPTION_CHARS))
        if close < 0:
            break
        position = close + 1
    return position


def _skip_false_branch(text: str, position: int, end: int) -> int:
    r"""The position after the ``\fi`` that ends an ``\iffalse`` block, counting nested
    conditionals; ``position`` if it never ends."""
    depth = 1
    for match in _CONDITIONAL_RE.finditer(text, position, end):
        word = match.group(1)
        if word == "fi":
            depth -= 1
            if depth == 0:
                return match.end()
        elif word not in ("iff", "ifthenelse"):
            depth += 1
    return position


def _skip_def(text: str, position: int, end: int) -> int:
    r"""The position after a ``\def\name<parameters>{body}`` definition."""
    match = _COMMAND_RE.match(text, _skip_space(text, position, end), end)
    if match is None:
        return position
    brace = text.find("{", match.end(), min(end, match.end() + 40))
    if brace < 0:
        return match.end()
    close = _group_end(text, brace, end)
    return match.end() if close < 0 else close + 1


def _skip_let(text: str, position: int, end: int) -> int:
    r"""The position after ``\let\a\b`` or ``\let\a=\b``."""
    first = _argument(text, position, end)
    if first is None:
        return position
    position = _skip_space(text, first[2], end)
    if position < end and text[position] == "=":
        position += 1
    second = _argument(text, position, end)
    return first[2] if second is None else second[2]


# --- Bibliography ---------------------------------------------------------------------------------


def _bibliography_files(text: str, root: Path, main_stem: str) -> tuple[list[Path], list[str]]:
    r"""The ``.bib`` files named by ``\bibliography`` and biblatex's ``\addbibresource``: those
    found in the main file's folder, and the names of the others (missing, outside the folder,
    or remote)."""
    found: dict[Path, None] = {}
    missing: dict[str, None] = {}
    end = len(text)
    position = 0
    while (match := _BIBLIOGRAPHY_RE.search(text, position)) is not None:
        command = match.group(1)
        position = match.end()
        options = _optional(text, position, end)
        if options is not None:
            position = options[2]
        argument = _argument(text, position, end)
        if argument is None or text[argument[0] - 1] != "{":
            continue
        position = argument[2]
        names = text[argument[0] : argument[1]]
        remote = options is not None and "remote" in text[options[0] : options[1]]
        listed = names.split(",") if command in ("bibliography", "nobibliography") else [names]
        for raw in listed:
            name = raw.strip().replace("\\jobname", main_stem)
            if not name:
                continue
            target = None if remote or "://" in name else _bib_path(root, name, command)
            if target is not None:
                found[target] = None
            elif command in ("bibliography", "nobibliography") and not name.endswith(".bib"):
                missing[f"{name}.bib"] = None
            else:
                missing[name] = None
    return list(found), list(missing)


def _bib_path(root: Path, name: str, command: str) -> Path | None:
    if name.endswith(".bib"):
        candidates = [name]
    elif command in ("bibliography", "nobibliography"):
        candidates = [f"{name}.bib"]
    else:
        candidates = [name, f"{name}.bib"]
    for candidate in candidates:
        target = _inside(root, root / candidate)
        if (
            target is not None
            and target.is_file()
            and target.suffix.lower() == ".bib"
            and not _hidden(root, target)
        ):
            return target
    return None


def _bibitems(
    source: _Source, start: int, end: int, macros: Mapping[str, _Macro]
) -> list[Reference]:
    r"""The ``\bibitem`` entries of the ``thebibliography`` environments in
    ``source.text[start:end]``, as printed references."""
    text = source.text
    work = _Work()
    items: list[tuple[str, str, str, int, int]] = []
    position = start
    while (match := _THEBIBLIOGRAPHY_RE.search(text, position, end)) is not None:
        body = match.end()
        found = work.environment_end(text, "thebibliography", body, end)
        close = found[0] if found is not None else end
        items += _read_bibitems(source, _skip_args(text, body, close, "m"), close, macros, work)
        position = found[1] if found is not None else end
    references: list[Reference] = []
    repeats: dict[str, int] = {}
    for key, raw, file, line, end_line in items:
        entry = RawEntry(raw, None, None, line, end_line)
        ref = make_reference(entry, len(references), file=file)
        repeats[key] = repeats.get(key, 0) + 1
        ref_id = key if repeats[key] == 1 else f"{key}#{repeats[key]}"
        references.append(ref.model_copy(update={"id": ref_id, "key": key}))
    return references


def _read_bibitems(
    source: _Source, start: int, end: int, macros: Mapping[str, _Macro], work: _Work
) -> list[tuple[str, str, str, int, int]]:
    text = source.text
    matches = list(_BIBITEM_RE.finditer(text, start, end))
    items: list[tuple[str, str, str, int, int]] = []
    for index, match in enumerate(matches):
        position = _skip_args(text, match.end(), end, "o")
        key_argument = _argument(text, position, end)
        if key_argument is None:
            continue
        key = text[key_argument[0] : key_argument[1]].strip()
        stop = matches[index + 1].start() if index + 1 < len(matches) else end
        converter = _Converter(macros, record=False, links=True, work=work)
        converter.convert(text, key_argument[2], stop, None)
        raw = collapse_ws(converter.out.text())
        if not key or not any(char.isalpha() for char in raw):
            continue
        file, line = source.locate(match.start())
        _, end_line = source.locate(max(match.start(), stop - 1))
        items.append((key, raw, file, line, end_line))
    return items


# --- The document ---------------------------------------------------------------------------------


def citations_from_tex(
    path: str | os.PathLike[str], *, max_bytes: int = DEFAULT_MAX_BYTES
) -> TexCitations:
    r"""The citations in the LaTeX document whose main file is ``path``, with their sentences.

    Files included with ``\input``, ``\include``, ``\subfile`` and ``\import`` are read in
    place when they lie in the main file's folder; others are skipped with a warning, as is
    any file past ``max_bytes`` in total. Only the document body is read for citations (all of
    the main file when it has no ``\begin{document}``). Raises
    :class:`~citevet.errors.InputError` when the main file cannot be read or is larger than
    ``max_bytes``.
    """
    main = Path(path)
    root = main.absolute().parent.resolve()
    reader = _Reader(root, max_bytes, main.stem)
    # Indexes are kept per block, so those of the files read are let go once they are joined.
    with _indexing():
        reader.read_main(main, main.name)
    source = reader.source()
    text = source.text
    with _indexing():
        macros = _collect_macros(text)
        body_start, body_end = _document_body(text) or (0, len(text))
        converter = _Converter(macros)
        converter.run(text, body_start, body_end)
        citations = _citations(converter.out.text(), converter.cites, source)
        bib_files, missing = _bibliography_files(text, root, main.stem)
        bibitems = _bibitems(source, body_start, body_end, macros)
        warnings = list(reader.warnings)
        if not bibitems:
            bibitems = _bbl_entries(reader, root, main, macros, warnings)
    logger.debug(
        "%s: %d citation(s) in %d file(s); %d .bib file(s), %d bibitem(s)",
        main.name,
        len(citations),
        len(reader.files),
        len(bib_files),
        len(bibitems),
    )
    return TexCitations(
        main_file=main.name,
        files=list(dict.fromkeys(reader.files)),
        bib_files=bib_files,
        missing_bib_files=missing,
        bibitems=bibitems,
        citations=citations,
        left_out=converter.left_out,
        warnings=warnings,
    )


def _bbl_entries(
    reader: _Reader, root: Path, main: Path, macros: Mapping[str, _Macro], warnings: list[str]
) -> list[Reference]:
    """The entries of the ``.bbl`` file named after the main file, when there is one."""
    extra = _Reader(root, reader.remaining, main.stem)
    if not extra.read_extra(f"{main.stem}.bbl"):
        warnings += extra.warnings
        return []
    source = extra.source()
    return _bibitems(source, 0, len(source.text), macros)


def _citations(plain: str, cites: list[_Cite], source: _Source) -> list[Citation]:
    """A :class:`Citation` for each citation found, in the order of the source."""
    spans = split_sentences(plain)
    starts = [span.start for span in spans]
    found: list[tuple[int, Citation]] = []
    for cite in cites:
        index = bisect.bisect_right(starts, cite.start) - 1
        if index < 0 or cite.start >= spans[index].end:
            continue
        span = spans[index]
        marker = (cite.start - span.start, min(cite.end, span.end) - span.start)
        sentence, marker = excerpt(span.text, marker)
        file, line = source.locate(cite.source)
        citation = Citation(
            sentence=sentence,
            keys=cite.keys,
            marker=cite.marker,
            marker_span=marker,
            location=Location(file=file, line=line),
        )
        found.append((cite.source, citation))
    found.sort(key=lambda item: item[0])
    return [citation for _, citation in found]
