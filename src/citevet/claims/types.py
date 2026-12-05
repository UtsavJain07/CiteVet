"""The citations found in a document: each citing sentence and the references it points to.

:func:`citevet.claims.tex.citations_from_tex` reads them from LaTeX sources, where a citation
names BibTeX keys. :func:`citevet.claims.markers.citations_from_pages` reads them from the text
of a PDF, where a printed marker such as ``[3]`` or ``(Smith, 2020)`` is matched to the entries
of its reference list. :meth:`DocumentCitations.by_reference` then gives the citations of each
reference.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from citevet.models import Location, Reference

__all__ = ["Citation", "DocumentCitations", "PdfCitations", "Span", "TexCitations"]


@dataclass(frozen=True, slots=True)
class Span:
    """A piece of a text and where it sits: ``text == source[start:end]``."""

    start: int
    end: int
    text: str


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Citation(_Model):
    """One place where a document cites one or more references."""

    sentence: str
    """The sentence that holds the citation, as plain text. Citations are written in it as
    ``[key1, key2]`` for LaTeX sources and as printed for PDFs."""
    keys: list[str] = Field(default_factory=list)
    """The cited BibTeX keys in the order written (``\\citep{a,b}`` gives ``["a", "b"]``).
    LaTeX sources only."""
    ref_indexes: list[int] = Field(default_factory=list)
    """0-based :attr:`~citevet.models.Reference.index` of each cited reference. PDFs only."""
    marker: str
    """The citation as written in the source: ``\\citep[p.~3]{a,b}``, ``[3–5]``,
    ``(Smith, 2020)`` or ``Vaswani et al. (2017)``."""
    marker_span: tuple[int, int] | None = None
    """Where the citation sits in :attr:`sentence` (start and end offsets), which tells it
    apart from other citations in the same sentence."""
    location: Location
    """The file and 1-based line of the citation command (LaTeX), or the file and 1-based
    page (PDFs)."""


class DocumentCitations(_Model):
    """The citations found in one document, in document order."""

    citations: list[Citation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    """Problems met while reading, written for the person who runs the check."""

    def by_reference(self, references: Sequence[Reference]) -> dict[str, list[Citation]]:
        """The citations of each reference, keyed by :attr:`~citevet.models.Reference.id`.

        A key is looked up among the references' BibTeX keys, exactly and then ignoring case;
        when a key is repeated, the first entry wins, as BibTeX does. An index is looked up
        among the references' :attr:`~citevet.models.Reference.index`. A citation of several
        references is listed under each of them, once; references that are never cited are
        left out.
        """
        lookup = _Lookup(references)
        found: dict[str, list[Citation]] = {}
        for citation in self.citations:
            ids: dict[str, None] = {}
            for key in citation.keys:
                ref = lookup.by_key(key)
                if ref is not None:
                    ids[ref.id] = None
            for index in citation.ref_indexes:
                ref = lookup.by_index(index)
                if ref is not None:
                    ids[ref.id] = None
            for ref_id in ids:
                found.setdefault(ref_id, []).append(citation)
        return found

    def unresolved_keys(self, references: Sequence[Reference]) -> list[str]:
        """Cited keys that match no reference's BibTeX key, in order of first citation."""
        lookup = _Lookup(references)
        missing: dict[str, None] = {}
        for citation in self.citations:
            for key in citation.keys:
                if lookup.by_key(key) is None:
                    missing[key] = None
        return list(missing)


class TexCitations(DocumentCitations):
    """The citations of a LaTeX document and the files it was read from."""

    main_file: str
    """The file name of the main ``.tex`` file."""
    files: list[str] = Field(default_factory=list)
    """Every ``.tex`` file read, the main one first, relative to the main file's folder."""
    bib_files: list[Path] = Field(default_factory=list)
    """The ``.bib`` files named by ``\\bibliography{}`` or ``\\addbibresource{}`` that exist,
    as absolute paths, in the order named."""
    missing_bib_files: list[str] = Field(default_factory=list)
    """Bibliography files named in the source that could not be found or were refused."""
    left_out: int = 0
    """Citation commands left out because they sit in table rows, pseudo-code or math, where
    they support no sentence."""
    bibitems: list[Reference] = Field(default_factory=list)
    """The ``\\bibitem`` entries of a bibliography written into the source (or of the ``.bbl``
    file named after the main file, when the source holds none), as printed references:
    ``key`` and ``id`` are the ``\\bibitem`` key, ``raw`` the entry as plain text, ready for
    the rules parser like a reference read from a PDF. Documents that ship without their
    ``.bib`` file can be checked from these."""


class PdfCitations(DocumentCitations):
    """The citations of a PDF, read from its body text before the reference list."""

    style: Literal["numeric", "author_year"] | None = None
    """How the body cites: by number or label (``[3]``, ``[Vas17]``) or by author and year
    (``(Smith, 2020)``); ``None`` when no citation was found."""
    markers: int = 0
    """Citations seen in the body, counting each name-year pair or number separately."""
    ambiguous: int = 0
    """Citations dropped because they fit more than one reference."""
    unmatched: int = 0
    """Citations dropped because they fit no reference."""


class _Lookup:
    """References found by BibTeX key (exact, then case-insensitive) or by index."""

    def __init__(self, references: Sequence[Reference]) -> None:
        self._exact: dict[str, Reference] = {}
        self._folded: dict[str, Reference] = {}
        self._indexes: dict[int, Reference] = {}
        for ref in references:
            if ref.key:
                self._exact.setdefault(ref.key, ref)
                self._folded.setdefault(ref.key.casefold(), ref)
            self._indexes.setdefault(ref.index, ref)

    def by_key(self, key: str) -> Reference | None:
        return self._exact.get(key) or self._folded.get(key.casefold())

    def by_index(self, index: int) -> Reference | None:
        return self._indexes.get(index)
