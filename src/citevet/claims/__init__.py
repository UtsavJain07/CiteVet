"""Checking that the papers a document cites say what the citing sentences claim.

The citing sentences come from :mod:`citevet.claims.tex` (LaTeX sources) and
:mod:`citevet.claims.markers` (PDFs), as the types in :mod:`citevet.claims.types`.
"""

from citevet.claims.types import Citation, DocumentCitations, PdfCitations, Span, TexCitations

__all__ = ["Citation", "DocumentCitations", "PdfCitations", "Span", "TexCitations"]
