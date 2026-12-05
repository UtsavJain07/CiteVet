"""Reading the title, authors, year and venue of references taken from text before the lookups.

A reference from a PDF or a pasted list arrives as its printed string. The rules parser
(:mod:`citevet.extract.rules`) fills in the fields when it recognises the style with
confidence; with language-model help on, the strings it could not read are sent to the model
in batches (:mod:`citevet.extract.llm_parse`), whose answers are kept only where the string
confirms them. Whatever stays unread is searched as printed, which the lookups and the
verification handle on their own, so a failed parse never loses a reference.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Literal

from citevet.extract.llm_parse import parse_batch
from citevet.extract.rules import ParsedFields, parse_reference
from citevet.llm.client import GroqClient
from citevet.models import Reference

__all__ = ["needs_parsing", "parse_printed", "parse_with_llm"]

logger = logging.getLogger(__name__)

_IDENTIFIER_FIELDS = ("doi", "arxiv_id", "isbn", "url")
_WITHOUT_TITLE = frozenset({"journal", "chapter", "identifier"})
"""Readings of the rules parser that leave no room for a title (see ``ParsedFields.form``)."""


def needs_parsing(ref: Reference) -> bool:
    """Whether ``ref`` is a printed reference whose fields have not been read yet."""
    return (
        ref.entry_type is None and not ref.title and ref.parsed_by is None and bool(ref.raw.strip())
    )


def parse_printed(references: Sequence[Reference]) -> list[Reference]:
    """``references`` with the fields the rules parser reads confidently filled in.

    Only references taken from text without a title are parsed; BibTeX entries and references
    that already have a title are returned as they are. A string the rules cannot read keeps
    only the identifiers and the link found in it.
    """
    return [_by_rules(ref) if needs_parsing(ref) else ref for ref in references]


async def parse_with_llm(references: Sequence[Reference], client: GroqClient) -> list[Reference]:
    """``references`` with the language model's reading of those still without a title.

    The strings go to the model in batches, within the run's request budget. A field is kept
    only when the string confirms it, and a reference whose title the model could not give
    (or whose batch failed) stays as it was, to be searched as printed. Never raises for the
    model being unavailable.
    """
    pending = [index for index, ref in enumerate(references) if needs_parsing(ref)]
    updated = list(references)
    if not pending:
        return updated
    answers = await parse_batch([references[index].raw for index in pending], client)
    read = 0
    for index, fields in zip(pending, answers, strict=True):
        if fields is not None and fields.title:
            updated[index] = _filled(updated[index], fields, "llm")
            read += 1
    logger.debug("the language model read %d of %d reference(s)", read, len(pending))
    return updated


def _by_rules(ref: Reference) -> Reference:
    fields = parse_reference(ref.raw)
    if fields.title:
        return _filled(ref, fields, "rules")
    if fields.form in _WITHOUT_TITLE:
        # Printed without a title: a journal article (``A. K. Geim, Science 324, 1530
        # (2009).``), whose journal, volume and page identify it; a chapter, with the book as
        # its venue; or authors and an identifier alone. There is no title for anyone to find.
        update = {
            **{name: value for name, value in fields.reference_fields().items() if name != "title"},
            **_identifiers(ref, fields),
            "parsed_by": "rules",
        }
        return ref.model_copy(update=update)
    return ref.model_copy(update=_identifiers(ref, fields))


def _filled(ref: Reference, fields: ParsedFields, parsed_by: Literal["rules", "llm"]) -> Reference:
    update: dict[str, Any] = {
        "title": fields.title,
        "authors": list(fields.authors),
        "authors_truncated": fields.authors_truncated,
        "year": fields.year,
        "venue": fields.venue,
        "parsed_by": parsed_by,
        **_identifiers(ref, fields),
    }
    return ref.model_copy(update=update)


def _identifiers(ref: Reference, fields: ParsedFields) -> dict[str, Any]:
    """The identifiers and link found by the parser that ``ref`` does not have yet; those read
    when the text was split stay as they are."""
    return {
        name: getattr(fields, name)
        for name in _IDENTIFIER_FIELDS
        if getattr(ref, name) is None and getattr(fields, name) is not None
    }
