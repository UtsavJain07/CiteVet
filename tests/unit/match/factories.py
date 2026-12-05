"""Builders for the references and records used by the matcher tests."""

from __future__ import annotations

from typing import Any

from citevet.models import Author, Reference, Work
from citevet.text import split_display_name


def person(family: str, given: str | None = None) -> Author:
    return Author(family=family, given=given)


def people(*names: str) -> list[Author]:
    """Authors from display names: ``people("Ashish Vaswani", "van der Maaten, Laurens")``."""
    authors = [split_display_name(name) for name in names]
    return [author for author in authors if author is not None]


def ref(title: str | None = None, *, raw: str | None = None, **fields: Any) -> Reference:
    """A reference; ``raw`` defaults to the title, as for a hand-typed entry."""
    text = (title or "") if raw is None else raw
    return Reference(id="ref", index=0, raw=text, title=title, **fields)


def work(
    title: str | None = None, *, source: str = "crossref", id: str = "record", **fields: Any
) -> Work:
    return Work(source=source, id=id, title=title, **fields)
