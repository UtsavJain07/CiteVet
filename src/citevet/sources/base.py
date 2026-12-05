"""The interface every scholarly source client implements."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from citevet.config import Settings
from citevet.models import Work
from citevet.net.types import Fetcher


class SearchQuery(BaseModel):
    """What the cascade knows about a reference when it searches."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw: str
    """A bibliographic string: the reference as printed, or one built from BibTeX fields."""
    title: str | None = None
    authors: tuple[str, ...] = ()
    """Family names in cited order."""
    year: int | None = None
    venue: str | None = None
    volume: str | None = None
    first_page: str | None = None
    """The first page or article number: ``"666"`` for pages ``666–669``."""

    @property
    def located(self) -> bool:
        """Whether a reference without a title is located by its volume, first page and year:
        ``A. K. Geim, Science 324, 1530 (2009).`` A source can look such a work up by these
        numbers rather than by words."""
        return self.title is None and bool(self.volume and self.first_page and self.year)


class Source:
    """A scholarly database client.

    Sources implement only the lookups their API supports and advertise them with the ``supports_*``
    class flags. Methods return ``None`` or an empty list when the source answered but holds no
    such record, and raise :class:`citevet.errors.SourceError` or
    :class:`citevet.errors.SourceUnavailable` when it could not answer.
    """

    name: ClassVar[str]
    core: ClassVar[bool] = True
    """When a core source fails, a reference with no match is "incomplete", not "not found"."""
    supports_doi: ClassVar[bool] = False
    supports_search: ClassVar[bool] = False

    def __init__(self, http: Fetcher, settings: Settings) -> None:
        self.http = http
        self.settings = settings

    async def by_doi(self, doi: str) -> Work | None:
        """The record registered for ``doi`` (normalised, lower-case), or ``None`` if unknown."""
        raise NotImplementedError(f"{self.name} does not look up DOIs")

    async def search(self, query: SearchQuery, *, limit: int = 5) -> list[Work]:
        """Up to ``limit`` candidate records, best first as the source ranks them."""
        raise NotImplementedError(f"{self.name} does not search")

    async def details(self, work: Work) -> Work:
        """A fuller version of ``work`` (for example retraction status), if the source has one.

        Called once on an accepted match that came from a search result, whose records may be
        trimmed. The default returns ``work`` unchanged.
        """
        return work
