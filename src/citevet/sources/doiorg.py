"""doi.org: whether a DOI is registered at all, whatever agency registered it.

The DOI resolver's Handle API answers for Crossref, DataCite, mEDRA and every other registration
agency, but holds no bibliographic metadata. It settles one question: a DOI that neither Crossref
nor DataCite knows may still be real, and one the resolver does not know is not registered.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from citevet.errors import SourceError
from citevet.ids import normalize_doi
from citevet.net.types import HttpResponse
from citevet.sources.base import Source

logger = logging.getLogger(__name__)

SOURCE = "doiorg"
BASE_URL = "https://doi.org/api/handles"

FOUND_CODES = frozenset({1, 200})
"""Handle API response codes for a registered DOI: 1 is success, 200 means the handle exists but
holds no values of the requested type."""
NOT_FOUND_CODE = 100


def parse_handle_response(payload: Any) -> bool:
    """Whether a decoded Handle API body says the DOI is registered.

    Raises :class:`SourceError` for error codes (2 and others) and unexpected bodies.
    """
    code = payload.get("responseCode") if isinstance(payload, Mapping) else None
    if not isinstance(code, int) or isinstance(code, bool):
        raise SourceError(SOURCE, "unexpected response shape")
    if code in FOUND_CODES:
        return True
    if code == NOT_FOUND_CODE:
        return False
    raise SourceError(SOURCE, f"handle server answered with response code {code}")


def _decode(response: HttpResponse) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise SourceError(SOURCE, "unexpected response shape") from exc


class DoiOrgSource(Source):
    """Checks DOI registration with the doi.org Handle API. It returns no metadata."""

    name = SOURCE
    core = False

    async def exists(self, doi: str) -> bool:
        """``True`` if ``doi`` is registered with any agency, ``False`` if it is not."""
        handle = normalize_doi(doi)
        if handle is None:
            logger.debug("not a DOI, so not registered: %r", doi)
            return False
        response = await self.http.get("doiorg", f"{BASE_URL}/{quote(handle)}", accept=(200, 404))
        if response.status == 404:
            return False
        registered = parse_handle_response(_decode(response))
        logger.debug("doi.org says %s is %sregistered", handle, "" if registered else "not ")
        return registered
