"""The interface between source clients and the HTTP layer."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Expect = Literal["json", "xml", "any"]
"""What a successful body must look like. A 2xx body of the wrong kind (for example an HTML
bot-check page where JSON was expected) makes the source unavailable for the rest of the run."""

RequestKind = Literal["lookup", "search"]
"""What a request asks a source. A ``lookup`` fetches one record by its identifier, so a 200 is
that record. A ``search`` (or a batch lookup whose answer leaves unknown identifiers out) gets a
200 even when it found nothing, and the record may be indexed later, so its 200 responses are
cached for a shorter time."""

ParamValue = str | int | float
Params = Mapping[str, ParamValue]


@dataclass(frozen=True, slots=True)
class HttpResponse:
    status: int
    url: str
    text: str
    headers: Mapping[str, str] = field(default_factory=dict)
    """Response headers with lower-case names."""
    from_cache: bool = False

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self) -> Any:
        return json.loads(self.text)


class Fetcher(Protocol):
    """What a source client needs from the HTTP layer.

    ``bucket`` names the rate-limit bucket, e.g. ``crossref.search``; the part before the first dot
    is the source name used for the circuit breaker, concurrency limit and statistics. ``kind``
    (see :data:`RequestKind`) only changes how long a 200 response is cached.

    How :meth:`get` and :meth:`post_json` behave:

    - 200 with a body matching ``expect`` is returned and cached: for the source's hit TTL when
      ``kind`` is ``lookup``, and for its search TTL when ``kind`` is ``search``.
    - 404 and 410 are returned (when listed in ``accept``) and cached for the miss TTL.
    - Other statuses listed in ``accept`` are returned and never cached.
    - 202, or a 2xx body that does not match ``expect``: the source is marked unavailable for the
      rest of the run and :class:`citevet.errors.SourceUnavailable` is raised. Never cached.
    - 429, 5xx, timeouts and connection errors are retried with backoff, honouring Retry-After.
      When retries run out, :class:`citevet.errors.SourceError` is raised. When Retry-After asks
      for longer than ``Settings.max_retry_wait``, the source is marked unavailable for that long
      and :class:`citevet.errors.SourceUnavailable` is raised.
    - 401 and 403: the source is marked unavailable for the run; ``SourceUnavailable`` is raised.
    - Any other status: ``SourceError`` is raised without retrying.
    - In offline mode the network is never used. The cache answers even with entries that have
      expired, since a stale answer beats none; a request it holds no answer for raises
      ``SourceUnavailable``. Online, expired entries are ignored.
    - Redirects are not followed.
    - Cache keys ignore credential parameters and headers (``api_key``, ``mailto``,
      ``x-api-key``...), and credentials are never written to the cache.
    """

    async def get(
        self,
        bucket: str,
        url: str,
        *,
        params: Params | None = None,
        headers: Mapping[str, str] | None = None,
        accept: Collection[int] = (200, 404),
        expect: Expect = "json",
        cache: bool = True,
        kind: RequestKind = "lookup",
    ) -> HttpResponse: ...

    async def post_json(
        self,
        bucket: str,
        url: str,
        *,
        body: Any,
        params: Params | None = None,
        headers: Mapping[str, str] | None = None,
        accept: Collection[int] = (200, 404),
        expect: Expect = "json",
        cache: bool = True,
        kind: RequestKind = "lookup",
    ) -> HttpResponse: ...

    def mark_unavailable(self, source: str, reason: str, *, seconds: float | None = None) -> None:
        """Stop sending requests to ``source`` for ``seconds`` (``None``: the rest of the run)."""
        ...

    def unavailable_reason(self, source: str) -> str | None:
        """Why ``source`` is currently unavailable, or ``None`` if requests may be sent."""
        ...
