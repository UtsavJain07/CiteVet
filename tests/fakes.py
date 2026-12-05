"""Test doubles shared across the suite (importable as ``fakes`` thanks to pytest's pythonpath)."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

from citevet.errors import SourceError, SourceUnavailable
from citevet.net.types import Expect, HttpResponse, Params, RequestKind


@dataclass
class Call:
    method: str
    bucket: str
    url: str
    params: dict[str, Any]
    headers: dict[str, str]
    body: Any = None
    accept: tuple[int, ...] = (200, 404)
    expect: str = "json"
    kind: str = "lookup"


Responder = HttpResponse | Exception | Callable[[Call], HttpResponse]


@dataclass
class _Route:
    url: str
    responder: Responder
    params: Mapping[str, Any] | None = None
    method: str | None = None
    remaining: int | None = None


def json_response(
    payload: Any, *, status: int = 200, url: str = "https://example.test"
) -> HttpResponse:
    return HttpResponse(
        status=status,
        url=url,
        text=json.dumps(payload),
        headers={"content-type": "application/json"},
    )


def text_response(
    text: str,
    *,
    status: int = 200,
    content_type: str = "text/plain",
    url: str = "https://example.test",
) -> HttpResponse:
    return HttpResponse(status=status, url=url, text=text, headers={"content-type": content_type})


def _body_matches(expect: str, response: HttpResponse) -> bool:
    content_type = response.headers.get("content-type", "")
    head = response.text.lstrip()[:200].lower()
    looks_html = "html" in content_type or head.startswith(("<!doctype html", "<html"))
    if expect == "json":
        if looks_html:
            return False
        try:
            json.loads(response.text)
        except ValueError:
            return False
        return True
    if expect == "xml":
        return not looks_html and head.startswith("<")
    return True


@dataclass
class FakeFetcher:
    """In-memory stand-in for ``HttpClient`` that follows the same status rules.

    Register responses with :meth:`add`, :meth:`add_json` or :meth:`add_text`. A route URL ending
    in ``*`` matches by prefix; ``params`` must be a subset of the request's parameters. Requests
    that match no route fail the test.
    """

    routes: list[_Route] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    unavailable: dict[str, str] = field(default_factory=dict)

    def add(
        self,
        url: str,
        responder: Responder,
        *,
        params: Mapping[str, Any] | None = None,
        method: str | None = None,
        times: int | None = None,
    ) -> None:
        self.routes.append(_Route(url, responder, params, method, times))

    def add_json(self, url: str, payload: Any, *, status: int = 200, **kwargs: Any) -> None:
        self.add(url, json_response(payload, status=status, url=url.rstrip("*")), **kwargs)

    def add_text(
        self,
        url: str,
        text: str,
        *,
        status: int = 200,
        content_type: str = "text/plain",
        **kwargs: Any,
    ) -> None:
        response = text_response(
            text, status=status, content_type=content_type, url=url.rstrip("*")
        )
        self.add(url, response, **kwargs)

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
    ) -> HttpResponse:
        call = Call(
            "GET",
            bucket,
            url,
            dict(params or {}),
            dict(headers or {}),
            None,
            tuple(accept),
            expect,
            kind,
        )
        return self._dispatch(call)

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
    ) -> HttpResponse:
        call = Call(
            "POST",
            bucket,
            url,
            dict(params or {}),
            dict(headers or {}),
            body,
            tuple(accept),
            expect,
            kind,
        )
        return self._dispatch(call)

    def mark_unavailable(self, source: str, reason: str, *, seconds: float | None = None) -> None:
        self.unavailable[source] = reason

    def unavailable_reason(self, source: str) -> str | None:
        return self.unavailable.get(source)

    def calls_to(self, prefix: str) -> list[Call]:
        return [call for call in self.calls if call.url.startswith(prefix)]

    def _find(self, call: Call) -> _Route | None:
        for route in self.routes:
            if route.remaining == 0:
                continue
            if route.method and route.method != call.method:
                continue
            if route.url.endswith("*"):
                if not call.url.startswith(route.url[:-1]):
                    continue
            elif call.url != route.url:
                continue
            if route.params and any(
                str(call.params.get(key)) != str(value) for key, value in route.params.items()
            ):
                continue
            return route
        return None

    def _dispatch(self, call: Call) -> HttpResponse:
        self.calls.append(call)
        source = call.bucket.split(".", 1)[0]
        if source in self.unavailable:
            raise SourceUnavailable(source, self.unavailable[source])
        route = self._find(call)
        if route is None:
            raise AssertionError(f"unexpected request: {call.method} {call.url} {call.params}")
        if route.remaining is not None:
            route.remaining -= 1
        responder = route.responder
        if isinstance(responder, Exception):
            raise responder
        response = responder(call) if callable(responder) else responder
        return self._apply_status_rules(source, call, response)

    def _apply_status_rules(self, source: str, call: Call, response: HttpResponse) -> HttpResponse:
        status = response.status
        if status == 202 or (200 <= status < 300 and not _body_matches(call.expect, response)):
            reason = "answered with a non-data page (likely a bot check)"
            self.mark_unavailable(source, reason)
            raise SourceUnavailable(source, reason)
        if status in (401, 403):
            self.mark_unavailable(source, f"HTTP {status}")
            raise SourceUnavailable(source, f"HTTP {status}")
        if status in call.accept:
            return response
        if status == 429 or status >= 500:
            raise SourceError(source, f"HTTP {status} after retries")
        raise SourceError(source, f"HTTP {status}")
