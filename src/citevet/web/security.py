"""Headers that keep every response safe to show, and a last-resort error answer.

Every response carries a Content-Security-Policy that allows only the app's own scripts,
stylesheets and connections (no inline script or style), forbids framing and pins the base URL
and form targets; ``X-Content-Type-Options: nosniff``; ``Referrer-Policy: no-referrer``, so
evidence links and downloads never reveal a check's address; and a Permissions-Policy that
turns off device features the app never uses. Static files may be cached; anything else is
``no-store``, because it can carry someone's results, and the pages of a check ask search
engines to stay away. A ``Server`` header set by the app is removed (uvicorn adds its own unless
started with ``--no-server-header``). A response to a request that reached the site over HTTPS
also carries ``Strict-Transport-Security`` for a year, so browsers keep to HTTPS afterwards.

An exception that escapes a route becomes a plain 500 answer with the same headers: an HTML page,
or JSON under ``/api/``. The details go to the log, never to the client.
"""

from __future__ import annotations

import logging
import re

from starlette.datastructures import MutableHeaders
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

__all__ = [
    "CONTENT_SECURITY_POLICY",
    "PERMISSIONS_POLICY",
    "SECURITY_HEADERS",
    "STRICT_TRANSPORT_SECURITY",
    "SecurityHeadersMiddleware",
    "is_https",
    "masked_path",
]

logger = logging.getLogger(__name__)

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)
PERMISSIONS_POLICY = "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("Content-Security-Policy", CONTENT_SECURITY_POLICY),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Permissions-Policy", PERMISSIONS_POLICY),
    ("X-Frame-Options", "DENY"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
)
"""Headers set on every response, replacing any the app set itself."""
STRICT_TRANSPORT_SECURITY = "max-age=31536000"
"""Set on responses to requests that came over HTTPS: one year."""

_STATIC_CACHE = "public, max-age=86400"
_PRIVATE_PREFIXES = ("/checks", "/api/")
_TOKEN_RE = re.compile(r"/[A-Za-z0-9_-]{16,}")
_ERROR_PAGE = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Something went wrong · CiteVet</title>
<link rel="stylesheet" href="/static/report.css">
<link rel="stylesheet" href="/static/app.css">
</head>
<body>
<main class="page">
<h1>Something went wrong</h1>
<p>The server ran into a problem it did not expect. Please try again in a minute.</p>
<p><a href="/">Back to the start page</a></p>
</main>
</body>
</html>
"""
_ERROR_MESSAGE = "Something went wrong on our side. Please try again later."


class SecurityHeadersMiddleware:
    """Adds :data:`SECURITY_HEADERS` and caching rules to every HTTP response, and
    :data:`STRICT_TRANSPORT_SECURITY` to those sent over HTTPS (see :func:`is_https`, with
    ``trusted_proxies`` in front of the app), and answers with a generic 500 when the app raises
    before it has started a response."""

    def __init__(self, app: ASGIApp, *, trusted_proxies: int = 0) -> None:
        self.app = app
        self.trusted_proxies = trusted_proxies

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path: str = scope.get("path", "")
        https = is_https(scope, self.trusted_proxies)
        started = False

        async def send_secured(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                _secure(MutableHeaders(scope=message), path, https=https)
            await send(message)

        try:
            await self.app(scope, receive, send_secured)
        except Exception:
            if started:
                raise
            logger.exception(
                "Unhandled error answering %s %s", scope.get("method"), masked_path(path)
            )
            await _error_response(path)(scope, receive, send_secured)


def is_https(scope: Scope, trusted_proxies: int) -> bool:
    """Whether the request reached the site over HTTPS: the connection says so, or, with
    proxies in front, the first value of ``X-Forwarded-Proto``, which the outermost one sets.

    A client could send that header itself over plain HTTP, but browsers ignore
    ``Strict-Transport-Security`` and refuse secure cookies on such a connection, so believing
    it gains nothing.
    """
    if scope.get("scheme") == "https":
        return True
    if trusted_proxies <= 0:
        return False
    for name, value in scope.get("headers", ()):
        if name == b"x-forwarded-proto":
            return bool(value.decode("latin-1").split(",")[0].strip().lower() == "https")
    return False


def _secure(headers: MutableHeaders, path: str, *, https: bool = False) -> None:
    for name, value in SECURITY_HEADERS:
        headers[name] = value
    if https:
        headers["Strict-Transport-Security"] = STRICT_TRANSPORT_SECURITY
    if "server" in headers:
        del headers["server"]
    if "cache-control" not in headers:
        headers["Cache-Control"] = _STATIC_CACHE if path.startswith("/static/") else "no-store"
    if path.startswith(_PRIVATE_PREFIXES):
        headers["X-Robots-Tag"] = "noindex, nofollow"


def _error_response(path: str) -> Response:
    if path.startswith("/api/"):
        return JSONResponse({"error": _ERROR_MESSAGE}, status_code=500)
    return HTMLResponse(_ERROR_PAGE, status_code=500)


def masked_path(path: str) -> str:
    """``path`` with job ids replaced, for logs: ``/checks/<id>``."""
    return _TOKEN_RE.sub("/<id>", path)
