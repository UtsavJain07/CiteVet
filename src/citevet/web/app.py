"""The web app: the start page, the JSON API, live progress and the reports.

Pages and endpoints:

- ``GET /``: upload a .bib, PDF or text file, or paste references.
- ``POST /checks``: the start page's form; starts a check and redirects to its page (303).
- ``POST /api/checks``: the same multipart form for programs; answers 202 with
  ``{"id": ..., "position": n}``, ``n`` being how many checks run before it.
- ``GET /api/checks/{id}``: the check's status and progress, and its JSON report once done.
- ``GET /api/checks/{id}/events``: server-sent events: ``queued`` (position), ``progress``,
  ``result`` (one per reference), then ``done`` or ``failed``; a comment every 15 seconds keeps
  quiet connections open.
- ``GET /checks/{id}``: the check's page, live while it runs (with a small script from
  ``/static``), then the report.
- ``GET /checks/{id}.json``, ``.md`` and ``.html``: the report as a download.
- ``GET /healthz``: answers ``{"status": "ok"}`` while the server runs.

A check can only be started from this site: a browser's form post that comes from another
site, by ``Sec-Fetch-Site`` or ``Origin``, is refused. Each client address may send one
submission at a time, ``max_uploads`` may arrive at once, and each must arrive within
``upload_timeout`` seconds; each address may have one check waiting or running, and hold
``max_streams_per_client`` event streams open. When a check is started, the browser gets a
cookie with its id, so that a second submission from it can be pointed to the first; the link is
never given to anyone else from the same address.

Run it as a single process (the queue and results live in memory), for example
``uvicorn citevet.web.app:app --host 0.0.0.0 --port 8000 --no-server-header``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import secrets
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Any
from urllib.parse import urlsplit

import jinja2
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from markupsafe import Markup
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import ClientDisconnect
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from citevet import PROJECT_URL, __version__
from citevet.config import SOURCE_LABELS, Settings
from citevet.models import Report
from citevet.pipeline.runner import run
from citevet.report.html import STYLESHEET
from citevet.report.labels import plural, printable
from citevet.web.caches import Caches
from citevet.web.jobs import (
    Checker,
    CheckRequest,
    ClientBusy,
    Event,
    Extractor,
    Job,
    Jobs,
    JobStatus,
    QueueFull,
    TooManyWatchers,
)
from citevet.web.limits import Limits, Refusal, Slots, client_address, forwarded_hops
from citevet.web.security import SecurityHeadersMiddleware, is_https
from citevet.web.settings import WebSettings, check_settings, llm_configured
from citevet.web.uploads import UploadError, decode_text, read_submission, too_many_entries

__all__ = ["CHECK_COOKIE", "WebError", "app", "create_app", "pipeline_checker"]

logger = logging.getLogger(__name__)

CHECK_COOKIE = "citevet_check"
"""The cookie that holds the id of the last check started from a browser."""

_HERE = Path(__file__).parent
_JOB_ID_RE = re.compile(r"[A-Za-z0-9_-]{22}")
_DOWNLOADS: dict[str, str] = {
    "json": "application/json",
    "md": "text/markdown; charset=utf-8",
    "html": "text/html; charset=utf-8",
}
_DOWNLOAD_LABELS = (("JSON", "json"), ("Markdown", "md"), ("HTML", "html"))
_UNSAFE_FILE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_RETRY_EVENTS_MS = 5000
_PURGE_EVERY = 60.0
_COOKIE_AGE = 24 * 3600
_RETRY_UPLOAD = 15
"""Seconds a client is asked to wait when uploads are already arriving."""
_RETRY_ACTIVE = 60
"""Seconds a client is asked to wait while its check is waiting or running."""
_RETRY_STREAMS = 30
_CROSS_SITE = "Checks can only be started from this site's own form."
_UPLOAD_BUSY = {
    "client": "You are already sending a file or text to this demo. Please wait until it has "
    "arrived before sending another.",
    "total": "The demo is receiving other uploads right now. Please try again in a few seconds.",
}
_GONE = (
    "There is no check at this address. Results are deleted an hour after a check finishes, "
    "so this one may have expired."
)
_TITLES = {
    400: "That did not work",
    403: "Not allowed",
    404: "Not found",
    405: "Not allowed",
    408: "Too slow",
    409: "Not finished yet",
    413: "Too large",
    415: "Unsupported upload",
    429: "Too many checks",
    503: "The demo is busy",
}


class WebError(Exception):
    """An answer other than success: a status, a sentence for people, for 429 and 503 how many
    seconds to wait, and the address of a page to go to instead, if there is one."""

    def __init__(
        self, status: int, message: str, *, retry_after: int | None = None, link: str | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.retry_after = retry_after
        self.link = link

    @classmethod
    def refused(cls, refusal: Refusal) -> WebError:
        return cls(refusal.status, refusal.message, retry_after=refusal.retry_after)


def pipeline_checker(settings: Settings, caches: Caches | None = None) -> Checker:
    """The checker that runs the real lookups, with ``settings`` and language-model help when
    the job asks for it; with ``caches``, the language model's answers are cached there (see
    :class:`~citevet.web.caches.Caches`) instead of next to the HTTP cache."""

    async def check(request: CheckRequest) -> Report:
        job_settings = settings.model_copy(update={"llm": request.llm})
        if not request.llm or caches is None:
            return await run(
                request.references,
                settings=job_settings,
                input_name=request.input_name,
                warnings=request.warnings,
                on_result=request.on_result,
            )
        async with caches.groq(job_settings) as groq:
            return await run(
                request.references,
                settings=job_settings,
                input_name=request.input_name,
                warnings=request.warnings,
                on_result=request.on_result,
                llm=groq,
            )

    return check


def create_app(
    *,
    settings: WebSettings | None = None,
    core: Settings | None = None,
    checker: Checker | None = None,
    extractor: Extractor | None = None,
    clock: Callable[[], float] = time.time,
) -> FastAPI:
    """Build the app.

    ``settings`` and ``core`` default to the environment (``core`` goes through
    :func:`~citevet.web.settings.check_settings`); ``checker`` defaults to the real lookups;
    ``extractor`` and ``clock`` exist for tests.
    """
    web_settings = settings if settings is not None else WebSettings()
    base = check_settings(core)
    # Cached answers never outlive the results: deleted every minute once this old.
    caches = Caches(base, max_age=max(0.0, web_settings.result_ttl - _PURGE_EVERY))
    jobs = Jobs(
        web_settings,
        checker if checker is not None else pipeline_checker(base, caches),
        extractor=extractor,
        clock=clock,
    )
    site = _Site(web_settings, base, jobs, Limits(web_settings, clock=clock), caches)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        handler = _log_to_stderr(web_settings.log_level)
        await site.purge_caches()
        tasks = [asyncio.create_task(jobs.work()), asyncio.create_task(site.tidy())]
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            caches.close()
            if handler is not None:
                logging.getLogger("citevet").removeHandler(handler)

    app = FastAPI(
        title="CiteVet",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.site = site
    routes: list[tuple[str, Callable[..., Any], list[str]]] = [
        ("/", site.index, ["GET"]),
        ("/checks", site.submit_form, ["POST"]),
        ("/api/checks", site.submit_api, ["POST"]),
        ("/api/checks/{job_id}", site.status, ["GET"]),
        ("/api/checks/{job_id}/events", site.events, ["GET"]),
        # Before the page's route, whose {job_id} would otherwise take "<id>.json" whole.
        ("/checks/{job_id}.{fmt}", site.download, ["GET"]),
        ("/checks/{job_id}", site.page, ["GET"]),
        ("/healthz", site.healthz, ["GET", "HEAD"]),
        # Before the mount of the static folder: the report's styles live in Python.
        ("/static/report.css", site.report_css, ["GET"]),
    ]
    for path, endpoint, methods in routes:
        app.add_api_route(
            path, endpoint, methods=methods, response_model=None, include_in_schema=False
        )
    app.mount("/static", StaticFiles(directory=_HERE / "static"), name="static")
    app.add_exception_handler(WebError, site.error)
    app.add_exception_handler(StarletteHTTPException, site.error)
    app.add_exception_handler(RequestValidationError, site.error)
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=6)
    # Added last, so it wraps everything else, including error answers.
    app.add_middleware(SecurityHeadersMiddleware, trusted_proxies=web_settings.trusted_proxies)
    return app


class _Site:
    """The route handlers, with the state they share."""

    def __init__(
        self, settings: WebSettings, core: Settings, jobs: Jobs, limits: Limits, caches: Caches
    ) -> None:
        self.settings = settings
        self.core = core
        self.jobs = jobs
        self.limits = limits
        self.caches = caches
        self.uploads = Slots(settings.max_uploads, settings.max_uploads_per_client)
        self.streams = Slots(None, settings.max_streams_per_client)
        self.llm_available = llm_configured(core)
        self._hops_logged = False
        self._templates = jinja2.Environment(
            loader=jinja2.FileSystemLoader(_HERE / "templates"),
            autoescape=True,
            undefined=jinja2.StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._templates.globals.update(
            version=__version__,
            project_url=PROJECT_URL,
            asset=_asset_url,
            kept_for=_minutes(settings.result_ttl),
        )

    # --- pages ------------------------------------------------------------------------------

    async def index(self, request: Request) -> HTMLResponse:
        self._client(request)
        settings = self.settings
        sources = [SOURCE_LABELS.get(name, name) for name in self.core.sources]
        return self._render(
            "index.html",
            llm_available=self.llm_available,
            llm_left=self.limits.llm_left(),
            text_limit=_megabytes(settings.max_text_bytes),
            pdf_limit=_megabytes(settings.max_pdf_bytes),
            max_references=settings.max_references,
            per_hour=settings.jobs_per_ip_hour,
            per_day=settings.jobs_per_ip_day,
            sources=_listing(sources),
            cached=self.core.use_cache,
        )

    async def page(self, job_id: str) -> HTMLResponse:
        job = self._job(job_id)
        context: dict[str, Any] = {"job": job, "notices": job.notices}
        if job.status is JobStatus.DONE and job.report is not None:
            stored = job.report
            expires = self.jobs.expires_at(job) or time.time()
            return self._render(
                "check.html",
                title=f"Report: {stored.input_name}",
                # Rendered once, escaped, when the check finished.
                report=Markup(stored.page.decode("utf-8")),  # noqa: S704
                expires=datetime.fromtimestamp(expires, UTC).strftime("%H:%M UTC"),
                downloads=_DOWNLOAD_LABELS,
                **context,
            )
        if job.status is JobStatus.FAILED:
            return self._render("check.html", title="The check could not finish", **context)
        return self._render(
            "check.html",
            title=f"Checking {job.input_name}",
            status_text=self._status_text(job),
            results=job.results,
            **context,
        )

    def _status_text(self, job: Job) -> str:
        if job.status is JobStatus.QUEUED:
            position = self.jobs.position(job)
            if position == 0:
                return "Starting…"
            return f"Waiting in line: {plural(position, 'check')} ahead of yours."
        if job.total is None:
            return f"Reading the references in {job.input_name}…"
        return f"Checked {job.done} of {plural(job.total, 'reference')}."

    async def healthz(self) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def report_css(self) -> Response:
        return Response(
            STYLESHEET,
            media_type="text/css",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # --- starting a check -------------------------------------------------------------------

    async def submit_form(self, request: Request) -> RedirectResponse:
        job = await self._submit(request)
        response = RedirectResponse(f"/checks/{job.id}", status_code=303)
        self._remember(response, request, job)
        return response

    async def submit_api(self, request: Request) -> JSONResponse:
        job = await self._submit(request)
        response = JSONResponse(
            {"id": job.id, "position": self.jobs.position(job)},
            status_code=202,
            headers={"Location": f"/api/checks/{job.id}"},
        )
        self._remember(response, request, job)
        return response

    async def _submit(self, request: Request) -> Job:
        """Accept a submission and queue its check, or raise :class:`WebError`.

        The limits are checked before the body is read, so that a refused client uploads
        nothing more, and again before queueing, since other checks may have started while it
        arrived. While the body arrives the client holds one of the upload places.
        """
        self._refuse_cross_site(request)
        client = self._client(request)
        owner = request.cookies.get(CHECK_COOKIE)
        self._admit(client, 0, owner)
        full = self.uploads.take(client)
        if full is not None:
            raise WebError(503, _UPLOAD_BUSY[full], retry_after=_RETRY_UPLOAD)
        try:
            async with asyncio.timeout(self.settings.upload_timeout):
                submission = await read_submission(
                    request.headers.get("content-type"),
                    request.headers.get("content-length"),
                    request.stream(),
                    self.settings,
                )
        except TimeoutError:
            seconds = plural(round(self.settings.upload_timeout), "second")
            raise WebError(
                408,
                f"The upload took longer than {seconds} and was stopped. Please try again on a "
                "faster connection, or paste the references instead.",
            ) from None
        except UploadError as exc:
            raise WebError(exc.status, exc.message) from None
        except ClientDisconnect:
            raise WebError(400, "The upload was interrupted.") from None
        finally:
            self.uploads.release(client)
        if submission.kind == "bib":
            text, _ = decode_text(submission.data, submission.name)
            refusal = too_many_entries(text, submission.name, self.settings.max_references)
            if refusal is not None:
                raise WebError(413, refusal)
        notices: list[str] = []
        llm = submission.llm
        if llm and not self.llm_available:
            raise WebError(400, "Language-model help is not available on this server.")
        if llm and self.limits.llm_left() == 0:
            llm = False
            notices.append(
                "Language-model help has reached its limit for today, so this check runs "
                "without it."
            )
        self._admit(client, len(submission.data), owner)
        try:
            job = self.jobs.submit(submission, llm=llm, notices=notices, client=client)
        except QueueFull as exc:
            raise WebError.refused(exc.refusal) from None
        except ClientBusy as exc:
            raise _client_busy(exc.job, owner) from None
        self.limits.record(client, llm=llm)
        return job

    def _admit(self, client: str, size: int, owner: str | None) -> None:
        current = self.jobs.active(client)
        if current is not None:
            raise _client_busy(current, owner)
        refusal = self.limits.refusal(client) or self.jobs.busy(size)
        if refusal is not None:
            raise WebError.refused(refusal)

    def _refuse_cross_site(self, request: Request) -> None:
        """Refuse a submission a browser sends from another site: ``Sec-Fetch-Site`` says so,
        or ``Origin`` names another site (``null`` included). Programs send neither."""
        fetch_site = request.headers.get("sec-fetch-site")
        if fetch_site is not None and fetch_site not in ("same-origin", "none"):
            raise WebError(403, _CROSS_SITE)
        origin = request.headers.get("origin")
        if origin is not None and not _same_origin(origin, request.headers.get("host")):
            raise WebError(403, _CROSS_SITE)

    def _remember(self, response: Response, request: Request, job: Job) -> None:
        """Give the browser the id of the check it started (see :data:`CHECK_COOKIE`)."""
        response.set_cookie(
            CHECK_COOKIE,
            job.id,
            max_age=_COOKIE_AGE,
            path="/",
            secure=is_https(request.scope, self.settings.trusted_proxies),
            httponly=True,
            samesite="strict",
        )

    def _client(self, request: Request) -> str:
        """The address ``request`` counts against (see :func:`~citevet.web.limits.client_address`).

        The first time, the log says how many entries ``X-Forwarded-For`` had and whether a
        ``CF-Connecting-IP`` header came along, so that ``trusted_proxies`` can be checked
        after a deployment; no address is logged.
        """
        forwarded = request.headers.getlist("x-forwarded-for")
        trusted = self.settings.trusted_proxies
        if not self._hops_logged:
            self._hops_logged = True
            hops = len(forwarded_hops(forwarded))
            logger.info(
                "X-Forwarded-For on the first request had %s; CITEVET_WEB_TRUSTED_PROXIES is "
                "%d; CF-Connecting-IP was %s",
                plural(hops, "entry", "entries"),
                trusted,
                "set" if "cf-connecting-ip" in request.headers else "not set",
            )
        peer = request.client.host if request.client is not None else None
        return client_address(forwarded, peer, trusted)

    # --- following a check ------------------------------------------------------------------

    async def status(self, job_id: str) -> Response:
        job = self._job(job_id)
        data: dict[str, Any] = {
            "id": job.id,
            "status": job.status.value,
            "position": self.jobs.position(job),
            "input": job.input_name,
            "kind": job.kind,
            "llm": job.llm,
            "done": job.done,
            "total": job.total,
            "notices": job.notices,
            "created_at": _iso(job.created_at),
            "started_at": _iso(job.started_at),
            "finished_at": _iso(job.finished_at),
            "expires_at": _iso(self.jobs.expires_at(job)),
            "links": _links(job),
        }
        if job.error is not None:
            data["error"] = job.error
        body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        encoded = body.encode("utf-8")
        if job.report is not None:
            # The report's JSON, rendered when the check finished, goes in as it is.
            encoded = encoded[:-1] + b',"report":' + job.report.json + b"}"
        return Response(encoded, media_type="application/json")

    async def events(self, request: Request, job_id: str) -> StreamingResponse:
        job = self._job(job_id)
        client = self._client(request)
        if self.streams.take(client) is not None:
            raise WebError(
                429,
                "Too many pages of this demo are following checks from your address. Close "
                "some of them and try again.",
                retry_after=_RETRY_STREAMS,
            )
        try:
            snapshot, queue = self.jobs.watch(job)
        except TooManyWatchers:
            self.streams.release(client)
            raise WebError(
                429, "This check is already open in too many windows.", retry_after=_RETRY_STREAMS
            ) from None
        closed = False

        def close() -> None:
            nonlocal closed
            if not closed:
                closed = True
                self.jobs.unwatch(job, queue)
                self.streams.release(client)

        return _EventStream(
            self._stream(snapshot, queue),
            on_close=close,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    async def _stream(
        self, snapshot: list[Event], queue: asyncio.Queue[Event]
    ) -> AsyncIterator[str]:
        """A job's events: where it stands now, then each change until it finishes, with a
        comment whenever the stream has been quiet for ``keepalive`` seconds."""
        yield f"retry: {_RETRY_EVENTS_MS}\n\n"
        for event in snapshot:
            yield event.encode()
            if event.final:
                return
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), self.settings.keepalive)
            except TimeoutError:
                yield ": keep-alive\n\n"
                continue
            yield event.encode()
            if event.final:
                return

    async def download(self, job_id: str, fmt: str) -> Response:
        media_type = _DOWNLOADS.get(fmt)
        if media_type is None:
            raise WebError(404, _GONE)
        job = self._job(job_id)
        stored = job.report
        if stored is None:
            message = (
                "This check failed, so there is no report to download."
                if job.status is JobStatus.FAILED
                else "This check has not finished yet; its report will be here when it has."
            )
            raise WebError(409, message)
        body = {"json": stored.json, "md": stored.markdown, "html": stored.html}[fmt]
        filename = f"{_file_stem(stored.input_name)}-citevet.{fmt}"
        return Response(
            body,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    def _job(self, job_id: str) -> Job:
        job = self.jobs.get(job_id) if _JOB_ID_RE.fullmatch(job_id) else None
        if job is None:
            raise WebError(404, _GONE)
        return job

    # --- errors and upkeep ------------------------------------------------------------------

    async def error(self, request: Request, exc: Exception) -> Response:
        """The answer for a :class:`WebError` or an HTTP error: JSON under ``/api/``, else a
        page; never the details of a request that failed validation."""
        link: str | None = None
        if isinstance(exc, WebError):
            status, message, retry_after, link = exc.status, exc.message, exc.retry_after, exc.link
        elif isinstance(exc, StarletteHTTPException):
            status, retry_after = exc.status_code, None
            message = _GONE if status == 404 else _TITLES.get(status, "The request failed.")
        else:
            status, message, retry_after = 400, "The request could not be understood.", None
        headers = {"Retry-After": str(retry_after)} if retry_after is not None else None
        if request.url.path.startswith("/api/"):
            content: dict[str, Any] = {"error": message}
            if link is not None:
                content["link"] = link
            return JSONResponse(content, status_code=status, headers=headers)
        title = _TITLES.get(status, "Something went wrong")
        response = self._render(
            "error.html", status=status, title=title, message=message, link=link
        )
        if headers:
            response.headers.update(headers)
        return response

    async def tidy(self) -> None:
        """Every minute until cancelled: forget expired results and stale client counts, and
        delete cached answers older than the results are kept."""
        while True:
            await asyncio.sleep(_PURGE_EVERY)
            self.jobs.purge()
            self.limits.prune()
            await self.purge_caches()

    async def purge_caches(self) -> None:
        """Delete cached answers past their age (see :class:`~citevet.web.caches.Caches`)."""
        try:
            await asyncio.to_thread(self.caches.purge)
        except Exception:
            logger.exception("could not delete old cached answers")

    def _render(self, template: str, *, status: int = 200, **context: Any) -> HTMLResponse:
        page = self._templates.get_template(template).render(**context)
        return HTMLResponse(page, status_code=status)


class _EventStream(StreamingResponse):
    """An event stream that calls ``on_close`` once it ends, however it ends: finished,
    cancelled when the client goes away, or failed before it started."""

    def __init__(
        self, content: AsyncIterator[str], *, on_close: Callable[[], None], **kwargs: Any
    ) -> None:
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


# --- helpers ------------------------------------------------------------------------------------


def _client_busy(job: Job, owner: str | None) -> WebError:
    """The refusal for a client whose check ``job`` is waiting or running. Its link is given
    only to the browser that started it, which holds its id in :data:`CHECK_COOKIE`: others
    sharing the address must not learn it."""
    if owner is not None and secrets.compare_digest(owner, job.id):
        return WebError(
            429,
            "You already have a check waiting or running; this demo runs one per address at a "
            "time. You can start another once it has finished.",
            retry_after=_RETRY_ACTIVE,
            link=f"/checks/{job.id}",
        )
    return WebError(
        429,
        "A check from your address is already waiting or running; this demo runs one per "
        "address at a time. You can start another once it has finished.",
        retry_after=_RETRY_ACTIVE,
    )


def _same_origin(origin: str, host: str | None) -> bool:
    """Whether ``origin`` (an ``Origin`` header) names the site at ``host`` (the ``Host``
    header), default ports aside."""
    try:
        parts = urlsplit(origin.strip())
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.netloc or not host:
        return False
    default_port = ":443" if parts.scheme == "https" else ":80"
    named = parts.netloc.lower().removesuffix(default_port)
    return named == host.strip().lower().removesuffix(default_port)


def _asset_url(name: str) -> str:
    """The address of a static file, with the version so that browsers fetch it anew after an
    upgrade."""
    return f"/static/{name}?v={__version__}"


def _links(job: Job) -> dict[str, str]:
    links = {"page": f"/checks/{job.id}", "events": f"/api/checks/{job.id}/events"}
    if job.report is not None:
        links.update({fmt: f"/checks/{job.id}.{fmt}" for fmt in _DOWNLOADS})
    return links


def _iso(moment: float | None) -> str | None:
    if moment is None:
        return None
    return datetime.fromtimestamp(moment, UTC).isoformat(timespec="seconds")


def _file_stem(name: str) -> str:
    """A download's name from the input's: ``refs.bib`` → ``refs``."""
    stem = _UNSAFE_FILE_RE.sub("-", PurePath(printable(name)).stem).strip("-.")
    return stem[:60] or "report"


def _megabytes(size: int) -> str:
    return f"{size / 1_000_000:g} MB"


def _minutes(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes % 60 == 0:
        return plural(minutes // 60, "hour")
    return plural(minutes, "minute")


def _listing(names: list[str]) -> str:
    """``A, B and C``."""
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _log_to_stderr(level: str) -> logging.Handler | None:
    """Show CiteVet's log messages when the server has not configured logging itself.

    Only the ``citevet`` logger gets the handler: libraries such as httpx log whole request
    URLs, which can hold API keys. Returns the handler, to be removed at shutdown.
    """
    package = logging.getLogger("citevet")
    if package.handlers or logging.getLogger().handlers:
        return None
    handler = logging.StreamHandler()
    handler.setFormatter(_PrintableFormatter("%(levelname)s %(name)s: %(message)s"))
    package.addHandler(handler)
    resolved = logging.getLevelName(level.upper())
    package.setLevel(resolved if isinstance(resolved, int) else logging.INFO)
    return handler


class _PrintableFormatter(logging.Formatter):
    """The usual format, without control characters other than tab and newline: messages can
    quote entry keys from someone's file."""

    def format(self, record: logging.LogRecord) -> str:
        return printable(super().format(record))


app: FastAPI
"""The app configured from the environment: ``uvicorn citevet.web.app:app``."""


def __getattr__(name: str) -> Any:
    """Build :data:`app` on first use (PEP 562), so that importing this module, as the tests
    do, reads no settings."""
    if name == "app":
        application = create_app()
        globals()["app"] = application
        return application
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
