"""Settings of the web app, read from ``CITEVET_WEB_*`` environment variables.

The checks themselves use the ordinary :class:`~citevet.config.Settings` (``CONTACT_EMAIL``,
``OPENALEX_API_KEY``, ``GROQ_API_KEY``, ``CITEVET_CACHE_PATH``...), with two differences made by
:func:`check_settings`: the HTTP cache lives in the system's temporary directory unless
``CITEVET_CACHE_PATH`` says otherwise, and language-model help is decided per check (offered
only when ``GROQ_API_KEY`` is set). The app itself deletes cached answers once they are
``result_ttl`` seconds old, and keeps the language model's answers in a folder of its own process
(see :mod:`citevet.web.app`).

Every limit below has an environment variable named after the field, e.g.
``CITEVET_WEB_JOBS_PER_IP_HOUR=6``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from citevet.config import Settings

__all__ = ["WebSettings", "check_settings", "default_cache_path", "llm_configured"]


class WebSettings(BaseSettings):
    """Limits and timings of the web app."""

    model_config = SettingsConfigDict(
        env_prefix="CITEVET_WEB_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    max_text_bytes: int = Field(default=2_000_000, ge=1)
    """Largest .bib or text upload, and the longest pasted text, in bytes."""
    max_pdf_bytes: int = Field(default=15_000_000, ge=1)
    """Largest PDF upload in bytes."""
    max_pdf_pages: int = Field(default=200, ge=1)
    """PDFs with more pages are refused."""
    pdf_timeout: float = Field(default=90.0, gt=0)
    """Seconds reading a PDF's text may take."""
    pdf_memory_limit: int = Field(default=256 * 1024 * 1024, ge=64 * 1024 * 1024)
    """Address space, in bytes, of the process that reads a PDF's text (enforced on Linux)."""
    max_references: int = Field(default=150, ge=1)
    """References checked per job; the rest of a longer list is left out, with a warning. A
    BibTeX input with more than twice as many entries is refused before it is read."""
    max_warnings: int = Field(default=50, ge=0)
    """Warnings about reading the input kept in a report; one more line counts the rest."""
    parse_timeout: float = Field(default=60.0, gt=0)
    """Seconds reading the references of a .bib file or a text may take (for a PDF, this much
    more than ``pdf_timeout``)."""
    parse_memory_limit: int = Field(default=256 * 1024 * 1024, ge=64 * 1024 * 1024)
    """Address space, in bytes, of the process that reads the references of an input (enforced
    on Linux)."""
    jobs_per_ip_hour: int = Field(default=6, ge=0)
    """Checks one client address may start in any hour."""
    jobs_per_ip_day: int = Field(default=20, ge=0)
    """Checks one client address may start in any 24 hours."""
    jobs_per_day: int = Field(default=300, ge=0)
    """Checks everyone together may start per UTC day."""
    llm_jobs_per_day: int = Field(default=20, ge=0)
    """Checks with language-model help everyone together may start per UTC day."""
    queue_size: int = Field(default=20, ge=1)
    """Checks that may wait for their turn; more are refused with 503."""
    queue_bytes: int = Field(default=64_000_000, ge=1)
    """Bytes of uploads that may wait in the queue; more are refused with 503."""
    max_uploads: int = Field(default=2, ge=1)
    """Submissions that may be arriving at the same time; more are refused with 503."""
    max_uploads_per_client: int = Field(default=1, ge=1)
    """Submissions one client address may be sending at the same time."""
    upload_timeout: float = Field(default=60.0, gt=0)
    """Seconds a submission may take to arrive; a slower one is refused with 408."""
    result_ttl: float = Field(default=3600.0, gt=0)
    """Seconds a finished check's results are kept."""
    job_timeout: float = Field(default=1200.0, gt=0)
    """Seconds one check may run before it is stopped."""
    trusted_proxies: int = Field(default=1, ge=0)
    """Proxies in front of the app that append to X-Forwarded-For (Render has one); 0 ignores
    the header and uses the address of the connection. Requests whose header has fewer entries
    all count against one shared address."""
    keepalive: float = Field(default=15.0, gt=0)
    """Seconds between keep-alive comments on an idle event stream."""
    max_watchers: int = Field(default=10, ge=1)
    """Event streams that may be open on one check at once."""
    max_streams_per_client: int = Field(default=4, ge=1)
    """Event streams one client address may hold open at once, on all checks together."""
    log_level: str = Field(default="INFO")
    """Level of CiteVet's own log messages when the server has not configured logging."""


def default_cache_path() -> Path:
    """``<temporary directory>/citevet/http-cache.sqlite3`` (``/tmp/...`` on Linux)."""
    return Path(tempfile.gettempdir()) / "citevet" / "http-cache.sqlite3"


def check_settings(settings: Settings | None = None) -> Settings:
    """The settings every check starts from: ``settings`` (by default read from the
    environment) with the cache in the temporary directory unless a path was given, and
    language-model help off until a check asks for it."""
    base = settings if settings is not None else Settings()
    update: dict[str, object] = {"llm": False}
    if "cache_path" not in base.model_fields_set:
        update["cache_path"] = default_cache_path()
    return base.model_copy(update=update)


def llm_configured(settings: Settings) -> bool:
    """Whether the server has a Groq API key, so that checks may ask for language-model help."""
    key = settings.groq_api_key
    return key is not None and bool(key.get_secret_value().strip())
