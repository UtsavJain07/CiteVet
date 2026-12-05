"""Runtime settings and the request policy for each scholarly source.

Settings come from keyword arguments, environment variables and a ``.env`` file in the working
directory, in that order of precedence. Every key is optional: without any, CiteVet uses the public
pools of each API.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from citevet import PROJECT_URL, __version__

ALL_SOURCES: tuple[str, ...] = (
    "crossref",
    "datacite",
    "doiorg",
    "openalex",
    "semanticscholar",
    "arxiv",
    "openlibrary",
    "dblp",
)
"""Every source CiteVet knows, in the order the lookup cascade consults them."""

SOURCE_LABELS: dict[str, str] = {
    "crossref": "Crossref",
    "datacite": "DataCite",
    "doiorg": "doi.org",
    "openalex": "OpenAlex",
    "semanticscholar": "Semantic Scholar",
    "arxiv": "arXiv",
    "openlibrary": "Open Library",
    "dblp": "DBLP",
}
"""How each source is named in reports."""

DAY = 24 * 60 * 60


def default_cache_path() -> Path:
    """``$XDG_CACHE_HOME/citevet/http-cache.sqlite3``, falling back to ``~/.cache``."""
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "citevet" / "http-cache.sqlite3"


class Settings(BaseSettings):
    """Configuration for one run. Environment names are listed in each field's aliases."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        populate_by_name=True,
    )

    contact_email: str | None = Field(
        default=None,
        validation_alias=AliasChoices("CITEVET_CONTACT_EMAIL", "CONTACT_EMAIL", "contact_email"),
        description="Sent to Crossref as mailto; unlocks its faster pool.",
    )
    openalex_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "CITEVET_OPENALEX_API_KEY", "OPENALEX_API_KEY", "openalex_api_key"
        ),
    )
    semantic_scholar_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "CITEVET_SEMANTIC_SCHOLAR_API_KEY",
            "SEMANTIC_SCHOLAR_API_KEY",
            "S2_API_KEY",
            "semantic_scholar_api_key",
        ),
    )
    user_agent: str | None = Field(
        default=None,
        validation_alias=AliasChoices("CITEVET_USER_AGENT", "user_agent"),
        description="Overrides the default User-Agent header.",
    )
    cache_path: Path = Field(
        default_factory=default_cache_path,
        validation_alias=AliasChoices("CITEVET_CACHE_PATH", "cache_path"),
    )
    use_cache: bool = Field(
        default=True, validation_alias=AliasChoices("CITEVET_CACHE", "use_cache")
    )
    offline: bool = Field(
        default=False,
        validation_alias=AliasChoices("CITEVET_OFFLINE", "offline"),
        description="Answer only from the cache; never touch the network.",
    )
    timeout: float = Field(
        default=20.0, gt=0, validation_alias=AliasChoices("CITEVET_TIMEOUT", "timeout")
    )
    concurrency: int = Field(
        default=4,
        ge=1,
        le=16,
        validation_alias=AliasChoices("CITEVET_CONCURRENCY", "concurrency"),
        description="References checked at the same time. Each source still has its own limit.",
    )
    max_retry_wait: float = Field(
        default=60.0,
        ge=0,
        validation_alias=AliasChoices("CITEVET_MAX_RETRY_WAIT", "max_retry_wait"),
        description="Longest Retry-After (seconds) worth waiting for; longer means unavailable.",
    )
    lookup: Literal["full", "identifiers"] = Field(
        default="full",
        validation_alias=AliasChoices("CITEVET_LOOKUP", "lookup"),
        description=(
            "full: identifiers, then searches. identifiers: DOI, arXiv id and ISBN lookups only; "
            "entries without one are not searched (used to measure what searching adds)."
        ),
    )
    sources: Annotated[tuple[str, ...], NoDecode] = Field(
        default=ALL_SOURCES,
        validation_alias=AliasChoices("CITEVET_SOURCES", "sources"),
    )
    llm: bool = Field(
        default=False,
        validation_alias=AliasChoices("CITEVET_LLM", "llm"),
        description=(
            "Ask a language model on Groq to parse references the rules cannot. Off by default: "
            "when on, the reference strings (not the rest of the document) are sent to Groq."
        ),
    )
    groq_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("CITEVET_GROQ_API_KEY", "GROQ_API_KEY", "groq_api_key"),
    )
    max_llm_calls: int = Field(
        default=40,
        ge=0,
        validation_alias=AliasChoices("CITEVET_MAX_LLM_CALLS", "max_llm_calls"),
        description="Most language-model requests one run may send (cached answers are free).",
    )
    claims: bool = Field(
        default=False,
        validation_alias=AliasChoices("CITEVET_CLAIMS", "claims"),
        description=(
            "Check whether the abstract of each cited paper supports the sentences that cite "
            "it (LaTeX sources and PDFs). Off by default: when on, the citing sentences and "
            "the cited abstracts are sent to Groq."
        ),
    )
    max_claim_calls: int = Field(
        default=30,
        ge=0,
        validation_alias=AliasChoices("CITEVET_MAX_CLAIM_CALLS", "max_claim_calls"),
        description=(
            "Most language-model requests the claim check may send in one run (cached answers "
            "are free). Counted apart from max_llm_calls."
        ),
    )
    max_claim_sentences: int = Field(
        default=120,
        ge=0,
        validation_alias=AliasChoices("CITEVET_MAX_CLAIM_SENTENCES", "max_claim_sentences"),
        description=(
            "Most citing sentences checked in one document; a sentence that cites several "
            "works counts once for each."
        ),
    )

    @field_validator("sources", mode="before")
    @classmethod
    def _split_sources(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = [part.strip().lower() for part in value.split(",") if part.strip()]
        if isinstance(value, list | tuple):
            unknown = sorted(set(value) - set(ALL_SOURCES))
            if unknown:
                raise ValueError(
                    f"unknown source(s): {', '.join(unknown)}; choose from {', '.join(ALL_SOURCES)}"
                )
            return tuple(name for name in ALL_SOURCES if name in value)
        return value

    @property
    def http_user_agent(self) -> str:
        """The User-Agent header. The contact address is not part of it: only Crossref, which
        asks for one, receives it (as a ``mailto`` parameter)."""
        if self.user_agent:
            return self.user_agent
        return f"citevet/{__version__} (+{PROJECT_URL})"

    def source_enabled(self, name: str) -> bool:
        return name in self.sources


@dataclass(frozen=True, slots=True)
class BucketPolicy:
    """A token bucket: ``rate`` requests per second on average, at most ``burst`` back to back."""

    rate: float
    burst: int = 1


@dataclass(frozen=True, slots=True)
class SourcePolicy:
    """How politely to talk to one source.

    ``buckets`` maps bucket names (``crossref.search``, ``crossref.lookup``, or just the source
    name) to their rate. A request names its bucket; the source name is the part before the dot.
    ``concurrency`` caps requests in flight across all buckets of the source.

    Responses are cached for ``ttl_hit`` seconds when they are a 200 answer to a lookup, for
    ``ttl_search`` when they are a 200 answer to a search (which may lack a record that is
    indexed later), and for ``ttl_miss`` when they are a 404 or 410.
    """

    concurrency: int
    buckets: Mapping[str, BucketPolicy]
    timeout: float = 20.0
    max_retries: int = 3
    ttl_hit: int = 30 * DAY
    ttl_search: int = 2 * DAY
    ttl_miss: int = 2 * DAY
    extra_headers: Mapping[str, str] = field(default_factory=dict)

    def bucket(self, name: str) -> BucketPolicy:
        """The policy for ``name``, falling back to the bucket named after the source."""
        source = name.split(".", 1)[0]
        return self.buckets.get(name) or self.buckets[source]


def source_policies(settings: Settings) -> dict[str, SourcePolicy]:
    """Request policies for every source, adjusted for the credentials in ``settings``.

    Limits as documented by each provider in December 2026. Crossref gives a contact email three
    times the search rate and three concurrent requests; OpenAlex and Semantic Scholar keys raise
    their quotas.
    """
    polite = bool(settings.contact_email)
    openalex_key = settings.openalex_api_key is not None
    timeout = settings.timeout
    return {
        "crossref": SourcePolicy(
            concurrency=3 if polite else 1,
            buckets={
                "crossref": BucketPolicy(rate=10.0 if polite else 5.0),
                "crossref.lookup": BucketPolicy(rate=10.0 if polite else 5.0),
                "crossref.search": BucketPolicy(rate=3.0 if polite else 1.0),
            },
            timeout=timeout,
        ),
        "datacite": SourcePolicy(
            concurrency=2, buckets={"datacite": BucketPolicy(rate=5.0)}, timeout=timeout
        ),
        "doiorg": SourcePolicy(
            concurrency=2, buckets={"doiorg": BucketPolicy(rate=3.0)}, timeout=timeout
        ),
        "openalex": SourcePolicy(
            concurrency=3 if openalex_key else 2,
            buckets={
                "openalex": BucketPolicy(rate=10.0 if openalex_key else 5.0),
                "openalex.lookup": BucketPolicy(rate=10.0 if openalex_key else 5.0),
                "openalex.search": BucketPolicy(rate=5.0 if openalex_key else 2.0),
                "openalex.autocomplete": BucketPolicy(rate=5.0),
            },
            timeout=timeout,
        ),
        "semanticscholar": SourcePolicy(
            concurrency=1,
            buckets={"semanticscholar": BucketPolicy(rate=1.0)},
            timeout=timeout,
            max_retries=4,
        ),
        "arxiv": SourcePolicy(
            concurrency=1,
            buckets={"arxiv": BucketPolicy(rate=1 / 3)},
            timeout=max(timeout, 30.0),
            max_retries=4,
        ),
        "openlibrary": SourcePolicy(
            concurrency=1, buckets={"openlibrary": BucketPolicy(rate=1.0)}, timeout=timeout
        ),
        "dblp": SourcePolicy(
            concurrency=1,
            buckets={"dblp": BucketPolicy(rate=0.5)},
            timeout=timeout,
            max_retries=2,
            ttl_miss=1 * DAY,
        ),
    }
