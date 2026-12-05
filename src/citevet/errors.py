"""Exception types raised by CiteVet."""

from __future__ import annotations


class CiteVetError(Exception):
    """Base class for every error CiteVet raises on purpose."""


class InputError(CiteVetError):
    """The input could not be read or contains nothing to check."""


class SourceError(CiteVetError):
    """A source did not answer: network error, timeout, 5xx, or rate limiting after retries."""

    def __init__(self, source: str, message: str) -> None:
        super().__init__(f"{source}: {message}")
        self.source = source
        self.message = message


class SourceUnavailable(SourceError):
    """A source cannot be used right now.

    Raised when its circuit breaker is open, it answered with a bot-check page, the run is offline
    and the response is not cached, a credential was rejected, or a daily quota is exhausted.
    """


class LLMUnavailable(CiteVetError):
    """The language model could not give an answer, and the run carries on without it.

    Raised when language-model help is turned off or has no API key, a call or token budget is
    used up, the provider refuses the key, rate-limits for longer than is worth waiting, keeps
    failing, or answers with something that cannot be used.
    """
