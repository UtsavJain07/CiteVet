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
