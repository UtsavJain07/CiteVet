"""A small client for Groq's chat API that returns JSON of a given shape.

Only Groq is used for text from a user's document: its terms forbid training on inputs. Nothing
is sent unless language-model help is turned on (``Settings.llm``). Every answer is constrained
by a JSON schema in strict mode, so it always parses.

Requests go to ``openai/gpt-oss-20b`` and fall back to ``openai/gpt-oss-120b`` (or the other
way round) when a model is rate-limited, failing or timing out; on Groq each model has its own
quota. The client follows Groq's ``retry-after`` and ``x-ratelimit-*`` headers: it waits for the
per-minute token window when the next request would not fit, spaces requests to one model to
stay under 30 a minute, and gives up on a model that asks for a longer wait than
``Settings.max_retry_wait``. :mod:`citevet.llm.budget` caps the requests of a run and of a day;
:mod:`citevet.llm.cache` answers repeated questions from disk.

Keep ``max_tokens`` tight: Groq reserves it against the per-minute token limit when it admits a
request, and gpt-oss counts its reasoning as completion tokens. The client reserves the same
(``max_tokens`` and an estimate of the prompt) against the tokens the headers say are left, from
the moment a request is sent until its answer arrives, so that concurrent requests cannot
together overrun the window.

The API key travels only in the ``Authorization`` header and is never logged. A key that an HTTP
header cannot carry (anything but printable ASCII) makes the language model unavailable for the
run before anything is sent. Prompts and answers hold text from the user's document, so they
are not logged either; debug logs give sizes, token counts and timings.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

import httpx

from citevet.config import Settings
from citevet.errors import CiteVetError, LLMUnavailable
from citevet.llm.budget import LLMBudget
from citevet.llm.cache import LLMCache, cache_key
from citevet.net.retry import backoff_delay, parse_retry_after

__all__ = [
    "DEFAULT_MODEL",
    "FALLBACK_MODEL",
    "GROQ_CHAT_URL",
    "MODELS",
    "GroqClient",
    "LLMBadResponse",
    "LLMCall",
    "LLMStats",
    "parse_duration",
]

logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
FALLBACK_MODEL = "openai/gpt-oss-120b"
MODELS: tuple[str, ...] = (DEFAULT_MODEL, FALLBACK_MODEL)
"""Groq's production models on the free tier, each the other's fallback."""
PREFERRED_WAIT = 20.0
"""Seconds worth waiting for the requested model before its fallback is asked instead."""

_MIN_INTERVAL = 60 / 30
"""Seconds between two requests to one model: Groq's free tier allows 30 a minute."""
_MAX_ATTEMPTS = 4
_MIN_TIMEOUT = 30.0
_CONNECT_TIMEOUT = 10.0
_CHARS_PER_TOKEN = 3.0
"""A low estimate, so the token count of a prompt is overestimated rather than under."""
_PROMPT_OVERHEAD = 200
"""Tokens Groq wraps around the messages and the schema for gpt-oss (about 190 measured)."""
_ERROR_CODE_RE = re.compile(r"[\w.-]{1,60}")
_KEY_RE = re.compile(r"[\x21-\x7e]+")
"""What an API key may hold: printable ASCII without spaces, as an HTTP header requires."""


class LLMBadResponse(LLMUnavailable):
    """The model answered, but the answer cannot be used: cut off, not JSON, or refused.

    ``truncated`` is set when the answer hit ``max_tokens``: the same request would be cut off
    again, but a smaller one may fit.
    """

    def __init__(self, message: str, *, truncated: bool = False) -> None:
        super().__init__(message)
        self.truncated = truncated


@dataclass(frozen=True, slots=True)
class LLMCall:
    """One request to the language model, or one answer taken from the cache."""

    model: str
    outcome: str
    """``answered``, ``cached``, ``unusable`` (an answer that could not be used),
    ``rate_limited``, ``server_error``, ``timed_out``, ``failed`` (no connection) or
    ``refused`` (key or model refused)."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    """Including the reasoning tokens."""
    reasoning_tokens: int = 0
    elapsed_ms: int = 0

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class LLMStats:
    """What a client has used so far."""

    requests: int = 0
    """Requests sent to Groq, whatever their outcome (cache hits not included)."""
    answered: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    unavailable: str | None = None
    """Why the language model could not be used for the rest of the run, if so."""

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(slots=True)
class _ModelState:
    """What the rate-limit headers and failures say about one model."""

    paused_until: float = 0.0
    next_send: float = 0.0
    tokens_left: int | None = None
    tokens_reset_at: float = 0.0
    reserved: int = 0
    """Tokens reserved by requests sent and not answered yet, which the last headers may not
    count."""
    requests_left: int | None = None
    requests_reset_at: float = 0.0
    out: str | None = None
    """Why the model cannot be used for the rest of the run."""

    def ready_at(self, now: float, tokens: int) -> float:
        """When a request reserving ``tokens`` may be sent."""
        ready = max(self.paused_until, self.next_send)
        if (
            self.tokens_left is not None
            and self.tokens_left - self.reserved < tokens
            and self.tokens_reset_at > now
        ):
            ready = max(ready, self.tokens_reset_at)
        if self.requests_left == 0 and self.requests_reset_at > now:
            ready = max(ready, self.requests_reset_at)
        return ready


@dataclass(frozen=True, slots=True)
class _Usage:
    prompt: int = 0
    completion: int = 0
    reasoning: int = 0


class GroqClient:
    """Asks Groq's models for JSON answers within the run's and the day's budget.

    One client serves a whole run; use it as an async context manager or call :meth:`aclose`.
    Calls may run concurrently: choosing a model, waiting for its rate limit and counting the
    request against the budget happen one call at a time.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        budget: LLMBudget | None = None,
        cache: LLMCache | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self._settings = settings
        self._budget = (
            budget if budget is not None else LLMBudget(None, max_calls=settings.max_llm_calls)
        )
        self._cache = cache
        self._owned: list[LLMBudget | LLMCache] = []
        self._clock = clock
        self._sleep = sleep
        self._rng = rng
        self._max_wait = settings.max_retry_wait
        self._states: dict[str, _ModelState] = {}
        self._history: list[LLMCall] = []
        self._unavailable: str | None = None
        self._lock = asyncio.Lock()
        self._client = httpx.AsyncClient(
            transport=transport,
            follow_redirects=False,
            headers={"User-Agent": settings.http_user_agent},
            timeout=httpx.Timeout(
                max(settings.timeout, _MIN_TIMEOUT), connect=min(_CONNECT_TIMEOUT, settings.timeout)
            ),
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """A client with the budget and the answer cache next to the HTTP cache."""
        budget = LLMBudget.from_settings(settings)
        cache = LLMCache.from_settings(settings)
        client = cls(settings, budget=budget, cache=cache)
        client._owned = [budget] if cache is None else [budget, cache]
        return client

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the connection pool, and the budget and cache files this client opened."""
        await self._client.aclose()
        for owned in self._owned:
            owned.close()
        self._owned = []

    @property
    def unavailable_reason(self) -> str | None:
        """Why no request will be sent for the rest of the run, or ``None``."""
        return self._unavailable

    @property
    def history(self) -> tuple[LLMCall, ...]:
        """Every request sent and every answer taken from the cache, in order."""
        return tuple(self._history)

    def stats(self) -> LLMStats:
        """Totals over :attr:`history`."""
        sent = [call for call in self._history if call.outcome != "cached"]
        return LLMStats(
            requests=len(sent),
            answered=sum(call.outcome == "answered" for call in sent),
            cache_hits=len(self._history) - len(sent),
            prompt_tokens=sum(call.prompt_tokens for call in sent),
            completion_tokens=sum(call.completion_tokens for call in sent),
            reasoning_tokens=sum(call.reasoning_tokens for call in sent),
            unavailable=self._unavailable,
        )

    async def complete_json(
        self,
        model: str,
        system: str,
        user: str,
        schema: Mapping[str, Any],
        *,
        max_tokens: int,
        reasoning_effort: str = "low",
        schema_name: str = "answer",
        prefer_model: bool = False,
    ) -> dict[str, Any]:
        """Ask ``model`` (falling back to the other model) and return its JSON answer.

        By default the request goes to whichever model can take it soonest, which spreads load
        over both free quotas. With ``prefer_model`` it waits briefly for ``model`` instead (see
        :meth:`_choose`), for callers that need answers from one model, such as a judge.

        The answer follows ``schema`` (strict structured output). ``max_tokens`` caps the answer,
        reasoning included. A cached answer from either model is returned without a request.

        Raises :class:`~citevet.errors.LLMUnavailable` when no answer can be had: help is off,
        no key is set, the run is offline and nothing is cached, a budget is used up, Groq
        refuses the key, rate-limits for longer than ``Settings.max_retry_wait`` or keeps
        failing. Raises :class:`LLMBadResponse` (a subclass) when an answer came back unusable.
        """
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if not self._settings.llm:
            raise LLMUnavailable("language-model help is off (turn it on with --llm)")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        order = _order(model)
        cached = self._cached(order, messages, schema)
        if cached is not None:
            return cached
        self._check_usable()
        request: dict[str, Any] = {
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": dict(schema)},
            },
            "max_completion_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
        }
        reserved = _estimate_prompt_tokens(messages, schema) + max_tokens
        logger.debug(
            "asking %s: %d prompt characters, at most %d answer tokens",
            model,
            len(system) + len(user),
            max_tokens,
        )
        problem = "no model could take the request"
        for attempt in range(_MAX_ATTEMPTS):
            target = await self._next_model(order, reserved, prefer_model)
            try:
                outcome = await self._send(target, request, max_tokens, attempt)
            finally:
                state = self._state(target)
                state.reserved = max(0, state.reserved - reserved)
            if isinstance(outcome, dict):
                self._store(target, messages, schema, outcome)
                return outcome
            problem = outcome
        raise LLMUnavailable(f"no answer from Groq after {_MAX_ATTEMPTS} attempts ({problem})")

    # --- choosing and pacing --------------------------------------------------------------

    def _check_usable(self) -> None:
        if self._unavailable is not None:
            raise LLMUnavailable(self._unavailable)
        if self._settings.offline:
            raise LLMUnavailable("offline, and the answer is not cached")
        key = self._settings.groq_api_key
        secret = key.get_secret_value().strip() if key is not None else ""
        if not secret:
            raise self._disable("no Groq API key is set (GROQ_API_KEY)")
        if _KEY_RE.fullmatch(secret) is None:
            # Never quoted: the message would show the key.
            raise self._disable(
                "the Groq API key (GROQ_API_KEY) holds characters other than printable ASCII, "
                "such as a typographic quote or a space; copy it again from the Groq console"
            )

    async def _next_model(
        self, order: Sequence[str], reserved: int, prefer_model: bool = False
    ) -> str:
        """The model to ask next, once its rate limits allow, with the request counted and its
        ``reserved`` tokens held against the model's window until :meth:`complete_json` releases
        them."""
        async with self._lock:
            while True:
                refusal = self._budget.run_refusal()
                if refusal is not None:
                    raise self._disable(refusal)
                choice = self._choose(order, reserved, prefer_model=prefer_model)
                if choice is None:
                    raise LLMUnavailable(self._why_no_model(order))
                model, ready = choice
                wait = ready - self._clock()
                if wait > self._max_wait:
                    raise LLMUnavailable(
                        f"Groq's rate limits ask for a {wait:.0f} s wait, longer than "
                        f"{self._max_wait:.0f} s"
                    )
                if wait > 0:
                    logger.debug("waiting %.1f s for %s's rate limit", wait, model)
                    await self._sleep(wait)
                try:
                    self._budget.acquire(model)
                except LLMUnavailable as exc:
                    # Another run on this machine may have used up the model's day meanwhile.
                    self._state(model).out = str(exc)
                    continue
                state = self._state(model)
                state.next_send = self._clock() + _MIN_INTERVAL
                state.reserved += reserved
                return model

    def _choose(
        self, order: Sequence[str], reserved: int, *, prefer_model: bool = False
    ) -> tuple[str, float] | None:
        """The model to ask and when: by default the usable model that can be asked soonest
        (the earlier in ``order`` on a tie).

        With ``prefer_model``, the first usable model in ``order`` (the one asked for) is kept
        while only its pacing delays it, by at most :data:`PREFERRED_WAIT` seconds more than a
        fallback would take. A model paused after a failure always hands over.
        """
        now = self._clock()
        usable: list[tuple[str, float]] = []
        for model in order:
            state = self._state(model)
            if state.out is not None or self._budget.model_refusal(model) is not None:
                continue
            usable.append((model, state.ready_at(now, reserved)))
        if not usable:
            return None
        preferred = usable[0]
        soonest = min(usable, key=lambda choice: choice[1])
        if not prefer_model or self._state(preferred[0]).paused_until > now:
            # Paused after a failure (rate limit, overload, timeout): hand over at once.
            return soonest
        # Compare waits from now: an idle model's ready time lies in the past.
        extra_wait = max(0.0, preferred[1] - now) - max(0.0, soonest[1] - now)
        return preferred if extra_wait <= PREFERRED_WAIT else soonest

    def _why_no_model(self, order: Sequence[str]) -> str:
        reasons = [
            f"{model}: {self._state(model).out or self._budget.model_refusal(model)}"
            for model in order
        ]
        return "no model can be used (" + "; ".join(reasons) + ")"

    def _state(self, model: str) -> _ModelState:
        state = self._states.get(model)
        if state is None:
            state = self._states[model] = _ModelState()
        return state

    # --- sending ----------------------------------------------------------------------------

    async def _send(
        self, model: str, request: Mapping[str, Any], max_tokens: int, attempt: int
    ) -> dict[str, Any] | str:
        """Send once. Returns the answer, or why there is none yet (another attempt may help)."""
        started = self._clock()
        try:
            response = await self._client.post(
                GROQ_CHAT_URL, json={"model": model, **request}, headers=self._auth()
            )
        except httpx.TimeoutException:
            self._back_off(model, attempt)
            self._record(model, "timed_out", started)
            return f"{model} timed out"
        except httpx.HTTPError as exc:
            self._back_off(model, attempt)
            self._record(model, "failed", started)
            return f"connection to Groq failed ({type(exc).__name__})"
        self._note_limits(model, response.headers)
        status = response.status_code
        logger.debug("%s -> HTTP %d in %d ms", model, status, self._elapsed_ms(started))
        if status == 200:
            return self._answer(model, response, max_tokens, started)
        code = _error_code(response)
        if status == 429:
            self._rate_limited(model, response, attempt)
            self._record(model, "rate_limited", started)
            return f"{model} is rate-limited"
        if status in (401, 403):
            self._record(model, "refused", started)
            raise self._disable(f"Groq refused the API key (HTTP {status})")
        if status == 404:
            self._state(model).out = "not available to this API key"
            self._record(model, "refused", started)
            return f"{model} is not available (HTTP 404)"
        if status >= 500:
            self._back_off(model, attempt)
            self._record(model, "server_error", started)
            return f"HTTP {status}"
        self._record(model, "unusable", started)
        detail = f", {code}" if code else ""
        raise LLMBadResponse(f"Groq refused the request (HTTP {status}{detail})")

    def _auth(self) -> dict[str, str]:
        key = self._settings.groq_api_key
        secret = key.get_secret_value().strip() if key is not None else ""
        return {"Authorization": f"Bearer {secret}"}

    def _answer(
        self, model: str, response: httpx.Response, max_tokens: int, started: float
    ) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError:
            self._record(model, "unusable", started)
            raise LLMBadResponse("Groq's response is not JSON") from None
        usage = _usage(data)
        self._budget.add_tokens(model, usage.prompt + usage.completion)
        choice = _first_choice(data)
        truncated = choice is not None and choice.get("finish_reason") == "length"
        message = choice.get("message") if choice is not None else None
        content = message.get("content") if isinstance(message, dict) else None
        answer = None if truncated else _json_object(content)
        self._record(model, "unusable" if answer is None else "answered", started, usage)
        logger.debug(
            "%s used %d prompt and %d answer tokens (%d reasoning)",
            model,
            usage.prompt,
            usage.completion,
            usage.reasoning,
        )
        if truncated:
            raise LLMBadResponse(f"the answer was cut off at {max_tokens} tokens", truncated=True)
        if answer is None:
            raise LLMBadResponse("the answer is not a JSON object")
        return answer

    def _rate_limited(self, model: str, response: httpx.Response, attempt: int) -> None:
        state = self._state(model)
        wait = parse_retry_after(response.headers.get("retry-after"))
        if wait is None:
            wait = backoff_delay(attempt, rng=self._rng)
        # A pause, not an exclusion: a long run may use the model again once it is over.
        state.paused_until = max(state.paused_until, self._clock() + wait)
        if wait > self._max_wait:
            logger.info("%s is rate-limited for %.0f s; trying the other model", model, wait)

    def _back_off(self, model: str, attempt: int) -> None:
        state = self._state(model)
        state.paused_until = self._clock() + backoff_delay(attempt, rng=self._rng)

    def _note_limits(self, model: str, headers: httpx.Headers) -> None:
        state = self._state(model)
        now = self._clock()
        tokens_left = _int(headers.get("x-ratelimit-remaining-tokens"))
        if tokens_left is not None:
            state.tokens_left = tokens_left
            state.tokens_reset_at = now + (
                parse_duration(headers.get("x-ratelimit-reset-tokens")) or 0
            )
        requests_left = _int(headers.get("x-ratelimit-remaining-requests"))
        if requests_left is not None:
            state.requests_left = requests_left
            reset = parse_duration(headers.get("x-ratelimit-reset-requests")) or 0
            state.requests_reset_at = now + reset
        if tokens_left is not None or requests_left is not None:
            logger.debug(
                "%s: %s tokens left this minute, %s requests left today",
                model,
                tokens_left,
                requests_left,
            )

    # --- bookkeeping --------------------------------------------------------------------------

    def _disable(self, reason: str) -> LLMUnavailable:
        """Stop sending requests for the rest of the run; returns the error to raise."""
        if self._unavailable is None:
            self._unavailable = reason
            logger.warning("language-model help unavailable for the rest of the run: %s", reason)
        return LLMUnavailable(self._unavailable)

    def _record(
        self, model: str, outcome: str, started: float, usage: _Usage | None = None
    ) -> None:
        used = usage or _Usage()
        self._history.append(
            LLMCall(
                model=model,
                outcome=outcome,
                prompt_tokens=used.prompt,
                completion_tokens=used.completion,
                reasoning_tokens=used.reasoning,
                elapsed_ms=self._elapsed_ms(started),
            )
        )

    def _elapsed_ms(self, started: float) -> int:
        return max(0, round((self._clock() - started) * 1000))

    def _cached(
        self,
        order: Sequence[str],
        messages: Sequence[Mapping[str, str]],
        schema: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        if self._cache is None:
            return None
        for model in order:
            try:
                answer = self._cache.get(cache_key(model, messages, schema))
            except CiteVetError as exc:
                self._drop_cache(exc)
                return None
            if answer is not None:
                self._history.append(LLMCall(model=model, outcome="cached"))
                logger.debug("answer from %s taken from the cache", model)
                return answer
        return None

    def _store(
        self,
        model: str,
        messages: Sequence[Mapping[str, str]],
        schema: Mapping[str, Any],
        answer: Mapping[str, Any],
    ) -> None:
        if self._cache is None:
            return
        try:
            self._cache.put(cache_key(model, messages, schema), model, answer)
        except CiteVetError as exc:
            self._drop_cache(exc)

    def _drop_cache(self, exc: CiteVetError) -> None:
        logger.warning("language-model answer cache disabled for the rest of the run: %s", exc)
        self._cache = None


def _order(model: str) -> tuple[str, ...]:
    """``model`` first, then the other known model; an unknown model has no fallback."""
    if model not in MODELS:
        return (model,)
    return (model, *(other for other in MODELS if other != model))


def _estimate_prompt_tokens(
    messages: Sequence[Mapping[str, str]], schema: Mapping[str, Any]
) -> int:
    characters = sum(len(message["content"]) for message in messages) + len(json.dumps(schema))
    return int(characters / _CHARS_PER_TOKEN) + _PROMPT_OVERHEAD


_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_DURATION_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def parse_duration(text: str | None) -> float | None:
    """Seconds in a Groq rate-limit duration: ``"1m26.4s"`` → 86.4, ``"960ms"`` → 0.96."""
    if not text:
        return None
    value = text.strip()
    parts = _DURATION_PART_RE.findall(value)
    if not parts or "".join(number + unit for number, unit in parts) != value:
        return None
    return sum(float(number) * _DURATION_UNITS[unit] for number, unit in parts)


def _int(value: Any) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _error_code(response: httpx.Response) -> str:
    """Groq's error code (``rate_limit_exceeded``, ``json_validate_failed``...), never the
    message, which may quote the request."""
    try:
        error = response.json().get("error", {})
    except (ValueError, AttributeError):
        return ""
    if not isinstance(error, dict):
        return ""
    for name in ("code", "type"):
        value = error.get(name)
        if isinstance(value, str) and _ERROR_CODE_RE.fullmatch(value):
            return value
    return ""


def _usage(data: Any) -> _Usage:
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return _Usage()
    details = usage.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return _Usage(
        prompt=_int(usage.get("prompt_tokens")) or 0,
        completion=_int(usage.get("completion_tokens")) or 0,
        reasoning=_int(reasoning) or 0,
    )


def _first_choice(data: Any) -> dict[str, Any] | None:
    choices = data.get("choices") if isinstance(data, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return choices[0]
    return None


def _json_object(content: Any) -> dict[str, Any] | None:
    if not isinstance(content, str):
        return None
    try:
        answer = json.loads(content)
    except ValueError:
        return None
    return answer if isinstance(answer, dict) else None
