"""A scripted stand-in for Groq's chat API, served through ``httpx.MockTransport``."""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx
from pydantic import SecretStr
from unit.net.fake_time import FakeTime

from citevet.config import Settings
from citevet.llm.budget import LLMBudget
from citevet.llm.cache import LLMCache
from citevet.llm.client import DEFAULT_MODEL, GROQ_CHAT_URL, GroqClient

TEST_KEY = "gsk_test_0123456789abcdefghijklmnop"
"""Not a real key; it only has to be recognisable if it ever leaked into a log."""

Reply = httpx.Response | Exception | Callable[[dict[str, Any]], httpx.Response]


def completion(
    answer: Mapping[str, Any] | str,
    *,
    model: str = DEFAULT_MODEL,
    prompt_tokens: int = 300,
    completion_tokens: int = 150,
    reasoning_tokens: int = 40,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    """A chat completion body as Groq returns it, with ``answer`` as the message content."""
    content = answer if isinstance(answer, str) else json.dumps(answer)
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"content": content, "reasoning": "Plan."},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


def ok(
    answer: Mapping[str, Any] | str,
    *,
    headers: Mapping[str, str] | None = None,
    **usage: Any,
) -> httpx.Response:
    return httpx.Response(200, json=completion(answer, **usage), headers=headers)


def error(status: int, code: str, *, headers: Mapping[str, str] | None = None) -> httpx.Response:
    """An error body in Groq's shape; the message quotes the request, as real ones may."""
    body = {"error": {"message": "QUOTED-REQUEST-TEXT", "type": "invalid_request_error"}}
    body["error"]["code"] = code
    return httpx.Response(status, json=body, headers=headers)


def rate_limited(retry_after: str = "2") -> httpx.Response:
    return error(429, "rate_limit_exceeded", headers={"retry-after": retry_after})


@dataclass
class FakeGroq:
    """Answers each request with the next scripted reply and records every request.

    A reply is a response, an exception to raise (a transport failure), or a function of the
    request body. A request with no reply left fails the test.
    """

    replies: list[Reply] = field(default_factory=list)
    bodies: list[dict[str, Any]] = field(default_factory=list)
    headers: list[httpx.Headers] = field(default_factory=list)

    def add(self, *replies: Reply) -> None:
        self.replies.extend(replies)

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == GROQ_CHAT_URL
        body = json.loads(request.content)
        self.bodies.append(body)
        self.headers.append(request.headers)
        if not self.replies:
            raise AssertionError("unexpected request to the language model")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        return reply(body)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    @property
    def models(self) -> list[str]:
        return [body["model"] for body in self.bodies]

    def user_messages(self) -> list[str]:
        return [str(body["messages"][1]["content"]) for body in self.bodies]


def llm_settings(settings: Settings, **changes: Any) -> Settings:
    """``settings`` with language-model help on and a test key."""
    values: dict[str, Any] = {"llm": True, "groq_api_key": SecretStr(TEST_KEY)}
    values.update(changes)
    return settings.model_copy(update=values)


def make_client(
    settings: Settings,
    fake: FakeGroq,
    *,
    clock: FakeTime | None = None,
    budget: LLMBudget | None = None,
    cache: LLMCache | None = None,
) -> GroqClient:
    time = clock or FakeTime()
    return GroqClient(
        settings,
        budget=budget,
        cache=cache,
        transport=fake.transport,
        clock=time,
        sleep=time.sleep,
        rng=random.Random(7),
    )
