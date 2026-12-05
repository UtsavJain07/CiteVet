from __future__ import annotations

import asyncio
import logging
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from unit.llm.groq_fake import (
    TEST_KEY,
    FakeGroq,
    error,
    llm_settings,
    make_client,
    ok,
    rate_limited,
)
from unit.net.fake_time import FakeTime

from citevet.config import Settings
from citevet.errors import LLMUnavailable
from citevet.extract.llm_parse import parse_batch
from citevet.llm.budget import LLMBudget
from citevet.llm.cache import LLMCache
from citevet.llm.client import (
    DEFAULT_MODEL,
    FALLBACK_MODEL,
    GroqClient,
    LLMBadResponse,
    parse_duration,
)
from citevet.llm.schemas import strict_object

SCHEMA = strict_object({"year": {"type": ["integer", "null"]}})
SYSTEM = "Return the year printed in the reference."
USER = "Vaswani A, Shazeer N. Attention is all you need. NeurIPS 2017. PRIVATE-PROMPT-MARKER"
ANSWER = {"year": 2017}


@pytest.fixture
def on(settings: Settings) -> Settings:
    return llm_settings(settings)


async def ask(client: GroqClient, model: str = DEFAULT_MODEL, **kwargs: Any) -> dict[str, Any]:
    return await client.complete_json(model, SYSTEM, USER, SCHEMA, max_tokens=300, **kwargs)


async def test_request_uses_a_strict_schema_tight_limits_and_the_key_header(on: Settings) -> None:
    fake = FakeGroq([ok(ANSWER)])
    async with make_client(on, fake) as client:
        answer = await ask(client, schema_name="year_answer")
    assert answer == ANSWER
    body = fake.bodies[0]
    assert body["model"] == DEFAULT_MODEL
    assert body["messages"] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER},
    ]
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "year_answer", "strict": True, "schema": SCHEMA},
    }
    assert body["max_completion_tokens"] == 300
    assert body["reasoning_effort"] == "low"
    assert "temperature" not in body
    assert fake.headers[0]["authorization"] == f"Bearer {TEST_KEY}"
    assert fake.headers[0]["user-agent"] == "citevet-tests"


async def test_usage_goes_into_the_history_the_stats_and_the_budget(on: Settings) -> None:
    fake = FakeGroq([ok(ANSWER, prompt_tokens=420, completion_tokens=180, reasoning_tokens=60)])
    budget = LLMBudget(None, max_calls=5)
    async with make_client(on, fake, budget=budget) as client:
        await ask(client)
        stats = client.stats()
        history = client.history
    assert stats.requests == 1
    assert stats.answered == 1
    assert stats.cache_hits == 0
    assert (stats.prompt_tokens, stats.completion_tokens, stats.reasoning_tokens) == (420, 180, 60)
    assert stats.tokens == 600
    assert history[0].model == DEFAULT_MODEL
    assert history[0].outcome == "answered"
    assert budget.run.requests == 1
    assert budget.run.tokens == 600
    assert budget.today(DEFAULT_MODEL).tokens == 600


@pytest.mark.parametrize(
    "failure",
    [
        rate_limited("2"),
        error(503, "service_unavailable"),
        httpx.ReadTimeout("timed out"),
        httpx.ConnectError("connection refused"),
    ],
    ids=["429", "503", "timeout", "connect"],
)
async def test_a_failing_model_hands_over_to_the_other_at_once(
    on: Settings, failure: httpx.Response | Exception
) -> None:
    fake = FakeGroq([failure, ok(ANSWER)])
    time = FakeTime()
    async with make_client(on, fake, clock=time) as client:
        assert await ask(client) == ANSWER
        outcomes = [call.outcome for call in client.history]
    assert fake.models == [DEFAULT_MODEL, FALLBACK_MODEL]
    assert time.sleeps == []
    assert outcomes[-1] == "answered"


async def test_the_larger_model_falls_back_to_the_smaller_one(on: Settings) -> None:
    fake = FakeGroq([rate_limited("5"), ok(ANSWER)])
    async with make_client(on, fake) as client:
        await ask(client, model=FALLBACK_MODEL)
    assert fake.models == [FALLBACK_MODEL, DEFAULT_MODEL]


async def test_when_both_models_are_limited_the_shorter_retry_after_is_waited(
    on: Settings,
) -> None:
    fake = FakeGroq([rate_limited("3"), rate_limited("5"), ok(ANSWER)])
    time = FakeTime()
    async with make_client(on, fake, clock=time) as client:
        assert await ask(client) == ANSWER
    assert fake.models == [DEFAULT_MODEL, FALLBACK_MODEL, DEFAULT_MODEL]
    assert sum(time.sleeps) == pytest.approx(3.0)


async def test_a_retry_after_longer_than_the_wait_limit_gives_up_without_waiting(
    on: Settings,
) -> None:
    fake = FakeGroq([rate_limited("600"), rate_limited("900")])
    time = FakeTime()
    async with make_client(on, fake, clock=time) as client:
        with pytest.raises(LLMUnavailable):
            await ask(client)
        with pytest.raises(LLMUnavailable):
            await ask(client)
    assert len(fake.bodies) == 2
    assert time.sleeps == []


async def test_a_model_keeps_failing_until_the_attempts_run_out(on: Settings) -> None:
    fake = FakeGroq([error(503, "service_unavailable")] * 4)
    async with make_client(on, fake) as client:
        with pytest.raises(LLMUnavailable, match="after 4 attempts"):
            await ask(client)
    assert len(fake.bodies) == 4


async def test_an_exhausted_token_window_is_waited_out(on: Settings) -> None:
    window = {"x-ratelimit-remaining-tokens": "120", "x-ratelimit-reset-tokens": "7.5s"}
    slower = {"x-ratelimit-remaining-tokens": "90", "x-ratelimit-reset-tokens": "9s"}
    fake = FakeGroq([ok(ANSWER, headers=window), ok(ANSWER, headers=slower), ok(ANSWER)])
    time = FakeTime()
    async with make_client(on, fake, clock=time) as client:
        for _ in range(3):
            await ask(client)
    # The second request goes to the other model; the third must wait for a window to reopen.
    assert fake.models == [DEFAULT_MODEL, FALLBACK_MODEL, DEFAULT_MODEL]
    assert sum(time.sleeps) == pytest.approx(7.5)


async def test_requests_to_one_model_are_at_least_two_seconds_apart(on: Settings) -> None:
    fake = FakeGroq([ok(ANSWER)] * 4)
    time = FakeTime()
    sent: list[tuple[str, float]] = []
    fake_handle = fake.handle

    def record(request: httpx.Request) -> httpx.Response:
        response = fake_handle(request)
        sent.append((fake.models[-1], time.now))
        return response

    client = GroqClient(
        on,
        transport=httpx.MockTransport(record),
        clock=time,
        sleep=time.sleep,
    )
    async with client:
        await asyncio.gather(*(ask(client) for _ in range(4)))
    for model in (DEFAULT_MODEL, FALLBACK_MODEL):
        moments = [moment for name, moment in sent if name == model]
        assert all(b - a >= 2.0 for a, b in pairwise(moments))
    assert len(sent) == 4


async def test_a_refused_key_stops_every_later_request(on: Settings) -> None:
    fake = FakeGroq([error(401, "invalid_api_key")])
    async with make_client(on, fake) as client:
        with pytest.raises(LLMUnavailable, match="refused the API key"):
            await ask(client)
        with pytest.raises(LLMUnavailable):
            await ask(client)
        assert client.unavailable_reason is not None
        assert client.stats().unavailable == client.unavailable_reason
    assert len(fake.bodies) == 1


async def test_a_model_the_key_cannot_use_is_skipped_for_the_rest_of_the_run(
    on: Settings,
) -> None:
    fake = FakeGroq([error(404, "model_not_found"), ok(ANSWER), ok(ANSWER)])
    async with make_client(on, fake) as client:
        await ask(client)
        await ask(client)
    assert fake.models == [DEFAULT_MODEL, FALLBACK_MODEL, FALLBACK_MODEL]


async def test_a_refused_request_is_not_retried_and_its_message_is_not_repeated(
    on: Settings,
) -> None:
    fake = FakeGroq([error(400, "json_validate_failed")])
    async with make_client(on, fake) as client:
        with pytest.raises(LLMBadResponse) as caught:
            await ask(client)
    assert "json_validate_failed" in str(caught.value)
    assert "QUOTED-REQUEST-TEXT" not in str(caught.value)
    assert not caught.value.truncated
    assert len(fake.bodies) == 1


async def test_an_answer_cut_off_at_the_token_limit_is_reported_as_truncated(
    on: Settings,
) -> None:
    fake = FakeGroq([ok('{"year": 20', finish_reason="length", completion_tokens=300)])
    budget = LLMBudget(None, max_calls=5)
    async with make_client(on, fake, budget=budget) as client:
        with pytest.raises(LLMBadResponse) as caught:
            await ask(client)
        outcome = client.history[-1].outcome
    assert caught.value.truncated
    assert outcome == "unusable"
    assert budget.run.tokens == 600


@pytest.mark.parametrize("content", ["[2017]", "not json", ""])
async def test_an_answer_that_is_not_a_json_object_is_unusable(on: Settings, content: str) -> None:
    fake = FakeGroq([ok(content)])
    async with make_client(on, fake) as client:
        with pytest.raises(LLMBadResponse, match="not a JSON object"):
            await ask(client)


async def test_a_repeated_question_is_answered_from_the_cache(on: Settings, tmp_path: Path) -> None:
    fake = FakeGroq([ok(ANSWER)])
    cache = LLMCache(tmp_path / "llm.sqlite3")
    budget = LLMBudget(None, max_calls=5)
    async with make_client(on, fake, cache=cache, budget=budget) as client:
        first = await ask(client)
        second = await ask(client)
        stats = client.stats()
    cache.close()
    assert first == second == ANSWER
    assert len(fake.bodies) == 1
    assert stats.requests == 1
    assert stats.cache_hits == 1
    assert budget.run.requests == 1


async def test_an_answer_cached_from_the_fallback_model_serves_the_default_one(
    on: Settings, tmp_path: Path
) -> None:
    fake = FakeGroq([rate_limited("2"), ok(ANSWER)])
    cache = LLMCache(tmp_path / "llm.sqlite3")
    async with make_client(on, fake, cache=cache) as client:
        await ask(client)
        assert await ask(client) == ANSWER
        assert client.history[-1].model == FALLBACK_MODEL
        assert client.history[-1].outcome == "cached"
    cache.close()
    assert len(fake.bodies) == 2


async def test_the_run_limit_stops_requests_before_they_are_sent(settings: Settings) -> None:
    on = llm_settings(settings, max_llm_calls=1)
    fake = FakeGroq([ok(ANSWER)])
    async with make_client(on, fake) as client:
        await ask(client)
        with pytest.raises(LLMUnavailable, match="limit of 1"):
            await client.complete_json(
                DEFAULT_MODEL, SYSTEM, "another question", SCHEMA, max_tokens=300
            )
        assert client.unavailable_reason is not None
    assert len(fake.bodies) == 1


async def test_a_daily_limit_moves_to_the_other_model_then_stops(
    on: Settings, tmp_path: Path
) -> None:
    budget = LLMBudget(tmp_path / "usage.sqlite3", max_calls=10, daily_requests=1)
    fake = FakeGroq([ok(ANSWER), ok(ANSWER)])
    async with make_client(on, fake, budget=budget) as client:
        for question in ("first", "second"):
            await client.complete_json(DEFAULT_MODEL, SYSTEM, question, SCHEMA, max_tokens=300)
        with pytest.raises(LLMUnavailable, match="today's 1 requests"):
            await client.complete_json(DEFAULT_MODEL, SYSTEM, "third", SCHEMA, max_tokens=300)
    budget.close()
    assert fake.models == [DEFAULT_MODEL, FALLBACK_MODEL]


async def test_nothing_is_sent_when_help_is_off(settings: Settings) -> None:
    fake = FakeGroq()
    off = llm_settings(settings, llm=False)
    async with make_client(off, fake) as client:
        with pytest.raises(LLMUnavailable, match="off"):
            await ask(client)
    assert fake.bodies == []


@pytest.mark.parametrize("key", [None, SecretStr("  ")])
async def test_nothing_is_sent_without_a_key(settings: Settings, key: SecretStr | None) -> None:
    fake = FakeGroq()
    async with make_client(llm_settings(settings, groq_api_key=key), fake) as client:
        with pytest.raises(LLMUnavailable, match="GROQ_API_KEY"):
            await ask(client)
        assert client.unavailable_reason is not None
    assert fake.bodies == []


async def test_offline_runs_use_cached_answers_only(settings: Settings, tmp_path: Path) -> None:
    cache = LLMCache(tmp_path / "llm.sqlite3")
    online = FakeGroq([ok(ANSWER)])
    async with make_client(llm_settings(settings), online, cache=cache) as client:
        await ask(client)
    offline_fake = FakeGroq()
    offline = llm_settings(settings, offline=True)
    async with make_client(offline, offline_fake, cache=cache) as client:
        assert await ask(client) == ANSWER
        with pytest.raises(LLMUnavailable, match="offline"):
            await client.complete_json(DEFAULT_MODEL, SYSTEM, "new", SCHEMA, max_tokens=300)
    cache.close()
    assert offline_fake.bodies == []


async def test_max_tokens_must_be_positive(on: Settings) -> None:
    async with make_client(on, FakeGroq()) as client:
        with pytest.raises(ValueError, match="max_tokens"):
            await client.complete_json(DEFAULT_MODEL, SYSTEM, USER, SCHEMA, max_tokens=0)


async def test_logs_never_hold_the_key_the_prompt_or_the_answer(
    on: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    secret_answer = {"year": 1999, "note": "PRIVATE-ANSWER-MARKER"}
    fake = FakeGroq(
        [
            rate_limited("1"),
            error(503, "service_unavailable"),
            ok(secret_answer),
            error(401, "invalid_api_key"),
        ]
    )
    async with make_client(on, fake) as client:
        await ask(client)
        with pytest.raises(LLMUnavailable):
            await client.complete_json(DEFAULT_MODEL, SYSTEM, "again", SCHEMA, max_tokens=300)
    assert caplog.records
    assert TEST_KEY not in caplog.text
    assert "PRIVATE-PROMPT-MARKER" not in caplog.text
    assert "PRIVATE-ANSWER-MARKER" not in caplog.text
    assert "QUOTED-REQUEST-TEXT" not in caplog.text
    assert SYSTEM not in caplog.text


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("1m26.4s", 86.4),
        ("960ms", 0.96),
        ("2.475s", 2.475),
        ("1h2m3s", 3723.0),
        ("0s", 0.0),
        ("", None),
        (None, None),
        ("soon", None),
        ("5 s", None),
    ],
)
def test_parse_duration(text: str | None, seconds: float | None) -> None:
    result = parse_duration(text)
    if seconds is None:
        assert result is None
    else:
        assert result == pytest.approx(seconds)


async def test_a_long_rate_limit_is_a_pause_not_an_exclusion(on: Settings) -> None:
    fake = FakeGroq([rate_limited("600"), rate_limited("900"), ok(ANSWER)])
    time = FakeTime()
    async with make_client(on, fake, clock=time) as client:
        with pytest.raises(LLMUnavailable, match="wait"):
            await ask(client)
        time.advance(601)
        assert await ask(client) == ANSWER
    assert fake.models == [DEFAULT_MODEL, FALLBACK_MODEL, DEFAULT_MODEL]


@pytest.mark.parametrize(
    "key",
    ["gsk_test’0123456789abcdef", "gsk_test 0123456789abcdef", "gsk_tést0123456789abcdef"],
    ids=["typographic-quote", "space", "accent"],
)
async def test_a_key_a_header_cannot_carry_disables_the_model_before_anything_is_sent(
    settings: Settings, key: str, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeGroq([ok(ANSWER)])
    async with make_client(llm_settings(settings, groq_api_key=SecretStr(key)), fake) as client:
        with pytest.raises(LLMUnavailable, match="printable ASCII") as caught:
            await ask(client)
        with pytest.raises(LLMUnavailable):
            await ask(client)
        reason = client.unavailable_reason
        # Parsing references with the model gives up quietly, leaving them to the rules.
        assert await parse_batch(["Smith, J. (2020). Some title. J. Things, 1, 2."], client) == [
            None
        ]
    assert fake.bodies == []
    assert reason is not None
    assert key not in reason
    assert key not in str(caught.value)
    assert key not in caplog.text


async def test_concurrent_requests_reserve_their_tokens_so_the_window_is_not_overrun(
    on: Settings,
) -> None:
    # A model without a fallback, so that the second request cannot go elsewhere.
    model = "test/one-model"
    window = {"x-ratelimit-remaining-tokens": "3000", "x-ratelimit-reset-tokens": "10s"}
    time = FakeTime()
    sent: list[float] = []

    async def reply(request: httpx.Request) -> httpx.Response:
        sent.append(time.now)
        # The answer takes a while: the other request is scheduled meanwhile.
        for _ in range(10):
            await asyncio.sleep(0)
        return ok(ANSWER, headers=window)

    client = GroqClient(on, transport=httpx.MockTransport(reply), clock=time, sleep=time.sleep)

    async def ask_big(question: str) -> dict[str, Any]:
        return await client.complete_json(model, SYSTEM, question, SCHEMA, max_tokens=2000)

    async with client:
        await ask_big("first")
        await asyncio.gather(ask_big("second"), ask_big("third"))
    # 3000 tokens left in the window cover one request of about 2300 tokens, not two: the
    # third waits for the window to reopen, 10 s after the first answer.
    assert sent[1] == pytest.approx(time.start + 2)
    assert sent[2] >= time.start + 10


async def test_the_requested_model_is_waited_for_briefly_rather_than_alternating(
    on: Settings,
) -> None:
    time = FakeTime()
    async with make_client(on, FakeGroq([]), clock=time) as client:
        order = [FALLBACK_MODEL, DEFAULT_MODEL]
        # Paced (its next send is 10 s away): the requested model is waited for.
        client._state(FALLBACK_MODEL).next_send = time() + 10
        assert client._choose(order, 0, prefer_model=True) == (FALLBACK_MODEL, time() + 10)
        # Without the preference, the idle model answers at once.
        assert (client._choose(order, 0) or ("", 0.0))[0] == DEFAULT_MODEL
        # Paced for longer than the grace period: the fallback answers now.
        client._state(FALLBACK_MODEL).next_send = time() + 45
        model, ready = client._choose(order, 0, prefer_model=True) or ("", 0.0)
        assert model == DEFAULT_MODEL
        assert ready <= time()
        # Paused after a failure: hand over at once, however short the pause.
        client._state(FALLBACK_MODEL).next_send = 0.0
        client._state(FALLBACK_MODEL).paused_until = time() + 2
        assert (client._choose(order, 0, prefer_model=True) or ("", 0.0))[0] == DEFAULT_MODEL
