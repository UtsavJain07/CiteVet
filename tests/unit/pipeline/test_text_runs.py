"""Whole runs over references taken from text: parsing, lookups, recovery and the run's figures."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

import httpx
import pytest
from unit.llm.groq_fake import FakeGroq, llm_settings, make_client, ok
from unit.net.fake_time import FakeTime
from unit.pipeline.doubles import (
    ATTENTION_PREPRINT,
    NATURE,
    FakeCrossref,
    Fakes,
    FakeSemanticScholar,
    every_source,
)

from citevet.agent.recover import NO_SOURCE
from citevet.config import Settings
from citevet.extract.text import references_from_text
from citevet.llm.client import GroqClient
from citevet.models import Reference, Verdict, Work
from citevet.pipeline import runner
from citevet.pipeline.runner import run
from citevet.sources import SourceSet
from citevet.sources.base import SearchQuery

PASTED = """\
1. Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," Nature, vol. 521, pp. 436-444, 2015.
2. Attention is all you need. NIPS 2017. Vaswani et al.
3. Smith, J., & Doe, J. (2021). Quantum gradient descent for sparse hypergraph transformers. \
Journal of Imaginary Results, 12, 1-20.
"""
TITLE = "Attention is all you need"
_LINE_RE = re.compile(r"^(\d+)\. (.*)$", re.MULTILINE)


@pytest.fixture
def fakes(settings: Settings) -> Fakes:
    return Fakes(settings)


@pytest.fixture
def use_sources(monkeypatch: pytest.MonkeyPatch) -> Callable[[SourceSet], None]:
    def install(sources: SourceSet) -> None:
        monkeypatch.setattr(runner, "build_sources", lambda http, settings: sources)

    return install


@pytest.fixture
def no_client_built(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(cls: type[GroqClient], settings: Settings) -> GroqClient:
        raise AssertionError("a language-model client was built")

    monkeypatch.setattr(GroqClient, "from_settings", classmethod(refuse))


def pasted() -> list[Reference]:
    references, _ = references_from_text(PASTED, file="refs.txt")
    return references


async def crossref_search(query: SearchQuery) -> Sequence[Work]:
    return [NATURE] if query.title == "Deep learning" else []


async def semanticscholar_search(query: SearchQuery) -> Sequence[Work]:
    return [ATTENTION_PREPRINT] if (query.title or "").casefold() == TITLE.casefold() else []


def sources_for(fakes: Fakes) -> SourceSet:
    return every_source(
        fakes,
        crossref=FakeCrossref(fakes, results=crossref_search),
        semanticscholar=FakeSemanticScholar(fakes, results=semanticscholar_search),
    )


def parse_answer(body: dict[str, Any]) -> httpx.Response:
    """The model's reading of the batch: only the second reference gets a title."""
    items = []
    for number, text in _LINE_RE.findall(body["messages"][1]["content"]):
        known = text.startswith("Attention")
        items.append(
            {
                "number": int(number),
                "title": TITLE if known else None,
                "authors": ["Vaswani, A."] if known else [],
                "year": 2017 if known else None,
                "venue": "NIPS" if known else None,
            }
        )
    return ok({"references": items})


STOP = ok(
    {
        "action": "stop",
        "source": NO_SOURCE,
        **dict.fromkeys(("title", "surname", "year", "keywords", "doi", "arxiv_id")),
        "reason": "looks invented",
    }
)


async def test_without_the_language_model_the_rules_read_what_they_can(
    fakes: Fakes,
    settings: Settings,
    use_sources: Callable[[SourceSet], None],
    no_client_built: None,
) -> None:
    use_sources(sources_for(fakes))

    report = await run(pasted(), settings=settings, http=fakes.fetcher, input_name="refs.txt")

    lecun, attention, invented = report.results
    assert lecun.reference.parsed_by == "rules"
    assert lecun.verdict is Verdict.VERIFIED
    # Searched as printed: Semantic Scholar's title match gets the whole string and misses.
    assert attention.reference.title is None
    assert attention.verdict is Verdict.NOT_FOUND
    assert invented.verdict is Verdict.NOT_FOUND
    assert all(result.agent_trace == [] for result in report.results)
    stats = report.stats
    assert (stats.llm_calls, stats.llm_tokens, stats.llm_cache_hits) == (0, 0, 0)
    assert stats.llm_unavailable is None


async def test_the_rules_can_be_left_out(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    use_sources(sources_for(fakes))

    report = await run(pasted(), settings=settings, http=fakes.fetcher, rules=False)

    assert [result.reference.title for result in report.results] == [None, None, None]


async def test_with_language_model_help(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    use_sources(sources_for(fakes))
    on = llm_settings(settings)
    fake = FakeGroq()
    fake.add(parse_answer, STOP)

    report = await run(pasted(), settings=on, http=fakes.fetcher, llm=make_client(on, fake))

    lecun, attention, invented = report.results
    assert lecun.reference.parsed_by == "rules"
    assert attention.reference.parsed_by == "llm"
    assert attention.reference.title == TITLE
    assert attention.verdict is Verdict.VERIFIED
    assert attention.match is not None
    assert attention.match.method == "search"
    assert invented.verdict is Verdict.NOT_FOUND
    assert [step.action for step in invented.agent_trace] == ["stop"]
    # One batch for the two strings the rules could not read, then one recovery step.
    assert len(fake.bodies) == 2
    assert "Deep learning" not in fake.user_messages()[0]
    stats = report.stats
    assert (stats.llm_calls, stats.llm_tokens, stats.llm_cache_hits) == (2, 900, 0)


async def test_the_recovery_agent_can_be_left_out(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    use_sources(sources_for(fakes))
    on = llm_settings(settings)
    fake = FakeGroq()
    fake.add(parse_answer)

    report = await run(
        pasted(), settings=on, http=fakes.fetcher, llm=make_client(on, fake), agent=False
    )

    assert report.results[2].agent_trace == []
    assert report.stats.llm_calls == 1


async def test_a_client_is_ignored_while_help_is_off(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    use_sources(sources_for(fakes))
    fake = FakeGroq()

    report = await run(
        pasted(),
        settings=settings,
        http=fakes.fetcher,
        llm=make_client(llm_settings(settings), fake),
    )

    assert fake.bodies == []
    assert report.stats.llm_calls == 0
    assert all(result.reference.parsed_by != "llm" for result in report.results)


async def test_the_run_budget_is_shared_and_reported(
    fakes: Fakes, settings: Settings, use_sources: Callable[[SourceSet], None]
) -> None:
    use_sources(sources_for(fakes))
    on = llm_settings(settings, max_llm_calls=1)
    fake = FakeGroq()
    fake.add(parse_answer)

    report = await run(pasted(), settings=on, http=fakes.fetcher, llm=make_client(on, fake))

    assert len(fake.bodies) == 1
    assert report.results[2].agent_trace == []
    assert report.stats.llm_calls == 1
    assert report.stats.llm_unavailable is not None
    assert "limit of 1 language-model requests" in report.stats.llm_unavailable


async def test_with_help_on_a_client_is_built_and_closed(
    fakes: Fakes,
    settings: Settings,
    use_sources: Callable[[SourceSet], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_sources(sources_for(fakes))
    fake = FakeGroq()
    fake.add(parse_answer, STOP)
    built: list[Tracked] = []

    class Tracked(GroqClient):
        closed = False

        async def aclose(self) -> None:
            self.closed = True
            await super().aclose()

    def build(cls: type[GroqClient], settings: Settings) -> GroqClient:
        clock = FakeTime()
        client = Tracked(settings, transport=fake.transport, clock=clock, sleep=clock.sleep)
        built.append(client)
        return client

    monkeypatch.setattr(GroqClient, "from_settings", classmethod(build))

    report = await run(pasted(), settings=llm_settings(settings), http=fakes.fetcher)

    assert len(built) == 1
    assert built[0].closed
    assert report.stats.llm_calls == 2
