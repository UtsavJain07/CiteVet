"""References taken from text in the cascade, and the recovery agent's place in it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from unit.llm.groq_fake import FakeGroq, llm_settings, make_client, ok
from unit.pipeline.doubles import (
    ATTENTION_PREPRINT,
    NATURE,
    NATURE_DOI,
    FakeCrossref,
    FakeDoiOrg,
    Fakes,
    FakeSemanticScholar,
    entry,
    every_source,
    nature_entry,
)

from citevet.agent.recover import NO_SOURCE, RecoveryAgent
from citevet.config import Settings
from citevet.errors import SourceError
from citevet.models import AttemptStatus, Author, CheckResult, Reference, Verdict, Work
from citevet.pipeline.cascade import Cascade
from citevet.sources import SourceSet
from citevet.sources.base import SearchQuery

TITLE = "Attention Is All You Need"
PRINTED = "A. Vaswani, N. Shazeer, N. Parmar. Atention is all you ned. NIPS, 2017."
INVENTED = (
    "Smith, J., & Doe, J. (2021). Quantum gradient descent for sparse hypergraph transformers. "
    "Journal of Imaginary Results, 12, 1-20."
)
LECUN_PRINTED = "Y. LeCun, Y. Bengio and G. Hinton. Deep learning. Nature 521, 436-444 (2015)."


def printed(raw: str, **fields: Any) -> Reference:
    return Reference(id="ref-1", index=0, raw=raw, **fields)


def decision(action: str, **arguments: Any) -> dict[str, Any]:
    answer: dict[str, Any] = dict.fromkeys(
        ("title", "surname", "year", "keywords", "doi", "arxiv_id", "reason")
    )
    answer.update({"action": action, "source": NO_SOURCE, **arguments})
    return answer


async def by_title(query: SearchQuery) -> Sequence[Work]:
    return [ATTENTION_PREPRINT] if query.title == TITLE else []


@pytest.fixture
def fakes(settings: Settings) -> Fakes:
    return Fakes(settings)


def with_agent(
    settings: Settings, sources: SourceSet, *answers: dict[str, Any]
) -> tuple[Cascade, FakeGroq]:
    on = llm_settings(settings)
    fake = FakeGroq()
    fake.add(*(ok(answer) for answer in answers))
    agent = RecoveryAgent(make_client(on, fake), sources)
    return Cascade(sources, on, recovery=agent), fake


# --- references taken from text -------------------------------------------------------------


async def test_a_printed_reference_without_a_title_is_searched_as_printed(
    fakes: Fakes, settings: Settings
) -> None:
    crossref = FakeCrossref(fakes, results=[NATURE])

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(
        printed(LECUN_PRINTED)
    )

    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.work == NATURE
    assert fakes.calls("crossref")[0] == ("search", LECUN_PRINTED)


async def test_a_reference_printed_without_a_title_is_verified_by_its_coordinates(
    fakes: Fakes, settings: Settings
) -> None:
    raw = (
        "K. S. Novoselov, A. K. Geim, S. V. Morozov, D. Jiang, Y. Zhang, S. V. Dubonos, "
        "I. V. Grigorieva, and A. A. Firsov, Science 306, 666 (2004)."
    )
    graphene = Work(
        source="crossref",
        id="10.1126/science.1102896",
        doi="10.1126/science.1102896",
        title="Electric Field Effect in Atomically Thin Carbon Films",
        authors=[Author(family="Novoselov", given="K. S."), Author(family="Geim", given="A. K.")],
        year=2004,
        venue="Science",
        volume="306",
        pages="666-669",
    )
    crossref = FakeCrossref(fakes, results=[graphene])

    result = await Cascade(every_source(fakes, crossref=crossref), settings).check(printed(raw))

    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.work == graphene


async def test_an_invented_printed_reference_is_not_found(fakes: Fakes, settings: Settings) -> None:
    result = await Cascade(every_source(fakes), settings).check(printed(INVENTED))

    assert result.verdict is Verdict.NOT_FOUND
    # OpenAlex is not given raw strings, and arXiv is only a fallback for the broad indexes.
    assert result.summary == "Not found in Crossref, Semantic Scholar or DBLP"
    assert fakes.asked() == ["crossref", "semanticscholar", "dblp"]


async def test_a_printed_reference_with_too_little_text_cannot_be_checked(
    fakes: Fakes, settings: Settings
) -> None:
    result = await Cascade(every_source(fakes), settings).check(printed("Ibid., p. 4."))

    assert result.verdict is Verdict.CANT_CHECK
    assert result.summary == "There is too little text to search for"
    assert fakes.asked() == []


# --- the recovery agent -----------------------------------------------------------------------


async def test_the_agent_finds_what_the_lookups_missed(fakes: Fakes, settings: Settings) -> None:
    sources = every_source(fakes, semanticscholar=FakeSemanticScholar(fakes, results=by_title))
    cascade, fake = with_agent(
        settings, sources, decision("search_title", source="semanticscholar", title=TITLE)
    )

    result = await cascade.check(printed(PRINTED))

    assert result.verdict is Verdict.VERIFIED
    assert result.summary == "Matches arXiv 1706.03762"
    assert result.match is not None
    assert (result.match.work, result.match.method) == (ATTENTION_PREPRINT, "agent")
    assert [(step.action, step.accepted) for step in result.agent_trace] == [("search_title", True)]
    # The agent's searches are not attempts: those are the lookups the verdict rests on.
    assert [attempt.source for attempt in result.attempts] == [
        "crossref",
        "semanticscholar",
        "dblp",
    ]
    assert len(fake.bodies) == 1


async def test_when_the_agent_finds_nothing_the_verdict_stands(
    fakes: Fakes, settings: Settings
) -> None:
    cascade, _ = with_agent(
        settings,
        every_source(fakes),
        decision("search_title", source="crossref", title="Quantum gradient descent"),
        decision("search_author_year", source="dblp", surname="Smith", keywords="hypergraph"),
        decision("stop", reason="looks invented"),
    )

    result = await cascade.check(printed(INVENTED))

    assert result.verdict is Verdict.NOT_FOUND
    assert result.summary == (
        "Not found in Crossref, Semantic Scholar or DBLP; 2 more searches by the recovery agent "
        "found no match"
    )
    assert [step.action for step in result.agent_trace] == [
        "search_title",
        "search_author_year",
        "stop",
    ]
    assert result.match is None


async def test_an_incomplete_result_is_searched_again(fakes: Fakes, settings: Settings) -> None:
    failing = FakeCrossref(fakes, results=SourceError("crossref", "HTTP 503 after retries"))
    semanticscholar = FakeSemanticScholar(fakes, results=by_title)
    sources = every_source(fakes, crossref=failing, semanticscholar=semanticscholar)
    cascade, _ = with_agent(
        settings, sources, decision("search_title", source="semanticscholar", title=TITLE)
    )

    result = await cascade.check(printed(PRINTED))

    assert result.verdict is Verdict.VERIFIED
    assert result.match is not None
    assert result.match.method == "agent"
    assert any(attempt.status is AttemptStatus.ERROR for attempt in result.attempts)


async def test_the_agent_match_is_compared_like_any_other(fakes: Fakes, settings: Settings) -> None:
    doi = "10.1038/not-a-real-doi"
    crossref = FakeCrossref(fakes, results=lambda query: _nature_for(query))
    cascade, _ = with_agent(
        settings,
        every_source(fakes, crossref=crossref, doiorg=FakeDoiOrg(fakes, registered=False)),
        decision("search_title", source="crossref", title="Deep learning"),
    )
    ref = printed(
        f"Y. LeCun, Y. Bengio and G. Hinton. Deep lerning. Nature, 2015. doi:{doi}",
        doi=doi,
        title="Deep lerning",
        authors=NATURE.authors,
        year=2015,
        venue="Nature",
    )

    result = await cascade.check(ref)

    assert result.verdict is Verdict.MISMATCH
    assert result.summary == f"Matches Crossref {NATURE_DOI}, but DOI {doi} is not registered"
    assert result.match is not None
    assert result.match.method == "agent"


async def _nature_for(query: SearchQuery) -> Sequence[Work]:
    return [NATURE] if query.title == "Deep learning" else []


async def test_results_that_need_no_recovery_are_left_alone(
    fakes: Fakes, settings: Settings
) -> None:
    sources = every_source(fakes, crossref=FakeCrossref(fakes, dois={NATURE_DOI: NATURE}))
    cascade, fake = with_agent(settings, sources)
    web_page = entry("pytorch", entry_type="online", title="PyTorch documentation")
    book = entry("knuth", entry_type="book", title="The Art of Unfindable Programming", year=1968)

    results: list[CheckResult] = [
        await cascade.check(nature_entry(doi=NATURE_DOI)),
        await cascade.check(web_page),
        await cascade.check(book),
        await cascade.check(printed("Ibid., p. 4.")),
    ]

    assert [result.verdict for result in results] == [
        Verdict.VERIFIED,
        Verdict.CANT_CHECK,
        Verdict.CANT_CHECK,
        Verdict.CANT_CHECK,
    ]
    assert all(result.agent_trace == [] for result in results)
    assert fake.bodies == []


async def test_identifier_only_runs_are_not_searched_again(
    fakes: Fakes, settings: Settings
) -> None:
    cascade, fake = with_agent(settings, every_source(fakes))
    cascade.settings = cascade.settings.model_copy(update={"lookup": "identifiers"})

    result = await cascade.check(printed(INVENTED, doi="10.1000/unknown"))

    assert result.agent_trace == []
    assert fake.bodies == []
