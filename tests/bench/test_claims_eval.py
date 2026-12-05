"""The claim-check evaluation: importing the datasets, batching, pacing, running and scoring.

Everything runs offline, with a scripted judge or a scripted Groq behind the real judge.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from collections import Counter
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from unit.llm.groq_fake import FakeGroq, llm_settings, make_client, ok
from unit.net.fake_time import FakeTime

from bench import claims_eval
from bench.claims_eval import (
    META_NAME,
    TABLES_NAME,
    Batch,
    ClaimResult,
    ClaimsRunMeta,
    OneModelBudget,
    PacedClient,
    RunOptions,
    SessionLimits,
    TokenWindow,
    compute_metrics,
    estimated_tokens,
    judge_info,
    judged_claim,
    make_batches,
    read_claim_results,
    results_path,
    run_order,
    run_session,
    write_metrics,
)
from bench.import_claims import (
    CITATION_INTEGRITY,
    SCIFACT,
    ClaimItem,
    IntegrityInstance,
    SciFactPair,
    citing_sentence,
    integrity_label,
    integrity_quotas,
    items_path,
    join_broken_hyphens,
    locate_abstract,
    plain_abstract,
    read_claim_items,
    sample_integrity,
    sample_scifact,
    scifact_pairs,
    write_claim_items,
)
from bench.metrics import (
    CLAIMS_METRICS_JSON,
    JudgedClaim,
    before_guard,
    claim_label_metrics,
    integrity_metrics,
)
from bench.run import BenchError
from bench.tables import claims_tables, scifact_summary_table
from citevet.claims.judge import JUDGE_MODEL, SYSTEM_PROMPT, ClaimVerdict
from citevet.config import Settings
from citevet.errors import LLMUnavailable
from citevet.llm.client import MODELS, GroqClient, LLMCall
from citevet.models import ClaimLabel

ABSTRACT = (
    "We gave drug X or a placebo to 40 adults with high blood pressure for eight weeks. "
    "Drug X lowered systolic blood pressure by 12 percent compared with placebo. "
    "No change in body weight was seen."
)
OTHER_ABSTRACT = "A survey of 3000 adults found that most knew the main symptoms of the disease."
LOWERED = "Drug X lowered systolic blood pressure by 12 percent"


def claim_item(
    number: int,
    *,
    dataset: str = SCIFACT,
    gold: str = "SUPPORT",
    paper: str = "scifact:1",
    abstract: str = ABSTRACT,
    sentence: str | None = None,
    fine: str | None = None,
    meta: Mapping[str, Any] | None = None,
) -> ClaimItem:
    return ClaimItem(
        id=f"{dataset}:{number:03d}",
        dataset=dataset,
        sentence=sentence or f"Claim number {number} about drug X.",
        abstract=abstract,
        paper=paper,
        gold=gold,
        fine=fine,
        origin=f"record:{number}",
        meta=dict(meta or {}),
    )


# --- importing ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("higher in cirrhotic patients[<|multi_cit|>].", "higher in cirrhotic patients[1]."),
        (
            "immune dysfunction [<|other_cit|>] and a risk of death [<|cit|>].",
            "immune dysfunction [2] and a risk of death [1].",
        ),
        (
            "ventilation (4% to 38%)[<|other_cit|>,18,<|other_cit|>]",
            "ventilation (4% to 38%)[2,18,2]",
        ),
        ("were risk factors for death.  <|cit|>", "were risk factors for death. [1]"),
    ],
)
def test_citing_sentence_writes_markers_as_numbers(raw: str, expected: str) -> None:
    assert citing_sentence(raw) == expected


def test_integrity_label_maps_error_types() -> None:
    assert integrity_label({}) == ("IRRELEVANT", "IRRELEVANT")
    accurate = {"6004": [{"sentences": [3], "label": "ACCURATE"}]}
    assert integrity_label(accurate) == ("ACCURATE", "ACCURATE")
    simplified = {"6004": [{"sentences": [3], "label": "OVERSIMPLIFY"}]}
    assert integrity_label(simplified) == ("NOT_ACCURATE", "OVERSIMPLIFY")
    with pytest.raises(ValueError, match="mixed"):
        integrity_label(
            {
                "1": [{"sentences": [0], "label": "ACCURATE"}],
                "2": [{"sentences": [0], "label": "CONTRADICT"}],
            }
        )
    with pytest.raises(ValueError, match="unknown"):
        integrity_label({"1": [{"sentences": [0], "label": "SUPPORT"}]})


def test_scifact_pairs_label_each_cited_abstract() -> None:
    claims = [
        {"id": 1, "claim": "A  claim.", "evidence": {}, "cited_doc_ids": [10]},
        {
            "id": 2,
            "claim": "Another claim.",
            "evidence": {"11": [{"sentences": [2, 0], "label": "SUPPORT"}]},
            "cited_doc_ids": [11, 12, 11],
        },
    ]
    assert scifact_pairs(claims) == [
        SciFactPair(1, "A claim.", 10, "NOT_ENOUGH_INFO"),
        SciFactPair(2, "Another claim.", 11, "SUPPORT", (0, 2)),
        SciFactPair(2, "Another claim.", 12, "NOT_ENOUGH_INFO"),
    ]


def test_scifact_pairs_refuse_mixed_labels_for_one_abstract() -> None:
    claims = [
        {
            "id": 3,
            "claim": "C.",
            "evidence": {
                "5": [
                    {"sentences": [0], "label": "SUPPORT"},
                    {"sentences": [1], "label": "CONTRADICT"},
                ]
            },
            "cited_doc_ids": [5],
        }
    ]
    with pytest.raises(ValueError, match="mixed labels"):
        scifact_pairs(claims)


def _pairs(counts: Mapping[str, int]) -> list[SciFactPair]:
    pairs = []
    for offset, (label, count) in enumerate(counts.items()):
        pairs += [SciFactPair(100 * offset + n, f"c{n}", n, label) for n in range(count)]
    return pairs


def test_sample_scifact_is_stratified_and_repeatable() -> None:
    pairs = _pairs({"SUPPORT": 5, "CONTRADICT": 4, "NOT_ENOUGH_INFO": 6})
    sample = sample_scifact(pairs, per_label=3)
    assert Counter(pair.label for pair in sample) == {
        "SUPPORT": 3,
        "CONTRADICT": 3,
        "NOT_ENOUGH_INFO": 3,
    }
    assert sample_scifact(list(reversed(pairs)), per_label=3) == sample
    with pytest.raises(ValueError, match="CONTRADICT"):
        sample_scifact(pairs, per_label=5)


def test_integrity_quotas_split_the_inaccurate_half_in_proportion() -> None:
    counts = {"ACCURATE": 173, "NOT_ACCURATE": 57, "IRRELEVANT": 40}
    assert integrity_quotas(counts) == {"ACCURATE": 30, "NOT_ACCURATE": 18, "IRRELEVANT": 12}


def test_sample_integrity_draws_the_quotas_in_a_seeded_order() -> None:
    golds = ["ACCURATE"] * 40 + ["NOT_ACCURATE"] * 15 + ["IRRELEVANT"] * 10
    instances = [
        IntegrityInstance(id=n, claim=f"c{n}", article=6000, gold=gold, fine=gold)
        for n, gold in enumerate(golds)
    ]
    sample = sample_integrity(instances, total=20)
    assert Counter(instance.gold for instance in sample) == {
        "ACCURATE": 10,
        "NOT_ACCURATE": 6,
        "IRRELEVANT": 4,
    }
    assert sample_integrity(list(reversed(instances)), total=20) == sample


def test_locate_abstract_follows_the_published_abstract() -> None:
    published = plain_abstract(
        "<h4>Objectives</h4>We measured the effect of drug X on blood pressure in 40 adults."
        "<h4>Results</h4>Drug X lowered blood pressure by 12 percent compared with placebo."
        "<h4>Lay summary</h4>A new drug lowers blood pressure."
    )
    paragraphs = [
        (101, "## Summary"),
        (102, "### Objectives"),
        (103, "We measured the effect of drug X on blood pressure in 40 adults."),
        (104, "Drug X lowered blood pressure by 12 percent compared with placebo."),
        (105, "### Lay summary"),
        (106, "A new drug lowers blood pressure."),
        (107, "## Introduction"),
        (108, "High blood pressure is common and raises the risk of stroke worldwide."),
    ]
    assert locate_abstract(paragraphs, published) == [
        (103, "Objectives: We measured the effect of drug X on blood pressure in 40 adults."),
        (104, "Drug X lowered blood pressure by 12 percent compared with placebo."),
        (106, "Lay summary: A new drug lowers blood pressure."),
    ]


def test_locate_abstract_stops_at_keywords_and_unrelated_paragraphs() -> None:
    published = "Drug X lowered blood pressure by 12 percent compared with placebo in adults."
    paragraphs = [
        (1, "Drug X lowered blood pressure by 12 percent compared with placebo in adults."),
        (2, "Keywords: blood pressure, drug X"),
        (3, "Drug X lowered blood pressure by 12 percent compared with placebo in adults."),
    ]
    assert [doc for doc, _ in locate_abstract(paragraphs, published)] == [1]
    unrelated = [(1, paragraphs[0][1]), (2, "Hypertension has been studied since the 1900s.")]
    assert [doc for doc, _ in locate_abstract(unrelated, published)] == [1]
    assert locate_abstract([(1, "Nothing like it at all, a different text.")], published) == []


def test_join_broken_hyphens_follows_the_published_abstract() -> None:
    published = (
        "Mortality rose with Child-Pugh class in SARS-CoV-2-infected Aicardi-Goutières cases."
    )
    text = (
        "Mortality rose with Child- Pugh class (SARS- CoV-2-infected), Aicardi- Goutieres, "
        "pre- and post-test."
    )
    assert join_broken_hyphens(text, published) == (
        "Mortality rose with Child-Pugh class (SARS-CoV-2-infected), Aicardi-Goutieres, "
        "pre- and post-test."
    )


def test_claim_items_round_trip_sorted(tmp_path: Path) -> None:
    items = [claim_item(2), claim_item(1, meta={"pmid": "1"})]
    path = tmp_path / "items.jsonl"
    assert write_claim_items(path, items) == 2
    assert [item.id for item in read_claim_items(path)] == ["scifact:001", "scifact:002"]
    with pytest.raises(ValueError, match="duplicate"):
        write_claim_items(path, [claim_item(1), claim_item(1)])


# --- order, batches and pacing -----------------------------------------------------------------


def test_run_order_interleaves_labels_in_proportion() -> None:
    items = [claim_item(n, gold="A") for n in range(6)] + [
        claim_item(10 + n, gold="B") for n in range(3)
    ]
    order = run_order(items)
    assert run_order(list(reversed(items))) == order
    golds = [item.gold for item in order]
    for size in range(1, len(golds) + 1):
        count = golds[:size].count("B")
        assert abs(count - size / 3) <= 1
    assert sorted(item.id for item in order) == sorted(item.id for item in items)


def test_make_batches_groups_the_claims_of_each_paper() -> None:
    items = [claim_item(n, paper="scifact:7") for n in range(10)]
    items.append(claim_item(50, paper="scifact:8", abstract=OTHER_ABSTRACT, gold="CONTRADICT"))
    batches = make_batches(items, size=8)
    sizes = sorted(len(batch.items) for batch in batches)
    assert sizes == [1, 5, 5]
    assert [batch.number for batch in batches] == [1, 2, 3]
    assert sorted(item.id for batch in batches for item in batch.items) == sorted(
        item.id for item in items
    )
    assert all(len({item.paper for item in batch.items}) == 1 for batch in batches)
    position = {item.id: index for index, item in enumerate(run_order(items))}
    firsts = [position[batch.items[0].id] for batch in batches]
    assert firsts == sorted(firsts)


def test_make_batches_refuses_a_paper_with_two_abstracts() -> None:
    items = [claim_item(1), claim_item(2, abstract=OTHER_ABSTRACT)]
    with pytest.raises(BenchError, match="abstract"):
        make_batches(items)


def test_estimated_tokens_counts_the_answer_allowance() -> None:
    one = estimated_tokens(ABSTRACT, ["Drug X lowers blood pressure."])
    two = estimated_tokens(ABSTRACT, ["Drug X lowers blood pressure.", "It has no side effect."])
    assert one > 512 + 128
    assert two - one >= 128


async def test_token_window_keeps_an_interval_and_a_per_minute_budget() -> None:
    clock = FakeTime()
    window = TokenWindow(1000, min_interval=3.0, clock=clock, sleep=clock.sleep)
    await window.wait_for(400)
    window.record(400, clock())
    await window.wait_for(400)
    window.record(400, clock())
    await window.wait_for(400)
    assert clock.sleeps == [3.0, 57.0]
    window.record(400, clock())
    await window.wait_for(100)
    assert clock.sleeps[-1] == 3.0


class ScriptedClient:
    """Answers with a fixed body, recording each request in a history like the Groq client's."""

    def __init__(self, outcome: str = "answered", tokens: int = 300) -> None:
        self.outcome = outcome
        self.tokens = tokens
        self.calls: list[dict[str, Any]] = []
        self._history: list[LLMCall] = []

    @property
    def history(self) -> tuple[LLMCall, ...]:
        return tuple(self._history)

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
        self.calls.append(
            {
                "model": model,
                "max_tokens": max_tokens,
                "effort": reasoning_effort,
                "prefer_model": prefer_model,
            }
        )
        cached = self.outcome == "cached"
        self._history.append(
            LLMCall(
                model=model,
                outcome=self.outcome,
                prompt_tokens=0 if cached else self.tokens,
                completion_tokens=0 if cached else 100,
            )
        )
        return {"verdicts": []}


async def test_paced_client_refuses_a_request_past_the_token_cap() -> None:
    clock = FakeTime()
    inner = ScriptedClient()
    window = TokenWindow(clock=clock, sleep=clock.sleep)
    paced = PacedClient(inner, tokens_left=1500, window=window, clock=clock)
    await paced.complete_json("m", "system", "user", {}, max_tokens=600, prefer_model=True)
    assert inner.calls[0]["prefer_model"] is True
    assert paced.tokens_used() == 400
    assert paced.requested == Counter({"m, low, 600": 1})
    with pytest.raises(LLMUnavailable, match="token cap"):
        await paced.complete_json("m", "system", "user", {}, max_tokens=900)
    assert len(inner.calls) == 1


async def test_paced_client_does_not_pace_cached_answers() -> None:
    clock = FakeTime()
    inner = ScriptedClient(outcome="cached")
    window = TokenWindow(1000, clock=clock, sleep=clock.sleep)
    paced = PacedClient(inner, tokens_left=10_000, window=window, clock=clock)
    for _ in range(5):
        await paced.complete_json("m", "system", "user", {}, max_tokens=900)
    assert clock.sleeps == []
    assert paced.tokens_used() == 0


def test_one_model_budget_refuses_the_fallback_model() -> None:
    other = next(model for model in MODELS if model != JUDGE_MODEL)
    budget = OneModelBudget(None, model=JUDGE_MODEL, max_calls=2)
    assert budget.model_refusal(other) is not None
    with pytest.raises(LLMUnavailable, match="uses"):
        budget.acquire(other)
    assert budget.model_refusal(JUDGE_MODEL) is None
    budget.acquire(JUDGE_MODEL)
    budget.acquire(JUDGE_MODEL)
    assert budget.run_refusal() is not None


async def test_one_model_client_waits_for_the_judge_model(settings: Settings) -> None:
    fake = FakeGroq()
    fake.add(*[ok({"verdicts": []}) for _ in range(3)])
    clock = FakeTime()
    budget = OneModelBudget(None, model=JUDGE_MODEL, max_calls=5)
    async with make_client(llm_settings(settings), fake, clock=clock, budget=budget) as client:
        for n in range(3):
            await client.complete_json(JUDGE_MODEL, "system", f"user {n}", {}, max_tokens=50)
    assert fake.models == [JUDGE_MODEL] * 3


# --- running with a scripted judge --------------------------------------------------------------


class ScriptedJudge:
    """Gives each claim the label scripted for it; can stop after a number of batches."""

    def __init__(self, labels: Mapping[str, ClaimLabel], *, stop_after: int | None = None) -> None:
        self.labels = dict(labels)
        self.stop_after = stop_after
        self.stopped: str | None = None
        self.batches: list[list[str]] = []
        self._history: list[LLMCall] = []

    @property
    def history(self) -> tuple[LLMCall, ...]:
        return tuple(self._history)

    async def judge(self, claims: Sequence[str], abstract: str | None) -> list[ClaimVerdict]:
        if self.stop_after is not None and len(self.batches) >= self.stop_after:
            self.stopped = "this run's limit of language-model requests is used up"
            self._history.append(LLMCall(model=JUDGE_MODEL, outcome="refused"))
            return [
                ClaimVerdict(claim, ClaimLabel.CANT_TELL, None, "not judged", None)
                for claim in claims
            ]
        self.batches.append(list(claims))
        self._history.append(
            LLMCall(model=JUDGE_MODEL, outcome="answered", prompt_tokens=500, completion_tokens=90)
        )
        verdicts = []
        for claim in claims:
            label = self.labels[claim]
            quote = None if label is ClaimLabel.CANT_TELL else LOWERED
            verdicts.append(
                ClaimVerdict(
                    claim,
                    label,
                    quote,
                    "Because.",
                    JUDGE_MODEL,
                    label,
                    None if quote is None else True,
                )
            )
        return verdicts


def _scripted(items: Sequence[ClaimItem]) -> dict[str, ClaimLabel]:
    labels = {
        "SUPPORT": ClaimLabel.SUPPORTED,
        "CONTRADICT": ClaimLabel.NOT_SUPPORTED,
        "NOT_ENOUGH_INFO": ClaimLabel.CANT_TELL,
    }
    return {item.sentence: labels[item.gold] for item in items}


def _papers(count: int) -> list[ClaimItem]:
    golds = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]
    return [
        claim_item(n, gold=golds[n % 3], paper=f"scifact:{n}", abstract=f"{ABSTRACT} Paper {n}.")
        for n in range(count)
    ]


async def test_run_session_stores_results_and_resumes() -> None:
    items = _papers(6)
    batches = make_batches(items)
    judge = ScriptedJudge(_scripted(items))
    results: dict[str, dict[str, ClaimResult]] = {}
    saved: list[str] = []
    outcome = await run_session(batches, judge, judge, results, save=saved.append)
    assert outcome.batches == 6
    assert outcome.claims == 6
    assert outcome.stopped is None
    assert saved == [SCIFACT] * 6
    assert outcome.usage[SCIFACT].requests == 6
    assert outcome.usage[SCIFACT].tokens == 6 * 590
    stored = results[SCIFACT]
    assert {stored[item.id].label for item in items} == {"supported", "not_supported", "cant_tell"}
    again = await run_session(batches, judge, judge, results, save=saved.append)
    assert again.batches == 0
    assert len(judge.batches) == 6


async def test_run_session_reports_progress_after_every_batch() -> None:
    items = _papers(3)
    judge = ScriptedJudge(_scripted(items))
    seen: list[tuple[int, int]] = []
    await run_session(
        make_batches(items),
        judge,
        judge,
        {},
        save=lambda _: None,
        progress=lambda outcome: seen.append((outcome.batches, outcome.usage[SCIFACT].requests)),
    )
    assert seen == [(1, 1), (2, 2), (3, 3)]


async def test_run_session_stops_at_the_batch_limit() -> None:
    items = _papers(4)
    judge = ScriptedJudge(_scripted(items))
    results: dict[str, dict[str, ClaimResult]] = {}
    outcome = await run_session(
        make_batches(items), judge, judge, results, save=lambda _: None, limits=SessionLimits(2)
    )
    assert outcome.batches == 2
    assert outcome.stopped is not None
    assert "2 batches" in outcome.stopped
    assert len(results[SCIFACT]) == 2


async def test_run_session_leaves_unjudged_claims_for_the_next_run() -> None:
    items = _papers(3)
    judge = ScriptedJudge(_scripted(items), stop_after=1)
    results: dict[str, dict[str, ClaimResult]] = {}
    outcome = await run_session(make_batches(items), judge, judge, results, save=lambda _: None)
    assert len(results[SCIFACT]) == 1
    assert outcome.stopped == judge.stopped
    assert all(result.model == JUDGE_MODEL for result in results[SCIFACT].values())


def test_claim_result_keeps_the_guard_outcome() -> None:
    item = claim_item(
        1,
        dataset=CITATION_INTEGRITY,
        gold="ACCURATE",
        fine="ACCURATE",
        paper="pmid:1",
        meta={"evidence_in_abstract": True},
    )
    verdict = ClaimVerdict(
        item.sentence,
        ClaimLabel.CANT_TELL,
        None,
        "quote not found in the abstract",
        JUDGE_MODEL,
        ClaimLabel.SUPPORTED,
        False,
    )
    batch = Batch(number=4, dataset=CITATION_INTEGRITY, paper="pmid:1", items=(item,))
    result = ClaimResult.of(item, verdict, batch)
    assert (result.label, result.model_label, result.quote_found) == (
        "cant_tell",
        "supported",
        False,
    )
    assert (result.batch, result.batch_size, result.evidence_in_abstract) == (4, 1, True)
    assert not result.abstract_cut
    claim = judged_claim(result)
    assert (claim.expected, claim.label, claim.model_label) == (
        "ACCURATE",
        "cant_tell",
        "supported",
    )


# --- the whole run, with the real judge and a scripted Groq ---------------------------------------


def _verdicts_for(body: dict[str, Any]) -> dict[str, Any]:
    """Groq's answer for a request: a verdict for each numbered sentence, chosen by its words."""
    user = str(body["messages"][1]["content"])
    verdicts = []
    for number, sentence in re.findall(r"^(\d+)\. (.*)$", user, flags=re.MULTILINE):
        if "lowered" in sentence:
            verdicts.append({"number": int(number), "quote": LOWERED, "label": "supported"})
        elif "raised" in sentence:
            verdicts.append({"number": int(number), "quote": LOWERED, "label": "not_supported"})
        elif "invented" in sentence:
            quote = "Drug X cured every patient"
            verdicts.append({"number": int(number), "quote": quote, "label": "supported"})
        else:
            verdicts.append({"number": int(number), "quote": None, "label": "cant_tell"})
    for verdict in verdicts:
        verdict["reason"] = "Read from the abstract."
    return {"verdicts": verdicts}


def _write_items(data_dir: Path) -> None:
    scifact = [
        claim_item(1, sentence="Drug X lowered blood pressure."),
        claim_item(2, gold="CONTRADICT", sentence="Drug X raised blood pressure."),
        claim_item(3, gold="NOT_ENOUGH_INFO", sentence="Drug X helps sleep.", paper="scifact:2"),
    ]
    integrity = [
        claim_item(
            n,
            dataset=CITATION_INTEGRITY,
            gold=gold,
            fine=fine,
            paper="pmid:9",
            abstract=OTHER_ABSTRACT + " " + ABSTRACT,
            sentence=sentence,
            meta={"evidence_in_abstract": evidence},
        )
        for n, gold, fine, sentence, evidence in [
            (1, "ACCURATE", "ACCURATE", "In the trial, drug X lowered pressure [1].", True),
            (2, "ACCURATE", "ACCURATE", "The drug raised pressure in some arms [1].", False),
            (3, "NOT_ACCURATE", "CONTRADICT", "Drug X invented results [1].", True),
            (4, "IRRELEVANT", "IRRELEVANT", "Masks reduce spread [1].", None),
        ]
    ]
    write_claim_items(items_path(SCIFACT, data_dir), scifact)
    write_claim_items(items_path(CITATION_INTEGRITY, data_dir), integrity)


def _open(fake: FakeGroq, clock: FakeTime) -> Any:
    @contextlib.asynccontextmanager
    async def open_client(settings: Settings) -> AsyncIterator[GroqClient]:
        assert settings.llm
        assert settings.user_agent == "citevet-bench"
        budget = OneModelBudget(None, model=JUDGE_MODEL, max_calls=settings.max_llm_calls)
        async with make_client(llm_settings(settings), fake, clock=clock, budget=budget) as client:
            yield client

    return open_client


async def test_run_judges_every_claim_and_records_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CITEVET_USER_AGENT", raising=False)
    data_dir, results_root = tmp_path / "data", tmp_path / "results"
    _write_items(data_dir)
    fake = FakeGroq()
    fake.add(*[_verdicts_reply() for _ in range(3)])
    clock = FakeTime()
    window = TokenWindow(clock=clock, sleep=clock.sleep)
    options = RunOptions(version="9.9.9", max_calls=10, max_tokens=50_000)
    outcome = await claims_eval.run(
        options,
        results_root=results_root,
        data_dir=data_dir,
        open_client=_open(fake, clock),
        window=window,
    )
    assert outcome.claims == 7
    assert outcome.batches == 3
    assert outcome.stopped is None
    assert fake.models == [JUDGE_MODEL] * 3
    scifact = read_claim_results(results_path("9.9.9", SCIFACT, results_root))
    assert [scifact[key].label for key in sorted(scifact)] == [
        "supported",
        "not_supported",
        "cant_tell",
    ]
    integrity = read_claim_results(results_path("9.9.9", CITATION_INTEGRITY, results_root))
    guarded = integrity["citation_integrity:003"]
    assert (guarded.label, guarded.model_label, guarded.quote_found) == (
        "cant_tell",
        "supported",
        False,
    )
    meta = ClaimsRunMeta.model_validate_json((results_root / "9.9.9" / META_NAME).read_text())
    assert meta.judge.model == JUDGE_MODEL
    assert meta.judge.prompt_sha256 == hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
    # Two SciFact claims share an abstract; the judge allows 512 + 128 tokens per sentence.
    assert meta.judge.requested == {
        f"{JUDGE_MODEL}, low, 640": 1,
        f"{JUDGE_MODEL}, low, 768": 1,
        f"{JUDGE_MODEL}, low, 1024": 1,
    }
    assert meta.usage().requests == 3
    assert meta.usage(SCIFACT).requests == 2
    assert set(meta.data) == {"scifact_dev.jsonl", "citation_integrity_dev.jsonl"}

    # Everything is stored, so a second run sends nothing (the fake has no replies left).
    again = await claims_eval.run(
        options,
        results_root=results_root,
        data_dir=data_dir,
        open_client=_open(fake, clock),
        window=window,
    )
    assert again.claims == 0
    assert len(fake.bodies) == 3
    meta = ClaimsRunMeta.model_validate_json((results_root / "9.9.9" / META_NAME).read_text())
    assert len(meta.sessions) == 1

    metrics = write_metrics("9.9.9", results_root)
    assert metrics.scifact is not None
    assert metrics.scifact.accuracy.k == 3
    assert metrics.citation_integrity is not None
    assert metrics.citation_integrity.false_alarms.k == 1
    assert metrics.citation_integrity.misses.k == 0
    assert metrics.citation_integrity.guard_changed.k == 1
    assert metrics.citation_integrity_before_guard is not None
    assert metrics.citation_integrity_before_guard.misses.k == 1
    assert metrics.cost[SCIFACT].requests == 2
    assert metrics.cost[SCIFACT].models == {JUDGE_MODEL: 3}
    assert metrics.judge["reasoning_effort"] == "low"
    folder = results_root / "9.9.9"
    assert json.loads((folder / CLAIMS_METRICS_JSON).read_text())["version"] == "9.9.9"
    tables = (folder / TABLES_NAME).read_text()
    assert "### Claim check on SciFact (3 claim–abstract pairs)" in tables
    assert "False alarms: `not_supported` on ACCURATE" in tables


def _verdicts_reply() -> Any:
    return lambda body: ok(_verdicts_for(body), prompt_tokens=700, completion_tokens=200)


async def test_run_respects_the_caps_over_sessions(tmp_path: Path) -> None:
    data_dir, results_root = tmp_path / "data", tmp_path / "results"
    _write_items(data_dir)
    fake = FakeGroq()
    fake.add(*[_verdicts_reply() for _ in range(3)])
    clock = FakeTime()
    window = TokenWindow(clock=clock, sleep=clock.sleep)
    first = RunOptions(datasets=(SCIFACT,), version="1.0", max_calls=1)
    outcome = await claims_eval.run(
        first,
        results_root=results_root,
        data_dir=data_dir,
        open_client=_open(fake, clock),
        window=window,
    )
    assert outcome.claims == 2
    assert outcome.stopped is not None
    with pytest.raises(BenchError, match="caps are used up"):
        await claims_eval.run(
            first,
            results_root=results_root,
            data_dir=data_dir,
            open_client=_open(fake, clock),
            window=window,
        )
    more = RunOptions(datasets=(SCIFACT,), version="1.0", max_calls=2)
    outcome = await claims_eval.run(
        more,
        results_root=results_root,
        data_dir=data_dir,
        open_client=_open(fake, clock),
        window=window,
    )
    assert outcome.claims == 1
    assert len(read_claim_results(results_path("1.0", SCIFACT, results_root))) == 3


async def test_run_refuses_results_of_another_judge(tmp_path: Path) -> None:
    data_dir, results_root = tmp_path / "data", tmp_path / "results"
    _write_items(data_dir)
    stale = ClaimsRunMeta(
        version="1.0", judge=judge_info().model_copy(update={"prompt_sha256": "0" * 64})
    )
    (results_root / "1.0").mkdir(parents=True)
    (results_root / "1.0" / META_NAME).write_text(stale.model_dump_json())
    fake, clock = FakeGroq(), FakeTime()
    options = RunOptions(datasets=(SCIFACT,), version="1.0")
    with pytest.raises(BenchError, match="another judge"):
        await claims_eval.run(
            options, results_root=results_root, data_dir=data_dir, open_client=_open(fake, clock)
        )
    assert fake.bodies == []


def test_compute_metrics_needs_results(tmp_path: Path) -> None:
    with pytest.raises(BenchError, match="no claim results"):
        compute_metrics("1.0", tmp_path)


# --- metrics and tables ---------------------------------------------------------------------------


def test_claim_label_metrics() -> None:
    def claims(expected: str, labels: Sequence[str]) -> list[JudgedClaim]:
        return [JudgedClaim(expected, label, label, True) for label in labels]

    judged = (
        claims("supported", ["supported", "supported", "cant_tell"])
        + claims("not_supported", ["cant_tell", "cant_tell"])
        + claims("cant_tell", ["cant_tell", "supported"])
        + [JudgedClaim("supported", "cant_tell", "supported", False)]
    )
    metrics = claim_label_metrics(judged)
    assert metrics.n == 8
    assert (metrics.accuracy.k, metrics.accuracy.n) == (3, 8)
    assert metrics.confusion["supported"] == {"supported": 2, "not_supported": 0, "cant_tell": 2}
    supported = metrics.per_label["supported"]
    assert (supported.expected, supported.predicted) == (4, 3)
    assert (supported.precision.k, supported.recall.k) == (2, 2)
    assert metrics.per_label["not_supported"].f1 == 0.0
    assert metrics.per_label["not_supported"].precision.rate is None
    f1s = [2 * 2 / (2 * 2 + 1 + 2), 0.0, 2 * 1 / (2 * 1 + 4 + 1)]
    assert metrics.macro_f1 == pytest.approx(sum(f1s) / 3)
    assert (metrics.abstain.k, metrics.quotes_found.k, metrics.quotes_found.n) == (5, 7, 8)
    assert metrics.guard_changed.k == 1
    low, high = metrics.accuracy.low, metrics.accuracy.high
    assert low is not None
    assert high is not None
    assert low < 3 / 8 < high


def test_integrity_metrics() -> None:
    judged = [
        JudgedClaim("ACCURATE", "supported", "supported", True, True),
        JudgedClaim("ACCURATE", "not_supported", "not_supported", True, False),
        JudgedClaim("ACCURATE", "cant_tell", "cant_tell", None, False),
        JudgedClaim("NOT_ACCURATE", "supported", "supported", True, True, "OVERSIMPLIFY"),
        JudgedClaim("NOT_ACCURATE", "not_supported", "not_supported", True, True, "CONTRADICT"),
        JudgedClaim("IRRELEVANT", "cant_tell", "cant_tell", None, None, "IRRELEVANT"),
        JudgedClaim("IRRELEVANT", "not_supported", "not_supported", True, None, "IRRELEVANT"),
    ]
    metrics = integrity_metrics(judged)
    assert (metrics.false_alarms.k, metrics.false_alarms.n) == (1, 3)
    assert (metrics.misses.k, metrics.misses.n) == (1, 4)
    assert metrics.misses_by_label["NOT_ACCURATE"].k == 1
    assert metrics.misses_by_label["IRRELEVANT"].k == 0
    assert (metrics.abstain.k, metrics.abstain.n) == (2, 7)
    assert metrics.abstain_by_label["IRRELEVANT"].k == 1
    assert (metrics.flag_precision.k, metrics.flag_precision.n) == (2, 3)
    assert (metrics.answered_correct.k, metrics.answered_correct.n) == (3, 5)
    assert metrics.by_evidence["ACCURATE/body"] == {
        "supported": 0,
        "not_supported": 1,
        "cant_tell": 1,
    }
    assert set(metrics.by_type) == {"CONTRADICT", "OVERSIMPLIFY"}
    assert metrics.counts["NOT_ACCURATE"]["supported"] == 1


def test_before_guard_restores_the_model_labels() -> None:
    judged = [
        JudgedClaim("not_supported", "cant_tell", "not_supported", False),
        JudgedClaim("supported", "supported", "supported", True),
        JudgedClaim("cant_tell", "cant_tell", None, None),
    ]
    assert [claim.label for claim in before_guard(judged)] == [
        "not_supported",
        "supported",
        "cant_tell",
    ]
    assert claim_label_metrics(before_guard(judged)).accuracy.k == 3
    assert claim_label_metrics(judged).accuracy.k == 2


def test_summary_tables_show_the_rates_before_the_guard() -> None:
    judged = [
        JudgedClaim("not_supported", "cant_tell", "not_supported", False),
        JudgedClaim("supported", "supported", "supported", True),
    ]
    text = scifact_summary_table(
        claim_label_metrics(judged), claim_label_metrics(before_guard(judged))
    )
    assert "| Measure | Value (95% CI) | Count | Before the guard |" in text
    assert "| `not_supported` recall | 0.0% (0.0–79.3) | 0/1 | 100.0% (20.7–100.0) |" in text
    assert "Macro-F1: 0.33 (1.00 before the guard)." in text


def test_claims_tables_show_both_datasets() -> None:
    from bench.metrics import ClaimCost, ClaimsMetrics

    scifact = claim_label_metrics([JudgedClaim("supported", "supported", "supported", True)])
    integrity = integrity_metrics(
        [
            JudgedClaim("ACCURATE", "cant_tell", "cant_tell", None, False),
            JudgedClaim("NOT_ACCURATE", "supported", "supported", True, True, "MISQUOTE"),
        ]
    )
    metrics = ClaimsMetrics(
        version="0.6.0",
        judge={"model": JUDGE_MODEL, "prompt_sha256": "ab" * 32, "reasoning_effort": "low"},
        scifact=scifact,
        citation_integrity=integrity,
        cost={SCIFACT: ClaimCost(claims=1, batches=1, requests=1, prompt_tokens=900)},
    )
    text = claims_tables(metrics)
    assert "`openai/gpt-oss-120b`" in text
    assert "instructions sha256 `abababababab`" in text
    assert "| SUPPORT (`supported`) | 1 | 0 | 0 | 1 |" in text
    assert "| NOT_ACCURATE: MISQUOTE | 1 | 1 | 0 | 0 |" in text
    assert "Before the guard" not in text
    assert "| ACCURATE | only in the body | 1 | 0 | 0 | 1 |" in text
    assert "| scifact | 1 | 1 | 1 | 0 | 900 | 0 | 900 | — |" in text
