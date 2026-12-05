"""Tests for the generator of invented references (no network: every service is mocked)."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

import bench.invent as inv
from citevet.extract.bib import parse_bib

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "bench" / "invent"
KEY = "gsk_test_not_a_real_key"


def fixture(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return data


def reference(area: str, title: str, **changes: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "area": area,
        "kind": "article",
        "title": title,
        "authors": [{"given": "Ana", "family": "Ribeiro"}],
        "venue": "Physical Review E",
        "year": 2020,
        "volume": None,
        "number": None,
        "pages": None,
    }
    return entry | changes


def answer(references: list[dict[str, Any]], created: int = 1796342400) -> dict[str, Any]:
    content = json.dumps({"references": references})
    return {
        "created": created,
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
    }


def candidate(area: str, title: str, request: int = 0) -> inv.Candidate:
    model = inv.InventedReference.model_validate(reference(area, title))
    return inv.Candidate(model, request, "f" * 64, "2026-12-04")


class Recorder:
    """A sleep that only records how long it was asked to wait."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


# --- The request -------------------------------------------------------------------------------


def test_quotas_spread_sixty_references_over_the_areas() -> None:
    totals: Counter[str] = Counter()
    for request in range(inv.REQUESTS):
        quotas = inv.area_quotas(request)
        assert sum(quotas.values()) == 20
        totals.update(quotas)
    assert sum(totals.values()) == 60
    assert totals["ml"] == 12
    assert min(totals.values()) == 6
    assert set(totals) == set(inv.AREAS)


def test_schema_follows_strict_mode_rules() -> None:
    def check(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert sorted(node["required"]) == sorted(node["properties"])
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    schema = inv.response_schema()
    check(schema)
    item = schema["properties"]["references"]["items"]
    assert item["properties"]["area"]["enum"] == list(inv.AREAS)
    assert item["properties"]["pages"]["type"] == ["string", "null"]


def test_messages_name_the_quotas_and_the_titles_to_avoid() -> None:
    messages = inv.build_messages(1, ["An earlier invented title about quasars"])
    assert [message["role"] for message in messages] == ["system", "user"]
    text = messages[1]["content"]
    assert "Write 20 invented references" in text
    assert "- 3 in astrophysics [astrophysics]" in text
    assert "- An earlier invented title about quasars" in text
    assert "Do not repeat" not in inv.build_messages(0)[1]["content"]


def test_body_asks_for_strict_json_and_its_hash_is_stable() -> None:
    body = inv.request_body(inv.build_messages(0))
    assert body["model"] == "openai/gpt-oss-20b"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    digest = inv.prompt_hash(body)
    assert digest == inv.prompt_hash(json.loads(json.dumps(body)))
    assert digest != inv.prompt_hash(inv.request_body(inv.build_messages(1)))
    assert len(digest) == 64


# --- The answer --------------------------------------------------------------------------------


def test_answer_keeps_only_usable_references() -> None:
    candidates = inv.parse_answer(fixture("groq_answer.json"), request=0, digest="d" * 64)
    titles = [found.reference.title for found in candidates]
    assert titles == [
        "Tidal disruption flares as probes of intermediate-mass black hole demographics in "
        "dwarf galaxies",
        "Grain boundary segregation and creep resistance in additively manufactured nickel "
        "superalloys",
    ]
    materials = candidates[1]
    assert materials.reference.volume is None
    assert [author.family for author in materials.reference.authors] == ["Hoffmann", "Okafor"]
    assert {found.generated for found in candidates} == {"2026-12-04"}
    assert {found.prompt_sha256 for found in candidates} == {"d" * 64}


def test_answer_that_is_not_json_is_an_error() -> None:
    payload = {
        "choices": [{"message": {"content": '{"references": [{'}, "finish_reason": "length"}]
    }
    with pytest.raises(inv.ServiceError, match="'length'"):
        inv.parse_answer(payload, request=0, digest="d")


# --- HTTP --------------------------------------------------------------------------------------


def test_send_waits_as_told_after_a_429() -> None:
    statuses = iter([429, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        headers = {"retry-after": "7"} if status == 429 else {}
        return httpx.Response(status, json={}, headers=headers)

    counts: Counter[str] = Counter()
    sleep = Recorder()
    with inv.make_client(counts, transport=httpx.MockTransport(handler)) as client:
        response = inv.send(client, "GET", "https://api.test/x", sleep=sleep)
    assert response.status_code == 200
    assert sleep.waits == [7.5]
    assert counts == {"api.test": 2}


def test_send_gives_up_when_asked_to_wait_too_long() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "3600"})

    with (
        inv.make_client(Counter(), transport=httpx.MockTransport(handler)) as client,
        pytest.raises(inv.ServiceError, match="wait 3600 s"),
    ):
        inv.send(client, "GET", "https://api.test/x", sleep=Recorder())


def test_throttle_spaces_requests() -> None:
    now = [100.0]
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    throttle = inv.Throttle(1.1, clock=lambda: now[0], sleep=sleep)
    throttle.wait()
    now[0] += 0.3
    throttle.wait()
    now[0] += 5.0
    throttle.wait()
    assert waits == [pytest.approx(0.8)]


# --- Filtering ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Électron <i>spin</i> waves: a review!", "electron spin waves a review"),
        ("Graph-based   learning &amp; inference", "graph based learning inference"),
        ("ZÜRICH naïve", "zurich naive"),
    ],
)
def test_normalize_title(text: str, expected: str) -> None:
    assert inv.normalize_title(text) == expected


def test_near_duplicates_are_dropped_in_favour_of_the_first() -> None:
    first = candidate("ml", "Contrastive pretraining for sparse graph transformers")
    repeat = candidate("ml", "Contrastive Pre-training for Sparse Graph Transformers")
    other = candidate("ml", "Calibrated uncertainty for protein folding ensembles")
    kept, dropped = inv.drop_near_duplicates([first, repeat, other])
    assert kept == [first, other]
    assert dropped == [repeat]


def test_hits_are_read_with_and_without_subtitles() -> None:
    hits = inv.parse_hits(fixture("crossref_search.json"))
    assert hits[0].titles == (
        "Tidal disruption flares as probes of intermediate-mass black hole demographics",
        "Tidal disruption flares as probes of intermediate-mass black hole demographics "
        "in dwarf galaxies",
    )
    assert hits[2] == inv.Hit("10.1000/no-title", ())
    with pytest.raises(inv.ServiceError):
        inv.parse_hits({"message": {}})


def crossref_handler(
    seen: list[httpx.Request], payload: dict[str, Any]
) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=payload)

    return handler


def services(
    tmp_path: Path,
    groq: Callable[[httpx.Request], httpx.Response],
    crossref: Callable[[httpx.Request], httpx.Response],
    counts: Counter[str],
) -> inv.Services:
    return inv.Services(
        groq=inv.make_client(counts, transport=httpx.MockTransport(groq)),
        crossref=inv.make_client(counts, transport=httpx.MockTransport(crossref)),
        key=KEY,
        cache=tmp_path / "cache",
        sleep=Recorder(),
        throttle=inv.Throttle(1.1, clock=lambda: 0.0, sleep=Recorder()),
    )


def unused(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"unexpected request to {request.url}")


def test_crossref_check_drops_exact_titles_and_notes_the_closest(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    counts: Counter[str] = Counter()
    run = services(
        tmp_path, unused, crossref_handler(seen, fixture("crossref_search.json")), counts
    )
    known = candidate(
        "astrophysics",
        "Tidal Disruption Flares as Probes of Intermediate-Mass Black Hole Demographics in "
        "Dwarf Galaxies",
    )
    new = candidate("astrophysics", "Magnetar giant flares in globular cluster cores")
    kept, dropped = inv.check_crossref(run, [known, new])
    assert [found for found, _ in dropped] == [known]
    assert dropped[0][1].doi == "10.1093/mnras/stab1234"
    assert [found.reference for found in kept] == [new.reference]
    closest = kept[0].closest
    assert closest is not None
    assert closest["doi"] in {"10.1093/mnras/stab1234", "10.3847/1538-4357/ac0001"}
    assert 0 < closest["similarity"] < 100

    request = seen[0]
    assert request.url.path == "/works"
    assert request.url.params["rows"] == "5"
    assert request.url.params["query.bibliographic"] == known.reference.title
    assert "mailto" not in request.url.params
    assert request.headers["user-agent"] == "citevet-bench"

    # A second check is answered from the cache.
    inv.check_crossref(run, [known, new])
    assert counts == {"api.crossref.org": 2}


# --- Selection and output ----------------------------------------------------------------------


def test_selection_is_proportional_and_interleaved() -> None:
    pool = [candidate("ml", f"Machine learning title number {n}") for n in range(8)]
    pool += [candidate("economics", f"Economics title number {n}") for n in range(4)]
    chosen = inv.select(pool, 6)
    assert Counter(found.reference.area for found in chosen) == {"ml": 4, "economics": 2}
    assert [found.reference.area for found in chosen[:3]] == ["ml", "economics", "ml"]
    with pytest.raises(inv.ServiceError, match="only 12"):
        inv.select(pool, 13)


def test_items_alternate_splits_and_hold_parseable_bibtex() -> None:
    chosen = [
        candidate("ml", "Sparse mixture routing for low resource speech translation"),
        candidate("economics", "Household debt overhang and regional consumption volatility"),
        candidate("biology", "Chromatin accessibility atlas of regenerating axolotl limb tissue"),
    ]
    items = inv.to_items(chosen)
    assert [item.id for item in items] == [
        "seeded:invented:01",
        "seeded:invented:02",
        "seeded:invented:03",
    ]
    assert [item.split for item in items] == ["dev", "test", "dev"]
    for item, found in zip(items, chosen, strict=True):
        assert (item.dataset, item.label, item.fault, item.kind) == (
            "seeded",
            "problem",
            "invented",
            "bibtex",
        )
        assert item.meta == {
            "area": found.reference.area,
            "model": "openai/gpt-oss-20b",
            "generated": "2026-12-04",
            "prompt_sha256": "f" * 64,
        }
        assert item.bibtex is not None
        result = parse_bib(item.bibtex)
        assert result.problems == []
        assert result.references[0].title == found.reference.title
        assert result.references[0].authors[0].family == "Ribeiro"


def test_entry_writes_journal_or_booktitle_and_page_ranges() -> None:
    model = inv.InventedReference.model_validate(
        reference(
            "ml",
            "Adaptive token pruning for streaming video transformers",
            kind="inproceedings",
            venue="Advances in Neural Information Processing Systems",
            volume="35",
            pages="1203-1215",
            authors=[{"given": "Jae-won", "family": "Park"}, {"given": "M.", "family": "Ochoa"}],
        )
    )
    entry = inv.invented_entry(model)
    assert entry.startswith("@inproceedings{park2020adaptive,")
    assert "booktitle = {Advances in Neural Information Processing Systems}" in entry
    assert "pages = {1203--1215}" in entry
    assert "author = {Park, Jae-won and Ochoa, M.}" in entry


# --- A whole run -------------------------------------------------------------------------------


def test_run_generates_filters_and_selects(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    answers = iter(
        [
            answer(
                [
                    reference("ml", "Sparse adapters for multilingual speech recognition models"),
                    reference("ml", "Sparse Adapters for Multilingual Speech Recognition Models"),
                    reference("economics", "Tariff pass-through and retail price rigidity"),
                ]
            ),
            answer([reference("biology", "Single-cell lineage tracing of coral symbiosis onset")]),
            answer(
                [
                    reference("astrophysics", "A known title that Crossref already has indexed"),
                    reference(
                        "materials", "Hydride embrittlement maps for additively built titanium"
                    ),
                ]
            ),
        ]
    )
    groq_requests: list[httpx.Request] = []

    def groq(request: httpx.Request) -> httpx.Response:
        groq_requests.append(request)
        return httpx.Response(200, json=next(answers))

    def crossref(request: httpx.Request) -> httpx.Response:
        title = request.url.params["query.bibliographic"]
        found = [{"DOI": "10.1/known", "title": [title]}] if "known title" in title else []
        return httpx.Response(200, json={"message": {"items": found}})

    counts: Counter[str] = Counter()
    caplog.set_level(logging.DEBUG)
    outcome = inv.run(services(tmp_path, groq, crossref, counts), keep=4)

    assert (outcome.generated, outcome.near_duplicates, outcome.on_crossref) == (6, 1, 1)
    assert sorted(found.reference.area for found in outcome.kept) == [
        "biology",
        "economics",
        "materials",
        "ml",
    ]
    assert counts == {"api.groq.com": 3, "api.crossref.org": 5}
    assert all(r.headers["authorization"] == f"Bearer {KEY}" for r in groq_requests)
    later = json.loads(groq_requests[2].content)["messages"][1]["content"]
    assert "Single-cell lineage tracing of coral symbiosis onset" in later
    assert KEY not in caplog.text
    cached = sorted(path.name for path in (tmp_path / "cache").glob("groq-*.json"))
    assert [name[:7] for name in cached] == ["groq-1-", "groq-2-", "groq-3-"]
    assert all(KEY not in path.read_text() for path in (tmp_path / "cache").rglob("*.json"))

    # Everything is cached now: a second run sends nothing.
    again = inv.run(services(tmp_path, unused, unused, Counter()), keep=4)
    assert [found.reference for found in again.kept] == [found.reference for found in outcome.kept]


def test_groq_errors_are_reported_without_the_request(tmp_path: Path) -> None:
    def groq(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})

    run = services(tmp_path, groq, unused, Counter())
    with pytest.raises(inv.ServiceError, match="HTTP 401: Invalid API Key") as raised:
        inv.generate(run)
    assert KEY not in str(raised.value)


def test_main_needs_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(SystemExit) as raised:
        inv.main([])
    assert raised.value.code == 2
