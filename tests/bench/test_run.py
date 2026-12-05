from __future__ import annotations

import contextlib
import json
import shutil
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeFetcher
from unit.llm.groq_fake import TEST_KEY, FakeGroq, llm_settings, make_client, ok

import bench.run as bench_run
from bench.common import Item, read_items, sha256_file, write_items
from bench.run import (
    CONFIGS,
    BenchError,
    Config,
    ResultLine,
    ResultsFile,
    RunOptions,
    bench_settings,
    check_with_pipeline,
    dataset_files,
    load_dataset,
    read_meta,
    read_results,
    result_line,
    run_dataset,
    to_reference,
)
from citevet.config import ALL_SOURCES, Settings
from citevet.llm.client import DEFAULT_MODEL, GroqClient
from citevet.models import (
    AgentStep,
    Attempt,
    AttemptStatus,
    Author,
    CheckResult,
    FieldName,
    Flag,
    Issue,
    Match,
    Reference,
    Report,
    Severity,
    SourceStats,
    Verdict,
    Work,
)
from citevet.net.types import Fetcher

FIXTURES = Path(__file__).parent.parent / "fixtures"
SAMPLE = FIXTURES / "bench" / "sample_data"
DEV_IDS = [f"real:2101.00001:{n:03d}" for n in range(1, 9)]
TEST_IDS = [f"real:2202.00002:{n:03d}" for n in range(1, 8)]


def freeze(data: Path) -> None:
    """Record the hashes of every item file that holds test items."""
    hashes = {
        path.relative_to(data).as_posix(): sha256_file(path)
        for path in sorted(data.rglob("*.jsonl"))
        if any(item.split == "test" for item in _items(path))
    }
    (data / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")


def _items(path: Path) -> list[Item]:
    try:
        return read_items(path)
    except ValueError:
        return []


@pytest.fixture
def data(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    shutil.copytree(SAMPLE, folder)
    freeze(folder)
    return folder


@dataclass
class StatsFetcher(FakeFetcher):
    """A fetcher that also keeps request counters, as the real client does."""

    counters: dict[str, SourceStats] = field(default_factory=dict)

    def stats(self) -> dict[str, SourceStats]:
        return {name: stats.model_copy() for name, stats in self.counters.items()}


@dataclass
class FakeCheck:
    """Gives each reference the verdict its table says, one source attempt each."""

    verdicts: Mapping[str, Verdict] = field(default_factory=dict)
    default: Verdict = Verdict.VERIFIED
    chunks: list[list[str]] = field(default_factory=list)
    seen_settings: list[Settings] = field(default_factory=list)
    seen_configs: list[Config] = field(default_factory=list)
    seen_models: list[GroqClient | None] = field(default_factory=list)

    async def __call__(
        self,
        references: Sequence[Reference],
        settings: Settings,
        http: Fetcher,
        *,
        config: Config,
        llm: GroqClient | None,
    ) -> Report:
        self.chunks.append([ref.id for ref in references])
        self.seen_settings.append(settings)
        self.seen_configs.append(config)
        self.seen_models.append(llm)
        if isinstance(http, StatsFetcher):
            counter = http.counters.setdefault("crossref", SourceStats())
            counter.requests += len(references)
            counter.cache_hits += 1
        results = [
            CheckResult(
                reference=ref,
                verdict=self.verdicts.get(ref.id, self.default),
                summary=f"checked {ref.id}",
                attempts=[
                    Attempt(
                        source="crossref",
                        method="search",
                        status=AttemptStatus.NO_MATCH,
                        elapsed_ms=250,
                    )
                ],
            )
            for ref in references
        ]
        return Report(version="0.0.0", created_at=datetime.now(UTC), results=results)

    @property
    def checked(self) -> list[str]:
        return [item_id for chunk in self.chunks for item_id in chunk]


def client_opener(
    client: Fetcher,
) -> Callable[[Settings], contextlib.AbstractAsyncContextManager[Fetcher]]:
    @contextlib.asynccontextmanager
    async def open_client(settings: Settings) -> AsyncIterator[Fetcher]:
        yield client

    return open_client


def model_opener(
    model: GroqClient | None, opened: list[Settings] | None = None
) -> Callable[[Settings], contextlib.AbstractAsyncContextManager[GroqClient | None]]:
    @contextlib.asynccontextmanager
    async def open_model(settings: Settings) -> AsyncIterator[GroqClient | None]:
        if opened is not None:
            opened.append(settings)
        yield model if settings.llm else None

    return open_model


def options(data: Path, tmp_path: Path, **overrides: Any) -> RunOptions:
    values: dict[str, Any] = {
        "dataset": "real",
        "version": "9.9.9",
        "git_commit": "abc1234",
        "data_dir": data,
        "results_root": tmp_path / "results",
        "cache_path": tmp_path / "cache.sqlite3",
        "chunk_size": 3,
    }
    values.update(overrides)
    return RunOptions(**values)


async def run(
    opts: RunOptions,
    check: FakeCheck,
    client: Fetcher | None = None,
    model: GroqClient | None = None,
) -> bench_run.RunSummary:
    return await run_dataset(
        opts,
        check=check,
        open_client=client_opener(client or StatsFetcher()),
        open_model=model_opener(model),
    )


def stored_ids(opts: RunOptions) -> list[str]:
    path = opts.results_root / opts.version / f"{opts.name}.jsonl"
    return [record.id for record in read_results(path)]


# --- datasets -----------------------------------------------------------------------------------


def test_dataset_files_come_from_a_folder_an_external_file_or_the_seeded_splits(
    data: Path,
) -> None:
    seeded = data / "seeded"
    write_items(seeded / "dev.jsonl", [])
    assert [p.name for p in dataset_files("real", data)] == ["dev.jsonl", "test.jsonl"]
    assert dataset_files("tinyraw", data) == [data / "external" / "tinyraw.jsonl"]
    # The candidates file next to the seeded splits is raw material, not items.
    assert dataset_files("seeded", data) == [seeded / "dev.jsonl"]
    assert dataset_files("nothing", data) == []
    for name in ("external", "../real", "Real"):
        with pytest.raises(BenchError, match="not a dataset name"):
            dataset_files(name, data)


def test_a_dataset_lists_dev_items_before_test_items(data: Path) -> None:
    dataset = load_dataset("real", data)

    assert [item.id for item in dataset.items] == DEV_IDS + TEST_IDS
    assert dataset.counts() == {"dev": 8, "test": 7}
    assert set(dataset.hashes()) == {"real/dev.jsonl", "real/test.jsonl"}


def test_items_of_another_dataset_or_repeated_ids_are_refused(data: Path) -> None:
    items = read_items(data / "real" / "dev.jsonl")
    write_items(
        data / "real" / "extra.jsonl",
        [items[0].model_copy(update={"id": "x:1", "dataset": "other"})],
    )
    with pytest.raises(BenchError, match="belongs to dataset 'other'"):
        load_dataset("real", data)

    write_items(data / "real" / "extra.jsonl", [items[0]])
    with pytest.raises(BenchError, match="appears more than once"):
        load_dataset("real", data)

    with pytest.raises(BenchError, match="no item files"):
        load_dataset("missing", data)


def test_references_take_the_item_id_and_raw_text_is_searched_for_identifiers(data: Path) -> None:
    real = load_dataset("real", data).items
    reference = to_reference(real[2], index=4)
    assert (reference.id, reference.index, reference.key) == (real[2].id, 4, "lecun2015deep")
    assert reference.doi == "10.1038/nature14539"

    raw = load_dataset("tinyraw", data).items
    assert to_reference(raw[0]).doi == "10.1038/nature14539"
    assert to_reference(raw[2]).arxiv_id == "1706.03762"
    assert to_reference(raw[1]).raw.startswith("Smith, J., Doe, A.")

    double = real[0].model_copy(update={"bibtex": "@misc{a, title={A}}\n@misc{b, title={B}}"})
    with pytest.raises(BenchError, match="expected one BibTeX entry, found 2"):
        to_reference(double)
    with pytest.raises(BenchError, match="no reference text"):
        to_reference(raw[0].model_copy(update={"raw": "  "}))


def test_raw_items_become_references_as_a_pasted_list_reads_them() -> None:
    def reference(raw: str) -> Reference:
        item = Item(
            id="tinyraw:test:09", dataset="tinyraw", split="test", label="real", kind="raw", raw=raw
        )
        return to_reference(item, index=3)

    bracketed = reference("S. Weinberg, Cosmology (2008) [0803.1234].")
    preprint = reference("A. Author. A title. arXiv, 2023. doi: 10.48550/arXiv.2301.01234")

    assert (bracketed.id, bracketed.index, bracketed.location) == ("tinyraw:test:09", 3, None)
    assert bracketed.arxiv_id == "0803.1234"
    assert preprint.arxiv_id == "2301.01234"
    # Ten digits that pass the ISBN check count only where the text says ISBN.
    assert reference("J. Smith. A book. Press, 2001. 0-306-40615-2 copies").isbn is None
    assert reference("J. Smith. A book. Press, 2001. ISBN 0-306-40615-2.").isbn == "9780306406157"
    # Fields are left to the pipeline's parsers.
    assert (bracketed.title, bracketed.parsed_by) == (None, None)


# --- settings -----------------------------------------------------------------------------------


@pytest.fixture
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> pytest.MonkeyPatch:
    """No CiteVet variables in the environment, and a .env file that must be ignored."""
    for name in (
        "CITEVET_CONTACT_EMAIL",
        "CONTACT_EMAIL",
        "CITEVET_USER_AGENT",
        "CITEVET_SOURCES",
        "CITEVET_LOOKUP",
        "CITEVET_OFFLINE",
        "CITEVET_OPENALEX_API_KEY",
        "OPENALEX_API_KEY",
        "CITEVET_LLM",
        "CITEVET_MAX_LLM_CALLS",
        "CITEVET_GROQ_API_KEY",
        "GROQ_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    (workdir / ".env").write_text(
        "CITEVET_CONTACT_EMAIL=someone@example.org\nCITEVET_SOURCES=dblp\nCITEVET_LOOKUP=identifiers\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(workdir)
    return monkeypatch


def test_settings_follow_the_config_and_ignore_a_dotenv_file(
    clean_environment: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache = tmp_path / "bench-cache.sqlite3"

    full = bench_settings("full", cache_path=cache)
    crossref = bench_settings("crossref", cache_path=cache, offline=True)
    ids = bench_settings("ids", cache_path=cache)

    assert (full.sources, full.lookup, full.offline) == (ALL_SOURCES, "full", False)
    assert full.contact_email is None
    assert full.http_user_agent == "citevet-bench"
    assert full.cache_path == cache
    assert full.use_cache
    assert crossref.sources == ("crossref", "datacite", "doiorg")
    assert crossref.offline
    assert (ids.sources, ids.lookup) == (ALL_SOURCES, "identifiers")
    with pytest.raises(BenchError, match="unknown config"):
        bench_settings("everything")


def test_contact_address_and_user_agent_come_from_the_environment(
    clean_environment: pytest.MonkeyPatch,
) -> None:
    clean_environment.setenv("CITEVET_CONTACT_EMAIL", "bench@example.org")
    clean_environment.setenv("CITEVET_USER_AGENT", "citevet-bench/2 (+https://example.org)")

    settings = bench_settings("full")

    assert settings.contact_email == "bench@example.org"
    assert settings.http_user_agent == "citevet-bench/2 (+https://example.org)"
    described = bench_run.describe_settings(settings)
    assert described["contact_email"] is True
    assert described["user_agent"] == "custom"
    assert "bench@example.org" not in json.dumps(described)


def test_configs_turn_on_the_rules_the_language_model_and_the_agent(
    clean_environment: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Language-model help and its cap follow the config and the option, not the environment.
    clean_environment.setenv("CITEVET_LLM", "true")
    clean_environment.setenv("CITEVET_MAX_LLM_CALLS", "900")
    clean_environment.setenv("GROQ_API_KEY", TEST_KEY)
    cache = tmp_path / "bench-cache.sqlite3"

    settings = {name: bench_settings(name, cache_path=cache) for name in ("raw", "full", "agent")}
    llm = bench_settings("llm", cache_path=cache, max_llm_calls=120)

    flags = {
        name: (CONFIGS[name].rules, CONFIGS[name].llm, CONFIGS[name].agent)
        for name in ("raw", "full", "llm", "agent")
    }
    assert flags == {
        "raw": (False, False, False),
        "full": (True, False, False),
        "llm": (True, True, False),
        "agent": (True, True, True),
    }
    assert list(CONFIGS)[:4] == ["raw", "full", "llm", "agent"]
    assert [settings[name].llm for name in ("raw", "full", "agent")] == [False, False, True]
    assert (llm.llm, llm.max_llm_calls, settings["agent"].max_llm_calls) == (True, 120, 40)
    assert settings["agent"].sources == ALL_SOURCES
    assert CONFIGS["agent"].describe()["agent"] is True
    described = bench_run.describe_settings(llm)
    assert (described["llm"], described["groq_api_key"], described["max_llm_calls"]) == (
        True,
        True,
        120,
    )
    assert TEST_KEY not in json.dumps(described)
    assert "llm" not in bench_run.describe_settings(settings["full"])
    with pytest.raises(BenchError, match="between 0 and 120"):
        bench_settings("agent", max_llm_calls=121)


# --- result lines -------------------------------------------------------------------------------


def test_a_result_line_keeps_verdict_issue_fields_match_and_source_statuses(data: Path) -> None:
    item = load_dataset("real", data).items[2]
    work = Work(
        source="crossref",
        id="10.1038/nature14539",
        url="https://doi.org/10.1038/nature14539",
        title="Deep learning",
        subtitle="A review",
        authors=[Author(family=name) for name in ("LeCun", "Bengio", "Hinton", "Extra")],
        year=2015,
        years=[2015, 2016],
        venue="Nature",
        doi="10.1038/nature14539",
    )
    result = CheckResult(
        reference=to_reference(item),
        verdict=Verdict.MISMATCH,
        summary="Year differs",
        match=Match(work=work, method="doi", title_score=100.0, author_match=True),
        issues=[
            Issue(field=FieldName.YEAR, severity=Severity.MAJOR, message="year"),
            Issue(field=FieldName.TITLE, severity=Severity.MINOR, message="title"),
            Issue(field=FieldName.YEAR, severity=Severity.MAJOR, message="year again"),
        ],
        flags=[Flag.DUPLICATE, Flag.DOI_SUGGESTED],
        attempts=[
            Attempt(source="crossref", method="doi", status=AttemptStatus.NO_MATCH, elapsed_ms=100),
            Attempt(source="openalex", method="search", status=AttemptStatus.ERROR, elapsed_ms=50),
            Attempt(source="crossref", method="search", status=AttemptStatus.MATCH, elapsed_ms=200),
        ],
    )

    line = result_line(item, "full", result)

    assert (line.id, line.dataset, line.split, line.label, line.config) == (
        item.id,
        "real",
        "dev",
        "real",
        "full",
    )
    assert line.verdict is Verdict.MISMATCH
    assert line.flagged
    assert line.major == [FieldName.YEAR]
    assert line.minor == [FieldName.TITLE]
    # A duplicate flag depends on which items share a chunk, so it is not kept.
    assert line.flags == [Flag.DOI_SUGGESTED]
    assert line.sources == {"crossref": AttemptStatus.MATCH, "openalex": AttemptStatus.ERROR}
    assert line.seconds == 0.35
    assert line.matched is not None
    assert line.matched.title == "Deep learning: A review"
    assert line.matched.authors == ["LeCun", "Bengio", "Hinton"]
    assert (line.matched.years, line.matched.url) == ([2015, 2016], work.url)
    assert ResultLine.model_validate_json(line.model_dump_json()) == line


def test_a_result_line_records_the_parser_the_agent_steps_and_the_match_method(
    data: Path,
) -> None:
    item = load_dataset("tinyraw", data).items[0]
    reference = to_reference(item).model_copy(update={"title": "Deep learning", "parsed_by": "llm"})
    work = Work(source="crossref", id="10.1038/nature14539", title="Deep learning", year=2015)
    steps = [
        AgentStep(action="search_title", args={"source": "crossref", "title": "Deep learning"}),
        AgentStep(action="lookup_doi", args={"doi": "10.1038/nature14539"}, accepted=True),
    ]
    result = CheckResult(
        reference=reference,
        verdict=Verdict.VERIFIED,
        summary="Matches Crossref 10.1038/nature14539",
        match=Match(work=work, method="agent", title_score=100.0, author_match=True),
        agent_trace=steps,
    )

    line = result_line(item, "agent", result)

    assert (line.parsed_by, line.agent_steps) == ("llm", 2)
    assert line.matched is not None
    assert line.matched.method == "agent"
    # Lines stored before these fields existed still read.
    stored = line.model_dump(mode="json", exclude={"parsed_by", "agent_steps"})
    del stored["matched"]["method"]
    older = ResultLine.model_validate(stored)
    assert (older.parsed_by, older.agent_steps, older.matched) == (
        None,
        0,
        line.matched.model_copy(update={"method": None}),
    )


# --- running ------------------------------------------------------------------------------------


async def test_a_run_stores_chunks_and_resumes_where_it_stopped(data: Path, tmp_path: Path) -> None:
    check = FakeCheck(verdicts={DEV_IDS[1]: Verdict.NOT_FOUND})
    client = StatsFetcher()
    first = options(data, tmp_path, limit=4)

    summary = await run(first, check, client)

    assert check.chunks == [DEV_IDS[:3], DEV_IDS[3:4]]
    assert (summary.selected, summary.checked, summary.stored) == (15, 4, 4)
    assert summary.verdicts == {"verified": 3, "not_found": 1}
    assert stored_ids(first) == DEV_IDS[:4]

    check.chunks.clear()
    summary = await run(replace(first, limit=None), check, client)

    assert check.checked == DEV_IDS[4:] + TEST_IDS
    assert (summary.checked, summary.stored) == (11, 15)
    assert stored_ids(first) == DEV_IDS + TEST_IDS
    records = {record.id: record for record in read_results(summary.path)}
    assert records[DEV_IDS[1]].verdict is Verdict.NOT_FOUND
    assert records[DEV_IDS[1]].sources == {"crossref": AttemptStatus.NO_MATCH}

    meta = read_meta(tmp_path / "results" / "9.9.9" / "run_meta.json")
    assert meta is not None
    run_totals = meta.runs["real__full"]
    assert [session.checks for session in run_totals.sessions] == [4, 11]
    assert [session.limit for session in run_totals.sessions] == [4, None]
    assert run_totals.checks == 15
    assert run_totals.sources["crossref"].requests == 4 + 15
    assert meta.git_commit == "abc1234"
    assert meta.datasets["real"].items == {"dev": 8, "test": 7}
    assert meta.datasets["real"].files == load_dataset("real", data).hashes()
    assert meta.configs["full"]["sources"] == list(ALL_SOURCES)
    assert meta.thresholds["title"] == 90.0
    assert run_totals.sessions[0].settings["user_agent"] == "citevet-bench"

    check.chunks.clear()
    summary = await run(first, check)
    assert check.chunks == []
    assert summary.checked == 0


async def test_a_split_and_config_select_items_and_settings(data: Path, tmp_path: Path) -> None:
    check = FakeCheck()
    opts = options(data, tmp_path, split="test", config="ids", offline=True)

    summary = await run(opts, check)

    assert check.checked == TEST_IDS
    assert summary.path.name == "real__ids.jsonl"
    settings = check.seen_settings[0]
    assert (settings.lookup, settings.offline) == ("identifiers", True)


async def test_retry_incomplete_checks_only_incomplete_items_and_replaces_their_lines(
    data: Path, tmp_path: Path
) -> None:
    opts = options(data, tmp_path, split="dev")
    incomplete = {DEV_IDS[1]: Verdict.INCOMPLETE, DEV_IDS[5]: Verdict.INCOMPLETE}
    await run(opts, FakeCheck(verdicts=incomplete))

    retry = FakeCheck(verdicts={DEV_IDS[5]: Verdict.INCOMPLETE})
    summary = await run(replace(opts, mode="retry"), retry)

    assert retry.checked == [DEV_IDS[1], DEV_IDS[5]]
    assert summary.checked == 2
    records = read_results(summary.path)
    assert [record.id for record in records] == DEV_IDS
    verdicts = {record.id: record.verdict for record in records}
    assert verdicts[DEV_IDS[1]] is Verdict.VERIFIED
    assert verdicts[DEV_IDS[5]] is Verdict.INCOMPLETE
    meta = read_meta(summary.path.parent / "run_meta.json")
    assert meta is not None
    assert [session.mode for session in meta.runs["real__full"].sessions] == ["resume", "retry"]


async def test_fresh_discards_the_stored_results_of_the_selected_split(
    data: Path, tmp_path: Path
) -> None:
    opts = options(data, tmp_path)
    await run(opts, FakeCheck(default=Verdict.NOT_FOUND))

    check = FakeCheck()
    await run(replace(opts, split="dev", mode="fresh", limit=2), check)

    assert check.checked == DEV_IDS[:2]
    records = {
        record.id: record.verdict
        for record in read_results(opts.results_root / "9.9.9" / "real__full.jsonl")
    }
    assert set(records) == set(DEV_IDS[:2] + TEST_IDS)
    assert {records[item_id] for item_id in TEST_IDS} == {Verdict.NOT_FOUND}
    assert {records[item_id] for item_id in DEV_IDS[:2]} == {Verdict.VERIFIED}


async def test_test_items_run_only_while_their_file_matches_its_frozen_hash(
    data: Path, tmp_path: Path
) -> None:
    test_file = data / "real" / "test.jsonl"
    items = read_items(test_file)
    write_items(test_file, items[:-1])
    check = FakeCheck()

    with pytest.raises(BenchError, match=r"real/test.jsonl has changed since its test split"):
        await run(options(data, tmp_path), check)
    assert check.chunks == []

    (data / "hashes.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(BenchError, match="has no hash for it"):
        await run(options(data, tmp_path, split="test"), check)

    await run(options(data, tmp_path, split="dev"), check)
    assert check.checked == DEV_IDS


async def test_a_refused_fresh_run_keeps_the_stored_results(data: Path, tmp_path: Path) -> None:
    opts = options(data, tmp_path)
    await run(opts, FakeCheck())
    test_file = data / "real" / "test.jsonl"
    write_items(test_file, read_items(test_file)[:-1])

    with pytest.raises(BenchError, match="has changed since its test split was frozen"):
        await run(replace(opts, mode="fresh"), FakeCheck())

    assert stored_ids(opts) == DEV_IDS + TEST_IDS


async def test_results_older_than_the_data_need_a_fresh_run(data: Path, tmp_path: Path) -> None:
    opts = options(data, tmp_path, split="dev")
    await run(opts, FakeCheck())
    dev_file = data / "real" / "dev.jsonl"
    items = read_items(dev_file)
    changed = items[0].model_copy(
        update={"bibtex": (items[0].bibtex or "").replace("2017", "2018")}
    )
    write_items(dev_file, [changed, *items[1:]])

    with pytest.raises(BenchError, match="predate changes to the dataset"):
        await run(opts, FakeCheck())

    check = FakeCheck()
    await run(replace(opts, mode="fresh"), check)
    assert check.checked == DEV_IDS


async def test_a_line_cut_short_by_an_interruption_is_dropped_and_checked_again(
    data: Path, tmp_path: Path
) -> None:
    opts = options(data, tmp_path, split="dev", limit=3)
    summary = await run(opts, FakeCheck())
    text = summary.path.read_text(encoding="utf-8")
    summary.path.write_text(text[: len(text) - 40], encoding="utf-8")

    assert [record.id for record in read_results(summary.path)] == DEV_IDS[:2]
    check = FakeCheck()
    await run(replace(opts, limit=None), check)

    assert check.checked == DEV_IDS[2:]
    assert summary.path.read_text(encoding="utf-8").count("\n") == len(DEV_IDS)
    assert [record.id for record in read_results(summary.path)] == DEV_IDS


async def test_an_unreadable_line_before_the_end_stops_the_run(data: Path, tmp_path: Path) -> None:
    opts = options(data, tmp_path, split="dev", limit=3)
    summary = await run(opts, FakeCheck())
    lines = summary.path.read_text(encoding="utf-8").splitlines()
    lines[1] = '{"id": "broken"}'
    summary.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(BenchError, match="line 2 is not a result line"):
        ResultsFile(summary.path)
    with pytest.raises(BenchError, match="line 2 is not a result line"):
        await run(replace(opts, limit=None), FakeCheck())


async def test_an_entry_that_does_not_parse_stops_the_run_before_any_check(
    data: Path, tmp_path: Path
) -> None:
    dev_file = data / "real" / "dev.jsonl"
    items = read_items(dev_file)
    broken = items[-1].model_copy(update={"bibtex": "@misc{a, title={A}}\n@misc{b, title={B}}"})
    write_items(dev_file, [*items[:-1], broken])
    check = FakeCheck()

    with pytest.raises(BenchError, match="expected one BibTeX entry"):
        await run(options(data, tmp_path, split="dev"), check)
    assert check.chunks == []


async def test_raw_items_run_through_the_pipeline_with_a_fake_fetcher(
    data: Path, tmp_path: Path, fixture_text: Callable[[str], str]
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_text(
        "https://api.crossref.org/works/10.1038/nature14539",
        fixture_text("sources/crossref/work_journal_article.json"),
        content_type="application/json",
    )
    opts = options(data, tmp_path, dataset="tinyraw", split="dev", config="ids")

    summary = await run_dataset(opts, check=check_with_pipeline, open_client=client_opener(fetcher))

    records = {record.id: record for record in read_results(summary.path)}
    found = records["tinyraw:dev:01"]
    assert found.verdict is Verdict.VERIFIED
    assert found.matched is not None
    assert (found.matched.source, found.matched.doi) == ("crossref", "10.1038/nature14539")
    assert found.matched.authors == ["LeCun", "Bengio", "Hinton"]
    assert found.sources == {"crossref": AttemptStatus.MATCH}
    # Nothing to look up and searching turned off: the invented one cannot be checked.
    assert records["tinyraw:dev:02"].verdict is Verdict.CANT_CHECK
    assert records["tinyraw:dev:02"].label == "problem"
    assert [call.url for call in fetcher.calls] == [
        "https://api.crossref.org/works/10.1038/nature14539"
    ]


@dataclass
class AskingCheck(FakeCheck):
    """Asks the language model once per chunk, as the parsers and the agent would."""

    async def __call__(
        self,
        references: Sequence[Reference],
        settings: Settings,
        http: Fetcher,
        *,
        config: Config,
        llm: GroqClient | None,
    ) -> Report:
        if llm is not None:
            await llm.complete_json(
                DEFAULT_MODEL, "Read the references.", references[0].id, {}, max_tokens=64
            )
        return await super().__call__(references, settings, http, config=config, llm=llm)


async def test_a_session_shares_one_groq_client_and_records_what_it_used(
    clean_environment: pytest.MonkeyPatch, data: Path, tmp_path: Path, settings: Settings
) -> None:
    clean_environment.setenv("GROQ_API_KEY", TEST_KEY)
    fake = FakeGroq()
    fake.add(*(ok({"read": True}, prompt_tokens=300, completion_tokens=150) for _ in range(6)))
    first = make_client(llm_settings(settings), fake)
    check = AskingCheck()
    opened: list[Settings] = []
    opts = options(data, tmp_path, config="agent", split="dev", max_llm_calls=60)

    await run_dataset(
        opts,
        check=check,
        open_client=client_opener(StatsFetcher()),
        open_model=model_opener(first, opened),
    )

    assert check.seen_models == [first, first, first]
    assert check.seen_configs == [CONFIGS["agent"]] * 3
    assert [(each.llm, each.max_llm_calls) for each in opened] == [(True, 60)]
    meta = read_meta(tmp_path / "results" / "9.9.9" / "run_meta.json")
    assert meta is not None
    session = meta.runs["real__agent"].sessions[0]
    assert session.llm is not None
    assert (session.llm.requests, session.llm.cache_hits, session.llm.tokens) == (3, 0, 1350)
    assert session.settings["groq_api_key"] is True
    assert meta.configs["agent"]["agent"] is True

    second = make_client(llm_settings(settings), fake)
    await run_dataset(
        replace(opts, split="test"),
        check=AskingCheck(),
        open_client=client_opener(StatsFetcher()),
        open_model=model_opener(second),
    )

    meta = read_meta(tmp_path / "results" / "9.9.9" / "run_meta.json")
    assert meta is not None
    totals = meta.runs["real__agent"].llm
    assert totals is not None
    assert (totals.requests, totals.prompt_tokens, totals.completion_tokens) == (6, 1800, 900)
    assert len(fake.bodies) == 6


async def test_the_groq_client_is_built_only_for_configs_that_use_it(settings: Settings) -> None:
    async with bench_run.open_groq(settings) as nothing:
        assert nothing is None

    async with bench_run.open_groq(llm_settings(settings, max_llm_calls=7)) as client:
        assert isinstance(client, GroqClient)
        assert client.stats().requests == 0

    # Its daily counts live next to the benchmark's HTTP cache.
    assert settings.cache_path.with_name("llm-usage.sqlite3").is_file()


async def test_configs_without_the_language_model_open_no_client(
    data: Path, tmp_path: Path, settings: Settings
) -> None:
    model = make_client(llm_settings(settings), FakeGroq())
    check = FakeCheck()

    await run(options(data, tmp_path, config="raw", split="dev"), check, model=model)

    assert set(check.seen_models) == {None}
    assert {config.rules for config in check.seen_configs} == {False}
    meta = read_meta(tmp_path / "results" / "9.9.9" / "run_meta.json")
    assert meta is not None
    assert meta.runs["real__raw"].llm is None
    assert meta.runs["real__raw"].sessions[0].llm is None


async def test_language_model_configs_need_a_groq_key_before_any_request(
    clean_environment: pytest.MonkeyPatch, data: Path, tmp_path: Path
) -> None:
    check = FakeCheck()

    for config in ("llm", "agent"):
        with pytest.raises(BenchError, match="set GROQ_API_KEY"):
            await run(options(data, tmp_path, config=config), check)

    assert check.chunks == []
    # Offline, the answers can only come from the cache, which needs no key.
    await run(options(data, tmp_path, config="llm", split="dev", offline=True), check)
    assert check.checked == DEV_IDS


async def test_the_pipeline_gets_the_config_and_the_session_client(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    seen: list[tuple[bool, bool, GroqClient | None]] = []

    async def fake_run(
        references: Sequence[Reference],
        *,
        settings: Settings,
        http: Fetcher,
        llm: GroqClient | None,
        rules: bool,
        agent: bool,
    ) -> Report:
        seen.append((rules, agent, llm))
        return Report(version="0.0.0", created_at=datetime.now(UTC))

    monkeypatch.setattr(bench_run, "check_references", fake_run)
    model = make_client(llm_settings(settings), FakeGroq())

    for name in ("raw", "full", "llm", "agent"):
        await check_with_pipeline([], settings, FakeFetcher(), config=CONFIGS[name], llm=model)

    assert seen == [
        (False, False, model),
        (True, False, model),
        (True, False, model),
        (True, True, model),
    ]


async def test_the_rules_parser_reads_raw_items_only_under_configs_that_use_it(
    data: Path, tmp_path: Path, fixture_text: Callable[[str], str]
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_text(
        "https://api.crossref.org/works/10.1038/nature14539",
        fixture_text("sources/crossref/work_journal_article.json"),
        content_type="application/json",
    )
    lines: dict[str, ResultLine] = {}

    for config in ("raw", "full"):
        opts = options(data, tmp_path, dataset="tinyraw", split="dev", config=config, limit=1)
        summary = await run_dataset(
            opts, check=check_with_pipeline, open_client=client_opener(fetcher)
        )
        lines[config] = read_results(summary.path)[0]

    assert {config: line.verdict for config, line in lines.items()} == {
        "raw": Verdict.VERIFIED,
        "full": Verdict.VERIFIED,
    }
    assert {config: line.parsed_by for config, line in lines.items()} == {
        "raw": None,
        "full": "rules",
    }
    assert lines["full"].matched is not None
    assert lines["full"].matched.method == "doi"


# --- command line -------------------------------------------------------------------------------


def test_the_command_line_builds_the_run_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[RunOptions] = []

    async def fake_run(opts: RunOptions) -> bench_run.RunSummary:
        seen.append(opts)
        return bench_run.RunSummary(1, 1, 1, {"verified": 1}, tmp_path / "x.jsonl")

    monkeypatch.setattr(bench_run, "run_dataset", fake_run)
    monkeypatch.setattr(bench_run, "git_commit", lambda: "abc1234")
    monkeypatch.setattr(bench_run, "setup_logging", lambda **_: None)

    code = bench_run.main(
        [
            "--dataset",
            "real",
            "--split",
            "dev",
            "--config",
            "crossref",
            "--offline",
            "--limit",
            "5",
            "--retry-incomplete",
            "--version-tag",
            "0.2.0-dev",
            "--max-llm-calls",
            "120",
        ]
    )

    assert code == 0
    assert seen == [
        RunOptions(
            dataset="real",
            config="crossref",
            split="dev",
            offline=True,
            limit=5,
            mode="retry",
            version="0.2.0-dev",
            git_commit="abc1234",
            max_llm_calls=120,
        )
    ]
    assert bench_run.main(["--dataset", "real", "--fresh"]) == 0
    assert seen[-1].mode == "fresh"


def test_the_command_line_reports_benchmark_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    async def failing(opts: RunOptions) -> bench_run.RunSummary:
        raise BenchError("no item files for dataset 'nope'")

    monkeypatch.setattr(bench_run, "run_dataset", failing)
    monkeypatch.setattr(bench_run, "git_commit", lambda: "unknown")
    monkeypatch.setattr(bench_run, "setup_logging", lambda **_: None)

    assert bench_run.main(["--dataset", "nope"]) == 2


@pytest.mark.parametrize(
    "arguments",
    [
        ["--dataset", "real", "--fresh", "--retry-incomplete"],
        ["--dataset", "real", "--limit", "0"],
        ["--dataset", "real", "--version-tag", "../elsewhere"],
        ["--dataset", "real", "--config", "everything"],
        ["--dataset", "real", "--config", "agent", "--max-llm-calls", "121"],
        ["--dataset", "real", "--config", "llm", "--max-llm-calls", "0"],
        ["--split", "dev"],
    ],
)
def test_the_command_line_rejects_bad_options(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        bench_run.parse_args(arguments)
