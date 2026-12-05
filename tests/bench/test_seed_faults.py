from __future__ import annotations

import json
import random
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from bench import seed_faults
from bench.common import Item, read_items, sha256_file
from bench.run import BenchError, ResultLine, load_dataset, read_hashes, to_reference
from bench.seed_faults import (
    EntryError,
    Verified,
    canonical_venues,
    chimera,
    fake_doi,
    field_spans,
    get_field,
    handle_checker,
    invented_items,
    mutate_doi,
    remove_field,
    set_field,
    swapped_doi,
    title_words,
    verified_sources,
    write_seeded,
    wrong_authors,
    wrong_venue,
    wrong_year,
)
from bench.seed_faults import seed_faults as make_seeded
from citevet.ids import normalize_doi
from citevet.match.authors import author_key
from citevet.match.normalize import normalize_title
from citevet.match.venues import VenueRelation, canonical_venue, compare_venues, venue_kind
from citevet.models import Verdict

SAMPLE = Path(__file__).parent.parent / "fixtures" / "bench" / "sample_data"
DEV = "real:2101.00001"
TEST = "real:2202.00002"

ENTRY = """@article{key2020,
  title   = {A {Study} of Things},
  author  = "Doe, Jane and Roe, Rick",
  year    = 2020,
  journal = {J. Things} # { Letters},
  note    = {x}
}"""


# --- editing entries ----------------------------------------------------------------------------


def test_fields_are_found_with_every_kind_of_value() -> None:
    names = [span.name for span in field_spans(ENTRY)]

    assert names == ["title", "author", "year", "journal", "note"]
    assert get_field(ENTRY, "TITLE") == "{A {Study} of Things}"
    assert get_field(ENTRY, "author") == '"Doe, Jane and Roe, Rick"'
    assert get_field(ENTRY, "year") == "2020"
    assert get_field(ENTRY, "journal") == "{J. Things} # { Letters}"
    assert get_field(ENTRY, "doi") is None


def test_setting_a_field_replaces_its_value_and_keeps_the_rest_of_the_entry() -> None:
    changed = set_field(ENTRY, "year", "{2009}")

    assert changed == ENTRY.replace("= 2020,", "= {2009},")
    added = set_field(ENTRY, "doi", "{10.1000/xyz}")
    assert added.endswith("  note    = {x},\n  doi = {10.1000/xyz}\n}")
    assert get_field(added, "doi") == "{10.1000/xyz}"
    assert to_reference_doi(added) == "10.1000/xyz"


def to_reference_doi(bibtex: str) -> str | None:
    item = Item(id="t:1", dataset="t", split="dev", label="real", kind="bibtex", bibtex=bibtex)
    return to_reference(item).doi


def test_fields_are_added_to_entries_with_parentheses_or_on_one_line() -> None:
    assert (
        set_field("@misc(k, title={T})", "year", "{2001}") == "@misc(k, title={T}, year = {2001})"
    )
    assert set_field("@misc{k,\n}", "year", "{2001}") == "@misc{k,\n  year = {2001},\n}"


def test_removing_a_field_removes_its_line_or_its_assignment() -> None:
    assert remove_field(ENTRY, "note") == ENTRY.replace("  note    = {x}\n", "")
    assert remove_field(ENTRY, "author") == ENTRY.replace(
        '  author  = "Doe, Jane and Roe, Rick",\n', ""
    )
    one_line = "@misc{k, title={T}, url={http://x.org}, year={2001}}"
    assert remove_field(one_line, "url") == "@misc{k, title={T}, year={2001}}"
    assert remove_field(one_line, "missing") == one_line


@pytest.mark.parametrize(
    "broken",
    ["not an entry", "@misc{k, title = {unclosed}", "@misc{k, title = {a} b}", "@misc{k, = {x}}"],
)
def test_broken_entries_are_reported(broken: str) -> None:
    with pytest.raises(EntryError):
        field_spans(broken)


def test_title_words_split_at_brace_depth_zero() -> None:
    assert title_words("{{BERT}: Pre-training of {Deep} Transformers}") == (
        ["{BERT}:", "Pre-training", "of", "{Deep}", "Transformers"],
        1,
    )
    assert title_words("{{Attention Is All You Need}}") == (
        ["Attention", "Is", "All", "You", "Need"],
        2,
    )
    assert title_words('"Caf{\\\'e} Society"') == (["Caf{\\'e}", "Society"], 1)
    assert title_words("macro") == ([], 0)


# --- sources ------------------------------------------------------------------------------------


def matched(
    source: str,
    record_id: str,
    title: str,
    year: int,
    venue: str,
    authors: Sequence[str],
    *,
    doi: str | None = None,
    years: Sequence[int] = (),
) -> dict[str, Any]:
    return {
        "source": source,
        "id": record_id,
        "doi": doi,
        "title": title,
        "year": year,
        "years": list(years) or [year],
        "venue": venue,
        "authors": list(authors),
    }


MATCHED: dict[str, dict[str, Any]] = {
    f"{DEV}:001": matched(
        "arxiv",
        "1706.03762",
        "Attention Is All You Need",
        2017,
        "arXiv",
        ["Vaswani", "Shazeer", "Parmar"],
        doi="10.48550/arxiv.1706.03762",
    ),
    f"{DEV}:002": matched(
        "crossref",
        "10.1109/cvpr.2016.90",
        "Deep Residual Learning for Image Recognition",
        2016,
        "2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)",
        ["He", "Zhang", "Ren"],
        doi="10.1109/cvpr.2016.90",
    ),
    f"{DEV}:003": matched(
        "crossref",
        "10.1038/nature14539",
        "Deep learning",
        2015,
        "Nature",
        ["LeCun", "Bengio", "Hinton"],
        doi="10.1038/nature14539",
    ),
    f"{DEV}:004": matched(
        "crossref",
        "10.18653/v1/n19-1423",
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        2019,
        "Proceedings of the 2019 Conference of the North",
        ["Devlin", "Chang", "Lee"],
        doi="10.18653/v1/n19-1423",
    ),
    f"{DEV}:005": matched(
        "arxiv",
        "1412.6980",
        "Adam: A Method for Stochastic Optimization",
        2014,
        "arXiv",
        ["Kingma", "Ba"],
        years=[2014, 2017],
    ),
    f"{DEV}:006": matched(
        "semanticscholar",
        "34f25a87",
        "Dropout: A Simple Way to Prevent Neural Networks from Overfitting",
        2014,
        "Journal of Machine Learning Research",
        ["Srivastava", "Hinton", "Krizhevsky"],
    ),
    f"{DEV}:007": matched(
        "crossref",
        "10.1038/nature16961",
        "Mastering the game of Go with deep neural networks and tree search",
        2016,
        "Nature",
        ["Silver", "Huang", "Maddison"],
        doi="10.1038/nature16961",
    ),
    f"{TEST}:001": matched(
        "openalex",
        "W2099471712",
        "Generative Adversarial Nets",
        2014,
        "Advances in Neural Information Processing Systems",
        ["Goodfellow", "Pouget-Abadie", "Mirza"],
    ),
    f"{TEST}:002": matched(
        "dblp",
        "conf/icml/IoffeS15",
        "Batch Normalization: Accelerating Deep Network Training by Reducing Internal "
        "Covariate Shift",
        2015,
        "ICML",
        ["Ioffe", "Szegedy"],
    ),
    f"{TEST}:003": matched(
        "openalex",
        "W2153579005",
        "Distributed Representations of Words and Phrases and their Compositionality",
        2013,
        "Advances in Neural Information Processing Systems",
        ["Mikolov", "Sutskever", "Chen"],
    ),
    f"{TEST}:004": matched(
        "crossref",
        "10.1038/323533a0",
        "Learning representations by back-propagating errors",
        1986,
        "Nature",
        ["Rumelhart", "Hinton", "Williams"],
        doi="10.1038/323533a0",
    ),
    f"{TEST}:005": matched(
        "openalex",
        "W2163605009",
        "ImageNet Classification with Deep Convolutional Neural Networks",
        2012,
        "Advances in Neural Information Processing Systems",
        ["Krizhevsky", "Sutskever", "Hinton"],
    ),
    f"{TEST}:006": matched(
        "crossref",
        "10.1162/neco.1997.9.8.1735",
        "Long Short-Term Memory",
        1997,
        "Neural Computation",
        ["Hochreiter", "Schmidhuber"],
        doi="10.1162/neco.1997.9.8.1735",
    ),
}


def full_results(items: Sequence[Item]) -> dict[str, ResultLine]:
    """``full`` results: the sample's papers verified, the web page unchecked, one mismatch."""
    results: dict[str, ResultLine] = {}
    for item in items:
        record = MATCHED.get(item.id)
        verdict = Verdict.VERIFIED if record else Verdict.CANT_CHECK
        major: list[str] = []
        if item.id == f"{TEST}:007":
            verdict, major = Verdict.MISMATCH, ["venue"]
            record = matched(
                "crossref",
                "x",
                "Neural Machine Translation by Jointly Learning to Align and Translate",
                2015,
                "ICLR",
                ["Bahdanau"],
            )
        results[item.id] = ResultLine.model_validate(
            {
                "id": item.id,
                "dataset": "real",
                "split": item.split,
                "label": "real",
                "config": "full",
                "verdict": verdict,
                "major": major,
                "matched": record,
            }
        )
    return results


@pytest.fixture
def data(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    shutil.copytree(SAMPLE, folder)
    return folder


@pytest.fixture
def items(data: Path) -> list[Item]:
    return load_dataset("real", data).items


@pytest.fixture
def sources(items: list[Item]) -> list[Verified]:
    return verified_sources(items, full_results(items))


def source(sources: Sequence[Verified], item_id: str) -> Verified:
    return next(entry for entry in sources if entry.id == item_id)


def parsed(bibtex: str) -> Any:
    item = Item(id="t:1", dataset="t", split="dev", label="problem", kind="bibtex", bibtex=bibtex)
    return to_reference(item)


def test_only_verified_entries_with_a_match_and_no_major_issue_are_sources(
    sources: list[Verified],
) -> None:
    ids = [entry.id for entry in sources]

    assert ids == sorted(MATCHED)
    assert f"{DEV}:008" not in ids
    assert f"{TEST}:007" not in ids


# --- fault types --------------------------------------------------------------------------------


def test_wrong_authors_come_from_an_entry_with_no_surname_in_common(
    sources: list[Verified],
) -> None:
    lecun = source(sources, f"{DEV}:003")
    pool = [entry for entry in sources if entry.item.split == "dev"]

    for seed in range(20):
        change = wrong_authors(lecun, pool, random.Random(seed))
        assert change is not None
        donor = source(sources, change.meta["donor"])
        # Dropout shares Hinton with this entry, so it is never the donor.
        assert donor.id != f"{DEV}:006"
        cited = {author_key(author) for author in parsed(change.bibtex).authors}
        assert cited == {author_key(author) for author in donor.reference.authors}
        assert cited.isdisjoint({"lecun", "bengio", "hinton"})
        assert change.bibtex.replace(get_field(change.bibtex, "author") or "", "") == (
            lecun.bibtex.replace(get_field(lecun.bibtex, "author") or "", "")
        )


def test_a_wrong_year_is_far_from_every_known_year_and_never_in_the_future(
    sources: list[Verified],
) -> None:
    adam = source(sources, f"{DEV}:005")

    for seed in range(30):
        change = wrong_year(adam, sources, random.Random(seed), this_year=2016)
        assert change is not None
        year = parsed(change.bibtex).year
        assert year == change.meta["to"]
        assert year <= 2016
        # The record knows 2014 and 2017; the cited year is 2015 and the arXiv id says 2014.
        assert all(abs(year - known) >= 3 for known in (2014, 2015, 2017))
    assert change.meta["known_years"] == [2014, 2015, 2017]


def test_a_wrong_venue_is_another_well_known_venue_of_the_same_kind(
    sources: list[Verified],
) -> None:
    for item_id in (f"{DEV}:002", f"{DEV}:003", f"{TEST}:002", f"{TEST}:006"):
        entry = source(sources, item_id)
        for seed in range(10):
            change = wrong_venue(entry, sources, random.Random(seed))
            assert change is not None
            venue = parsed(change.bibtex).venue
            assert canonical_venue(venue) == change.meta["to"]
            assert venue_kind(venue) == venue_kind(entry.reference.venue)
            assert compare_venues(venue, entry.reference.venue) is VenueRelation.DIFFERENT_KNOWN
            assert compare_venues(venue, entry.matched.venue) not in (
                VenueRelation.SAME,
                VenueRelation.ALIAS,
            )


def test_entries_whose_venue_is_not_well_known_get_no_wrong_venue(
    sources: list[Verified],
) -> None:
    entry = source(sources, f"{DEV}:003")
    unknown = entry.item.model_copy(
        update={
            "bibtex": (entry.item.bibtex or "").replace("{Nature}", "{Journal of Obscure Results}")
        }
    )
    altered = verified_sources([unknown], {unknown.id: full_results([entry.item])[entry.id]})

    assert wrong_venue(altered[0], sources, random.Random(0)) is None


def test_canonical_venues_map_back_to_themselves() -> None:
    conferences = canonical_venues("conference")
    journals = canonical_venues("journal")

    assert {"NeurIPS", "ICML", "ICLR", "ACL", "CVPR"} <= set(conferences)
    assert {"Nature", "Science", "JMLR"} <= set(journals)
    assert set(conferences).isdisjoint(journals)
    assert all(canonical_venue(name) == name for name in conferences + journals)


def test_a_swapped_doi_belongs_to_another_verified_work(sources: list[Verified]) -> None:
    lecun = source(sources, f"{DEV}:003")

    for seed in range(10):
        change = swapped_doi(lecun, sources, random.Random(seed))
        assert change is not None
        doi = parsed(change.bibtex).doi
        assert doi == change.meta["to"]
        assert doi != "10.1038/nature14539"
        assert not doi.startswith("10.48550/")
        assert change.meta["from"] == "10.1038/nature14539"
    goodfellow = source(sources, f"{TEST}:001")
    added = swapped_doi(goodfellow, sources, random.Random(0))
    assert added is not None
    assert added.meta["from"] is None
    assert parsed(added.bibtex).doi == added.meta["to"]


def test_a_chimera_joins_two_title_halves_and_drops_the_identifiers(
    sources: list[Verified],
) -> None:
    vaswani = source(sources, f"{DEV}:001")
    pool = [entry for entry in sources if entry.item.split == "dev"]

    change = chimera(vaswani, pool, random.Random(0))

    assert change is not None
    reference = parsed(change.bibtex)
    donor = source(sources, change.meta["donor"])
    donor_words, _ = title_words(get_field(donor.bibtex, "title") or "")
    assert (reference.title or "").startswith("Attention Is All ")
    expected_tail = " ".join(donor_words[len(donor_words) // 2 :])
    assert (get_field(change.bibtex, "title") or "").endswith(expected_tail + "}")
    assert normalize_title(reference.title or "") not in {
        normalize_title(entry.reference.title or "") for entry in sources
    }
    assert (reference.doi, reference.arxiv_id, reference.isbn) == (None, None, None)
    assert change.meta["removed"] == ["eprint", "archiveprefix"]
    assert [author.family for author in reference.authors] == [
        author.family for author in vaswani.reference.authors
    ]
    assert (reference.year, reference.venue) == (2017, vaswani.reference.venue)


def test_a_short_title_makes_no_chimera(sources: list[Verified]) -> None:
    assert chimera(source(sources, f"{DEV}:003"), sources, random.Random(0)) is None


def test_a_mutated_doi_keeps_its_prefix_and_changes_two_characters() -> None:
    rng = random.Random(0)
    for _ in range(50):
        mutated = mutate_doi("10.1038/nature14539", rng)
        assert mutated is not None
        assert mutated.startswith("10.1038/nature")
        assert normalize_doi(mutated) == mutated
        changed = sum(a != b for a, b in zip(mutated, "10.1038/nature14539", strict=True))
        assert changed == 2
    assert mutate_doi("10.1000/abc", random.Random(0)) is not None
    assert mutate_doi("10.1000/-", random.Random(0)) is None


async def test_a_fake_doi_is_one_that_doi_org_does_not_know(sources: list[Verified]) -> None:
    asked: list[str] = []

    async def registered(doi: str) -> bool:
        asked.append(doi)
        return len(asked) == 1

    change = await fake_doi(source(sources, f"{DEV}:003"), random.Random(0), registered)

    assert change is not None
    assert len(asked) == 2
    assert change.meta["to"] == asked[1]
    assert parsed(change.bibtex).doi == asked[1]
    assert change.meta["record_doi"] == "10.1038/nature14539"
    # Entries matched without a DOI, or only to an arXiv DOI, cannot get one.
    assert await fake_doi(source(sources, f"{DEV}:006"), random.Random(0), registered) is None
    assert await fake_doi(source(sources, f"{DEV}:001"), random.Random(0), registered) is None


async def test_a_doi_org_failure_stops_the_seeding(sources: list[Verified]) -> None:
    from citevet.errors import SourceUnavailable

    async def unreachable(doi: str) -> bool:
        raise SourceUnavailable("doiorg", "timed out")

    with pytest.raises(BenchError, match=r"doi\.org could not say"):
        await fake_doi(source(sources, f"{DEV}:003"), random.Random(0), unreachable)


async def test_the_handle_check_identifies_itself_and_reads_the_handle_api() -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(404, json={"responseCode": 100, "handle": "10.1038/x"})

    async with handle_checker(transport=httpx.MockTransport(answer)) as registered:
        assert await registered("10.1038/nature99999") is False

    assert [str(request.url) for request in seen] == [
        "https://doi.org/api/handles/10.1038/nature99999"
    ]
    assert seen[0].headers["user-agent"] == "citevet-bench"
    assert seed_faults.HANDLE_POLICY.bucket("doiorg").rate <= 1.0


# --- invented entries ---------------------------------------------------------------------------


def test_invented_entries_follow_their_split_or_paper_and_skip_broken_ones(
    data: Path, items: list[Item]
) -> None:
    origins = {item.origin: item.split for item in items if item.origin}

    chosen = invented_items(
        data / "seeded" / "invented_candidates.jsonl", 5, split_of_origin=origins
    )

    sources = {split: sorted(item.meta["source"] for item in chosen[split]) for split in chosen}
    assert sources == {"dev": ["cand-a", "cand-c"], "test": ["cand-b"]}
    first = chosen["test"][0]
    assert (first.id, first.fault, first.label, first.dataset) == (
        "seeded:test:invented-01",
        "invented",
        "problem",
        "seeded",
    )
    assert first.origin == "2202.00002"
    assert invented_items(data / "seeded" / "missing.jsonl", 5, split_of_origin=origins) == {}


# --- seeding ------------------------------------------------------------------------------------


async def never_registered(doi: str) -> bool:
    return False


async def seed(data: Path, items: list[Item], per_type: int = 2) -> list[Item]:
    return await make_seeded(
        items,
        full_results(items),
        registered=never_registered,
        per_type=per_type,
        candidates=data / "seeded" / "invented_candidates.jsonl",
        this_year=2026,
    )


async def test_every_fault_type_is_seeded_in_both_splits(data: Path, items: list[Item]) -> None:
    seeded = await seed(data, items)

    counts = Counter((item.split, item.fault) for item in seeded)
    assert counts == {
        ("dev", "invented"): 2,
        ("test", "invented"): 1,
        **{(split, fault): 2 for split in ("dev", "test") for fault in seed_faults.FAULTS[1:]},
    }
    for item in seeded:
        assert item.dataset == "seeded"
        assert item.label == "problem"
        assert item.id.startswith(f"seeded:{item.split}:{item.fault}-")
        to_reference(item)
        if item.fault == "invented":
            continue
        original = next(real for real in items if real.id == item.meta["source"])
        assert original.split == item.split
        assert item.origin == original.origin
        assert item.bibtex != original.bibtex
        donor = item.meta.get("donor")
        if donor:
            assert next(real for real in items if real.id == donor).split == item.split


async def test_fault_types_prefer_entries_no_other_type_has_used(
    data: Path, items: list[Item]
) -> None:
    seeded = await seed(data, items, per_type=1)

    used = [item.meta["source"] for item in seeded if item.fault != "invented"]
    assert len(used) == len(set(used))


async def test_seeding_is_deterministic(data: Path, items: list[Item]) -> None:
    first = await seed(data, items)
    second = await seed(data, items)

    assert [item.model_dump() for item in first] == [item.model_dump() for item in second]


def test_seeded_files_and_hashes_are_written_and_a_frozen_test_file_is_kept(
    data: Path,
) -> None:
    def item(split: str, number: int, title: str) -> Item:
        return Item(
            id=f"seeded:{split}:wrong_year-{number:02d}",
            dataset="seeded",
            split=split,  # type: ignore[arg-type]
            label="problem",
            kind="bibtex",
            bibtex=f"@misc{{k{number}, title = {{{title}}}}}",
            fault="wrong_year",
        )

    write_seeded([item("dev", 1, "A"), item("test", 1, "B")], data)

    hashes = read_hashes(data)
    for split in ("dev", "test"):
        path = data / "seeded" / f"{split}.jsonl"
        assert hashes[f"seeded/{split}.jsonl"] == sha256_file(path)
    assert [entry.id for entry in read_items(data / "seeded" / "test.jsonl")] == [
        "seeded:test:wrong_year-01"
    ]
    frozen = (data / "seeded" / "test.jsonl").read_bytes()

    with pytest.raises(BenchError, match="is frozen and would change"):
        write_seeded([item("dev", 1, "C"), item("test", 1, "D")], data)
    assert (data / "seeded" / "test.jsonl").read_bytes() == frozen
    assert read_items(data / "seeded" / "dev.jsonl")[0].bibtex == "@misc{k1, title = {A}}"
    assert not list((data / "seeded").glob(".*.partial"))

    write_seeded([item("dev", 1, "A"), item("test", 1, "B")], data)
    write_seeded([item("dev", 1, "C"), item("test", 1, "D")], data, force=True)
    assert read_items(data / "seeded" / "test.jsonl")[0].bibtex == "@misc{k1, title = {D}}"
    assert read_hashes(data)["seeded/test.jsonl"] == sha256_file(data / "seeded" / "test.jsonl")
    assert json.loads((data / "hashes.json").read_text(encoding="utf-8")) == read_hashes(data)


def test_the_command_line_needs_the_full_results_of_the_real_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(seed_faults, "setup_logging", lambda **_: None)

    assert seed_faults.main(["--version", "0.0.0-no-such-results", "--per-type", "3"]) == 2
