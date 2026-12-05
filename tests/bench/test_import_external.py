"""Tests for the importers of the external labelled datasets."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pytest

import bench.common
import bench.import_external as ie
from bench.common import Item, read_items
from citevet.extract.bib import parse_bib

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "bench" / "external"


def load_iclr() -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads(
        (FIXTURES / "iclr_structured.json").read_text(encoding="utf-8")
    )
    return data


def citation(paper_id: str, number: int = 1) -> tuple[dict[str, Any], dict[str, Any]]:
    for submission in load_iclr():
        if submission["paper_id"] == paper_id:
            return submission, submission["hallucinated_citations"][number - 1]
    raise KeyError(paper_id)


def parsed(bibtex: str | None) -> Any:
    assert bibtex is not None
    result = parse_bib(bibtex)
    assert result.problems == []
    assert len(result.references) == 1
    return result.references[0]


# --- BibTeX ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "title",
    [
        "Q&A bots: 100% coverage for C# and $5 budgets",
        "Under_scores, {braces} and back\\slashes ~ tildes",
        "Zürich naïve “quotes” — dashes and O(n^2) time",
    ],
)
def test_escaped_values_read_back_as_written(title: str) -> None:
    entry = ie.bibtex_entry("misc", "key", [("title", title), ("howpublished", title)])
    reference = parsed(entry)
    assert reference.title == title
    assert reference.venue == title


def test_entry_leaves_out_empty_fields_and_keeps_identifiers_verbatim() -> None:
    entry = ie.bibtex_entry(
        "misc",
        "k",
        [
            ("title", "A title"),
            ("volume", None),
            ("pages", ""),
            ("doi", "10.1000/a_b%c"),
            ("url", "https://example.org/a%20b"),
        ],
    )
    assert "volume" not in entry
    assert "pages" not in entry
    reference = parsed(entry)
    assert reference.doi == "10.1000/a_b%c"
    assert reference.url == "https://example.org/a%20b"


def test_names_join_with_and_and_mark_truncation() -> None:
    value = ie.bibtex_names(
        ["Jane Doe", "Federal Railroad Administration", "Smith, J."], truncated=True
    )
    assert value == "Jane Doe and {Federal Railroad Administration} and Smith, J. and others"
    reference = parsed(f"@misc{{k, author = {{{value}}}, title = {{T}}}}")
    assert [author.family for author in reference.authors] == [
        "Doe",
        "Federal Railroad Administration",
        "Smith",
    ]
    assert reference.authors_truncated


def test_keys_follow_the_usual_style() -> None:
    assert ie.bibtex_key("Jost Schatzmann", 2007, "Evaluating agenda-based") == (
        "schatzmann2007evaluating"
    )
    assert ie.bibtex_key("Müller, Anna", None, "The art of the deal") == "mullerart"
    assert ie.bibtex_key(None, 2020, "On graphs") == "anon2020graphs"


# --- Sampling ----------------------------------------------------------------------------------


def test_seeded_order_is_fixed_by_the_seed() -> None:
    values = list(range(10))
    first = ie.seeded_order(values, 0)
    assert sorted(first) == values
    assert first == ie.seeded_order(values, 0)
    assert first != ie.seeded_order(values, 1)
    # random.Random(0).random() is a sequence Python promises to keep, so this order is too.
    assert first == [3, 7, 5, 2, 8, 4, 9, 1, 6, 0]


def test_allocate_uses_largest_remainders() -> None:
    assert ie.allocate({"Recoverable": 252, "Unrecoverable": 171}, 50) == {
        "Recoverable": 30,
        "Unrecoverable": 20,
    }
    assert ie.allocate({"a": 1, "b": 1, "c": 1}, 2) == {"a": 1, "b": 1, "c": 0}
    with pytest.raises(ValueError, match="cannot take"):
        ie.allocate({"a": 1}, 2)


def test_stratified_split_keeps_proportions_without_overlap() -> None:
    groups = {"a": [f"a{n}" for n in range(60)], "b": [f"b{n}" for n in range(40)]}
    splits = ie.stratified_split(groups, {"dev": 10, "test": 20}, seed=0)
    assert Counter(value[0] for value in splits["dev"]) == {"a": 6, "b": 4}
    assert Counter(value[0] for value in splits["test"]) == {"a": 12, "b": 8}
    assert not set(splits["dev"]) & set(splits["test"])


def test_grouped_split_keeps_each_group_in_one_split_and_caps_large_ones() -> None:
    groups = {f"g{n}": [f"g{n}-{m}" for m in range(1 + n % 5)] for n in range(40)}
    splits = ie.grouped_split(groups, {"dev": 10, "test": 20}, seed=0, cap=3)
    assert len(splits["dev"]) == 10
    assert len(splits["test"]) == 20
    group_of = {value: value.split("-")[0] for values in groups.values() for value in values}
    dev_groups = {group_of[value] for value in splits["dev"]}
    test_groups = {group_of[value] for value in splits["test"]}
    assert not dev_groups & test_groups
    sizes = Counter(group_of[value] for value in splits["dev"] + splits["test"])
    assert max(sizes.values()) <= 3


def test_grouped_split_says_when_groups_run_out() -> None:
    with pytest.raises(ValueError, match="not enough groups"):
        ie.grouped_split({"a": [1, 2], "b": [3]}, {"dev": 2, "test": 2}, seed=0)


# --- Venues ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "In Speech Communication, volume 47, pp. 95-121, 2007",
            ie.Venue("Speech Communication", "47", None, "95--121", None, 2007),
        ),
        (
            "Drug Discovery Today, 28(10):103744, 2023",
            ie.Venue("Drug Discovery Today", "28", "10", "103744", None, 2023),
        ),
        (
            "Findings of the Association for Computational Linguistics: ACL 2023, "
            "pp. 9757–9778, 2023",
            ie.Venue(
                "Findings of the Association for Computational Linguistics: ACL 2023",
                pages="9757--9778",
                year=2023,
            ),
        ),
        (
            "arXiv preprint arXiv:2006.06864, 2020a",
            ie.Venue("arXiv preprint arXiv:2006.06864", year=2020),
        ),
        (
            "In Proceedings of the 36th International Conference on Machine Learning (ICML), "
            "volume 97 of Proceedings of Machine Learning Research, pp. 1142-1151. PMLR, 2019",
            ie.Venue(
                "Proceedings of the 36th International Conference on Machine Learning (ICML)",
                volume="97",
                pages="1142--1151",
                publisher="PMLR",
                year=2019,
                series="Proceedings of Machine Learning Research",
            ),
        ),
        (
            "In R. M. Karp (Ed.), Proceedings of the 12th Annual ACM Symposium on Theory of "
            "Computing (pp. 341-349). ACM.",
            ie.Venue(
                "Proceedings of the 12th Annual ACM Symposium on Theory of Computing",
                pages="341--349",
                publisher="ACM",
            ),
        ),
        (
            "Findings of EMNLP 2023, pp. 9548-9562, Singapore, dec 2023.",
            ie.Venue("Findings of EMNLP 2023, Singapore", pages="9548--9562", year=2023),
        ),
        ("Nature Machine Intelligence, 6(8)", ie.Venue("Nature Machine Intelligence", "6", "8")),
        (
            "In IEEE Conf. Comput. Vis. Pattern Recog., 2023",
            ie.Venue("IEEE Conf. Comput. Vis. Pattern Recog.", year=2023),
        ),
        (", 20", ie.Venue("")),
    ],
)
def test_parse_venue(text: str, expected: ie.Venue) -> None:
    assert ie.parse_venue(text) == expected


@pytest.mark.parametrize(
    ("venue", "entry_type"),
    [
        ("", "misc"),
        ("arXiv preprint arXiv:2410.16646", "misc"),
        ("Speech Communication", "article"),
        ("IEEE Transactions on Multimedia", "article"),
        ("Proceedings of the National Academy of Sciences", "article"),
        ("Proceedings of the IEEE", "article"),
        (
            "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition",
            "inproceedings",
        ),
        ("Advances in Neural Information Processing Systems", "inproceedings"),
        ("IEEE Conf. Comput. Vis. Pattern Recog.", "inproceedings"),
        ("2017 IEEE 24th International Conference on Software Analysis", "inproceedings"),
        ("ICAIL", "inproceedings"),
        ("MIT Press", "book"),
        ("akoksal/muri-it-language-split", "misc"),
        ("PhD thesis, Stanford University", "misc"),
    ],
)
def test_entry_type_follows_the_venue(venue: str, entry_type: str) -> None:
    assert ie.entry_type_for(venue) == entry_type


def test_printed_doi_rejoins_a_line_break() -> None:
    raw = "Venue, 2022. doi: 10.1109/TMM. 2021.3076246. URL https://example.org/x"
    assert ie.printed_doi(raw, "10.1109/tmm") == "10.1109/TMM.2021.3076246"
    assert ie.printed_doi("doi: 10.1214/10-JCI260. M. Rojas wrote", "10.1214/10-jci260") == (
        "10.1214/10-JCI260"
    )
    assert ie.printed_doi("no identifier here", "10.1000/x") is None


def test_title_span_ignores_case_and_punctuation() -> None:
    raw = 'A. Author. "The Zebra puzzle: a benchmark." arXiv, 2023.'
    start, end = ie.title_span(raw, "the zebra puzzle - a benchmark") or (0, 0)
    assert raw[start:end] == "The Zebra puzzle: a benchmark"


# --- ICLR 2026 ---------------------------------------------------------------------------------


def test_iclr_journal_reference_becomes_an_article() -> None:
    cleaned = ie.clean_iclr_citation(*citation("LGmO9VvuP5"))
    assert isinstance(cleaned, ie.IclrCitation)
    entry = ie.iclr_entry(cleaned)
    assert entry.startswith("@article{schatzmann2007evaluating,")
    reference = parsed(entry)
    assert reference.title == (
        "Evaluating agenda-based user simulation for reinforcement learning of dialogue management"
    )
    assert [author.family for author in reference.authors] == [
        "Schatzmann",
        "Jurafsky",
        "Galley",
        "Trevillian",
    ]
    assert (reference.venue, reference.volume, reference.pages, reference.year) == (
        "Speech Communication",
        "47",
        "95-121",
        2007,
    )


def test_iclr_preprint_keeps_its_arxiv_id() -> None:
    cleaned = ie.clean_iclr_citation(*citation("wOubHRUZQU"))
    assert isinstance(cleaned, ie.IclrCitation)
    reference = parsed(ie.iclr_entry(cleaned))
    assert reference.entry_type == "misc"
    assert reference.arxiv_id == "2410.16646"
    assert reference.venue is None


def test_iclr_conference_reference_keeps_its_link() -> None:
    cleaned = ie.clean_iclr_citation(*citation("wOubHRUZQU", 2))
    assert isinstance(cleaned, ie.IclrCitation)
    reference = parsed(ie.iclr_entry(cleaned))
    assert reference.entry_type == "inproceedings"
    assert reference.venue == "International Conference on Machine Learning (ICML)"
    assert reference.arxiv_id == "2001.07301"
    assert reference.url == "https://arxiv.org/abs/2001.07301"


def test_iclr_doi_broken_over_two_lines_is_rejoined() -> None:
    cleaned = ie.clean_iclr_citation(*citation("vQmqyjRVjf"))
    assert isinstance(cleaned, ie.IclrCitation)
    assert cleaned.doi == "10.1109/TMM.2021.3076246"
    reference = parsed(ie.iclr_entry(cleaned))
    assert (reference.volume, reference.pages) == ("24", "1686-1697")


def test_iclr_digits_inside_a_doi_are_not_an_arxiv_id() -> None:
    cleaned = ie.clean_iclr_citation(*citation("YVM09cKY1B"))
    assert isinstance(cleaned, ie.IclrCitation)
    assert cleaned.arxiv_id is None
    assert cleaned.doi == "10.1145/800141.804720"
    reference = parsed(ie.iclr_entry(cleaned))
    assert reference.entry_type == "inproceedings"
    assert reference.venue == "Proceedings of the 12th Annual ACM Symposium on Theory of Computing"
    assert (reference.pages, reference.publisher, reference.year) == ("341-349", "ACM", 1980)
    assert [author.family for author in reference.authors] == ["Yao"]


@pytest.mark.parametrize(
    ("paper_id", "reason"),
    [
        ("bb4nYKkmAn", "joins several references"),
        ("Lq3EwXhpQ9", "no usable author list"),
        ("hNejGT1d6d", "no usable author list"),
        ("Zb2CnQx7Lm", "no usable title"),
    ],
)
def test_iclr_records_that_cannot_be_trusted_are_left_out(paper_id: str, reason: str) -> None:
    assert ie.clean_iclr_citation(*citation(paper_id)) == reason


def test_iclr_items_sample_whole_submissions() -> None:
    items = ie.iclr_items(load_iclr(), sizes={"dev": 2, "test": 3})
    assert Counter(item.split for item in items) == {"dev": 2, "test": 3}
    splits_of: dict[str | None, set[str]] = {}
    for item in items:
        splits_of.setdefault(item.origin, set()).add(item.split)
        assert (item.dataset, item.label, item.fault, item.kind) == (
            "iclr2026",
            "problem",
            "iclr2026",
            "bibtex",
        )
        assert item.id == f"iclr2026:{item.origin}:{int(item.meta['citation_id'][4:]):02d}"
        assert item.meta["raw_text"]
        assert item.meta["openreview"].endswith(str(item.origin))
        parsed(item.bibtex)
    assert all(len(splits) == 1 for splits in splits_of.values())
    assert {"bb4nYKkmAn", "Lq3EwXhpQ9", "hNejGT1d6d", "Zb2CnQx7Lm"}.isdisjoint(splits_of)


# --- CiteResolve -------------------------------------------------------------------------------


def load_citeresolve() -> list[dict[str, Any]]:
    text = (FIXTURES / "citeresolve.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_citeresolve_sample_is_stratified_by_label() -> None:
    items = ie.citeresolve_items(load_citeresolve(), sizes={"dev": 5, "test": 5})
    counts = Counter((item.split, item.fault) for item in items)
    assert counts == {
        ("dev", "recoverable"): 3,
        ("dev", "unrecoverable"): 2,
        ("test", "recoverable"): 3,
        ("test", "unrecoverable"): 2,
    }
    assert len({item.origin for item in items}) == 10
    for item in items:
        assert (item.label, item.kind, item.bibtex) == ("problem", "raw", None)
        assert item.id == f"citeresolve:{item.split}:{int(item.origin or 0):03d}"
        assert (item.meta["source"] is None) == (item.fault == "unrecoverable")
    four = next(item for item in items if item.origin == "4")
    assert four.raw is not None
    assert "  " not in four.raw
    assert "\n" not in four.raw


def test_citeresolve_rows_need_an_id() -> None:
    with pytest.raises(ValueError, match="integer id"):
        ie.citeresolve_items([{"id": "x", "citation": "c", "label": "Recoverable"}])


# --- Badalova & Mayr ---------------------------------------------------------------------------


def test_badalova_mayr_labels_and_tool_outputs() -> None:
    text = (FIXTURES / "badalova_mayr.csv").read_bytes().decode("utf-8")
    items = {item.origin: item for item in ie.badalova_mayr_items(text)}
    assert set(items) == {"P1_R1", "P1_R2", "P2_R7", "P3_R12"}
    first = items["P1_R1"]
    assert first.id == "badalova_mayr:P1:001"
    assert (first.split, first.label, first.fault, first.kind) == ("test", "real", None, "raw")
    assert first.raw is not None
    assert first.raw.endswith("https://arxiv.org/abs/2507.19457")
    assert first.meta["tools"] == {
        "checkifexist": "not_flagged",
        "hallucitechecker": "flagged",
        "hallucinator": "not_flagged",
        "halref": "flagged",
        "refchecker": "flagged",
        "bibcheck": "not_flagged",
    }
    assert first.meta["document_title"] == "RenoBench: A Citation Parsing Benchmark"
    problem = items["P2_R7"]
    assert (problem.label, problem.fault) == ("problem", "problematic")
    assert items["P3_R12"].id == "badalova_mayr:P3:012"


def test_badalova_mayr_rejects_unknown_tool_outputs() -> None:
    text = (FIXTURES / "badalova_mayr.csv").read_bytes().decode("utf-8")
    with pytest.raises(ValueError, match="unexpected labels"):
        ie.badalova_mayr_items(text.replace("not_flagged", "maybe", 1))


# --- check-hallucinations ----------------------------------------------------------------------

CORPUS = {
    "real/classics.bib": (
        "% Real references.\n"
        "@book{ryle1949concept, author={Ryle, Gilbert}, title={The Concept of Mind}, "
        "publisher={Hutchinson's University Library}, year={1949}}\n"
        "@article{newell1981knowledge, author={Newell, Allen}, title={The Knowledge Level}, "
        "journal={AI Magazine}, year={1981}, doi={10.1609/aimag.v2i2.99}}\n"
    ),
    "invented/classics.bib": (
        "% The real references with one invented field: each must be reported.\n"
        "@book{ryledoe, author={Doe, Jane}, title={The Concept of Mind}, "
        "publisher={Hutchinson's University Library}, year={1949}}\n"
    ),
    "invented/invented.bib": (
        "@article{i2, author={Roe, Richard}, title={TFix++: Self-healing Quantum Timeouts for "
        "Interplanetary Clouds}, year={2021}}\n"
    ),
}


def test_check_hallucinations_labels_follow_the_directories() -> None:
    items = {item.origin: item for item in ie.check_hallucinations_items(CORPUS)}
    assert set(items) == {
        "real/classics.bib:ryle1949concept",
        "real/classics.bib:newell1981knowledge",
        "invented/classics.bib:ryledoe",
        "invented/invented.bib:i2",
    }
    real = items["real/classics.bib:newell1981knowledge"]
    assert (real.id, real.label, real.fault, real.split) == (
        "check_hallucinations:real-classics:02",
        "real",
        None,
        "test",
    )
    assert real.meta == {"file": "scripts/corpus/real/classics.bib", "note": "Real references."}
    assert parsed(real.bibtex).doi == "10.1609/aimag.v2i2.99"
    field = items["invented/classics.bib:ryledoe"]
    assert (field.label, field.fault) == ("problem", "invented_field")
    assert field.bibtex is not None
    assert field.bibtex.startswith("@book{ryledoe, author={Doe, Jane}")
    title = items["invented/invented.bib:i2"]
    assert (title.label, title.fault, title.meta) == (
        "problem",
        "invented_title",
        {"file": "scripts/corpus/invented/invented.bib"},
    )


def test_check_hallucinations_rejects_files_outside_the_two_directories() -> None:
    with pytest.raises(ValueError, match="unexpected corpus file"):
        ie.check_hallucinations_items({"other/x.bib": "@misc{a, title={T}}"})


# --- Downloads and storage ---------------------------------------------------------------------


def test_git_blob_sha_matches_git() -> None:
    assert ie.git_blob_sha(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_fetch_downloads_once_and_checks_the_checksum(tmp_path: Path) -> None:
    body = b"payload"
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=body)

    download = ie.Download(
        url="https://data.test/file.json",
        path="set/file.json",
        sha256=hashlib.sha256(body).hexdigest(),
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert ie.fetch(client, download, tmp_path) == body
        assert ie.fetch(client, download, tmp_path) == body
    assert len(calls) == 1
    assert (tmp_path / "set" / "file.json").read_bytes() == body

    changed = ie.Download(url=download.url, path="set/other.json", sha256="0" * 64)
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(ie.SourceChanged),
    ):
        ie.fetch(client, changed, tmp_path)
    assert not (tmp_path / "set" / "other.json").exists()


def make_item(number: int, text: str = "x") -> Item:
    return Item(
        id=f"demo:test:{number:03d}",
        dataset="demo",
        split="test",
        label="problem",
        kind="raw",
        raw=text,
    )


def test_store_refuses_to_change_a_recorded_file(tmp_path: Path) -> None:
    path = tmp_path / "demo.jsonl"
    digest = ie.store(path, [make_item(1)], None)
    assert ie.store(path, [make_item(1)], digest) == digest
    with pytest.raises(ie.FrozenDataChanged):
        ie.store(path, [make_item(1, "changed")], digest)
    assert read_items(path) == [make_item(1)]
    assert not path.with_name("demo.jsonl.new").exists()
    assert ie.store(path, [make_item(1, "changed")], digest, force=True) != digest


def test_main_imports_one_dataset_and_records_its_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    monkeypatch.setattr(bench.common, "HASHES", data / "hashes.json")
    monkeypatch.setattr(ie, "DATA", data)
    monkeypatch.setattr(ie, "EXTERNAL_DATA", data / "external")
    monkeypatch.setattr(ie, "EXTERNAL_CACHE", tmp_path / "cache")
    data.mkdir()
    (data / "hashes.json").write_text('{"real/papers.jsonl": "abc"}\n', encoding="utf-8")
    monkeypatch.setattr(
        ie, "IMPORTERS", {"demo": lambda client, cache: [make_item(2), make_item(1)]}
    )

    assert ie.main(["--only", "demo"]) == 0

    written = data / "external" / "demo.jsonl"
    assert [item.id for item in read_items(written)] == ["demo:test:001", "demo:test:002"]
    hashes = json.loads((data / "hashes.json").read_text(encoding="utf-8"))
    assert hashes == {
        "external/demo.jsonl": bench.common.sha256_file(written),
        "real/papers.jsonl": "abc",
    }
