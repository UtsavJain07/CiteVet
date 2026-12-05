from __future__ import annotations

from unit.pipeline.doubles import LECUN, NATURE, entry, names, record

from citevet.models import CheckResult, Flag, Match, Verdict, Work
from citevet.pipeline.duplicates import mark_duplicates


def matched(key: str, work: Work, **fields: object) -> CheckResult:
    values: dict[str, object] = {"title": work.title, "authors": work.authors}
    values.update(fields)
    match = Match(work=work, method="search", title_score=100.0, author_match=True)
    return CheckResult(
        reference=entry(key, **values),
        verdict=Verdict.VERIFIED,
        summary="Matches",
        match=match,
    )


def unmatched(key: str, title: str | None, *authors: str) -> CheckResult:
    ref = entry(key, title=title, authors=names(*authors))
    return CheckResult(reference=ref, verdict=Verdict.NOT_FOUND, summary="Not found")


def flagged(results: list[CheckResult]) -> dict[str, str | None]:
    mark_duplicates(results)
    return {
        result.reference.id: result.duplicate_of
        for result in results
        if Flag.DUPLICATE in result.flags
    }


def test_same_doi_marks_every_later_entry() -> None:
    upper = NATURE.model_copy(
        update={"source": "openalex", "id": "W1", "doi": "10.1038/NATURE14539"}
    )
    results = [
        matched("first", NATURE),
        matched("other", record("Something else", doi="10.1000/else")),
        matched("second", upper),
        matched("third", NATURE),
    ]

    assert flagged(results) == {"second": "first", "third": "first"}


def test_same_preprint_through_different_sources() -> None:
    datacite = record(
        "Attention Is All You Need", source="datacite", doi="10.48550/arxiv.1706.03762"
    )
    semanticscholar = record(
        "Attention Is All You Need", source="semanticscholar", id="abc", arxiv_id="1706.03762"
    )

    assert flagged([matched("a", datacite), matched("b", semanticscholar)]) == {"b": "a"}


def test_preprint_and_published_version_are_not_duplicates() -> None:
    preprint = record("Attention Is All You Need", source="arxiv", arxiv_id="1706.03762")
    published = record(
        "Attention Is All You Need", doi="10.5555/3295222.3295349", arxiv_id="1706.03762"
    )

    assert flagged([matched("a", preprint), matched("b", published)]) == {}


def test_records_without_identifiers_compare_by_source_and_id() -> None:
    first = record("Untitled notes", source="openlibrary", id="OL1W")
    same = record("Untitled notes", source="openlibrary", id="OL1W")
    other = record("Untitled notes", source="openlibrary", id="OL2W")

    assert flagged([matched("a", first), matched("b", same), matched("c", other)]) == {"b": "a"}


def test_unmatched_entries_compare_by_title_and_first_author() -> None:
    results = [
        unmatched("a", "Deep Learning!", "Yann LeCun", "Yoshua Bengio"),
        unmatched("b", "deep   learning", "Y. LeCun"),
        unmatched("c", "Deep learning", "Geoffrey Hinton"),
        unmatched("d", None, "Yann LeCun"),
        unmatched("e", None, "Yann LeCun"),
    ]

    assert flagged(results) == {"b": "a"}


def test_matched_and_unmatched_entries_are_never_compared() -> None:
    results = [matched("a", NATURE), unmatched("b", "Deep learning", "Yann LeCun")]

    assert flagged(results) == {}


def test_marking_twice_changes_nothing() -> None:
    results = [matched("a", NATURE, authors=LECUN), matched("b", NATURE)]

    mark_duplicates(results)
    mark_duplicates(results)

    assert results[1].flags == [Flag.DUPLICATE]
    assert results[1].duplicate_of == "a"
    assert results[0].flags == []
    assert results[0].duplicate_of is None


def test_spelled_out_umlauts_count_as_the_same_first_author() -> None:
    from citevet.models import Author, CheckResult, Reference, Verdict

    def unmatched(key: str, family: str) -> CheckResult:
        ref = Reference(
            id=key, index=0, raw="", title="Kernel methods", authors=[Author(family=family)]
        )
        return CheckResult(reference=ref, verdict=Verdict.NOT_FOUND, summary="")

    first, second = unmatched("a", "Müller"), unmatched("b", "Mueller")
    mark_duplicates([first, second])
    assert second.duplicate_of == "a"
