from __future__ import annotations

import pytest
from unit.pipeline.doubles import VASWANI, entry, names

from citevet.models import Author, Reference
from citevet.pipeline.query import MAX_QUERY_AUTHORS, build_query, looks_like_preprint
from citevet.sources.base import SearchQuery

NEURIPS = "Advances in Neural Information Processing Systems"


def printed(raw: str, **fields: object) -> Reference:
    """A reference read from text: no entry type, the printed string as ``raw``."""
    return Reference(id="ref-1", index=0, raw=raw, **fields)


def test_bibtex_entry_becomes_a_bibliographic_string() -> None:
    ref = entry(
        "vaswani2017",
        entry_type="inproceedings",
        title="Attention Is All You Need",
        authors=VASWANI,
        year=2017,
        venue=NEURIPS,
    )

    assert build_query(ref) == SearchQuery(
        raw=f"Vaswani, Shazeer, Parmar, Attention Is All You Need, {NEURIPS}, 2017",
        title="Attention Is All You Need",
        authors=("Vaswani", "Shazeer", "Parmar"),
        year=2017,
        venue=NEURIPS,
    )


def test_long_author_lists_are_shortened_in_the_string_only() -> None:
    authors = [Author(family=f"Author{number}", given="A.") for number in range(20)]
    ref = entry(title="Observation of a new boson", authors=authors, year=2012)

    query = build_query(ref)

    assert query is not None
    assert query.raw.startswith(", ".join(f"Author{n}" for n in range(MAX_QUERY_AUTHORS)) + ",")
    assert "Author6" not in query.raw
    assert len(query.authors) == 20


def test_truncation_markers_and_blank_names_are_not_authors() -> None:
    authors = [*names("Jane Doe"), Author(family="others"), Author(family=" ")]
    ref = entry(title="A study of things", authors=authors)

    query = build_query(ref)

    assert query is not None
    assert query.authors == ("Doe",)
    assert query.raw == "Doe, A study of things"


def test_organisation_authors_are_kept_whole() -> None:
    ref = entry(
        title="An integrated encyclopedia of DNA elements in the human genome",
        authors=[Author(family="The ENCODE Project Consortium")],
    )

    query = build_query(ref)

    assert query is not None
    assert query.authors == ("The ENCODE Project Consortium",)


def test_entry_without_a_title_is_searched_by_its_other_fields() -> None:
    ref = entry(
        entry_type="misc", authors=names("Jane Doe"), venue="Royal Society Lectures", year=1931
    )

    assert build_query(ref) == SearchQuery(
        raw="Doe, Royal Society Lectures, 1931",
        authors=("Doe",),
        year=1931,
        venue="Royal Society Lectures",
    )


def test_text_reference_is_searched_as_printed() -> None:
    ref = printed("  J. Doe.  A study\nof   things.  J. Things 3 (2020). ")

    query = build_query(ref)

    assert query is not None
    assert query.raw == "J. Doe. A study of things. J. Things 3 (2020)."
    assert query.title is None


@pytest.mark.parametrize(
    "ref",
    [
        pytest.param(printed("Doe 2020, p. 7"), id="short-text"),
        pytest.param(entry(entry_type="misc", authors=names("Jane Doe"), year=2020), id="bibtex"),
        pytest.param(printed(""), id="empty"),
    ],
)
def test_too_little_to_search_for(ref: Reference) -> None:
    assert build_query(ref) is None


def test_a_title_is_always_enough() -> None:
    query = build_query(printed("", title="Go"))

    assert query is not None
    assert (query.raw, query.title) == ("Go", "Go")


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        pytest.param({"arxiv_id": "1706.03762"}, True, id="bare-arxiv-id"),
        pytest.param({"venue": "arXiv preprint arXiv:1706.03762"}, True, id="arxiv-journal"),
        pytest.param({"venue": "CoRR"}, True, id="corr"),
        pytest.param({"venue": "bioRxiv"}, True, id="biorxiv"),
        pytest.param({"fields": {"note": "arXiv:1706.03762"}}, True, id="note"),
        pytest.param({"fields": {"howpublished": "ArXiv e-prints"}}, True, id="howpublished"),
        pytest.param({"venue": NEURIPS, "arxiv_id": "1706.03762"}, False, id="named-venue"),
        pytest.param(
            {"venue": "Nature", "fields": {"note": "arXiv:1706.03762"}}, False, id="nature"
        ),
        pytest.param({}, False, id="nothing"),
    ],
)
def test_looks_like_preprint(fields: dict[str, object], expected: bool) -> None:
    ref = entry(title="Attention Is All You Need", **fields)

    assert looks_like_preprint(ref) is expected


def test_a_short_reference_located_by_journal_volume_and_page_is_searched() -> None:
    from citevet.models import Author, Reference
    from citevet.pipeline.query import build_query

    ref = Reference(
        id="ref-1",
        index=0,
        raw="A. K. Geim, Science 324, 1530 (2009).",
        authors=[Author(family="Geim", given="A. K.")],
        year=2009,
        venue="Science",
        volume="324",
        pages="1530",
    )
    query = build_query(ref)
    assert query is not None
    assert query.raw == "A. K. Geim, Science 324, 1530 (2009)."
    unlocated = ref.model_copy(update={"volume": None, "pages": None, "authors": []})
    assert build_query(unlocated) is None


def test_a_reference_located_by_its_numbers_passes_them_on() -> None:
    ref = printed(
        "J. Aasi et al., Classical Quantum Gravity 32, 074001 (2015).",
        authors=[Author(family="Aasi", given="J.")],
        year=2015,
        venue="Classical Quantum Gravity",
        volume="32",
        pages="074001",
    )

    query = build_query(ref)

    assert query is not None
    assert (query.volume, query.first_page, query.year) == ("32", "074001", 2015)
    assert query.located


@pytest.mark.parametrize(
    ("fields", "first_page", "located"),
    [
        pytest.param({"pages": "1163–1174"}, "1163", True, id="page-range"),
        pytest.param({"pages": "1163–1174", "year": None}, "1163", False, id="no-year"),
        pytest.param({"pages": None}, None, False, id="no-page"),
        pytest.param({"title": "Coincidence detection"}, "1163", False, id="has-a-title"),
    ],
)
def test_a_query_is_located_only_by_volume_first_page_and_year_without_a_title(
    fields: dict[str, object], first_page: str | None, located: bool
) -> None:
    values: dict[str, object] = {
        "authors": [Author(family="Krolak", given="A.")],
        "year": 1987,
        "venue": "Gen. Relativ. Gravit.",
        "volume": "19",
        "pages": "1163",
        **fields,
    }
    ref = printed("A. Krolak and B. F. Schutz, Gen. Relativ. Gravit. 19, 1163 (1987).", **values)

    query = build_query(ref)

    assert query is not None
    assert query.first_page == first_page
    assert query.located is located
