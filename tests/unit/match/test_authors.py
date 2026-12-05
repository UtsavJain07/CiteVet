from __future__ import annotations

import time

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from unit.match.factories import people, person

from citevet.match.authors import (
    author_key,
    compare_authors,
    families_in_record,
    is_organisation,
    is_truncation_marker,
    same_author,
    same_family,
    surname_in_text,
)
from citevet.models import Author


@pytest.mark.parametrize(
    ("author", "key"),
    [
        pytest.param(person("van der Maaten", "Laurens"), "maaten", id="particles"),
        pytest.param(person("Schölkopf", "Bernhard"), "scholkopf", id="accent"),
        pytest.param(person("King Jr.", "Martin Luther"), "king", id="suffix"),
        pytest.param(person("O'Neil", "Cathy"), "oneil", id="apostrophe"),
        pytest.param(person("Le", "Quoc V."), "le", id="particle-is-the-name"),
        pytest.param(person("Lévy-Leblond", "Jean-Marc"), "leblond", id="double-barrelled"),
    ],
)
def test_author_key(author: Author, key: str) -> None:
    assert author_key(author) == key


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        pytest.param(person("Schölkopf", "Bernhard"), person("Scholkopf", "B."), True, id="accent"),
        pytest.param(person("Kaiser", "Łukasz"), person("Kaiser", "Lukasz"), True, id="stroke"),
        pytest.param(person("Søgaard", "Anders"), person("Sogaard", "A."), True, id="o-stroke"),
        pytest.param(
            person("Müller", "Klaus-Robert"), person("Mueller", "K.-R."), True, id="umlaut-as-ue"
        ),
        pytest.param(
            person("Schölkopf", "Bernhard"), person("Schoelkopf", "B."), True, id="umlaut-as-oe"
        ),
        pytest.param(person("Rätsch", "Gunnar"), person("Raetsch", "G."), True, id="umlaut-as-ae"),
        pytest.param(person("Müller", "K."), person("Mueller", "K."), True, id="decomposed-umlaut"),
        pytest.param(person("Søgaard", "Anders"), person("Soegaard", "A."), True, id="o-stroke-oe"),
        pytest.param(person("Ångström", "A."), person("Aangstroem", "A."), True, id="ring-as-aa"),
        pytest.param(person("Mueller", "K."), person("Muller", "K."), True, id="umlaut-dropped"),
        pytest.param(person("Schoelkopf", "B."), person("Scholkopf", "B."), True, id="oe-dropped"),
        pytest.param(person("Hue", "J."), person("Hu", "J."), False, id="short-e-is-not-dropped"),
        pytest.param(person("Yue", "Z."), person("Yu", "Z."), False, id="yue-is-not-yu"),
        pytest.param(person("Mueller", "K."), person("Miller", "K."), False, id="not-miller"),
        pytest.param(
            person("Schmidhuber", "Jürgen"),
            person("Juergen", "Schmidhuber"),
            True,
            id="cjk-style-swap-with-umlaut",
        ),
        pytest.param(
            person("van der Maaten", "Laurens"), person("Maaten", "L. V. D."), True, id="particles"
        ),
        pytest.param(
            person("van der Maaten", "Laurens"), person("Van Der Maaten", "L."), True, id="case"
        ),
        pytest.param(person("Le Cun", "Yann"), person("LeCun", "Y."), True, id="joined-particle"),
        pytest.param(
            person("de Gruyter", "Walter"),
            person("Gruyter", "Walter de"),
            True,
            id="particle-moved",
        ),
        pytest.param(person("O'Neil", "Cathy"), person("ONeil", "C."), True, id="apostrophe"),
        pytest.param(person("He", "Kaiming"), person("Kaiming", "He"), True, id="cjk-swap"),
        pytest.param(person("Li", "Fei-Fei"), person("Fei-Fei", "Li"), True, id="cjk-swap-hyphen"),
        pytest.param(person("He", "K."), person("Kaiming", "He"), True, id="cjk-swap-initial"),
        pytest.param(
            person("Wang", "Xiaogang"), person("Wang", "Xiao-Gang"), True, id="cjk-hyphen"
        ),
        pytest.param(
            person("Smith", "J. Robert"), person("Smith", "Robert"), True, id="middle-name"
        ),
        pytest.param(person("Smith", "JP"), person("Smith", "John Paul"), True, id="initials-run"),
        pytest.param(person("Smith", "John"), person("Smith"), True, id="no-given-name"),
        pytest.param(
            person("García Márquez", "Gabriel"),
            person("García", "Gabriel"),
            True,
            id="two-surnames",
        ),
        pytest.param(person("Bengio", "Yoshua"), person("Bengio", "Samy"), False, id="initials"),
        pytest.param(person("Vaswani", "Ashish"), person("Shazeer", "Noam"), False, id="different"),
        pytest.param(
            person("Lee", "Kenton"),
            person("Toutanova", "Kristina Lee"),
            False,
            id="middle-not-swap",
        ),
        pytest.param(person("Wang", "Wei"), person("Li", "Wang"), False, id="half-swap"),
        pytest.param(
            person("World Health Organization"),
            person("Organization", "World Health"),
            True,
            id="organisation-parsed-as-person",
        ),
        pytest.param(person("World Health Organization"), person("WHO"), True, id="acronym"),
        pytest.param(
            person("The ATLAS Collaboration"), person("ATLAS Collaboration"), True, id="article"
        ),
        pytest.param(
            person("ATLAS Collaboration"), person("CMS Collaboration"), False, id="other-group"
        ),
        pytest.param(person("Collaboration"), person("CMS Collaboration"), False, id="generic"),
        pytest.param(person("OpenAI"), person("OpenAI Team"), True, id="team"),
        pytest.param(person("OpenAI"), person("OpenAI"), True, id="single-word"),
        pytest.param(person("?"), person("?"), False, id="no-words"),
    ],
)
def test_same_author(a: Author, b: Author, expected: bool) -> None:
    assert same_author(a, b) is expected
    assert same_author(b, a) is expected


def test_same_family_ignores_conflicting_initials() -> None:
    assert same_family(person("Bengio", "Yoshua"), person("Bengio", "Samy"))
    assert not same_family(person("Bengio", "Yoshua"), person("Hinton", "Geoffrey"))


def test_organisations_and_truncation_markers() -> None:
    assert is_organisation(person("ATLAS Collaboration"))
    assert is_organisation(person("Organization", "World Health"))
    assert not is_organisation(person("van der Maaten"))
    assert is_truncation_marker(person("others"))
    assert is_truncation_marker(person("et al."))
    assert not is_truncation_marker(person("Others", "Jane"))


@pytest.mark.parametrize(
    ("author", "text", "expected"),
    [
        pytest.param(
            person("van der Maaten", "Laurens"),
            "L. van der Maaten and G. Hinton. Visualizing data using t-SNE. JMLR, 2008.",
            True,
            id="particles",
        ),
        pytest.param(
            person("Schölkopf", "Bernhard"),
            "B. Scho¨lkopf and A. J. Smola. Learning with Kernels. MIT Press, 2002.",
            True,
            id="pdf-accent",
        ),
        pytest.param(
            person("Schoelkopf", "B."),
            "B. Schölkopf and A. J. Smola. Learning with Kernels. MIT Press, 2002.",
            True,
            id="umlaut-in-text",
        ),
        pytest.param(
            person("Schölkopf", "Bernhard"),
            "B. Schoelkopf and A. J. Smola. Learning with Kernels. MIT Press, 2002.",
            True,
            id="umlaut-spelled-out-in-text",
        ),
        pytest.param(
            person("Muller", "K."), "K. Mueller. Kernel methods. 2001.", True, id="umlaut-dropped"
        ),
        pytest.param(person("Yu", "Z."), "Z. Yue. Graph methods. 2020.", False, id="yu-not-yue"),
        pytest.param(
            person("LeCun", "Yann"), "Y. Le Cun, L. Bottou. Gradient-based", True, id="split"
        ),
        pytest.param(
            person("Le Cun", "Yann"), "LeCun, Y., Bottou, L.: Gradient-based", True, id="join"
        ),
        pytest.param(
            person("Kaiming", "He"), "K. He, X. Zhang, S. Ren, J. Sun", True, id="cjk-swap"
        ),
        pytest.param(
            person("Kaiming", "He"), "He said it works. X. Zhang", False, id="swap-no-initial"
        ),
        pytest.param(
            person("Miller", "John"), "John Smith and Jane Doe. A title.", False, id="given-only"
        ),
        pytest.param(
            person("World Health Organization"),
            "World Health Organization. Global tuberculosis report. 2020.",
            True,
            id="organisation",
        ),
        pytest.param(person("Hinton", "Geoffrey"), "", False, id="empty"),
    ],
)
def test_surname_in_text(author: Author, text: str, expected: bool) -> None:
    assert surname_in_text(author, text) is expected


_TRANSFORMER = people(
    "Ashish Vaswani",
    "Noam Shazeer",
    "Niki Parmar",
    "Jakob Uszkoreit",
    "Llion Jones",
    "Aidan N. Gomez",
    "Łukasz Kaiser",
    "Illia Polosukhin",
)


def test_full_author_list_matches_in_order() -> None:
    result = compare_authors(_TRANSFORMER, _TRANSFORMER, cited_truncated=False)
    assert result.first_match
    assert result.first_position == 0
    assert (result.matched, result.cited, result.found) == (8, 8, 8)
    assert result.unmatched_cited == ()
    assert result.missing == ()


def test_et_al_hides_the_missing_authors() -> None:
    cited = people("A. Vaswani", "N. Shazeer")
    result = compare_authors(cited, _TRANSFORMER, cited_truncated=True)
    assert (result.matched, result.cited, result.found) == (2, 2, 8)
    assert result.missing == ()


def test_others_entry_counts_as_truncation() -> None:
    cited = [*people("A. Vaswani"), person("others")]
    result = compare_authors(cited, _TRANSFORMER, cited_truncated=False)
    assert result.cited == 1
    assert result.missing == ()


def test_short_list_without_et_al_reports_missing_authors() -> None:
    cited = people("A. Vaswani", "N. Shazeer")
    result = compare_authors(cited, _TRANSFORMER[:4], cited_truncated=False)
    assert [str(author) for author in result.missing] == ["Niki Parmar", "Jakob Uszkoreit"]


def test_order_and_absent_authors() -> None:
    cited = people("Noam Shazeer", "Ashish Vaswani", "Jane Doe")
    result = compare_authors(cited, _TRANSFORMER, cited_truncated=True)
    assert result.first_match
    assert result.first_position == 1
    assert [str(author) for author in result.unmatched_cited] == ["Jane Doe"]


def test_absent_first_author() -> None:
    result = compare_authors(people("Jane Doe"), _TRANSFORMER, cited_truncated=True)
    assert not result.first_match
    assert result.first_position is None
    assert result.matched == 0


def test_namesakes_pair_one_to_one() -> None:
    cited = people("Samy Bengio", "Yoshua Bengio")
    record = people("Yoshua Bengio", "Samy Bengio")
    result = compare_authors(cited, record, cited_truncated=False)
    assert result.first_position == 1
    assert result.matched == 2


def test_empty_lists() -> None:
    result = compare_authors([], _TRANSFORMER, cited_truncated=False)
    assert (result.cited, result.first_position, result.first_match) == (0, None, False)
    assert compare_authors(_TRANSFORMER, [], cited_truncated=False).found == 0


def test_families_in_record() -> None:
    cited = people("Samy Bengio", "Jane Doe")
    assert families_in_record(cited, people("Yoshua Bengio")) == [True, False]


def test_umlauts_spelled_out_in_the_citation_match_the_record() -> None:
    # Müller, Mika, Rätsch, Tsuda and Schölkopf (2001), doi:10.1109/72.914517, as often cited.
    record = people("K.-R. Müller", "S. Mika", "G. Rätsch", "K. Tsuda", "B. Schölkopf")
    cited = people("Mueller, K.-R.", "Mika, S.", "Raetsch, G.", "Tsuda, K.", "Schoelkopf, B.")
    result = compare_authors(cited, record, cited_truncated=False)
    assert result.first_match
    assert (result.first_position, result.matched) == (0, 5)
    assert (result.unmatched_cited, result.missing) == ((), ())
    assert families_in_record(people("Jane Mueller", "Jane Ratsch"), record) == [True, True]


def test_collaboration_sized_record_is_fast() -> None:
    record = [person(f"Author{i}", "A.") for i in range(3000)]
    cited = [person(f"Author{i}", "A.") for i in range(2999, 2499, -1)]
    start = time.perf_counter()
    result = compare_authors(cited, record, cited_truncated=False)
    assert time.perf_counter() - start < 2.0
    assert result.matched == 500
    assert result.first_position == 2999


_FAMILIES = st.sampled_from(
    [
        "He",
        "Kaiming",
        "Li",
        "Fei-Fei",
        "Wang",
        "van der Maaten",
        "Maaten",
        "LeCun",
        "Le Cun",
        "Bengio",
        "World Health Organization",
        "WHO",
        "ATLAS Collaboration",
        "García Márquez",
        "O'Neil",
        "Le",
        "Müller",
        "Mueller",
        "Muller",
        "Schölkopf",
        "Schoelkopf",
        "Hu",
        "Hue",
        "",
    ]
)
_GIVEN = st.one_of(
    st.none(),
    st.sampled_from(
        [
            "He",
            "Kaiming",
            "K.",
            "Fei-Fei",
            "Li",
            "Yoshua",
            "Y.",
            "JP",
            "Jürgen",
            "Juergen",
            "Ö.",
            "",
        ]
    ),
)
_NAMES = st.builds(
    Author, family=_FAMILIES | st.text(max_size=12), given=_GIVEN | st.text(max_size=8)
)


@given(_NAMES, _NAMES)
def test_same_author_is_symmetric(a: Author, b: Author) -> None:
    assert same_author(a, b) == same_author(b, a)


@given(_NAMES)
@example(Author(family="A:A"))
@example(Author(family="The Of"))
@example(Author(family="\u02bc"))
def test_same_author_is_reflexive_for_names_with_words(a: Author) -> None:
    # "Words" as the matcher sees them: apostrophes are dropped, so "ʼ" alone has none.
    if author_key(a):
        assert same_author(a, a)


@given(_NAMES, st.text(max_size=80))
def test_surname_in_text_never_raises(author: Author, text: str) -> None:
    surname_in_text(author, text)


def _pairs_by_full_scan(cited: list[Author], record: list[Author]) -> dict[int, int]:
    pairs: dict[int, int] = {}
    used: set[int] = set()
    for i, author in enumerate(cited):
        for j, candidate in enumerate(record):
            if j not in used and same_author(author, candidate):
                pairs[i] = j
                used.add(j)
                break
    return pairs


@given(st.lists(_NAMES, max_size=5), st.lists(_NAMES, max_size=8))
def test_indexed_pairing_matches_a_full_scan(cited: list[Author], record: list[Author]) -> None:
    people_cited = [author for author in cited if not is_truncation_marker(author)]
    pairs = _pairs_by_full_scan(people_cited, record)
    result = compare_authors(cited, record, cited_truncated=True)
    assert result.matched == len(pairs)
    assert result.first_position == (pairs.get(0) if people_cited else None)
    assert result.unmatched_cited == tuple(
        author for i, author in enumerate(people_cited) if i not in pairs
    )
    assert families_in_record(people_cited, record) == [
        any(same_family(author, candidate) for candidate in record) for author in people_cited
    ]
