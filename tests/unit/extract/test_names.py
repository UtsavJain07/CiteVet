from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from citevet.extract.names import parse_bibtex_names
from citevet.models import Author


def names(value: str) -> list[tuple[str, str | None]]:
    authors, _ = parse_bibtex_names(value)
    return [(author.family, author.given) for author in authors]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # "Last, First" and "First Last", separated by "and" in any case.
        (
            "Vaswani, Ashish and Shazeer, Noam AND Niki Parmar",
            [("Vaswani", "Ashish"), ("Shazeer", "Noam"), ("Parmar", "Niki")],
        ),
        ("Kingma, Diederik P and Ba, Jimmy", [("Kingma", "Diederik P"), ("Ba", "Jimmy")]),
        ("Vaswani,Ashish", [("Vaswani", "Ashish")]),
        ("J.~R.~R. Tolkien", [("Tolkien", "J. R. R.")]),
        ("Plato", [("Plato", None)]),
        # The von part stays in the family name.
        ("Laurens van der Maaten", [("van der Maaten", "Laurens")]),
        ("van der Maaten, Laurens", [("van der Maaten", "Laurens")]),
        ("Ludwig van Beethoven", [("van Beethoven", "Ludwig")]),
        ("Jean de La Fontaine", [("de La Fontaine", "Jean")]),
        ("Della Monica, John", [("Della Monica", "John")]),
        ("van Gogh", [("van Gogh", None)]),
        ("Jean d'Alembert", [("d'Alembert", "Jean")]),
        # Suffixes are dropped, in both forms.
        ("de la Fontaine, Jr., Jean", [("de la Fontaine", "Jean")]),
        ("King, Jr., Martin Luther", [("King", "Martin Luther")]),
        ("Martin Luther King Jr.", [("King", "Martin Luther")]),
        # Braces protect organisations, "and" and commas.
        ("{World Health Organization}", [("World Health Organization", None)]),
        (
            "{Barnes and Noble, Inc.} and Smith, J.",
            [("Barnes and Noble, Inc.", None), ("Smith", "J.")],
        ),
        ("{LeCun}, Yann", [("LeCun", "Yann")]),
        ("{van} Gogh, Vincent", [("van Gogh", "Vincent")]),
        # LaTeX is decoded per part, after splitting.
        (r"{\'E}mile Durkheim", [("Durkheim", "Émile")]),
        (r"M{\"u}ller, Thomas", [("Müller", "Thomas")]),
        (r"Ming{-}Wei Chang", [("Chang", "Ming-Wei")]),
        (r"Tom{\'{a}}s Pajdla", [("Pajdla", "Tomás")]),
        (r"Kaiser, {\L}ukasz", [("Kaiser", "Łukasz")]),
        (r"P. Erd{\H{o}}s and A. R{\'e}nyi", [("Erdős", "P."), ("Rényi", "A.")]),
        # A name typed in lower case has no von part to find.
        ("jane doe", [("doe", "jane")]),
        # Lists written with commas instead of "and".
        (
            "Ada Lovelace, Alan Turing, Grace Hopper",
            [("Lovelace", "Ada"), ("Turing", "Alan"), ("Hopper", "Grace")],
        ),
        ("Lovelace, Ada, Turing, Alan", [("Lovelace", "Ada"), ("Turing", "Alan")]),
        # Stray separators produce no empty names.
        ("Doe, John,", [("Doe", "John")]),
        ("Smith, J. and", [("Smith", "J.")]),
        (" and ", []),
        ("", []),
    ],
)
def test_parse_bibtex_names(value: str, expected: list[tuple[str, str | None]]) -> None:
    assert names(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Vaswani, Ashish and others", [Author(family="Vaswani", given="Ashish")]),
        (
            "{OpenAI} and Achiam, Josh and Others",
            [Author(family="OpenAI"), Author(family="Achiam", given="Josh")],
        ),
        ("Vaswani, Ashish et al.", [Author(family="Vaswani", given="Ashish")]),
        ("A. Smith et~al", [Author(family="Smith", given="A.")]),
        ("Smith, John and et al.", [Author(family="Smith", given="John")]),
    ],
)
def test_truncated_lists(value: str, expected: list[Author]) -> None:
    assert parse_bibtex_names(value) == (expected, True)


def test_complete_list_is_not_truncated() -> None:
    assert parse_bibtex_names("Devlin, Jacob and Chang, Ming-Wei")[1] is False


@given(st.text())
def test_never_raises_and_never_returns_an_empty_family(value: str) -> None:
    authors, truncated = parse_bibtex_names(value)
    assert isinstance(truncated, bool)
    assert all(author.family for author in authors)
