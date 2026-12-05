from __future__ import annotations

import pytest

from citevet.models import Author
from citevet.text import split_display_name, strip_markup, truncate


def test_strip_markup_keeps_math_text() -> None:
    title = "On <i>α</i>-stable <mml:math><mml:mi>β</mml:mi></mml:math> laws &amp; more"
    assert strip_markup(title) == "On α-stable β laws & more"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Ashish Vaswani", Author(family="Vaswani", given="Ashish")),
        ("Ludwig van Beethoven", Author(family="van Beethoven", given="Ludwig")),
        ("Martin Luther King Jr.", Author(family="King", given="Martin Luther")),
        ("Vaswani, Ashish", Author(family="Vaswani", given="Ashish")),
        ("Plato", Author(family="Plato")),
        ("  ", None),
    ],
)
def test_split_display_name(name: str, expected: Author | None) -> None:
    assert split_display_name(name) == expected


def test_truncate() -> None:
    assert truncate("short", 10) == "short"
    assert truncate("a long sentence here", 10) == "a long se…"


def test_strip_markup_decodes_double_escaped_tags() -> None:
    assert strip_markup("&amp;lt;i&amp;gt;In vivo&amp;lt;/i&amp;gt; imaging") == "In vivo imaging"
    assert strip_markup("&lt;scp&gt;BERT&lt;/scp&gt; models") == "BERT models"


def test_strip_markup_keeps_comparison_signs() -> None:
    assert strip_markup("Bounds when x < y and y > z") == "Bounds when x < y and y > z"
    assert strip_markup("<jats:italic>E. coli</jats:italic> growth") == "E. coli growth"
