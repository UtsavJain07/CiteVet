from __future__ import annotations

import logging
import unicodedata

import pytest
from hypothesis import given
from hypothesis import strategies as st

from citevet.extract.latex import latex_to_text, matching_brace


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # Braces protect capitalisation and disappear.
        (
            "{{BERT}: Pre-training of Deep Bidirectional Transformers}",
            "BERT: Pre-training of Deep Bidirectional Transformers",
        ),
        ("North {A}merican {C}hapter", "North American Chapter"),
        # Accents, in braces or not, become composed characters.
        (r"M{\"u}ller", "Müller"),
        (r"Jos\'{e}", "José"),
        (r"{\'E}mile", "Émile"),
        (r"\c{C}a\u{g}lar", "Çağlar"),
        (r"Erd\H{o}s", "Erdős"),
        (r"Tom{\'{a}}s", "Tomás"),
        (r"{\L}ukasz", "Łukasz"),
        (r"Na\"{\i}ve", "Naïve"),
        (r"Garc{\'\i}a", "García"),
        (r"\AA{}ngstr\"om", "Ångström"),
        (r"Fran{\c{c}}ois", "François"),
        # Math is rendered as text.
        (r"$\alpha$-stable laws", "α-stable laws"),
        (r"An $O(n \log n)$ Sorting Network", "An O(n log n) Sorting Network"),
        (r"$k$-means clustering", "k-means clustering"),
        # Escaped and bare special characters are text.
        (r"Q\&A", "Q&A"),
        ("Q&A", "Q&A"),
        (r"95\% confidence", "95% confidence"),
        ("Correct 100% of the time", "Correct 100% of the time"),
        (r"C\# and F#", "C# and F#"),
        (r"snake\_case", "snake_case"),
        (r"\$5 bill", "$5 bill"),
        ("costs $5", "costs $5"),
        # Typographic ligatures and spacing.
        ("pages 5998--6008", "pages 5998–6008"),
        ("one---two", "one—two"),
        ("``quoted''", "“quoted”"),
        ("Hello~World", "Hello World"),
        (r"Pre\-train\-ing", "Pretraining"),
        # Formatting macros keep their text; sort helpers print nothing.
        (r"\textbf{Bold} and \emph{italic}", "Bold and italic"),
        (r"\texttt{BERT} and \mbox{GPT-2}", "BERT and GPT-2"),
        (r"\textsc{Bert} and {\em emphasis}", "Bert and emphasis"),
        (r"\LaTeX{} and \TeX", "LaTeX and TeX"),
        (r"{\noopsort{1999}}2000", "2000"),
        # Links are verbatim: no comment at %, no space at ~.
        (r"\url{https://example.com/a_b%20c~d}", "https://example.com/a_b%20c~d"),
        (r"\href{https://example.com}{Project page}", "Project page"),
        (r"\href{https://example.com/~user}{}", "https://example.com/~user"),
        ("see https://example.com/~user/a_b today", "see https://example.com/~user/a_b today"),
        # Whitespace is collapsed.
        ("line one\n\n  line\ttwo ", "line one line two"),
    ],
)
def test_latex_to_text(value: str, expected: str) -> None:
    assert latex_to_text(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "{unbalanced",
        "unbalanced}",
        "\\",
        "$",
        r"\href{https://example.com}",
        r"\url{unclosed",
        r"\begin{itemize}",
        r"\end{document}",
        r"\'",
        "{" * 3000 + "deep" + "}" * 3000,
    ],
)
def test_malformed_latex_does_not_raise(value: str) -> None:
    assert isinstance(latex_to_text(value), str)


def test_pylatexenc_logs_nothing_below_errors(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    # A \frac without its arguments makes pylatexenc warn that the macro failed. The uncached
    # function is called, so an earlier rendering of the same value cannot hide the warning.
    latex_to_text.__wrapped__(r"Bounds on \frac{n} and \textbf")
    messages = [record.getMessage() for record in caplog.records]
    assert [name for name in (r.name for r in caplog.records) if name.startswith("pylatex")] == []
    assert not any("failed its substitution" in message for message in messages)


def test_only_pylatexenc_is_quietened() -> None:
    assert logging.getLogger("pylatexenc.latex2text").getEffectiveLevel() == logging.ERROR
    assert logging.getLogger("pylatexenc.latexwalker").getEffectiveLevel() == logging.ERROR
    assert logging.getLogger().getEffectiveLevel() < logging.ERROR


def test_accents_are_composed() -> None:
    text = latex_to_text(r"Schr{\"o}dinger and Poincar\'e")
    assert text == "Schrödinger and Poincaré"
    assert unicodedata.is_normalized("NFC", text)


def test_soft_hyphens_and_zero_width_characters_are_removed() -> None:
    assert latex_to_text("Pre­training​") == "Pretraining"


def test_detached_accents_are_dropped() -> None:
    assert (
        latex_to_text('an accent with nothing under it: \\"') == "an accent with nothing under it:"
    )


_LATEX_SYNTAX = "\\{}$~"


@given(st.text())
def test_never_raises(value: str) -> None:
    assert isinstance(latex_to_text(value), str)


@given(st.text(alphabet=st.characters(blacklist_characters=_LATEX_SYNTAX)))
def test_idempotent_on_plain_text(value: str) -> None:
    once = latex_to_text(value)
    assert latex_to_text(once) == once


@given(
    st.text(
        alphabet=st.characters(
            min_codepoint=0x20,
            max_codepoint=0x7E,
            blacklist_characters=_LATEX_SYNTAX + "`'-?!",
        )
    )
)
def test_plain_ascii_text_only_has_its_whitespace_collapsed(value: str) -> None:
    assert latex_to_text(value) == " ".join(value.split())


def test_matching_brace() -> None:
    text = r"{a {b} \} c}"
    assert matching_brace(text, 0) == len(text) - 1
    assert matching_brace(text, 3) == 5
    assert matching_brace("{never closed", 0) == -1


def test_macro_missing_arguments_leaves_no_template_text() -> None:
    assert "%s" not in latex_to_text(r"The \frac{a} trick")
