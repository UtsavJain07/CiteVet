from __future__ import annotations

import unicodedata

import pytest
from hypothesis import given
from hypothesis import strategies as st

from citevet.match.normalize import fold, normalize_text, normalize_title, spell_out, tokens


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("Schölkopf", "scholkopf", id="composed-umlaut"),
        pytest.param("Schölkopf", "scholkopf", id="combining-umlaut"),
        pytest.param("Scho¨lkopf", "scholkopf", id="pdf-diaeresis-after-letter"),
        pytest.param("Sch¨olkopf", "scholkopf", id="pdf-diaeresis-before-letter"),
        pytest.param("Erd˝os", "erdos", id="pdf-double-acute"),
        pytest.param("Łukasz Kaiser", "lukasz kaiser", id="l-with-stroke"),
        pytest.param("Anders Søgaard", "anders sogaard", id="o-with-stroke"),
        pytest.param("Große", "grosse", id="sharp-s"),
        pytest.param("ﬁne-tuning", "fine-tuning", id="ligature"),
        pytest.param("ＢＥＲＴ", "bert", id="full-width"),
        pytest.param("convolu­tional", "convolutional", id="soft-hyphen"),
        pytest.param("zero​width", "zerowidth", id="zero-width-space"),
        pytest.param("line\x02end", "lineend", id="pdf-hyphen-marker"),
        pytest.param("Nguyễn Đức Thắng", "nguyen duc thang", id="vietnamese"),
        pytest.param("Antonín Dvořák", "antonin dvorak", id="caron"),
    ],
)
def test_fold(text: str, expected: str) -> None:
    assert fold(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("Convolu-\ntional Networks", "convolutional networks", id="line-end-hyphen"),
        pytest.param("convolu\x02\r\ntional", "convolutional", id="pdf-hyphen-marker"),
        pytest.param("Deep Resid-\r\n   ual Learning", "deep residual learning", id="crlf-indent"),
        pytest.param("state-of-the-art results", "state of the art results", id="inline-hyphen"),
        pytest.param(
            "Pattern Recognition & Machine Learning",
            "pattern recognition and machine learning",
            id="ampersand",
        ),
        pytest.param("  Attention   Is All You Need. ", "attention is all you need", id="spacing"),
        pytest.param(
            "{BERT}: Pre-training of Deep Bidirectional Transformers",
            "bert pre training of deep bidirectional transformers",
            id="braces",
        ),
        pytest.param("“Quoted” — title’s (2019)", "quoted title s 2019", id="typographic"),
        pytest.param("snake_case", "snake case", id="underscore"),
        pytest.param("", "", id="empty"),
    ],
)
def test_normalize_text(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        pytest.param(
            "RETRACTED: Attention Is All You Need.", "attention is all you need", id="elsevier"
        ),
        pytest.param(
            "RETRACTED ARTICLE: Deep residual learning", "deep residual learning", id="springer"
        ),
        pytest.param(
            "Retracted article: Deep residual learning", "deep residual learning", id="mixed-case"
        ),
        pytest.param("WITHDRAWN: A study of sleep", "a study of sleep", id="withdrawn"),
        pytest.param("[Retracted] A study of sleep", "a study of sleep", id="bracketed"),
        pytest.param(
            "Withdrawn patients in clinical trials",
            "withdrawn patients in clinical trials",
            id="ordinary-word-without-colon",
        ),
        pytest.param(
            "Retraction note: A study of sleep",
            "retraction note a study of sleep",
            id="notices-keep-their-words",
        ),
    ],
)
def test_normalize_title_drops_publication_status_markers(title: str, expected: str) -> None:
    assert normalize_title(title) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("Müller", "Mueller", id="u-umlaut"),
        pytest.param("Schölkopf", "Schoelkopf", id="o-umlaut"),
        pytest.param("Rätsch", "Raetsch", id="a-umlaut"),
        pytest.param("ÄÖÜ", "AeOeUe", id="capitals"),
        pytest.param("Müller", "Mueller", id="decomposed"),
        pytest.param("Große", "Grosse", id="sharp-s"),
        pytest.param("Ångström", "Aangstroem", id="ring"),
        pytest.param("Søgaard", "Soegaard", id="o-stroke"),
        pytest.param("Æsir", "Aesir", id="ash"),
        pytest.param("Dvořák, Hue", "Dvořák, Hue", id="others-unchanged"),
    ],
)
def test_spell_out(text: str, expected: str) -> None:
    assert spell_out(text) == expected


def test_tokens() -> None:
    assert tokens("Deep  learning-based models.") == ["deep", "learning", "based", "models"]
    assert tokens(" ¨ ") == []


@given(st.text())
def test_fold_is_idempotent(text: str) -> None:
    assert fold(fold(text)) == fold(text)


@given(st.text())
def test_normalize_text_is_idempotent(text: str) -> None:
    once = normalize_text(text)
    assert normalize_text(once) == once


@given(st.text())
def test_normalize_title_is_idempotent(text: str) -> None:
    once = normalize_title(text)
    assert normalize_title(once) == once


@given(st.text())
def test_normalized_text_is_words_and_single_spaces(text: str) -> None:
    normalised = normalize_text(text)
    assert normalised == " ".join(normalised.split())
    assert all(char == " " or unicodedata.category(char)[0] in "LNM" for char in normalised)
    assert tokens(text) == normalised.split()


_LETTERS = st.sampled_from("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_MARKS = st.characters(
    categories=["Mn", "Me"], min_codepoint=0x0300, max_codepoint=0x036F
) | st.characters(categories=["Mn", "Me"], min_codepoint=0x1DC0, max_codepoint=0x20FF)


@given(st.lists(st.tuples(_LETTERS, st.lists(_MARKS, max_size=3)), min_size=1, max_size=20))
def test_accents_fold_to_the_base_letter(letters: list[tuple[str, list[str]]]) -> None:
    accented = "".join(base + "".join(marks) for base, marks in letters)
    plain = "".join(base for base, _ in letters).lower()
    assert fold(unicodedata.normalize("NFC", accented)) == plain
    assert fold(unicodedata.normalize("NFD", accented)) == plain


_DETACHED = st.sampled_from(["¨", "´", *map(chr, range(0x02C6, 0x02DE))])


@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1), _DETACHED, st.data())
def test_detached_accents_from_pdf_text_vanish(word: str, accent: str, data: st.DataObject) -> None:
    position = data.draw(st.integers(min_value=0, max_value=len(word)))
    assert fold(word[:position] + accent + word[position:]) == word
