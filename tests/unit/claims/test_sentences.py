from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from citevet.claims.sentences import MAX_SENTENCE_CHARS, excerpt, split_sentences


def texts(text: str) -> list[str]:
    return [span.text for span in split_sentences(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "Vaswani et al. (2017) proposed the Transformer. It uses attention.",
            ["Vaswani et al. (2017) proposed the Transformer.", "It uses attention."],
            id="et-al-before-year",
        ),
        pytest.param(
            "This was shown by Smith et al. We extend it to graphs.",
            ["This was shown by Smith et al.", "We extend it to graphs."],
            id="et-al-ends-a-sentence",
        ),
        pytest.param(
            "Smith et al. [4] showed it. Jones et al. showed more.",
            ["Smith et al. [4] showed it.", "Jones et al. showed more."],
            id="et-al-before-citation",
        ),
        pytest.param(
            "Many models, e.g. BERT [3], use attention. Others, i.e. RNNs, do not.",
            ["Many models, e.g. BERT [3], use attention.", "Others, i.e. RNNs, do not."],
            id="e-g-and-i-e",
        ),
        pytest.param(
            "See Fig. 3 and Figs. 4-5. Then see Sec. 2 and Ref. 7 (cf. Table 2).",
            ["See Fig. 3 and Figs. 4-5.", "Then see Sec. 2 and Ref. 7 (cf. Table 2)."],
            id="figures-sections-refs",
        ),
        pytest.param(
            "As shown in Eq. (2), the loss is convex. Eqs. 3 and 4 differ.",
            ["As shown in Eq. (2), the loss is convex.", "Eqs. 3 and 4 differ."],
            id="equations",
        ),
        pytest.param(
            "Dr. Smith and Prof. Jones met approx. 5 times. No. 5 was best. They agreed.",
            ["Dr. Smith and Prof. Jones met approx. 5 times.", "No. 5 was best.", "They agreed."],
            id="titles-and-approx",
        ),
        pytest.param(
            "RNNs vs. Transformers is an old debate. It goes on.",
            ["RNNs vs. Transformers is an old debate.", "It goes on."],
            id="versus",
        ),
        pytest.param(
            "J. R. R. Tolkien wrote it. A. B. Smith disagreed.",
            ["J. R. R. Tolkien wrote it.", "A. B. Smith disagreed."],
            id="initials",
        ),
        pytest.param(
            "See Appendix A. The proof follows.",
            ["See Appendix A.", "The proof follows."],
            id="letter-then-sentence-starter",
        ),
        pytest.param(
            "The rate is 0.05 per step. Accuracy rose by 2.5 points. It converged.",
            ["The rate is 0.05 per step.", "Accuracy rose by 2.5 points.", "It converged."],
            id="decimals",
        ),
        pytest.param(
            "Code is at https://github.com/x/y.git. We release it under www.example.org/a.b.",
            ["Code is at https://github.com/x/y.git.", "We release it under www.example.org/a.b."],
            id="links",
        ),
        pytest.param(
            "In the U.S. Army data, i.i.d. samples were used. Sec. 4 shows more.",
            ["In the U.S. Army data, i.i.d. samples were used.", "Sec. 4 shows more."],
            id="dotted-forms",
        ),
        pytest.param(
            "The effect is known.[12] We confirm it.",
            ["The effect is known.[12]", "We confirm it."],
            id="citation-glued-after-full-stop",
        ),
        pytest.param(
            "The effect is known. [12, 13] We confirm it.",
            ["The effect is known. [12, 13]", "We confirm it."],
            id="citation-after-full-stop",
        ),
        pytest.param(
            "The effect is known. [vaswani2017]",
            ["The effect is known. [vaswani2017]"],
            id="citation-at-paragraph-end",
        ),
        pytest.param(
            "The effect is known. [12] showed it first.",
            ["The effect is known.", "[12] showed it first."],
            id="citation-opening-a-sentence",
        ),
        pytest.param(
            "Is attention enough? We think so! Really.",
            ["Is attention enough?", "We think so!", "Really."],
            id="question-and-exclamation",
        ),
        pytest.param(
            'He wrote "it works." Then he left.',
            ['He wrote "it works."', "Then he left."],
            id="closing-quote",
        ),
        pytest.param(
            "Results (Smith 2020a, b). Others (Doe and Roe 2019).",
            ["Results (Smith 2020a, b).", "Others (Doe and Roe 2019)."],
            id="author-year",
        ),
        pytest.param(
            "The loss is [math]. We minimise it with Adam [kingma2015].",
            ["The loss is [math].", "We minimise it with Adam [kingma2015]."],
            id="placeholders",
        ),
        pytest.param(
            "We use approx. three runs and pick the best one. Fine.",
            ["We use approx. three runs and pick the best one.", "Fine."],
            id="lowercase-after-full-stop-never-ends",
        ),
        pytest.param(
            "First paragraph without an end\n\nSecond paragraph. Third sentence.",
            ["First paragraph without an end", "Second paragraph.", "Third sentence."],
            id="blank-line",
        ),
        pytest.param(
            "Introduction\n  \nTransformers [1] are\neverywhere.",
            ["Introduction", "Transformers [1] are\neverywhere."],
            id="heading-and-wrapped-line",
        ),
    ],
)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert texts(text) == expected


def test_spans_point_into_the_text() -> None:
    text = "  One sentence here.   Another one [3].\n\n  A third.  "
    spans = split_sentences(text)
    assert [span.text for span in spans] == ["One sentence here.", "Another one [3].", "A third."]
    for span in spans:
        assert text[span.start : span.end] == span.text


def test_blank_text_has_no_sentences() -> None:
    assert split_sentences("") == []
    assert split_sentences(" \n\n \t") == []


@given(st.text(alphabet=st.sampled_from(list("ab .?![]()\n\tAZ0123,;eg")), max_size=200))
def test_spans_are_ordered_trimmed_and_cover_no_blank_line(text: str) -> None:
    previous_end = 0
    for span in split_sentences(text):
        assert text[span.start : span.end] == span.text
        assert span.text == span.text.strip()
        assert span.text
        assert span.start >= previous_end
        assert "\n\n" not in span.text.replace(" ", "").replace("\t", "")
        previous_end = span.end


def test_excerpt_keeps_short_sentences() -> None:
    assert excerpt("Short [1].", (6, 9)) == ("Short [1].", (6, 9))


def test_excerpt_cuts_long_sentences_around_the_marker() -> None:
    before = "word " * 300
    after = " more" * 300
    sentence = f"{before}[7]{after}"
    start = len(before)
    cut, (marker_start, marker_end) = excerpt(sentence, (start, start + 3))
    assert len(cut) <= MAX_SENTENCE_CHARS + 4
    assert cut[marker_start:marker_end] == "[7]"
    assert cut.startswith("… ")
    assert cut.endswith(" …")


def test_excerpt_near_the_start_keeps_the_start() -> None:
    sentence = "[1] " + "word " * 400
    cut, marker = excerpt(sentence, (0, 3))
    assert cut[marker[0] : marker[1]] == "[1]"
    assert cut.startswith("[1] word")
    assert cut.endswith(" …")
