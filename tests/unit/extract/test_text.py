from __future__ import annotations

import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from citevet.extract.text import references_from_text, split_text, split_text_entries
from citevet.models import Location

VASWANI = "Vaswani, A., Shazeer, N., and Parmar, N. (2017). Attention is all you need. In NeurIPS."
DEVLIN = "Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT. In NAACL."
HE = "He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep residual learning. In CVPR."


def test_numbered_items() -> None:
    text = "[1] A. Vaswani. Attention is all\nyou need. 2017.\n[2] J. Devlin. BERT. 2019.\n"
    assert split_text(text) == [
        "A. Vaswani. Attention is all you need. 2017.",
        "J. Devlin. BERT. 2019.",
    ]


@pytest.mark.parametrize("markers", [("1.", "2.", "3."), ("(1)", "(2)", "(3)"), ("1)", "2)", "3)")])
def test_numbered_item_styles(markers: tuple[str, str, str]) -> None:
    text = "\n".join(
        f"{marker} {ref}" for marker, ref in zip(markers, (VASWANI, DEVLIN, HE), strict=True)
    )
    assert split_text(text) == [VASWANI, DEVLIN, HE]


def test_numbered_items_with_a_wrapped_line_that_starts_with_a_number() -> None:
    text = (
        f"1. {VASWANI}\n2. {DEVLIN}\n3. C. Brown. A paper in the series volume\n"
        f"2. Springer, 2021.\n4. {HE}"
    )
    assert split_text(text) == [
        VASWANI,
        DEVLIN,
        "C. Brown. A paper in the series volume 2. Springer, 2021.",
        HE,
    ]


def test_pasted_part_of_a_numbered_list() -> None:
    text = f"[12] {VASWANI}\n[13] {DEVLIN}"
    assert split_text(text) == [VASWANI, DEVLIN]


def test_bulleted_items() -> None:
    text = f"• {VASWANI}\n• {DEVLIN}\n  continued on a second line.\n- {HE}"
    assert split_text(text) == [VASWANI, f"{DEVLIN} continued on a second line.", HE]


def test_paragraphs_separated_by_blank_lines() -> None:
    text = (
        "Vaswani, A., Shazeer, N., and Parmar, N.\n(2017). Attention is all you need.\n"
        "\n\n"
        "World Health Organization. Global report on diabetes.\nGeneva.\n"
    )
    assert split_text(text) == [
        "Vaswani, A., Shazeer, N., and Parmar, N. (2017). Attention is all you need.",
        "World Health Organization. Global report on diabetes. Geneva.",
    ]


def test_one_reference_per_line() -> None:
    text = f"{VASWANI}\n{DEVLIN}\n{HE}\n"
    assert split_text(text) == [VASWANI, DEVLIN, HE]


def test_wrapped_list_copied_from_a_pdf() -> None:
    text = (
        "Bahdanau, D., Cho, K., and Bengio, Y. (2015). Neural machine translation by jointly\n"
        "learning to align and translate. In International Conference on Learning\n"
        "Representations.\n"
        "Breiman, L. (2001). Random forests. Machine Learning, 45(1):5-32.\n"
        "Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural\n"
        "Computation, 9(8):1735-1780.\n"
    )
    assert [ref.split(" (")[0] for ref in split_text(text)] == [
        "Bahdanau, D., Cho, K., and Bengio, Y.",
        "Breiman, L.",
        "Hochreiter, S. and Schmidhuber, J.",
    ]


def test_wrapped_astronomy_list_copied_from_a_pdf() -> None:
    text = (
        "Abel T., Bryan G. L., Norman M. L., 2002, Science, 295, 93\n"
        "Ascasibar Y., Yepes G., Muller V., Gottlober S., 2003, MNRAS,\n"
        "346, 731\n"
        "Stadel J. G., 2001, PhD thesis, Univ. Washington\n"
        "Steinmetz M., 1996, MNRAS, 278, 1005\n"
    )
    assert split_text(text) == [
        "Abel T., Bryan G. L., Norman M. L., 2002, Science, 295, 93",
        "Ascasibar Y., Yepes G., Muller V., Gottlober S., 2003, MNRAS, 346, 731",
        "Stadel J. G., 2001, PhD thesis, Univ. Washington",
        "Steinmetz M., 1996, MNRAS, 278, 1005",
    ]


def test_items_numbered_with_bare_numbers() -> None:
    text = (
        "1 K. Kitaura, E. Ikeo and T. Asada, Chem. Phys. Lett., 1999, 313,\n"
        "701-706.\n"
        "2 D. G. Fedorov and K. Kitaura, Phys. Chem. Chem. Phys., 2012, 14, 7562.\n"
        "3 www.opensmiles.org.\n"
    )
    assert split_text(text) == [
        "K. Kitaura, E. Ikeo and T. Asada, Chem. Phys. Lett., 1999, 313, 701-706.",
        "D. G. Fedorov and K. Kitaura, Phys. Chem. Chem. Phys., 2012, 14, 7562.",
        "www.opensmiles.org.",
    ]


def test_hanging_indent() -> None:
    text = (
        "World Health Organization. Global report on\n"
        "\tdiabetes. Geneva, 2016.\n"
        "OpenAI. GPT-4 technical report.\n"
        "\tarXiv:2303.08774, 2023.\n"
    )
    assert split_text(text) == [
        "World Health Organization. Global report on diabetes. Geneva, 2016.",
        "OpenAI. GPT-4 technical report. arXiv:2303.08774, 2023.",
    ]


def test_heading_is_dropped() -> None:
    assert split_text(f"References\n\n[1] {VASWANI}\n[2] {DEVLIN}") == [VASWANI, DEVLIN]


def test_single_reference() -> None:
    assert split_text(f"  {VASWANI}  \n") == [VASWANI]


@pytest.mark.parametrize("text", ["", "   \n\n\t\n", "References\n"])
def test_nothing_to_split(text: str) -> None:
    assert split_text(text) == []


def test_text_is_cleaned() -> None:
    text = (
        "[1] A. Author. E\ufb03cient \ufb01ne-tuning. 2020.\r\n"
        "[2] B. G\u00a8uver. Second.\u00a02021.\r\n"
    )
    assert split_text(text) == [
        "A. Author. Efficient fine-tuning. 2020.",
        "B. Guver. Second. 2021.",
    ]


def test_entries_keep_their_lines() -> None:
    text = f"References\n\n[1] {VASWANI}\ncontinued.\n\n[2] {DEVLIN}\n"
    entries = split_text_entries(text)
    assert [(entry.line, entry.end_line) for entry in entries] == [(3, 4), (6, 6)]


def test_references_from_text() -> None:
    refs, warnings = references_from_text(
        f"1. {VASWANI} arXiv:1706.03762\n2. {DEVLIN} doi:10.18653/v1/N19-1423\n",
        file="/home/someone/refs.txt",
    )
    assert warnings == []
    assert [ref.id for ref in refs] == ["ref-1", "ref-2"]
    assert refs[0].arxiv_id == "1706.03762"
    assert refs[1].doi == "10.18653/v1/n19-1423"
    assert refs[1].location == Location(file="refs.txt", line=2, end_line=2)


def test_references_from_empty_text() -> None:
    assert references_from_text("\n\n") == ([], ["No references found in the text."])
    assert references_from_text("", file="refs.txt") == ([], ["No references found in refs.txt."])


@pytest.mark.parametrize(
    "text",
    [
        "x" * 60_000 + f"\n[1] {VASWANI}\n[2] {DEVLIN}",
        ("w" * 5_000 + " ") * 12,
        ("a" * 999 + "\x02") * 60,
    ],
    ids=["long-line", "long-words", "hyphen-marks"],
)
def test_long_words_are_read_quickly(text: str) -> None:
    started = time.perf_counter()
    split_text(text)
    assert time.perf_counter() - started < 0.5


_PIECES = st.one_of(
    st.sampled_from(
        [
            "[1] ",
            "2. ",
            "(3) ",
            "4) ",
            "• ",
            "- ",
            "\n",
            "\n\n",
            "\t",
            "    ",
            "Smith, J. ",
            "2019. ",
        ]
    ),
    st.text(max_size=12),
)


@settings(max_examples=300, deadline=None)
@given(st.lists(_PIECES, max_size=40).map("".join))
def test_split_text_takes_any_text(text: str) -> None:
    for reference in split_text(text):
        assert reference
        assert reference == reference.strip()
        assert "\n" not in reference
