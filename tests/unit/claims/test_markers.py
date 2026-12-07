from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import pytest
from pdfgen import Document

from citevet.claims.markers import citations_from_pages, citations_from_pdf
from citevet.claims.types import PdfCitations
from citevet.extract.pdf import references_from_pdf
from citevet.extract.sections import find_references
from citevet.extract.split import split_entries, to_references
from citevet.models import Reference
from citevet.pipeline.parse import parse_printed

NUMBERED = [
    "A. Vaswani, N. Shazeer, and N. Parmar. Attention is all you need. In NeurIPS, 2017.",
    "J. Devlin, M. Chang, K. Lee, and K. Toutanova. BERT: Pre-training of deep bidirectional "
    "transformers. In NAACL, 2019.",
    "K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition. In "
    "CVPR, 2016.",
    "D. P. Kingma and J. Ba. Adam: A method for stochastic optimization. In ICLR, 2015.",
    "Y. LeCun, Y. Bengio, and G. Hinton. Deep learning. Nature, 521:436-444, 2015.",
]
AUTHOR_YEAR = [
    "Doe, J. and Roe, R. (2019). A study of tides. Journal of Studies, 3(2):1-10.",
    "Lee, A. (2021). First paper of Lee. In Proceedings of ACL.",
    "Lee, B. (2021). Second paper of another Lee. In Proceedings of EMNLP.",
    "Smith, J. (2020a). Results on graphs. In Proceedings of ICML.",
    "Smith, J. (2020b). More results on graphs. In Proceedings of NeurIPS.",
    "Smith, J. and Jones, K. (2020). A joint paper. In Proceedings of ICLR.",
    "van der Maaten, L. and Hinton, G. (2008). Visualizing data using t-SNE. Journal of "
    "Machine Learning Research, 9:2579-2605.",
    "Vaswani, A., Shazeer, N., Parmar, N., and Uszkoreit, J. (2017). Attention is all you "
    "need. In Advances in Neural Information Processing Systems.",
]
DOE, LEE_A, LEE_B, SMITH_A, SMITH_B, SMITH_JONES, MAATEN, VASWANI = range(8)


def numbered(body: str, entries: Sequence[str] = NUMBERED) -> list[str]:
    listed = "\n".join(f"[{number}] {entry}" for number, entry in enumerate(entries, 1))
    return [body, f"References\n{listed}"]


def author_year(body: str) -> list[str]:
    return [body, "References\n" + "\n".join(AUTHOR_YEAR)]


def references(pages: Sequence[str], *, parsed: bool = True) -> list[Reference]:
    section = find_references(pages)
    assert section is not None
    found = to_references(split_entries(section), file="paper.pdf")
    return parse_printed(found) if parsed else found


def read(pages: Sequence[str], *, parsed: bool = True) -> PdfCitations:
    return citations_from_pages(pages, references(pages, parsed=parsed), file="paper.pdf")


def markers(result: PdfCitations) -> list[tuple[str, list[int]]]:
    return [(citation.marker, citation.ref_indexes) for citation in result.citations]


# --- Numeric markers ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "expected", "unmatched"),
    [
        pytest.param("Transformers [1] work well.", [("[1]", [0])], 0, id="one"),
        pytest.param("Pre-training [2, 3] helps.", [("[2, 3]", [1, 2])], 0, id="list"),
        pytest.param("Many [1–3] agree.", [("[1–3]", [0, 1, 2])], 0, id="range"),
        pytest.param("Many [1-3, 5] agree.", [("[1-3, 5]", [0, 1, 2, 4])], 0, id="range-and-list"),
        pytest.param("Some [2; 4] agree.", [("[2; 4]", [1, 3])], 0, id="semicolons"),
        pytest.param("Repeats [2, 2] count once.", [("[2, 2]", [1])], 0, id="repeats"),
        pytest.param("Values in [0, 1] are intervals.", [], 0, id="interval"),
        pytest.param("Values in [0.5, 1.5] are intervals.", [], 0, id="decimals"),
        pytest.param("Backwards [5-3] is no range.", [], 0, id="backwards"),
        pytest.param("An unknown [9] entry.", [], 1, id="unknown"),
        pytest.param("Mixed [4, 9] entries.", [("[4, 9]", [3])], 1, id="partly-unknown"),
    ],
)
def test_numeric_markers(body: str, expected: list[tuple[str, list[int]]], unmatched: int) -> None:
    result = read(numbered(body))
    assert markers(result) == expected
    assert result.unmatched == unmatched
    assert result.ambiguous == 0


def test_numeric_sentences_locations_and_counts() -> None:
    body = (
        "1 Introduction\nTransformers [1] changed NLP. Pre-training [2, 3] helps, as\n"
        "many found [1-3, 5]. The effect is known.[4] We confirm it."
    )
    result = read(numbered(body))
    assert result.style == "numeric"
    assert result.markers == 8
    assert [(c.sentence, c.location.file, c.location.page) for c in result.citations] == [
        ("Transformers [1] changed NLP.", "paper.pdf", 1),
        ("Pre-training [2, 3] helps, as many found [1-3, 5].", "paper.pdf", 1),
        ("Pre-training [2, 3] helps, as many found [1-3, 5].", "paper.pdf", 1),
        ("The effect is known.[4]", "paper.pdf", 1),
    ]
    first, second, third, _ = result.citations
    assert first.keys == []
    assert second.marker_span is not None
    assert third.marker_span is not None
    assert second.sentence[slice(*second.marker_span)] == "[2, 3]"
    assert third.sentence[slice(*third.marker_span)] == "[1-3, 5]"


def test_numbers_follow_the_printed_labels_not_the_positions() -> None:
    # Entry 3 is missing from the extracted list: [4] is the third entry read.
    listed = [(1, NUMBERED[0]), (2, NUMBERED[1]), (4, NUMBERED[3]), (5, NUMBERED[4])]
    pages = [
        "Adam [4] and a lost entry [3] and the review [5].",
        "References\n" + "\n".join(f"[{number}] {entry}" for number, entry in listed),
    ]
    result = read(pages)
    assert markers(result) == [("[4]", [2]), ("[5]", [3])]
    assert result.unmatched == 1


def test_numbers_fall_back_to_the_order_of_other_references() -> None:
    pages = numbered("Transformers [1] and Adam [4] are common.")
    others = [Reference(id=f"ref-{n}", index=n - 1, raw=f"Entry {n}.") for n in range(1, 6)]
    result = citations_from_pages(pages, others)
    assert markers(result) == [("[1]", [0]), ("[4]", [3])]
    assert result.warnings == [
        "Numbered citations were matched to the references by their order in the list."
    ]


def test_alphabetic_labels() -> None:
    pages = [
        "Attention [Vas17] and BERT [Vas17, Dev19] work; [Foo99, Dev19] is half known, [Abc] "
        "is no label.",
        "References\n[Vas17] " + NUMBERED[0] + "\n[Dev19] " + NUMBERED[1],
    ]
    result = read(pages)
    assert markers(result) == [
        ("[Vas17]", [0]),
        ("[Vas17, Dev19]", [0, 1]),
        ("[Foo99, Dev19]", [1]),
    ]
    assert (result.style, result.markers, result.unmatched) == ("numeric", 5, 1)


# --- Author-year markers --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            "Attention (Vaswani et al., 2017) works.",
            [("(Vaswani et al., 2017)", [VASWANI])],
            id="parenthetical",
        ),
        pytest.param(
            "Vaswani et al. (2017) showed it.",
            [("Vaswani et al. (2017)", [VASWANI])],
            id="narrative",
        ),
        pytest.param(
            "It holds (Smith 2020a; Doe and Roe 2019).",
            [("(Smith 2020a; Doe and Roe 2019)", [SMITH_A, DOE])],
            id="several",
        ),
        pytest.param(
            "Smith (2020a, b) disagrees.", [("Smith (2020a, b)", [SMITH_A, SMITH_B])], id="letters"
        ),
        pytest.param(
            "It holds (e.g., Smith 2020b, p. 3).",
            [("(e.g., Smith 2020b, p. 3)", [SMITH_B])],
            id="notes",
        ),
        pytest.param(
            "It holds (Smith & Jones, 2020).",
            [("(Smith & Jones, 2020)", [SMITH_JONES])],
            id="ampersand",
        ),
        pytest.param(
            "Smith and Jones (2020) agree.",
            [("Smith and Jones (2020)", [SMITH_JONES])],
            id="second-author-decides",
        ),
        pytest.param(
            "It is plotted (van der Maaten and Hinton, 2008).",
            [("(van der Maaten and Hinton, 2008)", [MAATEN])],
            id="particles",
        ),
        pytest.param(
            "Attention [Vaswani et al. 2017] works.",
            [("[Vaswani et al. 2017]", [VASWANI])],
            id="brackets",
        ),
    ],
)
def test_author_year_markers(body: str, expected: list[tuple[str, list[int]]]) -> None:
    result = read(author_year(body))
    assert markers(result) == expected
    assert (result.ambiguous, result.unmatched) == (0, 0)
    assert result.style == "author_year"


@pytest.mark.parametrize(
    ("body", "ambiguous", "unmatched"),
    [
        pytest.param("Two of them (Lee 2021) exist.", 1, 0, id="two-authors-share-name-and-year"),
        pytest.param("A missing entry (Unknown et al., 2018).", 0, 1, id="unknown-author"),
        pytest.param("A wrong year (Vaswani et al., 2016).", 0, 1, id="wrong-year"),
        pytest.param("A third paper (Smith 2020c).", 0, 1, id="letter-past-the-entries"),
        pytest.param("Table (2019) and BERT (2019) are no citations.", 0, 0, id="not-names"),
    ],
)
def test_dropped_author_year_markers(body: str, ambiguous: int, unmatched: int) -> None:
    result = read(author_year(body))
    assert result.citations == []
    assert (result.ambiguous, result.unmatched) == (ambiguous, unmatched)


@pytest.mark.parametrize("parts", [25, 40, 4000])
def test_long_hyphenated_words_are_read_in_linear_time(parts: int) -> None:
    # Each part of a word such as "Ab-Ab-Ab" once matched in two ways, which took time
    # exponential in the number of parts (25 parts took about 20 seconds).
    word = "-".join(["Ab"] * parts)
    started = time.perf_counter()
    result = read(author_year(f"The {word} method (Vaswani et al., 2017) works."))
    assert time.perf_counter() - started < 2
    assert markers(result) == [("(Vaswani et al., 2017)", [VASWANI])]


def test_a_long_list_of_capitalised_words_is_read_in_linear_time() -> None:
    # The names before "and" were once unbounded, and the search went through the rest of the
    # list again from every name in it: 64 KB of "Aa-Bb-Cc-Dd-Ee, " took about 40 seconds.
    body = "Aa-Bb-Cc-Dd-Ee, " * 4000
    started = time.perf_counter()
    result = read(author_year(f"{body}and the method (Vaswani et al., 2017) works."))
    assert time.perf_counter() - started < 5
    assert markers(result) == [("(Vaswani et al., 2017)", [VASWANI])]


def test_names_with_a_one_letter_part_before_an_apostrophe_are_read() -> None:
    entries = [
        "O'Neil, C. (2016). Weapons of math destruction. Crown.",
        "D'Amico, R. and Lee, K. (2019). A field guide. Journal of Fields, 2:3-4.",
    ]
    pages = [
        "As O'Neil (2016) argues, and as shown before (D'Amico and Lee, 2019), it holds.",
        "References\n" + "\n".join(entries),
    ]
    assert markers(read(pages)) == [
        ("O'Neil (2016)", [0]),
        ("(D'Amico and Lee, 2019)", [1]),
    ]


def test_names_of_several_parts_are_still_read() -> None:
    entries = [
        "Lloyd-Webber, A. and Rice, T. (2015). A musical study. Journal of Sound, 1:1-2.",
        "Bueno-de-Mesquita, B. (2009). The predictioneer's game. Random House.",
    ]
    pages = [
        "Songs (Lloyd-Webber and Rice, 2015) and Bueno-de-Mesquita (2009) agree.",
        "References\n" + "\n".join(entries),
    ]
    assert markers(read(pages)) == [
        ("(Lloyd-Webber and Rice, 2015)", [0]),
        ("Bueno-de-Mesquita (2009)", [1]),
    ]


def test_author_year_works_without_parsed_references() -> None:
    body = "Attention (Vaswani et al., 2017) and Smith (2020b) and (Doe and Roe 2019)."
    expected = [
        ("(Vaswani et al., 2017)", [VASWANI]),
        ("Smith (2020b)", [SMITH_B]),
        ("(Doe and Roe 2019)", [DOE]),
    ]
    assert markers(read(author_year(body), parsed=False)) == expected
    assert markers(read(author_year(body), parsed=True)) == expected


def test_first_author_is_read_from_the_printed_entry_when_unparsed() -> None:
    pages = [
        "Planets form (Delrez et al. 2022) and evolve (Kaltenegger et al. 2022).",
        "References\nDelrez L. et al., 2022, A&A, 667, A59\n"
        "Kaltenegger L., Payne R., Lin Z., Kasting J., Delrez L., 2022, ApJL, 943, L1",
    ]
    others = [
        Reference(id="ref-1", index=0, raw="Delrez L. et al., 2022, A&A, 667, A59"),
        Reference(
            id="ref-2",
            index=1,
            raw="Kaltenegger L., Payne R., Lin Z., Kasting J., Delrez L., 2022, ApJL, 943, L1",
        ),
    ]
    result = citations_from_pages(pages, others)
    assert markers(result) == [("(Delrez et al. 2022)", [0]), ("(Kaltenegger et al. 2022)", [1])]


# --- Where the body is ----------------------------------------------------------------------------


def test_lines_join_into_sentences_and_headings_stand_apart() -> None:
    body = (
        "2 Related Work\nWe build on\nA Large Language Model trained on web text [1]. Trans-\n"
        "formers [2] are common.\nA Proofs\nThe bound holds [3]."
    )
    result = read(numbered(body))
    assert [c.sentence for c in result.citations] == [
        "We build on A Large Language Model trained on web text [1].",
        "Transformers [2] are common.",
        "The bound holds [3].",
    ]


def test_text_after_the_reference_list_is_body_text() -> None:
    pages = numbered("Transformers [1] work.")
    pages.append("Appendix A Proofs\nAs shown in [2], the bound holds.")
    result = read(pages)
    assert [(c.marker, c.ref_indexes, c.location.page) for c in result.citations] == [
        ("[1]", [0], 1),
        ("[2]", [1], 3),
    ]


def test_a_supplement_cites_its_own_list() -> None:
    pages = [
        "Transformers [1] and residual nets [2] are used.",
        "References\n[1] " + NUMBERED[0] + "\n[2] " + NUMBERED[2],
        "Supplementary Material\nThe optimiser [1] and the review [2] are cited here.",
        "References\n[1] " + NUMBERED[3] + "\n[2] " + NUMBERED[4],
    ]
    result = read(pages)
    assert [(c.marker, c.ref_indexes, c.location.page) for c in result.citations] == [
        ("[1]", [0], 1),
        ("[2]", [1], 1),
        ("[1]", [2], 3),
        ("[2]", [3], 3),
    ]


def test_no_references_give_no_citations() -> None:
    assert citations_from_pages(numbered("Transformers [1] work."), []) == PdfCitations()


# --- PDF files ------------------------------------------------------------------------------------


def numeric_paper(path: Path) -> Path:
    doc = Document(columns=2, header="Preprint. Under review.", footer="{page}")
    doc.heading("1 Introduction")
    doc.paragraph(
        "Transformers [1] changed natural language processing. Pre-training on large corpora "
        "[2, 3] helps, as many authors found [1-3, 5]."
    )
    filler = "Background material on unrelated matters fills this paragraph so text flows. "
    for _ in range(14):
        doc.paragraph(filler * 4)
    doc.paragraph("Adaptive optimisers [4] speed up training considerably in practice.")
    doc.page_break()
    doc.heading("References")
    for number, entry in enumerate(NUMBERED, 1):
        doc.paragraph(f"[{number}] {entry}", hanging=12)
    return doc.write(path)


def test_numeric_pdf(tmp_path: Path) -> None:
    path = numeric_paper(tmp_path / "paper.pdf")
    found, _ = references_from_pdf(path)
    assert len(found) == 5
    result = citations_from_pdf(path, found)
    assert [(c.marker, c.ref_indexes) for c in result.citations] == [
        ("[1]", [0]),
        ("[2, 3]", [1, 2]),
        ("[1-3, 5]", [0, 1, 2, 4]),
        ("[4]", [3]),
    ]
    assert result.citations[-1].location.page == 2
    assert result.citations[0].location.file == "paper.pdf"
    assert result.citations[-1].sentence == (
        "Adaptive optimisers [4] speed up training considerably in practice."
    )
    assert not any("Preprint" in c.sentence for c in result.citations)


def test_author_year_pdf(tmp_path: Path) -> None:
    doc = Document(footer="{page}")
    doc.heading("Introduction")
    doc.paragraph(
        "Attention models (Vaswani et al., 2017) dominate. Smith and Jones (2020) agree, while "
        "the plots follow (van der Maaten and Hinton, 2008; Doe and Roe 2019)."
    )
    doc.page_break()
    doc.heading("References")
    for entry in AUTHOR_YEAR:
        doc.paragraph(entry, hanging=12)
    path = doc.write(tmp_path / "paper.pdf")
    found, _ = references_from_pdf(path)
    expected = [
        ("(Vaswani et al., 2017)", [VASWANI]),
        ("Smith and Jones (2020)", [SMITH_JONES]),
        ("(van der Maaten and Hinton, 2008; Doe and Roe 2019)", [MAATEN, DOE]),
    ]
    for given in (found, parse_printed(found)):
        result = citations_from_pdf(path, given)
        assert [(c.marker, c.ref_indexes) for c in result.citations] == expected
        assert result.style == "author_year"
