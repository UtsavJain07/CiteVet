from __future__ import annotations

import re
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from citevet.extract import sections
from citevet.extract.sections import (
    Line,
    Marker,
    ReferenceSection,
    ends_entry,
    entry_complete,
    find_references,
    is_heading,
    marker_kind,
    parse_marker,
    starts_author_entry,
    starts_with_authors_and_year,
    starts_with_repeated_authors,
)

BODY = [
    "1 Introduction",
    "Reference lists come in many styles, and a checker has to read all of them.",
    "We describe how the list is found and split into entries.",
]
NUMBERED = [
    "[1] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez,",
    "L. Kaiser, and I. Polosukhin. Attention is all you need. In NeurIPS, 2017.",
    "[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova. BERT: Pre-training of deep",
    "bidirectional transformers for language understanding. In NAACL, 2019.",
    "[3] K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition.",
    "In CVPR, pages 770-778, 2016.",
]
AUTHOR_YEAR = [
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1):5-32.",
    "Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural",
    "Computation, 9(8):1735-1780.",
    "Wager, S. and Athey, S. (2018). Estimation and inference of heterogeneous treatment",
    "effects using random forests. Journal of the American Statistical Association,",
    "113(523):1228-1242.",
]


def page(*lines: str) -> str:
    return "\n".join(lines)


def texts(section: ReferenceSection | None) -> list[str]:
    assert section is not None
    return [line.text for line in section.lines]


# --- Headings -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "References",
        "REFERENCES",
        "7 References",
        "7. References",
        "VII. REFERENCES",
        "References:",
        "R E F E R E N C E S",
        "Bibliography",
        "Literature Cited",
        "Works Cited",
        "Reference List",
        "References and Notes",
        "Références",
        "Literatur",
        "Bibliografía",
        "Referências",
        "Riferimenti",
        "Literatuur",
    ],
)
def test_reference_headings(text: str) -> None:
    assert is_heading(text)


@pytest.mark.parametrize(
    "text",
    [
        "Related Work",
        "References to prior work are listed below.",
        "Referenced",
        "Supplementary References",
        "",
    ],
)
def test_lines_that_are_not_reference_headings(text: str) -> None:
    assert not is_heading(text)


# --- Line tests -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[12] A. Smith. Title.", Marker("bracket", "12", "A. Smith. Title.")),
        ("12. A. Smith. Title.", Marker("dot", "12", "A. Smith. Title.")),
        ("(12) Smith, A. Title.", Marker("paren", "12", "Smith, A. Title.")),
        ("12) Smith, A. Title.", Marker("close", "12", "Smith, A. Title.")),
        ("[VSP+17] Ashish Vaswani.", Marker("label", "VSP+17", "Ashish Vaswani.")),
        ("[1]", Marker("bracket", "1", "")),
        ("12 K. Kitaura, E. Ikeo.", Marker("bare", "12", "K. Kitaura, E. Ikeo.")),
        ("41 www.opensmiles.org.", Marker("bare", "41", "www.opensmiles.org.")),
        ("(2019). Title of a paper.", None),
        ("2019. Attention is all you need.", None),
        ("2019 Attention is all you need.", None),
        ("1 3 2,000.0 500 8800", None),
        ("Smith, A. [12] Title.", None),
    ],
)
def test_parse_marker(text: str, expected: Marker | None) -> None:
    assert parse_marker(text) == expected


RSC = [
    "1 K. Kitaura, E. Ikeo, T. Asada, T. Nakano and M. Uebayasi, Chem. Phys. Lett., 1999, 313,",
    "701-706.",
    "2 D. G. Fedorov, T. Nagata and K. Kitaura, Phys. Chem. Chem. Phys., 2012, 14, 7562.",
    "3 M. Elstner, Theor. Chem. Acc., 2006, 116, 316-325.",
    "4 G. Landrum, www.rdkit.org.",
]


def test_bare_numbers_count_as_markers_only_when_a_list_opens_one_two_three() -> None:
    assert marker_kind([Line(text) for text in RSC]) == "bare"
    # Section headings run 1, 2, 3 as well, but only a list's first line may hold the 1.
    headings = ["Our method is new.", "1 Introduction", "2 Method", "3 Results"]
    assert marker_kind([Line(text) for text in headings]) is None
    assert marker_kind([Line(text) for text in [RSC[0], RSC[1], RSC[3]]]) is None


@pytest.mark.parametrize(
    "text",
    [
        "Attention is all you need. In NeurIPS, 2017.",
        "Neural Computation, 9(8):1735-1780.",
        "In CVPR, pages 770-778",
        "arXiv preprint arXiv:1810.04805",
        "https://doi.org/10.1145/3292500.3330701",
        "Long short-term memory (1997).",
        "Random forests. Machine Learning.",
        # Astronomy and physics styles end an entry with the volume and page, no full stop.
        "Bate M. R., Burkert A., 1997, MNRAS, 288, 1060",
        "Abel T., Bryan G. L., Norman M. L., 2002, Science, 295, 93",
        "Cen R., Ostriker J. P., 1992, ApJL, 399, L113",
        "Planck Collaboration et al., 2020, A&A, 641, A6",
        "J. Chem. Phys., 2006, 125, 84109",
        "346, 731",
        "797",
        "in ASSL Vol. 240: Numerical Astrophysics, 19",
        "Kluwer, Dordrecht, p. 101",
        "ed. P. Shopbell (San Francisco: ASP), 29",
        "Gao L., White S. D. M., 2005, MNRAS, submitted",
        "Springel V., 2005, Nature, in press",
        "Quinn T., Katz N., 1997, preprint (astro-ph/9710043)",
        "A&A 641 (2020) A6 [1807.06209]",
        "Astrophysics Source Code Library, record ascl:1303.002",
    ],
)
def test_lines_that_can_end_an_entry(text: str) -> None:
    assert ends_entry(text)


@pytest.mark.parametrize(
    "text",
    [
        "Ashish Vaswani, Noam Shazeer, Niki Parmar, Aidan N.",
        "Smith, J., Doe, K., Brown, A., et al.",
        "In Proc.",
        "Deep residual learning for image",
        "Advances in Neural Information Processing Systems,",
        "Ascasibar Y., Yepes G., Muller V., Gottlober S., 2003, MNRAS,",
        "IEEE Trans. Wireless Commun., vol. 9, no. 11",
        "",
    ],
)
def test_lines_that_cannot_end_an_entry(text: str) -> None:
    assert not ends_entry(text)


@pytest.mark.parametrize(
    "text",
    [
        "Breiman, L. (2001). Random forests.",
        "van der Maaten, L. and Hinton, G. (2008). Visualizing data using t-SNE.",
        "Le Cun, Y., Bengio, Y., and Hinton, G. (2015). Deep learning.",
        "Morgan, J. (2020). A surname that is also a publisher.",
        "J. Smith, K. Doe, and A. Brown. Title. 2019.",
        "A. N. Gomez and L. Kaiser. One model to learn them all. 2017.",
        "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones,",
        "Susan Athey and Guido Imbens. 2016. Recursive partitioning.",
        "Francois Chollet. 2017. Xception.",
        "OpenAI. 2023. GPT-4 technical report.",
        "Leo Breiman. Random forests. Machine learning, 45(1):5-32, 2001.",
        "LeCun Y, Bengio Y, Hinton G. Deep learning. Nature. 2015;521:436-44.",
        "Smith J.A., Doe K. Title. 2019.",
        "Smith et al. (2019). A paper with many authors.",
        "Łukasiewicz, J. (1920). O logice trójwartościowej.",
        "O'Brien, P. and D'Amour, A. (2020). Underspecification.",
        "Ann Lee and Ed Brown. 2019. Two given names that are also abbreviations.",
        # Surname and initials with the year after the authors, as astronomy styles print them,
        # even when the surname is also a publisher's name.
        "Bate M. R., Burkert A., 1997, MNRAS, 288, 1060",
        "Press W. H., Teukolsky S. A., Vetterling W. T., 1992, Numerical Recipes",
        "Le Fevre O., 2005, A&A, 439, 845",
        "Smith J. et al., 2020, MNRAS, 491, 1",
        "van den Bosch F. C., Abel T., Hernquist L., 2003, MNRAS, 346,",
        # An initial without its full stop, or the given name An, before the family name.
        "A Emin Orhan, Vaibhav V Gupta, and Brenden M Lake. Self-supervised learning.",
        "A Emin Orhan and Brenden M Lake. 2024. Learning high-level visual representations.",
        "A Vaswani, N Shazeer, N Parmar. Attention is all you need.",
        "A. Emin Orhan, Vaibhav V Gupta, and Brenden M Lake.",
        "An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, and Bowen Yu. 2024. Qwen2.",
        # The dash that repeats the authors of the entry above.
        "———. 1999. The same author's second book. Chicago: University of Chicago Press.",
        "——, and J. Doe. 2001. With a coauthor.",
        "— (2019a). A dash in an APA list.",
        "---. 2001. Typed with hyphens.",
        "– (2015). One en dash before the year.",
    ],
)
def test_lines_that_open_an_author_list(text: str) -> None:
    assert starts_author_entry(text)


@pytest.mark.parametrize(
    "text",
    [
        "Machine Learning, 45(1):5-32.",
        "Neural Computation, 9(8):1735-1780.",
        "In Advances in Neural Information Processing Systems, pages 5998-6008, 2017.",
        "Journal of the American Statistical Association, 113(523):1228-1242.",
        "J. Mach. Learn. Res., 15:1929-1958, 2014.",
        "J. Phys. A: Math. Gen., 12, 2019.",
        "Springer, Berlin, 2009.",
        "New York, NY: Wiley.",
        "pre-training of deep bidirectional transformers. In NAACL, 2019.",
        "Attention Is All You Need. In NeurIPS.",
        "Proceedings of the 2019 Conference, 4171-4186.",
        "Icarus, 152, 31",
        "MNRAS, 491, 3165",
        "A&A, 641, A6",
        "Physical Review A, 12, 345",
        "Mon. Not. R. Astron. Soc., 288, 245",
        "Springer-Verlag, New York.",
        "Morgan-Kaufmann, San Francisco, 1993.",
        "A Simple Framework for Contrastive Learning of Visual",
        "A Survey of Large Language Models.",
        "An Introduction to Statistical Learning, with Applications in R.",
        "–1925.",
        "— a subtitle after a dash.",
        "",
    ],
)
def test_lines_that_do_not_open_an_author_list(text: str) -> None:
    assert not starts_author_entry(text)


@pytest.mark.parametrize(
    ("text", "dash"),
    [
        ("———. 1999. Title.", True),
        ("  ⸻. 1999. Title.", True),
        ("— 2019, ApJ, 1, 2", True),
        ("--, ed. 2001. Title.", True),
        ("- 2019. Title.", False),
        ("—the dash of a wrapped title", False),
        ("Smith, J. — a dash later on.", False),
    ],
)
def test_repeated_author_dash(text: str, dash: bool) -> None:
    assert starts_with_repeated_authors(text) is dash


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Bode P., Ostriker J. P., Xu G., 2000, ApJS, 128, 561", True),
        ("Stadel J. G., 2001, Ph.D. Thesis, University of Washington", True),
        ("Frenk C. S., White S. D. M., Bode P., et al., 1999, ApJ, 525, 554", True),
        ("van den Bosch F. C., Abel T., Hernquist L., 2003, MNRAS, 346,", True),
        ("Smith, J., & Doe, K. 2019, ApJ, 875, 1", True),
        ("Wager, S. and Athey, S. (2018). Estimation and inference.", True),
        # A name broken after the surname, an author list that wraps, and full given names.
        ("M. L., 2003, submitted, astro-ph/0312651", False),
        ("Tornatore L., Borgani S., Springel V., Matteucci F., Menci N.,", False),
        ("Ashish Vaswani and Noam Shazeer. 2017. Attention is all you need.", False),
        ("Conference on Machine Learning 2020. Pages 1-10.", False),
        ("Planck Collaboration et al., 2020, A&A, 641, A6", False),
    ],
)
def test_authors_followed_by_the_year(text: str, expected: bool) -> None:
    assert starts_with_authors_and_year(text) is expected


@pytest.mark.parametrize(
    ("text", "complete"),
    [
        ("Breiman, L. (2001). Random forests. Machine Learning, 45(1):5-32.", True),
        ("Leo Breiman. Random forests. Machine learning, 2001.", True),
        ("Ashish Vaswani and Noam Shazeer. 2017. Attention is all you need.", True),
        ("Some Software. https://example.org/tool", True),
        # The authors and year, before the title: a title line must not open a new entry.
        ("Ashish Vaswani, Noam Shazeer, and Illia Polosukhin. 2017.", False),
        ("Smith, J., & Doe, K. (2019).", False),
        ("J. Devlin, M.-W. Chang, and K. Lee Jr. 2019.", False),
        ("Ian Goodfellow, Yoshua Bengio, and Aaron Courville.", False),
    ],
)
def test_entry_complete(text: str, complete: bool) -> None:
    assert entry_complete(text) is complete


# --- Finding the list -----------------------------------------------------------------------------


def test_numbered_list_after_heading() -> None:
    section = find_references([page(*BODY, "References", *NUMBERED)])
    assert section is not None
    assert section.style == "numbered"
    assert section.first_page == 1
    assert texts(section) == NUMBERED


def test_author_year_list_after_numbered_heading() -> None:
    section = find_references([page(*BODY), page("6 REFERENCES", *AUTHOR_YEAR)])
    assert section is not None
    assert section.style == "author_year"
    assert section.first_page == 2
    assert texts(section) == AUTHOR_YEAR


def test_list_starting_on_the_page_after_its_heading() -> None:
    section = find_references([page(*BODY, "References"), page(*NUMBERED)])
    assert section is not None
    assert section.first_page == 2
    assert [line.page for line in section.lines] == [2] * len(NUMBERED)


def test_running_heads_feet_and_page_numbers_are_left_out() -> None:
    head = "Journal of Testing 12 (2024) 101-120"
    pages = [
        page(head, *BODY, "17"),
        page(head, "References", *NUMBERED[:4], "18"),
        page(head, *NUMBERED[4:], "- 19 -"),
    ]
    section = find_references(pages)
    assert texts(section) == NUMBERED
    assert section is not None
    assert [line.page for line in section.lines] == [2, 2, 2, 2, 3, 3]


def test_arxiv_stamp_is_left_out() -> None:
    stamp = "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023"
    section = find_references([page(*BODY, "References", *NUMBERED[:2], stamp, *NUMBERED[2:])])
    assert texts(section) == NUMBERED


def test_heading_in_a_table_of_contents_starts_no_list() -> None:
    pages = [
        page("Contents", "References", "1 Introduction"),
        page(*BODY),
        page("References", *NUMBERED),
    ]
    section = find_references(pages)
    assert section is not None
    assert section.first_page == 3
    assert texts(section) == NUMBERED


def test_heading_repeated_as_running_head_starts_at_its_first_page() -> None:
    body = [page(*BODY) for _ in range(4)]
    pages = [
        *body,
        page("References", *AUTHOR_YEAR[:3]),
        page("References", *AUTHOR_YEAR[3:]),
        page("References", "Zhang, Y. (2020). A last entry. Journal of Tests, 1(1):1-2."),
    ]
    section = find_references(pages)
    assert section is not None
    assert section.first_page == 5
    assert section.parts == ()
    assert texts(section) == [
        *AUTHOR_YEAR,
        "Zhang, Y. (2020). A last entry. Journal of Tests, 1(1):1-2.",
    ]


def test_heading_repeated_at_the_top_of_one_more_page_is_a_running_head() -> None:
    pages = [
        *[page(*BODY) for _ in range(4)],
        page(*BODY, "References", *NUMBERED[:4]),
        page("References", *NUMBERED[4:]),
    ]
    section = find_references(pages)
    assert section is not None
    assert section.parts == ()
    assert texts(section) == NUMBERED


MORE_AUTHOR_YEAR = [
    "Zhang, Y. (2020). A last entry. Journal of Tests, 1(1):1-2.",
    "Zhou, Q. and Li, M. (2021). Another entry of the list.",
    "Journal of Further Tests, 2(3):10-20.",
    "Zhu, R. (2022). The entry after it. Journal of Tests, 3(1):5-9.",
]


def test_running_heads_with_page_numbers_on_every_other_page() -> None:
    # Twoside layouts print the section name with the page number at the outer edge: the even
    # page's head has the number first and the odd page's last.
    pages = [
        page(*BODY, "17"),
        page("18 INTRODUCTION", *BODY, "References", *AUTHOR_YEAR[:2]),
        page("REFERENCES 19", *AUTHOR_YEAR[2:4]),
        page("20 REFERENCES", *AUTHOR_YEAR[4:], MORE_AUTHOR_YEAR[0]),
        page("REFERENCES 21", *MORE_AUTHOR_YEAR[1:3]),
        page("22 REFERENCES", MORE_AUTHOR_YEAR[3]),
    ]
    section = find_references(pages)
    assert section is not None
    assert section.parts == ()
    assert section.first_page == 2
    assert texts(section) == [*AUTHOR_YEAR, *MORE_AUTHOR_YEAR]


def test_running_head_with_the_page_number_after_it_is_left_out_on_its_own() -> None:
    pages = [page(*BODY, "References", *AUTHOR_YEAR[:3]), page("References 2", *AUTHOR_YEAR[3:])]
    assert texts(find_references(pages)) == AUTHOR_YEAR


def test_numbered_heading_without_a_heading_before_it_opens_the_list() -> None:
    # "7 References" at the top of page 7 reads like a running head, but no list came before.
    pages = [
        *[page(*BODY) for _ in range(6)],
        page("7 References", *AUTHOR_YEAR[:3]),
        page("8 REFERENCES", *AUTHOR_YEAR[3:]),
    ]
    section = find_references(pages)
    assert section is not None
    assert section.first_page == 7
    assert texts(section) == AUTHOR_YEAR


def test_footnote_at_the_foot_of_a_page_is_left_out() -> None:
    footnote = ["‡ The code can be downloaded from", "https://example.org/code"]
    pages = [page(*BODY, "References", *AUTHOR_YEAR[:3], *footnote), page(*AUTHOR_YEAR[3:])]
    assert texts(find_references(pages)) == AUTHOR_YEAR


def test_list_numbered_with_bare_numbers() -> None:
    section = find_references([page(*BODY, "7 Bibliography", *RSC), page("Appendix", *BODY)])
    assert section is not None
    assert section.style == "numbered"
    assert texts(section) == RSC


def test_table_of_contents_with_numbered_sections_starts_no_list() -> None:
    contents = page(
        "Contents", "References", "1 Introduction 1", "2 Data from 2019 4", "3 Results 9"
    )
    section = find_references([contents, page(*BODY), page("References", *AUTHOR_YEAR)])
    assert section is not None
    assert section.parts == ()
    assert texts(section) == AUTHOR_YEAR


def test_section_headings_numbered_like_a_list_are_not_taken_for_one() -> None:
    pages = [page("1 Introduction", *BODY[1:]), page("2 Method", *BODY[1:]), page("3 Results")]
    assert find_references(pages) is None


def test_heading_sharing_a_line_with_the_first_entry() -> None:
    section = find_references([page(*BODY, "References [1] A. Smith. A title. In ICML, 2019.")])
    assert texts(section) == ["[1] A. Smith. A title. In ICML, 2019."]


def test_list_without_heading_is_found_by_its_numbers() -> None:
    body = [
        "Our contributions are:",
        "1. A way to find the list.",
        "2. A way to split it.",
        "3. Tests.",
        "The rest of this paper is organised as follows.",
    ]
    entries = [
        f"{n}. A. Author{n}. Title number {n}. In Conference, 20{n:02d}." for n in range(1, 8)
    ]
    section = find_references([page(*BODY, *body), page(*entries)])
    assert section is not None
    assert section.style == "numbered"
    assert texts(section) == entries


def test_bracketed_list_without_heading() -> None:
    section = find_references([page(*BODY), page(*NUMBERED)])
    assert texts(section) == NUMBERED


def test_no_reference_list() -> None:
    assert find_references([page(*BODY), page("2 Method", "We read the text.")]) is None
    assert find_references([]) is None
    assert find_references([page(*BODY, "References")]) is None


# --- Where the list ends --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "heading",
    [
        "Appendix",
        "A Appendix",
        "Appendix A: Proofs",
        "APPENDIX",
        "8 Supplementary Material",
        "Supporting Information",
        "A Proof of Theorem 1",
        "B.2 Training details",
        "Acknowledgments",
        "Author Contributions",
        "This preprint was prepared with the AAS LaTeX macros v5.2.",
        "This paper has been typeset from a TeX/LaTeX file prepared by the author.",
    ],
)
def test_list_ends_at_a_closing_heading(heading: str) -> None:
    section = find_references([page(*BODY, "References", *NUMBERED, heading, "More text.")])
    assert texts(section) == NUMBERED
    assert section is not None
    assert section.cut_short == ()


def test_weak_closing_word_inside_an_entry_does_not_end_the_list() -> None:
    entries = [
        "[1] A. Smith. On tables of numbers. In Proc. of the Workshop on",
        "Tables",
        "and Figures, 2019.",
        "[2] B. Jones. Second entry. 2020.",
    ]
    section = find_references([page(*BODY, "References", *entries)])
    assert texts(section) == entries


def test_numbered_list_ends_when_numbering_restarts() -> None:
    restart = ["[1] Z. Other. A reference of the supplement. 2020."]
    pages = [page(*BODY, "References", *NUMBERED, "[4] D. Four. Fourth. 2021."), page(*restart)]
    section = find_references(pages)
    assert texts(section) == [*NUMBERED, "[4] D. Four. Fourth. 2021."]


def test_numbered_list_goes_on_over_a_page_break() -> None:
    section = find_references([page(*BODY, "References", *NUMBERED[:4]), page(*NUMBERED[4:])])
    assert texts(section) == NUMBERED


def test_numbered_list_ends_at_a_page_that_does_not_continue_it() -> None:
    figure_page = page("Figure 5: Accuracy against training steps.", "0.2 0.4 0.6", "steps")
    section = find_references([page(*BODY, "References", *NUMBERED), figure_page])
    assert texts(section) == NUMBERED


def test_author_year_list_goes_on_over_a_page_break() -> None:
    section = find_references([page(*BODY, "References", *AUTHOR_YEAR[:3]), page(*AUTHOR_YEAR[3:])])
    assert texts(section) == AUTHOR_YEAR


def test_author_year_list_ends_at_a_page_of_table_values() -> None:
    table = page("n d s MSE Coverage Variance", "100 2 2 0.12 0.95 0.01", "200 2 2 0.08 0.94 0.01")
    section = find_references([page(*BODY, "References", *AUTHOR_YEAR), table])
    assert texts(section) == AUTHOR_YEAR


def test_entry_running_over_a_page_break_is_kept() -> None:
    pages = [
        page(*BODY, "References", *AUTHOR_YEAR[:4]),
        page("effects using random forests. Journal of the American Statistical Association,"),
    ]
    section = find_references(pages)
    assert texts(section) == [*AUTHOR_YEAR[:4], pages[1]]


def test_section_lines_carry_their_pages() -> None:
    section = find_references([page(*BODY, "References", *NUMBERED[:2]), page(*NUMBERED[2:])])
    assert section is not None
    assert section.lines[0] == Line(NUMBERED[0], 1)
    assert section.lines[-1] == Line(NUMBERED[-1], 2)


def test_title_wrapped_onto_a_line_like_a_lettered_heading_does_not_end_the_list() -> None:
    entries = [
        "[1] Ashish Vaswani, Noam Shazeer, Niki Parmar, and Illia",
        "Polosukhin. 2017. Attention is All you Need. In Advances",
        "in Neural Information Processing Systems. 5998–6008.",
        "[2] Ting Chen, Simon Kornblith, Mohammad Norouzi, and",
        "Geoffrey Hinton. 2020.",
        "A Simple Framework for Contrastive Learning of Visual",
        "Representations. In International Conference on Machine",
        "Learning. 1597–1607.",
        "[3] Scott M. Lundberg and Su-In Lee. 2017. A Unified",
        "Approach to Interpreting Model Predictions. In NeurIPS.",
    ]
    section = find_references([page(*BODY, "References", *entries)])
    assert texts(section) == entries
    assert section is not None
    assert section.cut_short == ()


def test_title_wrapped_onto_a_line_like_a_lettered_heading_in_an_author_year_list() -> None:
    entries = [
        "Chen, T., Kornblith, S., Norouzi, M., and Hinton, G. (2020).",
        "A Simple Framework for Contrastive Learning of Visual",
        "Representations. In ICML, pages 1597-1607.",
        "Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training",
        "of deep bidirectional transformers. In NAACL, pages 4171-4186.",
    ]
    section = find_references([page(*BODY, "References", *entries)])
    assert texts(section) == entries


def test_lettered_appendix_heading_ends_an_author_year_list() -> None:
    appendix = [
        "A Proof of Theorem 1",
        "We prove the theorem by induction on the number of steps.",
        "The base case holds trivially.",
    ]
    section = find_references([page(*BODY, "References", *AUTHOR_YEAR, *appendix)])
    assert texts(section) == AUTHOR_YEAR
    assert section is not None
    assert section.cut_short == ()


@pytest.mark.parametrize(
    "after",
    [
        ["[4] D. Four. A fourth paper. In ICML, 2021."],
        ["Figure 3: Results.", *[f"{n} {n * 2} {n * 3}" for n in range(12)], "[5] E. Five. 2022."],
    ],
    ids=["right-after", "after-a-figure"],
)
def test_entries_left_after_the_end_of_a_list_are_noted(after: list[str]) -> None:
    section = find_references([page(*BODY, "References", *NUMBERED, "Appendix", *after)])
    assert texts(section) == NUMBERED
    assert section is not None
    assert section.cut_short == (Line("Appendix", 1),)


def test_entries_left_after_the_end_of_an_author_year_list_are_noted() -> None:
    later = ["Zhang, Y. (2020). A last entry. Journal of Tests, 1(1):1-2."]
    section = find_references([page(*BODY, "References", *AUTHOR_YEAR, "Appendix", *later)])
    assert texts(section) == AUTHOR_YEAR
    assert section is not None
    assert section.cut_short == (Line("Appendix", 1),)


# --- Several lists --------------------------------------------------------------------------------

SECOND = [
    "[1] D. P. Kingma and J. Ba. Adam: A method for stochastic optimization. In ICLR, 2015.",
    "[2] Y. LeCun, Y. Bengio, and G. Hinton. Deep learning. Nature, 521:436-444, 2015.",
]


def test_paper_and_supplement_lists_are_both_kept() -> None:
    pages = [
        page(*BODY, "References", *NUMBERED),
        page("Supplementary Material", "B Additional experiments", "More results.", "References"),
        page(*SECOND),
    ]
    section = find_references(pages)
    assert section is not None
    assert [texts(part) for part in section.parts] == [NUMBERED, SECOND]
    assert [part.first_page for part in section.parts] == [1, 3]
    assert texts(section) == [*NUMBERED, *SECOND]
    assert section.first_page == 1
    assert section.style == "numbered"


def test_one_list_per_chapter() -> None:
    pages = [
        page("Chapter 1", *BODY[1:], "References", *NUMBERED),
        page("Chapter 2", "We now turn to the second question.", "References", *SECOND),
        page("Chapter 3", "The last chapter uses another style.", "References", *AUTHOR_YEAR),
    ]
    section = find_references(pages)
    assert section is not None
    assert [texts(part) for part in section.parts] == [NUMBERED, SECOND, AUTHOR_YEAR]
    assert [part.style for part in section.parts] == ["numbered", "numbered", "author_year"]
    assert [part.first_page for part in section.parts] == [1, 2, 3]


# --- Time taken -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test", "text"),
    [
        (ends_entry, "1" * 60_000 + " x"),
        (ends_entry, "www." * 15_000 + " x"),
        (ends_entry, "doi:" * 15_000 + " x"),
        (entry_complete, "1" * 60_000 + " x 2019"),
        (entry_complete, "a" * 60_000 + ". 2019."),
    ],
    ids=["digits", "www", "doi", "digits-and-year", "long-word-and-year"],
)
def test_line_tests_take_time_in_proportion_to_the_line(test: object, text: str) -> None:
    assert callable(test)
    started = time.perf_counter()
    test(text)
    assert time.perf_counter() - started < 0.25


def test_many_lines_that_each_start_a_list_are_read_quickly() -> None:
    started = time.perf_counter()
    assert find_references([page(*["1. x"] * 100_000)]) is None
    assert time.perf_counter() - started < 4


_END_TEXT = st.text(alphabet="0123456789-–— .,;()/:abwxdoihtpsrvAWD", max_size=50)


@settings(max_examples=500, deadline=None)
@given(_END_TEXT)
def test_end_tests_agree_with_searching_the_whole_text(text: str) -> None:
    stripped = text.rstrip()
    identifier = sections._IDENTIFIER_END_RE.search(stripped) is not None
    assert sections._ends_with_identifier(stripped) == identifier
    assert sections._ends_with_pages(stripped) == (
        sections._PAGES_END_RE.search(stripped) is not None
    )


def sentence_break_by_pattern(text: str) -> bool:
    for match in re.finditer(r"(\S+)\.\s", text):
        word = match.group(1)
        if not sections._INITIALS_WORD_RE.fullmatch(word) and (
            word.casefold() not in sections._ABBREVIATIONS
        ):
            return True
    return False


@settings(max_examples=500, deadline=None)
@given(st.text(alphabet="AJMWaxe.-  \t\n", max_size=40))
def test_sentence_break_agrees_with_the_pattern(text: str) -> None:
    assert sections._has_sentence_break(text) == sentence_break_by_pattern(text)


# --- Robustness -----------------------------------------------------------------------------------

_PIECES = st.one_of(
    st.sampled_from(
        [
            "References",
            "Appendix",
            "A Proofs",
            "[1] ",
            "[2] ",
            "1. ",
            "2. ",
            "Smith, J. (2019). ",
            "J. Smith. ",
            "Title. ",
            "In NeurIPS, 2017.",
            "pages 1-10.",
            "arXiv:1706.03762",
            "\x02",
            "\n",
            "\n\n",
            " ",
        ]
    ),
    st.text(max_size=12),
)


@settings(max_examples=300, deadline=None)
@given(st.lists(st.lists(_PIECES, max_size=40).map("".join), max_size=4))
def test_find_references_takes_any_text(pages: list[str]) -> None:
    section = find_references(pages)
    if section is not None:
        assert section.lines
        assert 1 <= section.first_page <= len(pages)
        assert all(line.page is not None and 1 <= line.page <= len(pages) for line in section.lines)
        if section.parts:
            assert len(section.parts) > 1
            assert section.lines == tuple(line for part in section.parts for line in part.lines)
