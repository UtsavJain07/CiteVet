from __future__ import annotations

import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from citevet.extract import split
from citevet.extract.sections import Line, ReferenceSection, Style
from citevet.extract.split import (
    LONG_ENTRY_CHARS,
    RawEntry,
    join_lines,
    long_entry_warnings,
    make_reference,
    split_entries,
    to_references,
)
from citevet.models import Location


def section(lines: list[str], style: Style, *, page: int = 1) -> ReferenceSection:
    return ReferenceSection(tuple(Line(text, page) for text in lines), page, style)


def entry_texts(lines: list[str], style: Style) -> list[str]:
    return [entry.text for entry in split_entries(section(lines, style))]


# --- Numbered lists -------------------------------------------------------------------------------


def test_bracketed_entries_lose_their_markers() -> None:
    entries = split_entries(
        section(
            [
                "[1] A. Vaswani, N. Shazeer, and N. Parmar. Attention is all you",
                "need. In NeurIPS, 2017.",
                "[2] J. Devlin and K. Toutanova. BERT. In NAACL, 2019.",
            ],
            "numbered",
        )
    )
    assert entries == [
        RawEntry(
            "A. Vaswani, N. Shazeer, and N. Parmar. Attention is all you need. In NeurIPS, 2017.",
            1,
            "1",
            None,
            None,
        ),
        RawEntry("J. Devlin and K. Toutanova. BERT. In NAACL, 2019.", 1, "2", None, None),
    ]


@pytest.mark.parametrize(
    ("first", "second"),
    [("1.", "2."), ("(1)", "(2)"), ("1)", "2)"), ("[1]", "[2]")],
)
def test_marker_styles(first: str, second: str) -> None:
    lines = [f"{first} Smith, J. A first title. 2019.", f"{second} Doe, K. A second. 2020."]
    assert entry_texts(lines, "numbered") == [
        "Smith, J. A first title. 2019.",
        "Doe, K. A second. 2020.",
    ]


def test_alphabetic_labels() -> None:
    entries = split_entries(
        section(
            [
                "[VSP+17] Ashish Vaswani, Noam Shazeer, et al. Attention is all you need.",
                "In NeurIPS, 2017.",
                "[DCLT19] Jacob Devlin et al. BERT. In NAACL, 2019.",
            ],
            "numbered",
        )
    )
    assert [entry.marker for entry in entries] == ["VSP+17", "DCLT19"]
    assert entries[0].text.endswith("you need. In NeurIPS, 2017.")


def test_a_number_out_of_sequence_does_not_start_an_entry() -> None:
    lines = [
        "11. A. Smith. On volumes. Journal of Things, vol. 3, no.",
        "12. B. Jones. Second. 2020.",
        "13. C. Brown. Third paper, appearing in the series volume",
        "2. Springer, 2021.",
        "14. D. White. Fourth. 2022.",
    ]
    assert entry_texts(lines, "numbered") == [
        "A. Smith. On volumes. Journal of Things, vol. 3, no.",
        "B. Jones. Second. 2020.",
        "C. Brown. Third paper, appearing in the series volume 2. Springer, 2021.",
        "D. White. Fourth. 2022.",
    ]


def test_a_missing_number_is_skipped_over() -> None:
    lines = ["[1] A. One. 2019.", "[3] C. Three. 2021.", "[4] D. Four. 2022."]
    assert [entry.marker for entry in split_entries(section(lines, "numbered"))] == ["1", "3", "4"]


def test_marker_on_a_line_of_its_own() -> None:
    lines = ["[1]", "A. Smith. A title. 2019.", "[2]", "B. Jones. Another. 2020."]
    assert entry_texts(lines, "numbered") == [
        "A. Smith. A title. 2019.",
        "B. Jones. Another. 2020.",
    ]


def test_entry_page_is_where_it_starts() -> None:
    lines = (
        Line("[1] A. Smith. A title that runs on", 3),
        Line("to the next page. 2019.", 4),
        Line("[2] B. Jones. Another. 2020.", 4),
    )
    entries = split_entries(ReferenceSection(lines, 3, "numbered"))
    assert [(entry.page, entry.marker) for entry in entries] == [(3, "1"), (4, "2")]


# --- Author-year lists ----------------------------------------------------------------------------

APA = [
    "Bahdanau, D., Cho, K., and Bengio, Y. (2015). Neural machine translation by jointly",
    "learning to align and translate. In International Conference on Learning",
    "Representations.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1):5-32.",
    "Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural",
    "Computation, 9(8):1735-1780.",
]
NATBIB = [
    "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N.",
    "Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. In Advances in",
    "Neural Information Processing Systems, pages 5998-6008, 2017.",
    "Leo Breiman. Random forests. Machine learning, 45(1):5-32, 2001.",
    "Rajeev H Dehejia. Program evaluation as a decision problem. Journal of Econometrics,",
    "125(1):141-173, 2005.",
    "Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley,",
    "Sherjil Ozair, Aaron Courville, and Yoshua Bengio.",
    "Generative Adversarial Nets. In Advances in Neural Information Processing Systems,",
    "pages 2672-2680, 2014.",
    "Louis A Jaeckel. The Infinitesimal Jackknife. 1972.",
    "Jon Kleinberg and Jens Ludwig. Prediction policy problems. American Economic Review,",
    "105(5):491-495, 2015.",
]
ACL = [
    "Alan Akbik, Duncan Blythe, and Roland Vollgraf. 2018. Contextual string embeddings",
    "for sequence labeling. In COLING, pages 1638-1649.",
    "Ronan Collobert and Jason Weston. 2008. A unified architecture for natural language",
    "processing. In ICML, pages 160-167. ACM.",
    "Alexis Conneau, Douwe Kiela, Holger Schwenk, Loic Barrault, and Antoine Bordes. 2017.",
    "Supervised Learning. In EMNLP.",
    "Tomas Mikolov, Ilya Sutskever, and Jeff Dean. 2013. Distributed representations. In",
    "NIPS, pages 3111-3119. Curran Associates, Inc.",
    "Erik F Tjong Kim Sang and Fien De Meulder. 2003. Introduction to the CoNLL-2003 shared",
    "task. In CoNLL.",
]


def test_apa_entries() -> None:
    assert entry_texts(APA, "author_year") == [
        "Bahdanau, D., Cho, K., and Bengio, Y. (2015). Neural machine translation by jointly "
        "learning to align and translate. In International Conference on Learning "
        "Representations.",
        "Breiman, L. (2001). Random forests. Machine Learning, 45(1):5-32.",
        "Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural "
        "Computation, 9(8):1735-1780.",
    ]


def test_natbib_entries_with_full_names() -> None:
    texts = entry_texts(NATBIB, "author_year")
    assert [text.split(".")[0] for text in texts] == [
        "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N",
        "Leo Breiman",
        "Rajeev H Dehejia",
        "Ian Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, "
        "Sherjil Ozair, Aaron Courville, and Yoshua Bengio",
        "Louis A Jaeckel",
        "Jon Kleinberg and Jens Ludwig",
    ]
    # A title in title case after a line of authors stays with them.
    assert "Bengio. Generative Adversarial Nets. In Advances" in texts[3]


def test_acl_entries_with_year_after_authors() -> None:
    texts = entry_texts(ACL, "author_year")
    assert [text.split(".")[0] for text in texts] == [
        "Alan Akbik, Duncan Blythe, and Roland Vollgraf",
        "Ronan Collobert and Jason Weston",
        "Alexis Conneau, Douwe Kiela, Holger Schwenk, Loic Barrault, and Antoine Bordes",
        "Tomas Mikolov, Ilya Sutskever, and Jeff Dean",
        "Erik F Tjong Kim Sang and Fien De Meulder",
    ]
    assert texts[2].endswith("2017. Supervised Learning. In EMNLP.")


def test_vancouver_entries() -> None:
    lines = [
        "LeCun Y, Bengio Y, Hinton G. Deep learning. Nature. 2015;521(7553):436-44.",
        "Silver D, Huang A, Maddison CJ, et al. Mastering the game of Go with deep neural",
        "networks and tree search. Nature. 2016;529(7587):484-9.",
    ]
    assert len(entry_texts(lines, "author_year")) == 2


MNRAS = [
    "Abel T., Bryan G. L., Norman M. L., 2002, Science, 295, 93",
    "Ascasibar Y., Yepes G., Muller V., Gottlober S., 2003, MNRAS,",
    "346, 731",
    "Bagla J. S., Ray S., 2003, New Astronomy, 8, 665",
    "Couchman H. M. P., Thomas P. A., Pearce F. R., 1995, ApJ, 452,",
    "797",
    "Cox T. J., Primack J., Jonsson P., Somerville R. S., 2004, ApJL,",
    "607, L87",
    "Gao L., White S. D. M., Jenkins A., Frenk C., Springel V., 2005,",
    "MNRAS, submitted",
    "Norman M. L., Bryan G. L., 1999, in ASSL Vol. 240: Numerical",
    "Astrophysics, 19",
    "Press W. H., Teukolsky S. A., Vetterling W. T., Flannery B. P., 1992,",
    "Numerical Recipes in C. Cambridge Univ. Press, Cambridge",
    "Stadel J. G., 2001, Ph.D. Thesis, University of Washington",
    "Tornatore L., Borgani S., Springel V., Matteucci F., Menci N.,",
    "Murante G., 2003, MNRAS, 342, 1025",
    "Warren M. S., Salmon J. K., 1993, in Supercomputing '93, vol. 12,",
    "Los Alamos IEEE Computer Soc.",
    "Warren M. S., Salmon J. K., 1995, Comp. Phys. Comm., 87, 266",
]


def test_astronomy_entries_end_with_volume_and_page() -> None:
    texts = entry_texts(MNRAS, "author_year")
    assert [text.split(",")[0] for text in texts] == [
        "Abel T.",
        "Ascasibar Y.",
        "Bagla J. S.",
        "Couchman H. M. P.",
        "Cox T. J.",
        "Gao L.",
        "Norman M. L.",
        "Press W. H.",
        "Stadel J. G.",
        "Tornatore L.",
        "Warren M. S.",
        "Warren M. S.",
    ]
    assert texts[1] == "Ascasibar Y., Yepes G., Muller V., Gottlober S., 2003, MNRAS, 346, 731"
    assert texts[9].endswith("Menci N., Murante G., 2003, MNRAS, 342, 1025")


def test_aas_entries_with_the_year_after_the_authors() -> None:
    lines = [
        "Foreman-Mackey, D., Hogg, D. W., Lang, D., & Goodman, J. 2013, PASP, 125, 306",
        "Goodman, J., & Weare, J. 2010, Comm. App. Math. Comp. Sci., 5, 65",
        "Hogg, D. W., Bovy, J., & Lang, D. 2010, arXiv:1008.4686",
        "Planck Collaboration, Aghanim, N., Akrami, Y., et al. 2020, A&A, 641,",
        "A6",
        "Sharma, S. 2017, ARA&A, 55, 213",
    ]
    assert [text.split(",")[0] for text in entry_texts(lines, "author_year")] == [
        "Foreman-Mackey",
        "Goodman",
        "Hogg",
        "Planck Collaboration",
        "Sharma",
    ]


CHICAGO = [
    "Abbott, Andrew. 1988. The System of Professions: An Essay on the Division of Expert",
    "Labor. Chicago: University of Chicago Press.",
    "———. 2001. Chaos of Disciplines. Chicago: University of Chicago Press.",
    "———, and Jane Doe. 2005. A Book with a Coauthor. New York: Basic Books",
    "———. 2016. Processual Sociology. Chicago: University of Chicago Press.",
    "Becker, Howard S. 1982. Art Worlds. Berkeley: University of California Press.",
]


def test_repeated_author_dash_starts_an_entry() -> None:
    texts = entry_texts(CHICAGO, "author_year")
    assert [text[:14] for text in texts] == [
        "Abbott, Andrew",
        "———. 2001. Cha",
        "———, and Jane ",
        "———. 2016. Pro",
        "Becker, Howard",
    ]


def test_initial_without_full_stop_starts_an_entry() -> None:
    lines = [
        "Mathilde Caron, Hugo Touvron, Ishan Misra, Herve Jegou, Julien Mairal, Piotr",
        "Bojanowski, and Armand Joulin. Emerging properties in self-supervised vision",
        "transformers. In ICCV, 2021.",
        "A Emin Orhan, Vaibhav V Gupta, and Brenden M Lake. Self-supervised learning",
        "through the eyes of a child. In NeurIPS, 2020.",
        "An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, et al. Qwen2 technical",
        "report. arXiv preprint arXiv:2407.10671, 2024.",
        "A Simple Framework for Contrastive Learning. Title of a workshop, 2020.",
    ]
    texts = entry_texts(lines, "author_year")
    assert [text.split(",")[0] for text in texts] == [
        "Mathilde Caron",
        "A Emin Orhan",
        "An Yang",
    ]
    # A title in title case after a complete entry stays with it.
    assert texts[2].endswith(
        "2024. A Simple Framework for Contrastive Learning. Title of a workshop, 2020."
    )


def test_bare_numbered_entries() -> None:
    lines = [
        "1 K. Kitaura, E. Ikeo, T. Asada, T. Nakano and M. Uebayasi, Chem. Phys. Lett., 1999,",
        "313, 701-706.",
        "2 D. G. Fedorov, T. Nagata and K. Kitaura, Phys. Chem. Chem. Phys., 2012, 14, 7562.",
        "3 M. Elstner, Theor. Chem. Acc., 2006, 116, 316-325.",
        "4 www.opensmiles.org.",
        "5 G. Landrum, www.rdkit.org.",
    ]
    entries = split_entries(section(lines, "numbered"))
    assert [entry.marker for entry in entries] == ["1", "2", "3", "4", "5"]
    assert entries[0].text.endswith("Chem. Phys. Lett., 1999, 313, 701-706.")
    assert entries[3].text == "www.opensmiles.org."


def test_journal_lines_do_not_start_entries() -> None:
    lines = [
        "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., and Salakhutdinov, R.",
        "(2014). Dropout: a simple way to prevent neural networks from overfitting.",
        "J. Mach. Learn. Res., 15:1929-1958.",
        "Wager, S. and Athey, S. (2018). Estimation and inference of heterogeneous treatment",
        "effects using random forests.",
        "Journal of the American Statistical Association, 113(523):1228-1242.",
    ]
    assert len(entry_texts(lines, "author_year")) == 2


def test_blank_line_separates_entries() -> None:
    lines = ["Some Organisation. A report without a year.", "", "World Bank. Another report."]
    assert entry_texts(lines, "author_year") == [
        "Some Organisation. A report without a year.",
        "World Bank. Another report.",
    ]


def test_hanging_indent_separates_entries() -> None:
    lines = [
        "World Health Organization. Global report on",
        "    diabetes. Geneva, 2016.",
        "OpenAI. GPT-4 technical report.",
        "    arXiv:2303.08774, 2023.",
    ]
    assert entry_texts(lines, "author_year") == [
        "World Health Organization. Global report on diabetes. Geneva, 2016.",
        "OpenAI. GPT-4 technical report. arXiv:2303.08774, 2023.",
    ]


def test_first_line_indent_separates_entries() -> None:
    lines = [
        "    World Health Organization. Global report on",
        "diabetes. Geneva, 2016.",
        "    OpenAI. GPT-4 technical report.",
        "arXiv:2303.08774, 2023.",
    ]
    assert len(entry_texts(lines, "author_year")) == 2


# --- Several lists --------------------------------------------------------------------------------


def combined(*parts: ReferenceSection) -> ReferenceSection:
    lines = tuple(line for part in parts for line in part.lines)
    return ReferenceSection(lines, parts[0].first_page, parts[0].style, parts=parts)


def test_lists_are_split_one_by_one_and_entries_repeated_in_a_later_list_dropped() -> None:
    paper = section(
        ["[1] A. One. A title. 2019.", "[2] B. Two. Another. 2020.", "[3] A. One. A title. 2019."],
        "numbered",
    )
    supplement = section(
        ["[1] B. Two. Another. 2020.", "[2] C. Three. A new one. 2021."], "numbered", page=5
    )
    entries = split_entries(combined(paper, supplement))
    assert [(entry.text, entry.marker, entry.page) for entry in entries] == [
        ("A. One. A title. 2019.", "1", 1),
        ("B. Two. Another. 2020.", "2", 1),
        ("A. One. A title. 2019.", "3", 1),
        ("C. Three. A new one. 2021.", "2", 5),
    ]


def test_each_list_is_split_in_its_own_style() -> None:
    chapter_one = section(["[1] A. One. A title. 2019.", "[2] B. Two. Another. 2020."], "numbered")
    chapter_two = section(APA, "author_year", page=9)
    entries = split_entries(combined(chapter_one, chapter_two))
    assert [entry.marker for entry in entries] == ["1", "2", None, None, None]
    assert [entry.text.split(" (")[0] for entry in entries[2:]] == [
        "Bahdanau, D., Cho, K., and Bengio, Y.",
        "Breiman, L.",
        "Hochreiter, S. and Schmidhuber, J.",
    ]


# --- Joining lines --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lines", "joined"),
    [
        (["Attention is all", "you need."], "Attention is all you need."),
        (["Neural Trans-", "formers."], "Neural Transformers."),
        (["COVID-", "19 cases."], "COVID-19 cases."),
        (["Nash-", "Williams."], "Nash-Williams."),
        (["state-of-the-", "art results."], "state-of-the-art results."),
        (["pages 1914-", "1925."], "pages 1914-1925."),
        (["pages 1914–", "1925."], "pages 1914–1925."),
        (["doi:10.1109/CVPR.", "2016.90"], "doi:10.1109/CVPR.2016.90"),
        (
            ["https://doi.org/10.1038/s41586-", "021-03819-2."],
            "https://doi.org/10.1038/s41586-021-03819-2.",
        ),
        (
            ["https://github.com/", "google-research/bert"],
            "https://github.com/google-research/bert",
        ),
        (
            ["URL https://example.org/tool.", "Accessed 2020-01-01."],
            "URL https://example.org/tool. Accessed 2020-01-01.",
        ),
        (["https://example.org/", "Accessed 2020."], "https://example.org/ Accessed 2020."),
        (["  spaced   out ", "", " words "], "spaced out words"),
        ([], ""),
    ],
)
def test_join_lines(lines: list[str], joined: str) -> None:
    assert join_lines(lines) == joined


def join_two(left: str, right: str) -> str:
    """Two lines joined by looking at the whole of the first."""
    last = left.rsplit(" ", 1)[-1]
    if (
        last[-1] in split._BREAK_CHARS
        and split._IDENTIFIER_RE.search(last)
        and split._continues_link(last, right)
    ):
        return left + right
    if last[-1] in "-–—" and len(last) > 1 and last[-2].isdigit() and right[0].isdigit():
        return left + right
    if last[-1] == "-" and len(last) > 1 and last[-2].isalpha():
        if right[0].islower() and "-" not in last[:-1]:
            return left[:-1] + right
        return left + right
    return f"{left} {right}"


def join_by_folding(lines: list[str]) -> str:
    text = ""
    for raw in lines:
        piece = " ".join(raw.split())
        if piece:
            text = join_two(text, piece) if text else piece
    return text


_LINE = st.one_of(
    st.text(alphabet="abAB12-–./: htpswdoi", max_size=12),
    st.sampled_from(["https://", "doi:", "10.1234/", "www.", "arxiv:", "-", "a-", "1-", "x."]),
)


@settings(max_examples=1000, deadline=None)
@given(st.lists(_LINE, max_size=12))
def test_join_lines_agrees_with_joining_line_by_line(lines: list[str]) -> None:
    assert join_lines(lines) == join_by_folding(lines)


@pytest.mark.parametrize(
    ("line", "count"),
    [
        ("Smith, J. Title.", 20_000),
        ("Smith, J. Title", 100_000),
        ("https://example.org/", 20_000),
        ("a-", 20_000),
    ],
    ids=["entry-ends", "no-ends", "link", "hyphens"],
)
def test_long_entries_are_split_and_joined_quickly(line: str, count: int) -> None:
    # About 1.5 seconds for 100,000 lines on a laptop and twice that on a CI machine: the limit
    # leaves room for a slow machine, and time quadratic in the number of lines would exceed it.
    lines = [line] * count
    started = time.perf_counter()
    entry_texts(lines, "author_year")
    join_lines(lines)
    assert time.perf_counter() - started < 10


# --- References -----------------------------------------------------------------------------------


def test_make_reference_reads_identifiers() -> None:
    raw = "K. He et al. Deep residual learning. In CVPR, 2016. doi:10.1109/CVPR.2016.90"
    ref = make_reference(RawEntry(raw, 7, "3"), 2, file="/home/someone/papers/paper.pdf")
    assert ref.id == "ref-3"
    assert ref.index == 2
    assert ref.raw == raw
    assert ref.doi == "10.1109/cvpr.2016.90"
    assert ref.arxiv_id is None
    assert ref.location == Location(file="paper.pdf", page=7)
    assert ref.title is None
    assert ref.authors == []


@pytest.mark.parametrize(
    ("raw", "arxiv_id"),
    [
        ("D. Kingma and J. Ba. Adam. arXiv preprint arXiv:1412.6980, 2014.", "1412.6980"),
        ("J. Devlin et al. BERT. CoRR, abs/1810.04805, 2018.", "1810.04805"),
        ("A. Author. A paper. doi:10.48550/arXiv.2303.08774", "2303.08774"),
        (
            "Planck collaboration, Planck 2018 results, A&A 641 (2020) A6 [1807.06209].",
            "1807.06209",
        ),
        ("A. Author, Old physics, Phys. Lett. B 1 (2004) [hep-ph/0404175].", "hep-ph/0404175"),
        ("A. Author. Pages 1807.06209 of a report, 2019.", None),
    ],
)
def test_make_reference_reads_arxiv_ids(raw: str, arxiv_id: str | None) -> None:
    assert make_reference(RawEntry(raw, 1), 0).arxiv_id == arxiv_id


def test_isbn_is_read_only_where_the_text_names_it() -> None:
    book = "I. Goodfellow et al. Deep Learning. MIT Press, 2016. ISBN 978-0-262-03561-3."
    assert make_reference(RawEntry(book, 1), 0).isbn == "9780262035613"
    # 0262035618 passes the ISBN-10 checksum by chance here: it is a report number.
    report = "A. Author. A report. Technical Report 0262035618, 2019."
    assert make_reference(RawEntry(report, 1), 0).isbn is None


def test_to_references_numbers_in_order() -> None:
    entries = [RawEntry("A. One. 2019.", 1), RawEntry("B. Two. 2020.", 2)]
    refs = to_references(entries, file="paper.pdf")
    assert [(ref.id, ref.index, ref.location) for ref in refs] == [
        ("ref-1", 0, Location(file="paper.pdf", page=1)),
        ("ref-2", 1, Location(file="paper.pdf", page=2)),
    ]


def test_text_location_keeps_lines() -> None:
    ref = make_reference(RawEntry("A. One. 2019.", None, None, 4, 6), 0, file="refs.txt")
    assert ref.location == Location(file="refs.txt", line=4, end_line=6)


def test_long_entries_are_reported() -> None:
    refs = to_references(
        [RawEntry("A. Short. 2019.", 1), RawEntry("x" * (LONG_ENTRY_CHARS + 1), 1)]
    )
    warnings = long_entry_warnings(refs)
    assert len(warnings) == 1
    assert warnings[0].startswith("ref-2 is 1,501 characters long")


def test_entry_much_longer_than_the_others_is_reported() -> None:
    # Five entries in the style of a physics list, and one that has swallowed several more.
    short = [RawEntry(f"A. Author{n}, Phys. Rev. Lett. 1{n}, 10{n} (2019).", 1) for n in range(5)]
    merged = RawEntry(" ".join(entry.text for entry in short * 4), 2)
    warnings = long_entry_warnings(to_references([*short, merged]))
    assert warnings == [
        f"ref-6 is {len(merged.text):,} characters long, 20 times the median entry; it may "
        "hold more than one reference."
    ]


def test_long_entries_among_short_ones_are_not_reported_below_a_floor() -> None:
    entries = [RawEntry("A. B., Nature 1, 2 (2000).", 1)] * 9 + [RawEntry("x" * 400, 1)]
    assert long_entry_warnings(to_references(entries)) == []
