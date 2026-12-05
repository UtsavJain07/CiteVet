from __future__ import annotations

import functools
from pathlib import Path

import pytest

from citevet.extract.bib import load_bib, parse_bib
from citevet.extract.classify import Classification, Kind, classify
from citevet.models import Reference

BIB_FIXTURES = Path(__file__).parents[2] / "fixtures" / "bib"
FIXTURE_FILES = ("google_scholar.bib", "dblp.bib", "zotero_biblatex.bib", "handwritten.bib")

PAPER = (Kind.PAPER, True, False)
CHAPTER = (Kind.CHAPTER, True, True)
BOOK = (Kind.BOOK, True, True)
THESIS = (Kind.THESIS, True, True)
REPORT = (Kind.REPORT, True, True)
MISC = (Kind.OTHER, True, True)
WEB = (Kind.WEB, False, False)
SOFTWARE = (Kind.SOFTWARE, False, False)
DATASET = (Kind.DATASET, False, False)
STANDARD = (Kind.STANDARD, False, False)
PATENT = (Kind.PATENT, False, False)
NO_TITLE = (Kind.OTHER, False, False)

# Every entry of the fixture files, with the rule that decides it.
EXPECTED = {
    # Rule 1: a DOI or an arXiv id makes any entry checkable.
    "devlin2018bert": PAPER,
    "kingma2014adam": PAPER,
    "DBLP:journals/corr/abs-1810-04805": PAPER,
    "DBLP:conf/eccv/ZeilerF14": PAPER,
    "DBLP:journals/nature/LeCunBH15": PAPER,
    "lecunDeepLearning2015": PAPER,
    "brownLanguageModelsAre2020": PAPER,
    "Hochreiter1997": PAPER,
    "wainwright2009sharp": PAPER,
    "radford2021clip": PAPER,
    "ioffe2015batch#2": PAPER,
    # Rule 2: patents.
    "page2001method": PATENT,
    "pageMethodNodeRanking2001": PATENT,
    "edison1880lamp": PATENT,
    # Rule 3: standards.
    "rfc9110": STANDARD,
    "ieee754": STANDARD,
    "iso8601": STANDARD,
    # Rule 4: software.
    "wolfTransformersStateoftheArtNatural2020": SOFTWARE,
    "falcon2019lightning": SOFTWARE,
    "sanh2019distilbert_model": SOFTWARE,
    # Rule 5: datasets.
    "rajpurkarSQuAD1000002016": DATASET,
    "squad_hub": DATASET,
    "kaggle_titanic": DATASET,
    "runs_archive": DATASET,
    # Rule 6: web pages.
    "chollet2015keras": WEB,
    "karpathyUnreasonableEffectivenessRecurrent2015": WEB,
    "pytorch_docs": WEB,
    "alammar2018illustrated": WEB,
    # Rule 7: books and chapters.
    "goodfellow2016deep": BOOK,
    "goodfellowDeepLearning2016": BOOK,
    "DBLP:books/lib/Bishop07": BOOK,
    "DBLP:conf/acl/2002": BOOK,
    "acl2002": BOOK,
    "rumelhart1986learning": CHAPTER,
    "hochreiterGradientFlowRecurrent2001": CHAPTER,
    # Rule 8: theses and reports.
    "graves2008supervised": THESIS,
    "sutskeverTrainingRecurrentNeural2013": THESIS,
    "rumelhartLearningInternalRepresentations1985": REPORT,
    # Rule 9: nothing to search for.
    "smith_personal": NO_TITLE,
    # Rule 10: @misc without a link or an identifier.
    "hinton2012lecture": MISC,
    # Rule 11: papers, including ones with a code link or a Zotero access date.
    "vaswani2017attention": PAPER,
    "he2016deep": PAPER,
    "lecun2015deep": PAPER,
    "radford2019language": PAPER,
    "DBLP:conf/nips/VaswaniSPUJGKP17": PAPER,
    "DBLP:conf/acl/PapineniRWZ02": PAPER,
    "vaswaniAttentionAllYou2017": PAPER,
    "srivastava2014dropout": PAPER,
    "ioffe2015batch": PAPER,
    "erdos1959random": PAPER,
    "ajtai1983sorting": PAPER,
    "silver2017mastering": PAPER,
    "papineni2002bleu": PAPER,
}


@functools.cache
def fixture_references() -> dict[str, Reference]:
    references: dict[str, Reference] = {}
    for name in FIXTURE_FILES:
        references.update((ref.id, ref) for ref in load_bib(BIB_FIXTURES / name).references)
    return references


def test_every_fixture_entry_is_covered() -> None:
    assert set(fixture_references()) == set(EXPECTED)


@pytest.mark.parametrize(("ref_id", "expected"), EXPECTED.items())
def test_fixture_entries(ref_id: str, expected: tuple[Kind, bool, bool]) -> None:
    result = classify(fixture_references()[ref_id])
    assert (result.kind, result.checkable, result.low_coverage) == expected
    if result.checkable and not result.low_coverage:
        assert result.reason is None
    else:
        assert result.reason


def entry(text: str) -> Classification:
    (ref,) = parse_bib(text).references
    return classify(ref)


def kind_of(text: str) -> tuple[Kind, bool, bool]:
    result = entry(text)
    return result.kind, result.checkable, result.low_coverage


def test_reasons_are_short_sentences() -> None:
    assert entry("@software{a, title = {T}}").reason == (
        "Software repositories are outside the databases searched."
    )
    assert entry("@misc{a, author = {Doe, J.}}").reason == "There is no title to search for."
    assert entry("@book{a, title = {T}}").reason == (
        "Books are often missing from the databases searched."
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # An identifier wins over the entry type.
        ("@software{a, title = {T}, doi = {10.5281/zenodo.1234}}", (Kind.SOFTWARE, True, False)),
        ("@online{a, title = {T}, eprint = {2005.14165}}", PAPER),
        ("@misc{a, title = {T}, url = {https://doi.org/10.1000/xyz}}", (Kind.OTHER, True, False)),
        # Entry types decide on their own.
        ("@patent{a, title = {T}}", PATENT),
        ("@standard{a, title = {T}, journal = {J}}", STANDARD),
        ("@codemeta{a, title = {T}}", SOFTWARE),
        ("@data{a, title = {T}}", DATASET),
        ("@electronic{a, title = {T}, journal = {J}}", WEB),
    ],
)
def test_identifiers_and_entry_types(text: str, expected: tuple[Kind, bool, bool]) -> None:
    assert kind_of(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A published paper keeps its kind whatever it links to or however it was saved.
        (
            "@inproceedings{a, title = {T}, booktitle = {CVPR}, url = {https://github.com/a/b}}",
            PAPER,
        ),
        ("@article{a, title = {T}, journal = {JOSS}, url = {https://zenodo.org/records/1}}", PAPER),
        ("@article{a, title = {T}, journal = {Nature}, urldate = {2024-01-01}}", PAPER),
        ("@article{a, title = {T}, journal = {Nature}, note = {Accessed 2024-01-01}}", PAPER),
        ("@book{a, title = {T}, publisher = {P}, url = {https://x.org}, urldate = {2024}}", BOOK),
        ("@phdthesis{a, title = {T}, school = {S}, url = {https://github.com/a/b}}", THESIS),
        # Without a journal or publisher, the same clues count.
        ("@article{a, title = {T}, url = {https://github.com/a/b}}", SOFTWARE),
        ("@article{a, title = {T}, urldate = {2024-01-01}}", WEB),
        ("@book{a, title = {T}, note = {Retrieved from the publisher's site}}", WEB),
        # A code host or a patent office is not a journal.
        ("@article{a, title = {Keras}, journal = {GitHub}}", SOFTWARE),
        ("@misc{a, title = {T}, publisher = {GitLab}}", SOFTWARE),
        ("@article{a, title = {T}, journal = {US Patent 7,654,321}}", PATENT),
    ],
)
def test_clues_count_only_for_entries_not_presented_as_published(
    text: str, expected: tuple[Kind, bool, bool]
) -> None:
    assert kind_of(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("@misc{a, title = {T}, note = {Patent No. 1,234,567}}", PATENT),
        ("@misc{a, title = {T}, note = {U.S. Pat. 5,000,000}}", PATENT),
        ("@misc{a, title = {Patent citation networks}}", MISC),
        ("@misc{a, title = {T}, howpublished = {IEEE Std 802.11-2020}}", STANDARD),
        ("@misc{a, title = {ISO/IEC 27001:2022 Information security}}", STANDARD),
        ("@misc{a, title = {T}, author = {{W3C}}}", STANDARD),
        ("@misc{a, title = {T}, url = {https://www.w3.org/TR/WCAG21/}}", STANDARD),
        ("@misc{a, title = {T}, url = {https://www.rfc-editor.org/rfc/rfc9110}}", STANDARD),
        ("@techreport{a, title = {T}, institution = {IETF}, number = {RFC 9110}}", REPORT),
        (
            "@manual{a, title = {ggplot2}, url = {https://CRAN.R-project.org/package=ggplot2}}",
            SOFTWARE,
        ),
        ("@misc{a, title = {T}, url = {https://pypi.org/project/numpy/}}", SOFTWARE),
        ("@misc{a, title = {T}, note = {Software available from tensorflow.org}}", SOFTWARE),
        ("@misc{a, title = {T}, note = {R package version 3.4.0}}", SOFTWARE),
        ("@misc{a, title = {T}, howpublished = {Conference on Software Engineering}}", MISC),
        ("@misc{a, title = {T}, url = {https://huggingface.co/datasets/glue}}", DATASET),
        ("@misc{a, title = {T}, url = {https://huggingface.co/bert-base-uncased}}", SOFTWARE),
        ("@misc{a, title = {T}, url = {https://www.kaggle.com/datasets/x/y}}", DATASET),
        ("@misc{a, title = {T}, howpublished = {Blog post}}", WEB),
        ("@misc{a, title = {T}, note = {[Online]. Available: example.com}}", WEB),
        ("@misc{a, title = {T}, lastchecked = {1 May 2020}}", WEB),
        ("@misc{a, title = {T}, url = {https://example.com/post}}", WEB),
        ("@misc{a, title = {T}, url = {https://example.com/post}, publisher = {P}}", PAPER),
    ],
)
def test_clues_in_text_and_links(text: str, expected: tuple[Kind, bool, bool]) -> None:
    assert kind_of(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("@misc{a, title = {T}, url = {https://openreview.net/forum?id=abc}}", PAPER),
        ("@misc{a, title = {T}, url = {https://aclanthology.org/2020.acl-main.1/}}", PAPER),
        ("@misc{a, title = {T}, url = {https://proceedings.mlr.press/v37/ioffe15.html}}", PAPER),
        ("@misc{a, title = {T}, url = {https://example.com/x}, urldate = {2024}}", WEB),
    ],
)
def test_links_to_paper_hosts_are_not_web_pages(
    text: str, expected: tuple[Kind, bool, bool]
) -> None:
    assert kind_of(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("@inbook{a, title = {T}}", CHAPTER),
        ("@misc{a, title = {T}, isbn = {978-0-262-03561-3}}", BOOK),
        ("@phdthesis{a, title = {T}, isbn = {978-0-262-03561-3}}", THESIS),
        ("@book{a, isbn = {978-0-262-03561-3}}", BOOK),
        ("@book{a, author = {Doe, J.}, publisher = {P}}", (Kind.BOOK, False, False)),
        ("@mastersthesis{a, title = {T}}", THESIS),
        ("@unpublished{a, title = {T}, note = {Manuscript}}", REPORT),
        ("@video{a, title = {T}}", MISC),
        ("@article{a, title = {T}}", PAPER),
        ("@ARTICLE{a, title = {T}}", PAPER),
    ],
)
def test_low_coverage_kinds_and_missing_titles(
    text: str, expected: tuple[Kind, bool, bool]
) -> None:
    assert kind_of(text) == expected


ISBN = "isbn = {978-0-262-03561-3}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A paper's ISBN is its proceedings volume's (ACM exports one for every NeurIPS paper),
        # so the paper is still searched for as a paper, and "not found" counts.
        (f"@inproceedings{{a, title = {{T}}, booktitle = {{NeurIPS}}, {ISBN}}}", PAPER),
        (f"@inproceedings{{a, title = {{T}}, {ISBN}}}", PAPER),
        (f"@article{{a, title = {{T}}, journal = {{J}}, {ISBN}}}", PAPER),
        (f"@inproceedings{{a, title = {{T}}, doi = {{10.1145/1}}, {ISBN}}}", PAPER),
        (f"@incollection{{a, title = {{T}}, booktitle = {{B}}, {ISBN}}}", CHAPTER),
        # Book types, and generic entries that name no journal or proceedings, are books.
        (f"@book{{a, title = {{T}}, {ISBN}}}", BOOK),
        (f"@proceedings{{a, title = {{T}}, {ISBN}}}", BOOK),
        (f"@misc{{a, title = {{T}}, howpublished = {{MIT Press}}, {ISBN}}}", BOOK),
        (f"@misc{{a, title = {{T}}, doi = {{10.1000/x}}, {ISBN}}}", (Kind.BOOK, True, False)),
        (f"@misc{{a, title = {{T}}, booktitle = {{Proceedings of X}}, {ISBN}}}", MISC),
        # Without a title, only the ISBN of the work itself leaves something to look up.
        (f"@book{{a, {ISBN}}}", BOOK),
        (f"@inproceedings{{a, author = {{Doe, J.}}, {ISBN}}}", (Kind.PAPER, False, False)),
        (f"@incollection{{a, author = {{Doe, J.}}, {ISBN}}}", (Kind.CHAPTER, False, False)),
    ],
)
def test_isbn_makes_a_book_only_of_an_entry_that_can_be_one(
    text: str, expected: tuple[Kind, bool, bool]
) -> None:
    assert kind_of(text) == expected


def test_isbn_of_a_reference_without_entry_type() -> None:
    book = Reference(
        id="r",
        index=0,
        raw="Deep Learning. MIT Press, 2016.",
        title="Deep Learning",
        isbn="9780262035613",
    )
    assert classify(book).kind is Kind.BOOK
    in_journal = book.model_copy(update={"venue": "Nature"})
    assert classify(in_journal).kind is Kind.PAPER


# --- references taken from text (no entry type) ---------------------------------------------


def printed(raw: str, **fields: object) -> Reference:
    """A reference read from a PDF or a pasted list, with what the parser found in it."""
    return Reference(id="ref-1", index=0, raw=raw, **fields)  # type: ignore[arg-type]


def test_reference_taken_from_text_is_a_paper() -> None:
    ref = printed("A. Author. A title. 2020.", title="A title")
    assert classify(ref) == Classification(
        Kind.PAPER, checkable=True, low_coverage=False, reason=None
    )


def test_reference_taken_from_text_without_a_title_is_searched_as_printed() -> None:
    raw = "Smith J, Doe J. Quantum gradient descent for sparse graphs. J Imag Res 2021;12:1-20."
    assert classify(printed(raw)) == Classification(
        Kind.PAPER, checkable=True, low_coverage=False, reason=None
    )
    # A BibTeX entry without a title still cannot be searched for.
    untitled = entry("@article{a, author = {Smith, J.}, year = {2021}}")
    assert (untitled.checkable, untitled.reason) == (False, "There is no title to search for.")


@pytest.mark.parametrize(
    ("raw", "fields", "expected"),
    [
        pytest.param(
            "J. Doe. Learning to rank documents. PhD thesis, Stanford University, 2019.",
            {},
            THESIS,
            id="thesis",
        ),
        pytest.param(
            "A. Smith. Notes on queues. Technical Report TR-2019-04, MIT, 2019.",
            {},
            REPORT,
            id="report",
        ),
        pytest.param(
            "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press.",
            {"title": "Deep learning"},
            BOOK,
            id="publisher-without-venue",
        ),
        pytest.param(
            "Hinton, G. (2012). A practical guide. Neural Networks: Tricks of the Trade. Springer.",
            {"title": "A practical guide", "venue": "Neural Networks: Tricks of the Trade"},
            PAPER,
            id="publisher-with-venue",
        ),
        pytest.param(
            "J. Smith, Method for sorting widgets, U.S. Patent 7,654,321, Jan. 2010.",
            {},
            PATENT,
            id="patent",
        ),
        pytest.param(
            "IEEE Std 802.11-2016, Wireless LAN medium access control and physical layer "
            "specifications, 2016.",
            {},
            STANDARD,
            id="standard",
        ),
        pytest.param(
            "PyTorch documentation. https://pytorch.org/docs/stable/ (accessed 1 May 2024).",
            {"url": "https://pytorch.org/docs/stable/"},
            WEB,
            id="access-date",
        ),
        pytest.param(
            "OpenAI. Introducing ChatGPT, 2022. https://openai.com/blog/chatgpt",
            {"url": "https://openai.com/blog/chatgpt"},
            WEB,
            id="link-without-venue",
        ),
        pytest.param(
            "Wolf, T. et al. Transformers. https://github.com/huggingface/transformers, 2020.",
            {"url": "https://github.com/huggingface/transformers"},
            SOFTWARE,
            id="code-host",
        ),
        pytest.param(
            "Doe, J. (2020). Fast graphs. Nature, 5, 1-2. Code: https://github.com/doe/graphs",
            {"title": "Fast graphs", "venue": "Nature", "url": "https://github.com/doe/graphs"},
            PAPER,
            id="paper-linking-its-code",
        ),
        pytest.param(
            "Vaswani A. et al. Attention is all you need. NeurIPS 2017. "
            "[Online]. Available: https://papers.nips.cc/paper/7181",
            {"url": "https://papers.nips.cc/paper/7181"},
            PAPER,
            id="scholarly-link",
        ),
    ],
)
def test_kind_of_a_reference_taken_from_text(
    raw: str, fields: dict[str, object], expected: tuple[Kind, bool, bool]
) -> None:
    result = classify(printed(raw, **fields))
    assert (result.kind, result.checkable, result.low_coverage) == expected


def test_identifiers_make_a_printed_reference_checkable_whatever_it_mentions() -> None:
    thesis_on_arxiv = printed("J. Doe. My PhD thesis. arXiv:2101.00001.", arxiv_id="2101.00001")
    assert classify(thesis_on_arxiv) == Classification(
        Kind.PAPER, checkable=True, low_coverage=False, reason=None
    )
    book_with_doi = printed(
        "Bishop, C. M. (2006). Pattern recognition and machine learning. Springer.",
        doi="10.1007/978-0-387-45528-0",
    )
    assert classify(book_with_doi).kind is Kind.BOOK


def test_malformed_links_do_not_raise() -> None:
    assert kind_of("@misc{a, title = {T}, url = {http://[broken}}") == WEB


@pytest.mark.parametrize(
    ("raw", "fields"),
    [
        pytest.param(
            "P. Giannozzi et al., J. Phys.: Condens. Matter 21, 395502 (2009), "
            "http://www.quantum-espresso.org",
            {"url": "http://www.quantum-espresso.org"},
            id="project-link",
        ),
        pytest.param(
            "Giannozzi P et al 2009 J. Phys.: Condens. Matter 21 395502 "
            "URL http://stacks.iop.org/0953-8984/21/i=39/a=395502",
            {"url": "http://stacks.iop.org/0953-8984/21/i=39/a=395502"},
            id="publisher-link",
        ),
        pytest.param(
            "K. S. Novoselov et al., Science 306, 666 (2004). Accessed 3 May 2020.",
            {},
            id="access-date",
        ),
        pytest.param(
            "A. Author and B. Author, Springer Proc. Phys. 151, 123 (2014).",
            {},
            id="publisher-in-journal-name",
        ),
    ],
)
def test_a_journal_article_printed_without_a_title_is_a_checkable_paper(
    raw: str, fields: dict[str, object]
) -> None:
    # Journal, volume and page say it is a published article, whatever link or note follows:
    # searching for it must not be skipped as for a web page, nor its absence blamed on
    # coverage as for a book.
    assert classify(printed(raw, **fields)) == Classification(
        Kind.PAPER, checkable=True, low_coverage=False, reason=None
    )


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            "R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and T. Piran "
            "(North-Holland, Amsterdam, 1983), p. 321.",
            id="aps",
        ),
        pytest.param(
            "R. W. P. Drever, The Detection of Gravitational Waves, edited by D. G. Blair "
            "(Cambridge University Press, Cambridge, England, 1991).",
            id="no-in",
        ),
        pytest.param(
            "C. Ochsenfeld, J. Kussmann and D. S. Lambrecht, in Reviews in Computational "
            "Chemistry, John Wiley & Sons, Inc., 2007, pp. 1–82.",
            id="rsc",
        ),
    ],
)
def test_a_chapter_printed_without_its_own_title_is_a_chapter_with_low_coverage(
    raw: str,
) -> None:
    # No chapter title is printed, so a search can rarely find the chapter: not finding it says
    # little about whether it exists.
    assert classify(printed(raw)) == Classification(
        Kind.CHAPTER,
        checkable=True,
        low_coverage=True,
        reason="Book chapters are often missing from the databases searched.",
    )


def test_a_chapter_read_by_another_parser_with_a_title_is_left_alone() -> None:
    raw = (
        "R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and T. Piran "
        "(North-Holland, Amsterdam, 1983), p. 321."
    )
    assert classify(printed(raw, title="Interferometric detectors")).kind is Kind.PAPER
