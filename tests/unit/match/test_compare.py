from __future__ import annotations

from typing import Any

import pytest
from unit.match.factories import people, person, ref, work

from citevet.match.compare import ArxivCheck, DoiCheck, compare
from citevet.models import FieldName, Issue, Reference, Severity, Work, WorkType

MAJOR = Severity.MAJOR
MINOR = Severity.MINOR
TITLE = FieldName.TITLE
AUTHORS = FieldName.AUTHORS
YEAR = FieldName.YEAR
VENUE = FieldName.VENUE
DOI = FieldName.DOI
ARXIV = FieldName.ARXIV_ID
VOLUME = FieldName.VOLUME
PAGES = FieldName.PAGES

TRANSFORMER_AUTHORS = people(
    "Ashish Vaswani",
    "Noam Shazeer",
    "Niki Parmar",
    "Jakob Uszkoreit",
    "Llion Jones",
    "Aidan N. Gomez",
    "Łukasz Kaiser",
    "Illia Polosukhin",
)
TRANSFORMER = work(
    "Attention Is All You Need",
    authors=TRANSFORMER_AUTHORS,
    year=2017,
    venue="Advances in Neural Information Processing Systems 30",
    volume="30",
    pages="5998-6008",
    type=WorkType.PROCEEDINGS,
)
RESNET = work(
    "Deep Residual Learning for Image Recognition",
    authors=people("Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"),
    year=2016,
    venue="2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)",
    doi="10.1109/cvpr.2016.90",
    arxiv_id="1512.03385",
    type=WorkType.PROCEEDINGS,
)
DEEP_LEARNING_REVIEW = work(
    "Deep learning",
    authors=people("Yann LeCun", "Yoshua Bengio", "Geoffrey Hinton"),
    year=2015,
    venue="Nature",
    doi="10.1038/nature14539",
)
VGG = work(
    "Very Deep Convolutional Networks for Large-Scale Image Recognition",
    source="arxiv",
    id="1409.1556",
    authors=people("Karen Simonyan", "Andrew Zisserman"),
    year=2014,
    arxiv_id="1409.1556",
    type=WorkType.PREPRINT,
)


def _transformer(title: str = "Attention is all you need", **fields: Any) -> Reference:
    values: dict[str, Any] = {
        "authors": people("Ashish Vaswani", "Noam Shazeer"),
        "authors_truncated": True,
        "year": 2017,
        "venue": "NIPS",
        "volume": "30",
        "pages": "5998--6008",
    }
    values.update(fields)
    return ref(title, **values)


def _resnet(
    title: str = "Deep residual learning for image recognition", **fields: Any
) -> Reference:
    values: dict[str, Any] = {
        "authors": people("Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"),
        "year": 2016,
        "venue": "CVPR",
        "doi": "10.1109/cvpr.2016.90",
    }
    values.update(fields)
    return ref(title, **values)


def _faster_rcnn(**fields: Any) -> Reference:
    values: dict[str, Any] = {
        "authors": people("Shaoqing Ren", "Kaiming He", "Ross Girshick", "Jian Sun"),
        "year": 2015,
        "venue": "Advances in Neural Information Processing Systems",
        "entry_type": "inproceedings",
    }
    values.update(fields)
    return ref(
        "Faster R-CNN: Towards real-time object detection with region proposal networks", **values
    )


FASTER_RCNN_JOURNAL = work(
    "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks",
    authors=people("Shaoqing Ren", "Kaiming He", "Ross Girshick", "Jian Sun"),
    year=2017,
    venue="IEEE Transactions on Pattern Analysis and Machine Intelligence",
    doi="10.1109/tpami.2016.2577031",
    type=WorkType.ARTICLE,
)


def _summary(issues: list[Issue]) -> list[tuple[FieldName, Severity]]:
    return [(issue.field, issue.severity) for issue in issues]


@pytest.mark.parametrize(
    ("cited", "record", "options", "expected"),
    [
        pytest.param(_transformer(), TRANSFORMER, {}, [], id="clean"),
        # Title
        pytest.param(
            _transformer("Attention is all you nead"),
            TRANSFORMER,
            {},
            [(TITLE, MINOR)],
            id="title-typo",
        ),
        pytest.param(
            _resnet("Deep residual networks for visual recognition"),
            RESNET,
            {},
            [(TITLE, MAJOR)],
            id="title-of-something-else-behind-a-right-doi",
        ),
        pytest.param(
            ref(
                "The Art of Computer Programming, Volume 1",
                authors=people("Donald Knuth"),
                year=1997,
                entry_type="book",
            ),
            work(
                "Art of Computer Programming: Fundamental Algorithms",
                authors=people("Donald E. Knuth"),
                year=1997,
                type=WorkType.BOOK,
            ),
            {},
            [(TITLE, MINOR)],
            id="book-title-varies-by-catalogue",
        ),
        # Authors
        pytest.param(
            _transformer(authors=people("Jane Doe", "Noam Shazeer")),
            TRANSFORMER,
            {},
            [(AUTHORS, MAJOR)],
            id="first-author-absent",
        ),
        pytest.param(
            _transformer(authors=people("Noam Shazeer", "Ashish Vaswani")),
            TRANSFORMER,
            {},
            [(AUTHORS, MINOR)],
            id="author-order",
        ),
        pytest.param(
            _transformer(authors=people("Ashish Vaswani", "Jane Doe", "John Roe")),
            TRANSFORMER,
            {},
            [(AUTHORS, MAJOR)],
            id="two-others-absent",
        ),
        pytest.param(
            _transformer(authors=people("Ashish Vaswani", "Jane Doe")),
            TRANSFORMER,
            {},
            [(AUTHORS, MAJOR)],
            id="one-absent-from-short-list",
        ),
        pytest.param(
            _transformer(
                authors=people(
                    "Ashish Vaswani",
                    "Noam Shazeer",
                    "Niki Parmar",
                    "Jakob Uszkoreit",
                    "Llion Jones",
                    "Jane Doe",
                )
            ),
            TRANSFORMER,
            {},
            [(AUTHORS, MINOR)],
            id="one-absent-from-long-list",
        ),
        pytest.param(
            _transformer(authors_truncated=False),
            TRANSFORMER,
            {},
            [(AUTHORS, MINOR)],
            id="record-has-more-authors",
        ),
        pytest.param(
            _transformer(
                authors=[*people("Ashish Vaswani"), person("others")], authors_truncated=False
            ),
            TRANSFORMER,
            {},
            [],
            id="and-others-entry",
        ),
        pytest.param(
            _transformer(authors=people("S. Vaswani", "Noam Shazeer")),
            TRANSFORMER,
            {},
            [(AUTHORS, MINOR)],
            id="first-author-initial-differs",
        ),
        pytest.param(
            _transformer(authors=people("Ashish Vaswani", "Noam Shazeer", "S. Parmar")),
            TRANSFORMER,
            {},
            [(AUTHORS, MINOR)],
            id="other-author-initial-differs",
        ),
        pytest.param(
            ref(
                "Observation of a new particle in the search for the Standard Model Higgs boson "
                "with the ATLAS detector at the LHC",
                authors=[person("ATLAS Collaboration")],
                year=2012,
            ),
            work(
                "Observation of a new particle in the search for the Standard Model Higgs boson "
                "with the ATLAS detector at the LHC",
                authors=people("G. Aad", "T. Abajyan", "B. Abbott"),
                year=2012,
            ),
            {},
            [(AUTHORS, MINOR)],
            id="group-author-not-in-record",
        ),
        pytest.param(
            ref("GPT-4 technical report", authors=people("Josh Achiam"), authors_truncated=True),
            work("GPT-4 Technical Report", authors=[person("OpenAI")], year=2023),
            {},
            [(AUTHORS, MINOR)],
            id="record-credited-to-a-group",
        ),
        pytest.param(
            _transformer(authors=people("Ashish Vaswani", "Jane Doe", "John Roe")),
            TRANSFORMER.model_copy(
                update={
                    "authors": [*TRANSFORMER_AUTHORS, *people(*[f"A. N{i}" for i in range(100)])]
                }
            ),
            {},
            [(AUTHORS, MINOR)],
            id="long-record-may-be-cut-off",
        ),
        pytest.param(
            _resnet(authors=people("Kaiming He", "Xiangyu Zhang")),
            RESNET.model_copy(
                update={"authors": [person("Kaiming", "He"), person("Xiangyu", "Zhang")]}
            ),
            {},
            [],
            id="given-family-swapped-in-record",
        ),
        # Year
        pytest.param(
            _transformer(year=2018), TRANSFORMER, {}, [(YEAR, MINOR)], id="year-off-by-one"
        ),
        pytest.param(
            ref(
                "Adam: A method for stochastic optimization",
                authors=people("Diederik P. Kingma", "Jimmy Ba"),
                year=2014,
                arxiv_id="1412.6980",
            ),
            work(
                "Adam: A Method for Stochastic Optimization",
                authors=people("Diederik P. Kingma", "Jimmy Ba"),
                year=2015,
                venue="International Conference on Learning Representations",
            ),
            {},
            [],
            id="arxiv-id-year",
        ),
        pytest.param(
            ref(
                "The elements of statistical learning",
                authors=people("Trevor Hastie", "Robert Tibshirani", "Jerome Friedman"),
                year=2017,
                entry_type="book",
            ),
            work(
                "The Elements of Statistical Learning",
                authors=people("Trevor Hastie", "Robert Tibshirani", "Jerome Friedman"),
                year=2009,
                years=[2001, 2009],
                type=WorkType.BOOK,
            ),
            {},
            [(YEAR, MINOR)],
            id="book-reprint",
        ),
        pytest.param(
            _resnet(year=2013),
            RESNET,
            {},
            [(YEAR, MAJOR)],
            id="year-far-off",
        ),
        pytest.param(
            _resnet(year=2013),
            RESNET,
            {"versions": [RESNET.model_copy(update={"year": 2013, "venue": None})]},
            [],
            id="year-of-another-version",
        ),
        pytest.param(
            _resnet(year=2013, venue="arXiv preprint", doi=None),
            RESNET,
            {},
            [(YEAR, MINOR)],
            id="preprint-cited-published-found",
        ),
        pytest.param(
            _resnet(year=2018, venue=None, doi=None),
            VGG.model_copy(update={"title": RESNET.title, "authors": RESNET.authors, "year": 2015}),
            {},
            [(YEAR, MINOR)],
            id="published-year-cited-preprint-found",
        ),
        pytest.param(
            _resnet(year=2005, venue="arXiv preprint", doi=None),
            RESNET,
            {},
            [(YEAR, MAJOR)],
            id="preprint-explanation-has-limits",
        ),
        pytest.param(
            _faster_rcnn(),
            FASTER_RCNN_JOURNAL,
            {},
            [(YEAR, MINOR), (VENUE, MINOR)],
            id="conference-paper-journal-version-found",
        ),
        # Venue
        pytest.param(
            _transformer(venue="arXiv preprint arXiv:1706.03762"),
            TRANSFORMER,
            {},
            [],
            id="preprint",
        ),
        pytest.param(
            _transformer(venue="ICML"), TRANSFORMER, {}, [(VENUE, MAJOR)], id="other-known-venue"
        ),
        pytest.param(
            _transformer(venue="ICML"),
            TRANSFORMER,
            {"versions": [TRANSFORMER.model_copy(update={"venue": "arXiv"})]},
            [(VENUE, MAJOR)],
            id="versions-at-other-venues-do-not-help",
        ),
        pytest.param(
            _transformer(venue="NeurIPS"),
            TRANSFORMER.model_copy(
                update={"venue": "International Conference on Machine Learning"}
            ),
            {"versions": [TRANSFORMER]},
            [],
            id="version-at-the-cited-venue",
        ),
        pytest.param(
            _transformer(venue="Journal of Foo Studies"),
            TRANSFORMER,
            {},
            [(VENUE, MINOR)],
            id="unknown-venue",
        ),
        pytest.param(_transformer(venue=None), TRANSFORMER, {}, [], id="no-cited-venue"),
        # DOI
        pytest.param(_resnet(), RESNET, {}, [], id="same-doi"),
        pytest.param(
            _resnet(doi="10.1101/2020.01.01.000001"),
            RESNET.model_copy(update={"doi": None}),
            {},
            [],
            id="record-without-doi",
        ),
        pytest.param(
            _resnet(doi="10.48550/arxiv.1512.03385"), RESNET, {}, [], id="arxiv-doi-of-the-paper"
        ),
        pytest.param(
            _resnet(doi="10.1109/journal.2017.1", venue=None),
            RESNET.model_copy(
                update={
                    "doi": "10.48550/arxiv.1512.03385",
                    "published_doi": "10.1109/journal.2017.1",
                }
            ),
            {},
            [],
            id="published-doi-of-a-preprint",
        ),
        pytest.param(
            _resnet(doi="10.1109/journal.2017.1"),
            RESNET,
            {"versions": [RESNET.model_copy(update={"doi": "10.1109/journal.2017.1"})]},
            [],
            id="doi-of-another-version",
        ),
        pytest.param(
            _resnet(doi="10.1234/nonexistent"),
            RESNET,
            {"doi_check": DoiCheck("10.1234/nonexistent", registered=False)},
            [(DOI, MAJOR)],
            id="doi-not-registered",
        ),
        pytest.param(
            _resnet(doi="10.1038/nature14539"),
            RESNET,
            {"doi_check": DoiCheck("10.1038/nature14539", True, DEEP_LEARNING_REVIEW)},
            [(DOI, MAJOR)],
            id="doi-of-another-work",
        ),
        pytest.param(
            _resnet(doi="10.1109/cvpr.2016.90.x"),
            RESNET,
            {},
            [(DOI, MAJOR)],
            id="doi-differs",
        ),
        pytest.param(
            _resnet(doi="10.1109/cvpr.2016.90.x"),
            RESNET,
            {"doi_check": DoiCheck("10.1109/cvpr.2016.90.x", registered=True)},
            [(DOI, MINOR)],
            id="doi-differs-registered-but-its-record-unread",
        ),
        pytest.param(
            _resnet(doi="10.1109/cvpr.2016.90.x"),
            RESNET,
            {"doi_check": DoiCheck("10.1109/cvpr.2016.90.x")},
            [(DOI, MINOR)],
            id="doi-differs-nothing-known-about-it",
        ),
        pytest.param(
            _faster_rcnn(doi="10.5555/2969239.2969250"),
            FASTER_RCNN_JOURNAL,
            {
                "doi_check": DoiCheck(
                    "10.5555/2969239.2969250",
                    True,
                    FASTER_RCNN_JOURNAL.model_copy(
                        update={
                            "doi": "10.5555/2969239.2969250",
                            "year": 2015,
                            "venue": "NIPS'15",
                            "type": WorkType.PROCEEDINGS,
                        }
                    ),
                )
            },
            [(YEAR, MINOR), (VENUE, MINOR)],
            id="doi-of-the-conference-version",
        ),
        # arXiv id
        pytest.param(_resnet(arxiv_id="1512.03385"), RESNET, {}, [], id="same-arxiv-id"),
        pytest.param(
            _resnet(arxiv_id="1512.03385"),
            RESNET.model_copy(
                update={
                    "arxiv_id": None,
                    "doi": "10.48550/arxiv.1512.03385",
                    "type": WorkType.PREPRINT,
                    "venue": "arXiv",
                }
            ),
            {},
            [(DOI, MINOR)],
            id="arxiv-id-from-preprint-record-doi",
        ),
        pytest.param(
            _resnet(doi="10.48550/arxiv.1512.03385"),
            RESNET.model_copy(update={"arxiv_id": None}),
            {},
            [(DOI, MINOR)],
            id="preprint-doi-cited-published-record",
        ),
        pytest.param(
            _resnet(doi="10.48550/arxiv.1409.1556"),
            RESNET,
            {},
            [(DOI, MAJOR)],
            id="preprint-doi-of-another-paper",
        ),
        pytest.param(
            _resnet(arxiv_id="2501.99999"),
            RESNET,
            {"arxiv_check": ArxivCheck("2501.99999", exists=False)},
            [(ARXIV, MAJOR)],
            id="arxiv-id-does-not-exist",
        ),
        pytest.param(
            _resnet(arxiv_id="1409.1556"),
            RESNET,
            {"arxiv_check": ArxivCheck("1409.1556", VGG, True)},
            [(ARXIV, MAJOR)],
            id="arxiv-id-of-another-paper",
        ),
        pytest.param(
            _resnet(arxiv_id="1512.03384"), RESNET, {}, [(ARXIV, MAJOR)], id="arxiv-differs"
        ),
        pytest.param(
            _resnet(arxiv_id="1512.03385"),
            RESNET.model_copy(update={"arxiv_id": None}),
            {},
            [],
            id="record-without-arxiv-id",
        ),
    ],
)
def test_compare(
    cited: Reference,
    record: Work,
    options: dict[str, Any],
    expected: list[tuple[FieldName, Severity]],
) -> None:
    assert _summary(compare(cited, record, **options)) == expected


@pytest.mark.parametrize(
    ("cited", "found", "same"),
    [
        ("5998--6008", "5998-6008", True),
        ("pp. 436–444", "436-444", True),
        ("123", "123-130", True),
        ("123-30", "123-130", True),
        ("e1003456", "E1003456", True),
        ("061102", "61102", True),
        ("5998-6008", "6000-6010", False),
        ("123-130", "123-131", False),
    ],
)
def test_pages(cited: str, found: str, same: bool) -> None:
    issues = compare(_transformer(pages=cited), TRANSFORMER.model_copy(update={"pages": found}))
    assert _summary(issues) == ([] if same else [(PAGES, MINOR)])


@pytest.mark.parametrize(
    ("cited", "found", "same"),
    [("30", "30", True), ("Vol. 30", "30", True), ("030", "30", True), ("30", "31", False)],
)
def test_volume(cited: str, found: str, same: bool) -> None:
    issues = compare(_transformer(volume=cited), TRANSFORMER.model_copy(update={"volume": found}))
    assert _summary(issues) == ([] if same else [(VOLUME, MINOR)])


def _messages(cited: Reference, record: Work, **options: Any) -> list[str]:
    return [issue.message for issue in compare(cited, record, **options)]


def test_messages_are_short_and_factual() -> None:
    assert _messages(_transformer("Attention is all you nead"), TRANSFORMER) == [
        "Title differs slightly"
    ]
    assert _messages(_transformer(authors=people("Jane Doe")), TRANSFORMER) == [
        "First author Jane Doe is not in the record's author list"
    ]
    assert _messages(
        _transformer(authors=people("Noam Shazeer", "Ashish Vaswani")), TRANSFORMER
    ) == ["Author order differs: Noam Shazeer is author 2 in the record"]
    assert _messages(_transformer(authors_truncated=False), TRANSFORMER) == [
        "The citation lists 2 of the record's 8 authors"
    ]
    assert _messages(_transformer(venue="ICML"), TRANSFORMER) == [
        "Venue differs: cited ICML, record NeurIPS"
    ]
    without_preprint = RESNET.model_copy(update={"arxiv_id": None})
    assert _messages(_resnet(year=2013), without_preprint) == [
        "Year differs: cited 2013, record 2016"
    ]
    # The arXiv id dates the preprint, so the closest known year of the work is 2015.
    assert _messages(_resnet(year=2013), RESNET) == ["Year differs: cited 2013, record 2015"]
    book = work("Deep Learning", authors=people("Ian Goodfellow"), year=2016, type=WorkType.BOOK)
    cited_book = ref("Deep learning", authors=people("Ian Goodfellow"), year=2019)
    assert _messages(cited_book, book) == [
        "Year differs: cited 2019, record 2016 (books are often reprinted)"
    ]
    check = DoiCheck("10.1038/nature14539", True, DEEP_LEARNING_REVIEW)
    assert _messages(_resnet(doi="10.1038/nature14539"), RESNET, doi_check=check) == [
        "DOI 10.1038/nature14539 belongs to another work: Deep learning"
    ]
    assert _messages(
        _resnet(doi="10.1234/nonexistent"),
        RESNET,
        doi_check=DoiCheck("10.1234/nonexistent", registered=False),
    ) == ["DOI 10.1234/nonexistent is not registered"]


def test_unread_doi_is_reported_as_possibly_another_version() -> None:
    cited = "10.1109/cvpr.2016.90.x"
    check = DoiCheck(cited, registered=True)
    [issue] = compare(_resnet(doi=cited), RESNET, doi_check=check)
    assert (issue.severity, issue.cited, issue.found) == (MINOR, cited, RESNET.doi)
    assert issue.message == (
        "DOI differs from the record's (10.1109/cvpr.2016.90); the cited DOI's record couldn't "
        "be read, so it may belong to another version"
    )


def test_umlauts_spelled_out_by_the_citation_are_not_author_issues() -> None:
    # Müller, Mika, Rätsch, Tsuda and Schölkopf (2001), as often cited without umlauts.
    record = work(
        "An introduction to kernel-based learning algorithms",
        authors=people("K.-R. Müller", "S. Mika", "G. Rätsch", "K. Tsuda", "B. Schölkopf"),
        year=2001,
        venue="IEEE Transactions on Neural Networks",
        volume="12",
        pages="181-201",
        doi="10.1109/72.914517",
        type=WorkType.ARTICLE,
    )
    cited = ref(
        "An introduction to kernel-based learning algorithms",
        authors=people("Mueller, K.-R.", "Mika, S.", "Raetsch, G.", "Tsuda, K.", "Schoelkopf, B."),
        year=2001,
        venue="IEEE Transactions on Neural Networks",
        volume="12",
        pages="181--201",
        doi="10.1109/72.914517",
    )
    assert compare(cited, record) == []


def test_issues_carry_cited_and_found_values() -> None:
    [issue] = compare(_resnet(year=2013), RESNET.model_copy(update={"arxiv_id": None}))
    assert (issue.cited, issue.found) == ("2013", "2016")
    [issue] = compare(_transformer(venue="ICML"), TRANSFORMER)
    assert (issue.cited, issue.found) == ("ICML", TRANSFORMER.venue)


def test_wording_stays_neutral() -> None:
    cases = [
        (
            _transformer(authors=people("Jane Doe", "John Roe"), venue="ICML", year=2011),
            TRANSFORMER,
        ),
        (_resnet("Deep residual networks", doi="10.1234/x", arxiv_id="2501.99999"), RESNET),
    ]
    options: dict[str, Any] = {
        "doi_check": DoiCheck("10.1234/x", registered=False),
        "arxiv_check": ArxivCheck("2501.99999", exists=False),
    }
    messages = [
        message.lower()
        for cited, record in cases
        for message in _messages(cited, record, **options)
    ]
    assert len(messages) >= 6
    assert not any(
        word in message for message in messages for word in ("fake", "fabricat", "bogus")
    )


# --- author lists that records shorten, and invented given names ------------------------------


def test_record_listing_fewer_authors_is_not_a_major_issue() -> None:
    belskaya = people("I. N. Belskaya", "V. G. Shevchenko")
    cited = ref("Opposition effect of asteroids", authors=belskaya)
    record = work("Opposition Effect of Asteroids", authors=people("I. N. Belskaya"), year=2000)
    severities = {issue.severity for issue in compare(cited, record)}
    assert Severity.MAJOR not in severities


def test_contributors_appended_after_the_record_authors_are_minor() -> None:
    names = [f"Author{i} A." for i in range(1, 6)]
    extras = [f"Investigator{i} B." for i in range(1, 30)]
    cited = ref("A randomized trial of something", authors=people(*names, *extras))
    record = work("A randomized trial of something", authors=people(*names), year=2016)
    assert all(issue.severity is Severity.MINOR for issue in compare(cited, record))


def test_wrong_names_inside_the_list_are_still_major() -> None:
    cited = ref(
        "Plug and play language models",
        authors=people("Sumanth Dathathri", "Maria Garcia", "Andrea Madotto", "John Smith"),
    )
    record = work(
        "Plug and play language models",
        authors=people("Sumanth Dathathri", "Andrea Madotto", "Janice Lan", "Jane Hung"),
        year=2020,
    )
    assert (FieldName.AUTHORS, Severity.MAJOR) in _summary(compare(cited, record))


@pytest.mark.parametrize(
    "record_authors",
    [
        pytest.param(
            [person("Gertsenshteǐn", "M. E."), person("Пустовойт", "В. И.")], id="cyrillic"
        ),
        pytest.param([person("Пустовойт", "В. И."), person("Gertsenshteǐn", "M. E.")], id="first"),
        pytest.param([person("格尔岑什坦"), person("普斯托沃伊特")], id="chinese"),
    ],
)
def test_names_written_in_another_script_contradict_no_cited_author(
    record_authors: list[Any],
) -> None:
    cited = ref(
        None,
        raw="M. E. Gertsenshtein and V. I. Pustovoit, Sov. Phys. JETP 16, 433 (1962).",
        authors=people("M. E. Gertsenshtein", "V. I. Pustovoit"),
    )
    record = work("On the Detection of Low Frequency Gravitational Waves", authors=record_authors)
    issues = [issue for issue in compare(cited, record) if issue.field is FieldName.AUTHORS]
    assert issues
    assert all(issue.severity is Severity.MINOR for issue in issues)


def test_a_wrong_name_in_the_citation_is_major_when_both_use_the_latin_script() -> None:
    cited = ref(None, raw="x", authors=people("M. E. Gertsenshtein", "J. Smith"))
    record = work("A record", authors=people("M. E. Gertsenshtein", "V. I. Pustovoit"))
    assert (FieldName.AUTHORS, Severity.MAJOR) in _summary(compare(cited, record))


def test_invented_given_names_on_several_authors_are_major() -> None:
    cited = ref(
        "Plug and play language models: a simple approach to controlled text generation",
        authors=people("Prakhar Dathathri", "Andrea Madotto", "Zhaojiang Lan", "Jason Liu"),
    )
    record = work(
        "Plug and Play Language Models: A Simple Approach to Controlled Text Generation",
        authors=people("Sumanth Dathathri", "Andrea Madotto", "Janice Lan", "Rosanne Liu"),
        year=2020,
    )
    issues = compare(cited, record)
    assert (FieldName.AUTHORS, Severity.MAJOR) in _summary(issues)
    assert any("Given names differ" in issue.message for issue in issues)


def test_one_different_given_name_stays_minor() -> None:
    cited = ref("Deep residual learning", authors=people("Bill He", "Xiangyu Zhang"))
    authors = people("Kaiming He", "Xiangyu Zhang")
    record = work("Deep residual learning", authors=authors, year=2016)
    assert all(issue.severity is Severity.MINOR for issue in compare(cited, record))


def test_appended_names_sharing_family_names_with_authors_stay_minor() -> None:
    authors = people("Martin Reck", "Delvys Rodriguez-Abreu", "Andrew G. Robinson", "Rina Hui")
    appended = people("A. Robinson", "R. Hui", "K. Reck", "J. Smith")
    cited = ref("Pembrolizumab versus chemotherapy", authors=[*authors, *appended])
    record = work("Pembrolizumab versus Chemotherapy", authors=authors, year=2016)
    assert all(issue.severity is Severity.MINOR for issue in compare(cited, record))
