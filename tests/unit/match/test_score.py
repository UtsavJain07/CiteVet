from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st
from unit.match.factories import people, person, ref, work

from citevet.match.score import (
    DEFAULT,
    Thresholds,
    is_correction_notice,
    reference_title_similarity,
    title_similarity,
    verify,
)
from citevet.models import Reference, Work, WorkType

TRANSFORMER_AUTHORS = people(
    "Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit", "Llion Jones"
)
TRANSFORMER = work(
    "Attention Is All You Need",
    authors=TRANSFORMER_AUTHORS,
    year=2017,
    venue="Advances in Neural Information Processing Systems 30",
    type=WorkType.PROCEEDINGS,
)
RESNET_AUTHORS = people("Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun")
RESNET = work(
    "Deep Residual Learning for Image Recognition",
    authors=RESNET_AUTHORS,
    year=2016,
    doi="10.1109/cvpr.2016.90",
    type=WorkType.PROCEEDINGS,
)
VGG = work(
    "Very Deep Convolutional Networks for Large-Scale Image Recognition",
    authors=people("Karen Simonyan", "Andrew Zisserman"),
    year=2015,
)
DEEP_LEARNING_REVIEW = work(
    "Deep learning",
    authors=people("Yann LeCun", "Yoshua Bengio", "Geoffrey Hinton"),
    year=2015,
    venue="Nature",
    doi="10.1038/nature14539",
)
DEEP_LEARNING_BOOK = work(
    "Deep Learning",
    authors=people("Ian Goodfellow", "Yoshua Bengio", "Aaron Courville"),
    year=2016,
    type=WorkType.BOOK,
)
HIGGS_TITLE = (
    "Observation of a new particle in the search for the Standard Model Higgs boson with the "
    "ATLAS detector at the LHC"
)
HIGGS = work(HIGGS_TITLE, authors=people("G. Aad", "T. Abajyan", "B. Abbott"), year=2012)
ESL = work(
    "The Elements of Statistical Learning",
    subtitle="Data Mining, Inference, and Prediction",
    authors=people("Trevor Hastie", "Robert Tibshirani", "Jerome Friedman"),
    year=2009,
    years=[2001, 2009],
    type=WorkType.BOOK,
)
WAKEFIELD_TITLE = (
    "Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive developmental "
    "disorder in children"
)
DROPOUT = work(
    "Dropout: A Simple Way to Prevent Neural Networks from Overfitting",
    authors=people("Nitish Srivastava", "Geoffrey Hinton", "Alex Krizhevsky"),
    year=2014,
)


@pytest.mark.parametrize(
    ("cited", "found", "low", "high"),
    [
        pytest.param(
            "Attention is all you need", "Attention Is All You Need.", 100, 100, id="same"
        ),
        pytest.param(
            WAKEFIELD_TITLE, f"RETRACTED: {WAKEFIELD_TITLE}", 100, 100, id="retracted-prefix"
        ),
        pytest.param("The elements of statistical learning", ESL, 100, 100, id="title-only"),
        pytest.param(
            "The Elements of Statistical Learning: Data Mining, Inference, and Prediction",
            ESL,
            100,
            100,
            id="title-and-subtitle",
        ),
        pytest.param(
            "The elements of statistical learning",
            "The Elements of Statistical Learning: Data Mining, Inference, and Prediction",
            100,
            100,
            id="subtitle-missing-from-citation",
        ),
        pytest.param(
            "Elements of statistical learning",
            "The Elements of Statistical Learning: Data Mining, Inference, and Prediction",
            97,
            100,
            id="leading-article-and-subtitle-missing",
        ),
        pytest.param(
            "Batch normalisation: accelerating deep network training by reducing internal "
            "covariate shift",
            "Batch Normalization: Accelerating Deep Network Training by Reducing Internal "
            "Covariate Shift",
            97,
            100,
            id="british-spelling",
        ),
        pytest.param(
            "ImageNet classification with deep CNNs",
            "ImageNet Classification with Deep Convolutional Neural Networks",
            90,
            97,
            id="abbreviated",
        ),
        pytest.param(
            "Generative adversarial nets",
            "Generative adversarial networks",
            90,
            97,
            id="same-authors-later-paper",
        ),
        pytest.param(
            "Deep residual learning for image recognition",
            "Erratum: Deep residual learning for image recognition",
            0,
            97,
            id="erratum-not-identical",
        ),
        pytest.param(
            "Attention is all you need for image recognition at scale",
            "Attention Is All You Need",
            0,
            90,
            id="title-extended-with-another",
        ),
        pytest.param(
            "Deep residual networks for large-scale image recognition",
            RESNET,
            0,
            90,
            id="spliced-title-first-half",
        ),
        pytest.param(
            "Deep residual networks for large-scale image recognition",
            VGG,
            0,
            90,
            id="spliced-title-second-half",
        ),
        pytest.param("Deep learning", "Deep learning: a critical appraisal", 0, 90, id="generic"),
        pytest.param(
            "Deep learning: a critical appraisal", "Deep learning", 0, 90, id="generic-rev"
        ),
        pytest.param(
            "Learning with Kernels: Support Vector Machines, Regularization, Optimization, and "
            "Beyond",
            "Learning with Kernels",
            100,
            100,
            id="record-without-the-cited-subtitle",
        ),
        pytest.param(
            "Learning with kernels – support vector machines, regularization, optimization, "
            "and beyond",
            "Learning with Kernels",
            100,
            100,
            id="record-without-the-cited-subtitle-after-a-dash",
        ),
        pytest.param(
            "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
            "BERT",
            0,
            90,
            id="one-word-main-title-is-not-the-work",
        ),
        pytest.param(
            "Faster R-CNN: Towards real-time object detection with region proposal networks",
            "Faster R-CNN",
            0,
            90,
            id="two-word-main-title-is-not-the-work",
        ),
        pytest.param("", "Deep learning", 0, 0, id="empty"),
        pytest.param("Deep learning", work(None), 0, 0, id="record-without-title"),
    ],
)
def test_title_similarity(cited: str, found: str | Work, low: float, high: float) -> None:
    assert low <= title_similarity(cited, found) <= high


@given(st.text(max_size=60), st.text(max_size=60))
def test_title_similarity_is_bounded(a: str, b: str) -> None:
    assert 0 <= title_similarity(a, b) <= 100


def test_biblatex_subtitle_field_is_used() -> None:
    cited = ref(
        "Learning with Kernels",
        fields={"subtitle": "Support Vector Machines, Regularization, Optimization, and Beyond"},
    )
    record = work(
        "Learning with kernels: support vector machines, regularization, optimization, and beyond"
    )
    assert reference_title_similarity(cited, record) == 100


@pytest.mark.parametrize(
    "title",
    [
        "Erratum: Deep residual learning for image recognition",
        "Erratum to: A study of sleep",
        "Errata for “A study of sleep”",
        "Corrigendum to “A study of sleep” [J. Sleep Res. 12 (2019) 1–10]",
        "Correction to: A study of sleep",
        "Correction: A study of sleep",
        "Correction for Smith et al., A study of sleep",
        "Correction",
        "Author Correction: A study of sleep",
        "Publisher Correction: A study of sleep",
        "Retraction Note: A study of sleep",
        "Retraction notice to “A study of sleep”",
        "Retraction: A study of sleep",
        "Notice of Retraction: A study of sleep",
        "Reply to: Comment on ‘A study of sleep’",
        "Reply to Smith et al.: Sleep is still important",
        "Authors’ reply",
        "Response to comment on “A study of sleep”",
        "Comment on “A study of sleep”",
        "Comments on A study of sleep",
        "Addendum: A study of sleep",
        "Expression of concern: A study of sleep",
        "Editorial Expression of Concern: A study of sleep",
    ],
)
def test_correction_notices(title: str) -> None:
    assert is_correction_notice(title)


@pytest.mark.parametrize(
    "title",
    [
        f"RETRACTED: {WAKEFIELD_TITLE}",
        "RETRACTED ARTICLE: A study of sleep",
        "Correction of motion artefacts in brain MRI",
        "Commentary as a genre",
        "Responsive web design",
        "Erratic behaviour of gradient descent",
        "A reply-based dialogue model",
        "Deep residual learning for image recognition",
        "",
        None,
    ],
)
def test_not_correction_notices(title: str | None) -> None:
    assert not is_correction_notice(title)


def _vaswani_et_al(title: str = "Attention is all you need", **fields: object) -> Reference:
    return ref(
        title,
        authors=people("A. Vaswani"),
        authors_truncated=True,
        year=2017,
        venue="NIPS",
        **fields,
    )


@pytest.mark.parametrize(
    ("cited", "record", "accepted", "author_match"),
    [
        pytest.param(_vaswani_et_al(), TRANSFORMER, True, True, id="first-author-et-al"),
        pytest.param(
            ref("Learning with kernels", authors=people("Scholkopf, B."), year=2002),
            work("Learning with Kernels", authors=people("Bernhard Schölkopf"), year=2002),
            True,
            True,
            id="accents",
        ),
        pytest.param(
            ref(RESNET.title, authors=people("Kaiming He"), year=2016),
            RESNET.model_copy(update={"authors": [person("Kaiming", "He")]}),
            True,
            True,
            id="given-family-swapped-in-record",
        ),
        pytest.param(
            ref(
                "Visualizing data using t-SNE",
                authors=people("van der Maaten, Laurens", "Geoffrey Hinton"),
                year=2008,
            ),
            work(
                "Visualizing Data using t-SNE",
                authors=people("L. V. D. Maaten", "Geoffrey E. Hinton"),
                year=2008,
            ),
            True,
            True,
            id="particles",
        ),
        pytest.param(
            ref(RESNET.title, authors=people("Kaiming He"), year=2016),
            RESNET.model_copy(update={"title": f"Erratum: {RESNET.title}"}),
            False,
            True,
            id="erratum",
        ),
        pytest.param(
            ref(RESNET.title, authors=people("Kaiming He"), year=2016),
            RESNET.model_copy(update={"title": f"Reply to: {RESNET.title}"}),
            False,
            True,
            id="reply",
        ),
        pytest.param(
            ref(f"Erratum: {RESNET.title}", authors=people("Kaiming He"), year=2016),
            RESNET.model_copy(update={"title": f"Erratum: {RESNET.title}"}),
            True,
            True,
            id="cited-erratum",
        ),
        pytest.param(
            ref(f"Erratum: {RESNET.title}", authors=people("Kaiming He"), year=2016),
            RESNET,
            False,
            True,
            id="cited-erratum-not-original",
        ),
        pytest.param(
            ref(
                "Generative adversarial nets",
                authors=people("Ian Goodfellow", "Jean Pouget-Abadie"),
                authors_truncated=True,
                year=2014,
            ),
            work(
                "Generative adversarial networks",
                authors=people("Ian Goodfellow", "Jean Pouget-Abadie"),
                year=2020,
                venue="Communications of the ACM",
            ),
            False,
            True,
            id="same-authors-similar-title-later",
        ),
        pytest.param(
            ref(
                "Generative adversarial nets",
                authors=people("Ian Goodfellow"),
                authors_truncated=True,
                year=2014,
            ),
            work(
                "Generative Adversarial Networks",
                authors=people("Ian J. Goodfellow", "Jean Pouget-Abadie"),
                year=2014,
                type=WorkType.PREPRINT,
            ),
            True,
            True,
            id="same-paper-preprint-title",
        ),
        pytest.param(
            ref(
                "Deep residual networks for large-scale image recognition",
                authors=people("Kaiming He"),
                authors_truncated=True,
                year=2016,
            ),
            RESNET,
            False,
            True,
            id="spliced-title",
        ),
        pytest.param(
            ref(
                "Deep learning",
                authors=people("Ian Goodfellow", "Yoshua Bengio", "Aaron Courville"),
                year=2016,
                entry_type="book",
            ),
            DEEP_LEARNING_REVIEW,
            False,
            False,
            id="generic-title-other-authors",
        ),
        pytest.param(
            ref(
                "Deep learning",
                authors=people("Ian Goodfellow", "Yoshua Bengio", "Aaron Courville"),
                year=2016,
                entry_type="book",
            ),
            DEEP_LEARNING_BOOK,
            True,
            True,
            id="generic-title-right-authors",
        ),
        pytest.param(
            ref(HIGGS_TITLE, authors=[person("ATLAS Collaboration")], year=2012),
            HIGGS,
            True,
            False,
            id="distinctive-title-group-author",
        ),
        pytest.param(
            ref(
                "Global tuberculosis report 2020",
                authors=[person("Organization", "World Health")],
                year=2020,
            ),
            work("Global Tuberculosis Report 2020", authors=[person("WHO")], year=2020),
            True,
            True,
            id="organisation-acronym",
        ),
        pytest.param(
            ref("GPT-4 technical report", authors=[person("OpenAI")], year=2023),
            work("GPT-4 Technical Report", authors=[person("OpenAI")], year=2023),
            True,
            True,
            id="organisation-single-word",
        ),
        pytest.param(
            ref("Attention is all you need", year=2017),
            TRANSFORMER,
            True,
            False,
            id="no-cited-authors",
        ),
        pytest.param(
            ref(HIGGS_TITLE, authors=people("G. Aad"), year=2012),
            HIGGS.model_copy(update={"authors": []}),
            True,
            False,
            id="record-without-authors-distinctive",
        ),
        pytest.param(
            ref("Deep learning", authors=people("Yann LeCun"), year=2015),
            DEEP_LEARNING_REVIEW.model_copy(update={"authors": []}),
            False,
            False,
            id="record-without-authors-generic",
        ),
        pytest.param(
            ref(
                "The elements of statistical learning",
                authors=people("Trevor Hastie"),
                authors_truncated=True,
                year=2001,
                entry_type="book",
            ),
            ESL,
            True,
            True,
            id="book-subtitle-missing-first-edition-year",
        ),
        pytest.param(
            ref(WAKEFIELD_TITLE, authors=people("A. J. Wakefield"), year=1998),
            work(f"RETRACTED: {WAKEFIELD_TITLE}", authors=people("A J Wakefield"), year=1998),
            True,
            True,
            id="retracted-article",
        ),
        pytest.param(
            _vaswani_et_al("Attention is all you nead"),
            TRANSFORMER,
            True,
            True,
            id="typo-same-year",
        ),
        pytest.param(
            _vaswani_et_al("Attention is all you nead").model_copy(update={"year": 2021}),
            TRANSFORMER,
            False,
            True,
            id="typo-and-year-far-off",
        ),
        pytest.param(
            ref("Dropout: a simple way to prevent overfitting", authors=people("N. Srivastava")),
            DROPOUT,
            False,
            True,
            id="title-below-threshold",
        ),
        pytest.param(_vaswani_et_al(), work(None), False, False, id="record-without-title"),
    ],
)
def test_verify_with_title(
    cited: Reference, record: Work, accepted: bool, author_match: bool
) -> None:
    result = verify(cited, record)
    assert result.accepted is accepted, result.reason
    assert result.author_match is author_match
    assert result.reason


def test_rejection_reasons_explain_the_decision() -> None:
    erratum = RESNET.model_copy(update={"title": f"Erratum: {RESNET.title}"})
    cited = ref(RESNET.title, authors=people("Kaiming He"), year=2016)
    assert "correction notice" in verify(cited, erratum).reason
    generic = ref("Deep learning", authors=people("Ian Goodfellow"), year=2016)
    assert "first author not cited" in verify(generic, DEEP_LEARNING_REVIEW).reason


@pytest.mark.parametrize(
    ("cited", "record", "accepted"),
    [
        pytest.param(
            ref("Dropout: a simple way to prevent overfitting", authors=people("N. Srivastava")),
            DROPOUT,
            True,
            id="shortened-title",
        ),
        pytest.param(
            ref(
                "Deep residual networks for visual recognition",
                authors=people("Kaiming He"),
                year=2016,
            ),
            RESNET,
            True,
            id="garbled-title-author-and-year-agree",
        ),
        pytest.param(
            ref("Deep residual networks for visual recognition", authors=people("Kaiming He")),
            RESNET,
            True,
            id="garbled-title-no-cited-year",
        ),
        pytest.param(
            ref(
                "Deep residual networks for visual recognition",
                authors=people("Kaiming He"),
                year=2019,
            ),
            RESNET,
            False,
            id="garbled-title-year-off",
        ),
        pytest.param(
            ref(
                "Deep residual networks for visual recognition",
                authors=people("Karen Simonyan"),
                year=2016,
            ),
            RESNET,
            False,
            id="garbled-title-other-author",
        ),
        pytest.param(
            ref(RESNET.title, authors=people("Kaiming He"), year=2016),
            RESNET.model_copy(update={"title": f"Erratum: {RESNET.title}"}),
            False,
            id="identifier-of-an-erratum",
        ),
        pytest.param(
            ref("A study of sleep in fruit flies", authors=people("Kaiming He"), year=2016),
            RESNET,
            False,
            id="unrelated-title",
        ),
    ],
)
def test_verify_by_identifier(cited: Reference, record: Work, accepted: bool) -> None:
    result = verify(cited, record, via_identifier=True)
    assert result.accepted is accepted, result.reason


KERNELS = work(
    "Learning with Kernels",
    subtitle="Support Vector Machines, Regularization, Optimization, and Beyond",
    authors=people("Bernhard Schölkopf", "Alexander J. Smola"),
    year=2001,
    type=WorkType.BOOK,
)


def _kernels_from_biblatex(**fields: object) -> Reference:
    """The book as a .bib file reads it: the biblatex subtitle already joined to the title."""
    values: dict[str, object] = {
        "authors": people("Schölkopf, Bernhard", "Smola, Alexander J."),
        "year": 2002,
        "entry_type": "book",
        "fields": {
            "title": "Learning with Kernels",
            "subtitle": "Support Vector Machines, Regularization, Optimization, and Beyond",
        },
    }
    values.update(fields)
    return ref(
        "Learning with Kernels: Support Vector Machines, Regularization, Optimization, and Beyond",
        **values,
    )


@pytest.mark.parametrize("via_identifier", [True, False], ids=["identifier", "search"])
def test_record_without_the_cited_subtitle_is_the_cited_book(via_identifier: bool) -> None:
    record = KERNELS.model_copy(update={"subtitle": None})
    result = verify(_kernels_from_biblatex(), record, via_identifier=via_identifier)
    assert result.accepted, result.reason
    assert result.title_score == 100
    if not via_identifier:
        assert result.reason == (
            "title similarity 100 without the cited subtitle; first author matches"
        )
    assert reference_title_similarity(_kernels_from_biblatex(), KERNELS) == 100


def test_title_left_without_its_subtitle_must_name_the_work_on_its_own() -> None:
    clrs = work(
        "Introduction to Algorithms",
        authors=people("Thomas H. Cormen", "Charles E. Leiserson"),
        year=2009,
        type=WorkType.BOOK,
    )
    manber = ref(
        "Introduction to algorithms: a creative approach",
        authors=people("Udi Manber"),
        year=1989,
        entry_type="book",
    )
    assert title_similarity(manber.title or "", clrs) == 100
    result = verify(manber, clrs)
    assert not result.accepted
    assert result.reason == "first author not cited and the title alone is not conclusive"


def test_title_left_without_its_subtitle_is_not_exact_for_the_year_rule() -> None:
    later = _vaswani_et_al("Attention is all you need: a retrospective").model_copy(
        update={"year": 2021}
    )
    assert reference_title_similarity(later, TRANSFORMER) == 100
    result = verify(later, TRANSFORMER)
    assert not result.accepted
    assert result.reason == "title differs and the years are 4 apart"


@pytest.mark.parametrize(
    ("raw", "record", "accepted"),
    [
        pytest.param(
            "B. Scho¨lkopf and A. J. Smola. Learning with ker-\nnels: support vector machines, "
            "regularization, optimization, and beyond. MIT Press, 2002.",
            KERNELS,
            True,
            id="pdf-text",
        ),
        pytest.param(
            "A. Smith. Learning with kernels: support vector machines, regularization, "
            "optimization, and beyond. MIT Press, 2002.",
            KERNELS,
            False,
            id="first-author-not-in-string",
        ),
        pytest.param(
            "K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition. "
            "In CVPR, 2016.",
            RESNET.model_copy(update={"title": f"Erratum: {RESNET.title}"}),
            False,
            id="erratum",
        ),
        pytest.param(
            "K. He et al. Erratum: Deep residual learning for image recognition. CVPR, 2016.",
            RESNET.model_copy(update={"title": f"Erratum: {RESNET.title}"}),
            True,
            id="cited-erratum",
        ),
        pytest.param(
            f"{HIGGS_TITLE}. Phys. Lett. B 716 (2012) 1.",
            HIGGS.model_copy(update={"authors": []}),
            True,
            id="no-authors-long-title",
        ),
        pytest.param(
            "Y. LeCun. Deep learning. Nature, 2015.",
            DEEP_LEARNING_REVIEW.model_copy(update={"authors": []}),
            False,
            id="no-authors-short-title",
        ),
        pytest.param(
            "Y. LeCun. Deep learning for computer vision: a survey. Springer, 2021.",
            DEEP_LEARNING_REVIEW,
            False,
            id="short-title-inside-longer-one-years-apart",
        ),
        pytest.param(
            "LeCun, Y., Bengio, Y., Hinton, G.: Deep learning. Nature 521, 436–444 (2015)",
            DEEP_LEARNING_REVIEW,
            True,
            id="short-title-same-year",
        ),
        pytest.param(
            "S. Ren, K. He, R. Girshick, J. Sun. Faster R-CNN: towards real-time object "
            "detection with region proposal networks. NeurIPS 2015.",
            RESNET,
            False,
            id="different-paper",
        ),
    ],
)
def test_verify_reference_string(raw: str, record: Work, accepted: bool) -> None:
    result = verify(ref(None, raw=raw), record)
    assert result.accepted is accepted, result.reason


@pytest.mark.parametrize(
    ("year", "accepted"),
    [pytest.param(2016, True, id="year-agrees"), pytest.param(2019, False, id="year-off")],
)
def test_reference_string_by_identifier_needs_author_and_year_for_a_loose_title(
    year: int, accepted: bool
) -> None:
    raw = f"K. He et al. Residual learning for image classification. CVPR {year}. doi:10.1109/x"
    cited = ref(None, raw=raw)
    result = verify(cited, RESNET, via_identifier=True)
    assert 60 <= result.title_score < 80
    assert result.accepted is accepted
    assert not verify(cited, RESNET).accepted


def test_thresholds_can_be_tightened() -> None:
    cited = _vaswani_et_al("Attention is all you nead")
    assert verify(cited, TRANSFORMER).accepted
    assert not verify(cited, TRANSFORMER, thresholds=Thresholds(title=97.0)).accepted
    assert DEFAULT.title == 90.0


def test_section_label_in_front_of_a_title_is_tolerated() -> None:
    from citevet.match.score import title_similarity

    cited = (
        "Higher Neural Functions and Behavior: The role of aperiodic spectral slope in "
        "event-related potentials and cognition among children with and without attention "
        "deficit hyperactivity disorder"
    )
    record = (
        "The role of aperiodic spectral slope in event-related potentials and cognition among "
        "children with and without attention deficit hyperactivity disorder"
    )
    assert title_similarity(cited, record) >= 97
    assert title_similarity("BERT: Pre-training", "Pre-training") < 90


def test_different_subtitles_do_not_reduce_to_the_main_title() -> None:
    from citevet.match.score import title_similarity

    record = (
        "Robust Design and Analysis of Clinical Trials With Nonproportional Hazards: "
        "A Straw Man Guidance From a Cross-Pharma Working Group"
    )
    spliced = (
        "Robust Design and Analysis of Clinical Trials With Nonproportional Hazards: "
        "part 2: Second level analysis with PEB"
    )
    assert title_similarity(spliced, record) < 90
    # A citation that only adds a subtitle the record lacks still matches its main title.
    assert (
        title_similarity(
            "Learning with Kernels: Support Vector Machines and Beyond", "Learning with Kernels"
        )
        >= 97
    )
