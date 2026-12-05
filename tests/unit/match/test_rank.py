from __future__ import annotations

from unit.match.factories import people, person, ref, work

from citevet.match.rank import best_match, cites_preprint, is_preprint, rank
from citevet.models import Reference, Work, WorkType

RESNET_TITLE = "Deep Residual Learning for Image Recognition"
RESNET_AUTHORS = people("Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun")
TRANSFORMER_AUTHORS = people("Ashish Vaswani", "Noam Shazeer", "Niki Parmar")


def _ids(ranked: list[tuple[Work, object]]) -> list[str]:
    return [record.id for record, _ in ranked]


def _resnet_citation(**fields: object) -> Reference:
    return ref(RESNET_TITLE, authors=people("K. He"), authors_truncated=True, year=2016, **fields)


def test_erratum_listed_first_is_dropped() -> None:
    erratum = work(f"Erratum: {RESNET_TITLE}", id="erratum", authors=RESNET_AUTHORS, year=2016)
    original = work(RESNET_TITLE, id="original", authors=RESNET_AUTHORS, year=2016)
    assert _ids(rank(_resnet_citation(), [erratum, original])) == ["original"]


def test_reply_is_dropped() -> None:
    reply = work(f"Reply to: {RESNET_TITLE}", id="reply", authors=people("Jane Doe"), year=2017)
    original = work(RESNET_TITLE, id="original", authors=RESNET_AUTHORS, year=2016)
    assert _ids(rank(_resnet_citation(), [reply, original])) == ["original"]


def test_cited_notice_keeps_the_notice() -> None:
    erratum = work(f"Erratum: {RESNET_TITLE}", id="erratum", authors=RESNET_AUTHORS, year=2016)
    original = work(RESNET_TITLE, id="original", authors=RESNET_AUTHORS, year=2016)
    cited = ref(f"Erratum: {RESNET_TITLE}", authors=people("K. He"), year=2016)
    assert _ids(rank(cited, [original, erratum])) == ["erratum"]


def _transformer_versions() -> list[Work]:
    preprint = work(
        "Attention Is All You Need",
        id="preprint",
        source="arxiv",
        authors=TRANSFORMER_AUTHORS,
        year=2017,
        venue="arXiv",
        arxiv_id="1706.03762",
        type=WorkType.PREPRINT,
        cited_by=90000,
    )
    published = work(
        "Attention is All you Need",
        id="published",
        authors=TRANSFORMER_AUTHORS,
        year=2017,
        venue="Advances in Neural Information Processing Systems 30",
        type=WorkType.PROCEEDINGS,
        cited_by=100,
    )
    return [preprint, published]


def test_published_citation_prefers_the_version_of_record() -> None:
    cited = ref("Attention is all you need", authors=people("A. Vaswani"), year=2017, venue="NIPS")
    assert _ids(rank(cited, _transformer_versions())) == ["published", "preprint"]


def test_preprint_citation_prefers_the_preprint() -> None:
    cited = ref(
        "Attention is all you need",
        authors=people("A. Vaswani"),
        year=2017,
        venue="arXiv preprint arXiv:1706.03762",
    )
    assert _ids(rank(cited, list(reversed(_transformer_versions())))) == ["preprint", "published"]


def test_bare_arxiv_id_counts_as_a_preprint_citation() -> None:
    cited = ref("Attention is all you need", authors=people("A. Vaswani"), arxiv_id="1706.03762")
    assert cites_preprint(cited)
    assert not cites_preprint(cited.model_copy(update={"venue": "NeurIPS"}))
    assert _ids(rank(cited, list(reversed(_transformer_versions()))))[0] == "preprint"


def test_is_preprint() -> None:
    preprint, published = _transformer_versions()
    assert is_preprint(preprint)
    assert not is_preprint(published)
    assert is_preprint(work("A title", venue="bioRxiv", type=WorkType.ARTICLE))


def test_book_edition_closest_to_the_cited_year_wins() -> None:
    authors = people("Trevor Hastie", "Robert Tibshirani", "Jerome Friedman")
    first = work(
        "The Elements of Statistical Learning", id="2001", authors=authors, year=2001, cited_by=900
    )
    second = work(
        "The Elements of Statistical Learning", id="2009", authors=authors, year=2009, cited_by=50
    )
    cited = ref("The elements of statistical learning", authors=authors, year=2009)
    assert _ids(rank(cited, [first, second])) == ["2009", "2001"]


def test_author_match_ranks_before_title_alone() -> None:
    title = (
        "Observation of a new particle in the search for the Standard Model Higgs boson with "
        "the ATLAS detector at the LHC"
    )
    individuals = work(title, id="individuals", authors=people("G. Aad", "T. Abajyan"), year=2012)
    group = work(title, id="group", authors=[person("ATLAS Collaboration")], year=2012)
    cited = ref(title, authors=[person("ATLAS Collaboration")], year=2012)
    assert _ids(rank(cited, [individuals, group])) == ["group", "individuals"]


def test_identical_title_ranks_before_a_close_one() -> None:
    authors = people("Ian Goodfellow", "Jean Pouget-Abadie")
    networks = work(
        "Generative Adversarial Networks", id="networks", authors=authors, year=2014, cited_by=9000
    )
    nets = work("Generative Adversarial Nets", id="nets", authors=authors, year=2014, cited_by=10)
    cited = ref(
        "Generative adversarial nets", authors=authors[:1], authors_truncated=True, year=2014
    )
    assert _ids(rank(cited, [networks, nets])) == ["nets", "networks"]


def test_closer_year_ranks_before_more_citations() -> None:
    early = work(RESNET_TITLE, id="2016", authors=RESNET_AUTHORS, year=2016, cited_by=10)
    later = work(RESNET_TITLE, id="2020", authors=RESNET_AUTHORS, year=2020, cited_by=90000)
    assert _ids(rank(_resnet_citation(), [later, early])) == ["2016", "2020"]


def test_citation_count_breaks_ties() -> None:
    a = work(RESNET_TITLE, id="a", authors=RESNET_AUTHORS, year=2016, cited_by=5)
    b = work(RESNET_TITLE, id="b", authors=RESNET_AUTHORS, year=2016, cited_by=500)
    c = work(RESNET_TITLE, id="c", authors=RESNET_AUTHORS, year=2016)
    assert _ids(rank(_resnet_citation(), [a, c, b])) == ["b", "a", "c"]


def test_spliced_title_matches_neither_source_paper() -> None:
    resnet = work(RESNET_TITLE, id="resnet", authors=RESNET_AUTHORS, year=2016)
    vgg = work(
        "Very Deep Convolutional Networks for Large-Scale Image Recognition",
        id="vgg",
        authors=people("Karen Simonyan", "Andrew Zisserman"),
        year=2015,
    )
    cited = ref(
        "Deep residual networks for large-scale image recognition",
        authors=people("K. He", "A. Zisserman"),
        year=2016,
    )
    assert rank(cited, [resnet, vgg]) == []
    assert best_match(cited, [resnet, vgg]) is None


def test_same_authors_later_paper_loses_to_the_cited_one() -> None:
    authors = people("Ian Goodfellow", "Jean Pouget-Abadie")
    review = work(
        "Generative adversarial networks",
        id="cacm",
        authors=authors,
        year=2020,
        venue="Communications of the ACM",
        cited_by=3000,
    )
    paper = work("Generative Adversarial Nets", id="neurips", authors=authors, year=2014)
    cited = ref("Generative adversarial nets", authors=authors, year=2014, venue="NIPS")
    assert _ids(rank(cited, [review, paper])) == ["neurips"]


def test_best_match_by_identifier() -> None:
    record = work(RESNET_TITLE, id="doi", authors=RESNET_AUTHORS, year=2016)
    cited = ref("Deep residual networks for visual recognition", authors=people("K. He"), year=2016)
    assert best_match(cited, [record]) is None
    found = best_match(cited, [record], via_identifier=True)
    assert found is not None
    assert found[0].id == "doi"
    assert found[1].accepted
