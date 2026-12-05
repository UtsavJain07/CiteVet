from __future__ import annotations

import pytest

from citevet.match.venues import (
    VenueRelation,
    canonical_venue,
    compare_venues,
    expand_abbreviations,
    is_preprint_venue,
    venue_kind,
)


@pytest.mark.parametrize(
    ("name", "canonical"),
    [
        ("NIPS", "NeurIPS"),
        ("NeurIPS 2019", "NeurIPS"),
        ("Advances in Neural Information Processing Systems 30", "NeurIPS"),
        ("Adv. Neural Inf. Process. Syst.", "NeurIPS"),
        (
            "Advances in Neural Information Processing Systems 30: Annual Conference on Neural "
            "Information Processing Systems 2017, December 4-9, 2017, Long Beach, CA, USA",
            "NeurIPS",
        ),
        ("Proceedings of the 36th International Conference on Machine Learning", "ICML"),
        ("International Conference on Machine Learning and Applications", None),
        ("Proceedings of Machine Learning Research", "PMLR"),
        ("JMLR W&CP", "PMLR"),
        ("Journal of Machine Learning Research", "JMLR"),
        ("J. Mach. Learn. Res.", "JMLR"),
        ("International Conference on Learning Representations", "ICLR"),
        (
            "Proceedings of the 58th Annual Meeting of the Association for Computational "
            "Linguistics",
            "ACL",
        ),
        (
            "Proceedings of the 2019 Conference of the North American Chapter of the Association "
            "for Computational Linguistics: Human Language Technologies, Volume 1",
            "NAACL",
        ),
        ("Transactions of the Association for Computational Linguistics", "TACL"),
        ("Trans. Assoc. Comput. Linguist.", "TACL"),
        ("Findings of the Association for Computational Linguistics: EMNLP 2020", "EMNLP"),
        ("COLING", "COLING"),
        ("2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)", "CVPR"),
        ("IEEE/CVF International Conference on Computer Vision", "ICCV"),
        ("Computer Vision – ECCV 2018", "ECCV"),
        ("IEEE Trans. Pattern Anal. Mach. Intell.", "TPAMI"),
        ("Pattern Recognition", "Pattern Recognition"),
        ("Proceedings of the AAAI Conference on Artificial Intelligence", "AAAI"),
        ("International AAAI Conference on Web and Social Media", "ICWSM"),
        ("IJCAI", "IJCAI"),
        (
            "Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & "
            "Data Mining",
            "KDD",
        ),
        ("Pacific-Asia Conference on Knowledge Discovery and Data Mining", "PAKDD"),
        ("The World Wide Web Conference", "WWW"),
        ("Proceedings of the ACM Web Conference 2022", "WWW"),
        ("SIGIR '20", "SIGIR"),
        ("Proceedings of the 2020 CHI Conference on Human Factors in Computing Systems", "CHI"),
        ("Nature", "Nature"),
        ("Nature Communications", "Nature Communications"),
        ("Nat. Commun.", "Nature Communications"),
        ("Science", "Science"),
        ("Science (New York, N.Y.)", "Science"),
        ("Lecture Notes in Computer Science", "LNCS"),
        ("Computer Science", None),
        ("Proc. Natl. Acad. Sci. U.S.A.", "PNAS"),
        ("Proceedings of the National Academy of Sciences of the United States of America", "PNAS"),
        ("Phys. Rev. Lett.", "Physical Review Letters"),
        ("Physical Review D", None),
        ("Some Unknown Workshop", None),
        ("", None),
        (None, None),
    ],
)
def test_canonical_venue(name: str | None, canonical: str | None) -> None:
    assert canonical_venue(name) == canonical


def test_venue_kind() -> None:
    assert venue_kind("NIPS") == "conference"
    assert venue_kind("IEEE Trans. Pattern Anal. Mach. Intell.") == "journal"
    assert venue_kind("PMLR") == "series"
    assert venue_kind("Some Unknown Workshop") is None


@pytest.mark.parametrize(
    ("name", "expanded"),
    [
        ("Proc. Int. Conf.", "proceedings international conference"),
        ("IEEE Trans.", "ieee transactions"),
        ("J. Mach. Learn. Res.", "journal machine learning research"),
        ("Comput. Linguist.", "comput linguistics"),
    ],
)
def test_expand_abbreviations(name: str, expanded: str) -> None:
    assert expand_abbreviations(name) == expanded


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("arXiv preprint arXiv:1706.03762", True),
        ("arXiv (Cornell University)", True),
        ("CoRR abs/1706.03762", True),
        ("bioRxiv", True),
        ("medRxiv", True),
        ("ChemRxiv", True),
        ("SSRN Electronic Journal", True),
        ("Research Square", True),
        ("Preprints", True),
        ("Nature", False),
        ("Corrosion Science", False),
        ("NeurIPS", False),
        (None, False),
    ],
)
def test_is_preprint_venue(name: str | None, expected: bool) -> None:
    assert is_preprint_venue(name) is expected


SAME = VenueRelation.SAME
ALIAS = VenueRelation.ALIAS
KNOWN = VenueRelation.DIFFERENT_KNOWN
DIFFERENT = VenueRelation.DIFFERENT
UNKNOWN = VenueRelation.UNKNOWN


@pytest.mark.parametrize(
    ("cited", "found", "relation"),
    [
        pytest.param(
            "NIPS", "Advances in Neural Information Processing Systems 30", ALIAS, id="nips"
        ),
        pytest.param("NeurIPS", "neurips.", SAME, id="case-and-punctuation"),
        pytest.param(
            "Proceedings of the 2021 Conference on Foo", "Conference on Foo", SAME, id="core"
        ),
        pytest.param("J. Chem. Phys.", "The Journal of Chemical Physics", ALIAS, id="iso4"),
        pytest.param("Proc. Natl. Acad. Sci.", "PNAS", ALIAS, id="pnas"),
        pytest.param("Phys. Rev. D", "Physical Review D", ALIAS, id="phys-rev"),
        pytest.param("ICML", "Proceedings of Machine Learning Research", ALIAS, id="pmlr-icml"),
        pytest.param("AISTATS", "PMLR", ALIAS, id="pmlr-aistats"),
        pytest.param("VLDB", "Proceedings of the VLDB Endowment", ALIAS, id="pvldb"),
        pytest.param(
            "EMNLP",
            "Findings of the Association for Computational Linguistics: EMNLP 2020",
            ALIAS,
            id="findings",
        ),
        pytest.param("ICML", "ICML Workshop on Theoretical Foundations", ALIAS, id="own-workshop"),
        pytest.param("NeurIPS", "ICML", KNOWN, id="neurips-icml"),
        pytest.param("Nature", "Nature Communications", KNOWN, id="nature-family"),
        pytest.param("Pattern Recognition", "CVPR", KNOWN, id="journal-vs-cvpr"),
        pytest.param("Neural Computation", "Neural Networks", KNOWN, id="journals"),
        pytest.param(
            "NeurIPS", "ICML 2020 Workshop on Uncertainty", DIFFERENT, id="other-workshop"
        ),
        pytest.param("CVPR", "PMLR", DIFFERENT, id="series-without-it"),
        pytest.param(
            "ACL",
            "Transactions of the Association for Computational Linguistics",
            DIFFERENT,
            id="tacl-presented-at-acl",
        ),
        pytest.param("SIGGRAPH", "ACM Transactions on Graphics", DIFFERENT, id="siggraph-tog"),
        pytest.param("Phys. Rev. A", "Physical Review B", DIFFERENT, id="unknown-journals"),
        pytest.param("Journal of Foo", "Bar Letters", DIFFERENT, id="unrelated-unknown"),
        pytest.param("ALT", "Proceedings of Machine Learning Research", UNKNOWN, id="series-only"),
        pytest.param(None, "Nature", UNKNOWN, id="missing"),
        pytest.param("", "Nature", UNKNOWN, id="empty"),
    ],
)
def test_compare_venues(cited: str | None, found: str | None, relation: VenueRelation) -> None:
    assert compare_venues(cited, found) is relation
