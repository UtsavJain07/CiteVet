from __future__ import annotations

import pytest

from citevet.ids import (
    arxiv_doi,
    arxiv_id_from_doi,
    arxiv_year,
    find_arxiv_id,
    find_doi,
    find_isbn,
    normalize_arxiv_id,
    normalize_doi,
    normalize_isbn,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("10.1038/nature14539", "10.1038/nature14539"),
        ("https://doi.org/10.1038/NATURE14539", "10.1038/nature14539"),
        ("http://dx.doi.org/10.1145/3292500.3330701.", "10.1145/3292500.3330701"),
        ("doi:10.1103/PhysRevLett.116.061102", "10.1103/physrevlett.116.061102"),
        ("DOI 10.1016/S0140-6736(20)30183-5", "10.1016/s0140-6736(20)30183-5"),
        ("https://doi.org/10.1016%2Fj.cell.2020.01.001", "10.1016/j.cell.2020.01.001"),
        ("10.1000.10/abc", "10.1000.10/abc"),
        ("not a doi", None),
        ("10.12/too-short-prefix", None),
        ("", None),
    ],
)
def test_normalize_doi(value: str, expected: str | None) -> None:
    assert normalize_doi(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "10.1038/../../works/10.1038/nature14539",
        "10.1038/./nature14539",
        "https://doi.org/10.1038/x/../../y",
        "10.1038/%2e%2e/%2e%2e/works/10.1038/nature14539",
        "10.1038/%252E%252E/works/10.1038/nature14539",
    ],
)
def test_doi_with_a_dot_segment_is_rejected(value: str) -> None:
    # Sources put the DOI in a URL path, where ".." would lead to another record.
    assert normalize_doi(value) is None
    assert find_doi(f"Available at {value} (2015).") is None


def test_dots_within_a_doi_segment_are_kept() -> None:
    assert normalize_doi("10.1000/a..b") == "10.1000/a..b"
    assert normalize_doi("10.1000/.x") == "10.1000/.x"
    assert normalize_doi("10.1000/x//y") == "10.1000/x//y"


def test_find_doi_strips_unbalanced_brackets_and_punctuation() -> None:
    assert find_doi("See (https://doi.org/10.1093/nar/gkab1112).") == "10.1093/nar/gkab1112"
    assert (
        find_doi("doi: 10.1016/S0140-6736(20)30183-5; accessed") == "10.1016/s0140-6736(20)30183-5"
    )
    assert find_doi("no identifier here") is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1706.03762", "1706.03762"),
        ("arXiv:1706.03762v5", "1706.03762"),
        ("https://arxiv.org/abs/2101.00001v2", "2101.00001"),
        ("https://arxiv.org/pdf/1412.6980.pdf", "1412.6980"),
        ("hep-th/9901001v2", "hep-th/9901001"),
        ("math.GT/0309136", "math/0309136"),
        ("cond-mat/0207270", "cond-mat/0207270"),
        ("1713.00001", None),
        ("12345.6789", None),
    ],
)
def test_normalize_arxiv_id(value: str, expected: str | None) -> None:
    assert normalize_arxiv_id(value) == expected


def test_find_arxiv_id_requires_a_marker_for_bare_numbers() -> None:
    assert find_arxiv_id("arXiv preprint arXiv:1810.04805") == "1810.04805"
    assert find_arxiv_id("CoRR, abs/1512.03385") == "1512.03385"
    assert find_arxiv_id("http://arxiv.org/abs/hep-ph/0101001v1") == "hep-ph/0101001"
    assert find_arxiv_id("pages 1706.03762") is None
    assert find_arxiv_id("arXiv e-prints, 2003.12345") == "2003.12345"


def test_arxiv_helpers() -> None:
    assert arxiv_year("1706.03762") == 2017
    assert arxiv_year("hep-th/9901001") == 1999
    assert arxiv_year("cs/0112017") == 2001
    assert arxiv_doi("1706.03762") == "10.48550/arxiv.1706.03762"
    assert arxiv_id_from_doi("10.48550/arXiv.1706.03762") == "1706.03762"
    assert arxiv_id_from_doi("10.1038/nature14539") is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("0-306-40615-2", "9780306406157"),
        ("978-0-306-40615-7", "9780306406157"),
        ("ISBN 0262033844", "9780262033848"),
        ("080442957X", "9780804429573"),
        ("978-0-306-40615-8", None),
        ("0-306-40615-3", None),
    ],
)
def test_normalize_isbn(value: str, expected: str | None) -> None:
    assert normalize_isbn(value) == expected


def test_find_isbn() -> None:
    assert find_isbn("MIT Press, 2016. ISBN: 978-0-262-03561-3.") == "9780262035613"
    assert find_isbn("no isbn") is None


SPRINGER_PDF = "https://link.springer.com/content/pdf/10.1007/978-3-030-58452-8_13.pdf"
WILEY_FULL = "https://onlinelibrary.wiley.com/doi/10.1002/anie.201915678/full"
BIORXIV = "https://www.biorxiv.org/content/10.1101/2020.03.22.002386v3.full"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (SPRINGER_PDF, "10.1007/978-3-030-58452-8_13"),
        (WILEY_FULL, "10.1002/anie.201915678"),
        (BIORXIV, "10.1101/2020.03.22.002386"),
        ("https://doi.org/10.1145/3292500.3330701?casa_token=abc", "10.1145/3292500.3330701"),
    ],
)
def test_find_doi_cleans_publisher_links(text: str, expected: str) -> None:
    assert find_doi(text) == expected
