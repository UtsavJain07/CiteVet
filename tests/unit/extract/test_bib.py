from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from citevet.errors import InputError
from citevet.extract import bib
from citevet.extract.bib import BibParseResult, BibProblem, load_bib, parse_bib
from citevet.models import Author, Location, Reference

BIB_FIXTURES = Path(__file__).parents[2] / "fixtures" / "bib"


def load(name: str) -> BibParseResult:
    return load_bib(BIB_FIXTURES / name)


def by_id(result: BibParseResult) -> dict[str, Reference]:
    return {ref.id: ref for ref in result.references}


def one(text: str) -> Reference:
    result = parse_bib(text)
    assert len(result.references) == 1, result
    return result.references[0]


def messages(problems: Iterable[BibProblem]) -> list[str]:
    return [problem.message for problem in problems]


# --- Real-world export styles ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "count"),
    [("google_scholar.bib", 11), ("dblp.bib", 7), ("zotero_biblatex.bib", 11)],
)
def test_clean_exports_parse_without_problems(name: str, count: int) -> None:
    result = load(name)
    assert len(result.references) == count
    assert result.problems == []
    assert [ref.index for ref in result.references] == list(range(count))


def test_google_scholar_export() -> None:
    refs = by_id(load("google_scholar.bib"))

    bert = refs["devlin2018bert"]
    assert bert.entry_type == "article"
    assert bert.title == (
        "BERT: Pre-training of deep bidirectional transformers for language understanding"
    )
    assert bert.authors[1] == Author(family="Chang", given="Ming-Wei")
    assert bert.venue == "arXiv preprint arXiv:1810.04805"
    assert (bert.arxiv_id, bert.doi, bert.year) == ("1810.04805", None, 2018)

    transformer = refs["vaswani2017attention"]
    assert len(transformer.authors) == 8
    assert transformer.authors[6] == Author(family="Kaiser", given="Łukasz")
    assert transformer.venue == "Advances in neural information processing systems"
    assert transformer.pages == "5998-6008"
    assert transformer.fields["pages"] == "5998–6008"

    assert refs["radford2019language"].authors_truncated
    assert refs["lecun2015deep"].issue == "7553"
    assert refs["lecun2015deep"].publisher == "Nature Publishing Group UK London"
    assert refs["graves2008supervised"].venue == "Technische Universität München"
    assert refs["chollet2015keras"].url == "https://keras.io"
    assert refs["chollet2015keras"].authors == [Author(family="Chollet", given="François")]
    assert refs["page2001method"].fields["note"] == "US Patent 6,285,999"


def test_dblp_export() -> None:
    refs = by_id(load("dblp.bib"))

    zeiler = refs["DBLP:conf/eccv/ZeilerF14"]
    assert zeiler.doi == "10.1007/978-3-319-10590-1_53"
    assert zeiler.url == "https://doi.org/10.1007/978-3-319-10590-1_53"
    assert zeiler.fields["doi"] == "10.1007/978-3-319-10590-1_53"
    assert [author.family for author in zeiler.authors] == ["Zeiler", "Fergus"]
    assert zeiler.fields["editor"].startswith("David J. Fleet and Tomás Pajdla")
    assert zeiler.venue == (
        "Computer Vision - ECCV 2014 - 13th European Conference, Zurich, Switzerland, "
        "September 6-12, 2014, Proceedings, Part I"
    )
    assert (zeiler.volume, zeiler.pages, zeiler.publisher) == ("8689", "818-833", "Springer")

    corr = refs["DBLP:journals/corr/abs-1810-04805"]
    assert corr.title == (
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    )
    assert corr.authors[1] == Author(family="Chang", given="Ming-Wei")
    assert (corr.venue, corr.arxiv_id) == ("CoRR", "1810.04805")

    assert refs["DBLP:journals/nature/LeCunBH15"].doi == "10.1038/nature14539"
    assert refs["DBLP:books/lib/Bishop07"].isbn == "9780387310732"


def test_dblp_crossref_inherits_the_proceedings() -> None:
    refs = by_id(load("dblp.bib"))
    bleu = refs["DBLP:conf/acl/PapineniRWZ02"]
    assert bleu.venue == (
        "Proceedings of the 40th Annual Meeting of the Association for Computational "
        "Linguistics, July 6-12, 2002, Philadelphia, PA, USA"
    )
    assert (bleu.publisher, bleu.year) == ("ACL", 2002)
    assert bleu.title == "Bleu: a Method for Automatic Evaluation of Machine Translation"
    assert bleu.url == "https://aclanthology.org/P02-1040/"
    assert "DBLP:conf/acl/2002" in refs


def test_zotero_biblatex_export() -> None:
    refs = by_id(load("zotero_biblatex.bib"))

    lecun = refs["lecunDeepLearning2015"]
    assert (lecun.year, lecun.venue, lecun.doi) == (2015, "Nature", "10.1038/nature14539")
    assert lecun.fields["date"] == "2015-05"
    assert "object detection & many other domains" in lecun.fields["abstract"]
    assert lecun.fields["abstract"].endswith("error rates fell by 50% on some benchmarks.")
    # Zotero's link to the local PDF is private, and the last field of the entry.
    assert "file" not in lecun.fields
    assert "Deep learning.pdf" not in lecun.raw
    assert lecun.raw.endswith("\tkeywords = {Computer science,Mathematics and computing},\n}")

    transformer = refs["vaswaniAttentionAllYou2017"]
    assert transformer.venue == "Advances in Neural Information Processing Systems"
    assert transformer.authors[6] == Author(family="Kaiser", given="Łukasz")

    brown = refs["brownLanguageModelsAre2020"]
    assert brown.title == "Language Models Are Few-Shot Learners"
    assert (brown.arxiv_id, brown.doi) == ("2005.14165", "10.48550/arxiv.2005.14165")
    assert brown.authors_truncated

    chapter = refs["hochreiterGradientFlowRecurrent2001"]
    assert chapter.title == (
        "Gradient Flow in Recurrent Nets: The Difficulty of Learning Long-Term Dependencies"
    )
    assert chapter.authors[3] == Author(family="Schmidhuber", given="Jürgen")
    assert chapter.venue == "A Field Guide to Dynamical Recurrent Neural Networks"

    assert refs["sutskeverTrainingRecurrentNeural2013"].venue == "University of Toronto"
    book = refs["goodfellowDeepLearning2016"]
    assert (book.isbn, book.publisher) == ("9780262035613", "MIT Press")


def test_hand_written_strings_concatenation_and_months() -> None:
    refs = by_id(load("handwritten.bib"))

    lstm = refs["Hochreiter1997"]
    assert lstm.entry_type == "article"
    assert lstm.title == "Long Short-Term Memory"
    assert lstm.authors == [
        Author(family="Hochreiter", given="Sepp"),
        Author(family="Schmidhuber", given="Jürgen"),
    ]
    assert (lstm.venue, lstm.volume, lstm.issue, lstm.year) == (
        "Neural Computation",
        "9",
        "8",
        1997,
    )
    assert lstm.fields["month"] == "November"
    assert lstm.doi == "10.1162/neco.1997.9.8.1735"

    assert refs["srivastava2014dropout"].venue == "Journal of Machine Learning Research"

    batchnorm = refs["ioffe2015batch"]
    assert batchnorm.venue == "Proceedings of the 32nd International Conference on Machine Learning"
    assert batchnorm.fields["month"] == "July 6–11"
    assert "note" not in batchnorm.fields
    assert batchnorm.volume == "37"


def test_hand_written_latex() -> None:
    refs = by_id(load("handwritten.bib"))
    assert refs["erdos1959random"].authors == [
        Author(family="Erdős", given="P."),
        Author(family="Rényi", given="A."),
    ]
    assert refs["erdos1959random"].title == "On Random Graphs I"
    sorting = refs["ajtai1983sorting"]
    assert sorting.title == "An O(n log n) Sorting Network"
    assert sorting.authors[1] == Author(family="Komlós", given="János")
    assert (
        sorting.venue == "Proceedings of the Fifteenth Annual ACM Symposium on Theory of Computing"
    )
    assert refs["wainwright2009sharp"].title == (
        "Sharp Thresholds for High-Dimensional and Noisy Sparsity Recovery Using "
        "ℓ_1-Constrained Quadratic Programming (Lasso)"
    )
    assert refs["kaggle_titanic"].title == "Titanic – Machine Learning from Disaster"
    assert refs["runs_archive"].authors[1] == Author(family="García", given="Sofía")


def test_hand_written_author_lists() -> None:
    refs = by_id(load("handwritten.bib"))
    silver = refs["silver2017mastering"]
    assert (silver.authors, silver.authors_truncated) == (
        [Author(family="Silver", given="David")],
        True,
    )
    lightning = refs["falcon2019lightning"]
    assert lightning.authors == [
        Author(family="Falcon", given="William"),
        Author(family="The PyTorch Lightning team"),
    ]
    assert refs["acl2002"].authors == [Author(family="Isabelle", given="Pierre")]
    clip = refs["radford2021clip"]
    assert (clip.arxiv_id, clip.authors_truncated) == ("2103.00020", True)


def test_hand_written_comments_and_repeated_keys() -> None:
    result = load("handwritten.bib")
    refs = by_id(result)
    assert "removed2019" not in refs
    assert {"ioffe2015batch", "ioffe2015batch#2"} <= refs.keys()
    copy = refs["ioffe2015batch#2"]
    assert (copy.key, copy.arxiv_id) == ("ioffe2015batch", "1502.03167")
    assert result.problems == [
        BibProblem(
            line=103,
            message=(
                "The key 'ioffe2015batch' is used more than once (first on line 35); "
                "this copy is checked as 'ioffe2015batch#2'."
            ),
        )
    ]


def test_crossref_parent_defined_after_the_child() -> None:
    refs = by_id(load("handwritten.bib"))
    bleu = refs["papineni2002bleu"]
    assert bleu.venue == (
        "Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics"
    )
    assert (bleu.publisher, bleu.year) == ("Association for Computational Linguistics", 2002)
    assert bleu.title == "BLEU: a Method for Automatic Evaluation of Machine Translation"
    assert [author.family for author in bleu.authors] == ["Papineni", "Roukos", "Ward", "Zhu"]
    assert bleu.fields["editor"] == "Pierre Isabelle"


def test_broken_entries_cost_only_themselves() -> None:
    result = load("broken.bib")
    assert [ref.id for ref in result.references] == [
        "goodfellow2014generative",
        "krizhevsky2012imagenet",
        "silver2016missing_comma",
        "mnih2015repeated_field",
        "mnih2013undefined_macro",
        "placeholder_doi",
        "last_entry",
    ]
    assert [(problem.line, problem.message) for problem in result.problems] == [
        (
            9,
            "Could not read @article entry 'kingma2013unclosed': it is not closed before the "
            "next entry starts; it was skipped.",
        ),
        (
            23,
            "Could not read @misc entry 'hinton2015double_comma': a field has no '=' "
            "(a stray comma or word?); it was skipped.",
        ),
        (
            26,
            "Entry 'silver2016missing_comma': a comma seems to be missing before the 'author' "
            "field.",
        ),
        (39, "Entry 'mnih2015repeated_field' sets 'year' more than once; the first value is used."),
        (
            45,
            "Entry 'mnih2013undefined_macro': 'nips_deep_learning_workshop' in the journal field "
            "is not a defined @string, so it is read as text.",
        ),
        (
            49,
            "Entry 'placeholder_doi': 'N/A' in the doi field is not a DOI, so it was ignored.",
        ),
    ]


def test_broken_entries_are_recovered_where_possible() -> None:
    refs = by_id(load("broken.bib"))
    go = refs["silver2016missing_comma"]
    assert go.title == "Mastering the game of Go with deep neural networks and tree search"
    assert [author.family for author in go.authors] == ["Silver", "Huang", "Maddison"]
    assert (go.venue, go.volume, go.year) == ("Nature", "529", 2016)
    assert refs["mnih2015repeated_field"].year == 2015
    assert refs["mnih2013undefined_macro"].venue == "nips_deep_learning_workshop"
    assert refs["placeholder_doi"].doi is None


# --- Locations and raw text ------------------------------------------------------------------


def test_location_uses_the_file_name_and_one_based_lines() -> None:
    entry = "@article{lecun2015,\n  title = {Deep learning},\n  year = 2015,\n}"
    text = f"% header\n\n{entry}\n\n@misc{{other, title = {{X}}}}\n"
    result = parse_bib(text, file="/home/someone/papers/refs.bib")
    first, second = result.references
    assert first.location == Location(file="refs.bib", line=3, end_line=6)
    assert first.raw == entry
    assert second.location == Location(file="refs.bib", line=8, end_line=8)


_PRIVATE_ENTRY = """\
@article{vaswani2017,
\ttitle = {Attention Is All You Need},
\tauthor = {Vaswani, Ashish and Shazeer, Noam},
\tannote = {Read for the thesis; ask {Jane} about
\t  chapter 3},
\tfile = {Full Text PDF:/Users/alice/Zotero/storage/ABCD1234/Vaswani.pdf:application/pdf},
\towner = {alice},
\ttimestamp = {2021.03.04},
\tmendeley-tags = {transformers,to-read},
\tlocal-url = {file://localhost/Users/alice/Papers/vaswani2017.pdf},
\tbdsk-file-1 = {YnBsaXN0MDDUAQIDBAUGJCVYJHZlcnNpb24=},
\tbdsk-file-2 = {YnBsaXN0MDDUAQIDBAUGJCVYJHZlcnNpb25=},
\tlocalfile = {/Users/alice/Papers/vaswani2017.pdf},
\tPDF = "/Users/alice/Papers/vaswani2017.pdf",
\tannotation = alice # { notes},
\tbdsk-url-1 = {https://arxiv.org/abs/1706.03762},
\tyear = 2017
}"""


def test_private_fields_are_dropped_from_fields_and_source_text() -> None:
    text = f"% Zotero, JabRef, Mendeley and BibDesk fields\n{_PRIVATE_ENTRY}\n"
    result = parse_bib(text, file="refs.bib")
    (ref,) = result.references
    assert result.problems == []
    assert sorted(ref.fields) == ["author", "bdsk-url-1", "title", "year"]
    assert ref.raw == (
        "@article{vaswani2017,\n"
        "\ttitle = {Attention Is All You Need},\n"
        "\tauthor = {Vaswani, Ashish and Shazeer, Noam},\n"
        "\tbdsk-url-1 = {https://arxiv.org/abs/1706.03762},\n"
        "\tyear = 2017\n"
        "}"
    )
    assert "alice" not in ref.model_dump_json()
    # The location still spans the entry as it is in the file.
    assert ref.location == Location(file="refs.bib", line=2, end_line=19)


@pytest.mark.parametrize(
    ("text", "raw"),
    [
        (
            "@misc{a, title = {T}, file = {/home/a/x.pdf}, year = 2020}",
            "@misc{a, title = {T}, year = 2020}",
        ),
        ("@misc{a, title = {T}, owner = {alice}}", "@misc{a, title = {T}, }"),
        ("@misc{a,\n  title = {T},\n  file = {/p}}", "@misc{a,\n  title = {T},\n  }"),
        (
            "@misc{a, file = {/p} title = {Missing comma}}",
            "@misc{a,  title = {Missing comma}}",
        ),
        ('@misc(a, title = "T", file = "{/p}" # x)', '@misc(a, title = "T", )'),
    ],
)
def test_private_fields_are_cut_from_one_line_entries(text: str, raw: str) -> None:
    ref = one(text)
    assert ref.raw == raw
    assert "file" not in ref.fields
    assert "owner" not in ref.fields


def test_windows_line_endings() -> None:
    text = "% header\r\n@article{a,\r\n  title = {A},\r\n}\r\n@article{b, title = {B}}\r\n"
    first, second = parse_bib(text).references
    assert (first.location, second.location) == (
        Location(line=2, end_line=4),
        Location(line=5, end_line=5),
    )
    assert "\r" not in first.raw


def test_file_without_entries() -> None:
    assert parse_bib("") == BibParseResult(references=[], problems=[])
    text = '% only comments\n@comment{nothing here}\n@preamble{ "\\relax" }\n'
    assert parse_bib(text) == BibParseResult(references=[], problems=[])


# --- Values ----------------------------------------------------------------------------------


def test_month_macros_resolve_unless_braced() -> None:
    assert one("@misc{a, month = jun}").fields["month"] == "June"
    assert one("@misc{a, month = {jun}}").fields["month"] == "jun"
    assert one('@string{jun = "Jun."} @misc{a, month = jun}').fields["month"] == "Jun."


def test_strings_resolve_case_insensitively_and_concatenate() -> None:
    text = (
        '@string{ACL = "Association for Computational Linguistics"}\n'
        '@string{procacl = "Proceedings of the " # acl}\n'
        "@inproceedings{a, title = {T}, booktitle = procACL # { 2020}, year = 2020}\n"
    )
    assert one(text).venue == "Proceedings of the Association for Computational Linguistics 2020"


def test_undefined_string_is_kept_and_reported() -> None:
    result = parse_bib("@article{a, title = {T}, publisher = Springer}")
    assert result.references[0].publisher == "Springer"
    assert messages(result.problems) == [
        "Entry 'a': 'Springer' in the publisher field is not a defined @string, so it is read "
        "as text."
    ]


def test_entry_types_and_field_names_are_lower_case() -> None:
    ref = one("@ARTICLE{X, TITLE = {T}, Journal = {J}}")
    assert (ref.entry_type, ref.key, ref.title, ref.venue) == ("article", "X", "T", "J")
    assert set(ref.fields) == {"title", "journal"}


def test_parenthesised_entries_and_quoted_values() -> None:
    ref = one('@article(key, title = "The {"}best{"} paper", year = "2001")')
    assert (ref.key, ref.title, ref.year) == ("key", 'The "best" paper', 2001)


def test_unknown_fields_are_kept() -> None:
    ref = one("@article{a, title = {T}, langid = {english}, bdsk-url-1 = {https://x.org}}")
    assert ref.fields["langid"] == "english"
    assert ref.fields["bdsk-url-1"] == "https://x.org"


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ("year = {2017}", 2017),
        ("year = 2017", 2017),
        ("year = {2017a}", 2017),
        ("year = {1999--2001}", 1999),
        ("year = {to appear}", None),
        ("year = {0001}", None),
        ("date = {2017-06-12/2017-06-15}", 2017),
        ("year = {forthcoming}, date = {2016}", 2016),
        ("year = {2015}, date = {2016}", 2015),
    ],
)
def test_year(fields: str, expected: int | None) -> None:
    assert one(f"@misc{{a, title = {{T}}, {fields}}}").year == expected


def test_title_joins_a_biblatex_subtitle() -> None:
    assert one("@book{a, title = {Deep Learning}, subtitle = {A Primer}}").title == (
        "Deep Learning: A Primer"
    )
    assert one("@book{a, title = {Why?}, subtitle = {An Answer}}").title == "Why? An Answer"
    assert one("@book{a, title = {}}").title is None


def test_editors_stand_in_for_missing_authors() -> None:
    ref = one("@proceedings{a, title = {P}, editor = {Doe, Jane and Roe, Richard}}")
    assert ref.authors == [
        Author(family="Doe", given="Jane"),
        Author(family="Roe", given="Richard"),
    ]


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("@article{a, journal = {J}, booktitle = {B}}", "J"),
        ("@article{a, journaltitle = {J}}", "J"),
        ("@inproceedings{a, booktitle = {B}}", "B"),
        ("@phdthesis{a, school = {MIT}}", "MIT"),
        ('@thesis{a, institution = {ETH Z{\\"u}rich}}', "ETH Zürich"),
        ("@techreport{a, institution = {Google}}", "Google"),
        ("@misc{a, institution = {Google}}", None),
        ("@misc{a, howpublished = {NeurIPS Workshop}}", "NeurIPS Workshop"),
        ("@misc{a, howpublished = {\\url{https://example.com}}}", None),
        ("@misc{a, howpublished = {Online at https://example.com}}", None),
    ],
)
def test_venue(entry: str, expected: str | None) -> None:
    assert one(entry).venue == expected


def test_issue_and_pages() -> None:
    ref = one("@article{a, number = {3}, issue = {Spring}, pages = {e1--e10}}")
    assert (ref.issue, ref.pages) == ("3", "e1-e10")
    assert one("@article{a, issue = {Spring}}").issue == "Spring"
    assert one("@article{a, pages = {123 -- 130}}").pages == "123-130"


# --- Identifiers -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ("doi = {10.1038/nature14539}", "10.1038/nature14539"),
        ("doi = {https://doi.org/10.1038/NATURE14539}", "10.1038/nature14539"),
        ("url = {https://doi.org/10.1145/3292500.3330701}", "10.1145/3292500.3330701"),
        (
            "url = {https://link.springer.com/content/pdf/10.1007/s10994-021-05961-4.pdf}",
            "10.1007/s10994-021-05961-4",
        ),
        (
            "url = {https://www.biorxiv.org/content/10.1101/2021.10.04.463034v2.full}",
            "10.1101/2021.10.04.463034",
        ),
        (
            "url = {https://onlinelibrary.wiley.com/doi/10.1002/andp.19053220607/abstract}",
            "10.1002/andp.19053220607",
        ),
        ("url = {https://doi.org/10.1145/123.456?casa_token=abc}", "10.1145/123.456"),
        ("note = {doi:10.1162/neco.1997.9.8.1735.}", "10.1162/neco.1997.9.8.1735"),
        ("howpublished = {\\url{https://doi.org/10.5281/zenodo.123456}}", "10.5281/zenodo.123456"),
        ("url = {https://www.nature.com/articles/nature14539}", None),
        ("doi = {10.1038/../../works/10.1038/nature14539}", None),
    ],
)
def test_doi(fields: str, expected: str | None) -> None:
    assert one(f"@article{{a, title = {{T}}, {fields}}}").doi == expected


def test_doi_field_wins_over_links() -> None:
    ref = one("@article{a, doi = {10.1000/one}, url = {https://doi.org/10.1000/two}}")
    assert ref.doi == "10.1000/one"


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ("eprint = {1706.03762}, archiveprefix = {arXiv}", "1706.03762"),
        ("eprint = {arXiv:1706.03762v5}", "1706.03762"),
        ("eprint = {1706.03762}, eprinttype = {arxiv}", "1706.03762"),
        ("eprint = {9901001}, archiveprefix = {arXiv}, primaryclass = {hep-th}", "hep-th/9901001"),
        ("eprint = {12345678}, eprinttype = {pubmed}", None),
        ("eprint = {1706.03762}, eprinttype = {pubmed}", None),
        ("journal = {arXiv preprint arXiv:1810.04805}", "1810.04805"),
        ("journal = {CoRR}, volume = {abs/1512.03385}", "1512.03385"),
        ("note = {arXiv:2005.14165}", "2005.14165"),
        ("url = {https://arxiv.org/pdf/1412.6980.pdf}", "1412.6980"),
        ("doi = {10.48550/arXiv.2103.00020}", "2103.00020"),
        ("pages = {1706.03762}", None),
    ],
)
def test_arxiv_id(fields: str, expected: str | None) -> None:
    assert one(f"@misc{{a, title = {{T}}, {fields}}}").arxiv_id == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("978-0-262-03561-3", "9780262035613"),
        ("0-262-03561-8", "9780262035613"),
        ("978-0-262-03561-3, 0262035618", "9780262035613"),
        ("not an isbn", None),
    ],
)
def test_isbn(value: str, expected: str | None) -> None:
    assert one(f"@book{{a, title = {{T}}, isbn = {{{value}}}}}").isbn == expected


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ("url = {https://example.com/a\\_b}", "https://example.com/a_b"),
        ("url = {https://example.com/~user}", "https://example.com/~user"),
        ("url = {http://www.cs.toronto.edu/\\~{}hinton/}", "http://www.cs.toronto.edu/~hinton/"),
        ("howpublished = {\\url{https://keras.io}}", "https://keras.io"),
        (
            "howpublished = {\\href{https://example.com/docs}{Documentation}}",
            "https://example.com/docs",
        ),
        ("howpublished = {Available at https://example.com/page.}", "https://example.com/page"),
        ("note = {Available at \\url{https://example.com/x}}", "https://example.com/x"),
        ("note = {Available at https://example.com/x}", None),
        ("url = {https://first.example https://second.example}", "https://first.example"),
    ],
)
def test_url(fields: str, expected: str | None) -> None:
    assert one(f"@misc{{a, title = {{T}}, {fields}}}").url == expected


def test_link_fields_are_read_verbatim() -> None:
    ref = one(
        "@misc{a, url = {https://example.com/a%20b--c~d}, howpublished = {\\url{https://x.org/a%20b}}}"
    )
    assert ref.fields["url"] == "https://example.com/a%20b--c~d"
    assert ref.fields["howpublished"] == "https://x.org/a%20b"


# --- Entries ---------------------------------------------------------------------------------


def test_repeated_keys_get_numbered_ids() -> None:
    text = "@misc{a, title={1}}\n@misc{a, title={2}}\n@misc{a#2, title={3}}\n@misc{a, title={4}}\n"
    result = parse_bib(text)
    assert [(ref.id, ref.key, ref.title) for ref in result.references] == [
        ("a", "a", "1"),
        ("a#2", "a", "2"),
        ("a#2#2", "a#2", "3"),
        ("a#3", "a", "4"),
    ]
    assert messages(result.problems) == [
        "The key 'a' is used more than once (first on line 1); this copy is checked as 'a#2'.",
        "The key 'a' is used more than once (first on line 1); this copy is checked as 'a#3'.",
    ]


def test_ids_that_a_key_already_took_are_skipped() -> None:
    text = "@misc{a,}\n@misc{a#2,}\n@misc{a,}\n@misc{a,}\n@misc{a#3,}\n"
    assert [ref.id for ref in parse_bib(text).references] == ["a", "a#2", "a#3", "a#4", "a#3#2"]


def test_a_key_repeated_many_times_is_numbered_in_linear_time() -> None:
    count = 40_000
    entries = [bib._RawEntry("misc", "a", {}, "@misc{a,}", n + 1, n + 1) for n in range(count)]
    problems: list[BibProblem] = []
    started = time.perf_counter()
    ids = bib._assign_ids(entries, problems)
    elapsed = time.perf_counter() - started
    assert ids[:3] == ["a", "a#2", "a#3"]
    assert ids[-1] == f"a#{count}"
    assert len(set(ids)) == count
    assert len(problems) == count - 1
    # Trying every earlier copy number again took minutes for this many entries.
    assert elapsed < 2.0


def test_entry_without_a_key() -> None:
    result = parse_bib("@misc{x, title = {X}}\n@article{, title = {No key}}\n")
    assert [ref.id for ref in result.references] == ["x", "ref-2"]
    assert result.references[1].key is None
    assert messages(result.problems) == ["An @article entry has no key; it is checked as 'ref-2'."]


def test_repeated_field_keeps_the_first_value_whatever_its_case() -> None:
    result = parse_bib("@misc{a, Title = {First}, title = {Second}}")
    assert result.references[0].title == "First"
    assert messages(result.problems) == [
        "Entry 'a' sets 'title' more than once; the first value is used."
    ]


def test_commented_out_fields_and_stray_words() -> None:
    text = (
        "@article{a,\n"
        "  % note = {old note}\n"
        "  title = {T},\n"
        "  % a remark without a field\n"
        "  journal = {J},\n"
        "  oops year = {2020},\n"
        "}\n"
    )
    result = parse_bib(text)
    ref = result.references[0]
    assert (ref.title, ref.venue, ref.year) == ("T", "J", 2020)
    assert "note" not in ref.fields
    assert messages(result.problems) == [
        "Entry 'a': unexpected text 'oops' before the 'year' field was ignored."
    ]


@pytest.mark.parametrize(
    "text",
    [
        "@article{a,\n  title = {T}\n  % url = {https://example.com}\n}\n",
        "@article{a,\n  title = {T} % the old title was longer\n}\n",
    ],
)
def test_comment_after_the_last_value_is_not_part_of_it(text: str) -> None:
    result = parse_bib(text)
    assert result.references[0].fields == {"title": "T"}
    assert result.problems == []


def test_missing_comma_before_a_commented_line() -> None:
    text = "@article{a,\n  title = {T}\n  % note = {n}\n  publisher = springer,\n}\n"
    result = parse_bib(text)
    assert result.references[0].publisher == "springer"
    assert [(problem.line, problem.message) for problem in result.problems] == [
        (2, "Entry 'a': a comma seems to be missing before the 'publisher' field."),
        (
            4,
            "Entry 'a': 'springer' in the publisher field is not a defined @string, so it is "
            "read as text.",
        ),
    ]


def test_entry_closed_too_early() -> None:
    result = parse_bib("@article{a, title = {T}}, year = {2020},\n}\n")
    assert result.references[0].year is None
    assert result.problems == [
        BibProblem(
            line=1,
            message=(
                "Text outside any entry looks like a field; an entry above may be closed too early."
            ),
        )
    ]


def test_biblatex_containers_are_not_references() -> None:
    text = "@xdata{pub, publisher = {P}}\n@set{group, entryset = {a,b}}\n@misc{a, title = {A}}\n"
    assert [ref.id for ref in parse_bib(text).references] == ["a"]


def test_crossref_problems() -> None:
    text = (
        "@inproceedings{orphan, title = {O}, crossref = {missing}}\n"
        "@inproceedings{loop1, title = {L1}, crossref = {loop2}}\n"
        "@proceedings{loop2, title = {L2}, crossref = {loop1}}\n"
    )
    assert messages(parse_bib(text).problems) == [
        "Entry 'orphan' cross-references 'missing', which is not in this file.",
        "Entry 'loop2' is part of a crossref loop; nothing was inherited.",
    ]


def test_crossref_keys_match_without_case_and_chains_resolve() -> None:
    text = (
        "@inproceedings{paper, title = {P}, crossref = {VOLUME}}\n"
        "@proceedings{volume, title = {Volume}, crossref = {series}}\n"
        "@mvproceedings{series, title = {Series}, publisher = {Pub}, year = {2001}}\n"
    )
    paper = parse_bib(text).references[0]
    assert (paper.title, paper.venue, paper.publisher, paper.year) == ("P", "Volume", "Pub", 2001)


# --- load_bib --------------------------------------------------------------------------------


def write(tmp_path: Path, data: bytes, name: str = "refs.bib") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_load_bib_strips_a_byte_order_mark(tmp_path: Path) -> None:
    result = load_bib(write(tmp_path, "\ufeff@article{a, title = {Müller}}".encode()))
    assert [(ref.key, ref.title) for ref in result.references] == [("a", "Müller")]
    assert result.references[0].location == Location(file="refs.bib", line=1, end_line=1)


def test_load_bib_reads_utf16_with_a_byte_order_mark(tmp_path: Path) -> None:
    result = load_bib(write(tmp_path, "@article{a, title = {Müller}}".encode("utf-16")))
    assert result.references[0].title == "Müller"
    assert result.problems == []


def test_load_bib_falls_back_to_latin1(tmp_path: Path) -> None:
    result = load_bib(write(tmp_path, "@article{a, title = {Müller}}".encode("latin-1")))
    assert result.references[0].title == "Müller"
    assert result.problems == [
        BibProblem(
            line=None,
            message="The file is not valid UTF-8, so it was read as Latin-1; accents may be wrong.",
        )
    ]


def test_load_bib_refuses_files_over_10_mb(tmp_path: Path) -> None:
    path = tmp_path / "huge.bib"
    with path.open("wb") as handle:
        handle.seek(bib.MAX_FILE_BYTES)
        handle.write(b"\n")
    with pytest.raises(InputError, match=r"huge\.bib is larger than 10 MB"):
        load_bib(path)


def test_load_bib_reports_unreadable_paths(tmp_path: Path) -> None:
    with pytest.raises(InputError, match=r"Cannot read missing\.bib"):
        load_bib(tmp_path / "missing.bib")
    with pytest.raises(InputError, match=r"Cannot read"):
        load_bib(tmp_path)


def test_load_bib_refuses_binary_files(tmp_path: Path) -> None:
    with pytest.raises(InputError, match=r"paper\.pdf is not a text file"):
        load_bib(write(tmp_path, b"%PDF-1.7\n\x00\x01\x02binary", name="paper.pdf"))


def test_load_bib_without_any_readable_entry(tmp_path: Path) -> None:
    path = write(tmp_path, b"% refs\n@article{broken, title = {Unclosed\n")
    with pytest.raises(InputError, match=r"No entries could be read from refs\.bib \(line 2\): "):
        load_bib(path)


def test_load_bib_accepts_an_empty_file(tmp_path: Path) -> None:
    assert load_bib(write(tmp_path, b"")) == BibParseResult(references=[], problems=[])


# --- Robustness ------------------------------------------------------------------------------


def test_a_splitter_crash_costs_only_the_block_that_caused_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_parse_string = bib.parse_string

    def fragile(text: str, parse_stack: Any = None) -> Any:
        if "@article{trigger" in text:
            raise RuntimeError("internal splitter error")
        return real_parse_string(text, parse_stack=parse_stack)

    monkeypatch.setattr(bib, "parse_string", fragile)
    text = "@article{a, title = {A}}\n@article{trigger, title = {B}}\n@article{c,\n  title = {C}}\n"
    result = parse_bib(text)
    assert [(ref.id, ref.location.line if ref.location else None) for ref in result.references] == [
        ("a", 1),
        ("c", 3),
    ]
    assert result.problems == [
        BibProblem(line=2, message="This part of the file could not be read and was skipped.")
    ]


def test_parse_bib_does_not_echo_bibtexparser_warnings(caplog: pytest.LogCaptureFixture) -> None:
    parse_bib("@article{a, title = {Unclosed\n@article{b, title = {B}}\n")
    assert not [record for record in caplog.records if record.name.startswith("bibtexparser")]


_BIB_PIECES = st.sampled_from(
    [
        "@article{",
        "@string{",
        "@comment{",
        "@preamble{",
        "@misc(",
        "@",
        "key",
        ",",
        "=",
        "{",
        "}",
        "(",
        ")",
        '"',
        "#",
        "%",
        "\n",
        " ",
        "title",
        "author",
        "crossref",
        "doi",
        " and ",
        "jan",
        "2020",
        "\\'e",
        "$x$",
        "\\url{",
        "https://doi.org/10.1000/x",
    ]
)


@settings(max_examples=300, deadline=None)
@given(st.lists(_BIB_PIECES, max_size=60).map("".join))
def test_parse_bib_never_raises_on_bib_like_text(text: str) -> None:
    result = parse_bib(text)
    ids = [ref.id for ref in result.references]
    assert len(ids) == len(set(ids))


@settings(deadline=None)
@given(st.text())
def test_parse_bib_never_raises_on_any_text(text: str) -> None:
    assert isinstance(parse_bib(text), BibParseResult)


def test_astronomy_journal_macros_become_journal_names() -> None:
    from citevet.extract.bib import parse_bib

    text = """@article{ads1, author = {Smith, J.}, title = {Rings of Saturn}, journal = {\\icarus},
    year = 2017}
    @article{ads2, author = {Doe, A.}, title = {Stellar winds}, journal = \\mnras, year = 2015}
    @article{plain, author = {Roe, B.}, title = {Comets}, journal = {\\emph{Science}},
    year = 2001}"""
    refs = {ref.key: ref for ref in parse_bib(text).references}
    assert refs["ads1"].venue == "Icarus"
    assert refs["ads2"].venue == "Monthly Notices of the Royal Astronomical Society"
    assert refs["plain"].venue == "Science"
