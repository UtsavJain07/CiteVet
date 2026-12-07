from __future__ import annotations

import codecs
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from unit.fix.builders import (
    Builder,
    major,
    match_of,
    minor,
    mismatch,
    report_for,
    suggest,
    unmatched,
    verified,
    work,
)

from citevet.errors import InputError
from citevet.extract.bib import parse_bib
from citevet.fix import (
    ALL_KINDS,
    Change,
    FixKind,
    backup_path,
    fix_bib_text,
    read_bib_file,
    summary_lines,
    unified_diff,
    write_atomically,
    write_backup,
)
from citevet.fix.bibtex import rewrite_entry
from citevet.models import (
    Author,
    FieldName,
    Flag,
    Reference,
    Verdict,
)

FIXTURES = Path(__file__).parents[2] / "fixtures" / "bib"
SAMPLE = Path(__file__).parents[3] / "examples" / "sample.bib"
BIB_FILES = [*sorted(FIXTURES.glob("*.bib")), SAMPLE]


def fixed(text: str, builders: Mapping[str, Builder], **options: Any) -> str:
    return fix_bib_text(text, report_for(text, builders), **options).text


# --- field changes --------------------------------------------------------------------------------

DEVLIN = """@inproceedings{devlin2019bert,
  title     = {{BERT}: Pre-training of Deep Bidirectional Transformers for Language Understanding},
  author    = {Smith, John and Garcia, Maria and Chen, Wei},
  booktitle = {Proceedings of NAACL-HLT},
  year      = {2019}
}
"""
BERT_AUTHORS = [
    Author(family="Devlin", given="Jacob"),
    Author(family="Chang", given="Ming-Wei"),
    Author(family="Lee", given="Kenton"),
    Author(family="Toutanova", given="Kristina"),
]
WRONG_FIRST = major(FieldName.AUTHORS, "First author John Smith is not in the record's author list")


def test_major_author_issues_get_the_records_authors() -> None:
    result = fix_bib_text(
        DEVLIN,
        report_for(DEVLIN, {"devlin2019bert": mismatch(work(authors=BERT_AUTHORS), WRONG_FIRST)}),
    )
    assert result.text == DEVLIN.replace(
        "{Smith, John and Garcia, Maria and Chen, Wei}",
        "{Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina}",
    )
    (entry,) = result.entries
    assert entry.changes == (
        Change(
            FixKind.AUTHORS,
            "author",
            "Smith, John and Garcia, Maria and Chen, Wei",
            "Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina",
        ),
    )
    assert (entry.key, entry.line, entry.comments, entry.notes) == ("devlin2019bert", 1, (), ())


def test_cited_initials_stay_initials() -> None:
    text = DEVLIN.replace("Smith, John and Garcia, Maria and Chen, Wei", "Smith, J. and Garcia, M.")
    out = fixed(text, {"devlin2019bert": mismatch(work(authors=BERT_AUTHORS), WRONG_FIRST)})
    assert "author    = {Devlin, J. and Chang, M.-W. and Lee, K. and Toutanova, K.}," in out


def test_a_truncated_author_list_stays_truncated() -> None:
    text = DEVLIN.replace("Smith, John and Garcia, Maria and Chen, Wei", "Smith, John and others")
    out = fixed(text, {"devlin2019bert": mismatch(work(authors=BERT_AUTHORS), WRONG_FIRST)})
    assert "author    = {Devlin, Jacob and others}," in out


def test_authors_read_from_editors_are_not_replaced() -> None:
    text = "@book{b,\n  title  = {Handbook},\n  editor = {Smith, John},\n  year   = {2001}\n}\n"
    out = fixed(text, {"b": mismatch(work(authors=BERT_AUTHORS), WRONG_FIRST)})
    assert out == (
        "% CiteVet: mismatch: first author John Smith is not in the record's author list\n" + text
    )


def test_a_major_year_issue_gets_the_records_year() -> None:
    issue = major(FieldName.YEAR, "Year differs: cited 2019, record 2017", "2019", "2017")
    out = fixed(DEVLIN, {"devlin2019bert": mismatch(work(year=2017), issue)})
    assert out == DEVLIN.replace("{2019}", "{2017}")


def test_the_year_goes_into_a_biblatex_date_when_there_is_no_year() -> None:
    text = "@article{z,\n\ttitle = {Deep Learning},\n\tdate = {2012-05},\n}\n"
    issue = major(FieldName.YEAR, "Year differs: cited 2012, record 2015")
    assert fixed(text, {"z": mismatch(work(year=2015), issue)}) == text.replace(
        "{2012-05}", "{2015}"
    )


def test_minor_issues_are_left_alone() -> None:
    notes = [
        minor(FieldName.YEAR, "Year differs: cited 2019, record 2018"),
        minor(FieldName.TITLE, "Title differs slightly"),
        minor(FieldName.AUTHORS, "The citation lists 3 of the record's 4 authors"),
    ]
    out = fixed(DEVLIN, {"devlin2019bert": verified(issues=notes, match=match_of(work(year=2018)))})
    assert out == DEVLIN


VENUE = major(FieldName.VENUE, "Venue differs: cited ICML, record NeurIPS", "ICML", "NeurIPS")
NEURIPS = "Advances in Neural Information Processing Systems"


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (
            "@article{a,\n  title   = {T},\n  journal = {Science},\n  year    = {2015}\n}\n",
            f"@article{{a,\n  title   = {{T}},\n  journal = {{{NEURIPS}}},\n"
            "  year    = {2015}\n}\n",
        ),
        (
            "@article{a,\n\ttitle = {T},\n\tjournaltitle = {Science},\n}\n",
            f"@article{{a,\n\ttitle = {{T}},\n\tjournaltitle = {{{NEURIPS}}},\n}}\n",
        ),
        (
            "@inproceedings{a,\n  title     = {T},\n  booktitle = {ICML},\n}\n",
            f"@inproceedings{{a,\n  title     = {{T}},\n  booktitle = {{{NEURIPS}}},\n}}\n",
        ),
        (
            "@incollection{a,\n  title = {T},\n  year = {2001}\n}\n",
            "@incollection{a,\n  title = {T},\n  year = {2001},\n"
            f"  booktitle = {{{NEURIPS}}}\n}}\n",
        ),
        (
            "@article{a,\n  title = {T},\n  journal = {Nature \\& Science}\n}\n",
            f"@article{{a,\n  title = {{T}},\n  journal = {{{NEURIPS}}}\n}}\n",
        ),
    ],
)
def test_the_venue_goes_where_the_entry_type_keeps_it(entry: str, expected: str) -> None:
    assert fixed(entry, {"a": mismatch(work(venue=NEURIPS), VENUE)}) == expected


def test_new_values_are_latex_escaped_and_keep_unicode() -> None:
    text = "@article{a,\n  title   = {T},\n  journal = {Science}\n}\n"
    record = work(venue="Physik & Chemie_Revue — Zürich 100%")
    out = fixed(text, {"a": mismatch(record, VENUE)})
    assert "journal = {Physik \\& Chemie\\_Revue — Zürich 100\\%}" in out
    assert parse_bib(out).references[0].venue == "Physik & Chemie_Revue — Zürich 100%"


def test_a_macro_reference_becomes_the_literal_value_and_the_summary_says_so() -> None:
    text = (
        "@string{jmlr = {Journal of Machine Learning Research}}\n\n"
        "@article{srivastava2014dropout,\n"
        "  title   = {Dropout},\n"
        "  journal = jmlr,\n"
        "  year    = {2014}\n"
        "}\n"
    )
    result = fix_bib_text(
        text, report_for(text, {"srivastava2014dropout": mismatch(work(venue="Nature"), VENUE)})
    )
    assert result.text == text.replace("journal = jmlr,", "journal = {Nature},")
    assert result.entries[0].notes == (
        "journal used the @string macro jmlr; the literal value was written in its place",
    )
    assert summary_lines(result) == [
        "srivastava2014dropout (line 3): journal: jmlr → Nature",
        "srivastava2014dropout (line 3): journal used the @string macro jmlr; the literal value "
        "was written in its place",
    ]


# --- DOIs -----------------------------------------------------------------------------------------


def test_a_suggested_doi_is_added() -> None:
    out = fixed(DEVLIN, {"devlin2019bert": suggest("10.18653/v1/n19-1423")})
    assert out == DEVLIN.replace(
        "  year      = {2019}\n}", "  year      = {2019},\n  doi       = {10.18653/v1/n19-1423}\n}"
    )


KUHN = "@book{kuhn,\n  title = {The Structure of Scientific Revolutions},\n  year = {1962}\n}\n"
REPRINT = "10.7208/chicago/9780226458106.001.0001"


def test_a_suggested_doi_of_another_edition_is_not_added() -> None:
    builder = verified(
        match=match_of(work(year=1996, years=[1996], doi=REPRINT)),
        flags=[Flag.DOI_SUGGESTED],
        suggested_doi=REPRINT,
    )
    result = fix_bib_text(KUHN, report_for(KUHN, {"kuhn": builder}))
    assert result.text == KUHN
    assert result.entries[0].notes == (
        f"doi {REPRINT} was not added: the record is from 1996 while the entry says 1962, so "
        "the DOI may belong to another edition or version",
    )


@pytest.mark.parametrize("years", [[1963], [1962, 1996], []])
def test_a_suggested_doi_from_the_cited_year_is_added(years: list[int]) -> None:
    builder = verified(
        match=match_of(work(years=years, doi=REPRINT)),
        flags=[Flag.DOI_SUGGESTED],
        suggested_doi=REPRINT,
    )
    assert f"doi = {{{REPRINT}}}" in fixed(KUHN, {"kuhn": builder})


def test_a_suggested_doi_is_added_when_the_year_is_fixed_with_it() -> None:
    issue = major(FieldName.YEAR, "Year differs: cited 2012, record 2015")
    builder = mismatch(
        work(year=2015, doi="10.1/x"), issue, flags=[Flag.DOI_SUGGESTED], suggested_doi="10.1/x"
    )
    text = "@article{a,\n  title = {T},\n  year = {2012}\n}\n"
    assert fixed(text, {"a": builder}) == (
        "@article{a,\n  title = {T},\n  year = {2015},\n  doi = {10.1/x}\n}\n"
    )


def test_a_suggested_doi_replaces_a_placeholder() -> None:
    text = "@article{p,\n  title  = {Sequence to Sequence},\n  doi    = {N/A},\n}\n"
    out = fixed(text, {"p": suggest("10.5555/2969033.2969173")})
    assert out == text.replace("{N/A}", "{10.5555/2969033.2969173}")


def test_underscores_in_dois_follow_the_file() -> None:
    plain = DEVLIN
    dblp = DEVLIN + "\n@misc{other,\n  doi = {10.1007/978-3-319-10590-1\\_53}\n}\n"
    doi = "10.1007/978-3-319-10590-1_54"
    assert "doi       = {10.1007/978-3-319-10590-1_54}" in fixed(
        plain, {"devlin2019bert": suggest(doi)}
    )
    assert "doi       = {10.1007/978-3-319-10590-1\\_54}" in fixed(
        dblp, {"devlin2019bert": suggest(doi)}
    )


def test_a_wrong_doi_is_replaced_and_its_resolver_link_follows() -> None:
    text = (
        "@inproceedings{DBLP:conf/eccv/ZeilerF14,\n"
        "  title        = {Visualizing and Understanding Convolutional Networks},\n"
        "  url          = {https://doi.org/10.1007/978-3-319-10590-1\\_99},\n"
        "  doi          = {10.1007/978-3-319-10590-1\\_99},\n"
        "  bibsource    = {dblp computer science bibliography, https://dblp.org}\n"
        "}\n"
    )
    issue = major(FieldName.DOI, "DOI 10.1007/978-3-319-10590-1_99 is not registered")
    record = work(doi="10.1007/978-3-319-10590-1_53")
    out = fixed(text, {"DBLP:conf/eccv/ZeilerF14": mismatch(record, issue)})
    assert out == text.replace("\\_99", "\\_53")


def test_a_wrong_doi_written_only_as_a_link_is_corrected_in_the_link() -> None:
    text = "@article{d,\n  title = {T},\n  url   = {https://dx.doi.org/10.1234/WRONG}\n}\n"
    issue = major(FieldName.DOI, "DOI 10.1234/wrong belongs to another work: Other")
    out = fixed(text, {"d": mismatch(work(doi="10.1234/right"), issue)})
    assert out == text.replace("10.1234/WRONG", "10.1234/right")


def test_a_wrong_doi_without_a_record_doi_is_left_with_a_comment() -> None:
    text = "@article{d,\n  title = {T},\n  doi   = {10.1234/nope}\n}\n"
    issue = major(FieldName.DOI, "DOI 10.1234/nope is not registered")
    assert fixed(text, {"d": mismatch(work(), issue)}) == (
        "% CiteVet: mismatch: DOI 10.1234/nope is not registered\n" + text
    )


WRONG_DOI_ENTRY = "@article{d,\n  title = {T},\n  doi   = {10.1234/nope}\n}\n"
WRONG_DOI = major(FieldName.DOI, "DOI 10.1234/nope belongs to another work: Other")
WRONG_DOI_COMMENT = "% CiteVet: mismatch: DOI 10.1234/nope belongs to another work: Other\n"


@pytest.mark.parametrize(
    "text", [WRONG_DOI_ENTRY, WRONG_DOI_COMMENT + WRONG_DOI_ENTRY], ids=["new", "commented"]
)
def test_a_wrong_doi_the_record_cannot_replace_is_left_with_a_comment(text: str) -> None:
    builders = {"d": mismatch(work(doi="10.1234/right\\"), WRONG_DOI)}
    result = fix_bib_text(text, report_for(text, builders))
    assert result.text == WRONG_DOI_COMMENT + WRONG_DOI_ENTRY
    assert result.entries[0].notes == (
        "doi was left as it is: the record's value has unbalanced braces or ends in a "
        "backslash, which would break the entry",
    )


# --- comments -------------------------------------------------------------------------------------

THREE = """% Real references first.

@article{smith2021quantum,
  title   = {Quantum gradient descent for sparse hypergraph transformers},
  year    = {2021}
}

@online{pytorch,
  title   = {PyTorch documentation},
  url     = {https://pytorch.org/docs/stable/}
}

@inproceedings{tran2019robust,
  title     = {Robust federated distillation under adversarial label noise},
  year      = {2019}
}
"""
NOTES: dict[str, Builder] = {
    "smith2021quantum": unmatched(
        Verdict.NOT_FOUND, "Not found in Crossref, Semantic Scholar or OpenAlex"
    ),
    "pytorch": unmatched(Verdict.CANT_CHECK, "Web pages are outside the databases searched"),
    "tran2019robust": unmatched(
        Verdict.INCOMPLETE,
        "No match in Semantic Scholar and OpenAlex; couldn't reach Crossref (HTTP 503)",
    ),
}
THREE_COMMENTED = (
    THREE.replace(
        "@article{smith",
        "% CiteVet: not found in Crossref, Semantic Scholar or OpenAlex\n@article{smith",
    )
    .replace(
        "@online{",
        "% CiteVet: can't check: web pages are outside the databases searched\n@online{",
    )
    .replace(
        "@inproceedings{",
        "% CiteVet: incomplete: no match in Semantic Scholar and OpenAlex; couldn't reach "
        "Crossref (HTTP 503)\n@inproceedings{",
    )
)


def test_entries_without_a_match_get_a_comment_and_no_other_change() -> None:
    assert fixed(THREE, NOTES) == THREE_COMMENTED


def test_comments_are_not_repeated_when_fixing_again() -> None:
    again = fix_bib_text(THREE_COMMENTED, report_for(THREE_COMMENTED, NOTES))
    assert again.text == THREE_COMMENTED
    assert not again.changed
    assert again.entries == ()


def test_comments_that_no_longer_apply_are_replaced_or_removed() -> None:
    builders = {
        "smith2021quantum": verified(),
        "pytorch": NOTES["pytorch"],
        "tran2019robust": unmatched(Verdict.NOT_FOUND, "Not found in Crossref"),
    }
    result = fix_bib_text(THREE_COMMENTED, report_for(THREE_COMMENTED, builders))
    assert result.text == (
        THREE.replace(
            "@online{",
            "% CiteVet: can't check: web pages are outside the databases searched\n@online{",
        ).replace("@inproceedings{", "% CiteVet: not found in Crossref\n@inproceedings{")
    )
    notes = {entry.key: entry.notes for entry in result.entries}
    assert notes["smith2021quantum"] == (
        "the % CiteVet: lines above it no longer apply and were removed",
    )


def test_comments_can_be_turned_off() -> None:
    kinds = ALL_KINDS - {FixKind.COMMENTS}
    assert fixed(THREE, NOTES, kinds=kinds) == THREE
    assert fixed(THREE_COMMENTED, {"smith2021quantum": verified()}, kinds=kinds) == (
        THREE_COMMENTED
    )


def test_flags_become_comments() -> None:
    text = "@article{maldacena1999large,\n  title = {The Large N limit},\n  year = {1997}\n}\n"
    retracted = work(doi="10.1016/s0140-6736(97)11096-0", is_retracted=True)
    builder = verified(
        match=match_of(retracted),
        flags=[Flag.RETRACTED, Flag.DUPLICATE, Flag.PUBLISHED_VERSION],
        duplicate_of="lecun2015deep",
        published_version="10.1023/a:1026654312961",
    )
    assert fixed(text, {"maldacena1999large": builder}) == (
        "% CiteVet: retracted: https://doi.org/10.1016/s0140-6736(97)11096-0\n"
        "% CiteVet: duplicate of lecun2015deep\n"
        "% CiteVet: published version: https://doi.org/10.1023/a:1026654312961\n" + text
    )


def test_a_major_issue_no_field_change_fixes_becomes_a_comment() -> None:
    issue = major(FieldName.TITLE, "Title does not match the record", "BERT", "Other title")
    out = fixed(DEVLIN, {"devlin2019bert": mismatch(work(), issue)})
    assert out == (
        "% CiteVet: mismatch: title does not match the record (record: Other title)\n" + DEVLIN
    )


def test_issues_of_kinds_turned_off_are_named_in_the_comment() -> None:
    kinds = {FixKind.YEAR, FixKind.COMMENTS}
    year = major(FieldName.YEAR, "Year differs: cited 2019, record 2017")
    out = fixed(
        DEVLIN,
        {"devlin2019bert": mismatch(work(year=2017, authors=BERT_AUTHORS), WRONG_FIRST, year)},
        kinds=kinds,
    )
    assert out == (
        "% CiteVet: mismatch: first author John Smith is not in the record's author list\n"
        + DEVLIN.replace("{2019}", "{2017}")
    )


def test_comment_text_cannot_start_an_entry_or_break_a_line() -> None:
    summary = "Not found in Crossref\n@article{x, or \x1b]2;title\x07 here"
    out = fixed(DEVLIN, {"devlin2019bert": unmatched(Verdict.NOT_FOUND, summary)})
    first = out.splitlines()[0]
    assert first == "% CiteVet: not found in Crossref (at)article{x, or ]2;title here"
    assert len(parse_bib(out).references) == 1


def test_a_comment_goes_on_its_own_line_when_the_entry_does_not_start_one() -> None:
    text = "@misc{a, title = {A}} @misc{b, title = {B}}\n"
    out = fixed(text, {"b": unmatched(Verdict.NOT_FOUND, "Not found in Crossref")})
    assert (
        out == "@misc{a, title = {A}} \n% CiteVet: not found in Crossref\n@misc{b, title = {B}}\n"
    )


# --- odd files ------------------------------------------------------------------------------------


def test_crlf_files_stay_crlf() -> None:
    text = (THREE + DEVLIN).replace("\n", "\r\n")
    builders = {**NOTES, "devlin2019bert": suggest("10.18653/v1/n19-1423")}
    out = fixed(text, builders)
    assert re.search(r"(?<!\r)\n", out) is None
    with_doi = DEVLIN.replace("{2019}\n}", "{2019},\n  doi       = {10.18653/v1/n19-1423}\n}")
    assert out == (THREE_COMMENTED + with_doi).replace("\n", "\r\n")


def test_duplicate_keys_edit_the_copy_the_result_is_for() -> None:
    text = DEVLIN + "\n" + DEVLIN
    out = fixed(text, {"devlin2019bert#2": suggest("10.18653/v1/n19-1423")})
    first, second = out.split("\n\n")
    assert first + "\n" == DEVLIN
    assert "doi       = {10.18653/v1/n19-1423}" in second


def test_duplicate_keys_on_one_line_edit_the_copy_the_result_is_for() -> None:
    text = "@misc{k, title = {First}, year = {2000}} @misc{k, title = {Second}, year = {1999}}\n"
    wrong_year = major(FieldName.YEAR, "Year 1999 differs from the record's 2017")
    out = fixed(text, {"k#2": mismatch(work(year=2017), wrong_year)})
    assert out == text.replace("{1999}", "{2017}")
    first = fixed(text, {"k": mismatch(work(year=2017), wrong_year)})
    assert first == text.replace("{2000}", "{2017}")


def test_a_line_with_more_copies_than_the_report_knows_is_left_alone() -> None:
    single = "@misc{k, title = {First}, year = {2000}}\n"
    wrong_year = major(FieldName.YEAR, "Year 2000 differs from the record's 2017")
    report = report_for(single, {"k": mismatch(work(year=2017), wrong_year)})
    doubled = single.rstrip("\n") + " @misc{k, title = {Second}, year = {1999}}\n"
    result = fix_bib_text(doubled, report)
    assert result.text == doubled
    assert result.warnings == (
        "k (line 1): the entry could not be found as written, so it was left as it is",
    )


@pytest.mark.parametrize(
    "text",
    [
        "@misc{k, title = {A @misc{k, year = {1}} B} junk, year = {2000}} "
        "@misc{k, title = {C}, year = {1999}}\n",
        "@misc{k, title = {A \\@misc{k, year = {1}} B} junk, year = {2000}} "
        "@misc{k, title = {C}, year = {1999}}\n",
        "@misc{k, title = {A}, year = 2000 junk} "
        "@misc{k, note = {@misc{k, year = {1}}}, year = {1999}}\n",
    ],
    ids=["in-a-title", "after-a-backslash", "in-a-note"],
)
def test_a_line_where_entries_cannot_be_told_from_values_is_left_alone(text: str) -> None:
    wrong_year = major(FieldName.YEAR, "Year differs from the record's 2017")
    for ref_id in ("k", "k#2"):
        builders = {ref_id: mismatch(work(year=2017), wrong_year)}
        result = fix_bib_text(text, report_for(text, builders))
        assert result.text == text, ref_id
        assert result.warnings == (
            "k (line 1): the entry could not be found as written, so it was left as it is",
        )


@pytest.mark.parametrize(
    "text",
    [
        "@misc{k, note = {see @misc{j, x} and @article{k, y}}, year = {2000}}\n",
        "@misc{k, year = {2000}} @misc{k,\n  year = {1999}\n}\n",
    ],
    ids=["other-keys-in-a-value", "a-copy-ending-below"],
)
def test_other_entries_and_text_like_them_on_the_line_do_not_stop_a_fix(text: str) -> None:
    wrong_year = major(FieldName.YEAR, "Year 2000 differs from the record's 2017")
    out = fixed(text, {"k": mismatch(work(year=2017), wrong_year)})
    assert out == text.replace("{2000}", "{2017}")


def test_a_record_value_that_would_break_the_entry_is_left_out() -> None:
    for doi in ("10.1000/x\\", "10.1000/a{b", "10.1000/a}b"):
        result = fix_bib_text(DEVLIN, report_for(DEVLIN, {"devlin2019bert": suggest(doi)}))
        assert result.text == DEVLIN, doi
        assert result.entries[0].notes == (
            "doi was left as it is: the record's value has unbalanced braces or ends in a "
            "backslash, which would break the entry",
        )
    balanced = fixed(DEVLIN, {"devlin2019bert": suggest("10.1000/{x}")})
    assert "doi       = {10.1000/\\{x\\}}" in balanced


def test_an_entry_that_cannot_be_rewritten_does_not_stop_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = DEVLIN + "\n" + DEVLIN.replace("devlin2019bert", "other")

    def picky(raw: str, changes: Mapping[str, str]) -> str:
        if "devlin2019bert" in raw:
            raise ValueError("the new value of doi has unbalanced braces")
        return rewrite_entry(raw, changes)

    monkeypatch.setattr("citevet.fix.rewrite_entry", picky)
    builders = {"devlin2019bert": suggest("10.1000/a"), "other": suggest("10.1000/b")}
    result = fix_bib_text(text, report_for(text, builders))
    first, second = result.text.split("\n\n")
    assert first + "\n" == DEVLIN
    assert "doi       = {10.1000/b}" in second
    assert result.entries[0].changes == ()
    assert result.entries[0].notes == (
        "its fields were left as they are: the new value of doi has unbalanced braces",
    )


def test_issues_an_entry_cannot_be_rewritten_to_fix_are_left_with_a_comment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(raw: str, changes: Mapping[str, str]) -> str:
        raise ValueError("the new value of doi has unbalanced braces")

    monkeypatch.setattr("citevet.fix.rewrite_entry", refuse)
    title = major(FieldName.TITLE, "Title does not match the record")
    builders = {"d": mismatch(work(doi="10.1234/right"), WRONG_DOI, title)}
    result = fix_bib_text(WRONG_DOI_ENTRY, report_for(WRONG_DOI_ENTRY, builders))
    assert result.text == (
        "% CiteVet: mismatch: DOI 10.1234/nope belongs to another work: Other; title does not "
        "match the record\n" + WRONG_DOI_ENTRY
    )
    assert result.entries[0].changes == ()


def test_an_entry_over_many_lines_is_edited_in_place() -> None:
    names = [f"Author{index}, Given{index}" for index in range(40)]
    lines = " and\n                  ".join(names)
    text = (
        "@inproceedings{long,\n"
        f"  author       = {{{lines}}},\n"
        "  title        = {A paper with many authors},\n"
        "  year         = {2010}\n"
        "}\n"
    )
    record = [Author(family=f"Person{index}", given=f"Given{index}") for index in range(41)]
    out = fixed(text, {"long": mismatch(work(authors=record), WRONG_FIRST)})
    out_lines = out.splitlines()
    assert len(out_lines) == len(text.splitlines()) + 1
    assert out_lines[1] == "  author       = {Person0, Given0 and"
    assert out_lines[41] == "                  Person40, Given40},"
    assert out_lines[42:] == text.splitlines()[41:]
    assert len(parse_bib(out).references[0].authors) == 41


def test_crossref_parents_get_no_doi_because_their_children_would_inherit_it() -> None:
    text = (
        "@inproceedings{papineni2002bleu,\n"
        "  title    = {{BLEU}: a Method for Automatic Evaluation of Machine Translation},\n"
        "  crossref = {acl2002},\n"
        "}\n\n"
        "@proceedings{acl2002,\n"
        "  title     = {Proceedings of the 40th Annual Meeting of the ACL},\n"
        "  year      = {2002},\n"
        "}\n"
    )
    result = fix_bib_text(text, report_for(text, {"acl2002": suggest("10.3115/1073083")}))
    assert result.text == text
    assert result.entries[0].notes == (
        "doi 10.3115/1073083 was not added: other entries cross-reference this one and would "
        "inherit it",
    )
    child = fixed(text, {"papineni2002bleu": suggest("10.3115/1073083.1073135")})
    assert "  crossref = {acl2002},\n  doi      = {10.3115/1073083.1073135},\n}" in child


def test_an_entry_that_is_not_where_the_report_says_is_left_alone() -> None:
    report = report_for(DEVLIN, {"devlin2019bert": suggest("10.18653/v1/n19-1423")})
    moved = "\n\n" + DEVLIN
    result = fix_bib_text(moved, report)
    assert result.text == moved
    assert result.warnings == (
        "devlin2019bert (line 1): the entry could not be found as written, so it was left as it is",
    )


def test_fields_a_latin1_file_cannot_store_become_latex_accents() -> None:
    record = work(authors=[Author(family="Kaiser", given="Łukasz"), Author(family="Müller")])
    out = fixed(DEVLIN, {"devlin2019bert": mismatch(record, WRONG_FIRST)}, encoding="latin-1")
    assert "author    = {Kaiser, {\\L}ukasz and Müller}," in out
    out.encode("latin-1")


def test_a_value_with_no_latin1_or_latex_form_is_left_out_with_a_comment() -> None:
    record = work(authors=[Author(family="王", given="小明")])
    result = fix_bib_text(
        DEVLIN,
        report_for(DEVLIN, {"devlin2019bert": mismatch(record, WRONG_FIRST)}),
        encoding="latin-1",
    )
    assert result.text == (
        "% CiteVet: mismatch: first author John Smith is not in the record's author list\n" + DEVLIN
    )
    assert result.entries[0].notes == (
        "author was left as it is: the record's value has characters this file's encoding "
        "(latin-1) cannot store",
    )


# --- properties -----------------------------------------------------------------------------------


def _variants(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [text, text.replace("\n", "\r\n")]


TEXTS = [text for path in BIB_FILES for text in _variants(path)]


@pytest.mark.parametrize("text", TEXTS)
def test_nothing_to_fix_returns_the_file_byte_for_byte(text: str) -> None:
    result = fix_bib_text(text, report_for(text))
    assert result.text == text
    assert (result.entries, result.warnings) == ((), ())
    assert result.diff("refs.bib") == ""


def _span(text: str, ref: Reference) -> tuple[int, int]:
    """Offsets of the lines a reference spans."""
    starts = [0, *(match.end() for match in re.finditer(r"\r\n|\r|\n", text))]
    assert ref.location is not None
    line, end_line = ref.location.line, ref.location.end_line
    assert line is not None
    assert end_line is not None
    return starts[line - 1], starts[end_line] if end_line < len(starts) else len(text)


@settings(max_examples=200, deadline=None)
@given(st.sampled_from(TEXTS), st.data())
def test_fixing_one_entry_leaves_every_other_byte_alone(text: str, data: st.DataObject) -> None:
    references = parse_bib(text).references
    target = data.draw(st.sampled_from(references))
    result = fix_bib_text(text, report_for(text, {target.id: suggest("10.9999/fix-test.1")}))
    parents = {ref.fields.get("crossref", "").lower() for ref in references}
    if result.warnings or (target.key or "").lower() in parents:
        # Entries that could not be read reliably, and crossref parents, whose DOI the
        # entries citing them would inherit, are left alone.
        assert result.text == text
        return
    start, end = _span(text, target)
    tail = len(text) - end
    assert result.text[:start] == text[:start]
    assert result.text[len(result.text) - tail :] == text[end:]
    after = parse_bib(result.text).references
    assert [ref.id for ref in after] == [ref.id for ref in references]
    for old, new in zip(references, after, strict=True):
        if old.id == target.id:
            assert new.doi == "10.9999/fix-test.1"
            assert {k: v for k, v in new.fields.items() if k != "doi"} == {
                k: v for k, v in old.fields.items() if k != "doi"
            }
        else:
            assert (new.raw, new.fields) == (old.raw, old.fields)


_TEXT = st.text(alphabet="abcdefgXYZ ", min_size=1, max_size=20).map(str.strip).filter(bool)
_GAPS = st.sampled_from(
    [
        "",
        "\n",
        "% A comment between entries.\n",
        "Free text that BibTeX ignores.\n\n",
        "@comment{Not an entry.}\n",
        '@string{acm = "Association for Computing Machinery"}\n',
        "% CiteVet looks at lines like this one, which is not its own.\n",
    ]
)
_PLANS = st.sampled_from(["none", "doi", "year", "not_found"])


@st.composite
def _files(draw: st.DrawFn) -> tuple[list[str], list[str], str]:
    """Pieces of a .bib file (gaps and entries, alternating) and a plan for each entry."""
    newline = draw(st.sampled_from(["\n", "\r\n"]))
    count = draw(st.integers(min_value=1, max_value=5))
    pieces: list[str] = [draw(_GAPS)]
    plans: list[str] = []
    for index in range(count):
        indent = draw(st.sampled_from(["  ", "\t"]))
        fields = [f"title = {{{draw(_TEXT)}}}"]
        if draw(st.booleans()):
            fields.append(f"year = {draw(st.sampled_from(['{2015}', '2015', '"2015"']))}")
        if draw(st.booleans()):
            fields.append(f"author = {{{draw(_TEXT)}, {draw(_TEXT)}}}")
        comma = "," if draw(st.booleans()) else ""
        body = f",\n{indent}".join(fields)
        pieces.append(f"@article{{key{index},\n{indent}{body}{comma}\n}}")
        pieces.append("\n" + draw(_GAPS))
        plans.append(draw(_PLANS))
    return [piece.replace("\n", newline) for piece in pieces], plans, newline


@settings(max_examples=200, deadline=None)
@given(_files())
def test_only_the_planned_entries_change(file: tuple[list[str], list[str], str]) -> None:
    pieces, plans, newline = file
    text = "".join(pieces)
    issue = major(FieldName.YEAR, "Year differs: cited 2015, record 1999")
    builders: dict[str, Builder] = {}
    expected = [pieces[0]]
    for index, plan in enumerate(plans):
        entry, gap = pieces[1 + 2 * index], pieces[2 + 2 * index]
        if plan == "doi":
            builders[f"key{index}"] = suggest("10.9999/x.1")
            entry = rewrite_entry(entry, {"doi": "10.9999/x.1"})
        elif plan == "year":
            builders[f"key{index}"] = mismatch(work(year=1999), issue)
            entry = rewrite_entry(entry, {"year": "1999"})
        elif plan == "not_found":
            builders[f"key{index}"] = unmatched(Verdict.NOT_FOUND, "Not found in Crossref")
            entry = f"% CiteVet: not found in Crossref{newline}{entry}"
        expected.extend([entry, gap])
    result = fix_bib_text(text, report_for(text, builders))
    assert result.text == "".join(expected)
    assert result.changed == (set(plans) != {"none"})


# --- diffs, summaries and files -------------------------------------------------------------------


def test_unified_diff_marks_a_missing_final_line_break() -> None:
    diff = unified_diff("a\nb", "a\nc", "refs.bib")
    assert diff == (
        "--- a/refs.bib\n+++ b/refs.bib\n@@ -1,2 +1,2 @@\n a\n-b\n\\ No newline at end of file\n"
        "+c\n\\ No newline at end of file\n"
    )
    assert unified_diff("same\n", "same\n", "refs.bib") == ""


def test_unified_diff_keeps_crlf_lines() -> None:
    diff = unified_diff("a\r\nb\r\n", "a\r\nc\r\n", "refs.bib")
    assert "-b\r\n+c\r\n" in diff


def test_summary_lines_name_each_entry() -> None:
    builders = {**NOTES, "smith2021quantum": suggest("10.1/x")}
    result = fix_bib_text(THREE, report_for(THREE, builders))
    assert summary_lines(result) == [
        "smith2021quantum (line 3): doi added: 10.1/x",
        "pytorch (line 8): comment: can't check: web pages are outside the databases searched",
        "tran2019robust (line 13): comment: incomplete: no match in Semantic Scholar and "
        "OpenAlex; couldn't reach Crossref (HTTP 503)",
    ]


@pytest.mark.parametrize(
    ("data", "encoding", "bom"),
    [
        ("@misc{a, title = {Zürich}}\n".encode(), "utf-8", b""),
        (codecs.BOM_UTF8 + "@misc{a, title = {Zürich}}\n".encode(), "utf-8", codecs.BOM_UTF8),
        (
            codecs.BOM_UTF16_LE + "@misc{a, title = {Zürich}}\n".encode("utf-16-le"),
            "utf-16-le",
            codecs.BOM_UTF16_LE,
        ),
        (
            codecs.BOM_UTF16_BE + "@misc{a, title = {Zürich}}\n".encode("utf-16-be"),
            "utf-16-be",
            codecs.BOM_UTF16_BE,
        ),
        ("@misc{a, title = {Zürich}}\n".encode("latin-1"), "latin-1", b""),
    ],
)
def test_files_are_written_back_in_their_own_encoding(
    tmp_path: Path, data: bytes, encoding: str, bom: bytes
) -> None:
    path = tmp_path / "refs.bib"
    path.write_bytes(data)
    bib = read_bib_file(path)
    assert (bib.encoding, bib.bom, bib.data) == (encoding, bom, data)
    assert bib.text == "@misc{a, title = {Zürich}}\n"
    assert bib.encode(bib.text) == data
    assert bool(bib.warnings) == (encoding == "latin-1")


def test_unreadable_files_are_input_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(InputError, match=r"Cannot read missing\.bib"):
        read_bib_file(tmp_path / "missing.bib")
    binary = tmp_path / "binary.bib"
    binary.write_bytes(b"@misc{a,\x00}")
    with pytest.raises(InputError, match="not a text file"):
        read_bib_file(binary)
    monkeypatch.setattr("citevet.fix.MAX_FILE_BYTES", 4)
    with pytest.raises(InputError, match="larger than"):
        read_bib_file(binary)


def test_atomic_writes_keep_the_files_permissions(tmp_path: Path) -> None:
    path = tmp_path / "refs.bib"
    path.write_text("old", encoding="utf-8")
    path.chmod(0o640)
    write_atomically(path, b"new")
    assert path.read_bytes() == b"new"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert [item.name for item in tmp_path.iterdir()] == ["refs.bib"]
    assert backup_path(path) == tmp_path / "refs.bib.bak"


def test_backups_replace_a_symbolic_link_instead_of_writing_through_it(tmp_path: Path) -> None:
    source = tmp_path / "refs.bib"
    source.write_bytes(b"original")
    source.chmod(0o600)
    target = tmp_path / "elsewhere"
    target.write_bytes(b"precious")
    backup = backup_path(source)
    backup.symlink_to(target)
    write_backup(backup, b"original", like=source)
    assert not backup.is_symlink()
    assert backup.read_bytes() == b"original"
    assert target.read_bytes() == b"precious"
    assert stat.S_IMODE(backup.stat().st_mode) == 0o600
    assert sorted(item.name for item in tmp_path.iterdir()) == [
        "elsewhere",
        "refs.bib",
        "refs.bib.bak",
    ]
