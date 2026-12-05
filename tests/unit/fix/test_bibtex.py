from __future__ import annotations

import re
from dataclasses import dataclass

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from citevet.extract.bib import parse_bib
from citevet.extract.latex import latex_to_text
from citevet.fix.bibtex import (
    Initials,
    PartKind,
    cited_initials,
    format_authors,
    format_name,
    latex_escape,
    parse_entry,
    rewrite_entry,
    split_lines,
)
from citevet.models import Author


def fields_of(raw: str) -> dict[str, str]:
    """The decoded fields CiteVet's own reader gets from one entry."""
    result = parse_bib(raw)
    assert len(result.references) == 1, result
    return result.references[0].fields


# --- reading the layout ---------------------------------------------------------------------------


def test_parse_entry_finds_every_field_and_its_value() -> None:
    raw = (
        "@inproceedings{ioffe2015batch,\n"
        "  author    = {Sergey Ioffe and Christian Szegedy},\n"
        "  booktitle = icml15,\n"
        '  month     = jul # "~6--11",\n'
        "  % note    = {check the page numbers},\n"
        "  volume    = 37\n"
        "}"
    )
    layout = parse_entry(raw)
    assert layout is not None
    assert (layout.entry_type, layout.key) == ("inproceedings", "ioffe2015batch")
    assert [span.name for span in layout.fields] == ["author", "booktitle", "month", "volume"]
    booktitle = layout.field("BOOKTITLE")
    assert booktitle is not None
    assert booktitle.macros == ("icml15",)
    assert booktitle.literal is None
    month = layout.field("month")
    assert month is not None
    assert [part.kind for part in month.parts] == [PartKind.MACRO, PartKind.QUOTED]
    volume = layout.field("volume")
    assert volume is not None
    assert (volume.literal, volume.comma) == ("37", None)
    assert raw[layout.close] == "}"


@pytest.mark.parametrize(
    "raw",
    [
        "@article{a, title = {never closed}",
        "@article{a, title = {Unbalanced {brace}, year = 2015}",
        '@article{a, title = "no closing quote, year = 2015}',
        "@article{a, title = {A} stray words}",
        "not an entry",
        "@article{a title = {A}}",
    ],
)
def test_parse_entry_refuses_what_it_cannot_read_reliably(raw: str) -> None:
    assert parse_entry(raw) is None


def test_parse_entry_accepts_a_missing_comma_between_fields() -> None:
    layout = parse_entry("@article{a,\n  title = {A}\n  year = {2015},\n}")
    assert layout is not None
    assert [span.name for span in layout.fields] == ["title", "year"]


def test_escaped_braces_and_quotes_inside_braces_do_not_end_a_value() -> None:
    layout = parse_entry('@article{a, title = {A \\} "quoted" {B}}, note = "x {"} y"}')
    assert layout is not None
    assert [span.literal for span in layout.fields] == ['A \\} "quoted" {B}', 'x {"} y']


def test_split_lines_keeps_every_kind_of_line_break_and_nothing_else() -> None:
    text = "a\r\nb\rc\nd\x0ce f"
    assert split_lines(text) == ["a\r\n", "b\r", "c\n", "d\x0ce f"]
    assert "".join(split_lines(text)) == text


# --- replacing values -----------------------------------------------------------------------------

LECUN = """@article{lecun2015deep,
  title   = {Deep learning},
  author  = {LeCun, Yann and Bengio, Yoshua and Hinton, Geoffrey},
  journal = {Science},
  year    = {2012},
  doi     = {10.1038/nature14539}
}"""


def test_rewrite_replaces_values_in_place_and_keeps_everything_else() -> None:
    fixed = rewrite_entry(LECUN, {"year": "2015", "journal": "Nature"})
    assert fixed == LECUN.replace("{Science}", "{Nature}").replace("{2012}", "{2015}")


def test_no_changes_return_the_entry_untouched() -> None:
    assert rewrite_entry(LECUN, {}) is LECUN


def test_quoted_values_stay_quoted_and_bare_numbers_stay_bare() -> None:
    raw = (
        "@ARTICLE{Hochreiter1997,\n"
        '  JOURNAL = "Neural Computation",\n'
        "  YEAR    = 1997,\n"
        "  MONTH   = nov,\n"
        "}"
    )
    fixed = rewrite_entry(raw, {"journal": 'The "Neural" Journal', "year": "1998"})
    assert fixed == raw.replace('"Neural Computation"', '"The {"}Neural{"} Journal"').replace(
        "= 1997", "= 1998"
    )
    assert fields_of(fixed)["journal"] == 'The "Neural" Journal'


def test_a_bare_number_becomes_a_literal_when_the_new_value_is_not_a_number() -> None:
    assert rewrite_entry("@misc{a,\n  year = 2015,\n}", {"year": "2015a"}) == (
        "@misc{a,\n  year = {2015a},\n}"
    )


def test_nested_braces_are_replaced_whole() -> None:
    raw = "@article{a,\n  journal = {The {IEEE} {Trans{actions}}},\n  year = {2001}\n}"
    fixed = rewrite_entry(raw, {"journal": "Nature"})
    assert fixed == "@article{a,\n  journal = {Nature},\n  year = {2001}\n}"


@pytest.mark.parametrize(
    ("value", "written"),
    [
        ("jmlr", "jmlr"),
        (
            'procof # "Fifteenth Annual {ACM} Symposium"',
            'procof # "Fifteenth Annual {ACM} Symposium"',
        ),
    ],
)
def test_macro_references_become_literals_in_the_entrys_delimiters(
    value: str, written: str
) -> None:
    raw = f'@inproceedings{{a,\n  title = "T",\n  booktitle = {value},\n  year = "1983",\n}}'
    layout = parse_entry(raw)
    assert layout is not None
    assert layout.field("booktitle") is not None
    fixed = rewrite_entry(raw, {"booktitle": "STOC"})
    assert fixed == raw.replace(f"booktitle = {written}", 'booktitle = "STOC"')


def test_a_value_wrapped_over_lines_is_wrapped_again_at_the_same_width() -> None:
    raw = (
        "@article{a,\n"
        "  title   = {Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive\n"
        "             developmental disorder in children},\n"
        "  journal = {The Lancet},\n"
        "}"
    )
    venue = (
        "Proceedings of the 2019 Conference of the North American Chapter of the Association "
        "for Computational Linguistics: Human Language Technologies"
    )
    fixed = rewrite_entry(raw, {"title": venue})
    assert fixed == (
        "@article{a,\n"
        "  title   = {Proceedings of the 2019 Conference of the North American Chapter of\n"
        "             the Association for Computational Linguistics: Human Language\n"
        "             Technologies},\n"
        "  journal = {The Lancet},\n"
        "}"
    )
    widths = [len(line) for line in fixed.splitlines()]
    assert max(widths) <= max(len(line) for line in raw.splitlines())
    assert fields_of(fixed)["title"] == venue


def test_one_name_per_line_stays_one_name_per_line() -> None:
    raw = (
        "@inproceedings{DBLP:conf/nips/VaswaniSPUJGKP17,\n"
        "  author       = {Ashish Vaswani and\n"
        "                  Noam Shazeer},\n"
        "  title        = {Attention is All you Need},\n"
        "}"
    )
    fixed = rewrite_entry(raw, {"author": "Vaswani, Ashish and Shazeer, Noam and Parmar, Niki"})
    assert fixed == (
        "@inproceedings{DBLP:conf/nips/VaswaniSPUJGKP17,\n"
        "  author       = {Vaswani, Ashish and\n"
        "                  Shazeer, Noam and\n"
        "                  Parmar, Niki},\n"
        "  title        = {Attention is All you Need},\n"
        "}"
    )


def test_and_at_the_start_of_lines_stays_there() -> None:
    raw = (
        "@inproceedings{v,\n"
        "  author        = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki\n"
        "                   and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N.\n"
        "                   and Kaiser, {\\L}ukasz and Polosukhin, Illia},\n"
        "  year          = {2017},\n"
        "}"
    )
    names = " and ".join(
        f"{family}, {given}"
        for family, given in [
            ("Vaswani", "Ashish"),
            ("Shazeer", "Noam"),
            ("Parmar", "Niki"),
            ("Uszkoreit", "Jakob"),
            ("Jones", "Llion"),
            ("Gomez", "Aidan N."),
            ("Kaiser", "Łukasz"),
            ("Polosukhin", "Illia"),
        ]
    )
    fixed = rewrite_entry(raw, {"author": names})
    lines = fixed.splitlines()
    assert lines[1].startswith("  author        = {Vaswani, Ashish")
    assert all(line.startswith("                   and ") for line in lines[2:4])
    assert fields_of(fixed)["author"] == latex_to_text(names)


# --- adding fields --------------------------------------------------------------------------------


def test_new_fields_follow_the_last_one_with_its_alignment_and_no_trailing_comma() -> None:
    fixed = rewrite_entry(LECUN, {"pages": "436--444", "volume": "521"})
    assert fixed == LECUN.replace(
        "  doi     = {10.1038/nature14539}\n}",
        "  doi     = {10.1038/nature14539},\n  pages   = {436--444},\n  volume  = {521}\n}",
    )


def test_new_fields_keep_a_trailing_comma_when_the_entry_has_one() -> None:
    raw = "@article{a,\n\ttitle = {X},\n\tauthor = {A, B},\n}"
    assert rewrite_entry(raw, {"doi": "10.1/x"}) == (
        "@article{a,\n\ttitle = {X},\n\tauthor = {A, B},\n\tdoi = {10.1/x},\n}"
    )


def test_compact_google_scholar_style() -> None:
    raw = "@article{a,\n  title={X},\n  year={2018}\n}"
    assert rewrite_entry(raw, {"doi": "10.1/x"}) == (
        "@article{a,\n  title={X},\n  year={2018},\n  doi={10.1/x}\n}"
    )


def test_upper_case_names_and_quotes_are_copied() -> None:
    raw = '@ARTICLE{H,\n  AUTHOR  = "Sepp Hochreiter",\n  YEAR    = 1997,\n}'
    assert rewrite_entry(raw, {"doi": "10.1162/neco"}) == (
        '@ARTICLE{H,\n  AUTHOR  = "Sepp Hochreiter",\n  YEAR    = 1997,\n'
        '  DOI     = "10.1162/neco",\n}'
    )


def test_alignment_follows_most_fields_even_when_one_is_off() -> None:
    raw = (
        "@article{c,\n"
        "  author       = {Jacob Devlin},\n"
        "  title        = {BERT},\n"
        "  eprinttype    = {arXiv},\n"
        "  eprint       = {1810.04805}\n"
        "}"
    )
    assert rewrite_entry(raw, {"doi": "10.1/x"}).endswith(
        "  eprint       = {1810.04805},\n  doi          = {10.1/x}\n}"
    )


def test_same_length_names_do_not_look_aligned() -> None:
    raw = "@article{a,\n\tauthor = {A},\n\tvolume = {1},\n\ttitle = {T}\n}"
    assert rewrite_entry(raw, {"doi": "10.1/x"}).endswith("\ttitle = {T},\n\tdoi = {10.1/x}\n}")


def test_crlf_line_endings_are_kept() -> None:
    raw = "@article{a,\r\n  title = {A},\r\n  year = {2015}\r\n}"
    fixed = rewrite_entry(raw, {"doi": "10.1/d", "year": "2016"})
    assert fixed == "@article{a,\r\n  title = {A},\r\n  year = {2016},\r\n  doi = {10.1/d}\r\n}"
    assert re.search(r"(?<!\r)\n", fixed) is None


def test_a_comment_after_the_last_value_stays_on_its_line() -> None:
    raw = "@article{a,\n  title = {A},\n  year = {2015} % checked\n}"
    assert rewrite_entry(raw, {"doi": "10.1/d"}) == (
        "@article{a,\n  title = {A},\n  year = {2015}, % checked\n  doi = {10.1/d}\n}"
    )


@pytest.mark.parametrize(
    ("raw", "fixed"),
    [
        (
            "@misc{h, title = {Distilling}, year = {2015}}",
            "@misc{h, title = {Distilling}, year = {2015}, doi = {10.1/d}}",
        ),
        (
            "@misc{h, title = {Distilling}, year = {2015},}",
            "@misc{h, title = {Distilling}, year = {2015}, doi = {10.1/d},}",
        ),
        (
            "@article{a,\n  title = {A},\n  year = {2015}}",
            "@article{a,\n  title = {A},\n  year = {2015},\n  doi = {10.1/d}}",
        ),
        (
            "@article{a,\n  title = {A},\n  year = {2015},}",
            "@article{a,\n  title = {A},\n  year = {2015},\n  doi = {10.1/d},}",
        ),
        ("@misc{k}", "@misc{k, doi = {10.1/d}}"),
        ("@misc{k,}", "@misc{k, doi = {10.1/d}}"),
        ("@misc(k, year = 2015)", "@misc(k, year = 2015, doi = {10.1/d})"),
    ],
)
def test_closing_brace_placements(raw: str, fixed: str) -> None:
    assert rewrite_entry(raw, {"doi": "10.1/d"}) == fixed


def test_a_malformed_entry_is_refused() -> None:
    with pytest.raises(ValueError, match="well-formed"):
        rewrite_entry("@article{a, title = {never closed}", {"doi": "10.1/x"})


@pytest.mark.parametrize("value", ["{unclosed", "closed} early", "a {b \\}", "}{"])
def test_values_with_unbalanced_braces_are_refused(value: str) -> None:
    with pytest.raises(ValueError, match="unbalanced braces"):
        rewrite_entry(LECUN, {"journal": value})


def test_an_empty_name_list_can_be_written() -> None:
    raw = "@article{a,\n  author = {A and\n            B},\n}"
    assert rewrite_entry(raw, {"author": ""}) == "@article{a,\n  author = {},\n}"


# --- values ---------------------------------------------------------------------------------------


def test_latex_escape_escapes_specials_and_keeps_unicode() -> None:
    assert latex_escape("50% of A & B_c {d} $e #f ~ ^ \\ Łukasz\n  Veličković") == (
        "50\\% of A \\& B\\_c \\{d\\} \\$e \\#f \\textasciitilde{} \\textasciicircum{} "
        "\\textbackslash{} Łukasz Veličković"
    )


def test_format_authors_writes_family_comma_given() -> None:
    authors = [
        Author(family="Devlin", given="Jacob"),
        Author(family="Chang", given="Ming-Wei"),
        Author(family="van der Maaten", given="Laurens"),
        Author(family="Kaiser", given="Łukasz"),
    ]
    assert format_authors(authors) == (
        "Devlin, Jacob and Chang, Ming-Wei and van der Maaten, Laurens and Kaiser, Łukasz"
    )


def test_organisations_and_awkward_names_are_protected() -> None:
    assert format_name(Author(family="World Health Organization")) == "{World Health Organization}"
    assert format_name(Author(family="Plato")) == "Plato"
    assert format_name(Author(family="Smith & Sons, Ltd.")) == "{Smith \\& Sons, Ltd.}"
    assert format_name(Author(family="Brown and Root", given="K_x")) == "{Brown and Root}, K\\_x"
    assert format_authors([Author(family="Kingma", given="Diederik P.")], others=True) == (
        "Kingma, Diederik P. and others"
    )


@pytest.mark.parametrize(
    ("given", "style", "written"),
    [
        ("Andrew Jeremy", Initials(), "A. J."),
        ("Ming-Wei", Initials(), "M.-W."),
        ("J.R.R.", Initials(), "J. R. R."),
        ("Andrew Jeremy", Initials(dots=True, spaces=False), "A.J."),
        ("Andrew Jeremy", Initials(dots=False, spaces=False), "AJ"),
        ("Andrew Jeremy", Initials(dots=False, spaces=True), "A J"),
        ("łukasz", Initials(), "Ł."),
    ],
)
def test_given_names_shorten_to_initials(given: str, style: Initials, written: str) -> None:
    assert format_name(Author(family="X", given=given), initials=style) == f"X, {written}"


@pytest.mark.parametrize(
    ("givens", "style"),
    [
        (["A. J.", "S. H."], Initials(dots=True, spaces=True)),
        (["A.J.", "S."], Initials(dots=True, spaces=False)),
        (["AJ", "SH"], Initials(dots=False, spaces=False)),
        (["J.-P."], Initials(dots=True, spaces=False)),
        (["A."], Initials(dots=True, spaces=True)),
        (["A. J.", "Simon H."], None),
        (["Andrew"], None),
        ([None], None),
        ([], None),
    ],
)
def test_cited_initials_reads_the_citations_style(
    givens: list[str | None], style: Initials | None
) -> None:
    cited = [Author(family=f"F{index}", given=given) for index, given in enumerate(givens)]
    assert cited_initials([*cited, Author(family="others")]) == style


# --- properties -----------------------------------------------------------------------------------

_WORDS = st.text(alphabet="abcdefXYZ0123456789.,:;'()", min_size=1, max_size=8)
_PLAIN = st.lists(_WORDS, min_size=1, max_size=6).map(" ".join)
# Characters whose escaped form reads back as the same text.
_NEW = st.lists(
    st.text(alphabet="abcXYZ019&%$#_{}~\\Łé.", min_size=1, max_size=8), min_size=1, max_size=6
).map(" ".join)
_FIELD_NAMES = ["title", "journal", "booktitle", "note", "publisher", "volume", "series"]
_NEW_NAMES = [*_FIELD_NAMES, "address", "edition", "chapter"]


@dataclass(frozen=True)
class Layout:
    indent: str
    before: str
    after: str
    aligned: bool
    trailing_comma: bool
    newline: str
    inline: bool
    close_on_value_line: bool


@st.composite
def _values(draw: st.DrawFn) -> str:
    text = draw(_PLAIN)
    style = draw(st.sampled_from(["braced", "quoted", "nested", "concat", "number", "wrapped"]))
    if style == "quoted":
        return f'"{text}"'
    if style == "nested":
        return f"{{{text} {{{text}}}}}"
    if style == "concat":
        return f'{{{text}}} # "{draw(_PLAIN)}"'
    if style == "number":
        return str(draw(st.integers(min_value=1, max_value=99999)))
    if style == "wrapped":
        return f"{{{text}\n      {draw(_PLAIN)}}}"
    return f"{{{text}}}"


@st.composite
def _entries(draw: st.DrawFn) -> tuple[str, Layout, list[str]]:
    names = draw(st.lists(st.sampled_from(_FIELD_NAMES), min_size=1, max_size=5, unique=True))
    layout = Layout(
        indent=draw(st.sampled_from(["  ", "\t", "    "])),
        before=draw(st.sampled_from(["", " ", "   "])),
        after=draw(st.sampled_from(["", " "])),
        aligned=draw(st.booleans()),
        trailing_comma=draw(st.booleans()),
        newline=draw(st.sampled_from(["\n", "\r\n"])),
        inline=draw(st.booleans()),
        close_on_value_line=draw(st.booleans()),
    )
    width = max(len(name) for name in names)
    assignments = []
    for name in names:
        before = " " * (width - len(name) + 1) if layout.aligned else layout.before
        value = draw(_values())
        if layout.inline:
            value = value.replace("\n      ", " ")
        assignments.append(f"{name}{before}={layout.after}{value}")
    key = draw(st.from_regex(r"[a-z][a-z0-9:_-]{0,10}", fullmatch=True))
    kind = draw(st.sampled_from(["article", "inproceedings", "misc", "BOOK"]))
    comma = "," if layout.trailing_comma else ""
    if layout.inline:
        raw = f"@{kind}{{{key}, " + ", ".join(assignments) + f"{comma}}}"
    else:
        separator = f",{layout.newline}{layout.indent}"
        close = "}" if layout.close_on_value_line else f"{layout.newline}}}"
        body = separator.join(assignments).replace("\n", layout.newline).replace("\r\r", "\r")
        raw = f"@{kind}{{{key},{layout.newline}{layout.indent}{body}{comma}{close}"
    return raw, layout, names


@settings(max_examples=300, deadline=None)
@given(_entries(), st.data())
def test_rewriting_changes_only_the_named_fields(
    entry: tuple[str, Layout, list[str]], data: st.DataObject
) -> None:
    raw, layout, names = entry
    assert rewrite_entry(raw, {}) == raw
    before = parse_entry(raw)
    assert before is not None, raw
    target = data.draw(st.sampled_from(_NEW_NAMES))
    plain = data.draw(_NEW)
    fixed = rewrite_entry(raw, {target: latex_escape(plain)})

    after = parse_entry(fixed)
    assert after is not None, fixed
    old_fields = fields_of(raw)
    new_fields = fields_of(fixed)
    assert new_fields[target] == latex_to_text(latex_escape(plain)) == " ".join(plain.split())
    assert {name: value for name, value in new_fields.items() if name != target} == {
        name: value for name, value in old_fields.items() if name != target
    }
    # Every other assignment is still there, byte for byte and in the same order.
    untouched = [raw[span.start : span.value_end] for span in before.fields if span.name != target]
    assert [
        fixed[span.start : span.value_end] for span in after.fields if span.name != target
    ] == untouched
    assert [span.name for span in after.fields][: len(names)] == names
    if layout.newline == "\r\n":
        assert re.search(r"(?<!\r)\n", fixed) is None
    assert fixed.startswith(raw[: before.fields[0].start])
    assert fixed.endswith(raw[before.close :])
