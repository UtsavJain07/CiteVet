from __future__ import annotations

import time
from pathlib import Path

import pytest

from citevet.claims.tex import MATH, REF, citations_from_tex
from citevet.claims.types import TexCitations
from citevet.errors import InputError
from citevet.extract.bib import load_bib

FIXTURE = Path(__file__).parents[2] / "fixtures" / "claims" / "paper"


def write(folder: Path, files: dict[str, str]) -> Path:
    """Write ``files`` (relative name → text) under ``folder``; return the main file."""
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return folder / "main.tex"


def document(body: str, preamble: str = "") -> str:
    return (
        f"\\documentclass{{article}}\n{preamble}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"
    )


def read(folder: Path, body: str, preamble: str = "") -> TexCitations:
    return citations_from_tex(write(folder, {"main.tex": document(body, preamble)}))


def cited(folder: Path, body: str, preamble: str = "") -> list[tuple[str, list[str]]]:
    return [(c.sentence, c.keys) for c in read(folder, body, preamble).citations]


# --- Citation commands ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(r"Attention works \cite{a}.", [("Attention works [a].", ["a"])], id="cite"),
        pytest.param(r"It works \citep{a, b}.", [("It works [a, b].", ["a", "b"])], id="citep"),
        pytest.param(r"\citet{a} showed it.", [("[a] showed it.", ["a"])], id="citet"),
        pytest.param(r"It works \citealp{a}.", [("It works [a].", ["a"])], id="citealp"),
        pytest.param(r"It works \citealt*{a}.", [("It works [a].", ["a"])], id="starred"),
        pytest.param(r"\Citet{a} showed it.", [("[a] showed it.", ["a"])], id="capitalised"),
        pytest.param(r"It works \citep[p.~3]{a}.", [("It works [a, p. 3].", ["a"])], id="postnote"),
        pytest.param(r"It works \citep[see][]{a}.", [("It works [see a].", ["a"])], id="prenote"),
        pytest.param(
            r"It works \citep[e.g.,][Ch.~2]{a,b}.",
            [("It works [e.g., a, b, Ch. 2].", ["a", "b"])],
            id="both-notes",
        ),
        pytest.param(
            "It works \\citep{a,\n  b,c}.", [("It works [a, b, c].", ["a", "b", "c"])], id="wrapped"
        ),
        pytest.param(r"It works \parencite{a}.", [("It works [a].", ["a"])], id="parencite"),
        pytest.param(r"\textcite{a} showed it.", [("[a] showed it.", ["a"])], id="textcite"),
        pytest.param(r"It works \autocite[12]{a}.", [("It works [a, 12].", ["a"])], id="autocite"),
        pytest.param(r"It works.\footcite{a}", [("It works. [a]", ["a"])], id="footcite"),
        pytest.param(r"It works \parencite*{a}.", [("It works [a].", ["a"])], id="parencite-star"),
        pytest.param(
            r"It works \parencites[see][]{a}[p.~4]{b}.",
            [("It works [see a; b, p. 4].", ["a", "b"])],
            id="multicite",
        ),
        pytest.param(r"See Ref.~\onlinecite{a}.", [("See Ref. [a].", ["a"])], id="revtex"),
        pytest.param(r"See reference \citenum{a}.", [("See reference [a].", ["a"])], id="citenum"),
        pytest.param(
            r"\citeauthor{a}~(\citeyear{a}) disagree.", [("[a] disagree.", ["a"])], id="pair"
        ),
        pytest.param(
            r"\citeauthor{a} [\citeyearpar{a}] disagree.",
            [("[a] disagree.", ["a"])],
            id="pair-in-brackets",
        ),
        pytest.param(
            r"\citeauthor{a} (\citeyear{b}) differ.",
            [("[a] ([b]) differ.", ["a"]), ("[a] ([b]) differ.", ["b"])],
            id="pair-of-other-keys",
        ),
        pytest.param(r"In \citeyear{a} it changed.", [("In [a] it changed.", ["a"])], id="year"),
        pytest.param(r"It works \cite{a,a, b}.", [("It works [a, b].", ["a", "b"])], id="repeats"),
        pytest.param(r"Nothing here \nocite{a}.", [], id="nocite"),
        pytest.param(r"Nothing here \citep{}.", [], id="empty"),
        pytest.param(r"Nothing \citetext{priv.\ comm.} here.", [], id="citetext"),
        pytest.param(r"\citenamefont{Smith} is a name.", [], id="not-a-citation"),
    ],
)
def test_citation_commands(
    tmp_path: Path, body: str, expected: list[tuple[str, list[str]]]
) -> None:
    assert cited(tmp_path, body) == expected


def test_marker_is_the_command_and_marker_span_points_at_its_text(tmp_path: Path) -> None:
    (citation,) = read(tmp_path, r"Recurrent nets \citep[see][]{hochreiter1997} learn.").citations
    assert citation.marker == r"\citep[see][]{hochreiter1997}"
    assert citation.marker_span is not None
    start, end = citation.marker_span
    assert citation.sentence[start:end] == "[see hochreiter1997]"


def test_each_citation_of_a_sentence_has_its_own_span(tmp_path: Path) -> None:
    citations = read(tmp_path, r"RNNs \cite{a} and CNNs \cite{b} differ.").citations
    assert [c.sentence[slice(*c.marker_span)] for c in citations if c.marker_span] == ["[a]", "[b]"]


# --- Turning LaTeX into sentences -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "sentence"),
    [
        pytest.param(
            r"It reaches $92.3\%$ accuracy \cite{a}.", "It reaches 92.3% accuracy [a].", id="number"
        ),
        pytest.param(r"We set $k=5$ as in \cite{a}.", "We set k=5 as in [a].", id="short-math"),
        pytest.param(
            r"The loss $\frac{1}{n}\sum_i x_i$ is convex \cite{a}.",
            f"The loss {MATH} is convex [a].",
            id="math",
        ),
        pytest.param(
            r"The loss \(\mathcal{L}(\theta)\) is convex \cite{a}.",
            f"The loss {MATH} is convex [a].",
            id="paren-math",
        ),
        pytest.param(
            "We minimise\n\\begin{equation}\nL = \\|x\\|^2\n\\end{equation}\n"
            "where $x$ is the input \\cite{a}.",
            f"We minimise {MATH} where x is the input [a].",
            id="display-math",
        ),
        pytest.param(
            r"It is \emph{very} \textbf{fast} and \textit{small} \cite{a}.",
            "It is very fast and small [a].",
            id="emphasis",
        ),
        pytest.param(
            r"As in Fig.~\ref{fig:x} and Eq.~\eqref{eq:y}, it holds \cite{a}.\label{s}",
            f"As in Fig. {REF} and Eq. {REF}, it holds [a].",
            id="references",
        ),
        pytest.param(
            r"See \cref{sec:x} and \figref{fig:z} \cite{a}.",
            f"See {REF} and {REF} [a].",
            id="cleveref-and-class-macros",
        ),
        pytest.param(
            r"Sch\"{o}lkopf and Na\"ive Bayes \cite{a} use G\"odel's \'{e}t\'e \c{c}a.",
            "Schölkopf and Naïve Bayes [a] use Gödel's été ça.",
            id="accents",
        ),
        pytest.param(
            "Half of them, i.e.\\ 50\\% \\cite{a}, agree.",
            "Half of them, i.e. 50% [a], agree.",
            id="escapes",
        ),
        pytest.param(
            r"It runs ``fast'' -- about 2--3 times \cite{a}.",
            "It runs “fast” – about 2–3 times [a].",
            id="quotes-and-dashes",
        ),
        pytest.param(
            r"Code: \url{https://x.org/a_b}, \href{https://y.org}{the site} \cite{a}.",
            "Code: https://x.org/a_b, the site [a].",
            id="links",
        ),
        pytest.param(
            r"Some, \eg BERT \cite{a}, use it \etal",
            "Some, e.g. BERT [a], use it et al.",
            id="template-abbreviations",
        ),
        pytest.param(
            "Text\\footnote{A note \\cite{b}.} goes on \\cite{a}.",
            "Text goes on [a].",
            id="footnote-leaves-the-sentence",
        ),
        pytest.param(
            r"It is \textcolor{red}{important} \cite{a}.",
            "It is important [a].",
            id="color",
        ),
    ],
)
def test_sentences(tmp_path: Path, body: str, sentence: str) -> None:
    assert [text for text, keys in cited(tmp_path, body) if keys == ["a"]] == [sentence]


def test_footnote_is_a_sentence_of_its_own_in_document_order(tmp_path: Path) -> None:
    result = read(tmp_path, "Text\\footnote{A note on it \\cite{b}.} goes on \\cite{a}.")
    assert [(c.sentence, c.keys) for c in result.citations] == [
        ("A note on it [b].", ["b"]),
        ("Text goes on [a].", ["a"]),
    ]


def test_macros_defined_in_the_source_are_expanded(tmp_path: Path) -> None:
    preamble = "\n".join(
        [
            r"\newcommand{\model}{\textsc{TideNet}\xspace}",
            r"\newcommand{\citeme}[1]{\citep{#1}}",
            r"\newcommand{\hide}[1]{}",
            r"\def\ours{our method}",
            r"\newcommand{\greet}[1][Hello]{#1 world}",
        ]
    )
    body = "\n".join(
        [
            r"\model beats \ours \citeme{a}.",
            r"Notes \hide{see \cite{hidden}} vanish \cite{b}.",
            r"\greet{} and \greet[Bye] \cite{c}.",
        ]
    )
    assert cited(tmp_path, body, preamble) == [
        ("TideNet beats our method [a].", ["a"]),
        ("Notes vanish [b].", ["b"]),
        ("Hello world and Bye world [c].", ["c"]),
    ]


def test_macros_that_stand_for_another_command_take_its_arguments(tmp_path: Path) -> None:
    preamble = r"\providecommand\pick[0]{\@secondoftwo}"
    assert cited(tmp_path, r"It is \pick{no}{yes} \cite{a}.", preamble) == [
        ("It is yes [a].", ["a"])
    ]


def test_definitions_never_replace_citation_commands(tmp_path: Path) -> None:
    preamble = r"\renewcommand{\cite}[1]{[\onlinecite{#1}]}"
    assert cited(tmp_path, r"It works \cite{a}.", preamble) == [("It works [a].", ["a"])]


def test_recursive_macros_stop(tmp_path: Path) -> None:
    preamble = r"\def\loop{a \loop}"
    assert cited(tmp_path, r"\loop \cite{a}.", preamble)[0][1] == ["a"]


def test_figure_captions_and_notes_are_kept_but_table_rows_are_left_out(tmp_path: Path) -> None:
    body = "\n".join(
        [
            r"\begin{figure}[t]\centering",
            r"\includegraphics[width=\linewidth]{plot.pdf}",
            r"\caption[Short]{Results of \citet{a}.}\label{fig:a}",
            r"\end{figure}",
            r"\begin{table}",
            r"\begin{tabular}{ll} BERT \cite{b} & 84.5 \\ GPT \cite{c} & 80.1 \end{tabular}",
            r"\caption{Scores.} Values are taken from \cite{d}.",
            r"\end{table}",
            r"\begin{algorithm}\caption{Training \citep{e}}\begin{algorithmic}",
            r"\STATE run \cite{f}",
            r"\end{algorithmic}\end{algorithm}",
        ]
    )
    result = read(tmp_path, body)
    assert [(c.sentence, c.keys) for c in result.citations] == [
        ("Results of [a].", ["a"]),
        ("Values are taken from [d].", ["d"]),
        ("Training [e]", ["e"]),
    ]
    assert result.left_out == 3


def test_math_with_citations_is_counted_as_left_out(tmp_path: Path) -> None:
    body = "\\begin{align}\nx &= y \\text{ as in \\cite{a}}\n\\end{align}\nIt holds \\cite{b}."
    result = read(tmp_path, body)
    assert [c.keys for c in result.citations] == [["b"]]
    assert result.left_out == 1


def test_display_math_ending_with_a_full_stop_ends_the_sentence(tmp_path: Path) -> None:
    body = (
        "The loss is\n\\begin{equation}\nL = x^2. \\label{eq}\n\\end{equation}\n"
        "Here, we use Adam \\cite{a}."
    )
    assert cited(tmp_path, body) == [("Here, we use Adam [a].", ["a"])]


def test_display_math_before_a_capital_ends_the_sentence(tmp_path: Path) -> None:
    body = "The loss is \\[ L = x^2 \\] Adam minimises it \\cite{a}."
    assert cited(tmp_path, body) == [("Adam minimises it [a].", ["a"])]


def test_theorem_titles_lists_and_headings(tmp_path: Path) -> None:
    body = "\n".join(
        [
            r"\section{Background on \citet{h}}",
            r"\begin{theorem}[Hoeffding \cite{h}]",
            r"Sums concentrate.",
            r"\end{theorem}",
            r"\begin{itemize}",
            r"\item First claim \cite{a}",
            r"\item[Second.] Another claim \cite{b}",
            r"\end{itemize}",
        ]
    )
    assert cited(tmp_path, body) == [
        ("Background on [h]", ["h"]),
        ("Hoeffding [h]", ["h"]),
        ("First claim [a]", ["a"]),
        ("Another claim [b]", ["b"]),
    ]


def test_comments_and_dead_code_are_not_read(tmp_path: Path) -> None:
    body = "\n".join(
        [
            r"50\% of it \cite{a}. % but not \cite{b}",
            r"\iffalse Hidden \cite{c}. \ifx\a\b nested \fi still hidden \cite{d}. \fi",
            r"\begin{comment} Hidden \cite{e}. \end{comment}",
            r"\begin{verbatim} \cite{f} \end{verbatim}",
            r"\verb|\cite{g}| is code; visible \cite{h}.",
        ]
    )
    assert [keys for _, keys in cited(tmp_path, body)] == [["a"], ["h"]]


def test_only_the_document_body_is_read(tmp_path: Path) -> None:
    preamble = r"\def\bdoc{\begin{document}}\newcommand{\x}{\cite{preamble}}"
    main = write(
        tmp_path,
        {
            "main.tex": f"\\documentclass{{article}}\n{preamble}\n\\begin{{document}}\n"
            "Body \\cite{a}.\n\\end{document}\nAfter the end \\cite{b}.\n"
        },
    )
    assert [c.keys for c in citations_from_tex(main).citations] == [["a"]]


def test_a_fragment_without_document_body_is_read_whole(tmp_path: Path) -> None:
    main = write(tmp_path, {"main.tex": "A fragment \\cite{a}.\n"})
    assert [c.keys for c in citations_from_tex(main).citations] == [["a"]]


# --- Lines and files ------------------------------------------------------------------------------


def test_lines_are_those_of_the_commands(tmp_path: Path) -> None:
    text = (
        "\\documentclass{article}\n\\begin{document}\n% a comment\nFirst sentence\n"
        "runs on \\cite{a}.\n\nNew \\cite{b}.\n\\end{document}\n"
    )
    main = write(tmp_path, {"main.tex": text})
    assert [(c.location.file, c.location.line) for c in citations_from_tex(main).citations] == [
        ("main.tex", 5),
        ("main.tex", 7),
    ]


def test_included_files_are_read_in_place(tmp_path: Path) -> None:
    main = write(
        tmp_path,
        {
            "main.tex": document(
                "Before \\cite{a}.\n\\input{sections/intro}\n\\include{chapter}\n"
                "\\subfile{parts/sub}\n\\import{extra/}{more}\nAfter \\cite{z}."
            ),
            "sections/intro.tex": "\\section{Intro}\n\nIntro text \\cite{b}.\n",
            "chapter.tex": "Chapter text \\cite{c}.\n",
            "parts/sub.tex": "\\documentclass[../main.tex]{subfiles}\n\\begin{document}\n"
            "Sub text \\cite{d}.\n\\end{document}\n",
            "extra/more.tex": "More text \\cite{e}.\n",
        },
    )
    result = citations_from_tex(main)
    assert [(c.keys[0], c.location.file, c.location.line) for c in result.citations] == [
        ("a", "main.tex", 4),
        ("b", "sections/intro.tex", 3),
        ("c", "chapter.tex", 1),
        ("d", "parts/sub.tex", 3),
        ("e", "extra/more.tex", 1),
        ("z", "main.tex", 9),
    ]
    assert result.files == [
        "main.tex",
        "sections/intro.tex",
        "chapter.tex",
        "parts/sub.tex",
        "extra/more.tex",
    ]
    assert result.warnings == []


def test_bare_input_syntax_and_bbl_input(tmp_path: Path) -> None:
    main = write(
        tmp_path,
        {
            "main.tex": document("\\input intro\n\\input{main.bbl}"),
            "intro.tex": "Intro \\cite{a}.\n",
            "main.bbl": "\\begin{thebibliography}{1}\n\\bibitem{a} A. Author. A title. 2020.\n"
            "\\end{thebibliography}\n",
        },
    )
    result = citations_from_tex(main)
    assert [c.keys for c in result.citations] == [["a"]]
    assert [ref.key for ref in result.bibitems] == ["a"]


def test_include_commands_that_name_no_file_keep_the_text_around_them(tmp_path: Path) -> None:
    main = write(
        tmp_path,
        {
            "main.tex": document(
                "Before \\cite{a}. \\import{onlydir/}\nAfter \\cite{b}.\n"
                "\\input{figs/#1} Then \\cite{c}.\n\\input{\\jobname-extra}"
            ),
            "main-extra.tex": "Extra \\cite{d}.\n",
        },
    )
    result = citations_from_tex(main)
    assert [(c.keys, c.location.file, c.location.line) for c in result.citations] == [
        (["a"], "main.tex", 4),
        (["b"], "main.tex", 5),
        (["c"], "main.tex", 6),
        (["d"], "main-extra.tex", 1),
    ]
    assert result.warnings == []


def test_files_outside_the_folder_are_refused(tmp_path: Path) -> None:
    (tmp_path / "secret.tex").write_text("Secret \\cite{secret}.\n", encoding="utf-8")
    project = tmp_path / "project"
    main = write(
        project,
        {
            "main.tex": document(
                "Text \\cite{a}.\n\\input{../secret}\n\\input{/etc/hosts}\n\\input{link}\n"
            )
        },
    )
    (project / "link.tex").symlink_to(tmp_path / "secret.tex")
    result = citations_from_tex(main)
    assert [c.keys for c in result.citations] == [["a"]]
    assert result.files == ["main.tex"]
    assert len(result.warnings) == 3
    assert all("outside the document's folder" in warning for warning in result.warnings)


def test_hidden_and_non_tex_files_are_not_read(tmp_path: Path) -> None:
    main = write(
        tmp_path,
        {
            "main.tex": document(
                "Prior work \\cite{a} \\input{.git/config}\n\\input{.env}\n\\input{notes.txt}\n"
                "\\input{secrets}\n\\input{.hidden/part}\n\\input{link}\n\\input{fig.pgf}\n"
                "\\input{table.ltx}"
            ),
            ".git/config": "[http]\n\textraheader = AUTHORIZATION: basic FAKE_TOKEN\n",
            ".env": "GROQ_API_KEY=FAKE_KEY\n",
            "notes.txt": "Private note \\cite{n}.\n",
            "secrets": "Secret \\cite{s}.\n",
            ".hidden/part.tex": "Hidden part \\cite{h}.\n",
            "fig.pgf": "Figure text \\cite{f}.\n",
            "table.ltx": "Table text \\cite{t}.\n",
        },
    )
    (tmp_path / "link.tex").symlink_to(tmp_path / ".env")
    result = citations_from_tex(main)
    sentences = " ".join(c.sentence for c in result.citations)
    assert "FAKE" not in sentences
    assert [c.keys for c in result.citations] == [["a"], ["f"], ["t"]]
    assert result.files == ["main.tex", "fig.pgf", "table.ltx"]
    assert result.warnings == [
        "Skipped \\input{.git/config} in main.tex: hidden files and folders are not read.",
        "Skipped \\input{.env} in main.tex: hidden files and folders are not read.",
        "Skipped \\input{notes.txt} in main.tex: not a TeX file.",
        "Skipped \\input{secrets} in main.tex: not a TeX file.",
        "Skipped \\input{.hidden/part} in main.tex: hidden files and folders are not read.",
        "Skipped \\input{link} in main.tex: hidden files and folders are not read.",
    ]


def test_missing_and_self_including_files_are_skipped_with_a_warning(tmp_path: Path) -> None:
    main = write(
        tmp_path,
        {
            "main.tex": document("Text \\cite{a}.\n\\input{nowhere}\n\\input{loop}"),
            "loop.tex": "Loop \\cite{b}.\n\\input{loop}\n",
        },
    )
    result = citations_from_tex(main)
    assert [c.keys for c in result.citations] == [["a"], ["b"]]
    assert result.warnings == [
        "Skipped \\input{nowhere} in main.tex: file not found.",
        "Skipped \\input{loop} in loop.tex: the file includes itself.",
    ]


def test_total_size_is_capped(tmp_path: Path) -> None:
    main = write(
        tmp_path,
        {"main.tex": document("Text \\cite{a}.\n\\input{big}"), "big.tex": "x" * 5000},
    )
    result = citations_from_tex(main, max_bytes=2000)
    assert [c.keys for c in result.citations] == [["a"]]
    assert result.files == ["main.tex"]
    assert "larger than" in result.warnings[0]
    with pytest.raises(InputError, match="larger than"):
        citations_from_tex(main, max_bytes=50)


def test_unreadable_main_file(tmp_path: Path) -> None:
    with pytest.raises(InputError, match=r"Cannot read missing\.tex"):
        citations_from_tex(tmp_path / "missing.tex")


def test_latin1_source_is_read_with_a_warning(tmp_path: Path) -> None:
    main = tmp_path / "main.tex"
    main.write_bytes(document("Caf\xe9 text \\cite{a}.").encode("latin-1"))
    result = citations_from_tex(main)
    assert result.citations[0].sentence == "Café text [a]."
    assert "Latin-1" in result.warnings[0]


# --- Bibliographies -------------------------------------------------------------------------------


def test_bibliography_files_are_located(tmp_path: Path) -> None:
    (tmp_path / "refs.bib").write_text("@misc{a, title={A}}\n", encoding="utf-8")
    (tmp_path / "more.bib").write_text("@misc{b, title={B}}\n", encoding="utf-8")
    (tmp_path / "outside.bib").write_text("@misc{c, title={C}}\n", encoding="utf-8")
    project = tmp_path / "project"
    (project / "bib").mkdir(parents=True)
    (project / "refs.bib").write_text("@misc{a, title={A}}\n", encoding="utf-8")
    (project / "bib" / "more.bib").write_text("@misc{b, title={B}}\n", encoding="utf-8")
    preamble = (
        "\\addbibresource{bib/more.bib}\n"
        "\\addbibresource[location=remote]{https://example.org/refs.bib}"
    )
    body = "Text \\cite{a}.\n\\bibliography{refs,missing,../outside}"
    result = read(project, body, preamble)
    assert result.bib_files == [
        (project / "bib" / "more.bib").resolve(),
        (project / "refs.bib").resolve(),
    ]
    assert result.missing_bib_files == [
        "https://example.org/refs.bib",
        "missing.bib",
        "../outside.bib",
    ]


def test_hidden_and_non_bib_bibliography_files_are_not_read(tmp_path: Path) -> None:
    (tmp_path / ".private").mkdir()
    (tmp_path / ".private" / "refs.bib").write_text("@misc{a, title={A}}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("@misc{b, title={B}}\n", encoding="utf-8")
    (tmp_path / "refs.txt").write_text("@misc{c, title={C}}\n", encoding="utf-8")
    preamble = (
        "\\addbibresource{.private/refs.bib}\n\\addbibresource{.env}\n\\addbibresource{refs.txt}"
    )
    result = read(tmp_path, "Text \\cite{a}.", preamble)
    assert result.bib_files == []
    assert result.missing_bib_files == [".private/refs.bib", ".env", "refs.txt"]


def test_bibitems_are_read_as_printed_references(tmp_path: Path) -> None:
    body = "\n".join(
        [
            r"Text \cite{vaswani2017,abbott2016}.",
            r"\begin{thebibliography}{9}",
            r"\providecommand \bibinfo [0]{\@secondoftwo}",
            r"\providecommand \doibase [0]{https://doi.org/}",
            r"\bibitem[{Vaswani et~al.(2017)}]{vaswani2017}",
            r"A.~Vaswani, N.~Shazeer, and N.~Parmar.",
            r"\newblock Attention is all you need.",
            r"\newblock In \emph{NeurIPS}, 2017. arXiv:1706.03762.",
            r"\bibitem{abbott2016}",
            r"\bibinfo {author} {B.~P. Abbott} \emph {et~al.},",
            r"\href {\doibase 10.1103/PhysRevLett.116.061102}",
            r"{\bibinfo {journal} {Phys. Rev. Lett.}\ \textbf {\bibinfo {volume} {116}},",
            r"\bibinfo {pages} {061102} (\bibinfo {year} {2016})}",
            r"\bibitem{vaswani2017} A repeated key.",
            r"\end{thebibliography}",
        ]
    )
    result = read(tmp_path, body)
    assert [(ref.id, ref.key, ref.index) for ref in result.bibitems] == [
        ("vaswani2017", "vaswani2017", 0),
        ("abbott2016", "abbott2016", 1),
        ("vaswani2017#2", "vaswani2017", 2),
    ]
    first, second, _ = result.bibitems
    assert first.raw == (
        "A. Vaswani, N. Shazeer, and N. Parmar. Attention is all you need. In NeurIPS, 2017. "
        "arXiv:1706.03762."
    )
    assert first.arxiv_id == "1706.03762"
    assert first.location is not None
    assert (first.location.file, first.location.line) == ("main.tex", 8)
    assert second.raw.startswith("B. P. Abbott et al., Phys. Rev. Lett. 116, 061102 (2016)")
    assert second.doi == "10.1103/physrevlett.116.061102"
    assert result.unresolved_keys(result.bibitems) == []
    assert [c.sentence for c in result.citations] == ["Text [vaswani2017, abbott2016]."]


def test_bbl_file_named_after_the_main_file_is_read(tmp_path: Path) -> None:
    main = write(
        tmp_path,
        {
            "main.tex": document("Text \\cite{a}.\n\\bibliography{refs}"),
            "main.bbl": "\\begin{thebibliography}{1}\n\\bibitem{a}\nA. Author.\n\\newblock "
            "A title.\n\\newblock 2020.\n\\end{thebibliography}\n",
        },
    )
    result = citations_from_tex(main)
    assert result.bib_files == []
    assert result.missing_bib_files == ["refs.bib"]
    assert [(ref.key, ref.raw) for ref in result.bibitems] == [("a", "A. Author. A title. 2020.")]
    assert result.bibitems[0].location is not None
    assert result.bibitems[0].location.file == "main.bbl"


@pytest.mark.parametrize(
    ("target", "problem"),
    [
        pytest.param(".private/notes.txt", "hidden files and folders are not read", id="hidden"),
        pytest.param("notes.txt", "not a TeX file", id="not-tex"),
        pytest.param("../outside.bbl", "outside the document's folder", id="outside"),
    ],
)
def test_bbl_file_named_after_the_main_file_follows_the_include_rules(
    tmp_path: Path, target: str, problem: str
) -> None:
    bibliography = (
        "\\begin{thebibliography}{1}\n\\bibitem{a} SECRET-TOKEN from a file not to read.\n"
        "\\end{thebibliography}\n"
    )
    project = tmp_path / "project"
    main = write(
        project,
        {
            "main.tex": document("Text \\cite{a}."),
            ".private/notes.txt": bibliography,
            "notes.txt": bibliography,
        },
    )
    (tmp_path / "outside.bbl").write_text(bibliography, encoding="utf-8")
    (project / "main.bbl").symlink_to(project / target)
    result = citations_from_tex(main)
    assert result.bibitems == []
    assert result.warnings == [f"Skipped main.bbl: {problem}."]
    assert [c.sentence for c in result.citations] == ["Text [a]."]


# --- The fixture paper ----------------------------------------------------------------------------


def test_fixture_paper() -> None:
    result = citations_from_tex(FIXTURE / "main.tex")
    assert result.main_file == "main.tex"
    assert result.files == ["main.tex", "sections/introduction.tex", "sections/method.tex"]
    assert result.bib_files == [(FIXTURE / "refs.bib").resolve()]
    assert result.warnings == []
    assert result.left_out == 2
    assert [(c.location.file, c.location.line, c.keys) for c in result.citations] == [
        ("main.tex", 12, ["pugh2014sea"]),
        ("main.tex", 13, ["foreman1977manual"]),
        ("sections/introduction.tex", 2, ["darwin1898tides", "doodson1921harmonic"]),
        ("sections/introduction.tex", 3, ["pugh2014sea"]),
        ("sections/introduction.tex", 6, ["hochreiter1997lstm"]),
        ("sections/introduction.tex", 6, ["vaswani2017attention"]),
        ("sections/introduction.tex", 7, ["lecun2015deep"]),
        ("sections/introduction.tex", 8, ["missing2020"]),
        ("sections/method.tex", 6, ["pugh2014sea"]),
        ("sections/method.tex", 20, ["kingma2015adam"]),
        ("main.tex", 20, ["vaswani2017attention"]),
    ]
    sentences = {c.keys[0]: c.sentence for c in result.citations}
    assert sentences["foreman1977manual"] == (
        "We present TideNet, a neural forecaster that beats harmonic analysis "
        "[see foreman1977manual]."
    )
    assert sentences["kingma2015adam"] == "It is minimised with Adam [kingma2015adam]."
    references = load_bib(result.bib_files[0]).references
    assert result.unresolved_keys(references) == ["missing2020"]
    by_reference = result.by_reference(references)
    assert [c.location.line for c in by_reference["pugh2014sea"]] == [12, 3, 6]
    assert [c.keys for c in by_reference["LeCun2015Deep"]] == [["lecun2015deep"]]
    assert "foreman1977manual" in by_reference
    assert "darwin1898tides" in by_reference


# --- Hostile input --------------------------------------------------------------------------------


def test_deep_nesting_and_unclosed_groups_finish_quickly(tmp_path: Path) -> None:
    body = (
        "\\begin{quote}" * 3000
        + "Deep \\cite{a}."
        + "\\end{quote}" * 3000
        + "\n\n"
        + "\\cite{" * 3000
        + "\n\n{" * 2000
        + "\\footnote{" * 500
        + "\n\nEnd \\cite{z}."
    )
    started = time.monotonic()
    result = read(tmp_path, body)
    assert time.monotonic() - started < 10
    assert ["z"] in [c.keys for c in result.citations]


def test_many_document_begins_after_an_open_brace_finish_quickly(tmp_path: Path) -> None:
    main = write(tmp_path, {"main.tex": "{" + "\\begin{document}" * 8000 + "\nText \\cite{a}.\n"})
    started = time.monotonic()
    citations_from_tex(main)
    assert time.monotonic() - started < 2


def test_many_unclosed_environments_finish_quickly(tmp_path: Path) -> None:
    body = "\\begin{foo}x " * 8000 + "\\end{bar} Text \\cite{a}."
    started = time.monotonic()
    result = read(tmp_path, body)
    assert time.monotonic() - started < 2
    assert [c.keys for c in result.citations] == [["a"]]


@pytest.mark.parametrize(
    "opening",
    [
        pytest.param("\\begin{verbatim}", id="verbatim"),
        pytest.param("\\begin{comment}", id="comment"),
        pytest.param("\\(", id="inline-math"),
        pytest.param("\\[", id="display-math"),
    ],
)
def test_many_unclosed_verbatim_environments_and_math_finish_quickly(
    tmp_path: Path, opening: str
) -> None:
    # Each opening sought its end to the end of the text, which took quadratic time: 80,000
    # unclosed verbatim environments (1.3 MB) took about 20 seconds.
    body = "Text \\cite{a}.\n\n" + opening * 80_000
    started = time.monotonic()
    result = read(tmp_path, body)
    assert time.monotonic() - started < 5
    assert [c.keys for c in result.citations] == [["a"]]


def test_many_verb_commands_without_their_delimiter_finish_quickly(tmp_path: Path) -> None:
    # Each \\verb sought its delimiter, and the line's end, to the end of the text: 60,000 of
    # them with a delimiter of their own (360 KB on one line) took about 7 seconds.
    body = "Text \\cite{a}.\n\n" + "".join("\\verb" + chr(0x10000 + i) for i in range(60_000))
    started = time.monotonic()
    result = read(tmp_path, body)
    assert time.monotonic() - started < 2
    assert [c.keys for c in result.citations] == [["a"]]


def test_a_verb_longer_than_the_limit_is_read_as_text(tmp_path: Path) -> None:
    short = read(tmp_path, "\\verb|\\cite{b}| Text \\cite{a}.")
    assert [c.keys for c in short.citations] == [["a"]]
    padding = "x" * 2_100
    long = read(tmp_path, f"\\verb|{padding} \\cite{{b}}| Text \\cite{{a}}.")
    assert [c.keys for c in long.citations] == [["b"], ["a"]]


@pytest.mark.parametrize(
    ("opening", "in_preamble"),
    [
        pytest.param("\\footnote{", False, id="footnote"),
        pytest.param("\\cite{", False, id="cite"),
        pytest.param("\\label{", False, id="label"),
        pytest.param("\\footnote{" * 1000 + "}" * 1000, False, id="nested-closed"),
        pytest.param("\\item[", False, id="option"),
        pytest.param("\\item[{}", False, id="option-with-groups"),
        pytest.param("\\newcommand{", True, id="definition"),
        pytest.param("\\bibliography{", True, id="bibliography"),
    ],
)
def test_many_unclosed_groups_finish_quickly(
    tmp_path: Path, opening: str, in_preamble: bool
) -> None:
    # Each opening was scanned for its end up to 20,000 characters (2,000 for an optional
    # argument), so a megabyte of them took up to minutes: 100,000 unclosed footnotes about 60
    # seconds.
    hostile = opening * (1_000_000 // len(opening))
    preamble, body = (hostile, "") if in_preamble else ("", hostile)
    started = time.monotonic()
    result = read(tmp_path, "Text \\cite{a}.\n\n" + body, preamble)
    assert time.monotonic() - started < 10
    assert result.citations[0].keys == ["a"]


def test_many_citations_in_one_long_file_are_located_quickly(tmp_path: Path) -> None:
    # The line of each citation was counted from the start of its file: time quadratic in the
    # length of the file (40,000 citations took over 3 seconds, so these would take about 27).
    # Read in linear time they take about 2 seconds, twice that on a slow machine.
    body = "A claim \\cite{a}.\n" * 120_000
    started = time.monotonic()
    result = read(tmp_path, body)
    assert time.monotonic() - started < 12
    assert len(result.citations) == 120_000
    assert result.citations[-1].location.line == 120_003


def test_environments_close_at_their_own_end_when_nested(tmp_path: Path) -> None:
    body = (
        "\\begin{quote}Outer \\begin{quote}inner \\cite{a}.\\end{quote} more \\cite{b}."
        "\\end{quote}\n\n\\begin{figure}\\caption{A figure \\cite{c}.}\\end{figure}\n\n"
        "\\begin{figure}\\begin{figure}\\caption{Nested \\cite{d}.}\\end{figure}\\end{figure}"
    )
    assert [keys for _, keys in cited(tmp_path, body)] == [["a"], ["b"], ["c"], ["d"]]


def test_a_macro_that_repeats_a_long_argument_is_not_built(tmp_path: Path) -> None:
    preamble = "\\newcommand{\\x}[1]{" + "#1" * 9990 + "}"
    body = "See \\cite{a}. \\x{" + "word " * 3990 + "}\n\nAfter \\cite{b}."
    started = time.monotonic()
    result = read(tmp_path, body, preamble)
    assert time.monotonic() - started < 2
    assert [c.keys for c in result.citations] == [["a"], ["b"]]
    assert "word" not in " ".join(c.sentence for c in result.citations)


def test_the_expansion_budget_is_shared_by_bibliography_entries(tmp_path: Path) -> None:
    preamble = "\\newcommand{\\x}[1]{" + "#1" * 50 + "}"
    items = "".join(
        f"\\bibitem{{k{index}}} A. Author. \\x{{{'y' * 19000}}}\n" for index in range(60)
    )
    body = f"See \\cite{{k0}}.\n\\begin{{thebibliography}}{{9}}\n{items}\\end{{thebibliography}}"
    started = time.monotonic()
    result = read(tmp_path, body, preamble)
    assert time.monotonic() - started < 5
    assert len(result.bibitems) == 60
