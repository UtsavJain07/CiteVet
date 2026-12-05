"""Tests for the builder of the ``real`` dataset (``bench/build_real.py``)."""

from __future__ import annotations

import gzip
import io
import json
import re
import tarfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest

from bench import build_real, common
from bench.build_real import (
    ArxivClient,
    ArxivError,
    BibLibrary,
    LatexSource,
    Paper,
    RateLimited,
    UnusableSource,
    aux_keys,
    bbl_keys,
    build,
    cite_keys,
    find_citations,
    load_papers,
    main,
    parse_record,
    read_source,
    select_papers,
    strip_tex_comments,
    unpack_source,
    without_fields,
)
from citevet.extract.bib import parse_bib

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "bench"
SOURCE = FIXTURES / "arxiv_source"
PAPER = Paper(
    id="2101.00001", version=2, title="A Small Paper on Citations", category="cs.CL", split="dev"
)


def fixture_source() -> LatexSource:
    paths = [path.relative_to(SOURCE).as_posix() for path in SOURCE.rglob("*") if path.is_file()]
    return read_source(SOURCE, paths)


def source_archive() -> bytes:
    """The fixture source as arXiv sends it: a gzipped tar archive."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in sorted(SOURCE.rglob("*")):
            if path.is_file():
                archive.add(path, arcname=path.relative_to(SOURCE).as_posix())
    return buffer.getvalue()


def tar_bytes(members: list[tuple[tarfile.TarInfo, bytes | None]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for info, data in members:
            if data is not None:
                info.size = len(data)
            archive.addfile(info, io.BytesIO(data) if data is not None else None)
    return buffer.getvalue()


def regular(name: str, data: bytes) -> tuple[tarfile.TarInfo, bytes]:
    return tarfile.TarInfo(name), data


def seed_cache(cache: Path, paper: Paper = PAPER, *, eprint: bytes | None = None) -> None:
    stem = paper.id.replace("/", "_")
    (cache / "eprint").mkdir(parents=True, exist_ok=True)
    (cache / "meta").mkdir(parents=True, exist_ok=True)
    (cache / "eprint" / f"{stem}v{paper.version}").write_bytes(eprint or source_archive())
    record = (FIXTURES / "arxiv_oai_record.xml").read_text(encoding="utf-8")
    record = record.replace("2101.00001", paper.id)
    (cache / "meta" / f"{stem}.xml").write_text(record, encoding="utf-8")


# --- The paper list ------------------------------------------------------------------------


def test_committed_paper_list_spreads_fields_and_splits_by_paper() -> None:
    papers = load_papers(build_real.PAPERS)
    assert len(papers) == 12
    assert len({paper.id for paper in papers}) == 12
    dev = [paper for paper in papers if paper.split == "dev"]
    assert len(dev) == 4
    for paper in papers:
        year = 2000 + int(paper.id[:2])
        assert 2019 <= year <= 2025, paper.id
    archives = [paper.category.split(".")[0] for paper in papers]
    assert archives.count("cs") == 3
    assert len(set(archives)) >= 9
    assert len({paper.category.split(".")[0] for paper in dev}) == len(dev)
    test_archives = {paper.category.split(".")[0] for paper in papers if paper.split == "test"}
    assert len(test_archives) >= 6


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ('id = "2101.00001v2"\nversion = 2', "without a version"),
        ('id = "2101.00001"\nversion = 0', "version"),
        ('id = "2101.00001"\nversion = true', "version"),
        ('id = "2101.00001"\nversion = 1\ntitle = ""', "title"),
        ('id = "2101.00001"\nversion = 1\ntitle = "T"', "category"),
        (
            'id = "2101.00001"\nversion = 1\ntitle = "T"\ncategory = "cs.CL"\nsplit = "train"',
            "split",
        ),
    ],
)
def test_load_papers_rejects_mistakes(tmp_path: Path, table: str, message: str) -> None:
    path = tmp_path / "papers.toml"
    path.write_text(f"[[paper]]\n{table}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_papers(path)


def test_load_papers_rejects_repeated_ids(tmp_path: Path) -> None:
    entry = '[[paper]]\nid = "2101.00001"\nversion = 1\ntitle = "T"\ncategory = "cs.CL"\n'
    path = tmp_path / "papers.toml"
    path.write_text(f'{entry}split = "dev"\n{entry}split = "test"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="more than once"):
        load_papers(path)


def test_select_papers_accepts_versions_and_rejects_unknown_ids() -> None:
    other = Paper(id="1904.02610", version=4, title="T", category="q-bio.PE", split="test")
    assert select_papers([PAPER, other], None) == [PAPER, other]
    assert select_papers([PAPER, other], ["1904.02610v4", "1904.02610"]) == [other]
    with pytest.raises(ValueError, match="not listed"):
        select_papers([PAPER], ["2201.99999"])


# --- Citations -----------------------------------------------------------------------------


def test_cite_keys_reads_natbib_biblatex_and_apacite_commands() -> None:
    text = r"""
    \citep[see][p.~3]{a, b} and \citet*{c}; \citealp{d}, \parencite[12]{e}, \textcite{f},
    \Citet{g}, \cite<e.g.,>[p.~1]{h}, \cites[p.~1]{i}[p.~2]{j}, \citep{a} again,
    \nocite{*} \citestyle{nature} \setcitestyle{round} \citetext{free text}
    \newcommand{\mycite}[1]{\citep{#1}} \footcite{k}\autocite
      {l,
       m}
    """
    assert cite_keys(text) == list("abcdefghijklm")


def test_strip_tex_comments_keeps_escaped_percent_signs() -> None:
    text = (
        "kept 100\\% \\cite{a} % \\cite{b}\n"
        "line break \\\\% \\cite{c}\n"
        "\\begin{comment}\\cite{d}\\end{comment}\n"
        "\\iffalse \\cite{e} \\fi \\cite{f}\n"
    )
    cleaned = strip_tex_comments(text)
    assert "100\\%" in cleaned
    assert cite_keys(cleaned) == ["a", "f"]


def test_bbl_keys_reads_natbib_labels_with_brackets_and_braces() -> None:
    text = r"""
    \bibitem[{Smith et~al.(2020{\natexlab{a}})Smith, Jones, and Lee}]{smith:2020a}
    Smith [and] friends.
    \bibitem [{\citenamefont {Cunha}\ and\ \citenamefont {Herdeiro}(2018)}]{Cunha:2018acu}%
    \BibitemOpen
    \bibitem{plain-key} A plain item.
    % \bibitem{commented}
    \bibitem[Short(1999)]
      {short1999}
    """
    assert bbl_keys(text) == ["smith:2020a", "Cunha:2018acu", "plain-key", "short1999"]


def test_bbl_keys_reads_biblatex_entries_and_missing_keys() -> None:
    text = r"""
    \refsection{0}
      \datalist[entry]{nty/global//global/global}
        \entry{first}{article}{}
          \field{title}{A}
        \endentry
        \entry{second}{book}{}{}
        \endentry
        \missing{lost}
      \enddatalist
    \endrefsection
    """
    assert bbl_keys(text) == ["first", "second", "lost"]


def test_aux_keys_follows_included_aux_files() -> None:
    files = {
        "main.aux": "\\citation{a,b}\n\\abx@aux@cite{0}{c}\n\\@input{chap/one.aux}\n",
        "chap/one.aux": "\\abx@aux@cite{d}\n\\citation{a}\n\\citation{*}\n",
    }
    assert aux_keys("main.aux", files) == ["a", "b", "c", "d"]


def test_find_citations_orders_bbl_keys_by_first_citation() -> None:
    citations = find_citations(fixture_source())
    assert citations.origin == "bbl"
    assert citations.keys == [
        "erdos1959",
        "vaswani2017",
        "knuth1984",
        "lamport1994",
        "dataset2020",
        "nowhere2019",
    ]
    assert citations.bbl_order == sorted(citations.keys)
    assert citations.bib_files == ["refs.bib", "extra.bib"]


def test_find_citations_uses_aux_then_tex_without_bbl() -> None:
    source = fixture_source()
    no_bbl = LatexSource(tex=source.tex, bib=source.bib, bbl={}, aux={})
    from_tex = find_citations(no_bbl)
    assert from_tex.origin == "tex"
    assert from_tex.bbl_order is None
    assert from_tex.keys[:2] == ["erdos1959", "vaswani2017"]
    assert "hidden2017" not in from_tex.keys
    assert "commented2018" not in from_tex.keys

    with_aux = LatexSource(
        tex=source.tex, bib=source.bib, bbl={}, aux={"main.aux": "\\citation{z}"}
    )
    assert find_citations(with_aux).keys == ["z"]


def test_find_citations_follows_documents_whose_body_is_included() -> None:
    tex = {
        "ms.tex": "\\documentclass{aastex631}\n\\input{body}\n",
        "body.tex": "\\begin{document}\\citep{b, a}\\input{sec/one}\\end{document}",
        "sec/one.tex": "\\citet{c}",
        "figure.tex": "\\documentclass{standalone}\\begin{document}x\\end{document}",
        "old_draft.tex": "\\cite{z}",
    }
    bbl = {"ms.bbl": "\\bibitem{a}\\bibitem{b}\\bibitem{c}\\bibitem{z}"}
    citations = find_citations(LatexSource(tex=tex, bib={}, bbl=bbl, aux={}))
    assert citations.keys == ["b", "a", "c", "z"]
    without_bbl = find_citations(LatexSource(tex=tex, bib={}, bbl={}, aux={}))
    assert without_bbl.keys == ["b", "a", "c"]


def test_find_citations_leaves_out_revtex_footnotes() -> None:
    tex = {"main.tex": "\\documentclass{revtex4-2}\\begin{document}\\cite{Note7, a}x\\footnote{y}"}
    bbl = {
        "main.bbl": (
            "\\bibitem [{\\citenamefont {A}(2019)}]{a}%\n"
            "\\bibitem [{Note1()}]{Note1}%\n\\BibitemOpen \\bibinfo {note} {y}\n"
            "\\bibitem [{Note7()}]{Note7}%\n"
        )
    }
    notes = '@FOOTNOTE{Note1,key="Note1",note="y"}\n@misc{Note7, title = {Cited}}\n'
    source = LatexSource(tex=tex, bib={"mainNotes.bib": notes}, bbl=bbl, aux={})
    citations = find_citations(source)
    assert citations.keys == ["Note7", "a"]
    assert citations.bbl_order == ["a", "Note1", "Note7"]
    library = BibLibrary(source.bib)
    assert library.get("Note1") is None
    assert library.get("Note7") is not None


def test_find_citations_reads_a_bbl_the_document_inputs() -> None:
    tex = {"paper.tex": "\\documentclass{article}\\begin{document}\\cite{b}\\input{refs.bbl}"}
    bbl = {"refs.bbl": "\\bibitem{a}\\bibitem{b}", "stale.bbl": "\\bibitem{c}"}
    citations = find_citations(LatexSource(tex=tex, bib={}, bbl=bbl, aux={}))
    assert citations.keys == ["b", "a"]
    assert citations.bbl_order == ["a", "b"]


# --- Entries -------------------------------------------------------------------------------


def test_without_fields_cuts_only_the_dropped_assignments() -> None:
    raw = (
        "@article{k,\n"
        "  title = {A {B} c},\n"
        "  abstract = {Line one, 50% of {all}\n     line two},\n"
        "  journal = jfm # { (2nd series)}, keywords = {x, y},\n"
        "  % note = {commented},\n"
        '  year = "2020",\n'
        "  file = {a.pdf}\n"
        "}"
    )
    text, words = without_fields(raw, lambda name: name in {"abstract", "keywords", "file"})
    assert text == (
        "@article{k,\n"
        "  title = {A {B} c},\n"
        "  journal = jfm # { (2nd series)}, \n"
        "  % note = {commented},\n"
        '  year = "2020",\n'
        "}"
    )
    assert words == ["jfm"]


def test_without_fields_stops_at_text_it_cannot_read() -> None:
    raw = "@misc{k, title = {Open, abstract = {x}}"
    assert without_fields(raw, lambda name: name == "abstract") == (raw, [])


def test_entries_keep_the_strings_they_use() -> None:
    bib = {
        "refs.bib": (
            '@STRING(jfm = "J. Fluid Mech.")\n'
            "@string{other = {Unrelated}}\n"
            '% @string{full = "commented out"}\n'
            '@string{full = jfm # " (Cambridge)"}\n'
            "@article{flow, title = {Flow}, journal = full, month = jan, year = 2001}\n"
        )
    }
    entry = BibLibrary(bib).get("flow")
    assert entry is not None
    assert entry.text == (
        '@STRING(jfm = "J. Fluid Mech.")\n'
        '@string{full = jfm # " (Cambridge)"}\n'
        "@article{flow, title = {Flow}, journal = full, month = jan, year = 2001}"
    )
    parsed = parse_bib(entry.text)
    assert [reference.venue for reference in parsed.references] == ["J. Fluid Mech. (Cambridge)"]
    assert parsed.problems == []


def test_entries_find_strings_defined_in_other_bib_files() -> None:
    bib = {
        "abbrev.bib": '@string{prl = "Phys. Rev. Lett."}\n@string{prl2 = prl # " (2)"}\n',
        "refs.bib": "@article{x, title = {X}, journal = prl2}\n",
    }
    entry = BibLibrary(bib, ["abbrev.bib", "refs.bib"]).get("x")
    assert entry is not None
    assert entry.text.splitlines()[:2] == [
        '@string{prl = "Phys. Rev. Lett."}',
        '@string{prl2 = prl # " (2)"}',
    ]
    parsed = parse_bib(entry.text)
    assert parsed.references[0].venue == "Phys. Rev. Lett. (2)"
    assert parsed.problems == []


def test_crossref_children_stay_single_entries_that_name_their_parent() -> None:
    tex = {"main.tex": "\\documentclass{article}\\begin{document}\\cite{child}"}
    bib = {
        "refs.bib": (
            "@inproceedings{child, title = {Child}, crossref = {conf02}}\n"
            "@proceedings{conf02, title = {Proceedings of Conf}, year = 2002}\n"
        )
    }
    source = LatexSource(tex=tex, bib=bib, bbl={}, aux={})
    (item,) = build_real.assemble(PAPER, source, license=None).items
    assert item.meta["crossref"] == "conf02"
    assert item.bibtex == "@inproceedings{child, title = {Child}, crossref = {conf02}}"
    assert len(parse_bib(item.bibtex).references) == 1


def test_large_bib_files_are_reduced_to_the_cited_entries() -> None:
    text = (
        '@string{acl = "Association for Computational Linguistics"}\n'
        "@inproceedings{Kept-2020,\n  title = {Kept},\n  publisher = acl,\n}\n"
        "@inproceedings{other-2020,\n  title = {Other},\n}\n"
        "  @misc{AlsoKept, title = {Also}}\n"
    )
    reduced = build_real.reduce_bib(text, {"kept-2020", "alsokept"})
    assert reduced.count("\n") == text.count("\n")
    assert "other-2020" not in reduced
    references = parse_bib(reduced).references
    assert [(ref.key, ref.location.line if ref.location else None) for ref in references] == [
        ("Kept-2020", 2),
        ("AlsoKept", 9),
    ]
    assert references[0].publisher == "Association for Computational Linguistics"


def test_library_reduces_files_over_citevets_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_real, "MAX_BIB_BYTES", 10)
    bib = {"anthology.bib": "@misc{a, title = {A}}\n@misc{b, title = {B}}\n"}
    library = BibLibrary(bib, wanted=["A"])
    assert library.get("a") is not None
    assert library.get("b") is None


def test_library_prefers_named_files_and_matches_case_insensitively() -> None:
    bib = {
        "a.bib": "@misc{Dup, title = {From a}}\n",
        "b.bib": "@misc{dup, title = {From b}}\n@misc{Other, title = {Only b}}\n",
    }
    named_b_first = BibLibrary(bib, ["b.bib"])
    entry = named_b_first.get("Dup")
    assert entry is not None
    assert entry.file == "a.bib"
    lowered = named_b_first.get("dup")
    assert lowered is not None
    assert lowered.file == "b.bib"
    folded = named_b_first.get("OTHER")
    assert folded is not None
    assert folded.key == "Other"
    assert named_b_first.get("absent") is None


def test_items_hold_the_entry_as_written() -> None:
    built = build_real.assemble(PAPER, fixture_source(), license=None)
    by_key = {item.meta["key"]: item for item in built.items}
    assert list(by_key) == ["erdos1959", "vaswani2017", "knuth1984", "lamport1994", "dataset2020"]
    erdos = by_key["erdos1959"]
    assert erdos.id == "real:2101.00001:erdos1959"
    assert (erdos.dataset, erdos.split, erdos.label, erdos.kind) == (
        "real",
        "dev",
        "real",
        "bibtex",
    )
    assert erdos.origin == "2101.00001"
    assert erdos.meta == {"key": "erdos1959", "bib_file": "refs.bib", "line": 4, "cite_order": 1}
    assert erdos.bibtex is not None
    assert erdos.bibtex.startswith(
        '@string{pm = "Publicationes Mathematicae"}\n@article{erdos1959,'
    )
    assert "Erd{\\H{o}}s, P. and R{\\'e}nyi, A." in erdos.bibtex
    for name in ("abstract", "keywords", "unused"):
        assert name not in erdos.bibtex
    assert "Addison-Wesley" in (by_key["knuth1984"].bibtex or "")
    assert by_key["knuth1984"].meta["bib_file"] == "refs.bib"
    assert "mendeley-groups" not in (by_key["dataset2020"].bibtex or "")
    for item in built.items:
        parsed = parse_bib(item.bibtex or "")
        assert len(parsed.references) == 1
        assert parsed.references[0].key == item.meta["key"]
    assert built.record["missing"] == ["nowhere2019"]
    assert built.record["entries"] == 5
    assert built.record["cited"] == 6
    assert built.record["bib_files"] == 2


# --- Unpacking -----------------------------------------------------------------------------


def test_unpack_extracts_only_safe_source_files(tmp_path: Path) -> None:
    link = tarfile.TarInfo("link.tex")
    link.type = tarfile.SYMTYPE
    link.linkname = "/etc/passwd"
    hard = tarfile.TarInfo("hard.bib")
    hard.type = tarfile.LNKTYPE
    hard.linkname = "main.tex"
    folder = tarfile.TarInfo("sub")
    folder.type = tarfile.DIRTYPE
    data = tar_bytes(
        [
            regular("main.tex", b"\\documentclass{article}"),
            regular("refs.BIB", b"@misc{a, title={A}}"),
            regular("figure.png", b"\x89PNG"),
            regular("../escape.tex", b"outside"),
            regular("/absolute.bib", b"outside"),
            (link, None),
            (hard, None),
            (folder, None),
            regular("sub/part.tex", b"part"),
        ]
    )
    dest = tmp_path / "out"
    dest.mkdir()
    assert unpack_source(data, dest) == ["main.tex", "refs.BIB", "sub/part.tex"]
    assert not (tmp_path / "escape.tex").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["out"]


def test_unpack_reads_uncompressed_archives_and_decodes_text(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        data = "@misc{a, author = {M\u00fcller}}\r\n".encode("latin-1")
        info = tarfile.TarInfo("refs.bib")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    paths = unpack_source(buffer.getvalue(), tmp_path)
    source = read_source(tmp_path, paths)
    assert source.bib == {"refs.bib": "@misc{a, author = {M\u00fcller}}\n"}
    assert build_real.decode_text(b"\xef\xbb\xbfutf-8 \xc3\xa9") == "utf-8 \u00e9"
    assert build_real.file_stem("hep-th/9901001") == "hep-th_9901001"


def test_unpack_reads_a_single_gzipped_file(tmp_path: Path) -> None:
    data = gzip.compress(b"\\documentclass{article}\\begin{document}\\end{document}")
    assert unpack_source(data, tmp_path) == ["main.tex"]
    assert (tmp_path / "main.tex").read_bytes().startswith(b"\\documentclass")


@pytest.mark.parametrize(
    "data",
    [
        b"%PDF-1.7 ...",
        gzip.compress(b"%PDF-1.5"),
        gzip.compress(b"\x00\x01binary"),
        b"\x1f\x8b\x08",
    ],
)
def test_unpack_rejects_downloads_without_latex(tmp_path: Path, data: bytes) -> None:
    with pytest.raises(UnusableSource):
        unpack_source(data, tmp_path)


def test_unpack_enforces_size_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(build_real, "MAX_FILE_BYTES", 10)
    data = tar_bytes([regular("big.tex", b"x" * 11), regular("small.tex", b"x")])
    assert unpack_source(data, tmp_path / "a") == ["small.tex"]

    monkeypatch.setattr(build_real, "MAX_TEXT_BYTES", 15)
    many = tar_bytes([regular(f"f{index}.tex", b"x" * 8) for index in range(3)])
    with pytest.raises(UnusableSource, match="too large"):
        unpack_source(many, tmp_path / "b")

    monkeypatch.setattr(build_real, "MAX_TEXT_BYTES", 1000)
    monkeypatch.setattr(build_real, "MAX_MEMBERS", 2)
    with pytest.raises(UnusableSource, match="too large"):
        unpack_source(many, tmp_path / "c")


# --- Talking to arXiv ----------------------------------------------------------------------


@dataclass
class FakeTime:
    now: float = 1_000_000.0
    sleeps: list[float] = field(default_factory=list)

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


Handler = Callable[[httpx.Request], httpx.Response]


def queued(*responses: httpx.Response, seen: list[httpx.Request] | None = None) -> Handler:
    remaining: Iterator[httpx.Response] = iter(responses)

    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return next(remaining)

    return handle


def client_for(cache: Path, handler: Handler, fake: FakeTime) -> ArxivClient:
    return ArxivClient(
        cache, transport=httpx.MockTransport(handler), clock=fake.clock, sleep=fake.sleep
    )


def test_client_spaces_requests_also_across_runs(tmp_path: Path) -> None:
    fake = FakeTime()
    seen: list[httpx.Request] = []
    responses = [httpx.Response(200, content=b"ok") for _ in range(3)]
    handler = queued(*responses, seen=seen)
    with client_for(tmp_path, handler, fake) as client:
        assert client.fetch("https://export.arxiv.org/api/query", {"id_list": "1"}) == b"ok"
        fake.now += 4
        client.fetch("https://export.arxiv.org/api/query")
    assert fake.sleeps == [build_real.SPACING - 4]
    with client_for(tmp_path, handler, fake) as again:
        again.fetch("https://export.arxiv.org/api/query")
    assert fake.sleeps[-1] == build_real.SPACING
    assert all(request.headers["user-agent"] == "citevet-bench" for request in seen)
    assert "@" not in seen[0].headers["user-agent"]
    assert seen[0].url.params["id_list"] == "1"


def test_client_waits_at_least_a_minute_after_429_and_503(tmp_path: Path) -> None:
    fake = FakeTime()
    handler = queued(
        httpx.Response(429), httpx.Response(503), httpx.Response(200, content=b"source")
    )
    with client_for(tmp_path, handler, fake) as client:
        assert client.fetch("https://export.arxiv.org/src/2101.00001v2") == b"source"
        assert client.requests == 3
    long_waits = [seconds for seconds in fake.sleeps if seconds > build_real.SPACING]
    assert long_waits == [build_real.RETRY_WAIT, 2 * build_real.RETRY_WAIT]


def test_client_stops_when_arxiv_keeps_refusing_and_later_runs_hold_off(tmp_path: Path) -> None:
    fake = FakeTime()
    handler = queued(*(httpx.Response(429) for _ in range(build_real.MAX_ATTEMPTS)))
    with client_for(tmp_path, handler, fake) as client:
        with pytest.raises(RateLimited):
            client.fetch("https://export.arxiv.org/api/query")
        assert client.requests == build_real.MAX_ATTEMPTS
    assert fake.sleeps == [60.0, 120.0, 240.0]

    fake.now += 60
    with client_for(tmp_path, queued(httpx.Response(200)), fake) as later:
        with pytest.raises(RateLimited, match="refused requests recently"):
            later.fetch("https://export.arxiv.org/api/query")
        assert later.requests == 0
    fake.now += build_real.COOLDOWN
    with client_for(tmp_path, queued(httpx.Response(200, content=b"ok")), fake) as rested:
        assert rested.fetch("https://export.arxiv.org/api/query") == b"ok"


def test_client_stops_at_once_when_asked_to_wait_too_long(tmp_path: Path) -> None:
    fake = FakeTime()
    handler = queued(httpx.Response(503, headers={"Retry-After": "3600"}))
    with client_for(tmp_path, handler, fake) as client:
        with pytest.raises(RateLimited):
            client.fetch("https://export.arxiv.org/oai2")
        assert client.requests == 1


def test_client_follows_redirects_only_within_arxiv(tmp_path: Path) -> None:
    fake = FakeTime()
    seen: list[httpx.Request] = []
    handler = queued(
        httpx.Response(301, headers={"Location": "/src/2101.00001v2"}),
        httpx.Response(200, content=b"archive"),
        httpx.Response(302, headers={"Location": "https://example.com/elsewhere"}),
        httpx.Response(404),
        seen=seen,
    )
    with client_for(tmp_path, handler, fake) as client:
        assert client.fetch("https://export.arxiv.org/e-print/2101.00001v2") == b"archive"
        assert str(seen[1].url) == "https://export.arxiv.org/src/2101.00001v2"
        with pytest.raises(ArxivError, match="HTTP 302"):
            client.fetch("https://export.arxiv.org/e-print/2101.00002v1")
        with pytest.raises(ArxivError, match="HTTP 404"):
            client.fetch("https://export.arxiv.org/src/2101.00003v1")
    assert len(seen) == 4


def test_client_refuses_oversized_downloads_and_still_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_real, "MAX_DOWNLOAD_BYTES", 4)
    fake = FakeTime()
    handler = queued(httpx.Response(200, content=b"too long"), httpx.Response(200, content=b"ok"))
    with client_for(tmp_path, handler, fake) as client:
        with pytest.raises(ArxivError, match="larger than"):
            client.fetch("https://export.arxiv.org/src/2101.00001v2")
        assert client.fetch("https://export.arxiv.org/api/query") == b"ok"
    assert fake.sleeps == [build_real.SPACING]


def test_client_caches_downloads_and_works_offline(tmp_path: Path) -> None:
    fake = FakeTime()
    seen: list[httpx.Request] = []
    handler = queued(httpx.Response(200, content=b"archive"), httpx.Response(200, content=b"x"))
    with client_for(tmp_path, queued(*[], seen=seen), fake) as unused:
        assert unused.requests == 0
    with client_for(tmp_path, handler, fake) as client:
        assert client.eprint("2101.00001", 2) == b"archive"
        assert client.eprint("2101.00001", 2) == b"archive"
        assert client.requests == 1
    offline = ArxivClient(tmp_path, offline=True)
    assert offline.eprint("2101.00001", 2) == b"archive"
    with pytest.raises(ArxivError, match="not in the cache"):
        offline.eprint("2101.00001", 3)
    with pytest.raises(ArxivError, match="not in the cache"):
        offline.record("2101.00001")
    offline.close()


def test_client_asks_oai_for_the_record(tmp_path: Path) -> None:
    fake = FakeTime()
    seen: list[httpx.Request] = []
    record = (FIXTURES / "arxiv_oai_record.xml").read_bytes()
    with client_for(
        tmp_path, queued(httpx.Response(200, content=record), seen=seen), fake
    ) as client:
        assert client.record("2101.00001") == record
    assert seen[0].url.host == "oaipmh.arxiv.org"
    assert seen[0].url.path == "/oai"
    assert dict(seen[0].url.params) == {
        "verb": "GetRecord",
        "identifier": "oai:arXiv.org:2101.00001",
        "metadataPrefix": "arXiv",
    }


def test_parse_record_reads_title_categories_and_licence() -> None:
    record = parse_record((FIXTURES / "arxiv_oai_record.xml").read_bytes())
    assert record.id == "2101.00001"
    assert record.title == "A Small Paper on Citations"
    assert record.categories[0] == "cs.CL"
    assert record.license == "http://creativecommons.org/licenses/by/4.0/"


def test_parse_record_reports_oai_errors() -> None:
    error = (
        b'<?xml version="1.0"?><OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">'
        b'<error code="idDoesNotExist">Malformed identifier</error></OAI-PMH>'
    )
    with pytest.raises(ArxivError, match="idDoesNotExist"):
        parse_record(error)
    with pytest.raises(ArxivError, match="not XML"):
        parse_record(b"<html")


# --- Building the dataset ------------------------------------------------------------------


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "data"
    directory.mkdir()
    monkeypatch.setattr(common, "HASHES", directory / "hashes.json")
    return directory


def test_build_writes_items_manifest_and_hashes(tmp_path: Path, data_dir: Path) -> None:
    cache = tmp_path / "cache"
    seed_cache(cache)
    with ArxivClient(cache, offline=True) as client:
        assert build([PAPER], client, data_dir=data_dir, prune=True)
    items = common.read_items(data_dir / "real" / "2101.00001.jsonl")
    assert [item.id for item in items] == sorted(item.id for item in items)
    assert len(items) == 5
    manifest = json.loads((data_dir / "real" / "manifest.json").read_text(encoding="utf-8"))
    (record,) = manifest["papers"]
    assert record["license"] == "http://creativecommons.org/licenses/by/4.0/"
    assert record["cited_from"] == "bbl"
    assert record["missing"] == ["nowhere2019"]
    assert record["bbl_order"][0] == "dataset2020"
    assert manifest["totals"] == {
        "papers": 1,
        "entries": 5,
        "dev_entries": 5,
        "test_entries": 0,
        "missing": 1,
    }
    hashes = json.loads((data_dir / "hashes.json").read_text(encoding="utf-8"))
    assert set(hashes) == {"real/2101.00001.jsonl", "real/manifest.json"}
    assert hashes["real/2101.00001.jsonl"] == common.sha256_file(
        data_dir / "real" / "2101.00001.jsonl"
    )


def test_build_is_deterministic_and_idempotent(tmp_path: Path, data_dir: Path) -> None:
    cache = tmp_path / "cache"
    seed_cache(cache)

    def snapshot() -> dict[str, bytes]:
        return {
            path.relative_to(data_dir).as_posix(): path.read_bytes()
            for path in sorted(data_dir.rglob("*"))
            if path.is_file()
        }

    with ArxivClient(cache, offline=True) as client:
        build([PAPER], client, data_dir=data_dir, prune=True)
        first = snapshot()
        build([PAPER], client, data_dir=data_dir, prune=True)
    assert snapshot() == first


def test_build_keeps_other_papers_and_prunes_unlisted_ones(tmp_path: Path, data_dir: Path) -> None:
    cache = tmp_path / "cache"
    other = Paper(id="2202.00002", version=1, title="Other", category="q-bio.PE", split="test")
    seed_cache(cache)
    seed_cache(cache, other)
    with ArxivClient(cache, offline=True) as client:
        assert build([PAPER, other], client, data_dir=data_dir, prune=True)
        assert build([other], client, data_dir=data_dir, prune=False)
        manifest = json.loads((data_dir / "real" / "manifest.json").read_text(encoding="utf-8"))
        assert [record["id"] for record in manifest["papers"]] == ["2101.00001", "2202.00002"]
        assert build([other], client, data_dir=data_dir, prune=True)
    assert sorted(path.name for path in (data_dir / "real").iterdir()) == [
        "2202.00002.jsonl",
        "manifest.json",
    ]
    hashes = json.loads((data_dir / "hashes.json").read_text(encoding="utf-8"))
    assert set(hashes) == {"real/2202.00002.jsonl", "real/manifest.json"}


def test_build_reports_papers_it_cannot_build(tmp_path: Path, data_dir: Path) -> None:
    cache = tmp_path / "cache"
    pdf_only = Paper(id="2303.00003", version=1, title="PDF", category="astro-ph.EP", split="test")
    uncached = Paper(id="2404.00004", version=1, title="New", category="gr-qc", split="test")
    seed_cache(cache)
    seed_cache(cache, pdf_only, eprint=b"%PDF-1.5 ...")
    with ArxivClient(cache, offline=True) as client:
        assert not build([pdf_only, uncached, PAPER], client, data_dir=data_dir, prune=False)
        assert client.requests == 0
    assert sorted(path.name for path in (data_dir / "real").iterdir()) == [
        "2101.00001.jsonl",
        "manifest.json",
    ]


def test_build_rejects_sources_without_a_bib_file(tmp_path: Path, data_dir: Path) -> None:
    cache = tmp_path / "cache"
    eprint = tar_bytes([regular("main.tex", b"\\documentclass{article}\\begin{document}\\cite{a}")])
    seed_cache(cache, eprint=eprint)
    with ArxivClient(cache, offline=True) as client:
        assert not build([PAPER], client, data_dir=data_dir, prune=False)
    assert not (data_dir / "real" / "2101.00001.jsonl").exists()


def test_main_builds_from_the_cache_offline(
    tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    seed_cache(cache)
    papers = tmp_path / "papers.toml"
    papers.write_text(
        '[[paper]]\nid = "2101.00001"\nversion = 2\ntitle = "A Small Paper on Citations"\n'
        'category = "cs.CL"\nsplit = "dev"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(build_real, "PAPERS", papers)
    monkeypatch.setattr(build_real, "ARXIV_CACHE", cache)
    monkeypatch.setattr(build_real, "DATA", data_dir)
    assert main(["--offline", "--only", "2101.00001v2"]) == 0
    assert (data_dir / "real" / "2101.00001.jsonl").is_file()
    assert main(["--offline", "--only", "1999.00000"]) == 2
    monkeypatch.setattr(build_real, "ARXIV_CACHE", tmp_path / "empty")
    assert main(["--offline"]) == 1


# --- The committed dataset -----------------------------------------------------------------

REAL = common.DATA / "real"


@pytest.mark.skipif(not (REAL / "manifest.json").is_file(), reason="dataset not built")
def test_committed_dataset_matches_paper_list_manifest_and_hashes() -> None:
    papers = {paper.id: paper for paper in load_papers(build_real.PAPERS)}
    manifest = json.loads((REAL / "manifest.json").read_text(encoding="utf-8"))
    records = {record["id"]: record for record in manifest["papers"]}
    assert set(records) == set(papers)
    hashes = common.load_hashes()
    total = 0
    for arxiv_id, paper in papers.items():
        path = REAL / f"{arxiv_id.replace('/', '_')}.jsonl"
        items = common.read_items(path)
        record = records[arxiv_id]
        assert len(items) == record["entries"]
        assert 20 <= len(items) <= 90, arxiv_id
        assert (record["split"], record["category"], record["version"]) == (
            paper.split,
            paper.category,
            paper.version,
        )
        for item in items:
            assert item.id == f"real:{arxiv_id}:{item.meta['key']}"
            assert (item.dataset, item.label, item.kind) == ("real", "real", "bibtex")
            assert item.split == paper.split
            assert item.origin == arxiv_id
            assert item.bibtex is not None
            assert re.search(r"^\s*(abstract|keywords|file)\s*=", item.bibtex, re.M) is None
        assert hashes[f"real/{path.name}"] == common.sha256_file(path)
        total += len(items)
    assert manifest["totals"]["entries"] == total
    assert hashes["real/manifest.json"] == common.sha256_file(REAL / "manifest.json")
