"""Build the ``real`` dataset: the cited BibTeX entries of arXiv papers' LaTeX sources.

The papers are listed in ``bench/papers.toml``, each with a pinned version. Their source
archives (from export.arxiv.org) and metadata records (from arXiv's OAI-PMH service) are
downloaded once into ``bench/.cache/arxiv/`` and read from there afterwards, so a rebuild sends
no request.

The keys a paper cites come from its ``.bbl`` when it has one (the bibliography the compiled
paper prints), else from its ``.aux``, else from the citation commands in its ``.tex`` files,
and are ordered by first citation. Each cited key found in one of the paper's ``.bib`` files
becomes a ``real`` item holding that entry as the authors wrote it, minus its abstract, keywords
and fields that point to local files, and preceded by the ``@string`` definitions it uses.
Items go to ``bench/data/real/<id>.jsonl``; ``bench/data/real/manifest.json`` records per paper
what was kept and which cited keys have no entry. Source files themselves are never copied there.

Usage::

    python -m bench.build_real [--only ID] [--offline]
"""

from __future__ import annotations

import argparse
import gzip
import io
import itertools
import json
import logging
import posixpath
import re
import sys
import tarfile
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Any, get_args

import httpx

from bench.common import (
    BENCH,
    CACHE,
    DATA,
    Item,
    Split,
    load_hashes,
    save_hashes,
    sha256_file,
    write_items,
)
from citevet.extract.bib import MAX_FILE_BYTES as MAX_BIB_BYTES
from citevet.extract.bib import parse_bib
from citevet.extract.latex import matching_brace
from citevet.models import Reference
from citevet.net.retry import parse_retry_after
from citevet.text import collapse_ws

logger = logging.getLogger(__name__)

PAPERS = BENCH / "papers.toml"
ARXIV_CACHE = CACHE / "arxiv"
REAL_DIR = "real"
"""Where the dataset goes, relative to ``bench/data``."""
MANIFEST = "manifest.json"

OAI_URL = "https://oaipmh.arxiv.org/oai"
"""arXiv's OAI-PMH service; ``export.arxiv.org/oai2`` redirects here."""
EPRINT_URL = "https://export.arxiv.org/src/{id}"
"""Source archives. The older ``/e-print/<id>`` address answers with a permanent redirect here."""
USER_AGENT = "citevet-bench"

SPACING = 20.0
"""Seconds between any two requests to arXiv. It asks for at least 15 and throttles clients
that keep up that pace for long."""
RETRY_WAIT = 60.0
"""First wait after a 429 or 503 answer; it doubles on each further attempt."""
MAX_RETRY_WAIT = 600.0
"""Longer waits are not sat out: the run stops instead."""
MAX_ATTEMPTS = 4
COOLDOWN = 900.0
"""After arXiv kept refusing requests, no request is sent for this long, by any run."""
MAX_DOWNLOAD_BYTES = 100 * 1024 * 1024

MAX_MEMBERS = 20_000
"""Archives with more members than this are refused."""
MAX_ARCHIVE_BYTES = 4 * 1024**3
"""Archives whose members add up to more than this are refused."""
MAX_FILE_BYTES = 100 * 1024 * 1024
"""Larger LaTeX or BibTeX files are not extracted. ACL papers ship the 30 MB ACL Anthology."""
MAX_TEXT_BYTES = 400 * 1024 * 1024
"""Archives whose LaTeX and BibTeX files add up to more than this are refused."""

_REDIRECTS = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 3
_RETRY_STATUSES = frozenset({429, 503})
_SOURCE_SUFFIXES = frozenset({".tex", ".ltx", ".bib", ".bbl", ".aux"})
_GZIP_MAGIC = b"\x1f\x8b"

_SPLITS: dict[str, Split] = {"dev": "dev", "test": "test"}
_ARXIV_ID_RE = re.compile(r"\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7}")
_VERSION_RE = re.compile(r"v\d+$")


# --- The paper list ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Paper:
    """A paper whose cited entries become ``real`` items."""

    id: str
    """arXiv identifier, without version."""
    version: int
    """The version whose source is used, so that a fresh download gives the same files."""
    title: str
    category: str
    """Primary arXiv category."""
    split: Split


def load_papers(path: Path) -> list[Paper]:
    """The ``[[paper]]`` tables of a TOML file. Raises :class:`ValueError` on a malformed list."""
    with path.open("rb") as handle:
        tables = tomllib.load(handle).get("paper", [])
    if not isinstance(tables, list):
        raise ValueError(f"{path.name}: 'paper' must be an array of tables")
    papers = [_paper(table, index) for index, table in enumerate(tables, start=1)]
    ids = [paper.id for paper in papers]
    repeated = sorted({arxiv_id for arxiv_id in ids if ids.count(arxiv_id) > 1})
    if repeated:
        raise ValueError(f"{path.name} lists {', '.join(repeated)} more than once")
    return papers


def _paper(table: object, index: int) -> Paper:
    if not isinstance(table, dict):
        raise ValueError(f"paper #{index} is not a table")
    arxiv_id = table.get("id")
    if not isinstance(arxiv_id, str) or not _ARXIV_ID_RE.fullmatch(arxiv_id):
        raise ValueError(f"paper #{index}: 'id' must be an arXiv identifier without a version")
    version = table.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError(f"{arxiv_id}: 'version' must be a positive integer")
    title = table.get("title")
    category = table.get("category")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"{arxiv_id}: 'title' is missing")
    if not isinstance(category, str) or not category.strip():
        raise ValueError(f"{arxiv_id}: 'category' is missing")
    split = _SPLITS.get(str(table.get("split")))
    if split is None:
        raise ValueError(f"{arxiv_id}: 'split' must be one of {', '.join(_SPLITS)}")
    return Paper(id=arxiv_id, version=version, title=title, category=category, split=split)


def file_stem(arxiv_id: str) -> str:
    """The id as a file name; old-style ids (``hep-th/9901001``) lose their slash."""
    return arxiv_id.replace("/", "_")


# --- Talking to arXiv ----------------------------------------------------------------------


class ArxivError(Exception):
    """arXiv could not be reached or refused a request, or a download is not cached offline."""


class RateLimited(ArxivError):
    """arXiv kept answering 429 or 503; nothing more should be sent for a while."""


class ArxivClient:
    """GET requests to export.arxiv.org, at least :data:`SPACING` seconds apart, and a cache.

    A 429 or 503 answer is retried after waiting at least :data:`RETRY_WAIT` seconds, a few
    times, before :class:`RateLimited` is raised. The earliest time the next request may go
    out is kept in the cache directory, so runs started one after another share the spacing
    and the waits, and none sends anything during the :data:`COOLDOWN` after one gave up.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        offline: bool = False,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = cache_dir
        self.offline = offline
        self.requests = 0
        """Requests sent so far, retries and redirects included."""
        self._clock = clock
        self._sleep = sleep
        self._not_before = 0.0
        self._http = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(120.0, connect=15.0),
            follow_redirects=False,
            transport=transport,
        )

    def __enter__(self) -> ArxivClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def eprint(self, arxiv_id: str, version: int) -> bytes:
        """The source download of one version of a paper; sent at most once, then cached."""
        path = self.cache_dir / "eprint" / f"{file_stem(arxiv_id)}v{version}"
        if path.is_file():
            return path.read_bytes()
        if self.offline:
            raise ArxivError(f"the source of {arxiv_id}v{version} is not in the cache")
        data = self.fetch(EPRINT_URL.format(id=f"{arxiv_id}v{version}"))
        write_atomic(path, data)
        return data

    def record(self, arxiv_id: str) -> bytes:
        """The paper's metadata record from arXiv's OAI-PMH interface (``arXiv`` format).

        Unlike the search API's Atom feed, this record names the paper's licence.
        """
        path = self.cache_dir / "meta" / f"{file_stem(arxiv_id)}.xml"
        if path.is_file():
            return path.read_bytes()
        if self.offline:
            raise ArxivError(f"the metadata record of {arxiv_id} is not in the cache")
        params = {
            "verb": "GetRecord",
            "identifier": f"oai:arXiv.org:{arxiv_id}",
            "metadataPrefix": "arXiv",
        }
        data = self.fetch(OAI_URL, params)
        write_atomic(path, data)
        return data

    def fetch(self, url: str, params: Mapping[str, str] | None = None) -> bytes:
        """The body of a successful GET. Redirects are followed only within arxiv.org."""
        if self.offline:
            raise ArxivError(f"{url} is not cached, and downloads are turned off")
        for _ in range(_MAX_REDIRECTS + 1):
            status, body, location = self._get(url, params)
            if status == 200:
                return body
            target = str(httpx.URL(url).join(location)) if location else ""
            if status not in _REDIRECTS or not _is_arxiv_url(target):
                raise ArxivError(f"arXiv answered HTTP {status} for {url}")
            logger.info("arXiv redirects to %s", target)
            url, params = target, None
        raise ArxivError(f"too many redirects for {url}")

    def _get(self, url: str, params: Mapping[str, str] | None) -> tuple[int, bytes, str | None]:
        """One request, retried on 429, 503 and network errors: status, body, ``Location``."""
        status = 0
        asked = 0.0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._wait_for_turn()
            body = b""
            headers: dict[str, str] = {}
            try:
                status, body, headers = self._send(url, params)
            except httpx.TransportError as exc:
                status = 0
                logger.warning("no answer from arXiv: %s", exc)
            finally:
                self._hold(SPACING)
            if status and status not in _RETRY_STATUSES:
                return status, body, headers.get("location")
            asked = parse_retry_after(headers.get("retry-after")) or 0.0
            wait = max(RETRY_WAIT * 2 ** (attempt - 1), asked)
            if attempt == MAX_ATTEMPTS or wait > MAX_RETRY_WAIT:
                break
            what = f"HTTP {status}" if status else "no answer"
            logger.warning("arXiv gave %s; waiting %.0f s before trying again", what, wait)
            self._hold(wait)
        self._hold(max(COOLDOWN, asked))
        what = f"HTTP {status}" if status else "no answer"
        raise RateLimited(
            f"arXiv keeps refusing requests ({what}); stopped after {attempt} attempts. "
            f"No request will be sent for the next {max(COOLDOWN, asked) / 60:.0f} minutes."
        )

    def _send(
        self, url: str, params: Mapping[str, str] | None
    ) -> tuple[int, bytes, dict[str, str]]:
        self.requests += 1
        logger.info("GET %s", httpx.URL(url, params=params) if params else url)
        with self._http.stream("GET", url, params=params) as response:
            headers = {name.lower(): value for name, value in response.headers.items()}
            if response.status_code != 200:
                return response.status_code, b"", headers
            chunks: list[bytes] = []
            size = 0
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > MAX_DOWNLOAD_BYTES:
                    limit = MAX_DOWNLOAD_BYTES // (1024 * 1024)
                    raise ArxivError(f"{url} is larger than {limit} MB")
                chunks.append(chunk)
            return 200, b"".join(chunks), headers

    @property
    def _stamp(self) -> Path:
        """Holds the earliest time (seconds since the epoch) the next request may be sent."""
        return self.cache_dir / "next-request"

    def _wait_for_turn(self) -> None:
        not_before = max(self._not_before, self._read_stamp())
        delay = not_before - self._clock()
        if delay > MAX_RETRY_WAIT:
            resume = time.strftime("%H:%M", time.localtime(not_before))
            raise RateLimited(
                f"arXiv refused requests recently; nothing is sent before {resume} "
                f"(the time is kept in {self._stamp})"
            )
        if delay > 0:
            self._sleep(delay)

    def _hold(self, seconds: float) -> None:
        """Send nothing for ``seconds`` from now, in this run or any other."""
        self._not_before = max(self._not_before, self._read_stamp(), self._clock() + seconds)
        try:
            write_atomic(self._stamp, f"{self._not_before:.3f}\n".encode())
        except OSError:
            logger.debug("could not record when the next request may be sent", exc_info=True)

    def _read_stamp(self) -> float:
        try:
            return float(self._stamp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0.0


def _is_arxiv_url(url: str) -> bool:
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        return False
    host = parsed.host.lower()
    return parsed.scheme == "https" and (host == "arxiv.org" or host.endswith(".arxiv.org"))


def write_atomic(path: Path, data: bytes) -> None:
    """Write through a temporary file, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_bytes(data)
    partial.replace(path)


_OAI = "{http://www.openarchives.org/OAI/2.0/}"
_OAI_ARXIV = "{http://arxiv.org/OAI/arXiv/}"


@dataclass(frozen=True, slots=True)
class ArxivRecord:
    """What arXiv's metadata record says about a paper."""

    id: str
    title: str
    categories: tuple[str, ...]
    """Primary category first."""
    license: str | None
    """URL of the licence the authors chose, when the record names one."""


def parse_record(data: bytes) -> ArxivRecord:
    """Read an OAI-PMH ``GetRecord`` answer in arXiv's ``arXiv`` metadata format."""
    try:
        root = ET.fromstring(data)  # noqa: S314 - stdlib expat refuses entity expansion
    except ET.ParseError as exc:
        raise ArxivError(f"arXiv's metadata record is not XML ({exc})") from exc
    error = root.find(f"{_OAI}error")
    if error is not None:
        detail = collapse_ws(error.text or "")
        raise ArxivError(f"arXiv has no such record ({error.get('code')}: {detail})")
    meta = root.find(f".//{_OAI_ARXIV}arXiv")
    if meta is None:
        raise ArxivError("arXiv's metadata record has no arXiv section")

    def text(name: str) -> str:
        return collapse_ws(meta.findtext(f"{_OAI_ARXIV}{name}") or "")

    return ArxivRecord(
        id=text("id"),
        title=text("title"),
        categories=tuple(text("categories").split()),
        license=text("license") or None,
    )


# --- Unpacking a source download -----------------------------------------------------------


class UnusableSource(Exception):
    """The download is not a LaTeX source that can be read safely."""


def unpack_source(data: bytes, dest: Path) -> list[str]:
    """Extract the LaTeX, BibTeX, ``.bbl`` and ``.aux`` files of an arXiv source into ``dest``.

    arXiv sends a gzipped tar archive, or a single gzipped file when the source is one ``.tex``
    file. Archive members with absolute or ``..`` paths, links and special files are skipped,
    the size limits above apply, and extraction goes through tarfile's ``data`` filter.
    Returns the extracted files' paths relative to ``dest``, sorted.
    """
    if data.startswith(b"%PDF"):
        raise UnusableSource("arXiv has only a PDF of this paper, no LaTeX source")
    try:
        archive = tarfile.open(fileobj=io.BytesIO(data), mode="r:*")  # noqa: SIM115
    except (tarfile.TarError, EOFError, OSError, zlib.error):
        return _write_single_file(data, dest)
    with archive:
        _extract(archive, dest)
    return sorted(path.relative_to(dest).as_posix() for path in dest.rglob("*") if path.is_file())


def _extract(archive: tarfile.TarFile, dest: Path) -> None:
    selected: list[tarfile.TarInfo] = []
    declared = 0
    kept = 0
    try:
        for count, member in enumerate(archive, start=1):
            declared += member.size
            if count > MAX_MEMBERS or declared > MAX_ARCHIVE_BYTES:
                raise UnusableSource("the archive is too large to unpack")
            if not member.isreg():
                continue
            if PurePosixPath(member.name).suffix.lower() not in _SOURCE_SUFFIXES:
                continue
            if not _safe_member_name(member.name):
                logger.warning("skipping an archive member with an unsafe path: %r", member.name)
                continue
            if member.size > MAX_FILE_BYTES:
                logger.warning("skipping %s: larger than the limit for one file", member.name)
                continue
            kept += member.size
            if kept > MAX_TEXT_BYTES:
                raise UnusableSource("the archive's LaTeX files are too large to unpack")
            selected.append(member)
        archive.extractall(dest, members=selected, filter="data")
    except (tarfile.TarError, EOFError, OSError, zlib.error) as exc:
        raise UnusableSource(f"the archive is damaged ({exc})") from exc


def _safe_member_name(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and "\\" not in name


def _write_single_file(data: bytes, dest: Path) -> list[str]:
    payload = data
    if data.startswith(_GZIP_MAGIC):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                payload = stream.read(MAX_FILE_BYTES + 1)
        except (OSError, EOFError, zlib.error) as exc:
            raise UnusableSource(f"the download is damaged ({exc})") from exc
    if len(payload) > MAX_FILE_BYTES:
        raise UnusableSource("the single source file is too large")
    if payload.startswith((b"%PDF", b"%!PS")) or b"\x00" in payload[:4096]:
        raise UnusableSource("the download is neither a tar archive nor a LaTeX file")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "main.tex").write_bytes(payload)
    return ["main.tex"]


# --- Reading a LaTeX source ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LatexSource:
    """The text files of a paper's source, by path relative to its root (``/``-separated)."""

    tex: dict[str, str]
    bib: dict[str, str]
    bbl: dict[str, str]
    aux: dict[str, str]


def read_source(root: Path, paths: Iterable[str]) -> LatexSource:
    """Decode the files :func:`unpack_source` extracted, sorted by kind."""
    kinds: dict[str, dict[str, str]] = {"tex": {}, "bib": {}, "bbl": {}, "aux": {}}
    for relative in sorted(paths):
        suffix = PurePosixPath(relative).suffix.lower()
        kind = "tex" if suffix == ".ltx" else suffix.lstrip(".")
        if kind in kinds:
            kinds[kind][relative] = decode_text((root / relative).read_bytes())
    return LatexSource(tex=kinds["tex"], bib=kinds["bib"], bbl=kinds["bbl"], aux=kinds["aux"])


def decode_text(data: bytes) -> str:
    """UTF-8 (with or without a byte-order mark), else Latin-1; newlines become ``\\n``."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


# --- Finding the cited keys ----------------------------------------------------------------

_TEX_COMMENT_RE = re.compile(r"\\.|%[^\n]*", re.DOTALL)
_COMMENT_ENV_RE = re.compile(r"\\begin\s*\{comment\}.*?\\end\s*\{comment\}", re.DOTALL)
_IFFALSE_RE = re.compile(r"\\iffalse(?![A-Za-z@]).*?\\fi(?![A-Za-z@])", re.DOTALL)
_DOCUMENT_RE = re.compile(r"\\begin\s*\{document\}")
_DOCUMENTCLASS_RE = re.compile(r"\\document(?:class|style)(?![A-Za-z@])")
_INCLUDE_RE = re.compile(
    r"\\(?:input|include|subfile)\s*\{\s*(?P<name>[^{}]+?)\s*\}"
    r"|\\input\s+(?P<bare>[^\s{}\\%]+)"
    r"|\\(?:sub)?(?:import|inputfrom|includefrom)\*?\s*\{\s*(?P<dir>[^{}]*?)\s*\}"
    r"\s*\{\s*(?P<file>[^{}]+?)\s*\}"
)
_BIBLIOGRAPHY_RE = re.compile(
    r"\\(?:bibliography|nobibliography|addbibresource|addglobalbib|addsectionbib)"
    r"\s*(?:\[[^\]]*\])?\s*\{([^{}]*)\}"
)
_CITE_COMMAND_RE = re.compile(r"\\([A-Za-z]*[Cc]ite[A-Za-z]*)\*?")
# Commands with "cite" in their name that configure citations instead of making one.
_NOT_CITATIONS = frozenset(
    {
        "bibcite",
        "citecolor",
        "citedash",
        "citeform",
        "citeindexfalse",
        "citeindextrue",
        "citeindextype",
        "citeleft",
        "citemid",
        "citenamefont",
        "citepunct",
        "citeright",
        "citestyle",
        "citetext",
    }
)
_DEFINING_PREFIXES = ("declare", "def", "let", "new", "provide", "renew", "set")
_CLOSERS = {"[": "]", "<": ">", "(": ")"}
_KEY_RE = re.compile(r"[^\s,{}\\%#~\"]+")
_BBL_RE = re.compile(r"\\bibitem(?![A-Za-z@])|\\entry\s*(?=\{)|\\missing\s*(?=\{)")
_AUX_RE = re.compile(
    r"\\citation\s*\{(?P<keys>[^{}]*)\}"
    r"|\\abx@aux@cite\s*\{(?P<first>[^{}]*)\}(?:\s*\{(?P<second>[^{}]*)\})?"
    r"|\\@input\s*\{(?P<input>[^{}]*)\}"
)
_MAX_INCLUDE_DEPTH = 32
_REVTEX_NOTE_RE = re.compile(r"Note\d+")


@dataclass(frozen=True, slots=True)
class Citations:
    """The keys a paper cites and where they were found."""

    keys: list[str]
    """Cited keys in order of first citation; keys never cited in the text come last. REVTeX's
    footnotes, which it lists in the bibliography, are left out."""
    origin: str
    """``bbl``, ``aux`` or ``tex``."""
    bbl_order: list[str] | None
    """The keys in the order of the ``.bbl``, when the keys come from one."""
    bib_files: list[str]
    """``.bib`` files named by ``\\bibliography`` or ``\\addbibresource``, in that order."""


def strip_tex_comments(text: str) -> str:
    """``text`` without ``%`` comments, ``comment`` environments and ``\\iffalse`` blocks."""
    text = _TEX_COMMENT_RE.sub(_keep_escapes, text)
    text = _COMMENT_ENV_RE.sub("", text)
    return _IFFALSE_RE.sub("", text)


def _keep_escapes(match: re.Match[str]) -> str:
    """An escaped character such as ``\\%`` stays; a comment goes."""
    return match.group(0) if match.group(0).startswith("\\") else ""


def cite_keys(text: str) -> list[str]:
    """Keys of the citation commands in LaTeX text, in order, each once.

    Covers natbib (``\\citep``, ``\\citet``, ``\\citealp``...), biblatex (``\\parencite``,
    ``\\textcite``, ``\\autocite``, multi-cite ``\\cites``...), apacite and ``\\nocite``, with
    optional arguments in square brackets (and apacite's angle brackets) before the keys.
    ``\\nocite{*}`` names no key. Comments must already be removed.
    """
    keys: list[str] = []
    for match in _CITE_COMMAND_RE.finditer(text):
        name = match.group(1)
        if not _is_citation_command(name):
            continue
        keys.extend(_command_keys(text, match.end(), many=name.endswith("cites")))
    return _unique(keys)


def _is_citation_command(name: str) -> bool:
    lowered = name.lower()
    return lowered not in _NOT_CITATIONS and not lowered.startswith(_DEFINING_PREFIXES)


def _command_keys(text: str, position: int, *, many: bool) -> list[str]:
    """Keys in the arguments after a citation command; ``many`` for biblatex's multi-cites."""
    keys: list[str] = []
    while True:
        position = _skip_space(text, position)
        if position >= len(text):
            return keys
        char = text[position]
        # Optional arguments: [notes], apacite's <prefix>, and the (notes) of multi-cites.
        if char in "[<" or (char == "(" and many):
            close = _closing_delimiter(text, position, _CLOSERS[char])
            if close < 0:
                return keys
            position = close + 1
        elif char == "{":
            close = matching_brace(text, position)
            if close < 0:
                return keys
            keys.extend(split_keys(text[position + 1 : close]))
            position = close + 1
            if not many:
                return keys
        else:
            return keys


def split_keys(value: str) -> list[str]:
    """The keys of a comma-separated list, without blanks, ``*`` and anything not a key."""
    keys = (part.strip() for part in value.split(","))
    return [key for key in keys if key != "*" and _KEY_RE.fullmatch(key)]


def bbl_keys(text: str) -> list[str]:
    """Keys of a ``.bbl``: ``\\bibitem[label]{key}`` (BibTeX styles) or biblatex's
    ``\\entry{key}{type}`` and ``\\missing{key}``, in file order, each once."""
    text = strip_tex_comments(text)
    keys: list[str] = []
    for match in _BBL_RE.finditer(text):
        position = _skip_space(text, match.end())
        if match.group(0).startswith("\\bibitem") and text.startswith("[", position):
            close = _closing_delimiter(text, position, "]")
            if close < 0:
                continue
            position = _skip_space(text, close + 1)
        if not text.startswith("{", position):
            continue
        close = matching_brace(text, position)
        key = text[position + 1 : close].strip() if close > position else ""
        if _KEY_RE.fullmatch(key):
            keys.append(key)
    return _unique(keys)


def aux_keys(name: str, files: Mapping[str, str], seen: set[str] | None = None) -> list[str]:
    """Keys cited in an ``.aux`` file (BibTeX's ``\\citation``, biblatex's
    ``\\abx@aux@cite``), following ``\\@input`` to the ``.aux`` files of included parts."""
    seen = set() if seen is None else seen
    seen.add(name)
    keys: list[str] = []
    for match in _AUX_RE.finditer(files[name]):
        if match.group("keys") is not None:
            keys.extend(split_keys(match.group("keys")))
        elif match.group("first") is not None:
            keys.extend(split_keys(match.group("second") or match.group("first")))
        else:
            target = posixpath.normpath(
                posixpath.join(posixpath.dirname(name), match.group("input").strip())
            )
            if target in files and target not in seen:
                keys.extend(aux_keys(target, files, seen))
    return _unique(keys)


def find_citations(source: LatexSource) -> Citations:
    """The keys the paper cites, from its ``.bbl``, else its ``.aux``, else its ``.tex`` files."""
    cleaned = {path: strip_tex_comments(text) for path, text in source.tex.items()}
    mains = _main_documents(cleaned, source.bbl)
    reader = _Reader(cleaned, source.bbl)
    documents = [reader.read(main, main) for main in mains]
    in_text = cite_keys("\n".join(documents))
    others = "\n".join(text for path, text in sorted(cleaned.items()) if path not in reader.seen)
    order = _unique([*in_text, *cite_keys(others)])
    bib_files = _bibliography_files(documents, mains, source.bib)

    bbls = _companions(mains, source.bbl, ".bbl", reader.bbl_inputs)
    bbl_order = _unique(key for path in bbls for key in bbl_keys(source.bbl[path]))
    if bbl_order:
        keys = _by_first_citation(_without_notes(bbl_order, order), order)
        return Citations(keys, "bbl", bbl_order, bib_files)
    auxes = _companions(mains, source.aux, ".aux", [])
    from_aux = _unique(key for path in auxes for key in aux_keys(path, source.aux))
    if from_aux:
        return Citations(_without_notes(from_aux, order), "aux", None, bib_files)
    return Citations(in_text if mains else order, "tex", None, bib_files)


def _without_notes(keys: Sequence[str], cited: Sequence[str]) -> list[str]:
    """``keys`` without REVTeX's footnotes: it puts each ``\\footnote`` into the bibliography
    as ``Note1``, ``Note2``... (entries of type ``@footnote``), which no citation names."""
    in_text = set(cited)
    return [key for key in keys if key in in_text or not _REVTEX_NOTE_RE.fullmatch(key)]


def _main_documents(cleaned: Mapping[str, str], bbl: Mapping[str, str]) -> list[str]:
    """Files with ``\\documentclass``: first those with a ``.bbl`` of the same name, then those
    that also hold ``\\begin{document}`` (it may be in an included file)."""
    mains = [path for path, text in cleaned.items() if _DOCUMENTCLASS_RE.search(text)]

    def rank(path: str) -> tuple[bool, bool, str]:
        has_body = _DOCUMENT_RE.search(cleaned[path]) is not None
        return (_with_suffix(path, ".bbl") not in bbl, not has_body, path)

    return sorted(mains, key=rank)


def _with_suffix(path: str, suffix: str) -> str:
    return str(PurePosixPath(path).with_suffix(suffix))


@dataclass(slots=True)
class _Reader:
    """Reads a document with the files it includes put in place, as LaTeX would."""

    tex: Mapping[str, str]
    bbl: Mapping[str, str]
    seen: set[str] = field(default_factory=set)
    bbl_inputs: list[str] = field(default_factory=list)
    """``.bbl`` files the documents read with ``\\input``."""

    def read(self, path: str, main: str, depth: int = 0) -> str:
        self.seen.add(path)
        text = self.tex[path]
        pieces: list[str] = []
        position = 0
        for match in _INCLUDE_RE.finditer(text):
            pieces.append(text[position : match.start()])
            position = match.end()
            name = match.group("name") or match.group("bare")
            if name is None:
                name = posixpath.join(match.group("dir"), match.group("file"))
            target = _resolve(name, path, main, self.tex, ".tex")
            if target is not None and target not in self.seen and depth < _MAX_INCLUDE_DEPTH:
                pieces.append(self.read(target, main, depth + 1))
                continue
            bbl = _resolve(name, path, main, self.bbl, ".bbl")
            if bbl is not None and bbl not in self.bbl_inputs:
                self.bbl_inputs.append(bbl)
        pieces.append(text[position:])
        return "".join(pieces)


def _resolve(
    name: str, current: str, main: str, files: Mapping[str, str], suffix: str
) -> str | None:
    """The file ``name`` refers to, relative to the main document's folder or the current one."""
    name = name.strip().strip('"')
    for base in (posixpath.dirname(main), posixpath.dirname(current)):
        for candidate in (name, name + suffix):
            path = posixpath.normpath(posixpath.join(base, candidate))
            if path in files:
                return path
    return None


def _companions(
    mains: Sequence[str], files: Mapping[str, str], suffix: str, named: Sequence[str]
) -> list[str]:
    """The ``.bbl`` or ``.aux`` files of the main documents, or all of them if none matches.

    arXiv does not run BibTeX: a paper's bibliography is the ``.bbl`` named after its main
    file (or one it inputs). Other copies are usually left over from earlier drafts.
    """
    chosen = [path for path in (_with_suffix(main, suffix) for main in mains) if path in files]
    chosen.extend(path for path in named if path not in chosen)
    if chosen:
        return chosen
    if files:
        logger.warning("no %s file matches a main document; reading all of them", suffix)
    return sorted(files)


def _bibliography_files(
    documents: Sequence[str], mains: Sequence[str], bib: Mapping[str, str]
) -> list[str]:
    names: list[str] = []
    for document, main in zip(documents, mains, strict=True):
        for match in _BIBLIOGRAPHY_RE.finditer(document):
            for name in match.group(1).split(","):
                path = _resolve(name, main, main, bib, ".bib") if name.strip() else None
                if path is not None:
                    names.append(path)
    return _unique(names)


def _by_first_citation(keys: Sequence[str], order: Sequence[str]) -> list[str]:
    """``keys`` sorted by where the text first cites them (exactly, else ignoring case);
    keys the text never cites keep their relative order at the end."""
    exact: dict[str, int] = {}
    folded: dict[str, int] = {}
    for index, key in enumerate(order):
        exact.setdefault(key, index)
        folded.setdefault(key.casefold(), index)

    def rank(item: tuple[int, str]) -> tuple[int, int]:
        index, key = item
        position = exact.get(key, folded.get(key.casefold()))
        return (len(order) + index, 0) if position is None else (position, index)

    return [key for _, key in sorted(enumerate(keys), key=rank)]


def _skip_space(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _closing_delimiter(text: str, start: int, closer: str) -> int:
    """Index of the first ``closer`` after ``start`` outside braces, as LaTeX reads an
    optional argument; -1 when there is none."""
    depth = 0
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return -1
        elif char == closer and depth == 0:
            return index
        index += 1
    return -1


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


# --- Reading the entries -------------------------------------------------------------------

# Fields that summarise or file the work rather than identify it, or that only make sense on
# the authors' own computer.
_DROPPED_FIELDS = frozenset(
    {
        "abstract",
        "annotation",
        "annote",
        "file",
        "keyword",
        "keywords",
        "local-url",
        "localfile",
        "mendeley-groups",
        "mendeley-tags",
        "owner",
        "pdf",
        "timestamp",
    }
)
_DROPPED_FIELD_RE = re.compile(r"bdsk-file-\d+")
_BLOCK_START_RE = re.compile(r"^[ \t]*@", re.MULTILINE)
_BLOCK_HEAD_RE = re.compile(r"[ \t]*@\s*(\w+)\s*[{(]\s*([^\s,{}()=\"#%']*)")
_ENTRY_OPEN_RE = re.compile(r"\s*@\s*[A-Za-z][\w-]*\s*[{(]")
_STRING_OPEN_RE = re.compile(r"@\s*string\s*([{(])", re.IGNORECASE)
_FIELD_NAME_RE = re.compile(r"([^\s\"#%'(),={}]+)\s*=")
_WORD_RE = re.compile(r"[^\s\"#%'(),={}]+")
_GAP_RE = re.compile(r"(?:\s|,|%[^\n]*)*")
_COMMA_RE = re.compile(r"[ \t]*,[ \t]*")


@dataclass(frozen=True, slots=True)
class _Field:
    """One ``name = value`` assignment in an entry's source text."""

    name: str
    """Lower-case."""
    start: int
    end: int
    words: tuple[str, ...]
    """Bare words in the value: ``@string`` names and numbers."""


@dataclass(frozen=True, slots=True)
class _StringDefinition:
    name: str
    """Lower-case."""
    raw: str
    uses: frozenset[str]
    """Lower-case names of the other ``@string`` definitions its value refers to."""
    position: int


@dataclass(frozen=True, slots=True)
class BibEntry:
    """A ``.bib`` entry ready to become an item."""

    key: str
    text: str
    """The entry as written, without dropped fields, after the ``@string`` definitions it uses."""
    file: str
    line: int | None
    crossref: str | None


class BibLibrary:
    """The entries of a paper's ``.bib`` files, by key.

    When several files define a key, the first one wins, as with BibTeX: the files named by
    ``\\bibliography`` in their order, then the others by path.
    """

    def __init__(
        self,
        bib: Mapping[str, str],
        named: Sequence[str] = (),
        *,
        wanted: Iterable[str] = (),
    ) -> None:
        self._exact: dict[str, tuple[Reference, str]] = {}
        self._folded: dict[str, tuple[Reference, str]] = {}
        self._strings: dict[str, dict[str, _StringDefinition]] = {}
        folded_wanted = {key.casefold() for key in wanted}
        ordered = [*(path for path in named if path in bib), *sorted(set(bib) - set(named))]
        self._order = {path: rank for rank, path in enumerate(ordered)}
        for path in ordered:
            text = bib[path]
            if len(text) > MAX_BIB_BYTES:
                # Shared files such as the ACL Anthology's are larger than citevet reads at once;
                # only the entries the paper cites matter here.
                text = reduce_bib(text, folded_wanted)
            self._strings[path] = string_definitions(text)
            for reference in parse_bib(text, file=path).references:
                if reference.key and reference.entry_type != "footnote":
                    self._exact.setdefault(reference.key, (reference, path))
                    self._folded.setdefault(reference.key.casefold(), (reference, path))

    def get(self, key: str) -> BibEntry | None:
        """The entry for a cited key: same key, else the same ignoring case."""
        found = self._exact.get(key) or self._folded.get(key.casefold())
        if found is None:
            return None
        reference, path = found
        text, words = without_fields(reference.raw, _is_dropped)
        files = [(self._order[path], self._strings[path])]
        files.extend((rank, self._strings[other]) for other, rank in self._order.items())
        strings = needed_strings(words, files)
        crossref = reference.fields.get("crossref")
        return BibEntry(
            key=reference.key or key,
            text="\n".join([*(definition.raw for definition in strings), text]),
            file=path,
            line=reference.location.line if reference.location else None,
            crossref=crossref.strip() if crossref else None,
        )


def reduce_bib(text: str, wanted: set[str]) -> str:
    """A ``.bib`` file with only the entries whose case-folded key is in ``wanted``, and its
    ``@string`` and ``@preamble`` blocks. Everything else becomes blank lines, so line numbers
    stay those of the original file."""
    starts = [match.start() for match in _BLOCK_START_RE.finditer(text)]
    bounds = [0, *(start for start in starts if start), len(text)]
    pieces: list[str] = []
    for begin, end in itertools.pairwise(bounds):
        chunk = text[begin:end]
        head = _BLOCK_HEAD_RE.match(chunk)
        keep = head is not None and (
            head.group(1).lower() in {"string", "preamble"} or head.group(2).casefold() in wanted
        )
        pieces.append(chunk if keep else "\n" * chunk.count("\n"))
    return "".join(pieces)


def _is_dropped(name: str) -> bool:
    return name in _DROPPED_FIELDS or _DROPPED_FIELD_RE.fullmatch(name) is not None


def entry_fields(raw: str) -> list[_Field]:
    """The field assignments of one entry's source text, in order.

    Scanning stops at the first thing that is not an assignment, so text after a broken
    field is never cut.
    """
    opening = _ENTRY_OPEN_RE.match(raw)
    comma = raw.find(",", opening.end()) if opening else -1
    if comma < 0:
        return []
    fields: list[_Field] = []
    position = comma + 1
    while True:
        gap = _GAP_RE.match(raw, position)
        position = gap.end() if gap else position
        assignment = _FIELD_NAME_RE.match(raw, position)
        if assignment is None:
            return fields
        value = _scan_value(raw, assignment.end())
        if value is None:
            return fields
        end, words = value
        fields.append(_Field(assignment.group(1).lower(), assignment.start(), end, words))
        position = end


def _scan_value(text: str, position: int) -> tuple[int, tuple[str, ...]] | None:
    """End of the value starting at ``position`` (``#`` concatenations included) and its bare
    words; ``None`` when a brace or quote is never closed."""
    words: list[str] = []
    while True:
        position = _skip_space(text, position)
        if position >= len(text):
            return None
        char = text[position]
        if char == "{":
            close = matching_brace(text, position)
        elif char == '"':
            close = _closing_quote(text, position)
        else:
            word = _WORD_RE.match(text, position)
            if word is None:
                return None
            words.append(word.group(0))
            close = word.end() - 1
        if close < 0:
            return None
        end = close + 1
        after = _skip_space(text, end)
        if after < len(text) and text[after] == "#":
            position = after + 1
            continue
        return end, tuple(words)


def _closing_quote(text: str, start: int) -> int:
    """Index of the ``"`` closing the one at ``start``; quotes inside braces do not count."""
    depth = 0
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        elif char == '"' and depth == 0:
            return index
        index += 1
    return -1


def without_fields(raw: str, drop: Callable[[str], bool]) -> tuple[str, list[str]]:
    """The entry's source text without the fields ``drop`` selects, and the bare words of the
    fields it keeps.

    An assignment goes with its comma, and with its lines when it has them to itself; every
    other character stays as written.
    """
    fields = entry_fields(raw)
    words = [word for item in fields if not drop(item.name) for word in item.words]
    kept: list[str] = []
    position = 0
    for item in fields:
        if drop(item.name):
            start, end = _cut_span(raw, item.start, item.end)
            kept.append(raw[position : max(start, position)])
            position = max(end, position)
    kept.append(raw[position:])
    return "".join(kept), words


def _cut_span(raw: str, start: int, end: int) -> tuple[int, int]:
    comma = _COMMA_RE.match(raw, end)
    if comma is not None:
        end = comma.end()
    line_start = raw.rfind("\n", 0, start) + 1
    line_end = raw.find("\n", end)
    line_end = len(raw) if line_end < 0 else line_end
    if not raw[line_start:start].strip() and not raw[end:line_end].strip():
        return line_start, min(line_end + 1, len(raw))
    return start, end


def string_definitions(text: str) -> dict[str, _StringDefinition]:
    """The ``@string`` definitions of a ``.bib`` file by lower-case name; a later one wins.

    Definitions on a line that starts with ``%`` are skipped, as citevet skips such entries.
    """
    definitions: dict[str, _StringDefinition] = {}
    for match in _STRING_OPEN_RE.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        if text[line_start : match.start()].lstrip().startswith("%"):
            continue
        opening = match.end() - 1
        if match.group(1) == "{":
            close = matching_brace(text, opening)
        else:
            close = _closing_delimiter(text, opening, ")")
        if close < 0:
            continue
        assignment = _FIELD_NAME_RE.match(text, _skip_space(text, opening + 1))
        value = _scan_value(text, assignment.end()) if assignment else None
        if assignment is None or value is None:
            continue
        name = assignment.group(1).lower()
        uses = frozenset(word.lower() for word in value[1] if not word.isdigit())
        raw = text[match.start() : close + 1]
        definitions[name] = _StringDefinition(name, raw, uses - {name}, match.start())
    return definitions


def needed_strings(
    words: Iterable[str], files: Sequence[tuple[int, Mapping[str, _StringDefinition]]]
) -> list[_StringDefinition]:
    """The definitions the words refer to, with those they refer to in turn.

    ``files`` holds each file's definitions with the file's place in the order BibTeX reads
    them, and is searched in its own order (the entry's file first: ``@string`` names are
    shared by all the files of a bibliography). The result follows BibTeX's reading order, so
    a definition comes after those it uses.
    """
    needed: dict[str, tuple[int, _StringDefinition]] = {}
    pending = [word.lower() for word in words if not word.isdigit()]
    while pending:
        name = pending.pop()
        if name in needed:
            continue
        for rank, definitions in files:
            if name in definitions:
                needed[name] = (rank, definitions[name])
                pending.extend(definitions[name].uses)
                break
    ordered = sorted(needed.values(), key=lambda found: (found[0], found[1].position))
    return [definition for _, definition in ordered]


# --- Building the dataset ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PaperBuild:
    """One paper's items and its record in the manifest."""

    items: list[Item]
    record: dict[str, Any]


def assemble(paper: Paper, source: LatexSource, *, license: str | None) -> PaperBuild:
    """The items of one paper: each cited key that has an entry, in order of first citation."""
    citations = find_citations(source)
    library = BibLibrary(source.bib, citations.bib_files, wanted=citations.keys)
    items: list[Item] = []
    missing: list[str] = []
    seen: set[str] = set()
    for order, key in enumerate(citations.keys, start=1):
        entry = library.get(key)
        if entry is None:
            missing.append(key)
            continue
        if entry.key in seen:
            continue
        seen.add(entry.key)
        meta: dict[str, Any] = {"key": entry.key, "bib_file": entry.file, "line": entry.line}
        meta["cite_order"] = order
        if entry.crossref:
            meta["crossref"] = entry.crossref
        items.append(
            Item(
                id=f"real:{paper.id}:{entry.key}",
                dataset="real",
                split=paper.split,
                label="real",
                kind="bibtex",
                bibtex=entry.text,
                origin=paper.id,
                meta=meta,
            )
        )
    record: dict[str, Any] = {
        "id": paper.id,
        "version": paper.version,
        "title": paper.title,
        "category": paper.category,
        "split": paper.split,
        "license": license,
        "cited_from": citations.origin,
        "cited": len(citations.keys),
        "entries": len(items),
        "missing": missing,
        "bib_files": len(source.bib),
        "bbl_order": citations.bbl_order,
    }
    return PaperBuild(items=items, record=record)


def build_paper(paper: Paper, client: ArxivClient) -> PaperBuild:
    """Download (or read from the cache) one paper's metadata and source, and assemble it."""
    record = parse_record(client.record(paper.id))
    _check_record(paper, record)
    data = client.eprint(paper.id, paper.version)
    with tempfile.TemporaryDirectory(prefix="citevet-arxiv-") as tmp:
        root = Path(tmp)
        source = read_source(root, unpack_source(data, root))
    if not source.bib:
        raise UnusableSource("the source has no .bib file")
    return assemble(paper, source, license=record.license)


def _check_record(paper: Paper, record: ArxivRecord) -> None:
    if record.id and record.id != paper.id:
        raise ArxivError(f"asked arXiv for {paper.id} and got the record of {record.id}")
    if collapse_ws(paper.title).casefold() != record.title.casefold():
        logger.warning("%s: the listed title differs from arXiv's: %r", paper.id, record.title)
    if record.categories and record.categories[0] != paper.category:
        logger.warning(
            "%s: listed as %s, but arXiv's primary category is %s",
            paper.id,
            paper.category,
            record.categories[0],
        )


def build(papers: Sequence[Paper], client: ArxivClient, *, data_dir: Path, prune: bool) -> bool:
    """Build the papers' item files and update the manifest and the dataset hashes.

    ``prune`` removes the files and manifest records of papers no longer listed; give it only
    with the complete list. Returns whether every paper was built. A paper that fails keeps
    its previous files; when arXiv keeps refusing requests, the remaining papers are skipped.
    """
    out_dir = data_dir / REAL_DIR
    manifest_path = out_dir / MANIFEST
    records = _read_manifest(manifest_path)
    written: list[Path] = []
    removed: list[Path] = []
    complete = True
    for paper in papers:
        try:
            built = build_paper(paper, client)
        except RateLimited as exc:
            logger.error("%s", exc)
            complete = False
            break
        except (ArxivError, UnusableSource) as exc:
            logger.error("%s: %s", paper.id, exc)
            complete = False
            continue
        path = out_dir / f"{file_stem(paper.id)}.jsonl"
        write_items(path, built.items)
        records[paper.id] = built.record
        written.append(path)
        _log_paper(built.record)
    if prune:
        listed = {paper.id for paper in papers}
        records = {key: value for key, value in records.items() if key in listed}
        stems = {file_stem(paper.id) for paper in papers}
        for path in sorted(out_dir.glob("*.jsonl")):
            if path.stem not in stems:
                path.unlink()
                removed.append(path)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(_manifest(records), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _update_hashes([*written, manifest_path], removed, data_dir)
    return complete


def _log_paper(record: Mapping[str, Any]) -> None:
    logger.info(
        "%s (%s, %s): %d cited (from .%s), %d kept, %d without an entry",
        record["id"],
        record["category"],
        record["split"],
        record["cited"],
        record["cited_from"],
        record["entries"],
        len(record["missing"]),
    )


def _read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    papers = json.loads(path.read_text(encoding="utf-8")).get("papers", [])
    return {record["id"]: record for record in papers}


def _manifest(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    papers = [records[key] for key in sorted(records)]
    per_split = {
        split: sum(record["entries"] for record in papers if record["split"] == split)
        for split in get_args(Split)
    }
    return {
        "dataset": "real",
        "source": "LaTeX sources of arXiv papers, downloaded from export.arxiv.org",
        "papers": papers,
        "totals": {
            "papers": len(papers),
            "entries": sum(record["entries"] for record in papers),
            **{f"{split}_entries": count for split, count in per_split.items()},
            "missing": sum(len(record["missing"]) for record in papers),
        },
    }


def _update_hashes(written: Iterable[Path], removed: Iterable[Path], data_dir: Path) -> None:
    hashes = load_hashes()
    for path in removed:
        hashes.pop(path.relative_to(data_dir).as_posix(), None)
    for path in written:
        hashes[path.relative_to(data_dir).as_posix()] = sha256_file(path)
    save_hashes(hashes)


def select_papers(papers: Sequence[Paper], wanted: Sequence[str] | None) -> list[Paper]:
    """The listed papers named in ``wanted`` (with or without a version), or all of them."""
    if not wanted:
        return list(papers)
    by_id = {paper.id: paper for paper in papers}
    chosen: list[Paper] = []
    for name in wanted:
        arxiv_id = _VERSION_RE.sub("", name.strip())
        if arxiv_id not in by_id:
            raise ValueError(f"{name} is not listed in {PAPERS.name}")
        if by_id[arxiv_id] not in chosen:
            chosen.append(by_id[arxiv_id])
    return chosen


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the exit status."""
    parser = argparse.ArgumentParser(
        prog="python -m bench.build_real",
        description="Build the real-reference dataset from the LaTeX sources of arXiv papers.",
    )
    parser.add_argument(
        "--only", action="append", metavar="ID", help="build only this paper (may be repeated)"
    )
    parser.add_argument(
        "--offline", action="store_true", help="use cached downloads only; never contact arXiv"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        papers = select_papers(load_papers(PAPERS), args.only)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
        logger.error("%s", exc)
        return 2
    with ArxivClient(ARXIV_CACHE, offline=args.offline) as client:
        complete = build(papers, client, data_dir=DATA, prune=not args.only)
        logger.info("requests sent to arXiv: %d", client.requests)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
