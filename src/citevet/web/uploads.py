"""Reading what people submit: a file or pasted text, held in memory and never written to disk.

A submission is a ``multipart/form-data`` body with a ``file`` part or a ``text`` field, and an
optional ``llm`` field asking for language-model help. The body is parsed as it arrives and
each part is capped as it grows: a .bib, text or Markdown file and pasted text may hold
``max_text_bytes``, a PDF ``max_pdf_bytes``, and the whole body only a little more than the
larger of the two, so an oversized upload is refused without being read to the end. A file of
a kind that cannot be checked is refused as soon as its part's headers arrive, and a PDF whose
first kilobyte has no ``%PDF-`` header as soon as that kilobyte has. Nothing is spooled to a
temporary file, unlike the usual form parsers, which move large parts to disk, and the bytes
are kept in the buffer they arrived in rather than copied once more.

What the input is follows the file's suffix (``.bib``, ``.pdf``, ``.txt``, ``.md``, ``.text``);
a text file or pasted text that holds BibTeX entries is read as BibTeX.
"""

from __future__ import annotations

import codecs
import itertools
import re
from collections.abc import AsyncIterable
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import TYPE_CHECKING, Literal

from python_multipart.exceptions import FormParserError
from python_multipart.multipart import MultipartParser, parse_options_header

from citevet.report.labels import printable
from citevet.text import collapse_ws
from citevet.web.settings import WebSettings

if TYPE_CHECKING:
    from python_multipart.multipart import MultipartCallbacks

__all__ = [
    "PASTED_NAME",
    "InputKind",
    "Submission",
    "UploadError",
    "bibtex_blocks",
    "decode_text",
    "looks_like_bibtex",
    "read_submission",
    "safe_file_name",
    "too_many_entries",
]

InputKind = Literal["bib", "text", "pdf"]
Payload = bytes | bytearray
"""The bytes of a submission: the buffer they were received in."""

PASTED_NAME = "pasted text"
"""How a pasted list is named in its report."""

_SUFFIX_KINDS: dict[str, InputKind] = {
    ".bib": "bib",
    ".pdf": "pdf",
    ".txt": "text",
    ".md": "text",
    ".text": "text",
}
_ACCEPTED = ".bib, .pdf, .txt and .md"
_FORM_OVERHEAD = 64 * 1024
"""Room in the body for part headers, the boundaries and the small fields."""
_SMALL_FIELD_BYTES = 1024
_MAX_PARTS = 8
_NAME_LIMIT = 100
_PDF_HEADER_BYTES = 1024
_SNIFF_BYTES = 8192
_TRUE = frozenset({"1", "on", "true", "yes"})
_FIELDS = frozenset({"file", "text", "llm"})
_BIBTEX_ENTRY_RE = re.compile(r"^[ \t]*@[ \t]*[A-Za-z]+[ \t]*[{(]", re.MULTILINE)
_BIBTEX_ENTRY_BYTES_RE = re.compile(rb"^[ \t]*@[ \t]*[A-Za-z]+[ \t]*[{(]", re.MULTILINE)
# Where the BibTeX reader (bibtexparser's splitter) starts a block: "@", a type made of word
# characters, spaces or tabs, then "{" or "(", anywhere in the text, not only at the start of a
# line. The possessive quantifiers never step back, so counting takes time in proportion to the
# length of the text.
_BLOCK_START_RE = re.compile(r"@\w*+[ \t]*+[{(]")
_UNSAFE_NAME_RE = re.compile(r"[^\w .()+-]+")


class UploadError(Exception):
    """A submission that cannot be accepted: an HTTP status and a sentence for people."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True, slots=True)
class Submission:
    """One accepted input, ready to be queued."""

    kind: InputKind
    name: str
    """The file's name, made safe (only the name, harmless characters), or :data:`PASTED_NAME`."""
    data: Payload
    llm: bool = False
    """Whether the form asked for language-model help."""


async def read_submission(
    content_type: str | None,
    content_length: str | None,
    body: AsyncIterable[bytes],
    settings: WebSettings,
) -> Submission:
    """Read a submission from a request's headers and body.

    Raises :class:`UploadError` with status 415 when the body is not a multipart form, 413 when
    a part or the whole body is too large, and 400 when the form is malformed, empty, holds both
    a file and text, or the file is of a kind that cannot be checked.
    """
    largest = max(settings.max_pdf_bytes, settings.max_text_bytes)
    limit = largest + _FORM_OVERHEAD
    boundary = _boundary(content_type)
    declared = (content_length or "").strip()
    if declared.isdigit() and int(declared) > limit:
        raise UploadError(413, _too_large(largest))
    form = _FormReader(settings)
    callbacks: MultipartCallbacks = {
        "on_part_begin": form.on_part_begin,
        "on_header_field": form.on_header_field,
        "on_header_value": form.on_header_value,
        "on_header_end": form.on_header_end,
        "on_headers_finished": form.on_headers_finished,
        "on_part_data": form.on_part_data,
        "on_part_end": form.on_part_end,
        "on_end": form.on_end,
    }
    received = 0
    try:
        parser = MultipartParser(boundary, callbacks)
        async for chunk in body:
            received += len(chunk)
            if received > limit:
                raise UploadError(413, _too_large(largest))
            parser.write(chunk)
        parser.finalize()
    except FormParserError as exc:
        raise UploadError(400, "The upload could not be read as a form.") from exc
    if not form.ended:
        raise UploadError(400, "The upload ended early; please try again.")
    return _submission(form, settings)


def _boundary(content_type: str | None) -> bytes:
    media, options = parse_options_header(content_type or "")
    boundary = options.get(b"boundary")
    if media != b"multipart/form-data" or not boundary:
        raise UploadError(415, "Send the file or the text as a multipart/form-data form.")
    return boundary


@dataclass(slots=True)
class _Part:
    name: str
    filename: str | None
    limit: int
    kept: bool
    """False for fields the app does not use: their bytes are counted but not stored."""
    kind: InputKind | None = None
    """For the file, the kind its name says it is."""
    size: int = 0
    data: bytearray = field(default_factory=bytearray)
    sniffed: bool = False
    """Whether a PDF's header has been looked at."""


class _FormReader:
    """Collects the parts of a multipart body, enforcing the size of each as it arrives."""

    def __init__(self, settings: WebSettings) -> None:
        self._settings = settings
        self._field = bytearray()
        self._value = bytearray()
        self._headers: dict[bytes, bytes] = {}
        self._part: _Part | None = None
        self._count = 0
        self.parts: dict[str, _Part] = {}
        self.ended = False

    def on_part_begin(self) -> None:
        self._count += 1
        if self._count > _MAX_PARTS:
            raise UploadError(400, "The form has more fields than expected.")
        self._headers = {}
        self._part = None

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._field += data[start:end]

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._value += data[start:end]

    def on_header_end(self) -> None:
        self._headers[bytes(self._field).strip().lower()] = bytes(self._value).strip()
        self._field.clear()
        self._value.clear()

    def on_headers_finished(self) -> None:
        disposition, options = parse_options_header(self._headers.get(b"content-disposition", b""))
        if disposition != b"form-data" or b"name" not in options:
            raise UploadError(400, "The upload could not be read as a form.")
        name = options[b"name"].decode("utf-8", "replace")
        raw_filename = options.get(b"filename")
        filename = raw_filename.decode("utf-8", "replace") if raw_filename is not None else None
        kept = name in _FIELDS
        if kept and name in self.parts:
            raise UploadError(400, "Send one file or one text at a time.")
        kind = _kind_for(safe_file_name(filename)) if name == "file" and filename else None
        if name == "file" and filename and kind is None:
            raise UploadError(400, _unsupported(safe_file_name(filename)))
        part = _Part(name, filename, self._limit(name, kind), kept, kind)
        self._part = part
        if kept:
            self.parts[name] = part

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        part = self._part
        if part is None:
            return
        part.size += end - start
        if part.size > part.limit:
            if part.name == "file" and part.kind is None:
                # A file part without a name: the empty one a browser sends when no file was
                # chosen. Content in it cannot be told apart from any other kind of file.
                raise UploadError(400, _unsupported(safe_file_name(part.filename or "")))
            raise UploadError(413, self._part_too_large(part))
        if part.kept:
            part.data += memoryview(data)[start:end]
            if part.kind == "pdf" and not part.sniffed and part.size >= _PDF_HEADER_BYTES:
                part.sniffed = True
                if not _pdf_header(part.data):
                    name = safe_file_name(part.filename or "")
                    raise UploadError(400, f"{name} is not a PDF file.")

    def on_part_end(self) -> None:
        self._part = None

    def on_end(self) -> None:
        self.ended = True

    def _limit(self, name: str, kind: InputKind | None) -> int:
        settings = self._settings
        if name == "file":
            if kind is None:
                return 0
            return settings.max_pdf_bytes if kind == "pdf" else settings.max_text_bytes
        if name == "text":
            return settings.max_text_bytes
        return _SMALL_FIELD_BYTES

    def _part_too_large(self, part: _Part) -> str:
        if part.name == "text":
            return f"The pasted text is larger than {_megabytes(part.limit)}."
        if part.name == "file":
            name = safe_file_name(part.filename or "")
            return f"{name} is larger than {_megabytes(part.limit)}, the most this demo accepts."
        return "The form has a field that is too long."


def _submission(form: _FormReader, settings: WebSettings) -> Submission:
    llm = _text_value(form.parts.get("llm")).strip().lower() in _TRUE
    file = form.parts.get("file")
    text_part = form.parts.get("text")
    has_file = file is not None and bool(file.data or file.filename)
    # Pasted text is looked at as bytes, so that it is not copied while it is checked.
    pasted = text_part.data if text_part is not None else bytearray()
    has_text = bool(pasted) and not pasted.isspace()
    if has_file and has_text:
        raise UploadError(400, "Send either a file or pasted references, not both.")
    if file is not None and has_file:
        return _file_submission(file, settings, llm=llm)
    if not has_text:
        raise UploadError(400, "Choose a file or paste some references first.")
    kind: InputKind = "bib" if _BIBTEX_ENTRY_BYTES_RE.search(pasted) else "text"
    return Submission(kind=kind, name=PASTED_NAME, data=pasted, llm=llm)


def _file_submission(part: _Part, settings: WebSettings, *, llm: bool) -> Submission:
    name = safe_file_name(part.filename or "")
    kind = _kind_for(name)
    data = part.data
    if kind is None:
        raise UploadError(400, _unsupported(name))
    if not data:
        raise UploadError(400, f"{name} is empty.")
    if kind == "pdf":
        if len(data) > settings.max_pdf_bytes:
            raise UploadError(413, f"{name} is larger than {_megabytes(settings.max_pdf_bytes)}.")
        if not _pdf_header(data):
            raise UploadError(400, f"{name} is not a PDF file.")
        return Submission(kind="pdf", name=name, data=data, llm=llm)
    if len(data) > settings.max_text_bytes:
        raise UploadError(413, f"{name} is larger than {_megabytes(settings.max_text_bytes)}.")
    head = data[:_SNIFF_BYTES]
    if b"\0" in head and not head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        raise UploadError(400, f"{name} is not a text file.")
    if kind == "text" and looks_like_bibtex(head.decode("utf-8", "replace")):
        kind = "bib"
    return Submission(kind=kind, name=name, data=data, llm=llm)


def _text_value(part: _Part | None) -> str:
    return part.data.decode("utf-8", "replace") if part is not None else ""


def _kind_for(name: str) -> InputKind | None:
    return _SUFFIX_KINDS.get(PurePath(name).suffix.lower())


def _pdf_header(data: Payload) -> bool:
    """Whether ``data`` has the ``%PDF-`` header in its first kilobyte, as PDF readers accept."""
    return data.find(b"%PDF-", 0, _PDF_HEADER_BYTES) >= 0


def _unsupported(name: str) -> str:
    return f"Cannot check {name}: only {_ACCEPTED} files are supported."


def looks_like_bibtex(text: str) -> bool:
    """Whether ``text`` holds a BibTeX entry: a line starting with ``@type{`` or ``@type(``."""
    return _BIBTEX_ENTRY_RE.search(text) is not None


def bibtex_blocks(text: str, most: int) -> int:
    """How many BibTeX blocks (entries, ``@string``, ``@comment``...) ``text`` starts, counting
    no further than ``most + 1``.

    Every ``@type{`` and ``@type(`` counts, at the start of a line or not, since the BibTeX reader
    may start a block at any of them; an ``@`` followed by ``{`` inside a field value counts as
    well, so the count is never lower than what the reader finds.
    """
    return sum(1 for _ in itertools.islice(_BLOCK_START_RE.finditer(text), most + 1))


def too_many_entries(text: str, name: str, max_references: int) -> str | None:
    """Why the BibTeX in ``text`` is refused unread, or ``None`` when it holds at most twice
    ``max_references`` blocks (see :func:`bibtex_blocks`)."""
    most = 2 * max_references
    if bibtex_blocks(text, most) <= most:
        return None
    subject = "The pasted text" if name == PASTED_NAME else name
    return (
        f"{subject} holds more than {most} BibTeX entries. The online demo reads at most {most} "
        f"and checks the first {max_references}; split the file, or use the command-line tool, "
        "which has no such limit."
    )


def safe_file_name(filename: str) -> str:
    """The name part of an uploaded file's name, with only harmless characters, at most 100
    characters long and keeping its suffix; ``upload`` when nothing is left."""
    base = re.split(r"[\\/]", printable(filename))[-1]
    cleaned = collapse_ws(_UNSAFE_NAME_RE.sub("_", base)).strip(" .")
    if not cleaned:
        return "upload"
    if len(cleaned) > _NAME_LIMIT:
        suffix = PurePath(cleaned).suffix[:10]
        cleaned = cleaned[: _NAME_LIMIT - len(suffix)].rstrip(" .") + suffix
    return cleaned


def decode_text(data: Payload, name: str) -> tuple[str, list[str]]:
    """The text of an uploaded .bib or text file, and a warning when it had to be read as
    Latin-1.

    UTF-8 (with or without a byte-order mark) and UTF-16 with its byte-order mark are read as
    they are; anything else is read as Latin-1, which always succeeds.
    """
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            return data.decode("utf-16"), []
        except UnicodeDecodeError:
            pass
    try:
        return data.decode("utf-8-sig"), []
    except UnicodeDecodeError:
        warning = f"{name} is not valid UTF-8, so it was read as Latin-1; accents may be wrong."
        return data.decode("latin-1"), [warning]


def _megabytes(size: int) -> str:
    return f"{size / 1_000_000:g} MB"


def _too_large(largest: int) -> str:
    return f"The upload is larger than {_megabytes(largest)}, the most this demo accepts."
