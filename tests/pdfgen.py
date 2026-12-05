"""A tiny writer of valid PDF files for tests.

Text is set in the standard 14 fonts, which every PDF reader provides, so no font program is
embedded and a file is a few kilobytes. :class:`Document` flows headings and paragraphs into one
or two columns over as many pages as needed, with optional running headers, footers and page
numbers, and can draw the lines of a page in another order than they are read; :class:`Page`
and :class:`Span` place strings by hand; :func:`pdf_bytes` serialises pages, optionally
encrypted with the standard RC4 security handler (revision 2).

Line breaking assumes every character is 0.6 em wide, which is exact for Courier and more
than the average for Times and Helvetica, so wrapped lines of ordinary text stay inside their
column.
"""

from __future__ import annotations

import hashlib
import math
import random
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

LETTER = (612.0, 792.0)
CHAR_WIDTH_EM = 0.6

_PASSWORD_PADDING = bytes.fromhex(
    "28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A"
)
_PERMISSIONS = -4
_FILE_ID = b"pdfgen-test-file"


@dataclass(frozen=True, slots=True)
class Span:
    """A string drawn with its baseline starting at ``(x, y)``, in points from the bottom left."""

    x: float
    y: float
    text: str
    size: float = 10.0
    font: str = "Times-Roman"


@dataclass(slots=True)
class Page:
    """One page: positioned strings plus optional raw drawing operators."""

    spans: list[Span] = field(default_factory=list)
    drawing: str = ""
    """Content-stream operators drawn before the text, such as ``0.5 g 72 72 100 100 re f``."""
    width: float = LETTER[0]
    height: float = LETTER[1]


@dataclass(frozen=True, slots=True)
class _Block:
    lines: tuple[str, ...] | None
    text: str
    hanging: float
    space_before: float
    font: str | None
    page_break: bool = False


PageText = str | Callable[[int], str] | None
"""A running header or footer: a string in which ``{page}`` stands for the page number, or a
function of the page number (an empty string draws nothing on that page)."""


@dataclass(slots=True)
class Document:
    """Headings and paragraphs flowed into columns and pages.

    ``header`` and ``footer`` are drawn on every page (see :data:`PageText`). With
    ``interleave``, two-column pages are written row by row (left line, right line, next row),
    the order some word processors use, instead of column by column. With ``shuffle``, the lines
    of each page are written in an order shuffled with that seed, each still in its place.
    """

    columns: int = 1
    font: str = "Times-Roman"
    size: float = 10.0
    leading: float = 12.0
    margin: float = 72.0
    gutter: float = 24.0
    header: PageText = None
    footer: PageText = None
    interleave: bool = False
    shuffle: int | None = None
    title: Sequence[str] = ()
    """Lines centred across the full width at the top of the first page, above the columns."""
    page_size: tuple[float, float] = LETTER
    _blocks: list[_Block] = field(default_factory=list)

    def heading(self, text: str, *, space_before: float = 6.0) -> None:
        """A one-line heading in bold."""
        self._blocks.append(_Block((text,), text, 0.0, space_before, _bold(self.font)))

    def paragraph(
        self,
        text: str | Sequence[str],
        *,
        hanging: float = 0.0,
        space_before: float = 0.0,
    ) -> None:
        """A paragraph wrapped to the column width, or given as its exact lines.

        ``hanging`` indents every line but the first by that many points.
        """
        if isinstance(text, str):
            self._blocks.append(_Block(None, text, hanging, space_before, None))
        else:
            self._blocks.append(_Block(tuple(text), "", hanging, space_before, None))

    def page_break(self) -> None:
        self._blocks.append(_Block(None, "", 0.0, 0.0, None, page_break=True))

    @property
    def column_width(self) -> float:
        width = self.page_size[0] - 2 * self.margin
        return (width - self.gutter * (self.columns - 1)) / self.columns

    def wrap(self, text: str, *, indent: float = 0.0) -> list[str]:
        """Break ``text`` into lines that fit the column."""
        chars = max(10, math.floor((self.column_width - indent) / (self.size * CHAR_WIDTH_EM)))
        return textwrap.wrap(text, chars, break_long_words=False, break_on_hyphens=False)

    def pages(self) -> list[Page]:
        """Lay the blocks out and return the pages."""
        return _Flow(self).run()

    def to_bytes(self, *, user_password: str = "", owner_password: str | None = None) -> bytes:
        return pdf_bytes(self.pages(), user_password=user_password, owner_password=owner_password)

    def write(self, path: Path, **kwargs: str) -> Path:
        path.write_bytes(self.to_bytes(**kwargs))
        return path


class _Flow:
    """Places lines top to bottom, column after column, page after page."""

    def __init__(self, doc: Document) -> None:
        self.doc = doc
        self.pages: list[Page] = []
        self.column_lines: list[list[Span]] = []
        self.column = 0
        self.y = 0.0
        self.top = 0.0

    def run(self) -> list[Page]:
        self._new_page()
        for block in self.doc._blocks:
            if block.page_break:
                self._new_page()
                continue
            self._place(block)
        self._finish_page()
        return self.pages

    def _place(self, block: _Block) -> None:
        doc = self.doc
        if block.lines is not None:
            lines = list(block.lines)
        else:
            first, *rest = doc.wrap(block.text) or [""]
            rest = doc.wrap(" ".join(rest), indent=block.hanging) if rest else []
            lines = [first, *rest]
        if self.y < self.top:
            self.y -= block.space_before
        for number, line in enumerate(lines):
            if self.y < doc.margin:
                self._next_column()
            indent = block.hanging if number else 0.0
            x = doc.margin + self.column * (doc.column_width + doc.gutter) + indent
            span = Span(x, self.y, line, doc.size, block.font or doc.font)
            self.column_lines[self.column].append(span)
            self.y -= doc.leading

    def _next_column(self) -> None:
        if self.column + 1 < self.doc.columns:
            self.column += 1
            self.y = self.top
        else:
            self._new_page()

    def _new_page(self) -> None:
        if self.column_lines:
            self._finish_page()
        doc = self.doc
        width, height = doc.page_size
        self.column_lines = [[] for _ in range(doc.columns)]
        self.column = 0
        self.top = height - doc.margin
        page = Page(width=width, height=height)
        if not self.pages and doc.title:
            for line in doc.title:
                x = (width - len(line) * doc.size * 1.2 * CHAR_WIDTH_EM) / 2
                page.spans.append(Span(x, self.top, line, doc.size * 1.2, _bold(doc.font)))
                self.top -= doc.leading * 1.5
            self.top -= doc.leading
        self.y = self.top
        self.pages.append(page)

    def _finish_page(self) -> None:
        doc = self.doc
        page = self.pages[-1]
        number = len(self.pages)
        body = [span for column in self.column_lines for span in column]
        if doc.interleave:
            body.sort(key=lambda span: (-span.y, span.x))
        if doc.shuffle is not None:
            random.Random(doc.shuffle + number).shuffle(body)
        header = _page_text(doc.header, number)
        if header:
            page.spans.insert(0, Span(doc.margin, page.height - 40, header, doc.size - 1, doc.font))
        page.spans.extend(body)
        footer = _page_text(doc.footer, number)
        if footer:
            x = (page.width - len(footer) * (doc.size - 1) * CHAR_WIDTH_EM) / 2
            page.spans.append(Span(x, 40, footer, doc.size - 1, doc.font))
        self.column_lines = []


def _page_text(text: PageText, number: int) -> str:
    if text is None:
        return ""
    return text(number) if callable(text) else text.format(page=number)


def _bold(font: str) -> str:
    return {"Times-Roman": "Times-Bold", "Helvetica": "Helvetica-Bold"}.get(font, font)


# --- Serialising -------------------------------------------------------------------------------


def pdf_bytes(
    pages: Sequence[Page], *, user_password: str = "", owner_password: str | None = None
) -> bytes:
    """A complete PDF file holding ``pages``.

    Passing either password encrypts the file (RC4, 40-bit key). With an empty user password
    any reader opens it, as with files that only restrict printing or copying.
    """
    encrypted = bool(user_password) or owner_password is not None
    fonts = sorted({span.font for page in pages for span in page.spans})
    font_ids = {name: 3 + i for i, name in enumerate(fonts)}
    first_page_id = 3 + len(fonts)
    page_ids = [first_page_id + 2 * i for i in range(len(pages))]

    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [%s] /Count %d >>"
        % (b" ".join(b"%d 0 R" % i for i in page_ids), len(pages)),
    }
    for name, number in font_ids.items():
        objects[number] = (
            b"<< /Type /Font /Subtype /Type1 /BaseFont /%s /Encoding /WinAnsiEncoding >>"
            % name.encode()
        )
    font_resources = b" ".join(b"/F%d %d 0 R" % (n, n) for n in font_ids.values())

    key = b""
    encrypt_entries = b""
    if encrypted:
        key, owner_entry, user_entry = _security_values(user_password, owner_password or "")
        encrypt_entries = b"/Filter /Standard /V 1 /R 2 /O <%s> /U <%s> /P %d" % (
            owner_entry.hex().encode(),
            user_entry.hex().encode(),
            _PERMISSIONS,
        )

    for page, page_id in zip(pages, page_ids, strict=True):
        content_id = page_id + 1
        stream = _content_stream(page, font_ids)
        if encrypted:
            stream = _rc4(_object_key(key, content_id), stream)
        objects[page_id] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %s %s] "
            b"/Resources << /Font << %s >> >> /Contents %d 0 R >>"
            % (_num(page.width), _num(page.height), font_resources, content_id)
        )
        objects[content_id] = b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)

    encrypt_id = max(objects) + 1
    if encrypted:
        objects[encrypt_id] = b"<< %s >>" % encrypt_entries

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += b"%d 0 obj\n%s\nendobj\n" % (number, objects[number])
    xref_at = len(out)
    size = max(objects) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for number in range(1, size):
        out += b"%010d 00000 n \n" % offsets[number]
    trailer = b"/Size %d /Root 1 0 R /ID [<%s> <%s>]" % (
        size,
        _FILE_ID.hex().encode(),
        _FILE_ID.hex().encode(),
    )
    if encrypted:
        trailer += b" /Encrypt %d 0 R" % encrypt_id
    out += b"trailer\n<< %s >>\nstartxref\n%d\n%%%%EOF\n" % (trailer, xref_at)
    return bytes(out)


def _content_stream(page: Page, font_ids: dict[str, int]) -> bytes:
    parts = [page.drawing.encode("ascii")] if page.drawing else []
    for span in page.spans:
        parts.append(
            b"BT /F%d %s Tf 1 0 0 1 %s %s Tm (%s) Tj ET"
            % (
                font_ids[span.font],
                _num(span.size),
                _num(span.x),
                _num(span.y),
                _escape(span.text),
            )
        )
    return b"\n".join(parts)


def _escape(text: str) -> bytes:
    data = text.encode("cp1252", errors="replace")
    return data.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _num(value: float) -> bytes:
    return (b"%.2f" % value).rstrip(b"0").rstrip(b".")


# --- Standard security handler, revision 2 (PDF 1.7, section 7.6.3) ----------------------------


def _padded(password: str) -> bytes:
    return (password.encode("latin-1") + _PASSWORD_PADDING)[:32]


def _md5(data: bytes) -> bytes:
    return hashlib.md5(data, usedforsecurity=False).digest()


def _security_values(user_password: str, owner_password: str) -> tuple[bytes, bytes, bytes]:
    """The file key and the /O and /U entries for the two passwords."""
    owner_key = _md5(_padded(owner_password or user_password))[:5]
    owner_entry = _rc4(owner_key, _padded(user_password))
    permissions = _PERMISSIONS.to_bytes(4, "little", signed=True)
    key = _md5(_padded(user_password) + owner_entry + permissions + _FILE_ID)[:5]
    user_entry = _rc4(key, _PASSWORD_PADDING)
    return key, owner_entry, user_entry


def _object_key(key: bytes, number: int, generation: int = 0) -> bytes:
    salt = number.to_bytes(3, "little") + generation.to_bytes(2, "little")
    return _md5(key + salt)[: len(key) + 5]


def _rc4(key: bytes, data: bytes) -> bytes:
    state = list(range(256))
    j = 0
    for i in range(256):
        j = (j + state[i] + key[i % len(key)]) % 256
        state[i], state[j] = state[j], state[i]
    out = bytearray()
    i = j = 0
    for byte in data:
        i = (i + 1) % 256
        j = (j + state[i]) % 256
        state[i], state[j] = state[j], state[i]
        out.append(byte ^ state[(state[i] + state[j]) % 256])
    return bytes(out)
