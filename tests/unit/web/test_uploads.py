"""Reading submissions: multipart parsing in memory, size limits and what each input is."""

from __future__ import annotations

import codecs
import time
import tracemalloc
from collections.abc import AsyncIterator, Sequence

import pytest
from unit.web.support import app_client, bib_entries, submit, web_settings

from citevet.config import Settings
from citevet.web.settings import WebSettings
from citevet.web.uploads import (
    PASTED_NAME,
    Submission,
    UploadError,
    bibtex_blocks,
    decode_text,
    looks_like_bibtex,
    read_submission,
    safe_file_name,
    too_many_entries,
)

BOUNDARY = "citevet-test-boundary"
CONTENT_TYPE = f"multipart/form-data; boundary={BOUNDARY}"
BIB = b"@article{lecun2015deep,\n  title = {Deep learning},\n  year = {2015}\n}\n"
PDF = b"%PDF-1.4\n" + b"0" * 100


def form(*parts: tuple[str, str | None, bytes]) -> bytes:
    """A multipart body from ``(field name, file name or None, content)`` parts."""
    chunks: list[bytes] = []
    for name, filename, content in parts:
        disposition = f'form-data; name="{name}"'
        if filename is not None:
            disposition += f'; filename="{filename}"'
        chunks.append(
            f"--{BOUNDARY}\r\nContent-Disposition: {disposition}\r\n\r\n".encode() + content
        )
    return b"\r\n".join(chunks) + f"\r\n--{BOUNDARY}--\r\n".encode()


async def stream(body: bytes, size: int = 1000) -> AsyncIterator[bytes]:
    for start in range(0, len(body), size):
        yield body[start : start + size]


async def read(
    body: bytes,
    settings: WebSettings | None = None,
    *,
    content_type: str = CONTENT_TYPE,
    length: str | None = None,
) -> Submission:
    return await read_submission(
        content_type, length, stream(body), settings if settings is not None else web_settings()
    )


async def refused(body: bytes, settings: WebSettings | None = None, **options: str) -> UploadError:
    with pytest.raises(UploadError) as caught:
        await read(body, settings, **options)
    return caught.value


# --- what the input is --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "content", "kind"),
    [
        ("refs.bib", BIB, "bib"),
        ("REFS.BIB", BIB, "bib"),
        ("paper.pdf", PDF, "pdf"),
        ("refs.txt", b"1. A. Author. A title. 2020.\n", "text"),
        ("refs.md", b"- A. Author. A title. 2020.\n", "text"),
        ("refs.text", b"A. Author. A title. 2020.\n", "text"),
        # BibTeX saved under a text name is still BibTeX.
        ("refs.txt", BIB, "bib"),
    ],
)
async def test_the_kind_follows_the_file(filename: str, content: bytes, kind: str) -> None:
    submission = await read(form(("file", filename, content)))
    assert submission.kind == kind
    assert submission.name == filename
    assert submission.data == content
    assert submission.llm is False


async def test_pasted_text_and_the_language_model_box() -> None:
    pasted = b"1. Y. LeCun. Deep learning. Nature, 2015.\n"
    submission = await read(form(("file", "", b""), ("text", None, pasted), ("llm", None, b"on")))
    assert submission == Submission(kind="text", name=PASTED_NAME, data=pasted, llm=True)


async def test_pasted_bibtex() -> None:
    submission = await read(form(("text", None, b"% exported\n\n" + BIB)))
    assert submission.kind == "bib"


async def test_unknown_fields_are_ignored() -> None:
    body = form(("csrf", None, b"x" * 500), ("file", "refs.bib", BIB), ("submit", None, b"Go"))
    assert (await read(body)).kind == "bib"


async def test_body_split_anywhere_is_read_the_same() -> None:
    body = form(("file", "refs.bib", BIB), ("llm", None, b"1"))
    for size in (1, 7, 64):
        submission = await read_submission(CONTENT_TYPE, None, stream(body, size), web_settings())
        assert (submission.data, submission.llm) == (BIB, True)


# --- refusals -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("parts", "message"),
    [
        ((), "Choose a file or paste some references first."),
        ((("file", "", b""), ("text", None, b"  \n ")), "Choose a file or paste some references"),
        (
            (("file", "refs.bib", BIB), ("text", None, b"1. A reference")),
            "Send either a file or pasted references, not both.",
        ),
        ((("file", "thesis.docx", b"PK\x03\x04"),), "Cannot check thesis.docx: only .bib, .pdf"),
        ((("file", "refs", BIB),), "Cannot check refs: only .bib, .pdf, .txt and .md files"),
        ((("file", "empty.bib", b""),), "empty.bib is empty."),
        ((("file", "fake.pdf", b"<html>not a pdf</html>"),), "fake.pdf is not a PDF file."),
        ((("file", "binary.txt", b"\x00\x01\x02 data"),), "binary.txt is not a text file."),
        (
            (("file", "a.bib", BIB), ("file", "b.bib", BIB)),
            "Send one file or one text at a time.",
        ),
    ],
)
async def test_refused_forms(parts: Sequence[tuple[str, str | None, bytes]], message: str) -> None:
    error = await refused(form(*parts))
    assert error.status == 400
    assert error.message.startswith(message)


async def headers_then_nothing(head: bytes, *, allowed: int = 0) -> AsyncIterator[bytes]:
    """``head``, then ``allowed`` bytes of content; asking for more fails the test."""
    yield head
    if allowed:
        yield b"0" * allowed
    raise AssertionError("the rest of the upload was read")


@pytest.mark.parametrize("filename", ["thesis.docx", "big.exe", "refs"])
async def test_files_of_other_kinds_are_refused_as_soon_as_their_headers_arrive(
    filename: str,
) -> None:
    head = (
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n'
    ).encode()
    with pytest.raises(UploadError) as caught:
        await read_submission(CONTENT_TYPE, "15000000", headers_then_nothing(head), web_settings())
    assert caught.value.status == 400
    assert caught.value.message == (
        f"Cannot check {filename}: only .bib, .pdf, .txt and .md files are supported."
    )


async def test_a_file_part_without_a_name_cannot_carry_content() -> None:
    error = await refused(form(("file", "", b"%PDF-1.4 a whole file")))
    assert (error.status, error.message) == (
        400,
        "Cannot check upload: only .bib, .pdf, .txt and .md files are supported.",
    )


async def test_a_pdf_without_its_header_is_refused_once_its_first_kilobyte_is_in() -> None:
    head = (
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="file"; filename="fake.pdf"\r\n\r\n'
    ).encode()
    with pytest.raises(UploadError) as caught:
        await read_submission(
            CONTENT_TYPE, "15000000", headers_then_nothing(head, allowed=4096), web_settings()
        )
    assert (caught.value.status, caught.value.message) == (400, "fake.pdf is not a PDF file.")


async def test_an_upload_is_kept_in_the_buffer_it_arrived_in() -> None:
    size = 8_000_000
    body = form(("file", "paper.pdf", b"%PDF-1.7\n" + b"\x00" * size))
    tracemalloc.start()
    try:
        submission = await read_submission(
            CONTENT_TYPE, str(len(body)), stream(body, 64 * 1024), web_settings()
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(submission.data) == size + 9
    # One buffer of the upload's size, with the room it grows by; a copy would double it.
    assert peak < 1.4 * size


async def test_utf16_text_files_are_accepted() -> None:
    data = codecs.BOM_UTF16_LE + "1. A. Author. A title. 2020.\n".encode("utf-16-le")
    assert (await read(form(("file", "refs.txt", data)))).kind == "text"


async def test_too_many_parts() -> None:
    body = form(*[(f"field{number}", None, b"x") for number in range(9)])
    error = await refused(body)
    assert (error.status, error.message) == (400, "The form has more fields than expected.")


@pytest.mark.parametrize(
    ("content_type", "status"),
    [
        ("application/x-www-form-urlencoded", 415),
        ("multipart/form-data", 415),
        ("text/plain", 415),
    ],
)
async def test_only_multipart_forms(content_type: str, status: int) -> None:
    error = await refused(b"text=hello", content_type=content_type)
    assert error.status == status


async def test_an_absurd_boundary_is_refused() -> None:
    error = await refused(b"", content_type="multipart/form-data; boundary=" + "x" * 300)
    assert (error.status, error.message) == (400, "The upload could not be read as a form.")


async def test_a_form_cut_short_is_refused() -> None:
    body = form(("file", "refs.bib", BIB))
    error = await refused(body[: len(body) // 2])
    assert (error.status, error.message) == (400, "The upload ended early; please try again.")


async def test_malformed_parts_are_refused() -> None:
    body = f"--{BOUNDARY}\r\nContent-Type: text/plain\r\n\r\nhello\r\n--{BOUNDARY}--\r\n".encode()
    error = await refused(body)
    assert (error.status, error.message) == (400, "The upload could not be read as a form.")


# --- sizes --------------------------------------------------------------------------------------


async def test_text_files_over_the_limit_are_refused_while_arriving() -> None:
    settings = web_settings(max_text_bytes=100, max_pdf_bytes=1000)
    error = await refused(form(("file", "refs.bib", BIB * 3)), settings)
    assert error.status == 413
    assert error.message == "refs.bib is larger than 0.0001 MB, the most this demo accepts."


async def test_text_files_at_the_limit_are_accepted() -> None:
    settings = web_settings(max_text_bytes=len(BIB), max_pdf_bytes=1000)
    assert (await read(form(("file", "refs.bib", BIB)), settings)).data == BIB


async def test_pdfs_have_their_own_larger_limit() -> None:
    settings = web_settings(max_text_bytes=50, max_pdf_bytes=200)
    assert (await read(form(("file", "paper.pdf", PDF)), settings)).kind == "pdf"
    error = await refused(form(("file", "paper.pdf", PDF * 3)), settings)
    assert error.status == 413
    assert error.message.startswith("paper.pdf is larger than 0.0002 MB")


async def test_pasted_text_over_the_limit_is_refused() -> None:
    settings = web_settings(max_text_bytes=10, max_pdf_bytes=1000)
    error = await refused(form(("text", None, b"x" * 11)), settings)
    assert (error.status, error.message) == (413, "The pasted text is larger than 1e-05 MB.")


async def test_small_fields_are_capped() -> None:
    error = await refused(form(("llm", None, b"x" * 2000), ("file", "refs.bib", BIB)))
    assert (error.status, error.message) == (413, "The form has a field that is too long.")


async def test_a_declared_length_over_the_limit_is_refused_unread() -> None:
    settings = web_settings(max_text_bytes=100, max_pdf_bytes=100)

    async def never() -> AsyncIterator[bytes]:
        raise AssertionError("the body was read")
        yield b""  # pragma: no cover - makes this an async generator

    with pytest.raises(UploadError) as caught:
        await read_submission(CONTENT_TYPE, str(100 + 64 * 1024 + 1), never(), settings)
    assert caught.value.status == 413


async def test_a_body_larger_than_declared_is_still_capped() -> None:
    settings = web_settings(max_text_bytes=100, max_pdf_bytes=100)
    body = form(("csrf", None, b"x" * 1000)) * 80
    error = await refused(body, settings, length="10")
    assert error.status == 413
    assert error.message == "The upload is larger than 0.0001 MB, the most this demo accepts."


def test_size_refusals_through_the_app(core: Settings) -> None:
    with app_client(core, max_text_bytes=100, max_pdf_bytes=300) as client:
        text = submit(client, file=("refs.bib", b"@misc{x," + b" " * 200 + b"}"))
        pdf = submit(client, file=("paper.pdf", PDF * 4), path="/checks")
        accepted = submit(client, file=("paper.pdf", PDF))
    assert text.status_code == 413
    assert text.json() == {
        "error": "refs.bib is larger than 0.0001 MB, the most this demo accepts."
    }
    assert pdf.status_code == 413
    assert "Too large" in pdf.text
    assert accepted.status_code == 202


# --- helpers ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "safe"),
    [
        ("refs.bib", "refs.bib"),
        ("../../etc/passwd.bib", "passwd.bib"),
        ("C:\\Users\\me\\refs.bib", "refs.bib"),
        ("<script>alert(1)</script>.bib", "script_.bib"),
        ("my refs (v2).bib", "my refs (v2).bib"),
        ("Références.bib", "Références.bib"),
        ("bad\x1b[2Jname.pdf", "bad_2Jname.pdf"),
        ("...", "upload"),
        ("", "upload"),
        ("a" * 300 + ".pdf", "a" * 96 + ".pdf"),
    ],
)
def test_safe_file_name(filename: str, safe: str) -> None:
    assert safe_file_name(filename) == safe


@pytest.mark.parametrize(
    ("text", "bibtex"),
    [
        ("@article{key,\n title={x}}", True),
        ("  @InProceedings ( key,", True),
        ("% comment\n\n@book{b,", True),
        ("1. Smith, J. (2020). A title. Journal.", False),
        ("Email me at someone@example.org{", False),
        ("", False),
    ],
)
def test_looks_like_bibtex(text: str, bibtex: bool) -> None:
    assert looks_like_bibtex(text) is bibtex


@pytest.mark.parametrize(
    ("text", "blocks"),
    [
        ("@article{a,\n title={x}}\n@book(b, title={y})\n", 2),
        # The BibTeX reader starts a block at any "@type{", not only at the start of a line.
        ("@misc{,title={x}}" * 5, 5),
        ("% notes\n  @misc {a,}\n\t@{b,}\n", 2),
        ("@string{x = {y}}\n@comment{z}\n@preamble{w}\n", 3),
        ("Email someone@example.org or @ misc{a,}, or @misc\n{a,}", 0),
        ("", 0),
    ],
)
def test_bibtex_blocks(text: str, blocks: int) -> None:
    assert bibtex_blocks(text, 100) == blocks


def test_counting_blocks_stops_past_the_limit_and_takes_linear_time() -> None:
    assert bibtex_blocks("@misc{,}" * 1000, 10) == 11
    started = time.perf_counter()
    for text in ("\n" * 2_000_000, ("@" + "a" * 2000) * 1000, " \t" * 1_000_000, "@" * 2_000_000):
        assert bibtex_blocks(text, 300) == 0
    assert time.perf_counter() - started < 2.0


def test_too_many_entries() -> None:
    assert too_many_entries(bib_entries(6), "refs.bib", 3) is None
    assert too_many_entries(bib_entries(7), "refs.bib", 3) == (
        "refs.bib holds more than 6 BibTeX entries. The online demo reads at most 6 and checks "
        "the first 3; split the file, or use the command-line tool, which has no such limit."
    )
    message = too_many_entries("@misc{,}" * 7, PASTED_NAME, 3)
    assert message is not None
    assert message.startswith("The pasted text holds more than 6 BibTeX entries.")


def test_decode_text() -> None:
    assert decode_text("Café".encode(), "a.bib") == ("Café", [])
    assert decode_text(codecs.BOM_UTF8 + b"x", "a.bib") == ("x", [])
    assert decode_text(codecs.BOM_UTF16_BE + "é".encode("utf-16-be"), "a.txt") == ("é", [])
    text, warnings = decode_text(b"Caf\xe9", "a.bib")
    assert text == "Café"
    assert warnings == [
        "a.bib is not valid UTF-8, so it was read as Latin-1; accents may be wrong."
    ]
