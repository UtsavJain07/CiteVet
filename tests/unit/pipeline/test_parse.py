"""Reading the fields of references taken from text: the rules first, then the language model."""

from __future__ import annotations

import re
from typing import Any

import httpx
from unit.llm.groq_fake import FakeGroq, llm_settings, make_client, ok
from unit.pipeline.doubles import entry

from citevet.config import Settings
from citevet.extract.text import references_from_text
from citevet.llm.budget import LLMBudget
from citevet.models import Author, Reference
from citevet.pipeline.parse import needs_parsing, parse_printed, parse_with_llm

PASTED = """\
[1] Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," Nature, vol. 521, pp. 436-444, 2015.
[2] Attention is all you need. NIPS 2017. Vaswani et al. https://papers.nips.cc/paper/7181
[3] Hochreiter & Schmidhuber 1997 - Long short-term memory - Neural Computation 9(8) 1735-1780
"""
_LINE_RE = re.compile(r"^(\d+)\. (.*)$", re.MULTILINE)


def pasted() -> list[Reference]:
    references, warnings = references_from_text(PASTED, file="refs.txt")
    assert warnings == []
    return references


def test_the_rules_fill_in_what_they_read_with_confidence() -> None:
    first, second, third = parse_printed(pasted())

    assert first.title == "Deep learning"
    assert [author.family for author in first.authors] == ["LeCun", "Bengio", "Hinton"]
    assert (first.year, first.venue, first.parsed_by) == (2015, "Nature", "rules")
    # The location and the printed string stay as they were.
    assert first.raw.startswith("Y. LeCun")
    assert first.location is not None
    assert (first.location.file, first.location.line) == ("refs.txt", 1)
    # Strings the rules cannot read keep only their identifiers and link, and are searched
    # as printed.
    for unread in (second, third):
        assert unread.title is None
        assert unread.parsed_by is None
    assert second.url == "https://papers.nips.cc/paper/7181"


def test_only_printed_references_without_a_title_are_parsed() -> None:
    bib = entry("lecun2015", title="Deep learning", year=2015)
    untitled_bib = entry("untitled", entry_type="misc", year=2015)
    titled = Reference(id="r", index=0, raw="Anything at all. 2020.", title="Given title")
    blank = Reference(id="b", index=1, raw="   ")

    assert [needs_parsing(ref) for ref in (bib, untitled_bib, titled, blank)] == [
        False,
        False,
        False,
        False,
    ]
    assert parse_printed([bib, untitled_bib, titled, blank]) == [bib, untitled_bib, titled, blank]


def test_identifiers_found_when_splitting_are_kept() -> None:
    ref = Reference(
        id="r",
        index=0,
        raw='A. Author, "A title of a paper," J. Things, vol. 1, 2020, doi: 10.1000/abc.',
        doi="10.1000/kept",
    )

    (parsed,) = parse_printed([ref])

    assert parsed.title == "A title of a paper"
    assert parsed.doi == "10.1000/kept"


def answering(fields: dict[str, dict[str, Any]]) -> Any:
    """A model that answers each numbered reference by the first word of its string."""

    def reply(body: dict[str, Any]) -> httpx.Response:
        items = []
        for number, text in _LINE_RE.findall(body["messages"][1]["content"]):
            answer = fields.get(text.split()[0], {})
            items.append(
                {
                    "number": int(number),
                    "title": answer.get("title"),
                    "authors": answer.get("authors", []),
                    "year": answer.get("year"),
                    "venue": answer.get("venue"),
                }
            )
        return ok({"references": items})

    return reply


async def test_the_language_model_reads_what_the_rules_left(settings: Settings) -> None:
    fake = FakeGroq()
    fake.add(
        answering(
            {
                "Attention": {
                    "title": "Attention is all you need",
                    "authors": ["Vaswani, A."],
                    "year": 2017,
                    "venue": "NIPS",
                },
                # A title the string does not contain is not kept.
                "Hochreiter": {"title": "Long Short-Term Memory Networks for Everything"},
            }
        )
    )
    client = make_client(llm_settings(settings), fake)

    first, second, third = await parse_with_llm(parse_printed(pasted()), client)

    assert first.parsed_by == "rules"
    assert second.title == "Attention is all you need"
    # "Vaswani et al." prints no initial, so the model's "A." is not kept.
    assert second.authors == [Author(family="Vaswani")]
    assert (second.year, second.venue, second.parsed_by) == (2017, "NIPS", "llm")
    assert second.url == "https://papers.nips.cc/paper/7181"
    assert third.title is None
    assert third.parsed_by is None
    # One request for the two strings the rules could not read.
    (message,) = fake.user_messages()
    assert "Deep learning" not in message
    assert message.count("\n") == 3


async def test_without_the_language_model_references_stay_as_they_are(
    settings: Settings,
) -> None:
    references = parse_printed(pasted())
    fake = FakeGroq()
    no_key = make_client(llm_settings(settings, groq_api_key=None), fake)
    spent = make_client(llm_settings(settings), fake, budget=LLMBudget(None, max_calls=0))

    assert await parse_with_llm(references, no_key) == references
    assert await parse_with_llm(references, spent) == references
    assert fake.bodies == []


async def test_nothing_is_sent_when_every_reference_has_a_title(settings: Settings) -> None:
    fake = FakeGroq()
    client = make_client(llm_settings(settings), fake)
    titled = [Reference(id="r", index=0, raw="Some reference. 2020.", title="Some reference")]

    assert await parse_with_llm(titled, client) == titled
    assert fake.bodies == []


def test_references_printed_without_a_title_keep_their_coordinates() -> None:
    [ref] = references_from_text("[1] A. K. Geim, Science 324, 1530 (2009).")[0]

    [parsed] = parse_printed([ref])

    assert parsed.title is None
    assert [author.family for author in parsed.authors] == ["Geim"]
    assert (parsed.year, parsed.volume, parsed.pages) == (2009, "324", "1530")
    assert parsed.parsed_by == "rules"
    # Nothing is left for a language model to read: there is no title to find.
    assert not needs_parsing(parsed)


def test_chapters_and_references_printed_with_an_identifier_alone_keep_what_was_read() -> None:
    text = (
        "[1] R. W. P. Drever, in Gravitational Radiation, edited by N. Deruelle and T. Piran "
        "(North-Holland, Amsterdam, 1983), p. 321.\n"
        "[2] S. A. Usman et al., arXiv:1508.02357.\n"
    )
    chapter, preprint = parse_printed(references_from_text(text)[0])

    assert (chapter.title, chapter.venue, chapter.year, chapter.pages, chapter.volume) == (
        None,
        "Gravitational Radiation",
        1983,
        "321",
        None,
    )
    assert [author.family for author in chapter.authors] == ["Drever"]
    assert (preprint.title, preprint.arxiv_id, preprint.authors_truncated) == (
        None,
        "1508.02357",
        True,
    )
    assert [author.family for author in preprint.authors] == ["Usman"]
    # Nothing is left for a language model to read: neither prints a title.
    for ref in (chapter, preprint):
        assert ref.parsed_by == "rules"
        assert not needs_parsing(ref)
