"""Deciding whether a database record is the work a citation refers to.

Searches return plausible but wrong candidates: an erratum whose title contains the original's,
a later paper by the same authors with nearly the same title, a book with the same generic name.
:func:`verify` accepts a record only when its title agrees closely with the citation and either
the first author or a distinctive title confirms it.

Physics and chemistry references are often printed without a title (``K. S. Novoselov et al.,
Science 306, 666 (2004).``). Such a reference is confirmed by its bibliographic coordinates
instead: the record's first author, year, volume and first page must all agree with it. One
printed as its authors and an arXiv id or DOI alone (``S. A. Usman et al., arXiv:1508.02357.``)
is confirmed by the record that identifier points to when the first authors agree.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rapidfuzz import fuzz

from citevet.extract.rules import first_page, printed_with_identifier_only, printed_without_title
from citevet.match.authors import (
    is_organisation,
    is_truncation_marker,
    same_author,
    surname_in_text,
)
from citevet.match.normalize import fold, normalize_text, normalize_title
from citevet.models import Author, Reference, Work, WorkType
from citevet.text import collapse_ws

# A cited title may leave out the record's subtitle ("The Elements of Statistical Learning" for
# "...: Data Mining, Inference, and Prediction"). It then matches the start of the record's
# title, so partial matching is credited only when the cited title is the shorter side, long
# enough to mean something, and aligned with the start (give or take a leading article). The
# reverse, a citation that adds words to a real title, gets no such credit: that is how titles
# spliced from two papers look.
_PARTIAL_MIN_CHARS = 30
_PARTIAL_MIN_WORDS = 4
_PARTIAL_MAX_OFFSET = 4

# A record may equally lack the subtitle a citation gives ("Learning with Kernels" for "Learning
# with Kernels: Support Vector Machines, Regularization, Optimization, and Beyond"), so the cited
# title is also scored without it: the part before the first ": ", " - ", " – " or " — ". That
# part must name a work by itself. "BERT" or "Deep learning" alone names too many, and a record
# sharing only that with the citation is no evidence, so it needs three words and 12 characters.
_SUBTITLE_RE = re.compile(r":\s|\s(?:-{1,3}|[–—])\s")
_MAIN_TITLE_MIN_WORDS = 3
_MAIN_TITLE_MIN_CHARS = 12
_LABEL_RE = re.compile(r":\s")
_AFTER_LABEL_MIN_WORDS = 5
_AFTER_LABEL_MIN_CHARS = 30

_NOTICE_RE = re.compile(
    r"^(?:"
    r"(?:erratum|errata|corrigendum|corrigenda|addendum|addenda)\b"
    r"|(?:(?:authors?|publishers?|editors?|editorial)'?s?'?\s+)?corrections?\s*(?::|to\b|for\b|$)"
    r"|(?:notice of retraction|retraction(?:\s+(?:note|notice|statement))?)"
    r"\s*(?::|to\b|of\b|for\b|$)"
    r"|(?:(?:authors?'?s?'?)\s+)?(?:reply|replies|response)\s*(?::|to\b|$)"
    r"|comments?\s+on\b"
    r"|(?:editorial\s+)?expression\s+of\s+concern\b"
    r")"
)
_NOTICE_WORD_RE = re.compile(
    r"\b(?:errat\w*|corrigend\w*|corrections?|retraction|repl(?:y|ies)|response|comments?"
    r"|addend\w*|concern)\b"
)
_APOSTROPHE_RE = re.compile(r"[‘’ʼ`]")
_YEAR_RE = re.compile(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)")
_BOOK_ENTRY_TYPES = frozenset({"book", "inbook", "incollection", "booklet", "collection", "mvbook"})


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Title similarity thresholds (0–100) and length limits used by :func:`verify`."""

    title: float = 90.0
    """Minimum title similarity for a record found by searching."""
    strict_title: float = 95.0
    """Minimum when the authors cannot confirm the record (no first-author match, or none)."""
    identifier_title: float = 80.0
    """Minimum for a record fetched by the cited DOI, arXiv id or ISBN."""
    identifier_title_with_author: float = 60.0
    """Same, when the first author also matches and the years are within ``year_tolerance``."""
    exact_title: float = 97.0
    """At or above this the titles count as identical; below it the difference is reported."""
    distinctive_tokens: int = 4
    distinctive_chars: int = 25
    """A normalised title with at least this many words and characters is distinctive."""
    raw_min_chars: int = 25
    """Shortest record title accepted from a reference string when the record has no authors."""
    year_tolerance: int = 1


DEFAULT = Thresholds()


@dataclass(frozen=True, slots=True)
class Verification:
    """Whether a record was accepted as the cited work, with the evidence behind the decision."""

    accepted: bool
    title_score: float
    """0–100 similarity between the cited title (or reference string) and the record's title."""
    author_match: bool
    """Whether the record's first author is among the cited authors (or in the string)."""
    reason: str
    """A short explanation, for logs and attempt details."""


def _record_titles(work: Work) -> list[str]:
    return list(dict.fromkeys(title for title in (work.title, work.full_title) if title))


def _similarity(cited: str, record: str) -> float:
    """Similarity of two normalised titles, crediting a cited title that drops a subtitle."""
    if not cited or not record:
        return 0.0
    if cited == record:
        return 100.0
    score = max(fuzz.ratio(cited, record), fuzz.token_sort_ratio(cited, record))
    if (
        len(cited) < len(record)
        and len(cited) >= _PARTIAL_MIN_CHARS
        and len(cited.split()) >= _PARTIAL_MIN_WORDS
    ):
        alignment = fuzz.partial_ratio_alignment(cited, record)
        if alignment is not None and alignment.dest_start <= _PARTIAL_MAX_OFFSET:
            score = max(score, alignment.score)
    return score


def _main_title(title: str) -> str | None:
    """The part of a cited title before its subtitle, when it can name the work on its own."""
    parts = _SUBTITLE_RE.split(title, maxsplit=1)
    if len(parts) < 2:
        return None
    main = parts[0].strip()
    if (
        len(main.split()) < _MAIN_TITLE_MIN_WORDS
        or len(normalize_title(main)) < _MAIN_TITLE_MIN_CHARS
    ):
        return None
    return main


_SUBTITLE_AGREEMENT = 60.0


def _subtitle(title: str) -> str | None:
    parts = _SUBTITLE_RE.split(title, maxsplit=1)
    return parts[1].strip() if len(parts) == 2 and parts[1].strip() else None


def _subtitles_conflict(cited: str, records: list[str]) -> bool:
    """Whether the cited title and every record title carry clearly different subtitles.

    Dropping the cited subtitle is meant for a citation that adds one the record lacks (or a
    record that adds one), not for two different subtitles under the same main title: that is
    how a related paper ("..., part 2: ...") or a spliced title looks.
    """
    cited_sub = _subtitle(cited)
    if cited_sub is None:
        return False
    record_subs = [_subtitle(record) for record in records]
    if any(sub is None for sub in record_subs):
        return False
    cited_norm = normalize_title(cited_sub)
    return all(
        fuzz.token_sort_ratio(cited_norm, normalize_title(sub)) < _SUBTITLE_AGREEMENT
        for sub in record_subs
        if sub is not None
    )


def _after_label(title: str) -> str | None:
    """The part of a cited title after a leading label, when it can name a work by itself.

    Titles copied from some indexes start with the journal section or article type ("Higher
    Neural Functions and Behavior: The role of ...", "Research Article: ..."). What follows the
    colon is tried on its own when it is long enough not to match some other work by chance.
    """
    parts = _LABEL_RE.split(title, maxsplit=1)
    if len(parts) < 2:
        return None
    rest = parts[1].strip()
    if (
        len(rest.split()) < _AFTER_LABEL_MIN_WORDS
        or len(normalize_title(rest)) < _AFTER_LABEL_MIN_CHARS
    ):
        return None
    return rest


@dataclass(frozen=True, slots=True)
class _TitleScore:
    """The best similarity between a cited title and a record, and the form that reached it."""

    score: float
    cited: str
    """The cited title as it was scored: whole, or without its subtitle."""
    shortened: bool
    """Whether ``score`` was reached only with the cited subtitle left out."""


def _score_titles(titles: list[str], found: str | Work) -> _TitleScore:
    """The best similarity of any of ``titles``, whole or without its subtitle, to ``found``.

    A whole title wins a tie with a shortened one.
    """
    raw_records = _record_titles(found) if isinstance(found, Work) else [found]
    records = [normalize_title(title) for title in raw_records]
    forms = [(title, False) for title in titles]
    forms += [
        (main, True)
        for title in titles
        if (main := _main_title(title)) is not None and not _subtitles_conflict(title, raw_records)
    ]
    forms += [(rest, True) for title in titles if (rest := _after_label(title)) is not None]
    best = _TitleScore(0.0, titles[0] if titles else "", shortened=False)
    for form, shortened in forms:
        cited = normalize_title(form)
        score = round(float(max((_similarity(cited, rec) for rec in records), default=0)), 1)
        if score > best.score:
            best = _TitleScore(score, form, shortened)
    return best


def title_similarity(cited: str, found: str | Work) -> float:
    """0–100 similarity between a cited title and a record's title, over normalised titles.

    For a :class:`Work`, both its title and its title with subtitle are tried, and the cited
    title is also tried without its subtitle (when what is left can name a work by itself:
    "Learning with Kernels", not "BERT" or "Deep learning"); the best score wins. Uses rapidfuzz
    ``ratio`` and ``token_sort_ratio``; ``partial_ratio`` counts only for a cited title that is
    a shortened form of the record's (a subtitle left out), so the result is not symmetric.
    """
    return _score_titles([cited], found).score


def _reference_title_score(ref: Reference, work: Work) -> _TitleScore:
    if not ref.title:
        return _TitleScore(0.0, "", shortened=False)
    titles = [ref.title]
    subtitle = ref.fields.get("subtitle")
    # A biblatex subtitle that the title does not include yet; .bib entries have it joined on.
    if subtitle and fold(subtitle) not in fold(ref.title):
        titles.append(f"{ref.title}: {subtitle}")
    return _score_titles(titles, work)


def reference_title_similarity(ref: Reference, work: Work) -> float:
    """The best :func:`title_similarity` between the reference's title and the record.

    A biblatex ``subtitle`` field is tried joined to the title as well, unless the title
    already includes it. Returns 0 when the reference has no title.
    """
    return _reference_title_score(ref, work).score


def is_correction_notice(title: str | None) -> bool:
    """Whether ``title`` names a notice about another article rather than an article.

    Matches errata, corrigenda, corrections ("Correction to ...", "Author Correction: ..."),
    retraction notes and notices, replies and responses, comments, addenda and expressions of
    concern. ``"RETRACTED: <title>"`` is the retracted article itself, not a notice.
    """
    if not title:
        return False
    text = _APOSTROPHE_RE.sub("'", re.sub(r"^\W+", "", collapse_ws(fold(title))))
    return bool(_NOTICE_RE.match(text))


def _cited_people(ref: Reference) -> list[Author]:
    return [author for author in ref.authors if not is_truncation_marker(author)]


def _work_years(work: Work) -> set[int]:
    years = set(work.years)
    if work.year is not None:
        years.add(work.year)
    return years


def _year_gap(years: set[int], work: Work) -> int | None:
    """Smallest distance between any of ``years`` and the record's years; None if unknown."""
    record_years = _work_years(work)
    if not years or not record_years:
        return None
    return min(abs(year - other) for year in years for other in record_years)


def is_book_like(ref: Reference, work: Work) -> bool:
    """Whether the citation or the record is a book or chapter, whose editions span years."""
    return work.type in (WorkType.BOOK, WorkType.CHAPTER) or ref.entry_type in _BOOK_ENTRY_TYPES


def _distinctive(title: str, thresholds: Thresholds) -> bool:
    normalised = normalize_title(title)
    return (
        len(normalised.split()) >= thresholds.distinctive_tokens
        and len(normalised) >= thresholds.distinctive_chars
    )


def _accept(score: float, author_match: bool, reason: str) -> Verification:
    return Verification(True, score, author_match, reason)


def _reject(score: float, author_match: bool, reason: str) -> Verification:
    return Verification(False, score, author_match, reason)


def verify(
    ref: Reference,
    work: Work,
    *,
    via_identifier: bool = False,
    thresholds: Thresholds = DEFAULT,
) -> Verification:
    """Decide whether ``work`` is the work ``ref`` cites.

    With a cited title: accept when the titles are at least ``title`` similar, the record is
    not a correction notice (unless the citation is one too), and either the record's first
    author is cited, the citation lists no authors, or the title is near-identical
    (``strict_title``) and distinctive. A near-miss title (below ``exact_title``, or matched
    only once the cited subtitle is left out) from a year two or more years away is rejected as
    a probable related work by the same authors, except for books, whose editions and reprints
    span years.

    Without a title, the reference string is searched for the record's title instead (partial
    match) and for the first author's surname; a record without authors needs ``strict_title``
    and ``raw_min_chars``. A string printed without a title at all (an author list, then the
    journal, volume, page and year) is accepted when the record's first author is in it, the
    years are within ``year_tolerance`` and the record's volume and first page (or article
    number) are the string's: author and year alone never suffice, and a string that prints a
    title is only ever matched by that title. A record that lists an organisation first only
    needs the cited first author among its first ten.

    ``via_identifier`` is for a record fetched by the cited DOI, arXiv id or ISBN: the
    identifier already points at it, so ``identifier_title`` suffices, or
    ``identifier_title_with_author`` with a matching first author and close years. A string
    printed as its authors and the identifier alone (``S. A. Usman et al., arXiv:1508.02357.``)
    needs only the first authors to agree.
    """
    if not work.title or not normalize_title(work.title):
        return _reject(0.0, False, "the record has no title")
    if ref.title and normalize_title(ref.title):
        return _verify_title(ref, work, via_identifier, thresholds)
    return _verify_string(ref, work, via_identifier, thresholds)


def _verify_title(
    ref: Reference, work: Work, via_identifier: bool, thresholds: Thresholds
) -> Verification:
    title = _reference_title_score(ref, work)
    score = title.score
    people = _cited_people(ref)
    author_match = bool(work.authors) and any(same_author(work.authors[0], a) for a in people)
    cited_notice = is_correction_notice(ref.title)
    if is_correction_notice(work.title) != cited_notice:
        if cited_notice:
            return _reject(
                score, author_match, "the citation is a correction notice; the record is not"
            )
        return _reject(score, author_match, "the record is a correction notice")
    gap = _year_gap({ref.year} if ref.year is not None else set(), work)
    if via_identifier:
        return _verify_identifier(score, author_match, gap, thresholds)
    if score < thresholds.title:
        return _reject(
            score, author_match, f"title similarity {score:g} is below {thresholds.title:g}"
        )
    similarity = f"title similarity {score:g}"
    if title.shortened:
        similarity += " without the cited subtitle"
    if author_match:
        reason = f"{similarity}; first author matches"
    elif not people:
        reason = f"{similarity}; no cited authors to check"
    # Distinctive is judged on what matched: a long subtitle cannot make a short title so.
    elif score >= thresholds.strict_title and _distinctive(title.cited, thresholds):
        reason = f"{similarity} on a distinctive title; first author not cited"
    else:
        return _reject(
            score, author_match, "first author not cited and the title alone is not conclusive"
        )
    # A title matched only once its subtitle is left out differs from the record's, too.
    if (
        (score < thresholds.exact_title or title.shortened)
        and gap is not None
        and gap > thresholds.year_tolerance
        and not is_book_like(ref, work)
    ):
        return _reject(score, author_match, f"title differs and the years are {gap} apart")
    return _accept(score, author_match, reason)


def _verify_identifier(
    score: float, author_match: bool, gap: int | None, thresholds: Thresholds
) -> Verification:
    if score >= thresholds.identifier_title:
        return _accept(score, author_match, f"fetched by identifier; title similarity {score:g}")
    years_close = gap is None or gap <= thresholds.year_tolerance
    if score >= thresholds.identifier_title_with_author and author_match and years_close:
        return _accept(
            score, author_match, f"fetched by identifier; title {score:g}, first author and year"
        )
    return _reject(score, author_match, f"title similarity {score:g} too low for the identifier")


def _string_title_score(raw: str, work: Work) -> tuple[float, str]:
    """Best partial match of the record's titles inside the normalised reference string."""
    best, best_title = 0.0, ""
    for title in _record_titles(work):
        normalised = normalize_title(title)
        if not normalised:
            continue
        if len(normalised) <= len(raw):
            score = fuzz.partial_ratio(normalised, raw)
        else:
            score = fuzz.ratio(normalised, raw)
        if score > best:
            best, best_title = score, normalised
    return round(best, 1), best_title


def _verify_string(
    ref: Reference, work: Work, via_identifier: bool, thresholds: Thresholds
) -> Verification:
    raw = normalize_text(ref.raw)
    score, title = _string_title_score(raw, work)
    first = work.authors[0] if work.authors else None
    author_match = first is not None and surname_in_text(first, ref.raw)
    if is_correction_notice(work.title) and not _NOTICE_WORD_RE.search(raw):
        return _reject(score, author_match, "the record is a correction notice")
    years = {ref.year} if ref.year is not None else {int(y) for y in _YEAR_RE.findall(ref.raw)}
    gap = _year_gap(years, work)
    if via_identifier:
        verification = _verify_identifier(score, author_match, gap, thresholds)
        if not verification.accepted and _coordinates_agree(ref, work, thresholds):
            return _accept(score, author_match, _COORDINATES_AGREE)
        if not verification.accepted and _identifier_and_author_agree(ref, work):
            return _accept(score, author_match, _IDENTIFIER_AND_AUTHOR_AGREE)
        return verification
    if first is None:
        if score >= thresholds.strict_title and len(title) >= thresholds.raw_min_chars:
            return _accept(score, False, f"title found in the reference ({score:g}); no authors")
        return _reject(score, False, "record without authors and title not conclusive")
    if score < thresholds.title:
        if _coordinates_agree(ref, work, thresholds):
            return _accept(score, author_match, _COORDINATES_AGREE)
        return _reject(
            score, author_match, f"title similarity {score:g} is below {thresholds.title:g}"
        )
    if not author_match:
        return _reject(score, author_match, "first author's surname is not in the reference")
    # A short or generic record title ("Deep learning") can occur inside a longer cited title,
    # so it must also agree on the year when the reference gives one.
    if not _distinctive(title, thresholds) and gap is not None and gap > thresholds.year_tolerance:
        return _reject(score, author_match, f"short title and the years are {gap} apart")
    return _accept(score, author_match, f"title found in the reference ({score:g}); surname too")


_COORDINATES_AGREE = "first author, year, volume and page agree"
_FIRST_NUMBER_RE = re.compile(r"\d+")


def _coordinates_agree(ref: Reference, work: Work, thresholds: Thresholds) -> bool:
    """Whether a reference printed without a title gives the record's first author, year,
    volume and first page (or article number).

    Only a string that the rules read as an author list followed by a journal, volume, page
    and year qualifies (see :func:`~citevet.extract.rules.printed_without_title`): that reading
    leaves no room for a title, so a string that prints one never gets here. A record that lists
    an organisation first (a collaboration paper) agrees on the first author when the cited one
    is among its first :data:`ORGANISATION_FIRST_AUTHORS` authors.
    """
    if ref.entry_type is not None or not work.authors or not work.volume or not work.pages:
        return False
    printed = printed_without_title(ref.raw)
    if printed is None or printed.volume is None or printed.pages is None:
        return False
    if not _first_author_agrees(printed.authors, work, ref.raw):
        return False
    years = {printed.year} if printed.year is not None else set()
    gap = _year_gap(years, work)
    if gap is None or gap > thresholds.year_tolerance:
        return False
    return _volume_number(work.volume) == _volume_number(printed.volume) and _page_number(
        work.pages
    ) == _page_number(printed.pages)


ORGANISATION_FIRST_AUTHORS = 10
"""How far into a record that lists an organisation first ("The LIGO Scientific Collaboration",
then its members) the cited first author is looked for."""


def _first_author_agrees(cited: Sequence[Author], work: Work, raw: str) -> bool:
    """Whether the record's first author is named in the reference string ``raw`` or, when the
    record lists an organisation first, the first of the ``cited`` authors is among its first
    :data:`ORGANISATION_FIRST_AUTHORS` authors."""
    first = work.authors[0]
    if surname_in_text(first, raw):
        return True
    people = [author for author in cited if not is_truncation_marker(author)]
    if not people or not is_organisation(first):
        return False
    return any(
        same_author(people[0], author) for author in work.authors[:ORGANISATION_FIRST_AUTHORS]
    )


_IDENTIFIER_AND_AUTHOR_AGREE = "fetched by identifier; first author agrees"


def _identifier_and_author_agree(ref: Reference, work: Work) -> bool:
    """Whether a reference printed as its authors and an identifier alone names the first author
    of the record that identifier points to.

    Only a string that the rules read that way qualifies (see
    :func:`~citevet.extract.rules.printed_with_identifier_only`): with no title printed, the
    identifier and the authors are all there is to compare.
    """
    if ref.entry_type is not None or not work.authors:
        return False
    printed = printed_with_identifier_only(ref.raw)
    return printed is not None and _first_author_agrees(printed.authors, work, ref.raw)


def _volume_number(volume: str) -> str | None:
    """The volume's number without leading zeros: ``"054"`` and ``"Vol. 54"`` → ``"54"``."""
    match = _FIRST_NUMBER_RE.search(volume)
    return str(int(match.group(0))) if match else None


def _page_number(pages: str) -> str | None:
    """The first page or article number of ``pages``, in lower case without leading zeros:
    ``"666–669"`` → ``"666"``, ``"A1133"`` → ``"a1133"``, ``"061102"`` → ``"61102"``."""
    page = re.sub(r"^(?:pp?\.?|pages?)\s*", "", first_page(pages).lower())
    if not any(char.isdigit() for char in page):
        return None
    prefix = page.rstrip("0123456789")
    if prefix == page:
        return page
    return f"{prefix}{int(page[len(prefix) :])}" if page[len(prefix) :].isdigit() else page
