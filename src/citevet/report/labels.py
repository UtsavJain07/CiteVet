"""The words, symbols and colours every report format uses for verdicts, flags and sources.

Reports lead with what needs fixing, so this module also defines which results need attention
and the order they are listed in. Wording stays factual: a reference is "not found", never
called invented, and a citing sentence whose cited abstract says otherwise is "not supported".
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from citevet.config import SOURCE_LABELS
from citevet.models import (
    AgentStep,
    Attempt,
    AttemptStatus,
    CheckResult,
    ClaimCheck,
    ClaimLabel,
    Flag,
    Issue,
    Reference,
    Report,
    RunStats,
    Severity,
    Verdict,
    Work,
)
from citevet.text import collapse_ws, truncate

__all__ = [
    "CLAIM_LABELS",
    "VERDICT_LABELS",
    "FlagLabel",
    "VerdictLabel",
    "agent_step_text",
    "attempt_text",
    "claim_counts_text",
    "claim_location_text",
    "claim_summary",
    "claims_in_order",
    "claims_note",
    "doi_url",
    "duration_text",
    "evidence_url",
    "flag_counts",
    "flag_labels",
    "issue_text",
    "issues_in_order",
    "line_number",
    "llm_assistance",
    "llm_note",
    "location_text",
    "needs_attention",
    "new_information",
    "ordered",
    "page_number",
    "plural",
    "printable",
    "source_label",
    "title_text",
    "verdict_counts",
    "work_url",
]


@dataclass(frozen=True, slots=True)
class VerdictLabel:
    """How one verdict is shown: ``✓ Verified`` in green."""

    symbol: str
    text: str
    style: str
    """A rich style for terminals."""

    def __str__(self) -> str:
        return f"{self.symbol} {self.text}"


VERDICT_LABELS: dict[Verdict, VerdictLabel] = {
    Verdict.VERIFIED: VerdictLabel("✓", "Verified", "green"),
    Verdict.MISMATCH: VerdictLabel("⚠", "Mismatch", "bold yellow"),
    Verdict.NOT_FOUND: VerdictLabel("✗", "Not found", "bold red"),
    Verdict.CANT_CHECK: VerdictLabel("–", "Can't check", "magenta"),
    Verdict.INCOMPLETE: VerdictLabel("⏸", "Incomplete", "cyan"),
}

CLAIM_LABELS: dict[ClaimLabel, VerdictLabel] = {
    ClaimLabel.SUPPORTED: VerdictLabel("✓", "Supported", "green"),
    ClaimLabel.NOT_SUPPORTED: VerdictLabel("✗", "Not supported", "bold red"),
    ClaimLabel.CANT_TELL: VerdictLabel("?", "Can't tell", "dim"),
}
"""How each claim label is shown: ``✗ Not supported`` in red."""
_CLAIM_RANK = {ClaimLabel.NOT_SUPPORTED: 0, ClaimLabel.SUPPORTED: 1, ClaimLabel.CANT_TELL: 2}
_CLAIM_COUNT_WORDS: dict[ClaimLabel, str] = {
    ClaimLabel.SUPPORTED: "supported",
    ClaimLabel.NOT_SUPPORTED: "not supported",
    ClaimLabel.CANT_TELL: "can't tell",
}

# Problems first, in the order people usually fix them: wrong details, then entries no
# database knows, then entries to re-check later or by hand. Verified entries that are
# retracted or listed twice come right after the entries no database knows.
_RANK = {
    Verdict.MISMATCH: 0,
    Verdict.NOT_FOUND: 1,
    Verdict.INCOMPLETE: 3,
    Verdict.CANT_CHECK: 4,
    Verdict.VERIFIED: 5,
}
_FLAGGED_VERIFIED_RANK = 2
_ATTENTION_FLAGS = frozenset({Flag.RETRACTED, Flag.DUPLICATE})
_FLAG_ORDER = (Flag.RETRACTED, Flag.DUPLICATE, Flag.PUBLISHED_VERSION, Flag.DOI_SUGGESTED)

_COUNT_WORDS: dict[Verdict, tuple[str, str]] = {
    Verdict.MISMATCH: ("mismatch", "mismatches"),
    Verdict.NOT_FOUND: ("not found", "not found"),
    Verdict.INCOMPLETE: ("incomplete", "incomplete"),
    Verdict.CANT_CHECK: ("can't check", "can't check"),
    Verdict.VERIFIED: ("verified", "verified"),
}
_FLAG_COUNT_WORDS: dict[Flag, tuple[str, str]] = {
    Flag.RETRACTED: ("retracted", "retracted"),
    Flag.DUPLICATE: ("duplicate", "duplicates"),
    Flag.PUBLISHED_VERSION: ("published version available", "published versions available"),
    Flag.DOI_SUGGESTED: ("DOI to add", "DOIs to add"),
}
_FLAG_STYLES = {
    Flag.RETRACTED: "bold red",
    Flag.DUPLICATE: "yellow",
    Flag.PUBLISHED_VERSION: "cyan",
    Flag.DOI_SUGGESTED: "cyan",
}
_METHODS = {
    "doi": "DOI lookup",
    "arxiv_id": "id lookup",
    "isbn": "ISBN lookup",
    "search": "search",
    "title": "title search",
}
_STATUSES = {
    AttemptStatus.MATCH: "match",
    AttemptStatus.NO_MATCH: "no match",
    AttemptStatus.ERROR: "failed",
    AttemptStatus.UNAVAILABLE: "unavailable",
}
_FOUND_LIMIT = 80
_ARGUMENT_LIMIT = 80
# C0 controls except tab and newline, DEL, and the C1 range (which includes a one-byte CSI).
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


@dataclass(frozen=True, slots=True)
class FlagLabel:
    """A flag as shown to people, e.g. ``DOI available: 10.1109/cvpr.2016.90``.

    ``target`` is the DOI or entry id the flag points to, when known; ``target_is_doi`` tells
    renderers that can make links to link it.
    """

    flag: Flag
    text: str
    style: str
    target: str | None = None
    target_is_doi: bool = False

    def __str__(self) -> str:
        return f"{self.text} {self.target}" if self.target else self.text


def printable(text: str) -> str:
    """``text`` without control characters other than tab and newline.

    Titles and keys come from other people's files and from remote records; an escape
    sequence among them could clear or retitle the terminal the report is shown in.
    """
    return _CONTROL_RE.sub("", text)


def source_label(name: str) -> str:
    """How reports name a source: ``semanticscholar`` → ``Semantic Scholar``."""
    return SOURCE_LABELS.get(name, name)


def plural(count: int, singular: str, plural_form: str | None = None) -> str:
    """``1 reference``, ``2 references``."""
    word = singular if count == 1 else (plural_form or f"{singular}s")
    return f"{count} {word}"


def duration_text(seconds: float) -> str:
    """How long a run took: ``under 0.1 s``, ``12.3 s``, ``15 min 12 s``."""
    if seconds < 0.1:
        return "under 0.1 s"
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s"


def needs_attention(result: CheckResult) -> bool:
    """Whether a person should look at this entry: any verdict but verified, a verified entry
    that is retracted or repeats another entry, or one whose abstract does not support a
    sentence citing it."""
    return (
        result.verdict is not Verdict.VERIFIED
        or any(flag in _ATTENTION_FLAGS for flag in result.flags)
        or any(claim.label is ClaimLabel.NOT_SUPPORTED for claim in result.claims)
    )


def _rank(result: CheckResult) -> int:
    if result.verdict is Verdict.VERIFIED and needs_attention(result):
        return _FLAGGED_VERIFIED_RANK
    return _RANK.get(result.verdict, len(_RANK))


def ordered(results: Iterable[CheckResult]) -> list[CheckResult]:
    """Results with problems first (mismatch, not found, flagged, incomplete, can't check),
    then verified ones; input order is kept within each group."""
    return sorted(results, key=_rank)


def verdict_counts(report: Report) -> list[tuple[Verdict, str]]:
    """``(verdict, "2 mismatches")`` for every verdict present, problems first."""
    counts = report.counts()
    return [
        (verdict, plural(counts[verdict], *_COUNT_WORDS[verdict]))
        for verdict in sorted(_COUNT_WORDS, key=_RANK.__getitem__)
        if counts.get(verdict)
    ]


def flag_counts(report: Report) -> list[tuple[Flag, str]]:
    """``(flag, "3 DOIs to add")`` for every flag present in the report."""
    found: list[tuple[Flag, str]] = []
    for flag in _FLAG_ORDER:
        count = sum(1 for result in report.results if flag in result.flags)
        if count:
            found.append((flag, plural(count, *_FLAG_COUNT_WORDS[flag])))
    return found


def flag_labels(result: CheckResult) -> list[FlagLabel]:
    """The result's flags, most serious first, each once."""
    present = set(result.flags)
    return [_flag_label(flag, result) for flag in _FLAG_ORDER if flag in present]


def _flag_label(flag: Flag, result: CheckResult) -> FlagLabel:
    style = _FLAG_STYLES[flag]
    if flag is Flag.DUPLICATE:
        if result.duplicate_of:
            return FlagLabel(flag, "Duplicate of", style, result.duplicate_of)
        return FlagLabel(flag, "Duplicate", style)
    if flag is Flag.PUBLISHED_VERSION:
        if result.published_version:
            return FlagLabel(flag, "Published version:", style, result.published_version, True)
        return FlagLabel(flag, "Published version available", style)
    if flag is Flag.DOI_SUGGESTED:
        if result.suggested_doi:
            return FlagLabel(flag, "DOI available:", style, result.suggested_doi, True)
        return FlagLabel(flag, "DOI available", style)
    return FlagLabel(flag, "Retracted", style)


def issues_in_order(issues: Sequence[Issue]) -> list[Issue]:
    """Major issues first; otherwise the order the comparison produced."""
    return sorted(issues, key=lambda issue: issue.severity is not Severity.MAJOR)


def issue_text(issue: Issue) -> str:
    """The issue's message, plus what the record holds when the message does not say it.

    "Title does not match the record" is only useful with the record's title next to it,
    while "Year differs: cited 2015, record 2016" already carries both values.
    """
    message = collapse_ws(issue.message)
    found = collapse_ws(issue.found) if issue.found else ""
    if found and found.casefold() not in message.casefold():
        return f"{message} (record: {truncate(found, _FOUND_LIMIT)})"
    return message


def new_information(issue: Issue, summary: str) -> bool:
    """False when the summary already states this issue, as mismatch summaries do for the
    first major issue."""
    return collapse_ws(issue.message).casefold() not in collapse_ws(summary).casefold()


def evidence_url(result: CheckResult) -> str | None:
    """A link to the record the entry was matched to, for people to check the verdict."""
    if result.match is None:
        return None
    return work_url(result.match.work)


def work_url(work: Work) -> str | None:
    """The record's own link, else its DOI or arXiv page."""
    if work.url:
        return work.url
    if work.doi:
        return doi_url(work.doi)
    if work.arxiv_id:
        return f"https://arxiv.org/abs/{work.arxiv_id}"
    return None


def doi_url(doi: str) -> str:
    """The resolver link for a DOI."""
    return f"https://doi.org/{doi}"


def line_number(reference: Reference) -> int | None:
    """The 1-based line the entry starts on, when known."""
    return reference.location.line if reference.location is not None else None


def page_number(reference: Reference) -> int | None:
    """The 1-based page of a PDF the reference starts on, when known."""
    return reference.location.page if reference.location is not None else None


def location_text(reference: Reference) -> str | None:
    """Where the reference is in the input: ``page 12`` in a PDF, else ``line 42``."""
    page = page_number(reference)
    if page is not None:
        return f"page {page}"
    line = line_number(reference)
    return f"line {line}" if line is not None else None


def llm_assistance(result: CheckResult) -> str | None:
    """What a language model contributed to the result, or ``None`` when it contributed
    nothing: the fields it read from the reference string, the match its searches found."""
    parts: list[str] = []
    if result.reference.parsed_by == "llm":
        parts.append("fields read by a language model")
    if result.match is not None and result.match.method == "agent":
        parts.append("match found by the recovery agent")
    return f"LLM-assisted: {' and '.join(parts)}" if parts else None


_ACTION_TEXTS = {
    "search_title": "search {source} for “{title}”",
    "search_author_year": "search {source} for {surname} {year} “{keywords}”",
    "lookup_doi": "look up DOI {doi}",
    "lookup_arxiv": "look up arXiv {arxiv_id}",
}


def agent_step_text(step: AgentStep, number: int) -> str:
    """One recovery step on one line: ``Recovery 1: search Crossref for “…” → Crossref: 5
    candidates, none accepted``."""
    args = {
        name: truncate(collapse_ws(str(value)), _ARGUMENT_LIMIT)
        for name, value in step.args.items()
        if value is not None
    }
    if "source" in args:
        args["source"] = source_label(args["source"])
    template = _ACTION_TEXTS.get(step.action)
    if step.action == "stop":
        action = f"stop ({args['reason']})" if args.get("reason") else "stop"
    elif template is None:
        action = step.action
    else:
        try:
            action = collapse_ws(template.format_map(_Blank(args)))
        except (KeyError, ValueError):
            action = step.action
    text = f"Recovery {number}: {action}"
    if step.observation_summary and step.action != "stop":
        text += f" → {collapse_ws(step.observation_summary)}"
    return text


class _Blank(dict[str, str]):
    """Format arguments where a missing one is left out."""

    def __missing__(self, key: str) -> str:
        return ""


def llm_note(stats: RunStats) -> str:
    """How much a run used the language model: ``3 LLM calls (4,512 tokens)``, with answers
    taken from the cache and why help stopped, when either happened."""
    text = plural(stats.llm_calls, "LLM call")
    if stats.llm_calls:
        text += f" ({stats.llm_tokens:,} tokens)"
    if stats.llm_cache_hits:
        text += f"; {plural(stats.llm_cache_hits, 'answer')} taken from the cache"
    if stats.llm_unavailable:
        text += f"; language-model help stopped: {collapse_ws(stats.llm_unavailable)}"
    return text


def claims_in_order(claims: Sequence[ClaimCheck]) -> list[ClaimCheck]:
    """Claims not supported first, then supported, then those the abstract cannot tell;
    document order within each."""
    return sorted(claims, key=lambda claim: _CLAIM_RANK.get(claim.label, len(_CLAIM_RANK)))


def claim_counts_text(claims: Sequence[ClaimCheck]) -> str:
    """``3 claims: 1 not supported, 2 supported``: the labels present, most serious first."""
    counts = dict.fromkeys(_CLAIM_RANK, 0)
    for claim in claims:
        counts[claim.label] = counts.get(claim.label, 0) + 1
    parts = [
        f"{counts[label]} {_CLAIM_COUNT_WORDS[label]}" for label in _CLAIM_RANK if counts[label]
    ]
    text = plural(len(claims), "claim")
    return f"{text}: {', '.join(parts)}" if parts else text


def claim_summary(report: Report) -> str | None:
    """``12 claims: 9 supported, 1 not supported, 2 can't tell (1 not judged)``, or ``None``
    when the report holds no claims. Claims no model judged (no abstract, a limit reached)
    count as can't tell, and how many of them there are is added."""
    counts = report.claim_counts()
    total = sum(counts.values())
    if not total:
        return None
    unjudged = sum(1 for result in report.results for claim in result.claims if not claim.model)
    parts = [f"{counts[label]} {_CLAIM_COUNT_WORDS[label]}" for label in _CLAIM_COUNT_WORDS]
    if unjudged:
        parts[-1] += f" ({unjudged} not judged)"
    return f"{plural(total, 'claim')}: {', '.join(parts)}"


def claim_location_text(claim: ClaimCheck) -> str | None:
    """Where the citing sentence is: ``intro.tex:42`` in a LaTeX source, ``page 3`` in a PDF."""
    location = claim.location
    if location is None:
        return None
    if location.page is not None:
        return f"page {location.page}"
    if location.file and location.line is not None:
        return f"{location.file}:{location.line}"
    if location.line is not None:
        return f"line {location.line}"
    return location.file


def claims_note(stats: RunStats) -> str:
    """How the claim check went: ``12 claims, 10 judged in 4 LLM calls (5,321 tokens)``, with
    answers taken from the cache, sentences left out by the limit and why judging stopped,
    when any of these happened."""
    text = f"{plural(stats.claims, 'claim')}, {stats.claims_judged} judged in "
    text += plural(stats.claim_llm_calls, "LLM call")
    if stats.claim_llm_calls:
        text += f" ({stats.claim_llm_tokens:,} tokens)"
    if stats.claim_llm_cache_hits:
        text += f"; {plural(stats.claim_llm_cache_hits, 'answer')} taken from the cache"
    if stats.claims_left_out:
        text += (
            f"; {plural(stats.claims_left_out, 'citing sentence')} left out by the "
            "per-document limit"
        )
    if stats.claims_unavailable:
        text += f"; judging stopped: {collapse_ws(stats.claims_unavailable)}"
    return text


def title_text(reference: Reference, limit: int = 90) -> str | None:
    """The cited title, shortened for display.

    References typed as plain text have no separate title, so their whole string stands in;
    a BibTeX entry without a title shows nothing rather than its source code.
    """
    if reference.title:
        text = collapse_ws(reference.title)
    elif reference.key is None and reference.raw:
        text = collapse_ws(reference.raw)
    else:
        return None
    return truncate(text, limit) if text else None


def attempt_text(attempt: Attempt) -> str:
    """One line per source request, e.g. ``OpenAlex search: unavailable (daily budget used up)``."""
    method = _METHODS.get(attempt.method, attempt.method)
    text = (
        f"{source_label(attempt.source)} {method}: {_STATUSES.get(attempt.status, attempt.status)}"
    )
    if attempt.detail:
        text += f" ({collapse_ws(attempt.detail)})"
    extras: list[str] = []
    if attempt.candidates:
        extras.append(plural(attempt.candidates, "candidate"))
    if attempt.cached:
        extras.append("cached")
    elif attempt.elapsed_ms:
        extras.append(f"{attempt.elapsed_ms} ms")
    return f"{text}, {', '.join(extras)}" if extras else text
