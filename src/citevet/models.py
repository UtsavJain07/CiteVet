"""Data models shared by every part of CiteVet.

A run turns each input entry into a :class:`Reference`, looks it up in scholarly sources (each
answer is a :class:`Work`), and records the outcome as a :class:`CheckResult`. A :class:`Report`
holds the results of one run and is what the JSON output serialises.
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION: Literal["1"] = "1"


class Verdict(StrEnum):
    """The outcome for one reference."""

    VERIFIED = "verified"
    """A record matches the title, authors and year. Minor notes are allowed."""
    MISMATCH = "mismatch"
    """A real work matches, but at least one field has a major issue."""
    NOT_FOUND = "not_found"
    """Every applicable source answered and none holds a matching record."""
    CANT_CHECK = "cant_check"
    """Outside database coverage (web page, software, standard, patent) or too little to search."""
    INCOMPLETE = "incomplete"
    """No match, and at least one applicable source could not be reached."""


class Flag(StrEnum):
    """Extra signals that can appear with any verdict."""

    RETRACTED = "retracted"
    DUPLICATE = "duplicate"
    PUBLISHED_VERSION = "published_version"
    DOI_SUGGESTED = "doi_suggested"


class Severity(StrEnum):
    MAJOR = "major"
    MINOR = "minor"


class FieldName(StrEnum):
    TITLE = "title"
    AUTHORS = "authors"
    YEAR = "year"
    VENUE = "venue"
    DOI = "doi"
    ARXIV_ID = "arxiv_id"
    ISBN = "isbn"
    VOLUME = "volume"
    PAGES = "pages"


class AttemptStatus(StrEnum):
    """What happened when one source was asked about one reference."""

    MATCH = "match"
    """The source returned a record that passed verification."""
    NO_MATCH = "no_match"
    """The source answered, but nothing it returned matches (includes HTTP 404)."""
    ERROR = "error"
    """The request failed after retries: timeout, 5xx, or rate limiting."""
    UNAVAILABLE = "unavailable"
    """The source could not be used: bot check, circuit open, offline cache miss, quota, bad key."""


class WorkType(StrEnum):
    ARTICLE = "article"
    PROCEEDINGS = "proceedings"
    PREPRINT = "preprint"
    BOOK = "book"
    CHAPTER = "chapter"
    THESIS = "thesis"
    REPORT = "report"
    DATASET = "dataset"
    SOFTWARE = "software"
    OTHER = "other"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Author(BaseModel):
    """One person or organisation. ``family`` holds the whole name for organisations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    family: str
    given: str | None = None

    def __str__(self) -> str:
        return f"{self.given} {self.family}" if self.given else self.family


class Location(_Model):
    """Where an entry sits in the input, for annotations and error messages (1-based lines)."""

    file: str | None = None
    line: int | None = None
    end_line: int | None = None
    page: int | None = None


class Reference(_Model):
    """One entry from the user's input, with LaTeX already converted to Unicode."""

    id: str
    """Unique within a run: the BibTeX key (suffixed ``#2``, ``#3`` for repeats) or ``ref-<n>``."""
    index: int
    """0-based position in the input."""
    raw: str
    """The entry as written: BibTeX source for .bib files, the printed string for text and PDFs.
    Fields holding only local file paths or private notes (``file``, ``annote``...) are cut out."""
    key: str | None = None
    entry_type: str | None = None
    """Lower-case BibTeX entry type such as ``article`` or ``inproceedings``."""
    title: str | None = None
    authors: list[Author] = Field(default_factory=list)
    authors_truncated: bool = False
    """True when the author list ends with "and others" or "et al."."""
    year: int | None = None
    venue: str | None = None
    """Journal, proceedings title, or other container."""
    publisher: str | None = None
    volume: str | None = None
    issue: str | None = None
    pages: str | None = None
    doi: str | None = None
    """Normalised: lower-case, no resolver prefix, e.g. ``10.1038/nature14539``."""
    arxiv_id: str | None = None
    """Normalised, without version: ``1706.03762`` or ``hep-th/9901001``."""
    isbn: str | None = None
    """ISBN-13 digits only."""
    url: str | None = None
    fields: dict[str, str] = Field(default_factory=dict)
    """The BibTeX fields (lower-case names) after LaTeX decoding, without local-only ones."""
    location: Location | None = None
    parsed_by: Literal["rules", "llm"] | None = None
    """For a reference taken from text: what read its title, authors, year and venue out of
    the printed string, the rules parser or a language model. ``None`` for BibTeX entries and
    for strings that are searched as printed."""


class Work(_Model):
    """A record returned by a scholarly source, normalised to one shape."""

    source: str
    """Name of the source that returned it, e.g. ``crossref``."""
    id: str
    """The source's own identifier: DOI, OpenAlex W-id, Semantic Scholar paperId, arXiv id..."""
    url: str | None = None
    """Evidence link a person can open."""
    title: str | None = None
    subtitle: str | None = None
    authors: list[Author] = Field(default_factory=list)
    year: int | None = None
    """The year a citation would normally use (issued / first published)."""
    years: list[int] = Field(default_factory=list)
    """Every year known for this record: issued, online, print, posted, each edition."""
    venue: str | None = None
    publisher: str | None = None
    volume: str | None = None
    issue: str | None = None
    pages: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    isbns: list[str] = Field(default_factory=list)
    type: WorkType = WorkType.OTHER
    is_retracted: bool = False
    published_doi: str | None = None
    """For a preprint: the DOI of its version of record, when the source knows it."""
    cited_by: int | None = None
    abstract: str | None = None

    @property
    def full_title(self) -> str | None:
        """Title and subtitle joined the way citations usually print them."""
        if self.title and self.subtitle:
            return f"{self.title}: {self.subtitle}"
        return self.title


class Attempt(_Model):
    """One question to one source about one reference."""

    source: str
    method: str
    """``doi``, ``arxiv_id``, ``isbn``, ``search`` or ``title``."""
    status: AttemptStatus
    query: str | None = None
    candidates: int = 0
    detail: str | None = None
    cached: bool = False
    elapsed_ms: int = 0


class Issue(_Model):
    """A difference between the cited entry and the matched record."""

    field: FieldName
    severity: Severity
    message: str
    cited: str | None = None
    found: str | None = None


class Match(_Model):
    """The record accepted as the cited work, and why."""

    work: Work
    method: str
    """How it was found: ``doi``, ``arxiv_id``, ``isbn``, ``search`` or ``title``, or ``agent``
    when the recovery agent's searches found it."""
    title_score: float
    """0-100 similarity between the cited title (or raw string) and the record's title."""
    author_match: bool
    """Whether the record's first author appears among the cited authors."""


class AgentStep(_Model):
    """One step of the recovery agent: the action the language model chose and what it found.

    The model only picks the action. CiteVet runs it against the scholarly sources, and a record
    becomes the match only when it passes the same verification as every other candidate.
    """

    action: str
    """``search_title``, ``search_author_year``, ``lookup_doi``, ``lookup_arxiv`` or ``stop``."""
    args: dict[str, str | int | None] = Field(default_factory=dict)
    """The arguments chosen for the action: ``source``, ``title``, ``surname``, ``year``,
    ``keywords``, ``doi``, ``arxiv_id``, or the ``reason`` for stopping."""
    observation_summary: str = ""
    """What running the action found, in one line."""
    accepted: bool = False
    """Whether a record found by this step passed verification and became the match."""


class ClaimLabel(StrEnum):
    """Whether the abstract of a cited paper supports a sentence that cites it."""

    SUPPORTED = "supported"
    """The abstract states or clearly implies what the sentence says about the paper."""
    NOT_SUPPORTED = "not_supported"
    """The abstract says something that contradicts the sentence."""
    CANT_TELL = "cant_tell"
    """The abstract does not address the sentence, there is no abstract, or the sentence was
    not judged. Expected for most sentences: abstracts leave out most details."""


class ClaimCheck(_Model):
    """One citing sentence, checked against the abstract of the reference it cites."""

    sentence: str
    """The citing sentence as plain text, as it was judged."""
    location: Location | None = None
    """Where the citation is: the file (relative to the main ``.tex`` file's folder) and line
    of a LaTeX source, or the page of a PDF. The first place, when the sentence recurs."""
    label: ClaimLabel
    quote: str | None = None
    """The span of the abstract the label rests on, exactly as the abstract writes it."""
    reason: str
    """One sentence: why the label, or why the sentence could not be judged."""
    model: str | None = None
    """The language model that judged the sentence; ``None`` when none did (no abstract, a
    limit reached, the model unavailable)."""


class CheckResult(_Model):
    reference: Reference
    verdict: Verdict
    summary: str
    """One plain sentence explaining the verdict."""
    match: Match | None = None
    issues: list[Issue] = Field(default_factory=list)
    flags: list[Flag] = Field(default_factory=list)
    attempts: list[Attempt] = Field(default_factory=list)
    suggested_doi: str | None = None
    published_version: str | None = None
    """DOI of the version of record when the cited item is a preprint that has one."""
    duplicate_of: str | None = None
    """``Reference.id`` of an earlier entry that points to the same work."""
    agent_trace: list[AgentStep] = Field(default_factory=list)
    """The recovery agent's steps, when language-model help is on and the lookups found no
    match; empty otherwise."""
    claims: list[ClaimCheck] = Field(default_factory=list)
    """The sentences citing this reference, checked against its abstract, in document order.
    Empty unless the claim check is on and the reference has a verified or mismatched match."""

    @property
    def major_issues(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity is Severity.MAJOR]

    def fails(self, fail_on: Collection[str]) -> bool:
        """True if the verdict, any flag or any claim's label is in ``fail_on`` (values such
        as ``not_found`` or ``not_supported``)."""
        return self.entry_fails(fail_on) or bool(self.failing_claims(fail_on))

    def entry_fails(self, fail_on: Collection[str]) -> bool:
        """True if the verdict or any flag is in ``fail_on``, whatever the claims say."""
        return self.verdict.value in fail_on or any(flag.value in fail_on for flag in self.flags)

    def failing_claims(self, fail_on: Collection[str]) -> list[ClaimCheck]:
        """The claims whose label is in ``fail_on``."""
        return [claim for claim in self.claims if claim.label.value in fail_on]


class SourceStats(_Model):
    requests: int = 0
    """Network requests sent (cache hits not included)."""
    cache_hits: int = 0
    errors: int = 0
    unavailable: str | None = None
    """Why the source was unavailable during the run, if it was."""


class RunStats(_Model):
    references: int = 0
    seconds: float = 0.0
    sources: dict[str, SourceStats] = Field(default_factory=dict)
    llm_calls: int = 0
    """Requests sent to the language model (answers taken from its cache not included)."""
    llm_tokens: int = 0
    """Prompt and answer tokens those requests used, the model's reasoning included."""
    llm_cache_hits: int = 0
    """Language-model answers taken from the cache instead of being asked for again."""
    llm_unavailable: str | None = None
    """Why language-model help stopped during the run, if it did."""
    claims: int = 0
    """Citing sentences checked against cited abstracts; a sentence that cites several
    references counts once for each."""
    claims_judged: int = 0
    """Of those, the sentences a language model judged. The others had no abstract, or were
    not judged because a limit was reached or the model was unavailable."""
    claims_left_out: int = 0
    """Citing sentences of matched references left unchecked by the per-document limit."""
    claim_llm_calls: int = 0
    """Requests the claim check sent to the language model (cached answers not included).
    Counted apart from :attr:`llm_calls`."""
    claim_llm_tokens: int = 0
    """Prompt and answer tokens those requests used, the model's reasoning included."""
    claim_llm_cache_hits: int = 0
    """Claim verdicts taken from the language-model cache instead of being asked for again."""
    claims_unavailable: str | None = None
    """Why the claim check stopped judging during the run, if it did."""


class Report(_Model):
    schema_version: Literal["1"] = SCHEMA_VERSION
    tool: Literal["citevet"] = "citevet"
    version: str
    created_at: datetime
    input: str | None = None
    """File name of the input (never a full path)."""
    results: list[CheckResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    """Problems reading the input, e.g. an entry that could not be parsed (with its line)."""
    stats: RunStats = Field(default_factory=RunStats)

    def counts(self) -> dict[Verdict, int]:
        """Number of results per verdict, with every verdict present."""
        totals = dict.fromkeys(Verdict, 0)
        for result in self.results:
            totals[result.verdict] += 1
        return totals

    def failing(self, fail_on: Collection[str]) -> list[CheckResult]:
        return [result for result in self.results if result.fails(fail_on)]

    def claim_counts(self) -> dict[ClaimLabel, int]:
        """Number of checked claims per label, with every label present."""
        totals = dict.fromkeys(ClaimLabel, 0)
        for result in self.results:
            for claim in result.claims:
                totals[claim.label] += 1
        return totals
