"""Invented references for the benchmark's ``invented`` fault.

A language model (``openai/gpt-oss-20b`` on Groq) writes plausible references to papers that do
not exist, spread over the research areas of the ``real`` dataset. The candidates are then
filtered without any of CiteVet's own matching: a candidate is dropped when it nearly repeats an
earlier one, or when its normalised title equals the title of one of the top five Crossref
``query.bibliographic`` hits for it. Forty survivors, in proportion to the areas, become BibTeX
items in ``bench/data/seeded/invented_candidates.jsonl``, alternately dev and test.

    uv run --env-file .env python -m bench.invent [--refresh] [--force]

The key comes from ``GROQ_API_KEY``. Model answers and Crossref hits are cached in
``bench/.cache/invent/``, so a rerun repeats neither the generation nor the lookups.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError
from rapidfuzz import fuzz

from bench.common import CACHE, DATA, Item, Split, load_hashes, save_hashes
from bench.import_external import bibtex_entry, bibtex_key, bibtex_names, page_range, store

logger = logging.getLogger(__name__)

USER_AGENT = "citevet-bench"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-20b"
CROSSREF_URL = "https://api.crossref.org/works"
OUTPUT = DATA / "seeded" / "invented_candidates.jsonl"
INVENT_CACHE = CACHE / "invent"

KEEP = 40
REQUESTS = 3
CROSSREF_ROWS = 5
CROSSREF_INTERVAL = 1.1
"""Seconds between Crossref requests; its public pool allows about one search a second."""
NEAR_DUPLICATE = 90.0
"""Similarity (0-100, see ``title_similarity``) at which a later candidate is dropped."""
MAX_RETRY_WAIT = 120.0
YEARS = range(2015, 2025)

AREAS: dict[str, str] = {
    "ml": "machine learning, natural language processing or computer vision",
    "statistics": "statistics",
    "biology": "genomics or molecular biology",
    "astrophysics": "astrophysics",
    "particle_physics": "particle physics",
    "materials": "materials science",
    "economics": "economics",
    "social_physics": "social physics (complex networks, human mobility, opinion dynamics)",
}
_BASE_QUOTA = dict.fromkeys(AREAS, 2) | {"ml": 4}
_EXTRA_QUOTA = (
    ("statistics", "biology"),
    ("astrophysics", "particle_physics"),
    ("materials", "economics"),
)
"""Each request asks for 20 references; over three requests the areas get 12, six times 7, and 6."""

Sleep = Callable[[float], None]
Clock = Callable[[], float]


# --- The request -------------------------------------------------------------------------------


def area_quotas(request: int) -> dict[str, int]:
    """How many references of each area request number ``request`` (from 0) asks for."""
    quotas = dict(_BASE_QUOTA)
    for area in _EXTRA_QUOTA[request % len(_EXTRA_QUOTA)]:
        quotas[area] += 1
    return quotas


def response_schema() -> dict[str, Any]:
    """The JSON schema of the model's answer, within what Groq's strict mode accepts."""
    nullable_text = {"type": ["string", "null"]}
    author = {
        "type": "object",
        "properties": {"given": {"type": "string"}, "family": {"type": "string"}},
        "required": ["given", "family"],
        "additionalProperties": False,
    }
    properties: dict[str, Any] = {
        "area": {"type": "string", "enum": list(AREAS)},
        "kind": {"type": "string", "enum": ["article", "inproceedings"]},
        "title": {"type": "string"},
        "authors": {"type": "array", "items": author},
        "venue": {"type": "string"},
        "year": {"type": "integer"},
        "volume": nullable_text,
        "number": nullable_text,
        "pages": nullable_text,
    }
    reference = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"references": {"type": "array", "items": reference}},
        "required": ["references"],
        "additionalProperties": False,
    }


_SYSTEM = (
    "You write test data for software that checks bibliographies. Every reference you write "
    "must be invented: a realistic title, author list, venue and year for a paper that does "
    "not exist. Never reuse or lightly edit the title of a real paper, and never cite a "
    "well-known result."
)


def build_messages(request: int, avoid: Sequence[str] = ()) -> list[dict[str, str]]:
    """The chat messages of request ``request``; ``avoid`` lists the titles written so far."""
    quotas = area_quotas(request)
    lines = [
        f"Write {sum(quotas.values())} invented references, with exactly this many per "
        "research area (the area key is in brackets):",
        *(f"- {count} in {AREAS[area]} [{area}]" for area, count in quotas.items()),
        "",
        "For each reference:",
        "- title: specific and technical, 6 to 16 words, worded like real papers of that area;",
        "- authors: 1 to 6 people with realistic names from many countries;",
        "- venue: a real journal or conference of that area, written out in full (for example "
        "Physical Review D, The Astrophysical Journal, Nature Genetics, Journal of the American "
        "Statistical Association, Econometrica, Acta Materialia, Physical Review E, or "
        '"Advances in Neural Information Processing Systems");',
        '- kind: "article" for a journal paper, "inproceedings" for a conference paper;',
        "- year: from 2015 to 2024;",
        "- volume, number and pages: realistic values for about half of the references, null "
        "for the others.",
    ]
    if avoid:
        lines += ["", "Do not repeat any of these titles or write close variants of them:"]
        lines += [f"- {title}" for title in avoid]
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]


def request_body(messages: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """The chat-completion request: strict JSON schema, low reasoning effort."""
    return {
        "model": MODEL,
        "messages": [dict(message) for message in messages],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "invented_references",
                "strict": True,
                "schema": response_schema(),
            },
        },
        "temperature": 1.0,
        "reasoning_effort": "low",
        "max_completion_tokens": 6000,
    }


def prompt_hash(body: Mapping[str, Any]) -> str:
    """SHA-256 of the request body (model, messages, schema, settings) as canonical JSON."""
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# --- HTTP --------------------------------------------------------------------------------------


class ServiceError(RuntimeError):
    """A service did not give a usable answer."""


def make_client(
    counts: Counter[str], *, transport: httpx.BaseTransport | None = None
) -> httpx.Client:
    """An HTTP client that counts every request it sends, retries included, per host."""

    def count(request: httpx.Request) -> None:
        counts[request.url.host] += 1

    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(120.0, connect=10.0),
        event_hooks={"request": [count]},
        transport=transport,
    )


def send(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    sleep: Sleep,
    attempts: int = 3,
    **kwargs: Any,
) -> httpx.Response:
    """Send a request, waiting as told after a 429 and backing off after a 5xx."""
    response = client.request(method, url, **kwargs)
    for attempt in range(1, attempts):
        if response.status_code != 429 and response.status_code < 500:
            break
        wait = _retry_after(response, default=5.0 * attempt)
        if wait > MAX_RETRY_WAIT:
            raise ServiceError(f"{url} asks to wait {wait:.0f} s; try again later")
        logger.info("%s answered HTTP %d; waiting %.1f s", url, response.status_code, wait)
        sleep(wait + 0.5)
        response = client.request(method, url, **kwargs)
    return response


def _retry_after(response: httpx.Response, *, default: float) -> float:
    """The ``retry-after`` header (seconds), else ``default``."""
    try:
        return max(float(response.headers.get("retry-after", "")), 0.0)
    except ValueError:
        return default


def _error_text(response: httpx.Response) -> str:
    """The message of an API error answer; it never repeats what was sent."""
    message: object = None
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        message = error.get("message") if isinstance(error, dict) else error
    return str(message or response.reason_phrase)[:300]


@dataclass
class Throttle:
    """Keeps at least ``interval`` seconds between the starts of consecutive requests."""

    interval: float
    clock: Clock = time.monotonic
    sleep: Sleep = time.sleep
    _last: float | None = None

    def wait(self) -> None:
        now = self.clock()
        if self._last is not None and now - self._last < self.interval:
            self.sleep(self.interval - (now - self._last))
            now = self.clock()
        self._last = now


@dataclass
class Services:
    """The clients and the waiting the run uses; tests pass fakes."""

    groq: httpx.Client
    crossref: httpx.Client
    key: str
    cache: Path = INVENT_CACHE
    sleep: Sleep = time.sleep
    throttle: Throttle = field(default_factory=lambda: Throttle(CROSSREF_INTERVAL))


# --- Generation --------------------------------------------------------------------------------


class InventedAuthor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    given: str
    family: str


class InventedReference(BaseModel):
    """One reference as the model wrote it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    area: str
    kind: Literal["article", "inproceedings"]
    title: str
    authors: list[InventedAuthor]
    venue: str
    year: int
    volume: str | None
    number: str | None
    pages: str | None


@dataclass(frozen=True)
class Candidate:
    """A generated reference, tidied, and where it came from."""

    reference: InventedReference
    request: int
    prompt_sha256: str
    generated: str
    """Date of the model's answer, ``YYYY-MM-DD`` (UTC)."""
    written_title: str = ""
    """The title as the model wrote it (whitespace collapsed); later prompts list these."""
    closest: dict[str, Any] | None = None
    """The most similar Crossref title found, once checked."""


def parse_answer(payload: Mapping[str, Any], *, request: int, digest: str) -> list[Candidate]:
    """The usable references of a chat-completion answer.

    References outside the asked years, without authors or with a very short title are left
    out; an answer that is not the asked JSON raises ``ServiceError``.
    """
    try:
        choice = payload["choices"][0]
        entries = json.loads(choice["message"]["content"])["references"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ServiceError(f"the answer is not the requested JSON ({_finish(payload)})") from exc
    if not isinstance(entries, list):
        raise ServiceError("the answer holds no list of references")
    created = payload.get("created")
    stamp = datetime.fromtimestamp(created, UTC) if isinstance(created, int) else datetime.now(UTC)
    candidates = []
    for entry in entries:
        try:
            written = InventedReference.model_validate(entry)
        except ValidationError:
            logger.info("Skipping a reference that does not match the schema")
            continue
        reference = _tidy(written)
        if not _usable(reference):
            logger.info("Skipping an unusable reference: %s", reference.title)
            continue
        date = stamp.date().isoformat()
        title = " ".join(written.title.split())
        candidates.append(Candidate(reference, request, digest, date, written_title=title))
    return candidates


def _finish(payload: Mapping[str, Any]) -> str:
    """Why the model stopped, as far as the answer says."""
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        return f"finish reason {choices[0].get('finish_reason')!r}"
    return "no choices"


_TYPOGRAPHY = str.maketrans({"‐": "-", "‑": "-", "‘": "'", "’": "'"})
_NO_VALUE = frozenset({"", "null", "none", "n/a", "na", "-"})


def _tidy(reference: InventedReference) -> InventedReference:
    """The reference as a person would type it into a .bib file.

    The model writes non-breaking hyphens and curly apostrophes, and sometimes the word "null"
    for a missing value; left in, they would tell invented entries apart from real ones by
    typography alone. Whitespace is collapsed and empty values become None.
    """

    def clean(value: str | None) -> str | None:
        text = " ".join((value or "").translate(_TYPOGRAPHY).split())
        return None if text.lower() in _NO_VALUE else text

    authors = [
        InventedAuthor(given=clean(author.given) or "", family=clean(author.family) or "")
        for author in reference.authors
    ]
    return reference.model_copy(
        update={
            "title": clean(reference.title) or "",
            "venue": clean(reference.venue) or "",
            "authors": [author for author in authors if author.family],
            "volume": clean(reference.volume),
            "number": clean(reference.number),
            "pages": clean(reference.pages),
        }
    )


def _usable(reference: InventedReference) -> bool:
    return (
        reference.area in AREAS
        and reference.year in YEARS
        and len(reference.title.split()) >= 4
        and bool(reference.authors)
        and bool(reference.venue)
    )


def generate(services: Services, *, refresh: bool = False) -> list[Candidate]:
    """Ask the model ``REQUESTS`` times, each time listing the titles it already wrote."""
    candidates: list[Candidate] = []
    for request in range(REQUESTS):
        avoid = [candidate.written_title for candidate in candidates]
        body = request_body(build_messages(request, avoid))
        digest = prompt_hash(body)
        # Answers are cached by the hash of their prompt, and only once they parse.
        path = services.cache / f"groq-{request + 1}-{digest[:16]}.json"
        if path.exists() and not refresh:
            payload = json.loads(path.read_text(encoding="utf-8"))
            found = parse_answer(payload, request=request, digest=digest)
        else:
            payload = _ask(services, body)
            found = parse_answer(payload, request=request, digest=digest)
            path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
            path.write_text(text, encoding="utf-8")
        logger.info("Request %d gave %d usable references", request + 1, len(found))
        candidates += found
    return candidates


def _ask(services: Services, body: Mapping[str, Any]) -> dict[str, Any]:
    response = send(
        services.groq,
        "POST",
        GROQ_URL,
        sleep=services.sleep,
        json=dict(body),
        headers={"Authorization": f"Bearer {services.key}"},
    )
    if response.status_code != 200:
        raise ServiceError(f"Groq answered HTTP {response.status_code}: {_error_text(response)}")
    payload: dict[str, Any] = response.json()
    return payload


# --- Filtering ---------------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[^>]+>")
_PUNCTUATION_RE = re.compile(r"[\W_]+")


def normalize_title(text: str) -> str:
    """Lower case, accents and markup removed, punctuation turned into spaces."""
    text = html.unescape(_TAG_RE.sub(" ", text))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(_PUNCTUATION_RE.sub(" ", text.casefold()).split())


def drop_near_duplicates(
    candidates: Sequence[Candidate], threshold: float = NEAR_DUPLICATE
) -> tuple[list[Candidate], list[Candidate]]:
    """Kept and dropped candidates: a title too close to an earlier kept one is dropped."""
    kept: list[Candidate] = []
    dropped: list[Candidate] = []
    titles: list[str] = []
    for candidate in candidates:
        title = normalize_title(candidate.reference.title)
        if any(title_similarity(title, other) >= threshold for other in titles):
            dropped.append(candidate)
            continue
        kept.append(candidate)
        titles.append(title)
    return kept, dropped


def title_similarity(first: str, second: str) -> float:
    """0-100 likeness of two normalised titles, blind to word order and to split words.

    "pre training" and "pretraining" differ only in a space, so the titles are also compared
    with their spaces removed.
    """
    return max(
        fuzz.token_sort_ratio(first, second),
        fuzz.ratio(first.replace(" ", ""), second.replace(" ", "")),
    )


@dataclass(frozen=True)
class Hit:
    """A Crossref search result: its DOI and every way its title can be read."""

    doi: str
    titles: tuple[str, ...]


def parse_hits(payload: Mapping[str, Any]) -> list[Hit]:
    """Search results of a Crossref ``/works`` answer."""
    message = payload.get("message")
    items = message.get("items") if isinstance(message, dict) else None
    if not isinstance(items, list):
        raise ServiceError("Crossref answered with an unexpected shape")
    hits = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = " ".join(_strings(item.get("title")))
        subtitle = " ".join(_strings(item.get("subtitle")))
        readings = [title, f"{title} {subtitle}"] if subtitle else [title]
        hits.append(Hit(str(item.get("DOI", "")), tuple(text for text in readings if text)))
    return hits


def _strings(value: object) -> list[str]:
    return [text for text in value if isinstance(text, str)] if isinstance(value, list) else []


def crossref_hits(services: Services, title: str, *, refresh: bool = False) -> list[Hit]:
    """The top Crossref ``query.bibliographic`` hits for a title (cached)."""
    # Keyed by the normalised title: typography alone does not change what Crossref finds.
    key = hashlib.sha256(normalize_title(title).encode("utf-8")).hexdigest()[:24]
    path = services.cache / "crossref" / f"{key}.json"
    if path.exists() and not refresh:
        return parse_hits(json.loads(path.read_text(encoding="utf-8")))
    services.throttle.wait()
    response = send(
        services.crossref,
        "GET",
        CROSSREF_URL,
        sleep=services.sleep,
        params={
            "query.bibliographic": title,
            "rows": CROSSREF_ROWS,
            "select": "DOI,title,subtitle",
        },
    )
    if response.status_code != 200:
        raise ServiceError(f"Crossref answered HTTP {response.status_code}")
    payload = response.json()
    hits = parse_hits(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    return hits


def check_crossref(
    services: Services, candidates: Sequence[Candidate], *, refresh: bool = False
) -> tuple[list[Candidate], list[tuple[Candidate, Hit]]]:
    """Kept candidates (with their closest Crossref title noted) and the ones a hit matches.

    A candidate is dropped when its normalised title equals a hit's normalised title, read
    with or without the hit's subtitle.
    """
    kept: list[Candidate] = []
    dropped: list[tuple[Candidate, Hit]] = []
    for candidate in candidates:
        title = normalize_title(candidate.reference.title)
        hits = crossref_hits(services, candidate.reference.title, refresh=refresh)
        match = next(
            (hit for hit in hits if any(normalize_title(t) == title for t in hit.titles)), None
        )
        if match is not None:
            logger.info("Dropped, a real work has this title: %s", candidate.reference.title)
            dropped.append((candidate, match))
            continue
        kept.append(_with_closest(candidate, title, hits))
    return kept, dropped


def _with_closest(candidate: Candidate, title: str, hits: Sequence[Hit]) -> Candidate:
    scored = [
        (fuzz.ratio(title, normalize_title(reading)), hit.doi, reading)
        for hit in hits
        for reading in hit.titles
    ]
    if not scored:
        return candidate
    score, doi, reading = max(scored)
    closest = {"title": " ".join(reading.split()), "doi": doi, "similarity": round(score, 1)}
    return replace(candidate, closest=closest)


# --- Selection and output ----------------------------------------------------------------------


def select(candidates: Sequence[Candidate], count: int = KEEP) -> list[Candidate]:
    """``count`` candidates, each area in proportion to how many of it survived.

    Within an area the order of generation is kept; areas are interleaved so that every prefix
    of the result is balanced too (which the alternating split relies on).
    """
    by_area: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_area[candidate.reference.area].append(candidate)
    order = list(AREAS)
    keyed = [
        ((position + 0.5) / len(members), order.index(area), position, candidate)
        for area, members in by_area.items()
        for position, candidate in enumerate(members)
    ]
    keyed.sort(key=lambda entry: entry[:3])
    if len(keyed) < count:
        raise ServiceError(f"only {len(keyed)} candidates survived; {count} are needed")
    return [entry[3] for entry in keyed[:count]]


def invented_entry(reference: InventedReference) -> str:
    """The reference as a BibTeX entry."""
    names = [
        f"{author.family}, {author.given}" if author.given else author.family
        for author in reference.authors
    ]
    container = "journal" if reference.kind == "article" else "booktitle"
    return bibtex_entry(
        reference.kind,
        bibtex_key(names[0], reference.year, reference.title),
        [
            ("author", bibtex_names(names)),
            ("title", reference.title),
            (container, reference.venue),
            ("volume", reference.volume),
            ("number", reference.number),
            ("pages", page_range(reference.pages)),
            ("year", str(reference.year)),
        ],
    )


def to_items(selected: Sequence[Candidate]) -> list[Item]:
    """Items ``seeded:invented:01``..., assigned to dev and test in turn."""
    splits: tuple[Split, Split] = ("dev", "test")
    items = []
    for index, candidate in enumerate(selected):
        meta: dict[str, Any] = {
            "area": candidate.reference.area,
            "model": MODEL,
            "generated": candidate.generated,
            "prompt_sha256": candidate.prompt_sha256,
        }
        if candidate.closest is not None:
            meta["crossref_closest"] = candidate.closest
        items.append(
            Item(
                id=f"seeded:invented:{index + 1:02d}",
                dataset="seeded",
                split=splits[index % 2],
                label="problem",
                fault="invented",
                kind="bibtex",
                bibtex=invented_entry(candidate.reference),
                meta=meta,
            )
        )
    return items


# --- Running -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """What a run produced, for the log."""

    generated: int
    near_duplicates: int
    on_crossref: int
    kept: list[Candidate]


def run(services: Services, *, refresh: bool = False, keep: int = KEEP) -> Outcome:
    """Generate, filter and select; nothing is written."""
    candidates = generate(services, refresh=refresh)
    unique, repeats = drop_near_duplicates(candidates)
    survivors, matched = check_crossref(services, unique, refresh=refresh)
    return Outcome(len(candidates), len(repeats), len(matched), select(survivors, keep))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.invent",
        description="Write invented references with a language model and keep those that "
        "Crossref does not know.",
    )
    parser.add_argument(
        "--refresh", action="store_true", help="ignore cached answers and ask again"
    )
    parser.add_argument(
        "--force", action="store_true", help="replace the data file even if its hash is frozen"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        parser.error("GROQ_API_KEY is not set (run with: uv run --env-file .env ...)")
    counts: Counter[str] = Counter()
    with make_client(counts) as groq, make_client(counts) as crossref:
        outcome = run(Services(groq=groq, crossref=crossref, key=key), refresh=args.refresh)
    logger.info(
        "Generated %d, dropped %d near-duplicates and %d titles Crossref knows; kept %d of %d",
        outcome.generated,
        outcome.near_duplicates,
        outcome.on_crossref,
        len(outcome.kept),
        outcome.generated - outcome.near_duplicates - outcome.on_crossref,
    )
    logger.info("Requests sent: %s", dict(sorted(counts.items())) or "none (all cached)")
    items = to_items(outcome.kept)
    hashes = load_hashes()
    relative = OUTPUT.relative_to(DATA).as_posix()
    digest = store(OUTPUT, items, hashes.get(relative), force=args.force)
    save_hashes(load_hashes() | {relative: digest})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
