"""Import the labelled claim-support datasets that evaluate the claim check.

    uv run python -m bench.import_claims [--only scifact|citation_integrity] [--force]

Two public datasets, each downloaded once into ``bench/.cache/claims/`` at a pinned revision and
checked against the SHA-256 recorded here:

- **SciFact** (Wadden et al., 2020): claims written by experts from citing sentences, each paired
  with an abstract it cites and labelled SUPPORT, CONTRADICT or neither, judged from the abstract
  alone. 90 claim–abstract pairs of the dev set, 30 per label.
- **Citation-Integrity** (Sarol et al., 2024): real citing sentences from biomedical papers,
  labelled ACCURATE, NOT_ACCURATE or IRRELEVANT against the full text of the cited article. 60
  dev instances whose cited article has an abstract. The abstract is the dataset's own copy of
  it: the paragraphs after the article's title that match the abstract Europe PMC lists for the
  article (requested once per article, at most two requests a second, and cached).

Items go to ``bench/data/claims/<name>_dev.jsonl``, and the hash of each file to
``manifest.json`` beside them. Samples are drawn with seed 0 through
:func:`bench.import_external.seeded_order`, so a rerun writes identical files; a file whose
recorded hash would change is left alone unless ``--force`` is given. ``bench/data/README.md``
describes the sources, their licences and how the items were made.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import logging
import re
import tarfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

from bench.common import CACHE, DATA, sha256_file
from bench.import_external import Download, allocate, fetch, seeded_order
from citevet.match.normalize import fold, normalize_text
from citevet.text import collapse_ws

__all__ = [
    "CITATION_INTEGRITY",
    "CLAIMS_DATA",
    "DATASETS",
    "SCIFACT",
    "ClaimItem",
    "IntegrityInstance",
    "SciFactPair",
    "citing_sentence",
    "integrity_label",
    "items_path",
    "join_broken_hyphens",
    "locate_abstract",
    "main",
    "read_claim_items",
    "sample_integrity",
    "sample_scifact",
    "scifact_pairs",
    "write_claim_items",
]

logger = logging.getLogger(__name__)

USER_AGENT = "citevet-bench"
SEED = 0
CLAIMS_DATA = DATA / "claims"
CLAIMS_CACHE = CACHE / "claims"
MANIFEST = "manifest.json"

SCIFACT = "scifact"
CITATION_INTEGRITY = "citation_integrity"
DATASETS = (SCIFACT, CITATION_INTEGRITY)


class ClaimItem(BaseModel):
    """One citing sentence (or claim), the abstract of the paper it cites, and the label."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    """``scifact:<claim id>:<abstract id>`` or ``citation_integrity:<instance id>``."""
    dataset: str
    sentence: str
    """What the judge reads as the citing sentence: a SciFact claim, or a Citation-Integrity
    citing sentence with its citation markers written as numbers."""
    abstract: str
    """What the judge reads as the cited paper's abstract."""
    title: str | None = None
    """The cited paper's title."""
    paper: str
    """The cited paper: ``scifact:<abstract id>`` or ``pmid:<PMID>``. Items of one paper share
    its abstract, so they can be judged in one request."""
    gold: str
    """The dataset's label: ``SUPPORT``, ``CONTRADICT`` or ``NOT_ENOUGH_INFO`` (SciFact);
    ``ACCURATE``, ``NOT_ACCURATE`` or ``IRRELEVANT`` (Citation-Integrity)."""
    fine: str | None = None
    """Citation-Integrity's finer label: ``ACCURATE``, ``IRRELEVANT`` or the error type of a
    NOT_ACCURATE citation (``CONTRADICT``, ``NOT_SUBSTANTIATE``, ``OVERSIMPLIFY``,
    ``MISQUOTE``, ``INDIRECT``, ``ETIQUETTE``)."""
    origin: str
    """The record in the source dataset."""
    meta: dict[str, Any] = Field(default_factory=dict)


def items_path(dataset: str, data_dir: Path = CLAIMS_DATA) -> Path:
    return data_dir / f"{dataset}_dev.jsonl"


def read_claim_items(path: Path) -> list[ClaimItem]:
    """Every item of a JSON Lines file."""
    with path.open(encoding="utf-8") as handle:
        return [ClaimItem.model_validate_json(line) for line in handle if line.strip()]


def write_claim_items(path: Path, items: Iterable[ClaimItem]) -> int:
    """Write items sorted by id, one JSON object per line. Returns how many were written."""
    ordered = sorted(items, key=lambda item: item.id)
    ids = [item.id for item in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate item ids in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in ordered:
            handle.write(item.model_dump_json(exclude_defaults=True) + "\n")
    return len(ordered)


# --- SciFact -----------------------------------------------------------------------------------

SCIFACT_FILE = Download(
    url="https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
    path="scifact/data.tar.gz",
    sha256="11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be",
)
SCIFACT_CLAIMS = "data/claims_dev.jsonl"
SCIFACT_CORPUS = "data/corpus.jsonl"
SCIFACT_PER_LABEL = 30
NOT_ENOUGH_INFO = "NOT_ENOUGH_INFO"
SCIFACT_LABELS = ("SUPPORT", "CONTRADICT", NOT_ENOUGH_INFO)


@dataclass(frozen=True, slots=True)
class SciFactPair:
    """A claim and one abstract it cites, with the label the annotators gave the pair."""

    claim_id: int
    claim: str
    doc_id: int
    label: str
    rationale: tuple[int, ...] = ()
    """Indexes of the abstract's sentences that support or contradict the claim."""


def scifact_pairs(claims: Iterable[Mapping[str, Any]]) -> list[SciFactPair]:
    """Every claim–abstract pair of SciFact claim records.

    A cited abstract with evidence takes the label of its rationales; one without evidence is
    NOT_ENOUGH_INFO, which is how SciFact marks a cited abstract that does not address the claim.
    """
    pairs: list[SciFactPair] = []
    for claim in claims:
        evidence: Mapping[str, Sequence[Mapping[str, Any]]] = claim["evidence"]
        seen: set[int] = set()
        for doc_id in claim["cited_doc_ids"]:
            # One dev claim lists the same abstract twice.
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rationales = evidence.get(str(doc_id), [])
            labels = {str(rationale["label"]) for rationale in rationales}
            if len(labels) > 1:
                raise ValueError(f"claim {claim['id']} has mixed labels for abstract {doc_id}")
            sentences = sorted({int(index) for rat in rationales for index in rat["sentences"]})
            pairs.append(
                SciFactPair(
                    claim_id=int(claim["id"]),
                    claim=collapse_ws(str(claim["claim"])),
                    doc_id=int(doc_id),
                    label=labels.pop() if labels else NOT_ENOUGH_INFO,
                    rationale=tuple(sentences),
                )
            )
    return pairs


def sample_scifact(
    pairs: Sequence[SciFactPair], per_label: int = SCIFACT_PER_LABEL, seed: int = SEED
) -> list[SciFactPair]:
    """``per_label`` pairs of each label, drawn in a seeded order."""
    groups: dict[str, list[SciFactPair]] = defaultdict(list)
    for pair in pairs:
        groups[pair.label].append(pair)
    sample: list[SciFactPair] = []
    for label in SCIFACT_LABELS:
        members = sorted(groups[label], key=lambda pair: (pair.claim_id, pair.doc_id))
        if len(members) < per_label:
            raise ValueError(f"only {len(members)} {label} pairs, {per_label} wanted")
        sample.extend(seeded_order(members, seed)[:per_label])
    return sample


def _jsonl(data: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def _tar_member(archive: tarfile.TarFile, name: str) -> bytes:
    """One file of the archive, read without extracting anything to disk."""
    member = archive.extractfile(name)
    if member is None:
        raise ValueError(f"{name} is not a regular file in the SciFact archive")
    return member.read()


def scifact_items(client: httpx.Client, cache: Path) -> list[ClaimItem]:
    with tarfile.open(fileobj=io.BytesIO(fetch(client, SCIFACT_FILE, cache)), mode="r:gz") as tar:
        claims = _jsonl(_tar_member(tar, SCIFACT_CLAIMS))
        corpus = {int(doc["doc_id"]): doc for doc in _jsonl(_tar_member(tar, SCIFACT_CORPUS))}
    pairs = scifact_pairs(claims)
    logger.info("SciFact dev: %d claims, %s", len(claims), _count(pair.label for pair in pairs))
    items = []
    for pair in sample_scifact(pairs):
        doc = corpus[pair.doc_id]
        sentences = [collapse_ws(str(sentence)) for sentence in doc["abstract"]]
        items.append(
            ClaimItem(
                id=f"{SCIFACT}:{pair.claim_id}:{pair.doc_id}",
                dataset=SCIFACT,
                sentence=pair.claim,
                abstract=" ".join(sentences),
                title=collapse_ws(str(doc["title"])) or None,
                paper=f"{SCIFACT}:{pair.doc_id}",
                gold=pair.label,
                origin=f"claims_dev.jsonl:{pair.claim_id}",
                meta={
                    "claim_id": pair.claim_id,
                    "doc_id": pair.doc_id,
                    "rationale": [sentences[index] for index in pair.rationale],
                },
            )
        )
    return items


# --- Citation-Integrity ------------------------------------------------------------------------

CI_REPO = "ScienceNLP-Lab/Citation-Integrity"
CI_COMMIT = "e9823957bb263db9ae402351b76d88ff1a723712"
CI_RAW = f"https://raw.githubusercontent.com/{CI_REPO}/{CI_COMMIT}/Data/multivers-format"
CI_CLAIMS = Download(
    url=f"{CI_RAW}/claims-dev.jsonl",
    path="citation_integrity/claims-dev.jsonl",
    sha256="f7b6def22db00a74d6447dbdca4299d60d3773fa4d221065a26b85af1bc8d81a",
)
CI_CORPUS = Download(
    url=f"{CI_RAW}/corpus.jsonl",
    path="citation_integrity/corpus.jsonl",
    sha256="59f2309e1124c9d2ef8240d9c725e1a9377ced43ae34a13f222c7c42d40d8167",
)
CI_ARTICLES: dict[int, str] = {
    6000: "21720370",
    8000: "22237023",
    24000: "33138985",
    26000: "32875535",
    27000: "33219112",
    31000: "33035628",
    38000: "32240094",
    39000: "32272084",
    40000: "32259477",
    41000: "32358580",
}
"""The PMID of each dev reference article, keyed by the corpus id of its title paragraph (the
corpus holds each article as paragraphs numbered from its title). Found by title in Europe PMC;
the import checks the titles again."""
CI_SAMPLE = 60
CI_ACCURATE_SHARE = 0.5
"""Half the sample is ACCURATE; the other half is split between NOT_ACCURATE and IRRELEVANT
in proportion to their counts."""
CI_NOT_ACCURATE = frozenset(
    {"CONTRADICT", "NOT_SUBSTANTIATE", "OVERSIMPLIFY", "MISQUOTE", "INDIRECT", "ETIQUETTE"}
)
"""The error types of a NOT_ACCURATE citation."""
ACCURATE = "ACCURATE"
NOT_ACCURATE = "NOT_ACCURATE"
IRRELEVANT = "IRRELEVANT"

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPE_PMC_INTERVAL = 0.6
"""Seconds between two Europe PMC requests: under two a second."""
TITLE_MIN_SIMILARITY = 85.0
"""Least token-set similarity between the corpus title and Europe PMC's (0–100). Titles can
change slightly between the manuscript and the published version."""
PARAGRAPH_MIN_SIMILARITY = 85.0
"""Least partial similarity of an abstract paragraph to Europe PMC's abstract (0–100). Abstract
paragraphs of the dev articles score 93 or more, body paragraphs 70 or less."""
PARAGRAPH_MIN_CHARS = 20

_CITATION_TOKEN_RE = re.compile(r"<\|(multi_cit|cit|other_cit)\|>")
_LIST_CONTEXT = frozenset("[,;–-")
_TAG_RE = re.compile(r"<[^<>]*>")


def citing_sentence(text: str) -> str:
    """A Citation-Integrity claim with its citation tokens written as printed numbers.

    The dataset marks the cited article as ``<|cit|>`` (alone) or ``<|multi_cit|>`` (in a group
    of citations) and other articles as ``<|other_cit|>``. They become ``1`` and ``2``, inside
    brackets unless the text already has them: ``"...patients [<|cit|>]."`` gives
    ``"...patients [1]."``, as a sentence read from a PDF would print it.
    """

    def number(match: re.Match[str]) -> str:
        value = "2" if match.group(1) == "other_cit" else "1"
        before = text[: match.start()].rstrip()
        return value if before and before[-1] in _LIST_CONTEXT else f"[{value}]"

    return collapse_ws(_CITATION_TOKEN_RE.sub(number, text))


def integrity_label(evidence: Mapping[str, Sequence[Mapping[str, Any]]]) -> tuple[str, str]:
    """The three-way label and the finer label of a Citation-Integrity instance.

    An instance without evidence in the article is IRRELEVANT; the error types are NOT_ACCURATE.
    """
    labels = {str(item["label"]) for rationales in evidence.values() for item in rationales}
    if not labels:
        return IRRELEVANT, IRRELEVANT
    if len(labels) > 1:
        raise ValueError(f"mixed labels {sorted(labels)}")
    fine = labels.pop()
    if fine == ACCURATE:
        return ACCURATE, ACCURATE
    if fine in CI_NOT_ACCURATE:
        return NOT_ACCURATE, fine
    raise ValueError(f"unknown label {fine!r}")


@dataclass(frozen=True, slots=True)
class IntegrityInstance:
    """One Citation-Integrity instance: a citing sentence and its label."""

    id: int
    claim: str
    article: int
    """The corpus id of the cited article's title paragraph."""
    gold: str
    fine: str
    evidence: tuple[int, ...] = ()
    """Corpus ids of the paragraphs that hold the evidence."""


def integrity_instances(claims: Iterable[Mapping[str, Any]]) -> list[IntegrityInstance]:
    instances = []
    for claim in claims:
        evidence: Mapping[str, Sequence[Mapping[str, Any]]] = claim["evidence"]
        gold, fine = integrity_label(evidence)
        instances.append(
            IntegrityInstance(
                id=int(claim["id"]),
                claim=str(claim["claim"]),
                article=min(int(doc) for doc in claim["cited_doc_ids"]),
                gold=gold,
                fine=fine,
                evidence=tuple(sorted(int(doc) for doc, found in evidence.items() if found)),
            )
        )
    return instances


def integrity_quotas(counts: Mapping[str, int], total: int = CI_SAMPLE) -> dict[str, int]:
    """How many instances of each label to draw (see :data:`CI_ACCURATE_SHARE`)."""
    accurate = round(total * CI_ACCURATE_SHARE)
    others = {label: counts.get(label, 0) for label in (NOT_ACCURATE, IRRELEVANT)}
    return {ACCURATE: accurate, **allocate(others, total - accurate)}


def sample_integrity(
    instances: Sequence[IntegrityInstance], total: int = CI_SAMPLE, seed: int = SEED
) -> list[IntegrityInstance]:
    """A sample of ``total`` instances, by label (see :func:`integrity_quotas`), in a seeded
    order."""
    groups: dict[str, list[IntegrityInstance]] = defaultdict(list)
    for instance in instances:
        groups[instance.gold].append(instance)
    quotas = integrity_quotas({label: len(members) for label, members in groups.items()}, total)
    sample: list[IntegrityInstance] = []
    for label, quota in quotas.items():
        members = sorted(groups[label], key=lambda instance: instance.id)
        if len(members) < quota:
            raise ValueError(f"only {len(members)} {label} instances, {quota} wanted")
        sample.extend(seeded_order(members, seed)[:quota])
    return sample


def plain_abstract(text: str) -> str:
    """Europe PMC's abstract as plain text: tags become spaces, entities are decoded."""
    return collapse_ws(html.unescape(_TAG_RE.sub(" ", text)))


_SPACED_HYPHEN_RE = re.compile(r"(\S+)- (\S+)")


def join_broken_hyphens(text: str, published: str) -> str:
    """``text`` with ``"Child- Pugh"`` written ``"Child-Pugh"`` wherever ``published`` writes
    the word with a plain hyphen.

    The corpus keeps the space that a line break after a hyphen left in the article's text;
    published abstracts do not have it. A space that belongs there (``"pre- and post-test"``) is
    kept, since the joined word is not in the published abstract.
    """
    target = fold(published)

    def join(match: re.Match[str]) -> str:
        left, right = match.groups()
        joined = f"{left}-{right}"
        word = joined.strip(".,;:()[]")
        return joined if word and fold(word) in target else match.group(0)

    return _SPACED_HYPHEN_RE.sub(join, text)


def locate_abstract(paragraphs: Sequence[tuple[int, str]], published: str) -> list[tuple[int, str]]:
    """The corpus paragraphs, after an article's title, that hold its abstract.

    ``paragraphs`` are ``(corpus id, text)`` in article order, starting after the title;
    ``published`` is the abstract Europe PMC lists. Paragraphs are taken while each matches part
    of it. A heading (``### Objectives``) that the published abstract also has is kept as a
    prefix of the next paragraph (``Objectives: ...``); before the first match, other headings
    are skipped (``## Summary``), and after it they end the abstract, as do a ``Keywords:`` line
    and the first paragraph that does not match.
    """
    target = normalize_text(published)
    padded = f" {target} "
    found: list[tuple[int, str]] = []
    label: str | None = None
    for doc_id, raw in paragraphs:
        text = collapse_ws(raw)
        if text.startswith("#"):
            heading = text.lstrip("#").strip()
            words = normalize_text(heading)
            if words and f" {words} " in padded:
                label = heading
                continue
            if found:
                break
            continue
        words = normalize_text(text)
        if words.startswith("keywords") or len(words) < PARAGRAPH_MIN_CHARS:
            break
        if fuzz.partial_ratio(words, target) < PARAGRAPH_MIN_SIMILARITY:
            break
        found.append((doc_id, f"{label}: {text}" if label else text))
        label = None
    return found


@dataclass(frozen=True, slots=True)
class EuropePmcRecord:
    pmid: str
    title: str
    abstract: str
    """Plain text; empty when Europe PMC lists no abstract."""
    pmcid: str | None = None
    doi: str | None = None
    year: str | None = None
    journal: str | None = None
    license: str | None = None


class _Pacer:
    """Keeps requests at least ``interval`` seconds apart."""

    def __init__(
        self,
        interval: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._interval = interval
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            delay = self._last + self._interval - self._clock()
            if delay > 0:
                self._sleep(delay)
        self._last = self._clock()


def europe_pmc_record(
    client: httpx.Client, pmid: str, cache: Path, pacer: _Pacer
) -> EuropePmcRecord:
    """The Europe PMC record of ``pmid``, from the cache when it holds the response."""
    path = cache / "europepmc" / f"{pmid}.json"
    if path.exists():
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    else:
        pacer.wait()
        logger.info("Asking Europe PMC for PMID %s", pmid)
        response = client.get(
            EUROPE_PMC_SEARCH,
            params={"query": f"EXT_ID:{pmid} AND SRC:MED", "resultType": "core", "format": "json"},
        )
        response.raise_for_status()
        data = response.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    results = data.get("resultList", {}).get("result", []) if isinstance(data, dict) else []
    for result in results:
        if isinstance(result, dict) and str(result.get("pmid")) == pmid:
            journal = (result.get("journalInfo") or {}).get("journal") or {}
            return EuropePmcRecord(
                pmid=pmid,
                title=collapse_ws(str(result.get("title") or "")),
                abstract=plain_abstract(str(result.get("abstractText") or "")),
                pmcid=result.get("pmcid"),
                doi=result.get("doi"),
                year=result.get("pubYear"),
                journal=journal.get("title"),
                license=result.get("license"),
            )
    raise ValueError(f"Europe PMC has no record for PMID {pmid}")


@dataclass(frozen=True, slots=True)
class _Article:
    record: EuropePmcRecord
    title: str
    abstract: str
    docs: tuple[int, ...]
    similarity: float


def _article(
    base: int, corpus: Mapping[int, Mapping[str, Any]], record: EuropePmcRecord
) -> _Article | None:
    """The article's title and abstract from the corpus, or ``None`` without an abstract."""
    title = collapse_ws(" ".join(corpus[base]["abstract"])).lstrip("#").strip()
    score = fuzz.token_set_ratio(normalize_text(title), normalize_text(record.title))
    if score < TITLE_MIN_SIMILARITY:
        raise ValueError(f"PMID {record.pmid} is {record.title!r}, not {title!r}")
    if not record.abstract:
        return None
    paragraphs = []
    doc_id = base + 1
    while doc_id in corpus:
        paragraphs.append((doc_id, " ".join(corpus[doc_id]["abstract"])))
        doc_id += 1
    located = locate_abstract(paragraphs, record.abstract)
    if not located:
        raise ValueError(f"no corpus paragraph of PMID {record.pmid} matches its abstract")
    abstract = join_broken_hyphens(" ".join(text for _, text in located), record.abstract)
    return _Article(
        record=record,
        title=title,
        abstract=abstract,
        docs=tuple(doc for doc, _ in located),
        similarity=round(fuzz.ratio(normalize_text(abstract), normalize_text(record.abstract)), 1),
    )


def integrity_items(client: httpx.Client, cache: Path) -> list[ClaimItem]:
    claims = _jsonl(fetch(client, CI_CLAIMS, cache))
    corpus = {int(doc["doc_id"]): doc for doc in _jsonl(fetch(client, CI_CORPUS, cache))}
    instances = integrity_instances(claims)
    unknown = sorted({instance.article for instance in instances} - set(CI_ARTICLES))
    if unknown:
        raise ValueError(f"dev instances cite articles without a known PMID: {unknown}")
    pacer = _Pacer(EUROPE_PMC_INTERVAL)
    articles: dict[int, _Article] = {}
    for base, pmid in sorted(CI_ARTICLES.items()):
        article = _article(base, corpus, europe_pmc_record(client, pmid, cache, pacer))
        if article is None:
            logger.info("PMID %s has no abstract; its instances are left out", pmid)
            continue
        logger.info(
            "PMID %s: abstract in %d paragraph(s), %.1f similar to Europe PMC's",
            pmid,
            len(article.docs),
            article.similarity,
        )
        articles[base] = article
    eligible = [instance for instance in instances if instance.article in articles]
    logger.info(
        "Citation-Integrity dev: %d instances, %d citing an article with an abstract (%s)",
        len(instances),
        len(eligible),
        _count(instance.gold for instance in eligible),
    )
    return [
        _integrity_item(instance, articles[instance.article])
        for instance in sample_integrity(eligible)
    ]


def _integrity_item(instance: IntegrityInstance, article: _Article) -> ClaimItem:
    record = article.record
    in_abstract = bool(set(instance.evidence) & set(article.docs)) if instance.evidence else None
    return ClaimItem(
        id=f"{CITATION_INTEGRITY}:{instance.id}",
        dataset=CITATION_INTEGRITY,
        sentence=citing_sentence(instance.claim),
        abstract=article.abstract,
        title=article.title,
        paper=f"pmid:{record.pmid}",
        gold=instance.gold,
        fine=instance.fine,
        origin=f"claims-dev.jsonl:{instance.id}",
        meta={
            "pmid": record.pmid,
            "pmcid": record.pmcid,
            "doi": record.doi,
            "journal": record.journal,
            "year": record.year,
            "license": record.license,
            "abstract_paragraphs": list(article.docs),
            "abstract_similarity": article.similarity,
            "evidence_paragraphs": list(instance.evidence),
            "evidence_in_abstract": in_abstract,
        },
    )


# --- writing -----------------------------------------------------------------------------------

IMPORTERS: dict[str, Callable[[httpx.Client, Path], list[ClaimItem]]] = {
    SCIFACT: scifact_items,
    CITATION_INTEGRITY: integrity_items,
}


class FrozenDataChanged(RuntimeError):
    """A data file would change although its hash is recorded."""


def read_manifest(data_dir: Path = CLAIMS_DATA) -> dict[str, Any]:
    path = data_dir / MANIFEST
    if not path.exists():
        return {}
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return manifest


def store(path: Path, items: Sequence[ClaimItem], recorded: str | None, *, force: bool) -> str:
    """Write the items to ``path`` and return the file's hash.

    When ``recorded`` (the hash on file) differs from the new one, the old file is kept and
    :class:`FrozenDataChanged` raised unless ``force`` is set.
    """
    draft = path.with_name(path.name + ".new")
    try:
        count = write_claim_items(draft, items)
        digest = sha256_file(draft)
        if recorded is not None and recorded != digest and not force:
            raise FrozenDataChanged(
                f"{path.name} would change (recorded {recorded[:12]}, new {digest[:12]}); "
                "rerun with --force to replace it"
            )
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)
    logger.info("Wrote %d items to %s", count, path.name)
    return digest


def _count(values: Iterable[str]) -> str:
    return ", ".join(f"{name} {count}" for name, count in sorted(Counter(values).items()))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.import_claims",
        description="Download the labelled claim-support datasets and write the sampled items.",
    )
    parser.add_argument("--only", choices=DATASETS, help="import just this dataset")
    parser.add_argument(
        "--force", action="store_true", help="replace files whose recorded hash would change"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    names = [args.only] if args.only else list(DATASETS)
    manifest = read_manifest()
    with httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=60.0, follow_redirects=True
    ) as client:
        for name in names:
            items = IMPORTERS[name](client, CLAIMS_CACHE)
            logger.info("%s: %s", name, _count(item.gold for item in items))
            path = items_path(name)
            entry = manifest.get(path.name, {})
            digest = store(path, items, entry.get("sha256"), force=args.force)
            manifest[path.name] = {"sha256": digest, "items": len(items)}
    path = CLAIMS_DATA / MANIFEST
    path.write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
