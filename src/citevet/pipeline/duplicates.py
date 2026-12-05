"""Finding entries that cite the same work more than once."""

from __future__ import annotations

from collections.abc import Sequence

from citevet.ids import arxiv_id_from_doi
from citevet.match.authors import author_key, is_truncation_marker
from citevet.match.normalize import normalize_title, spell_out
from citevet.models import CheckResult, Flag, Reference, Work


def mark_duplicates(results: Sequence[CheckResult]) -> None:
    """Flag every entry that cites the same work as an earlier one.

    Two matched entries are duplicates when their records are the same work: same DOI, else
    same arXiv id, else the same record of the same source. Two unmatched entries are duplicates
    when their normalised titles and first authors agree. A matched entry is never compared
    with an unmatched one: a conference paper and its journal version often share title and
    authors. Later entries get :attr:`~citevet.models.Flag.DUPLICATE` and ``duplicate_of`` set
    to the first entry's id. Safe to call more than once.
    """
    first_seen: dict[str, str] = {}
    for result in results:
        key = _work_key(result.match.work) if result.match else _citation_key(result.reference)
        if key is None:
            continue
        original = first_seen.setdefault(key, result.reference.id)
        if original == result.reference.id:
            continue
        result.duplicate_of = original
        if Flag.DUPLICATE not in result.flags:
            result.flags.append(Flag.DUPLICATE)


def _work_key(work: Work) -> str:
    """The identity of a record. An arXiv DOI counts as the arXiv id, so the same preprint
    matched through DataCite, arXiv or a broad index gets one key."""
    doi = work.doi.lower() if work.doi else None
    if doi and arxiv_id_from_doi(doi) is None:
        return f"doi:{doi}"
    arxiv_id = work.arxiv_id or (arxiv_id_from_doi(doi) if doi else None)
    if arxiv_id:
        return f"arxiv:{arxiv_id.lower()}"
    return f"{work.source}:{work.id}"


def _citation_key(ref: Reference) -> str | None:
    """Normalised title and first author's key; ``None`` for an entry without a title."""
    title = normalize_title(ref.title) if ref.title else ""
    if not title:
        return None
    people = [author for author in ref.authors if not is_truncation_marker(author)]
    first = ""
    if people:
        # Spelling umlauts out before keying gives "Müller" and "Mueller" one key.
        author = people[0]
        first = author_key(author.model_copy(update={"family": spell_out(author.family)}))
    return f"title:{title}|{first}"
