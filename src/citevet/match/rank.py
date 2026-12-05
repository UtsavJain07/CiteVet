"""Choosing the best of several records that pass verification.

A search can return more than one acceptable record for a citation: the arXiv preprint and the
journal version, two editions of a book, the same paper indexed twice. Ranking prefers the
record that best explains the citation as written.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from citevet.match.score import DEFAULT, Thresholds, Verification, verify
from citevet.match.venues import is_preprint_venue
from citevet.models import Reference, Work, WorkType

logger = logging.getLogger(__name__)

_NO_YEAR = 9999


def cites_preprint(ref: Reference) -> bool:
    """Whether the citation points at a preprint: a preprint server, or just an arXiv id."""
    if ref.venue:
        return is_preprint_venue(ref.venue)
    return ref.arxiv_id is not None


def is_preprint(work: Work) -> bool:
    """Whether the record is a preprint rather than a version of record."""
    return work.type is WorkType.PREPRINT or is_preprint_venue(work.venue)


def _year_distance(ref: Reference, work: Work) -> int:
    if ref.year is None:
        return 0
    years = set(work.years)
    if work.year is not None:
        years.add(work.year)
    if not years:
        return _NO_YEAR
    return min(abs(ref.year - year) for year in years)


def _sort_key(
    ref: Reference,
    wants_preprint: bool,
    exact_title: float,
    pair: tuple[Work, Verification],
) -> tuple[bool, bool, bool, int, int, float]:
    work, verification = pair
    return (
        not verification.author_match,
        verification.title_score < exact_title,
        is_preprint(work) != wants_preprint,
        _year_distance(ref, work),
        -(work.cited_by or 0),
        -verification.title_score,
    )


def rank(
    ref: Reference,
    works: Iterable[Work],
    *,
    via_identifier: bool = False,
    thresholds: Thresholds = DEFAULT,
) -> list[tuple[Work, Verification]]:
    """The records that pass :func:`verify`, best first.

    Correction notices never pass unless the citation is one. Order: first author matches,
    then near-identical titles (``exact_title`` and above), then the version the citation
    points at (the preprint for a citation of a preprint server or a bare arXiv id, otherwise
    the version of record), then the closest year, then the most cited. Remaining ties keep the
    order the sources returned.
    """
    accepted: list[tuple[Work, Verification]] = []
    for work in works:
        verification = verify(ref, work, via_identifier=via_identifier, thresholds=thresholds)
        if verification.accepted:
            accepted.append((work, verification))
        else:
            logger.debug("rejected %s %s: %s", work.source, work.id, verification.reason)
    wants_preprint = cites_preprint(ref)
    exact = thresholds.exact_title
    return sorted(accepted, key=lambda pair: _sort_key(ref, wants_preprint, exact, pair))


def best_match(
    ref: Reference,
    works: Iterable[Work],
    *,
    via_identifier: bool = False,
    thresholds: Thresholds = DEFAULT,
) -> tuple[Work, Verification] | None:
    """The first record of :func:`rank`, or ``None`` when no record passes."""
    ranked = rank(ref, works, via_identifier=via_identifier, thresholds=thresholds)
    return ranked[0] if ranked else None
