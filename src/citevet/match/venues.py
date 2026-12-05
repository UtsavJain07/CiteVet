"""Venue names: aliases, abbreviations and preprint servers.

One venue has many names: "NIPS", "NeurIPS 2019", "Advances in Neural Information Processing
Systems 32", "Adv. Neural Inf. Process. Syst.". Comparing strings would report a difference for
almost every conference paper, so well-known venues are first mapped to a canonical name. Other
venues are compared after expanding the usual abbreviations, and a difference between them is
only ever reported as minor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from citevet.match.normalize import normalize_text


class VenueRelation(StrEnum):
    """How a cited venue relates to a record's venue."""

    SAME = "same"
    """The names are equal after normalisation."""
    ALIAS = "alias"
    """Different names for one venue: an alias, an abbreviation, or a series that publishes it."""
    DIFFERENT_KNOWN = "different_known"
    """Both are well-known venues, and they are unrelated."""
    DIFFERENT = "different"
    """The names differ, but not both are well-known venues, or the two venues are related."""
    UNKNOWN = "unknown"
    """A side has no venue, or one names only a publication series."""


_CONFERENCE = "conference"
_JOURNAL = "journal"
_SERIES = "series"
"""A proceedings series that publishes many venues, such as PMLR or LNCS."""


@dataclass(frozen=True, slots=True)
class _Venue:
    name: str
    kind: str
    pattern: re.Pattern[str]


# Patterns run on the text produced by ``_venue_text``: folded, abbreviations expanded, and
# without stopwords or numbers ("Proc. of the 36th Int. Conf. on Machine Learning" →
# "proceedings international conference machine learning").
_TABLE: tuple[tuple[str, str, str], ...] = (
    # Machine learning
    ("NeurIPS", _CONFERENCE, r"\bneurips\b|\bnips\b|neural information processing systems"),
    (
        "ICML",
        _CONFERENCE,
        r"\bicml\b|international conference machine learning(?! (?:applications|cybernetics"
        r"|computing|technolog\w*|data|big|soft|intelligent|signal|image|systems|theory"
        r"|engineering|security|education)\b)",
    ),
    ("ICLR", _CONFERENCE, r"\biclr\b|international conference learning representations"),
    ("AISTATS", _CONFERENCE, r"\baistats\b|artificial intelligence statistics"),
    ("COLT", _CONFERENCE, r"\bcolt\b|conference (?:comput\w* )?learning theory"),
    ("UAI", _CONFERENCE, r"\buai\b|uncertainty artificial intelligence"),
    # Natural language processing
    (
        "ACL",
        _CONFERENCE,
        r"\bacl\b|annual meeting association comput\w* linguistics"
        r"|^association comput\w* linguistics$",
    ),
    ("EMNLP", _CONFERENCE, r"\bemnlp\b|empirical methods natural language processing"),
    ("NAACL", _CONFERENCE, r"\bnaacl\b|north american chapter association comput\w*"),
    ("EACL", _CONFERENCE, r"\beacl\b|european chapter association comput\w*"),
    ("AACL", _CONFERENCE, r"\baacl\b|asia pacific chapter association comput\w*"),
    ("COLING", _CONFERENCE, r"\bcoling\b|international conference comput\w* linguistics"),
    ("CoNLL", _CONFERENCE, r"\bconll\b|conference (?:comput\w* )?natural language learning"),
    # Computer vision
    ("CVPR", _CONFERENCE, r"\bcvpr\b|computer vision pattern recognition"),
    (
        "ICCV",
        _CONFERENCE,
        r"\biccv\b|international conference computer vision"
        r"(?! (?:theory|systems|applications|graphics|image)\b)",
    ),
    ("ECCV", _CONFERENCE, r"\beccv\b|european conference computer vision"),
    ("WACV", _CONFERENCE, r"\bwacv\b|winter conference applications computer vision"),
    ("MICCAI", _CONFERENCE, r"\bmiccai\b|medical image comput\w* computer assisted"),
    # Artificial intelligence
    ("ICWSM", _CONFERENCE, r"\bicwsm\b|web social media"),
    ("AAAI", _CONFERENCE, r"\baaai\b|association advancement artificial intelligence"),
    ("IJCAI", _CONFERENCE, r"\bijcai\b|international joint conference artificial intelligence"),
    # Data mining, information retrieval, the web
    ("KDD", _CONFERENCE, r"\b(?:sig)?kdd\b|(?<!asia conference )knowledge discovery data mining"),
    ("PAKDD", _CONFERENCE, r"\bpakdd\b|pacific asia conference knowledge discovery"),
    (
        "WWW",
        _CONFERENCE,
        r"\bwww\b|world wide web conference|\bweb conference\b"
        r"|international conference world wide web",
    ),
    ("SIGIR", _CONFERENCE, r"\bsigir\b|research development information retrieval"),
    ("CIKM", _CONFERENCE, r"\bcikm\b|information knowledge management"),
    ("WSDM", _CONFERENCE, r"\bwsdm\b|web search data mining"),
    ("SIGMOD", _CONFERENCE, r"\bsigmod\b|management data\b"),
    ("VLDB", _CONFERENCE, r"\bvldb\b|very large data ?bases?\b"),
    ("ICDE", _CONFERENCE, r"\bicde\b|international conference data engineering"),
    # Human-computer interaction, graphics, robotics, speech
    ("CHI", _CONFERENCE, r"\bchi\b|human factors comput\w* systems"),
    ("SIGGRAPH", _CONFERENCE, r"\bsiggraph\b"),
    ("ICRA", _CONFERENCE, r"\bicra\b|international conference robotics automation"),
    ("IROS", _CONFERENCE, r"\biros\b|intelligent robots systems"),
    ("ICASSP", _CONFERENCE, r"\bicassp\b|acoustics speech signal processing"),
    ("Interspeech", _CONFERENCE, r"\binterspeech\b"),
    # Theory, systems, security, software, programming languages
    ("STOC", _CONFERENCE, r"\bstoc\b|symposium theory computing"),
    ("FOCS", _CONFERENCE, r"\bfocs\b|symposium foundations computer science"),
    ("SODA", _CONFERENCE, r"\bsoda\b|symposium discrete algorithms"),
    ("OSDI", _CONFERENCE, r"\bosdi\b|operating systems design implementation"),
    ("SOSP", _CONFERENCE, r"\bsosp\b|symposium operating systems principles"),
    ("NSDI", _CONFERENCE, r"\bnsdi\b|networked systems design implementation"),
    ("SIGCOMM", _CONFERENCE, r"\bsigcomm\b"),
    ("CCS", _CONFERENCE, r"\bccs\b|conference computer communications security"),
    ("IEEE S&P", _CONFERENCE, r"symposium security privacy"),
    ("USENIX Security", _CONFERENCE, r"\busenix security\b"),
    ("ICSE", _CONFERENCE, r"\bicse\b|international conference software engineering"),
    ("POPL", _CONFERENCE, r"\bpopl\b|principles programming languages"),
    ("PLDI", _CONFERENCE, r"\bpldi\b|programming language design implementation"),
    # Journals: computing
    (
        "JMLR",
        _JOURNAL,
        r"\bjmlr\b(?! (?:w ?cp|workshop|proceedings)\b)"
        r"|journal machine learning research(?! (?:w ?cp|workshop|proceedings)\b)",
    ),
    ("TMLR", _JOURNAL, r"\btmlr\b|transactions machine learning research"),
    ("TACL", _JOURNAL, r"\btacl\b|transactions association comput\w* linguistics"),
    ("Computational Linguistics", _JOURNAL, r"^comput\w* linguistics$"),
    ("TPAMI", _JOURNAL, r"\bt?pami\b|transactions pattern analysis machine intelligence"),
    ("IJCV", _JOURNAL, r"\bijcv\b|international journal computer vision"),
    ("TNNLS", _JOURNAL, r"\btnnls\b|transactions neural networks\b"),
    ("TIP", _JOURNAL, r"transactions image processing"),
    ("TOG", _JOURNAL, r"\btog\b|transactions graphics"),
    ("JAIR", _JOURNAL, r"\bjair\b|journal artificial intelligence research"),
    ("Neural Computation", _JOURNAL, r"^neural computation$"),
    ("Neural Networks", _JOURNAL, r"^neural networks$"),
    ("Machine Learning", _JOURNAL, r"^machine learning$"),
    ("Artificial Intelligence", _JOURNAL, r"^artificial intelligence$"),
    ("Pattern Recognition", _JOURNAL, r"^pattern recognition$"),
    ("Communications of the ACM", _JOURNAL, r"^communications acm$|\bcacm\b"),
    ("IEEE Access", _JOURNAL, r"^ieee access$"),
    # Journals: general science, life sciences, physics, statistics
    ("Nature", _JOURNAL, r"^nat(?:ure)?(?: london)?$"),
    ("Nature Communications", _JOURNAL, r"^nat(?:ure)? communications$"),
    ("Nature Machine Intelligence", _JOURNAL, r"^nat(?:ure)? machine intelligence$"),
    ("Nature Methods", _JOURNAL, r"^nat(?:ure)? methods$"),
    ("Nature Biotechnology", _JOURNAL, r"^nat(?:ure)? biotechnol\w*$"),
    ("Nature Physics", _JOURNAL, r"^nat(?:ure)? phys\w*$"),
    ("Nature Neuroscience", _JOURNAL, r"^nat(?:ure)? neurosci\w*$"),
    ("Nature Medicine", _JOURNAL, r"^nat(?:ure)? med\w*$"),
    ("Nature Genetics", _JOURNAL, r"^nat(?:ure)? genet\w*$"),
    ("Science", _JOURNAL, r"^science(?: new york n y)?$"),
    ("Science Advances", _JOURNAL, r"^sci(?:ence)? advances$"),
    ("Science Robotics", _JOURNAL, r"^sci(?:ence)? robot\w*$"),
    ("Scientific Reports", _JOURNAL, r"^sci(?:entific)? reports$"),
    ("PNAS", _JOURNAL, r"\bpnas\b|proceedings national academy sci\w*"),
    ("Physical Review Letters", _JOURNAL, r"\bprl\b|^phys\w* review letters$"),
    ("PLOS ONE", _JOURNAL, r"^plos one$"),
    ("Cell", _JOURNAL, r"^cell$"),
    ("The Lancet", _JOURNAL, r"^lancet$"),
    ("NEJM", _JOURNAL, r"\bnejm\b|new england journal medicine|^n engl journal med$"),
    ("JAMA", _JOURNAL, r"^jama$|^journal american medical association$"),
    ("Bioinformatics", _JOURNAL, r"^bioinformatics$"),
    ("Nucleic Acids Research", _JOURNAL, r"^nucleic acids research$"),
    ("JASA", _JOURNAL, r"\bjasa\b|journal american statistical association"),
    ("Annals of Statistics", _JOURNAL, r"^ann\w* stat\w*$"),
    ("Biometrika", _JOURNAL, r"^biometrika$"),
    # Proceedings series that publish many venues
    (
        "PMLR",
        _SERIES,
        r"\bpmlr\b|proceedings machine learning research"
        r"|\b(?:jmlr|journal machine learning research) (?:w ?cp|workshop|proceedings)\b",
    ),
    (
        "LNCS",
        _SERIES,
        r"\blncs\b|\blnai\b|lecture notes comput\w* science|lecture notes artificial intelligence",
    ),
    ("CEUR", _SERIES, r"\bceur\b"),
)

_VENUES: tuple[_Venue, ...] = tuple(
    _Venue(name, kind, re.compile(pattern)) for name, kind, pattern in _TABLE
)

_SERIES_MEMBERS: dict[str, frozenset[str]] = {
    "PMLR": frozenset({"ICML", "AISTATS", "COLT", "UAI"}),
    "LNCS": frozenset({"ECCV", "MICCAI", "PAKDD"}),
    "CEUR": frozenset(),
}

# Venues that share papers: a journal whose papers are presented at a conference, or a
# conference published in a journal. Citing one for the other is imprecise, not a sign of a
# wrong reference.
_RELATED: frozenset[frozenset[str]] = frozenset(
    frozenset(pair)
    for pair in (
        ("TACL", "ACL"),
        ("TACL", "EMNLP"),
        ("TACL", "NAACL"),
        ("TACL", "EACL"),
        ("TACL", "AACL"),
        ("Computational Linguistics", "ACL"),
        ("Computational Linguistics", "EMNLP"),
        ("Computational Linguistics", "NAACL"),
        ("TOG", "SIGGRAPH"),
        ("TMLR", "ICLR"),
        ("TMLR", "NeurIPS"),
        ("TMLR", "ICML"),
    )
)

# Words marking an event attached to a main venue; such papers are often listed under the
# main venue by databases.
_SATELLITE_RE = re.compile(
    r"\b(?:workshops?|findings|companion|adjunct|extended abstracts?|late breaking|demos?"
    r"|demonstrations?|student research|doctoral consortium|tutorials?|posters?)\b"
)

_PREPRINT_RE = re.compile(
    r"\b\w*rxiv\b|\bcorr\b|computing research repository|\bssrn\b|research square"
    r"|\bpreprints?\b|\bauthorea\b"
)

_ABBREVIATIONS: dict[str, str] = {
    "acad": "academy",
    "adv": "advances",
    "am": "american",
    "anal": "analysis",
    "annu": "annual",
    "artif": "artificial",
    "assoc": "association",
    "commun": "communications",
    "conf": "conference",
    "eng": "engineering",
    "inf": "information",
    "inform": "information",
    "int": "international",
    "intell": "intelligence",
    "intl": "international",
    "j": "journal",
    "jour": "journal",
    "lang": "language",
    "learn": "learning",
    "lett": "letters",
    "ling": "linguistics",
    "linguist": "linguistics",
    "mach": "machine",
    "natl": "national",
    "netw": "networks",
    "proc": "proceedings",
    "process": "processing",
    "rep": "reports",
    "res": "research",
    "rev": "review",
    "soc": "society",
    "symp": "symposium",
    "syst": "systems",
    "trans": "transactions",
    "univ": "university",
}

_STOPWORDS = frozenset({"the", "of", "on", "in", "for", "and", "at", "to"})
_NUMBER_WORDS = frozenset(
    {
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "sixth",
        "seventh",
        "eighth",
        "ninth",
        "tenth",
        "eleventh",
        "twelfth",
        "thirteenth",
        "fourteenth",
        "fifteenth",
        "sixteenth",
        "seventeenth",
        "eighteenth",
        "nineteenth",
        "twentieth",
        "thirtieth",
        "fortieth",
        "fiftieth",
        "twenty",
        "thirty",
        "forty",
        "fifty",
    }
)
_ORDINAL_RE = re.compile(r"^\d+(?:st|nd|rd|th)?$")

# Words that say nothing about which venue it is, ignored when comparing venues outside the
# table: "Proceedings of the 2021 IEEE International Conference on X" is "X".
_GENERIC = frozenset(
    {
        "proceedings",
        "conference",
        "international",
        "annual",
        "symposium",
        "meeting",
        "ieee",
        "acm",
        "cvf",
        "usenix",
        "springer",
        "volume",
        "vol",
        "part",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
)


def expand_abbreviations(name: str) -> str:
    """Normalise a venue name and spell out the usual abbreviations.

    ``"IEEE Trans. Pattern Anal. Mach. Intell."`` →
    ``"ieee transactions pattern analysis machine intelligence"``. Only abbreviations with one
    reading are expanded; ambiguous ones ("Comput.", "Phys.", "Nat.") are left as they are and
    matched as prefixes by :func:`compare_venues`.
    """
    return " ".join(_ABBREVIATIONS.get(word, word) for word in normalize_text(name).split())


def _venue_text(name: str) -> str:
    words = expand_abbreviations(name).split()
    kept = [
        word
        for word in words
        if word not in _STOPWORDS and word not in _NUMBER_WORDS and not _ORDINAL_RE.match(word)
    ]
    return " ".join(kept)


def _known(text: str) -> tuple[_Venue, ...]:
    return tuple(venue for venue in _VENUES if venue.pattern.search(text))


def canonical_venue(name: str | None) -> str | None:
    """The canonical name of a well-known venue, or ``None``.

    ``"Advances in Neural Information Processing Systems 30"``, ``"NIPS"`` and
    ``"NeurIPS 2019"`` all give ``"NeurIPS"``; ``"Proc. Natl. Acad. Sci. U.S.A."`` gives
    ``"PNAS"``. Series such as ``"Proceedings of Machine Learning Research"`` give their own
    name (``"PMLR"``).
    """
    if not name:
        return None
    known = _known(_venue_text(name))
    return known[0].name if known else None


def is_preprint_venue(name: str | None) -> bool:
    """Whether ``name`` is a preprint server: arXiv, CoRR, bioRxiv, medRxiv, SSRN, ..."""
    return bool(name) and bool(_PREPRINT_RE.search(normalize_text(name or "")))


def venue_kind(name: str | None) -> str | None:
    """``"conference"``, ``"journal"`` or ``"series"`` for a well-known venue, else ``None``."""
    if not name:
        return None
    known = _known(_venue_text(name))
    return known[0].kind if known else None


def _core(text: str) -> tuple[str, ...]:
    words = text.split()
    core = tuple(word for word in words if word not in _GENERIC)
    return core or tuple(words)


def _is_subsequence(short: str, long: str) -> bool:
    remaining = iter(long)
    return all(char in remaining for char in short)


def _word_abbreviates(a: str, b: str) -> bool:
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if long.startswith(short):
        return True
    # ISO 4 contractions keep the first letter and drop inner ones: "natl" for "national".
    return short[0] == long[0] and _is_subsequence(short, long)


def _abbreviates(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    return len(a) == len(b) and all(_word_abbreviates(x, y) for x, y in zip(a, b, strict=True))


def _in_series(series_side: tuple[_Venue, ...], other_names: set[str]) -> bool:
    return any(
        venue.kind == _SERIES and not _SERIES_MEMBERS[venue.name].isdisjoint(other_names)
        for venue in series_side
    )


def _related(names_a: set[str], names_b: set[str]) -> bool:
    return any(frozenset((a, b)) in _RELATED for a in names_a for b in names_b)


def compare_venues(cited: str | None, found: str | None) -> VenueRelation:
    """How the cited venue relates to the record's venue.

    ``DIFFERENT_KNOWN`` is returned only when both names map to well-known venues that are
    unrelated, and neither is a workshop or other satellite event, nor a series such as PMLR
    or LNCS. Every other difference is ``DIFFERENT``, which callers report as minor. Preprint
    servers are not special here; callers decide how to treat them.
    """
    a = _venue_text(cited) if cited else ""
    b = _venue_text(found) if found else ""
    if not a or not b:
        return VenueRelation.UNKNOWN
    if a == b:
        return VenueRelation.SAME
    known_a, known_b = _known(a), _known(b)
    names_a = {venue.name for venue in known_a}
    names_b = {venue.name for venue in known_b}
    if (
        not names_a.isdisjoint(names_b)
        or _in_series(known_a, names_b)
        or _in_series(known_b, names_a)
    ):
        return VenueRelation.ALIAS
    core_a, core_b = _core(a), _core(b)
    if core_a == core_b:
        return VenueRelation.SAME
    if _abbreviates(core_a, core_b):
        return VenueRelation.ALIAS
    series_only = (known_a and all(v.kind == _SERIES for v in known_a)) or (
        known_b and all(v.kind == _SERIES for v in known_b)
    )
    if series_only:
        return VenueRelation.UNKNOWN if not (known_a and known_b) else VenueRelation.DIFFERENT
    if not (known_a and known_b):
        return VenueRelation.DIFFERENT
    if _SATELLITE_RE.search(a) or _SATELLITE_RE.search(b) or _related(names_a, names_b):
        return VenueRelation.DIFFERENT
    return VenueRelation.DIFFERENT_KNOWN
