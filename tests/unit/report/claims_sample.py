"""A hand-built report of a LaTeX source with claims, for the renderer and command-line tests."""

from __future__ import annotations

from unit.report.sample import CREATED, mismatch, not_found, verified

from citevet.models import ClaimCheck, ClaimLabel, Location, Report, RunStats

QUOTE = "learn representations of data with multiple levels of abstraction"
HOSTILE_SENTENCE = (
    "Pipes | `ticks` <script>alert(1)</script> @someone #12 [x](https://e.com) \x1b]2;X\x07"
)


def claim(
    label: ClaimLabel,
    sentence: str,
    line: int,
    *,
    quote: str | None = None,
    reason: str = "The abstract says otherwise.",
    model: str | None = "openai/gpt-oss-120b",
    file: str = "sections/intro.tex",
) -> ClaimCheck:
    return ClaimCheck(
        sentence=sentence,
        location=Location(file=file, line=line),
        label=label,
        quote=quote,
        reason=reason,
        model=model,
    )


def latex_report() -> Report:
    lecun = verified().model_copy(
        update={
            "reference": verified().reference.model_copy(
                update={"location": Location(file="refs.bib", line=1, end_line=7)}
            ),
            "claims": [
                claim(
                    ClaimLabel.SUPPORTED, "Deep nets learn layers [lecun2015deep].", 12, quote=QUOTE
                ),
                claim(
                    ClaimLabel.NOT_SUPPORTED,
                    "Deep learning needs no data [lecun2015deep].",
                    30,
                    quote="learn representations of data",
                ),
                claim(
                    ClaimLabel.CANT_TELL,
                    "It was cheap to train [lecun2015deep].",
                    41,
                    reason="no abstract available",
                    model=None,
                ),
            ],
        }
    )
    graph = mismatch()
    graph = graph.model_copy(
        update={
            "reference": graph.reference.model_copy(
                update={"index": 1, "location": Location(file="refs.bib", line=25, end_line=31)}
            ),
            "claims": [claim(ClaimLabel.CANT_TELL, HOSTILE_SENTENCE, 50, reason="Silent.")],
        }
    )
    ghost = not_found().model_copy(
        update={
            "reference": not_found().reference.model_copy(
                update={"index": 2, "location": Location(file="refs.bib", line=33, end_line=39)}
            )
        }
    )
    return Report(
        version="0.6.0",
        created_at=CREATED,
        input="paper.tex",
        results=[lecun, graph, ghost],
        stats=RunStats(
            references=3,
            claims=4,
            claims_judged=3,
            claim_llm_calls=2,
            claim_llm_tokens=1830,
            claim_llm_cache_hits=1,
        ),
    )
