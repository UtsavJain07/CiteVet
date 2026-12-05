from __future__ import annotations

import pytest
from unit.report.sample import (
    cant_check,
    duplicate,
    incomplete,
    mismatch,
    not_found,
    preprint,
    reference,
    retracted,
    sample_report,
    verified,
    verified_with_note,
)

from citevet.models import (
    Attempt,
    AttemptStatus,
    CheckResult,
    FieldName,
    Flag,
    Issue,
    Match,
    Reference,
    Severity,
    Verdict,
    Work,
)
from citevet.report.labels import (
    VERDICT_LABELS,
    attempt_text,
    duration_text,
    evidence_url,
    flag_counts,
    flag_labels,
    issue_text,
    issues_in_order,
    line_number,
    needs_attention,
    new_information,
    ordered,
    plural,
    printable,
    source_label,
    title_text,
    verdict_counts,
)


@pytest.mark.parametrize(
    ("verdict", "shown"),
    [
        (Verdict.VERIFIED, "✓ Verified"),
        (Verdict.MISMATCH, "⚠ Mismatch"),
        (Verdict.NOT_FOUND, "✗ Not found"),
        (Verdict.CANT_CHECK, "– Can't check"),
        (Verdict.INCOMPLETE, "⏸ Incomplete"),
    ],
)
def test_every_verdict_has_a_symbol_label_and_style(verdict: Verdict, shown: str) -> None:
    label = VERDICT_LABELS[verdict]
    assert str(label) == shown
    assert label.style


def test_source_label_uses_report_names_and_falls_back_to_the_key() -> None:
    assert source_label("semanticscholar") == "Semantic Scholar"
    assert source_label("doiorg") == "doi.org"
    assert source_label("someindex") == "someindex"


def test_plural() -> None:
    assert plural(1, "reference") == "1 reference"
    assert plural(0, "reference") == "0 references"
    assert plural(2, "entry", "entries") == "2 entries"


def test_problems_come_first_in_fixing_order_then_verified_in_input_order() -> None:
    results = sample_report().results
    keys = [result.reference.id for result in ordered(results)]
    assert keys == [
        "smith2019graph",
        "nguyen2021quantum",
        "odd|key`<i>",
        "wakefield1998",
        "lecun2015nature",
        "chen2021survey",
        "pytorch",
        "lecun2015deep",
        "he2016residual",
        "vaswani2017attention",
    ]


def test_needs_attention_covers_problems_retractions_and_duplicates_only() -> None:
    assert needs_attention(mismatch())
    assert needs_attention(not_found())
    assert needs_attention(incomplete())
    assert needs_attention(cant_check())
    assert needs_attention(retracted())
    assert needs_attention(duplicate())
    assert not needs_attention(verified())
    assert not needs_attention(verified_with_note())
    assert not needs_attention(preprint())


def test_flag_labels_name_their_target_most_serious_first() -> None:
    labels = flag_labels(retracted())
    assert [str(label) for label in labels] == [
        "Retracted",
        "DOI available: 10.1016/s0140-6736(97)11096-0",
    ]
    assert labels[1].target_is_doi
    assert str(flag_labels(duplicate())[0]) == "Duplicate of lecun2015deep"
    assert str(flag_labels(preprint())[0]) == "Published version: 10.5555/3295222.3295349"


def test_flag_labels_read_well_without_a_target() -> None:
    result = verified().model_copy(
        update={"flags": [Flag.DOI_SUGGESTED, Flag.PUBLISHED_VERSION, Flag.DUPLICATE]}
    )
    assert [str(label) for label in flag_labels(result)] == [
        "Duplicate",
        "Published version available",
        "DOI available",
    ]


def test_counts_are_phrased_for_people_problems_first() -> None:
    report = sample_report()
    assert [phrase for _, phrase in verdict_counts(report)] == [
        "1 mismatch",
        "2 not found",
        "1 incomplete",
        "1 can't check",
        "5 verified",
    ]
    assert [phrase for _, phrase in flag_counts(report)] == [
        "1 retracted",
        "1 duplicate",
        "1 published version available",
        "2 DOIs to add",
    ]


def test_counts_leave_out_absent_verdicts() -> None:
    report = sample_report().model_copy(update={"results": [mismatch(), mismatch()]})
    assert verdict_counts(report) == [(Verdict.MISMATCH, "2 mismatches")]
    assert flag_counts(report) == []


def _issue(message: str, found: str | None, severity: Severity = Severity.MAJOR) -> Issue:
    return Issue(field=FieldName.TITLE, severity=severity, message=message, found=found)


def test_issue_text_adds_what_the_record_holds_when_the_message_does_not_say() -> None:
    issue = _issue("Title does not match the record", "Graph Attention Networks")
    assert issue_text(issue) == "Title does not match the record (record: Graph Attention Networks)"


def test_issue_text_does_not_repeat_a_value_already_in_the_message() -> None:
    issue = _issue("Year differs: cited 2015, record 2016", "2016")
    assert issue_text(issue) == "Year differs: cited 2015, record 2016"


def test_issue_text_shortens_long_record_values() -> None:
    issue = _issue("Title does not match the record", "word " * 40)
    assert len(issue_text(issue)) < 130
    assert issue_text(issue).endswith("…)")


def test_major_issues_come_first() -> None:
    minor = _issue("Year differs: cited 2019, record 2018", None, Severity.MINOR)
    major = _issue("Venue differs: cited CVPR, record ICLR", None)
    assert issues_in_order([minor, major]) == [major, minor]


def test_new_information_skips_the_issue_a_summary_already_states() -> None:
    result = mismatch()
    first, second = (issue for issue in result.issues if issue.severity is Severity.MAJOR)
    assert not new_information(first, result.summary)
    assert new_information(second, result.summary)


def _matched(work: Work) -> CheckResult:
    match = Match(work=work, method="search", title_score=99.0, author_match=True)
    return CheckResult(
        reference=reference("key", 1, "A title"),
        verdict=Verdict.VERIFIED,
        summary="Matches",
        match=match,
    )


def test_evidence_url_prefers_the_record_link_then_doi_then_arxiv() -> None:
    work = Work(source="openalex", id="W1", url="https://openalex.org/W1", doi="10.1/x")
    assert evidence_url(_matched(work)) == "https://openalex.org/W1"
    work = Work(source="crossref", id="10.1/x", doi="10.1/x", arxiv_id="1706.03762")
    assert evidence_url(_matched(work)) == "https://doi.org/10.1/x"
    work = Work(source="semanticscholar", id="abc", arxiv_id="1706.03762")
    assert evidence_url(_matched(work)) == "https://arxiv.org/abs/1706.03762"
    assert evidence_url(_matched(Work(source="dblp", id="x"))) is None
    assert evidence_url(not_found()) is None


def test_line_number_and_title_survive_missing_fields() -> None:
    bare = Reference(id="k", index=0, raw="@misc{k}", key="k")
    assert line_number(bare) is None
    assert title_text(bare) is None
    assert line_number(reference("k", 12, None)) == 12


def test_title_text_collapses_whitespace_and_shortens() -> None:
    ref = reference("k", 1, "A   title\nover two lines " + "x" * 200)
    text = title_text(ref, 40)
    assert text is not None
    assert text.startswith("A title over two lines")
    assert len(text) == 40


def test_title_text_shows_the_whole_string_of_a_typed_reference() -> None:
    typed = Reference(id="ref-1", index=0, raw="Smith, J. (2020). A typed reference. Nature.")
    assert title_text(typed) == "Smith, J. (2020). A typed reference. Nature."


@pytest.mark.parametrize(
    ("attempt", "text"),
    [
        (
            Attempt(source="crossref", method="search", status=AttemptStatus.NO_MATCH),
            "Crossref search: no match",
        ),
        (
            Attempt(
                source="openalex",
                method="search",
                status=AttemptStatus.UNAVAILABLE,
                detail="daily budget used up",
            ),
            "OpenAlex search: unavailable (daily budget used up)",
        ),
        (
            Attempt(
                source="crossref",
                method="doi",
                status=AttemptStatus.MATCH,
                candidates=1,
                cached=True,
                elapsed_ms=40,
            ),
            "Crossref DOI lookup: match, 1 candidate, cached",
        ),
        (
            Attempt(
                source="semanticscholar",
                method="search",
                status=AttemptStatus.ERROR,
                elapsed_ms=812,
            ),
            "Semantic Scholar search: failed, 812 ms",
        ),
        (
            Attempt(source="arxiv", method="arxiv_id", status=AttemptStatus.MATCH),
            "arXiv id lookup: match",
        ),
    ],
)
def test_attempt_text(attempt: Attempt, text: str) -> None:
    assert attempt_text(attempt) == text


@pytest.mark.parametrize(
    ("seconds", "text"),
    [(0.03, "under 0.1 s"), (0.4, "0.4 s"), (12.34, "12.3 s"), (912.4, "15 min 12 s")],
)
def test_duration_text(seconds: float, text: str) -> None:
    assert duration_text(seconds) == text


def test_printable_drops_control_characters_but_keeps_text() -> None:
    hostile = "Deep\x1b]0;retitled\x07 learning\x1b[2J\x9b31m\x7f\tnext\nline é ✓"
    assert printable(hostile) == "Deep]0;retitled learning[2J31m\tnext\nline é ✓"
