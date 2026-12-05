from __future__ import annotations

import json

from unit.report.sample import sample_report

from citevet.models import Report
from citevet.report.json import to_json


def test_json_reads_back_into_the_same_report() -> None:
    report = sample_report()
    assert Report.model_validate_json(to_json(report)) == report


def test_json_has_the_schema_markers_and_every_result() -> None:
    data = json.loads(to_json(sample_report()))
    assert data["schema_version"] == "1"
    assert data["tool"] == "citevet"
    assert data["input"] == "refs.bib"
    assert len(data["results"]) == 10
    first = data["results"][0]
    assert first["verdict"] == "verified"
    assert first["match"]["work"]["url"] == "https://doi.org/10.1038/nature14539"


def test_json_indents_by_default_and_fits_one_line_on_request() -> None:
    report = sample_report()
    assert "\n  " in to_json(report)
    assert "\n" not in to_json(report, indent=None)


def test_json_keeps_non_ascii_text_readable() -> None:
    assert "Veličković" in to_json(sample_report())
