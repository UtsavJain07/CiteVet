from __future__ import annotations

from citevet.llm.schemas import (
    MAX_AUTHORS,
    REFERENCE_BATCH,
    check_strict,
    nullable,
    strict_object,
)


def test_the_reference_batch_schema_follows_strict_mode() -> None:
    assert check_strict(REFERENCE_BATCH) == []
    item = REFERENCE_BATCH["properties"]["references"]["items"]
    assert item["required"] == ["number", "title", "authors", "year", "venue"]
    assert item["properties"]["title"] == {"type": ["string", "null"]}
    assert MAX_AUTHORS == 8


def test_strict_object_requires_every_property_and_nothing_else() -> None:
    schema = strict_object({"a": {"type": "string"}, "b": nullable("integer")})
    assert schema == {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": ["integer", "null"]}},
        "required": ["a", "b"],
        "additionalProperties": False,
    }


def test_check_strict_finds_problems_at_any_depth() -> None:
    loose = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {"type": "object", "properties": {"x": {"type": "string"}}},
            },
            "choice": {"anyOf": [{"type": "object", "properties": {}, "required": []}]},
        },
        "required": ["items"],
        "additionalProperties": False,
    }
    problems = check_strict(loose)
    assert "$: every property must be required" in problems
    assert "$.items[]: additionalProperties must be false" in problems
    assert "$.items[]: every property must be required" in problems
    assert "$.choice.anyOf[0]: additionalProperties must be false" in problems
