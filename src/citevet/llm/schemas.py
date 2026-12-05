"""JSON schemas for answers from the language model, in the strict form Groq enforces.

With ``response_format`` ``json_schema`` and ``strict: true``, decoding is constrained to the
schema, so every answer parses. Strict mode accepts a subset of JSON Schema: every object lists
all of its properties under ``required`` and sets ``additionalProperties`` to false, and an
optional value is a union with ``null``. :func:`strict_object` builds objects that follow these
rules and :func:`check_strict` lists what breaks them.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = [
    "MAX_AUTHORS",
    "REFERENCE_BATCH",
    "REFERENCE_BATCH_NAME",
    "check_strict",
    "nullable",
    "strict_object",
]

MAX_AUTHORS = 8
"""Authors asked for per reference; longer lists are cut and marked as truncated."""


def nullable(type_name: str) -> dict[str, Any]:
    """A value of JSON type ``type_name`` or ``null``."""
    return {"type": [type_name, "null"]}


def strict_object(properties: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """An object schema with every property required and no others allowed."""
    return {
        "type": "object",
        "properties": {name: dict(schema) for name, schema in properties.items()},
        "required": list(properties),
        "additionalProperties": False,
    }


def check_strict(schema: Mapping[str, Any], path: str = "$") -> list[str]:
    """Every place where ``schema`` breaks the strict-mode rules; empty when it follows them."""
    problems: list[str] = []
    types = schema.get("type")
    is_object = types == "object" or (isinstance(types, list) and "object" in types)
    if is_object:
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is not False:
            problems.append(f"{path}: additionalProperties must be false")
        if sorted(schema.get("required", [])) != sorted(properties):
            problems.append(f"{path}: every property must be required")
        for name, child in properties.items():
            problems += check_strict(child, f"{path}.{name}")
    if isinstance(schema.get("items"), Mapping):
        problems += check_strict(schema["items"], f"{path}[]")
    for keyword in ("anyOf", "oneOf", "allOf"):
        for index, child in enumerate(schema.get(keyword, [])):
            problems += check_strict(child, f"{path}.{keyword}[{index}]")
    for name, child in schema.get("$defs", {}).items():
        problems += check_strict(child, f"{path}.$defs.{name}")
    return problems


REFERENCE_BATCH_NAME = "reference_batch"
REFERENCE_BATCH: dict[str, Any] = strict_object(
    {
        "references": {
            "type": "array",
            "items": strict_object(
                {
                    "number": {"type": "integer"},
                    "title": nullable("string"),
                    "authors": {"type": "array", "items": {"type": "string"}},
                    "year": nullable("integer"),
                    "venue": nullable("string"),
                }
            ),
        }
    }
)
"""The fields of each numbered reference in a batch, as printed in it."""
