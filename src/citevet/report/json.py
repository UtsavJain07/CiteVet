"""The JSON report: the :class:`~citevet.models.Report` model as it is, schema version included.

Every field is written, including empty ones, so consumers can rely on the keys being present.
Non-ASCII text is written as UTF-8 rather than as ``\\u`` escapes.
"""

from __future__ import annotations

from citevet.models import Report

__all__ = ["to_json"]


def to_json(report: Report, *, indent: int | None = 2) -> str:
    """``report`` as a JSON document; ``indent=None`` writes it on one line.

    :meth:`Report.model_validate_json <pydantic.BaseModel.model_validate_json>` reads it back.
    """
    return report.model_dump_json(indent=indent)
