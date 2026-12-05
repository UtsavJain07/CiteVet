"""CiteVet: find invented and incorrect references in papers and .bib files.

>>> from citevet import check_path
>>> report = check_path("refs.bib")  # doctest: +SKIP
>>> [result.verdict for result in report.results]  # doctest: +SKIP

The functions and classes in ``__all__`` are imported when first used, so ``import citevet``
stays quick and does not load the lookup machinery until a check runs.
"""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

# Defined first: modules of this package import them from here.
try:
    __version__ = version("citevet")
except PackageNotFoundError:  # pragma: no cover - only when running from a source tree
    __version__ = "0.0.0"

PROJECT_URL = "https://github.com/UtsavJain07/CiteVet"

if TYPE_CHECKING:
    from citevet.api import (
        acheck_bib_text,
        acheck_path,
        acheck_pdf,
        acheck_tex,
        acheck_text,
        check_bib_text,
        check_path,
        check_pdf,
        check_tex,
        check_text,
    )
    from citevet.config import Settings
    from citevet.errors import CiteVetError, InputError
    from citevet.models import CheckResult, Flag, Report, Verdict

_LAZY: dict[str, str] = {
    "acheck_bib_text": "citevet.api",
    "acheck_path": "citevet.api",
    "check_bib_text": "citevet.api",
    "check_path": "citevet.api",
    "acheck_pdf": "citevet.api",
    "acheck_tex": "citevet.api",
    "acheck_text": "citevet.api",
    "check_pdf": "citevet.api",
    "check_tex": "citevet.api",
    "check_text": "citevet.api",
    "Settings": "citevet.config",
    "CiteVetError": "citevet.errors",
    "InputError": "citevet.errors",
    "CheckResult": "citevet.models",
    "Flag": "citevet.models",
    "Report": "citevet.models",
    "Verdict": "citevet.models",
}
"""Each public name loaded on first use, and the module it comes from."""

__all__ = [
    "PROJECT_URL",
    "CheckResult",
    "CiteVetError",
    "Flag",
    "InputError",
    "Report",
    "Settings",
    "Verdict",
    "__version__",
    "acheck_bib_text",
    "acheck_path",
    "acheck_pdf",
    "acheck_tex",
    "acheck_text",
    "check_bib_text",
    "check_path",
    "check_pdf",
    "check_tex",
    "check_text",
]


def __getattr__(name: str) -> Any:
    """Import a public name from its module the first time it is used (PEP 562)."""
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    # Later lookups find the name directly and never come back here.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
