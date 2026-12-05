"""The CiteVet web app: upload a .bib file, a PDF or a pasted list and watch it being checked.

It needs the ``web`` extra (``pip install 'citevet[web]'``) and runs as one process, because
checks wait in an in-memory queue: ``uvicorn citevet.web.app:app``. The settings, all read from
the environment, are described in :mod:`citevet.web.settings`.
"""

from __future__ import annotations

import importlib.util

_EXTRA = ("fastapi", "jinja2", "python_multipart")
"""Modules of the ``web`` extra that the app imports."""

_missing = [name for name in _EXTRA if importlib.util.find_spec(name) is None]
if _missing:
    raise ImportError(
        "The CiteVet web app needs the optional 'web' dependencies, which are not installed "
        f"(missing: {', '.join(_missing)}). Install them with: pip install 'citevet[web]'"
    )
