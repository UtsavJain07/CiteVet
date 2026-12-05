"""Recorded answers of the scholarly APIs, served to the offline end-to-end tests.

Every response comes from ``tests/fixtures/sources``; requests that find nothing get the short
"no hits" bodies each API really sends. A request no test expects fails the test.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from fakes import FakeFetcher

from citevet.net.types import HttpResponse

FIXTURES = Path(__file__).parents[1] / "fixtures" / "sources"

MISSING_DOI = "10.1038/citevet-test-missing-0000"
FAILING_TITLE = "federated distillation"

_JSON = "application/json"
_ATOM = "application/atom+xml"
_HTML = "text/html; charset=utf-8"
_NO_OPENALEX_HITS = {"meta": {"count": 0, "page": 1, "per_page": 5}, "results": []}
_NO_TITLE_MATCH = {"error": "Title match not found"}


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _reply(status: int, body: str | Any, content_type: str = _JSON) -> tuple[int, str, str]:
    text = body if isinstance(body, str) else json.dumps(body)
    return status, text, content_type


def serve(url: str, params: Mapping[str, Any]) -> tuple[int, str, str]:
    """``(status, body, content type)`` the real APIs give for these requests."""
    parts = urlsplit(url)
    host, path = parts.netloc, unquote(parts.path)
    if host == "api.crossref.org":
        return _crossref(path, params)
    if host == "api.datacite.org" and path == f"/dois/{MISSING_DOI}":
        return _reply(404, _fixture("datacite/missing.json"))
    if host == "doi.org" and path == f"/api/handles/{MISSING_DOI}":
        return _reply(404, _fixture("doiorg/missing.json"))
    if host == "export.arxiv.org":
        name = "batch.xml" if "id_list" in params else "search_attention.xml"
        return _reply(200, _fixture(f"arxiv/{name}"), _ATOM)
    if host == "api.semanticscholar.org":
        if "Literature Graph" in str(params.get("query")):
            return _reply(200, _fixture("semanticscholar/match_literature_graph.json"))
        return _reply(404, _NO_TITLE_MATCH)
    if host == "api.openalex.org":
        if "bert" in str(params.get("search.title")):
            return _reply(200, _fixture("openalex/search_title.json"))
        return _reply(200, _NO_OPENALEX_HITS)
    if host == "openlibrary.org" and params.get("bibkeys") == "ISBN:9780262035613":
        return _reply(200, _fixture("openlibrary/books_isbn_deep_learning.json"))
    if host == "dblp.org":
        return _reply(202, _fixture("dblp/bot_check.html"), _HTML)
    raise AssertionError(f"unexpected request: {url} {dict(params)}")


def _crossref(path: str, params: Mapping[str, Any]) -> tuple[int, str, str]:
    if path == "/works":
        if FAILING_TITLE in str(params.get("query.bibliographic")):
            return _reply(503, {"status": "error", "message": "Service unavailable"})
        # Crossref returns its best guesses for any query; these must all be rejected.
        return _reply(200, _fixture("crossref/search_bibliographic.json"))
    lookups = {
        "/works/10.1038/nature14539": "crossref/work_journal_article.json",
        "/works/10.1016/s0140-6736(97)11096-0": "crossref/work_retracted.json",
    }
    if path in lookups:
        return _reply(200, _fixture(lookups[path]))
    if path == f"/works/{MISSING_DOI}":
        return _reply(404, _fixture("crossref/work_missing.txt"), "text/plain")
    raise AssertionError(f"unexpected Crossref request: {path}")


def recorded_fetcher() -> FakeFetcher:
    def respond(call: Any) -> HttpResponse:
        status, text, content_type = serve(call.url, call.params)
        return HttpResponse(status, call.url, text, {"content-type": content_type})

    fetcher = FakeFetcher()
    fetcher.add("https://*", respond)
    return fetcher
