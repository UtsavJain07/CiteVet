from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from fakes import FakeFetcher

from citevet.config import Settings
from citevet.errors import SourceError, SourceUnavailable
from citevet.sources.doiorg import DoiOrgSource, parse_handle_response

HANDLES = "https://doi.org/api/handles/"

Loader = Callable[[str], Any]


@pytest.fixture
def load(fixture_text: Callable[[str], str]) -> Loader:
    def read(name: str) -> Any:
        return json.loads(fixture_text(f"sources/doiorg/{name}.json"))

    return read


def test_recorded_answers(load: Loader) -> None:
    assert parse_handle_response(load("registered")) is True
    assert parse_handle_response(load("missing")) is False


@pytest.mark.parametrize(
    ("payload", "registered"),
    [
        ({"responseCode": 1, "handle": "10.1000/1"}, True),
        ({"responseCode": 200, "handle": "10.1000/1", "values": []}, True),
        ({"responseCode": 100, "handle": "10.1000/1"}, False),
    ],
)
def test_response_codes(payload: dict[str, Any], registered: bool) -> None:
    assert parse_handle_response(payload) is registered


@pytest.mark.parametrize(
    "payload",
    [{"responseCode": 2}, {"responseCode": 402}, {"responseCode": True}, {"handle": "x"}, [], None],
)
def test_errors_and_unexpected_bodies(payload: Any) -> None:
    with pytest.raises(SourceError):
        parse_handle_response(payload)


async def test_registered_doi(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(HANDLES + "10.1016/s0140-6736%2897%2911096-0", load("registered"))

    assert await DoiOrgSource(fetcher, settings).exists("10.1016/S0140-6736(97)11096-0") is True
    [call] = fetcher.calls
    assert call.bucket == "doiorg"
    assert call.kind == "lookup"
    assert call.accept == (200, 404)
    assert call.params == {}


async def test_unregistered_doi(settings: Settings, load: Loader) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(HANDLES + "10.1038/citevet-test-missing-0000", load("missing"), status=404)

    assert (
        await DoiOrgSource(fetcher, settings).exists("10.1038/citevet-test-missing-0000") is False
    )


async def test_http_404_without_a_json_body_means_unregistered(settings: Settings) -> None:
    fetcher = FakeFetcher()
    fetcher.add_text(HANDLES + "10.1038/nature14539", "Not Found", status=404)

    assert await DoiOrgSource(fetcher, settings).exists("10.1038/nature14539") is False


async def test_values_that_are_not_dois_are_never_sent(settings: Settings) -> None:
    fetcher = FakeFetcher()
    source = DoiOrgSource(fetcher, settings)

    assert await source.exists("") is False
    assert await source.exists("not a doi") is False
    assert fetcher.calls == []


async def test_handle_error_code_is_a_source_error(settings: Settings) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(HANDLES + "10.1038/nature14539", {"responseCode": 2, "message": "Error"})

    with pytest.raises(SourceError, match="response code 2"):
        await DoiOrgSource(fetcher, settings).exists("10.1038/nature14539")


@pytest.mark.parametrize(("status", "error"), [(503, SourceError), (202, SourceUnavailable)])
async def test_fetcher_errors_propagate(
    settings: Settings, status: int, error: type[Exception]
) -> None:
    fetcher = FakeFetcher()
    fetcher.add_json(HANDLES + "10.1038/nature14539", {}, status=status)

    with pytest.raises(error):
        await DoiOrgSource(fetcher, settings).exists("10.1038/nature14539")


def test_capabilities() -> None:
    assert DoiOrgSource.name == "doiorg"
    assert DoiOrgSource.core is False
    assert DoiOrgSource.supports_doi is False
    assert DoiOrgSource.supports_search is False
