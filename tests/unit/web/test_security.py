"""Security headers on every response, caching rules, and errors that reveal nothing."""

from __future__ import annotations

import threading

import pytest
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from unit.web.support import (
    Clock,
    FakeChecker,
    TestClient,
    app_client,
    submit,
    wait_for,
    web_settings,
)

from citevet.config import Settings
from citevet.web.app import create_app
from citevet.web.security import masked_path

CSP = (
    "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)
PASTED = "1. Y. LeCun, Y. Bengio and G. Hinton. Deep learning. Nature, 2015.\n"


def assert_secured(response: object) -> None:
    headers = response.headers  # type: ignore[attr-defined]
    assert headers["content-security-policy"] == CSP
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["permissions-policy"] == (
        "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    )
    assert headers["x-frame-options"] == "DENY"
    assert "server" not in headers


def test_every_kind_of_response_carries_the_headers(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate), jobs_per_ip_hour=2, queue_size=1) as client:
        running = submit(client, text=PASTED)
        job = running.json()["id"]
        wait_for(client, job, frozenset({"running"}))
        responses = {
            "start page": client.get("/"),
            "submission": running,
            "live page": client.get(f"/checks/{job}"),
            "status": client.get(f"/api/checks/{job}"),
            "early download": client.get(f"/checks/{job}.html"),
            "static": client.get("/static/check.js"),
            "stylesheet": client.get("/static/report.css"),
            "health": client.get("/healthz"),
            "missing page": client.get("/nowhere"),
            "missing check": client.get("/api/checks/AAAAAAAAAAAAAAAAAAAAAA"),
            "wrong method": client.put("/api/checks"),
            "bad upload": submit(client, forwarded="203.0.113.8"),
            "cross site": client.post(
                "/api/checks", data={"text": PASTED}, headers={"Origin": "https://evil.example"}
            ),
            "queued": submit(client, text=PASTED, forwarded="203.0.113.8"),
            # This address already has a check running.
            "rate limited": submit(client, text=PASTED),
            # Another address may start one, but the one place in the queue is taken.
            "queue full": submit(client, text=PASTED, forwarded="203.0.113.9"),
        }
        with client.stream("GET", f"/api/checks/{job}/events") as stream:
            responses["event stream"] = stream
            gate.set()
            stream.read()
        wait_for(client, job)
        responses["report page"] = client.get(f"/checks/{job}")
        responses["download"] = client.get(f"/checks/{job}.html")
    statuses = {name: response.status_code for name, response in responses.items()}
    assert statuses == {
        "start page": 200,
        "submission": 202,
        "live page": 200,
        "status": 200,
        "early download": 409,
        "static": 200,
        "stylesheet": 200,
        "health": 200,
        "missing page": 404,
        "missing check": 404,
        "wrong method": 405,
        "bad upload": 400,
        "cross site": 403,
        "queued": 202,
        "rate limited": 429,
        "queue full": 503,
        "event stream": 200,
        "report page": 200,
        "download": 200,
    }
    for response in responses.values():
        assert_secured(response)


def test_responses_over_https_ask_browsers_to_keep_to_it(core: Settings) -> None:
    https = {"X-Forwarded-Proto": "https"}
    with app_client(core) as client:
        secure = [client.get(path, headers=https) for path in ("/", "/nowhere", "/static/app.css")]
        plain = client.get("/")
        listed = client.get("/", headers={"X-Forwarded-Proto": "https, http"})
    with app_client(core, trusted_proxies=0) as client:
        direct = client.get("/", headers=https)
    for response in [*secure, listed]:
        assert response.headers["strict-transport-security"] == "max-age=31536000"
    for response in (plain, direct):
        assert "strict-transport-security" not in response.headers


def test_caching_and_indexing(core: Settings) -> None:
    with app_client(core) as client:
        job = submit(client, text=PASTED).json()["id"]
        wait_for(client, job)
        start = client.get("/")
        page = client.get(f"/checks/{job}")
        status = client.get(f"/api/checks/{job}")
        download = client.get(f"/checks/{job}.json")
        static = client.get("/static/app.css")
        stylesheet = client.get("/static/report.css")
    for private in (page, status, download):
        assert private.headers["cache-control"] == "no-store"
        assert private.headers["x-robots-tag"] == "noindex, nofollow"
    assert start.headers["cache-control"] == "no-store"
    assert "x-robots-tag" not in start.headers
    assert static.headers["cache-control"] == "public, max-age=86400"
    assert stylesheet.headers["cache-control"] == "public, max-age=86400"
    # A downloaded report is saved, never shown inside the app's pages.
    assert download.headers["content-disposition"].startswith("attachment;")


def test_pages_load_only_their_own_scripts_and_styles(core: Settings) -> None:
    with app_client(core) as client:
        start = client.get("/").text
    assert "<style" not in start
    assert " style=" not in start
    assert "<script" not in start
    assert "http://" not in start
    assert "https://" not in start.replace('href="https://github.com/UtsavJain07/CiteVet"', "")


def failing_app(core: Settings) -> FastAPI:
    app = create_app(settings=web_settings(), core=core, checker=FakeChecker(), clock=Clock())

    async def boom() -> None:
        raise RuntimeError("password=hunter2 in /srv/secret/path.py")

    async def banner() -> PlainTextResponse:
        return PlainTextResponse("hi", headers={"Server": "MyServer/1.0"})

    app.add_api_route("/boom", boom)
    app.add_api_route("/api/boom", boom)
    app.add_api_route("/banner", banner)
    return app


def test_unexpected_errors_reveal_nothing(core: Settings, caplog: pytest.LogCaptureFixture) -> None:
    with TestClient(failing_app(core)) as client:
        page = client.get("/boom")
        api = client.get("/api/boom")
    assert page.status_code == api.status_code == 500
    assert_secured(page)
    assert_secured(api)
    assert page.headers["content-type"] == "text/html; charset=utf-8"
    assert "Something went wrong" in page.text
    assert api.json() == {"error": "Something went wrong on our side. Please try again later."}
    for body in (page.text, api.text):
        assert "hunter2" not in body
        assert "Traceback" not in body
        assert "RuntimeError" not in body
    assert "hunter2" in caplog.text


def test_server_banner_is_removed(core: Settings) -> None:
    with TestClient(failing_app(core)) as client:
        answer = client.get("/banner")
    assert answer.text == "hi"
    assert "server" not in answer.headers


def test_validation_errors_do_not_echo_the_request(core: Settings) -> None:
    with app_client(core) as client:
        answer = client.post("/api/checks", content=b"\x00secret", headers={"Content-Type": "x"})
    assert answer.status_code == 415
    assert "secret" not in answer.text


@pytest.mark.parametrize(
    ("path", "masked"),
    [
        ("/checks/lPHvCncAqjtBeXRBCXQ13w", "/checks/<id>"),
        ("/checks/lPHvCncAqjtBeXRBCXQ13w.json", "/checks/<id>.json"),
        ("/api/checks/lPHvCncAqjtBeXRBCXQ13w/events", "/api/checks/<id>/events"),
        ("/", "/"),
    ],
)
def test_logged_paths_hide_check_ids(path: str, masked: str) -> None:
    assert masked_path(path) == masked
