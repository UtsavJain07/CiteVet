"""The web app through its HTTP interface, with the lookups replaced by a stand-in."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import SecretStr
from starlette.requests import Request
from unit.web.support import (
    Clock,
    FakeChecker,
    app_client,
    bib_entries,
    events_of,
    parse_events,
    submit,
    wait_for,
    web_settings,
)

from citevet.config import Settings
from citevet.models import Attempt, AttemptStatus, CheckResult, Report, SourceStats, Verdict
from citevet.web import reports
from citevet.web.app import WebError, create_app
from citevet.web.jobs import CheckRequest

SCRIPT_TITLE = "<script>alert(1)</script> & friends"
HOSTILE_BIB = f"@article{{evil,\n  title = {{{SCRIPT_TITLE}}},\n  year = {{2020}}\n}}\n"
TWO_VERIFIED = {"verified": 2, "mismatch": 0, "not_found": 0, "cant_check": 0, "incomplete": 0}
PASTED = (
    "1. Y. LeCun, Y. Bengio and G. Hinton. Deep learning. Nature, 521:436-444, 2015.\n"
    "2. A. Vaswani et al. Attention is all you need. In NeurIPS, 2017.\n"
)


def with_groq(core: Settings) -> Settings:
    return core.model_copy(update={"groq_api_key": SecretStr("gsk_test_web_0123456789")})


# --- the start page -----------------------------------------------------------------------------


def test_start_page_offers_upload_paste_and_privacy_notice(core: Settings) -> None:
    with app_client(core) as client:
        page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"] == "text/html; charset=utf-8"
    html = page.text
    assert '<form class="card" method="post" action="/checks"' in html
    assert 'enctype="multipart/form-data"' in html
    assert '<label for="file">' in html
    assert 'id="file" name="file" type="file"' in html
    assert '<label for="text">' in html
    assert "What happens to your references" in html
    assert "never saved" in html
    assert "Crossref, DataCite, doi.org, OpenAlex, Semantic Scholar, arXiv" in html
    assert "kept in this server's memory for 1 hour after the check finishes" in html
    assert "up to 2 MB" in html
    assert "PDF up to 15 MB" in html
    assert "Up to 150 references per check, and 6 checks per hour (20 a day)" in html
    # No language-model key on the server: no checkbox and no mention of Groq.
    assert 'name="llm"' not in html
    assert "Groq" not in html
    assert "<script" not in html


def test_every_privacy_statement_says_what_is_kept_where_and_for_how_long(
    core: Settings,
) -> None:
    with app_client(with_groq(core)) as client:
        html = client.get("/").text
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", html))
    for sentence in (
        "Your file or text is held in this server's memory until its references have been "
        "read, then dropped; it is never saved.",
        "Only a PDF touches the disk: it is written to a temporary file while its text is read, "
        "and deleted straight after.",
        "The results, which include your references, are kept in this server's memory for 1 "
        "hour after the check finishes, then deleted.",
        "the search queries (which hold reference titles and author names) and the answers to "
        "them are cached on this server's temporary disk, as are the language model's answers, "
        "for at most 1 hour; a restart deletes them sooner.",
        "Reports do not say which answers came from the cache.",
        "Your IP address (for IPv6, its /56 network) is held in this server's memory only, as a "
        "counter for the limits above, for up to a day after your last check.",
        "Starting a check leaves one cookie in your browser for a day, holding that check's "
        "link so this page can point you back to it.",
        "This demo keeps each check's results in memory for 1 hour after it finishes, then "
        "deletes them;",
    ):
        assert sentence in text, sentence
    assert "stores nothing" not in text
    assert "no accounts, cookies" not in text


def test_the_cache_is_not_mentioned_when_it_is_off(core: Settings) -> None:
    with app_client(core.model_copy(update={"use_cache": False})) as client:
        html = client.get("/").text
    assert "cached on this server" not in html


def test_language_model_checkbox_only_with_a_groq_key_and_off_by_default(core: Settings) -> None:
    with app_client(with_groq(core)) as client:
        html = client.get("/").text
    checkbox = re.search(r"<input id=\"llm\"[^>]*>", html)
    assert checkbox is not None
    assert "checked" not in checkbox.group(0)
    assert "disabled" not in checkbox.group(0)
    assert '<label for="llm">' in html
    assert "sent to Groq" in html


def test_checkbox_is_disabled_once_the_daily_language_model_limit_is_reached(
    core: Settings,
) -> None:
    with app_client(with_groq(core), llm_jobs_per_day=0) as client:
        html = client.get("/").text
    assert re.search(r"<input id=\"llm\"[^>]* disabled>", html)
    assert "reached its limit for today" in html


def test_healthz(core: Settings) -> None:
    with app_client(core) as client:
        answer = client.get("/healthz")
    assert answer.status_code == 200
    assert answer.json() == {"status": "ok"}


def test_static_files_and_report_stylesheet(core: Settings) -> None:
    with app_client(core) as client:
        script = client.get("/static/check.js")
        css = client.get("/static/report.css?v=1")
        app_css = client.get("/static/app.css")
    assert script.status_code == 200
    assert "EventSource" in script.text
    assert script.headers["content-type"].startswith("text/javascript")
    assert css.headers["content-type"] == "text/css; charset=utf-8"
    assert "prefers-color-scheme: dark" in css.text
    assert app_css.status_code == 200


def test_api_documentation_pages_are_off(core: Settings) -> None:
    with app_client(core) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404


# --- starting checks ----------------------------------------------------------------------------


def test_api_submission_answers_202_with_id_and_position(core: Settings) -> None:
    with app_client(core) as client:
        answer = submit(client, file=("refs.bib", bib_entries(2).encode()))
        assert answer.status_code == 202
        body = answer.json()
        assert set(body) == {"id", "position"}
        assert re.fullmatch(r"[A-Za-z0-9_-]{22}", body["id"])
        assert body["position"] == 0
        assert answer.headers["location"] == f"/api/checks/{body['id']}"
        status = wait_for(client, body["id"])
    assert status["status"] == "done"
    assert status["input"] == "refs.bib"
    assert status["kind"] == "bib"
    assert status["done"] == status["total"] == 2
    report = Report.model_validate(status["report"])
    assert [result.reference.id for result in report.results] == ["ref1", "ref2"]
    assert report.results[0].reference.location is not None
    assert report.results[0].reference.location.line == 1


def test_each_check_gets_its_own_id(core: Settings) -> None:
    with app_client(core) as client:
        ids = {
            submit(client, text=PASTED, forwarded=f"203.0.113.{number}").json()["id"]
            for number in range(5)
        }
    assert len(ids) == 5


def test_form_submission_redirects_to_the_check_page(core: Settings) -> None:
    with app_client(core) as client:
        answer = submit(client, text=PASTED, path="/checks")
        assert answer.status_code == 303
        location = answer.headers["location"]
        assert re.fullmatch(r"/checks/[A-Za-z0-9_-]{22}", location)
        status = wait_for(client, location.rsplit("/", 1)[1])
    assert status["kind"] == "text"
    assert status["input"] == "pasted text"
    assert status["total"] == 2


def test_pasted_bibtex_is_read_as_bibtex(core: Settings) -> None:
    checker = FakeChecker()
    with app_client(core, checker) as client:
        job = submit(client, text="% my refs\n" + bib_entries(3)).json()["id"]
        status = wait_for(client, job)
    assert status["kind"] == "bib"
    assert [ref.id for ref in checker.requests[0].references] == ["ref1", "ref2", "ref3"]


def test_form_errors_are_pages_and_api_errors_are_json(core: Settings) -> None:
    with app_client(core) as client:
        page = submit(client, path="/checks")
        api = submit(client)
    assert page.status_code == api.status_code == 400
    assert page.headers["content-type"].startswith("text/html")
    assert "Choose a file or paste some references first." in page.text
    assert api.json() == {"error": "Choose a file or paste some references first."}


def test_cross_site_form_posts_are_refused(core: Settings) -> None:
    with app_client(core) as client:
        answer = client.post(
            "/checks",
            data={"text": PASTED},
            files={"file": ("", b"", "application/octet-stream")},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        same = client.post(
            "/api/checks",
            data={"text": PASTED},
            files={"file": ("", b"", "application/octet-stream")},
            headers={"Sec-Fetch-Site": "same-origin"},
        )
    assert answer.status_code == 403
    assert same.status_code == 202


@pytest.mark.parametrize(
    ("origin", "status"),
    [
        ("https://evil.example", 403),
        ("null", 403),
        ("http://testserver.evil.example", 403),
        ("http://testserver", 202),
        ("http://testserver:80", 202),
        ("HTTP://TESTSERVER", 202),
    ],
)
@pytest.mark.parametrize("path", ["/checks", "/api/checks"])
def test_submissions_from_another_origin_are_refused(
    core: Settings, origin: str, status: int, path: str
) -> None:
    with app_client(core) as client:
        answer = client.post(
            path,
            data={"text": PASTED},
            files={"file": ("", b"", "application/octet-stream")},
            headers={"Origin": origin},
            follow_redirects=False,
        )
    expected = 303 if status == 202 and path == "/checks" else status
    assert answer.status_code == expected
    if status == 403:
        assert "Checks can only be started from this site" in answer.text


def test_language_model_help_is_refused_when_the_server_has_no_key(core: Settings) -> None:
    with app_client(core) as client:
        answer = submit(client, text=PASTED, llm=True)
    assert answer.status_code == 400
    assert answer.json()["error"] == "Language-model help is not available on this server."


def test_language_model_help_reaches_the_checker_when_asked_for(core: Settings) -> None:
    checker = FakeChecker()
    with app_client(with_groq(core), checker) as client:
        first = wait_for(client, submit(client, text=PASTED, llm=True).json()["id"])
        second = wait_for(client, submit(client, text=PASTED).json()["id"])
    assert [request.llm for request in checker.requests] == [True, False]
    assert first["llm"] is True
    assert second["llm"] is False


def test_daily_language_model_limit_runs_the_check_without_it(core: Settings) -> None:
    checker = FakeChecker()
    with app_client(with_groq(core), checker, llm_jobs_per_day=1) as client:
        wait_for(client, submit(client, text=PASTED, llm=True).json()["id"])
        status = wait_for(client, submit(client, text=PASTED, llm=True).json()["id"])
    assert [request.llm for request in checker.requests] == [True, False]
    notice = "Language-model help has reached its limit for today"
    assert any(text.startswith(notice) for text in status["notices"])
    assert any(text.startswith(notice) for text in status["report"]["warnings"])


# --- reading the input --------------------------------------------------------------------------


def test_only_the_first_references_are_checked_with_a_clear_message(core: Settings) -> None:
    checker = FakeChecker()
    with app_client(core, checker, max_references=3) as client:
        job = submit(client, file=("long.bib", bib_entries(5).encode())).json()["id"]
        status = wait_for(client, job)
        page = client.get(f"/checks/{job}").text
    assert [ref.id for ref in checker.requests[0].references] == ["ref1", "ref2", "ref3"]
    message = (
        "Only the first 3 of 5 references were checked: the online demo checks at most 3 at a "
        "time. The command-line tool has no such limit."
    )
    assert status["notices"] == [message]
    assert status["report"]["warnings"][0] == message
    assert status["total"] == 3
    assert message in page


def test_bibtex_with_too_many_entries_is_refused_before_it_is_read(core: Settings) -> None:
    checker = FakeChecker()
    with app_client(core, checker, max_references=3) as client:
        at_limit = submit(client, file=("six.bib", bib_entries(6).encode()))
        wait_for(client, at_limit.json()["id"])
        too_many = submit(client, file=("seven.bib", bib_entries(7).encode()))
        one_line = submit(client, file=("line.bib", ("@misc{,title={x}}" * 7).encode()))
        pasted = submit(client, text="@misc{,title={x}}\n" * 7, path="/checks")
        hidden = submit(client, file=("refs.txt", ("x " + "@misc{,title={x}}" * 7).encode()))
    assert at_limit.status_code == 202
    assert too_many.status_code == one_line.status_code == pasted.status_code == 413
    assert too_many.json()["error"] == (
        "seven.bib holds more than 6 BibTeX entries. The online demo reads at most 6 and checks "
        "the first 3; split the file, or use the command-line tool, which has no such limit."
    )
    assert "The pasted text holds more than 6 BibTeX entries." in pasted.text
    # A text file that does not look like BibTeX is read by the text reader in its worker.
    assert hidden.status_code == 202
    assert len(checker.requests) == 2


def test_warnings_about_the_input_are_capped(core: Settings) -> None:
    repeated = "".join(f"@misc{{same, title = {{Title {n}}}}}\n" for n in range(8))
    with app_client(core, max_warnings=3) as client:
        status = wait_for(client, submit(client, file=("dup.bib", repeated.encode())).json()["id"])
    warnings = status["report"]["warnings"]
    assert len(warnings) == 4
    assert all("is used more than once" in warning for warning in warnings[:3])
    assert warnings[3] == "And 4 more warnings about the input, not shown."


def test_bibtex_problems_become_report_warnings(core: Settings) -> None:
    broken = bib_entries(1) + "\n@article{broken,\n  title = {Unclosed\n"
    with app_client(core) as client:
        status = wait_for(client, submit(client, file=("refs.bib", broken.encode())).json()["id"])
    assert status["status"] == "done"
    assert any(warning.startswith("line ") for warning in status["report"]["warnings"])


def test_input_without_references_fails_with_the_reason(core: Settings) -> None:
    with app_client(core) as client:
        job = submit(client, file=("empty.bib", b"no entries in here\n")).json()["id"]
        status = wait_for(client, job)
        page = client.get(f"/checks/{job}")
    assert status["status"] == "failed"
    assert status["error"] == "No BibTeX entries could be read from empty.bib."
    assert "report" not in status
    assert page.status_code == 200
    assert "The check could not finish" in page.text
    assert "No BibTeX entries could be read from empty.bib." in page.text


def test_latin1_text_is_read_with_a_warning(core: Settings) -> None:
    data = bib_entries(1, title="Caf\xe9 society").encode("latin-1")
    with app_client(core) as client:
        status = wait_for(client, submit(client, file=("refs.bib", data)).json()["id"])
    assert status["report"]["results"][0]["reference"]["title"] == "Café society 1"
    assert "read as Latin-1" in status["report"]["warnings"][0]


# --- following a check --------------------------------------------------------------------------


def test_event_stream_shape(core: Settings) -> None:
    gate = threading.Event()
    checker = FakeChecker(gate=gate, verdicts={"ref2": Verdict.NOT_FOUND})
    with app_client(core, checker) as client:
        job = submit(client, file=("refs.bib", bib_entries(3).encode())).json()["id"]
        wait_for(client, job, frozenset({"running"}))
        with client.stream("GET", f"/api/checks/{job}/events") as response:
            assert response.status_code == 200
            assert response.headers["content-type"] == "text/event-stream; charset=utf-8"
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["x-accel-buffering"] == "no"
            assert "content-encoding" not in response.headers
            gate.set()
            events = parse_events(response.read().decode("utf-8"))
    assert events[0] == ("retry", 5000)
    names = [name for name, _ in events[1:]]
    # A watcher sees where the job stands when it connects, then every later change.
    assert names[0] == "progress"
    assert [name for name in names if name != "progress"] == ["result"] * 3 + ["done"]
    results = [data for name, data in events if name == "result"]
    assert [data["done"] for data in results] == [1, 2, 3]
    assert all(data["total"] == 3 for data in results)
    assert results[1]["result"] == {
        "index": 1,
        "id": "ref2",
        "verdict": "not_found",
        "label": "✗ Not found",
        "tone": "cv-not-found",
        "title": "A study of things 2",
        "where": "line 6",
        "summary": "Checked ref2",
        "attention": True,
    }
    progress = [data for name, data in events if name == "progress"]
    assert all(set(data) == {"stage", "done", "total"} for data in progress)
    assert events[-1][1] == {
        "references": 3,
        "counts": {"verified": 2, "mismatch": 0, "not_found": 1, "cant_check": 0, "incomplete": 0},
    }


def test_event_stream_follows_a_running_check_from_the_start(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate)) as client:
        job = submit(client, file=("refs.bib", bib_entries(2).encode())).json()["id"]
        wait_for(client, job, frozenset({"running"}))
        with client.stream("GET", f"/api/checks/{job}/events") as response:
            lines = response.iter_lines()
            assert next(lines) == "retry: 5000"
            assert next(lines) == ""
            assert next(lines) == "event: progress"
            first = json.loads(next(lines).removeprefix("data: "))
            assert first["stage"] in ("reading", "checking")
            gate.set()
            rest = parse_events("\n".join(lines))
    assert [name for name, _ in rest if name != "progress"] == ["result", "result", "done"]


def test_event_stream_sends_keep_alive_comments_while_quiet(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate), keepalive=0.05) as client:
        job = submit(client, text=PASTED).json()["id"]
        wait_for(client, job, frozenset({"running"}))
        with client.stream("GET", f"/api/checks/{job}/events") as response:
            timer = threading.Timer(0.4, gate.set)
            timer.start()
            events = parse_events(response.read().decode("utf-8"))
            timer.join()
    assert (":", "keep-alive") in events
    assert events[-1][0] == "done"


def test_event_stream_of_a_finished_check_says_so_and_ends(core: Settings) -> None:
    with app_client(core) as client:
        job = submit(client, text=PASTED).json()["id"]
        wait_for(client, job)
        events = events_of(client, job)
    assert events == [("retry", 5000), ("done", {"references": 2, "counts": TWO_VERIFIED})]


def test_event_stream_of_a_failed_check(core: Settings) -> None:
    with app_client(core) as client:
        job = submit(client, file=("empty.txt", b"\n\n")).json()["id"]
        wait_for(client, job)
        events = events_of(client, job)
    assert events[1:] == [("failed", {"message": "No references found in empty.txt."})]


def stream_request(forwarded: str) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/checks/x/events",
            "query_string": b"",
            "headers": [(b"x-forwarded-for", forwarded.encode())],
            "client": ("10.0.0.1", 4711),
        }
    )


def test_an_event_stream_counts_from_the_moment_it_is_opened(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate), max_watchers=1) as client:
        job_id = submit(client, text=PASTED).json()["id"]
        site = client.app.state.site  # type: ignore[attr-defined]
        job = site.jobs.get(job_id)
        first = client.portal.call(site.events, stream_request("203.0.113.5"), job_id)
        # The first stream has not sent anything yet, but it is already counted.
        assert site.jobs.watching(job) == 1
        assert site.streams.held("203.0.113.5") == 1
        with pytest.raises(WebError) as refused:
            client.portal.call(site.events, stream_request("203.0.113.6"), job_id)
        assert refused.value.status == 429

        async def disconnected() -> dict[str, Any]:
            return {"type": "http.disconnect"}

        async def ignore(message: Any) -> None:
            return None

        scope = {"type": "http", "method": "GET", "path": "/", "headers": []}
        client.portal.call(first, scope, disconnected, ignore)
        assert site.jobs.watching(job) == 0
        assert site.streams.held("203.0.113.5") == 0
        gate.set()
        wait_for(client, job_id)


def test_each_address_may_follow_a_few_checks_at_once(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate), max_streams_per_client=1) as client:
        job = submit(client, text=PASTED).json()["id"]
        url = f"/api/checks/{job}/events"
        mine = {"X-Forwarded-For": "203.0.113.5"}
        with client.stream("GET", url, headers=mine) as first:
            assert next(first.iter_lines()) == "retry: 5000"
            again = client.get(url, headers=mine)
            with client.stream("GET", url, headers={"X-Forwarded-For": "203.0.113.6"}) as other:
                other_status = other.status_code
        with client.stream("GET", url, headers=mine) as later:
            later_status = later.status_code
        gate.set()
        wait_for(client, job)
    assert again.status_code == 429
    assert again.headers["retry-after"] == "30"
    assert again.json()["error"].startswith("Too many pages of this demo are following checks")
    assert other_status == later_status == 200


def test_too_many_open_streams_on_one_check_are_refused(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate), max_watchers=1) as client:
        job = submit(client, text=PASTED).json()["id"]
        with client.stream("GET", f"/api/checks/{job}/events") as first:
            next(first.iter_lines())
            second = client.get(f"/api/checks/{job}/events")
            gate.set()
    assert second.status_code == 429
    assert second.headers["retry-after"] == "30"


def test_queue_positions(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate)) as client:
        first = submit(client, text=PASTED, forwarded="203.0.113.1").json()
        wait_for(client, first["id"], frozenset({"running"}))
        second = submit(client, text=PASTED, forwarded="203.0.113.2").json()
        third = submit(client, text=PASTED, forwarded="203.0.113.3").json()
        assert (first["position"], second["position"], third["position"]) == (0, 1, 2)
        assert client.get(f"/api/checks/{third['id']}").json()["position"] == 2
        page = client.get(f"/checks/{third['id']}").text
        assert "Waiting in line: 2 checks ahead of yours." in page
        with client.stream("GET", f"/api/checks/{third['id']}/events") as response:
            lines = response.iter_lines()
            assert [next(lines) for _ in range(4)] == [
                "retry: 5000",
                "",
                "event: queued",
                'data: {"position":2}',
            ]
            gate.set()
            rest = parse_events("\n".join(lines))
        for job in (first, second, third):
            assert wait_for(client, job["id"])["status"] == "done"
    # The second check starting moves the third up; then it runs.
    assert [data["position"] for name, data in rest if name == "queued"] == [1]
    assert rest[-1][0] == "done"


def test_live_page_while_running_shows_progress_and_results_so_far(core: Settings) -> None:
    gate = threading.Event()
    checker = FakeChecker(gate=gate)
    with app_client(core, checker) as client:
        job = submit(client, file=("refs.bib", HOSTILE_BIB.encode())).json()["id"]
        wait_for(client, job, frozenset({"running"}))
        page = client.get(f"/checks/{job}")
        gate.set()
        wait_for(client, job)
    html = page.text
    assert page.headers["x-robots-tag"] == "noindex, nofollow"
    assert "<h1>Checking refs.bib</h1>" in html
    assert f'data-events="/api/checks/{job}/events"' in html
    assert 'role="status"' in html
    assert "<progress" in html
    assert '<script src="/static/check.js?v=' in html
    assert "<noscript>" in html
    # No inline script: the only script element loads the page script from /static.
    assert html.count("<script") == 1


def test_report_page_when_done(core: Settings) -> None:
    clock = Clock()
    with app_client(core, FakeChecker(verdicts={"ref1": Verdict.MISMATCH}), clock=clock) as client:
        job = submit(client, file=("refs.bib", bib_entries(2).encode())).json()["id"]
        wait_for(client, job)
        page = client.get(f"/checks/{job}")
    html = page.text
    assert page.status_code == 200
    assert "<title>Report: refs.bib · CiteVet</title>" in html
    assert '<div class="cv-report">' in html
    assert "<h1>CiteVet report: refs.bib</h1>" in html
    assert html.index("ref1") < html.index("ref2")
    for fmt in ("json", "md", "html"):
        assert f'href="/checks/{job}.{fmt}" download' in html
    assert "This report is deleted at 10:00 UTC, 1 hour after the check finished." in html
    assert '<link rel="stylesheet" href="/static/report.css?v=' in html
    assert "<script" not in html
    assert "<style" not in html
    assert ' style="' not in html


def test_titles_with_markup_are_escaped_everywhere(core: Settings) -> None:
    with app_client(core, FakeChecker(verdicts={"evil": Verdict.NOT_FOUND})) as client:
        job = submit(client, file=("refs.bib", HOSTILE_BIB.encode())).json()["id"]
        wait_for(client, job)
        page = client.get(f"/checks/{job}").text
        download = client.get(f"/checks/{job}.html").text
        markdown = client.get(f"/checks/{job}.md").text
    escaped = "&lt;script&gt;alert(1)&lt;/script&gt; &amp; friends"
    for html in (page, download):
        assert "<script>alert(1)" not in html
        assert escaped in html
    assert "<script>alert(1)" not in markdown


def test_results_so_far_are_escaped_on_the_live_page(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate, free=1)) as client:
        text = HOSTILE_BIB + bib_entries(1)
        job = submit(client, file=("refs.bib", text.encode())).json()["id"]
        deadline = time.monotonic() + 5
        while client.get(f"/api/checks/{job}").json()["done"] < 1:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        page = client.get(f"/checks/{job}").text
        gate.set()
        wait_for(client, job)
    assert "Checked 1 of 2 references." in page
    assert '<li class="live-item cv-verified" data-index="0">' in page
    assert "<script>alert(1)" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; friends" in page


def test_downloads(core: Settings) -> None:
    with app_client(core) as client:
        job = submit(client, file=("my refs (v2).bib", bib_entries(1).encode())).json()["id"]
        wait_for(client, job)
        downloads = {fmt: client.get(f"/checks/{job}.{fmt}") for fmt in ("json", "md", "html")}
        unknown = client.get(f"/checks/{job}.xml")
    expected = {
        "json": "application/json",
        "md": "text/markdown; charset=utf-8",
        "html": "text/html; charset=utf-8",
    }
    for fmt, answer in downloads.items():
        assert answer.status_code == 200
        assert answer.headers["content-type"] == expected[fmt]
        assert answer.headers["content-disposition"] == (
            f'attachment; filename="my-refs-v2-citevet.{fmt}"'
        )
    assert Report.model_validate_json(downloads["json"].text).input == "my refs (v2).bib"
    assert downloads["md"].text.startswith("## CiteVet report: my refs (v2).bib")
    assert downloads["html"].text.startswith("<!doctype html>")
    assert unknown.status_code == 404


def counting(calls: dict[str, int], name: str, render: Callable[..., str]) -> Callable[..., str]:
    def counted(*args: Any, **kwargs: Any) -> str:
        calls[name] = calls.get(name, 0) + 1
        return render(*args, **kwargs)

    return counted


def test_each_report_is_rendered_once(core: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, int] = {}
    for name in ("report_body", "to_json", "to_markdown", "to_html"):
        monkeypatch.setattr(reports, name, counting(calls, name, getattr(reports, name)))
    with app_client(core) as client:
        job = submit(client, file=("refs.bib", bib_entries(2).encode())).json()["id"]
        wait_for(client, job)
        for _ in range(3):
            assert client.get(f"/checks/{job}").status_code == 200
            assert client.get(f"/api/checks/{job}").status_code == 200
            for fmt in ("json", "md", "html"):
                assert client.get(f"/checks/{job}.{fmt}").status_code == 200
        status = client.get(f"/api/checks/{job}").json()
    assert calls == {"report_body": 1, "to_json": 1, "to_markdown": 1, "to_html": 1}
    assert Report.model_validate(status["report"]).input == "refs.bib"


class CachedChecker(FakeChecker):
    """Every lookup answered from the cache, as when someone checked the same references."""

    async def __call__(self, request: CheckRequest) -> Report:
        report = await super().__call__(request)
        attempt = Attempt(
            source="crossref",
            method="doi",
            status=AttemptStatus.MATCH,
            query="10.1000/xyz",
            cached=True,
            elapsed_ms=1,
        )
        results = [
            CheckResult.model_validate({**result.model_dump(), "attempts": [attempt]})
            for result in report.results
        ]
        stats = report.stats.model_copy(
            update={
                "sources": {"crossref": SourceStats(requests=1, cache_hits=3)},
                "llm_calls": 1,
                "llm_tokens": 900,
                "llm_cache_hits": 2,
            }
        )
        return report.model_copy(update={"results": results, "stats": stats})


def test_reports_do_not_say_which_answers_came_from_the_cache(core: Settings) -> None:
    with app_client(core, CachedChecker()) as client:
        job = submit(client, file=("refs.bib", bib_entries(2).encode())).json()["id"]
        status = wait_for(client, job)
        bodies = [client.get(f"/checks/{job}{suffix}").text for suffix in ("", ".md", ".html")]
    report = Report.model_validate(status["report"])
    attempts = [attempt for result in report.results for attempt in result.attempts]
    assert len(attempts) == 2
    assert all(not attempt.cached and attempt.elapsed_ms == 0 for attempt in attempts)
    assert report.stats.sources["crossref"] == SourceStats(requests=4, cache_hits=0)
    assert (report.stats.llm_calls, report.stats.llm_tokens, report.stats.llm_cache_hits) == (
        0,
        0,
        0,
    )
    for body in bodies:
        assert "cached" not in body
        assert "taken from the cache" not in body
    page, _, html = bodies
    assert "Crossref: 4 requests" in page
    assert "Crossref: 4 requests" in html


def test_downloads_wait_for_the_report(core: Settings) -> None:
    gate = threading.Event()
    with app_client(core, FakeChecker(gate=gate)) as client:
        job = submit(client, text=PASTED).json()["id"]
        early = client.get(f"/checks/{job}.json")
        gate.set()
        wait_for(client, job)
    assert early.status_code == 409
    assert "not finished yet" in early.text


def test_unknown_and_malformed_ids(core: Settings) -> None:
    with app_client(core) as client:
        for path in (
            "/checks/AAAAAAAAAAAAAAAAAAAAAA",
            "/checks/../etc/passwd",
            "/checks/short",
            "/api/checks/AAAAAAAAAAAAAAAAAAAAAA",
            "/api/checks/AAAAAAAAAAAAAAAAAAAAAA/events",
            "/checks/AAAAAAAAAAAAAAAAAAAAAA.json",
        ):
            answer = client.get(path)
            assert answer.status_code == 404, path
            assert "deleted an hour after a check finishes" in answer.text


def test_results_expire_after_an_hour(core: Settings) -> None:
    clock = Clock()
    with app_client(core, clock=clock) as client:
        job = submit(client, text=PASTED).json()["id"]
        status = wait_for(client, job)
        assert status["expires_at"] == "2026-12-04T10:00:00+00:00"
        clock.advance(3599)
        assert client.get(f"/api/checks/{job}").status_code == 200
        clock.advance(1)
        for path in (f"/api/checks/{job}", f"/checks/{job}", f"/checks/{job}.json"):
            assert client.get(path).status_code == 404


def test_expired_jobs_are_purged_from_memory(core: Settings) -> None:
    clock = Clock()
    with app_client(core, clock=clock, result_ttl=60) as client:
        job = submit(client, text=PASTED).json()["id"]
        wait_for(client, job)
        jobs = client.app.state.site.jobs  # type: ignore[attr-defined]
        assert jobs.purge() == 0
        clock.advance(61)
        assert jobs.purge() == 1
        assert jobs.get(job) is None


def test_the_first_request_logs_how_many_entries_x_forwarded_for_had(
    core: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="citevet.web.app")
    headers = {"X-Forwarded-For": "198.51.100.1, 203.0.113.7", "CF-Connecting-IP": "198.51.100.1"}
    with app_client(core) as client:
        client.get("/", headers=headers)
        client.get("/", headers={"X-Forwarded-For": "203.0.113.8"})
    lines = [record.getMessage() for record in caplog.records if "X-Forwarded-For" in record.msg]
    assert lines == [
        "X-Forwarded-For on the first request had 2 entries; CITEVET_WEB_TRUSTED_PROXIES is 1; "
        "CF-Connecting-IP was set"
    ]
    for address in ("198.51.100.1", "203.0.113.7", "203.0.113.8"):
        assert address not in caplog.text


async def test_uploads_beyond_the_concurrent_caps_wait_their_turn(core: Settings) -> None:
    app = create_app(settings=web_settings(), core=core, checker=FakeChecker(), clock=Clock())
    site = app.state.site
    site.uploads.take("203.0.113.1")
    site.uploads.take("203.0.113.2")
    busy = await post_raw(app, [form_body()], forwarded="203.0.113.3")
    site.uploads.release("203.0.113.2")
    mine = await post_raw(app, [form_body()], forwarded="203.0.113.1")
    assert busy.status == mine.status == 503
    assert busy.headers["retry-after"] == mine.headers["retry-after"] == "15"
    assert "receiving other uploads right now" in busy.text
    assert "already sending a file or text" in mine.text


async def test_an_upload_that_takes_too_long_is_cut_off(core: Settings) -> None:
    settings = web_settings(upload_timeout=0.2)
    app = create_app(settings=settings, core=core, checker=FakeChecker(), clock=Clock())
    body = form_body()
    started = time.monotonic()
    answer = await post_raw(app, [body[:40]], forwarded="203.0.113.4", stall=True)
    assert time.monotonic() - started < 5
    assert answer.status == 408
    assert "The upload took longer than 0 seconds and was stopped." in answer.text
    assert app.state.site.uploads.in_use == 0


BOUNDARY = "citevet-raw-boundary"


def form_body() -> bytes:
    return (
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="text"\r\n\r\n{PASTED}'
        f"\r\n--{BOUNDARY}--\r\n"
    ).encode()


class RawAnswer:
    def __init__(self, status: int, headers: dict[str, str], text: str) -> None:
        self.status, self.headers, self.text = status, headers, text


async def post_raw(
    app: Any, chunks: list[bytes], *, forwarded: str, stall: bool = False
) -> RawAnswer:
    """POST ``chunks`` to /api/checks through the ASGI interface; with ``stall``, the client
    then sends nothing more."""
    pending = list(chunks)

    async def receive() -> dict[str, Any]:
        if pending:
            return {"type": "http.request", "body": pending.pop(0), "more_body": stall}
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    messages: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/checks",
        "raw_path": b"/api/checks",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", f"multipart/form-data; boundary={BOUNDARY}".encode()),
            (b"x-forwarded-for", forwarded.encode()),
        ],
        "client": ("10.0.0.1", 4711),
        "server": ("testserver", 80),
        "state": {},
    }
    await app(scope, receive, send)
    start = next(message for message in messages if message["type"] == "http.response.start")
    headers = {name.decode(): value.decode() for name, value in start["headers"]}
    body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return RawAnswer(start["status"], headers, body.decode())


@pytest.mark.parametrize("path", ["/checks", "/api/checks"])
def test_check_paths_do_not_accept_get_requests(core: Settings, path: str) -> None:
    with app_client(core) as client:
        assert client.get(path).status_code == 405
