"""The web app's dependencies are optional: the rest of CiteVet must work without them."""

from __future__ import annotations

import subprocess
import sys
import textwrap

WEB_MODULES = ("fastapi", "starlette", "jinja2", "python_multipart", "uvicorn")


def run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - this interpreter, with code written here
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_the_core_never_imports_the_web_dependencies() -> None:
    result = run_python(
        f"""
        import sys
        import citevet, citevet.api, citevet.cli, citevet.report.html
        from citevet.report.html import to_html
        loaded = sorted(name for name in {WEB_MODULES!r} if name in sys.modules)
        assert not loaded, loaded
        """
    )
    assert result.returncode == 0, result.stderr


def test_the_core_works_and_the_web_app_explains_itself_without_the_extra() -> None:
    result = run_python(
        f"""
        import sys
        for name in {WEB_MODULES!r}:
            sys.modules[name] = None  # as if the package were not installed
        import citevet.api, citevet.cli, citevet.report.html
        try:
            import citevet.web.app
        except ImportError as exc:
            print(exc)
        else:
            raise SystemExit("the web app imported without its dependencies")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == (
        "The CiteVet web app needs the optional 'web' dependencies, which are not installed "
        "(missing: fastapi, jinja2, python_multipart). Install them with: "
        "pip install 'citevet[web]'"
    )
