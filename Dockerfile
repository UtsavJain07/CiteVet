# syntax=docker/dockerfile:1

# CiteVet web demo: the FastAPI app (citevet.web.app:app) served by uvicorn.
#
#   docker build --platform linux/amd64 -t citevet:dev .
#   docker run --rm -p 8000:8000 -e CITEVET_WEB_TRUSTED_PROXIES=0 citevet:dev
#
# (No proxy in front locally, hence CITEVET_WEB_TRUSTED_PROXIES=0; see docs/deploy.md.)
#
# The builder installs the locked dependencies and the package itself (not editable) into
# /app/.venv. The runtime image receives only that virtual environment: no source tree, no uv,
# no build tools.

ARG PYTHON_IMAGE=python:3.12-slim
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.12

FROM ${UV_IMAGE} AS uv


FROM ${PYTHON_IMAGE} AS builder

COPY --from=uv /uv /usr/local/bin/uv

# Compile bytecode now: at run time the virtual environment is read-only for the app's user,
# so modules that were not compiled here would be compiled again on every start.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, in their own layer: it is rebuilt only when uv.lock or pyproject.toml change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --extra web --no-install-project --no-editable

# Then the package. README.md and LICENSE are part of its metadata.
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra web --no-editable


FROM ${PYTHON_IMAGE} AS runtime

LABEL org.opencontainers.image.title="CiteVet" \
      org.opencontainers.image.description="Web demo of CiteVet: checks every reference in a .bib file, PDF or pasted list against scholarly databases." \
      org.opencontainers.image.source="https://github.com/UtsavJain07/CiteVet" \
      org.opencontainers.image.licenses="MIT"

# The base image ships the standard library without bytecode. Compiling it here saves the
# interpreter from doing so on every start, which matters on a small CPU share.
RUN python -m compileall -q -j 0 -x '/site-packages/' /usr/local/lib/python3.12 \
 && groupadd --gid 10001 citevet \
 && useradd --uid 10001 --gid citevet --no-log-init --create-home \
        --home-dir /home/citevet --shell /usr/sbin/nologin citevet

COPY --from=builder /app/.venv /app/.venv

# The lookup cache lives on the container's temporary disk, at CITEVET_CACHE_PATH; the app deletes
# its rows once they are as old as the results it keeps.
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CITEVET_CACHE_PATH=/tmp/citevet/http-cache.sqlite3

WORKDIR /app
USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + (os.environ.get('PORT') or '8000') + '/healthz', timeout=4)"]

# One worker: jobs and their results live in this process's memory. PORT is set by the host
# (Render uses 10000); 8000 otherwise. No access log, so visitors' addresses are not logged.
# uvicorn leaves X-Forwarded-For and X-Forwarded-Proto alone (--no-proxy-headers): the app reads
# them itself, believing only the entries its proxies wrote (CITEVET_WEB_TRUSTED_PROXIES), so a
# client cannot choose the address it is counted as. Past 64 open connections, new requests are
# answered 503 before they reach the app. On a stop signal, open event streams get 10 seconds
# before they are closed.
CMD ["sh", "-c", "exec uvicorn citevet.web.app:app --host 0.0.0.0 --port \"${PORT:-8000}\" --no-proxy-headers --limit-concurrency 64 --workers 1 --no-server-header --no-access-log --timeout-graceful-shutdown 10"]
