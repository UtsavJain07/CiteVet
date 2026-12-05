.PHONY: install lint format typecheck test test-live check

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

test:
	uv run pytest

test-live:
	CITEVET_LIVE=1 uv run pytest -m live

check: lint typecheck test
