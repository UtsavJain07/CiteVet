.PHONY: install lint format typecheck test test-live check bench bench-run bench-data

BENCH_VERSION ?=
BENCH_DATASETS ?= real seeded iclr2026 citeresolve badalova_mayr check_hallucinations
BENCH_CONFIGS ?= full crossref ids
BENCH_RUN_FLAGS ?=
BENCH_VERSION_ARG = $(if $(BENCH_VERSION),--version $(BENCH_VERSION))
BENCH_TAG_ARG = $(if $(BENCH_VERSION),--version-tag $(BENCH_VERSION))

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

bench:
	uv run python -m bench.metrics $(BENCH_VERSION_ARG)
	uv run python -m bench.tables $(BENCH_VERSION_ARG)

bench-run:
	@set -e; for config in $(BENCH_CONFIGS); do \
		for dataset in $(BENCH_DATASETS); do \
			echo "== $$dataset ($$config)"; \
			uv run python -m bench.run --dataset $$dataset --config $$config $(BENCH_TAG_ARG) $(BENCH_RUN_FLAGS); \
		done; \
	done
	$(MAKE) bench

bench-data:
	uv run python -m bench.build_real
	uv run python -m bench.import_external
	uv run --env-file .env python -m bench.invent
	uv run python -m bench.seed_faults $(BENCH_VERSION_ARG)
