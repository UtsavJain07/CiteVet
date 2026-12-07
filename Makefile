.PHONY: install lint format typecheck test test-live check bench bench-run bench-raw bench-pdf bench-data bench-compare docker

BENCH_VERSION ?=
BENCH_DATASETS ?= real seeded iclr2026 citeresolve badalova_mayr check_hallucinations
BENCH_CONFIGS ?= full crossref ids
BENCH_RAW_DATASETS ?= citeresolve badalova_mayr
BENCH_RAW_CONFIGS ?= raw full llm agent
BENCH_RUN_FLAGS ?=
BENCH_VERSION_ARG = $(if $(BENCH_VERSION),--version $(BENCH_VERSION))
BENCH_TAG_ARG = $(if $(BENCH_VERSION),--version-tag $(BENCH_VERSION))
BENCH_ENV_FILE = $(if $(wildcard .env),--env-file .env)

install:
	uv sync --extra web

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
	uv run python -m bench.recompute $(BENCH_VERSION_ARG)

bench-run:
	@set -e; for config in $(BENCH_CONFIGS); do \
		for dataset in $(BENCH_DATASETS); do \
			echo "== $$dataset ($$config)"; \
			uv run python -m bench.run --dataset $$dataset --config $$config $(BENCH_TAG_ARG) $(BENCH_RUN_FLAGS); \
		done; \
	done
	$(MAKE) bench

bench-raw:
	@set -e; for config in $(BENCH_RAW_CONFIGS); do \
		case $$config in llm|agent) env_file="$(BENCH_ENV_FILE)";; *) env_file="";; esac; \
		for dataset in $(BENCH_RAW_DATASETS); do \
			echo "== $$dataset ($$config)"; \
			uv run $$env_file python -m bench.run --dataset $$dataset --config $$config $(BENCH_TAG_ARG) $(BENCH_RUN_FLAGS); \
		done; \
	done
	$(MAKE) bench

bench-pdf:
	uv run python -m bench.build_pdf $(BENCH_VERSION_ARG)

bench-data:
	uv run python -m bench.build_real
	uv run python -m bench.import_external
	uv run --env-file .env python -m bench.invent
	uv run python -m bench.seed_faults $(BENCH_VERSION_ARG)

# Head-to-head with three other checkers, each installed in its own environment under
# bench/.cache/tools/. Pairs of tool and dataset already run are skipped.
BENCH_COMPARE_TOOLS ?=

bench-compare:
	uv run python -m bench.compare_tools install
	uv run python -m bench.compare_tools $(BENCH_TAG_ARG) prepare
	uv run python -m bench.compare_tools $(BENCH_TAG_ARG) run $(BENCH_COMPARE_TOOLS)
	uv run python -m bench.compare_tables $(BENCH_VERSION_ARG)

# The web demo's image, built for the platform it is deployed on.
DOCKER_IMAGE ?= citevet:dev

docker:
	docker build --platform linux/amd64 -t $(DOCKER_IMAGE) .
