# Quality gates for the histodae package. CI runs `check` and `build`.
#
#   make check     lint + typecheck + tests  (run by CI)
#   make lint      ruff check
#   make format    ruff format
#   make typecheck mypy over the typed boundaries
#   make test      pytest
#   make build     build the wheel

PYTHON ?= .venv/bin/python
RUFF   ?= $(PYTHON) -m ruff
MYPY   ?= $(PYTHON) -m mypy
PYTEST ?= $(PYTHON) -m pytest

.PHONY: help check lint format typecheck test build wheel install-dev clean

help:
	@echo "make check      run lint + typecheck + tests"
	@echo "make lint       ruff check"
	@echo "make format     ruff format"
	@echo "make typecheck  mypy over the typed boundaries"
	@echo "make test       pytest"
	@echo "make build      build the sdist + wheel"

check: lint typecheck test

lint:
	$(RUFF) check src tests

format:
	$(RUFF) format src tests

typecheck:
	$(MYPY)

test:
	$(PYTEST) tests/

build wheel:
	uv build

install-dev:
	uv pip install -e ".[dev]"

clean:
	rm -rf dist build .pytest_cache .ruff_cache
	find . -name '__pycache__' -type d -not -path './.venv/*' -exec rm -rf {} +
