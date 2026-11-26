
.PHONY: help install install-dev clean lint format test coverage venv

VENV := venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
BLACK := $(VENV)/bin/black
ISORT := $(VENV)/bin/isort
RUFF := $(VENV)/bin/ruff
MYPY := $(VENV)/bin/mypy
PYTEST := $(VENV)/bin/pytest

help:
	@echo "Trodn Development Commands"
	@echo "============================"
	@echo "make venv           - Create virtual environment"
	@echo "make install        - Install dependencies"
	@echo "make install-dev    - Install development dependencies"
	@echo "make lint           - Run linters (ruff, mypy)"
	@echo "make format         - Format code with black and isort"
	@echo "make test           - Run tests"
	@echo "make coverage       - Run tests with coverage report"
	@echo "make clean          - Remove build artifacts and cache files"

venv:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip setuptools wheel

install: venv
	$(PIP) install -e .

install-dev: install
	$(PIP) install -e ".[dev,storage,integrations,evals]"

lint:
	$(RUFF) check packages tests
	$(MYPY) packages

format:
	$(ISORT) packages tests
	$(BLACK) packages tests

test:
	$(PYTEST) tests/

coverage:
	$(PYTEST) --cov=packages --cov-report=html --cov-report=term tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
	find . -type d -name *.egg-info -exec rm -rf {} +
	rm -rf build/ dist/ htmlcov/
