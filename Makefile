PYTHON ?= python

.PHONY: install test lint format serve

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	ruff check .
	mypy src

format:
	ruff format .

serve:
	uvicorn slm_platform.serving.app:app --host 0.0.0.0 --port 8000
