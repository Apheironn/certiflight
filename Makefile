PY ?= python

.PHONY: install test data preview smoke lint

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

data:
	$(PY) -m certiflight.generate --out data/v0 --seed 0

preview:
	$(PY) -m certiflight.generate --preview 2

smoke:
	$(PY) scripts/gpu_smoke_test.py

lint:
	$(PY) -m ruff check src tests scripts
