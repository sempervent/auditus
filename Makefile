PYTHON ?= /usr/bin/python3
UV ?= uv

.PHONY: venv sync lint format typecheck test coverage docs quality hardware bench serve native

venv:
	$(UV) venv --python $(PYTHON) --system-site-packages

sync: venv
	$(UV) sync --locked

lint:
	$(UV) run ruff check .

format:
	$(UV) run ruff format --check .

typecheck:
	$(UV) run ty check

test:
	$(UV) run pytest --cov=auditus --cov-branch --cov-report=term-missing --cov-report=json

coverage:
	$(UV) run python scripts/check_coverage.py coverage.json

docs:
	$(UV) run python scripts/check_docs.py

quality: lint format typecheck test coverage docs

hardware:
	AUDITUS_HARDWARE_TESTS=1 $(UV) run pytest -m hardware tests/hardware

bench:
	$(UV) run python scripts/benchmark.py

serve:
	$(UV) run python -m auditus --config config/auditus.localhost.toml serve

native:
	$(UV) run python scripts/transcribe_native.py tests/fixtures/reference.wav
