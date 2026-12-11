PY := .venv/bin/python

.PHONY: setup fetch analyze audit html test reproduce clean

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev]"

fetch:
	$(PY) scripts/01_fetch_data.py

analyze:
	$(PY) scripts/02_analyze_evals.py

audit:
	$(PY) scripts/03_audit_dataset.py

html:
	$(PY) scripts/04_make_html.py

test:
	$(PY) -m pytest -q

reproduce: fetch analyze audit html test

clean:
	rm -rf results/figures/*.png results/*.json results/*.csv
