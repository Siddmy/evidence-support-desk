# Evidence Support Desk - common tasks. Override PY to use another interpreter, e.g. make test PY=.venv/bin/python
PY ?= python
HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: install install-embeddings index split tune eval eval-dev analysis report eda benchmark test test-fast lint serve screenshots diagram diagram-mermaid all

install:
	$(PY) -m pip install -r requirements.txt

install-embeddings:
	$(PY) -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -r requirements-embeddings.txt
	$(PY) scripts/download_model.py

index:
	$(PY) scripts/build_index.py

tune:
	$(PY) scripts/tune.py

# Full evaluation. This opens the frozen test split; every run is counted in reports/test_evaluation_log.jsonl.
eval:
	$(PY) scripts/evaluate.py
	$(PY) scripts/render_report.py

# Dev data only (safe to repeat while developing): reports/dev_metrics.json
eval-dev:
	$(PY) scripts/evaluate.py --dev-only

# Dev-only ablation (baseline vs final configuration, spelling on/off) and the cost curve figure
analysis:
	$(PY) scripts/dev_analysis.py

report:
	$(PY) scripts/render_report.py

eda:
	$(PY) scripts/eda.py

benchmark:
	$(PY) scripts/download_public_data.py
	$(PY) scripts/public_benchmark.py
	$(PY) scripts/render_report.py

test:
	$(PY) -m pytest

test-fast:
	$(PY) -m pytest -m "not embedding"

lint:
	$(PY) -m ruff check .

serve:
	PYTHONPATH=src $(PY) -m uvicorn supportdesk.api:app --host $(HOST) --port $(PORT)

screenshots:
	$(PY) scripts/take_screenshots.py

diagram:
	$(PY) scripts/draw_architecture.py

# Needs MERMAID_JS=<path to mermaid.min.js> (npm pack mermaid) and a Chromium; see scripts/render_mermaid.py
diagram-mermaid:
	$(PY) scripts/render_mermaid.py

all: index eval-dev eda test
