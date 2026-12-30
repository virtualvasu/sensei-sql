VENV ?= .venv
PY   := $(VENV)/bin/python

# Stick to the machine's NVIDIA driver (570, CUDA <= 12.8): torch 2.10.0 is the newest
# cu128 build, and vllm 0.19.1 is the newest release pinned to it (Qwen3.5 support since 0.17).
TORCH_INDEX := https://download.pytorch.org/whl/cu128

# Offline flags from .env.example apply to every target except `download`.
include .env.example
export

.PHONY: venv install install-app download check test teacher train results app frontend frontend-data

venv:
	python3 -m venv $(VENV)
	$(PY) -m pip install --upgrade pip

install: venv
	$(PY) -m pip install -e ".[gpu,app,download,dev]" --extra-index-url $(TORCH_INDEX)

install-app: venv
	$(PY) -m pip install -e ".[app,dev]"

download:
	HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0 $(PY) scripts/download.py

check:
	$(PY) scripts/check_setup.py

test:
	$(PY) -m pytest -q

# --- pipeline -------------------------------------------------------------------------------
teacher:            # teacher data generation over all training DBs (#4), resumable
	$(PY) -m sensei_sql.teacher

train:              # three QLoRA variants (#5)
	for v in human teacher combined; do $(PY) -m sensei_sql.train configs/train/$$v.yaml || exit 1; done

results:            # tables, plots, ablations, error analysis (#6)
	$(PY) -m sensei_sql.eval.aggregate
	$(PY) -m sensei_sql.eval.analysis

frontend-data:      # numbers for the app's Results page -> frontend/src/content/results.json
	$(PY) scripts/export_results.py

frontend:           # build the React app (needs node >= 20); the python server serves frontend/dist
	cd frontend && npm ci && npm run build

app:                # offline NL-to-SQL web app (#7); backend in configs/app.yaml
	@test -f frontend/dist/index.html || $(MAKE) frontend
	$(PY) -m sensei_sql.app
