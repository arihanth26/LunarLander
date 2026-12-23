# LunarPilot — common entry points (Git Bash / Linux / macOS)
PY ?= .venv/Scripts/python.exe
ifeq ($(OS),Windows_NT)
else
PY = .venv/bin/python
endif

.PHONY: setup test lint smoke train evaluate tune benchmark submit deploy jobs status status-watch eta resume collect stop figures videos export report website website-test build

setup:            ## create the local environment
	python -m uv venv .venv && python -m uv pip install --python $(PY) -e ".[dev]"

test:             ## unit + integration tests
	$(PY) -m pytest -q tests

lint:
	$(PY) -m ruff check src tests scripts

smoke:            ## short CPU training run
	$(PY) -m pytest -q tests/integration/test_pipeline_small.py

train:            ## train one agent locally: make train ALGO=dqn STEPS=500000
	$(PY) scripts/train_local.py --algo $(or $(ALGO),dqn) --steps $(or $(STEPS),500000) --strategy $(or $(STRATEGY),standard)

evaluate:         ## evaluate a local run directory: make evaluate RUN=runs/dqn
	$(PY) scripts/evaluate_local.py --run $(RUN)

deploy:           ## upload code to the cluster under opaque names
	$(PY) scripts/deploy_remote.py

submit: deploy resume   ## deploy and make sure a controller is running

tune benchmark: submit  ## HPO and benchmarks are part of the remote experiment graph

jobs:
	$(PY) scripts/remote.py jobs
status:
	$(PY) scripts/remote.py status
status-watch:
	$(PY) scripts/remote.py status-watch
eta:
	$(PY) scripts/remote.py eta
resume:
	$(PY) scripts/remote.py resume
stop:
	$(PY) scripts/remote.py stop
collect:          ## pull results (no checkpoints) into artifacts/remote
	$(PY) scripts/remote.py collect

figures:
	$(PY) scripts/make_figures.py
videos:
	$(PY) scripts/make_videos.py
export:
	$(PY) scripts/export_models.py
report:
	$(PY) scripts/make_report.py

website:
	cd website && npm run dev
website-test:
	cd website && npm run test && npx playwright test
build:
	cd website && npm run build
