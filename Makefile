.DEFAULT_GOAL := help
UV ?= uv
START ?= 2021-10
END ?= 2026-09
REGIONS ?= VIC1
# M4 anomaly recipe version (1 or 2)
VERSION ?= 1
DAYS ?= 2026-10-01
CHECK_MONTH ?= 2026-09
# M5 step 4, the API container: its model files come from the data root (GRIDCAST_DATA_ROOT in
# .env, else ./data), mounted only when they exist. IMAGE_FILES are what the image copies; any
# change to them, untracked files included, marks the build dirty.
DATA_ROOT ?= $(or $(shell sed -n 's/^GRIDCAST_DATA_ROOT=//p' .env 2>/dev/null),data)
MODELS_DIR ?= $(DATA_ROOT)/models
# The API's port on this machine (GRIDCAST_API_PORT in .env, else 8000), for `make api`
# and the container alike; inside the container it is always 8000.
API_PORT ?= $(or $(shell sed -n 's/^GRIDCAST_API_PORT=//p' .env 2>/dev/null),8000)
API_URL ?= http://127.0.0.1:$(API_PORT)
IMAGE_FILES := Dockerfile .dockerignore pyproject.toml uv.lock README.md configs src
# M6 step 3, the dashboard container: its port on this machine (GRIDCAST_DASHBOARD_PORT in .env,
# else 8501). DASHBOARD_IMAGE_FILES are what its image copies, as IMAGE_FILES for the API.
DASHBOARD_PORT ?= $(or $(shell sed -n 's/^GRIDCAST_DASHBOARD_PORT=//p' .env 2>/dev/null),8501)
DASHBOARD_URL ?= http://127.0.0.1:$(DASHBOARD_PORT)
DASHBOARD_IMAGE_FILES := dashboard/Dockerfile dashboard/Dockerfile.dockerignore dashboard/requirements.txt dashboard/streamlit_app.py src/gridcast/__init__.py src/gridcast/dashboard
# M7 step 4, the live worker: a launchd agent running the worker from a git worktree pinned at
# a commit (docs/plans/m7_plan.md §1, "Decided in step 3" and "in step 4").
LIVE_WORKTREE ?= $(abspath $(CURDIR)/../gridcast-au-live)
LIVE_COMMIT ?= HEAD
LIVE_LABEL ?= local.gridcast.live-worker
NOTIFY_LABEL ?= local.gridcast.monitor-notify
LIVE_LOGS ?= $(HOME)/Library/Logs/gridcast

.PHONY: help setup lint format typecheck test test-integration test-host db-up db-down migrate ingest ingest-daily ingest-aemo ingest-aemo-poe ingest-generation weather calendar dq backtest backtest-ml evaluate-holdout weather-ablation report report-m2 report-aemo report-holdout intervals-conformal backtest-qr intervals-cqr intervals-halfhour intervals-freeze-check backtest-qr-holdout evaluate-holdout-intervals report-m3 report-m3-aemo report-m3-holdout anomaly-reference-events anomalies-smoke explain-smoke evidence-smoke anomalies-freeze-check anomalies-dev report-m4 anomalies-diagnose-v1 anomalies-reproduce evaluate-holdout-anomalies report-m4-holdout explain-dev explain-holdout report-m4-explain report-m4-explain-holdout publish publish-check api api-schema api-up api-down api-smoke api-verify report-m5 dashboard-requirements dashboard-up dashboard-down dashboard-smoke dashboard-windows dashboard-snapshot dashboard-verify report-m6 dashboard-screenshots dashboard-check-public catalogue feature-audit pipeline live-worktree live-install live-uninstall live-status live-logs notify-install notify-uninstall monitor-status monitor-limits monitor-selftest o2-repeat

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

setup: ## Install Python deps (uv) and create .env from the example if missing
	$(UV) sync
	@test -f .env || (cp .env.example .env && echo "Created .env from .env.example; set a password.")

lint: ## Ruff lint + format check
	$(UV) run ruff check src tests sql/migrations
	$(UV) run ruff format --check src tests sql/migrations

format: ## Auto-format and fix lint
	$(UV) run ruff format src tests sql/migrations
	$(UV) run ruff check --fix src tests sql/migrations

typecheck: ## mypy on src/
	$(UV) run mypy

test: ## Unit tests (no database required)
	$(UV) run pytest

test-integration: ## Integration tests against the docker-compose database
	$(UV) run pytest -m integration

test-host: ## Read-only checks on the main database and the stored models (needs the data root)
	$(UV) run pytest -m host

db-up: ## Start PostgreSQL and wait until healthy
	docker compose up -d --wait db

db-down: ## Stop PostgreSQL, the API and the dashboard containers (data volume is kept)
	docker compose --profile api --profile dashboard down

migrate: ## Apply database migrations
	$(UV) run alembic upgrade head

ingest: ## Download, validate and load AEMO MMSDM data (START/END/REGIONS overridable)
	$(UV) run gridcast ingest --start $(START) --end $(END) --regions $(REGIONS)

ingest-daily: ## Load DAYS from NEMWeb's daily dispatch reports after an exact match with MMSDM over CHECK_MONTH (M2 step 6)
	$(UV) run gridcast ingest-daily $(foreach d,$(DAYS),--day $(d)) --check-month $(CHECK_MONTH) --regions $(REGIONS)

ingest-aemo: ## Download and load AEMO pre-dispatch + 5-min pre-dispatch forecasts (M2 benchmark; ~2.6 GB cached)
	$(UV) run gridcast ingest-aemo --regions $(REGIONS)

ingest-aemo-poe: ## Download and load AEMO's PDPASA POE demand forecasts (M3 benchmark; LOR runs; ~1.6 GB cached)
	$(UV) run gridcast ingest-aemo-poe --regions $(REGIONS)

ingest-generation: ## M4 step 1b: load wind, solar, dispatchable and battery totals from the cached DISPATCHREGIONSUM months, then DAYS from the daily reports after an exact match over CHECK_MONTH
	$(UV) run gridcast ingest-generation --start $(START) --end $(END) $(foreach d,$(DAYS),--day $(d)) --check-month $(CHECK_MONTH) --regions $(REGIONS)

ingest-received: ## M7: store the as-received rows not stored yet (daily archive, current reports, GFS at 8 h, ERA5); never changes a stored row
	$(UV) run gridcast ingest-received

ingest-official: ## M7: load post-holdout MMSDM months into the official tables (MONTHS="2026-10 2026-11")
	$(UV) run gridcast ingest-official $(foreach m,$(MONTHS),--month $(m))

dq-received: ## M7: data-quality checks of the as-received layer
	$(UV) run gridcast dq-received

live-worktree: ## M7: create or move the worker's worktree to LIVE_COMMIT (default HEAD; refused if uncommitted changes) and sync it from uv.lock; restarts the agent if loaded
	scripts/live/worktree.sh "$(LIVE_WORKTREE)" "$(LIVE_COMMIT)" "$(LIVE_LABEL)"

live-install: ## M7: install and start the worker's launchd agent (the user runs this: it adds a login item); feeds only until go-live
	scripts/live/install.sh "$(LIVE_WORKTREE)" "$(LIVE_LABEL)" "$(LIVE_LOGS)"

live-uninstall: ## M7: stop the worker and remove its launchd agent (the worktree is kept)
	scripts/live/uninstall.sh "$(LIVE_LABEL)"

live-status: ## M7: the agent's state, the worker's last ticks and each feed's age
	@launchctl print "gui/$$(id -u)/$(LIVE_LABEL)" 2>/dev/null | grep -E '^[[:space:]]*(state|pid|runs|last exit code) =' || echo "agent $(LIVE_LABEL) is not loaded"
	$(UV) run gridcast live-status

live-logs: ## M7: follow the worker's log
	tail -n 50 -f "$(LIVE_LOGS)/live-worker.log"

notify-install: ## M7: install the host watcher's launchd agent (the user runs this: it adds a login item); one pass a minute, macOS notifications
	scripts/live/install.sh "$(LIVE_WORKTREE)" "$(NOTIFY_LABEL)" "$(LIVE_LOGS)" notify

notify-uninstall: ## M7: stop the host watcher and remove its launchd agent
	scripts/live/uninstall.sh "$(NOTIFY_LABEL)"

monitor-status: ## M7: the open alarms, the last cycles and each feed's age
	$(UV) run gridcast monitor-status

monitor-limits: ## M7: recompute the alarm limits from the development and holdout outputs; fails if the config differs
	$(UV) run gridcast monitor-limits

monitor-selftest: ## M7 (O5): every alarm on its injected fault, a clean replay, one real test notification; stored
	$(UV) run gridcast monitor-selftest

o2-repeat: ## M7: repeat O2 on isolated copies after a change of the environment (macOS, libomp, packages); hours
	$(UV) run gridcast o2-repeat

weather: ## Download, validate and load Open-Meteo weather (GFS forecasts + ERA5; START/END overridable)
	$(UV) run gridcast ingest-weather --start $(START) --end $(END)

calendar: ## Build calendar_days (VIC holidays, weekends, DST-change days)
	$(UV) run gridcast calendar --regions $(REGIONS)

dq: ## Run data-quality checks and store results
	$(UV) run gridcast dq --regions $(REGIONS)

backtest: ## Walk-forward evaluation of all baselines (demand + price)
	$(UV) run gridcast backtest --target demand --region $(firstword $(REGIONS))
	$(UV) run gridcast backtest --target price --region $(firstword $(REGIONS))

backtest-ml: ## M2 walk-forward: LightGBM + ridge (A/C/D/C⁺/D⁺), per-retrain selection; several hours
	$(UV) run gridcast backtest-ml --region $(firstword $(REGIONS))

evaluate-holdout: ## M2 holdout, scored ONCE (S5): refuses unless frozen config/code, clean tree, not yet scored; took 10 h
	$(UV) run gridcast evaluate-holdout --region $(firstword $(REGIONS))

weather-ablation: ## M2 weather-feature drop/add test on the stored ML run (~30-40 min)
	$(UV) run gridcast weather-ablation --region $(firstword $(REGIONS))

report: ## Generate reports/m1_baseline.md from stored metrics
	$(UV) run gridcast report --region $(firstword $(REGIONS))

report-m2: ## Generate reports/m2_demand.md from the stored ML run (S1-S4, runs the leakage tests)
	$(UV) run gridcast report-m2 --region $(firstword $(REGIONS))

report-aemo: ## Generate reports/m2_aemo.md: frozen model vs AEMO pre-dispatch (development part)
	$(UV) run gridcast report-aemo --region $(firstword $(REGIONS))

intervals-conformal: ## M3 step 1: conformal intervals around run 2's dev forecasts (C + baselines); minutes
	$(UV) run gridcast intervals-conformal --region $(firstword $(REGIONS))

backtest-qr: ## M3 step 2: quantile LightGBM C walk-forward (dev, run 2's settings); hours, clean tree only
	$(UV) run gridcast backtest-qr --region $(firstword $(REGIONS))

intervals-cqr: ## M3 step 3: CQR on the stored QR batch (dev, intervals.qr_batch); minutes, clean tree only
	$(UV) run gridcast intervals-cqr --region $(firstword $(REGIONS))

intervals-halfhour: ## M3 step 5: conformal and CQR intervals for 30-minute means (dev, for the AEMO comparison); clean tree only
	$(UV) run gridcast intervals-halfhour --region $(firstword $(REGIONS))

intervals-freeze-check: ## M3 step 5: check the interval recipe against its freeze; recomputes the dev bounds (~8 min)
	$(UV) run gridcast intervals-freeze-check --region $(firstword $(REGIONS))

backtest-qr-holdout: ## M3 step 6a: quantile LightGBM C over the holdout, UNSCORED (reproduces step 2's first retrain first); hours, clean tree only
	$(UV) run gridcast backtest-qr-holdout --region $(firstword $(REGIONS))

evaluate-holdout-intervals: ## M3 step 6b: holdout intervals scored ONCE (U5): refuses unless frozen recipe/code, clean tree, not yet scored
	$(UV) run gridcast evaluate-holdout-intervals --region $(firstword $(REGIONS))

report-m3: ## Generate reports/m3_intervals.md from the stored interval batches (U1-U4, runs the leakage tests)
	$(UV) run gridcast report-m3 --region $(firstword $(REGIONS))

report-m3-aemo: ## Generate reports/m3_aemo.md: frozen half-hour intervals vs AEMO's POE band (development part)
	$(UV) run gridcast report-m3-aemo --region $(firstword $(REGIONS))

report-m3-holdout: ## Generate reports/m3_holdout.md from the stored holdout interval run (U5, replication, winter, AEMO holdout part)
	$(UV) run gridcast report-m3-holdout --region $(firstword $(REGIONS))

report-holdout: ## Generate reports/m2_holdout.md from the stored holdout run (S5, replication, AEMO holdout part)
	$(UV) run gridcast report-holdout --region $(firstword $(REGIONS))

anomaly-reference-events: ## M4 step 1a: write docs/m4_reference_events.md (AEMO-flagged events for A2) from the stored flags
	$(UV) run gridcast anomaly-reference-events --region $(firstword $(REGIONS))

anomalies-smoke: ## M4 step 2: detectors, events and injections on the warm-up periods only (bugs, no writes; minutes)
	$(UV) run gridcast anomalies-smoke --region $(firstword $(REGIONS)) --version $(VERSION)

evidence-smoke: ## M4 step 3b: evidence and summaries of the warm-up smoke events (completeness, banned phrases, E1, 5 examples; no writes)
	$(UV) run gridcast evidence-smoke --region $(firstword $(REGIONS)) --version $(VERSION)

explain-smoke: ## M4 step 3: SHAP of run 2's retrain 2022-11-01 (E1 results and timings only, no writes)
	$(UV) run gridcast explain-smoke --region $(firstword $(REGIONS))

anomalies-freeze-check: ## M4 step 4: the anomaly recipe against its freeze record (exit 1 on any difference)
	$(UV) run gridcast anomalies-freeze-check --version $(VERSION)

anomalies-dev: ## M4 step 4: the one development run of the frozen anomaly recipe (clean tree; stores the batch)
	$(UV) run gridcast anomalies-dev --region $(firstword $(REGIONS)) --version $(VERSION)

report-m4: ## M4 step 4: reports/m4_anomalies.md from the stored development run (runs the causality suite)
	$(UV) run gridcast report-m4 --region $(firstword $(REGIONS)) --version $(VERSION)

evaluate-holdout-anomalies: ## M4 step 6: the holdout anomaly run, ONCE per recipe hash (VERSION=1|2; CHECK=1 for the refusals and input checks only)
	$(UV) run gridcast evaluate-holdout-anomalies --region $(firstword $(REGIONS)) --version $(VERSION) $(if $(CHECK),--check-only,)

report-m4-holdout: ## M4 step 6: reports/m4_holdout.md from both stored holdout runs (v1 and v2, development beside)
	$(UV) run gridcast report-m4-holdout --region $(firstword $(REGIONS))

explain-dev: ## M4 step 5: global SHAP sample of run 2's LightGBM C fits with E1 on every pair (REPLACE=1 to redo)
	$(UV) run gridcast explain-dev --region $(firstword $(REGIONS)) $(if $(REPLACE),--replace,)

explain-holdout: ## M4 step 6: global SHAP sample of holdout_main's fits on holdout issue times, E1 on every pair (REPLACE=1 to redo)
	$(UV) run gridcast explain-holdout --region $(firstword $(REGIONS)) $(if $(REPLACE),--replace,)

report-m4-explain: ## M4 step 5: reports/m4_explainability.md (global SHAP, question 5, price associations; development)
	$(UV) run gridcast report-m4-explain --region $(firstword $(REGIONS))

report-m4-explain-holdout: ## M4 step 6: reports/m4_explainability_holdout.md (holdout SHAP and price associations, development beside)
	$(UV) run gridcast report-m4-explain-holdout --region $(firstword $(REGIONS))

anomalies-diagnose-v1: ## M4 after step 4: docs/m4_v1_diagnosis.md, why v1's D1, D4 and D6 failed (reported only)
	$(UV) run gridcast anomalies-diagnose-v1 --region $(firstword $(REGIONS))

anomalies-reproduce: ## M4 step 4f: recompute the stored development run with the current code; exit 1 on any difference
	$(UV) run gridcast anomalies-reproduce --region $(firstword $(REGIONS)) --version $(VERSION)

publish: ## M5 step 1: load forecasts, CQR rearranged intervals and price baselines into Postgres, read every row back (P1, P4); clean tree; ~15-30 min
	$(UV) run gridcast publish

publish-check: ## M5: check every published row against its parquet source again (no writes; exit 1 unless complete and exact)
	$(UV) run gridcast publish --check-only

api: ## M5: run the API locally on 127.0.0.1, port GRIDCAST_API_PORT (default 8000; uvicorn; docs at /docs)
	$(UV) run uvicorn gridcast.api.app:serve --factory --host 127.0.0.1 --port $(API_PORT)

api-schema: ## M5: write docs/openapi.json from the app (the committed contract the tests check)
	$(UV) run gridcast api-schema

api-up: ## M5: build and start the API container on 127.0.0.1, port GRIDCAST_API_PORT (records the commit; model files read-only when the data root is mounted); waits for /health
	@sha=$$(git rev-parse HEAD) && \
	if [ -n "$$(git status --porcelain --untracked-files=all -- $(IMAGE_FILES))" ]; then dirty=true; else dirty=false; fi && \
	files="-f docker-compose.yml" && \
	if [ -d "$(MODELS_DIR)" ]; then files="$$files -f docker-compose.models.yml"; \
	else echo "warning: $(MODELS_DIR) not found (is the drive mounted?): starting without the model files, so recompute and explain answer 503"; fi && \
	echo "API image at $$sha (dirty: $$dirty)" && \
	GRIDCAST_BUILD_GIT_SHA=$$sha GRIDCAST_BUILD_DIRTY=$$dirty GRIDCAST_MODELS_DIR="$(abspath $(MODELS_DIR))" \
		GRIDCAST_API_PORT=$(API_PORT) \
		docker compose $$files up -d --build --wait api

api-down: ## M5: stop and remove the API container (PostgreSQL keeps running)
	docker compose rm --stop --force api

api-smoke: ## M5 step 4: /health, then recompute and explain per split against the running API (informal, not P3/P5), and the containers' memory
	$(UV) run gridcast api-smoke --url $(API_URL)
	@docker stats --no-stream --format 'table {{.Name}}\t{{.MemUsage}}\t{{.CPUPerc}}' gridcast-api gridcast-db

api-verify: ## M5 step 5: P2, P3, P5 and P6 against the running API container (refused unless the image is HEAD and clean; make api-up first); saved under <data root>/serving/
	$(UV) run gridcast api-verify --url $(API_URL)

report-m5: ## M5 step 5: write reports/m5_api.md from every stored verification run and the publications
	$(UV) run gridcast report-m5

dashboard-requirements: ## M6: pin dashboard/requirements.txt (the public app's dependencies) from uv.lock; a unit test checks it
	$(UV) export --frozen --only-group dashboard --no-hashes > dashboard/requirements.txt

dashboard-up: api-up ## M6: start the API (make api-up), then build and start the dashboard container on 127.0.0.1, port GRIDCAST_DASHBOARD_PORT (records the commit); waits for Streamlit's health
	@sha=$$(git rev-parse HEAD) && \
	if [ -n "$$(git status --porcelain --untracked-files=all -- $(DASHBOARD_IMAGE_FILES))" ]; then dirty=true; else dirty=false; fi && \
	echo "Dashboard image at $$sha (dirty: $$dirty)" && \
	GRIDCAST_BUILD_GIT_SHA=$$sha GRIDCAST_BUILD_DIRTY=$$dirty GRIDCAST_DASHBOARD_PORT=$(DASHBOARD_PORT) \
		docker compose up -d --build --wait dashboard
	@echo "Dashboard: $(DASHBOARD_URL)"

dashboard-down: ## M6: stop and remove the dashboard container (the API and PostgreSQL keep running)
	docker compose rm --stop --force dashboard

dashboard-smoke: ## M6 step 3: Streamlit's health, then every page drawn inside the container against the API (informal, not V1-V5), and the containers' memory
	@curl -fsS --max-time 5 $(DASHBOARD_URL)/_stcore/health && echo " (Streamlit at $(DASHBOARD_URL))"
	@echo "checkout $$(git rev-parse HEAD); $$(docker inspect -f 'dashboard image {{index .Config.Labels "org.opencontainers.image.revision"}} (dirty: {{index .Config.Labels "org.gridcast.dirty"}})' gridcast-dashboard)"
	docker exec -w /app/src gridcast-dashboard python -m gridcast.dashboard.smoke
	@docker stats --no-stream --format 'table {{.Name}}\t{{.MemUsage}}\t{{.CPUPerc}}' gridcast-dashboard gridcast-api gridcast-db

dashboard-windows: ## M6 step 4: apply the snapshot's window rule to the database and write docs/m6_snapshot_windows.md (commit it before exporting)
	$(UV) run gridcast dashboard-windows

dashboard-snapshot: ## M6 step 4: record the public snapshot from the API container into <data root>/dashboard/ and write dashboard/snapshot.json (refused unless the image is HEAD and clean; make api-up first)
	$(UV) run gridcast dashboard-snapshot --url $(API_URL)

dashboard-verify: ## M6 step 5: V1-V5 against the API and dashboard containers and the snapshot (refused unless both images are HEAD and clean and the API's code is the export's; make dashboard-up first); restarts the API without its model files and restores it; saved under <data root>/dashboard/
	$(UV) run gridcast dashboard-verify --url $(API_URL) --dashboard-url $(DASHBOARD_URL)

report-m6: ## M6 step 5: write reports/m6_dashboard.md from every stored dashboard verification run
	$(UV) run gridcast report-m6

dashboard-screenshots: ## M6 step 6: the README's screenshots of the public app from the snapshot file (Playwright + the installed Google Chrome) → reports/figures/m6_*.png and a manifest
	$(UV) run gridcast dashboard-screenshots

dashboard-check-public: ## M6: visit the deployed public app once (reported only; after a "Reboot app" it times a fresh start) → reports/figures/m6_public_app.json
	$(UV) run gridcast dashboard-check-public

catalogue: ## Regenerate docs/feature_catalogue.md from the feature catalogue in code
	$(UV) run gridcast feature-catalogue

feature-audit: ## Generate reports/m2_feature_audit.md (feature coverage on the stored data)
	$(UV) run gridcast feature-audit --region $(firstword $(REGIONS))

pipeline: db-up migrate ingest ingest-generation weather calendar dq backtest report ## Full pipeline end to end
