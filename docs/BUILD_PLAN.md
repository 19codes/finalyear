# BUILD_PLAN — milestone order with acceptance criteria

Principle: build a **walking skeleton** first (every stage exists, even if dumb), then replace each stage
with the real one. Never spend weeks perfecting one component while others do not exist.
Each milestone = one branch, one PR-style merge to `main`, tests green.

Tiers: **T0** must ship to pass. **T1** should ship. **T2** only if ahead of schedule.

| # | Milestone | Tier | Done when |
|---|---|---|---|
| M0 | Repo, env, tooling, CI-free quality gate | T0 | `scripts/verify_env.py` all green; `/verify` passes on an empty skeleton; first commit on `main` |
| M1 | Data cleaning + Category x Warehouse daily series | T0 | `data/processed/series.parquet` regenerable by one command; report of #series, date range, sparsity; unit tests for the `(123)` negative parsing and category fixes |
| M2 | Stream simulator (logical time) | T0 | Replays records in order; test proves no record after current logical time is exposed; deterministic |
| M3 | Metrics + three simple baselines (static, full retrain, naive retrain) on a tiny MLP/GRU | T0 | MAE/RMSE/WAPE/MASE implemented + tested; baselines run end-to-end on the simulator and log to MLflow |
| M4 | FREEZE architecture (shared backbone + per-series heads) | T0 | `docs/DECISIONS.md` entry; model forward + shared mask/collate + tests incl. padding invariance. **Spec deadline: week 4. Cannot slip.** |
| H1 | Config guards and one test gap (hardening slice) | T0 | Typed models reject extra keys; project.yaml model block matches selected_model.yaml; per-series input standardization test (done) |
| H2 | Data hash and fit-time/optimizer-step logging (hardening slice) | T0 | Log data hash and fit-time / optimizer-step compute logging (done) |
| M5 | Drift detection v1: seasonal-naive + holiday regressors + ADWIN on residuals | T0 | Tests in `residual-drift-detection` skill pass; natural-drift screening report; detection delay / FP on synthetic injections |
| M6 | Walking skeleton end-to-end: detect -> naive retrain -> candidate -> gate -> swap | T0 | One command runs the whole loop on the simulator; every stage logged; ugly is fine; includes a drift-triggered, segment-only naive fine-tune comparator (D-020) |
| M7 | Online EWC + per-sample Fisher + scoped replay (replace naive retrain inside M6) | T0 | Tests in `online-ewc-fisher` skill pass; lambda grid ablation runs |
| M8 | LightGBM baseline + per-series (no backbone) variant | T0 | Both run through the same harness and metrics as everything else |
| M8a-1 | Global LightGBM forecaster | T0 | Global LightGBM forecaster in src/driftcl/baselines/gbm.py + tests; neural.py byte-identical (done) |
| M8a-2 | LightGBM grid config, selection runner, and guards | T0 | Typed LightGBM grid config + selection runner + selected_lightgbm.yaml guard + summarize_runs compatibility (done) |
| M8a-3 | LightGBM selection and evaluation sweeps | T0 | Warm-up selection sweep, commit configs/selected_lightgbm.yaml, 5-seed evaluation sweep, results documented (done) |
| M9 | Cooldown + severity override; retrain lock + queue coalescing; validation fallback | T1 | Each has the regression test listed in `05-testing.md` |
| M10 | Full benchmarking (natural drift primary, synthetic secondary), multi-seed | T0 | All baselines x seeds in MLflow; results tables produced by a script, not by hand; all tiers in every table and paired block-bootstrap CIs (D-019); h = 5 secondary horizon (T1); includes the controlled timing protocol (D-025) |
| M11 | FastAPI model manager + hot-swap (async) | T1 | Test: in-flight request keeps old model; memory footprint measured and logged |
| M12 | Streamlit dashboard (periodic refresh) | T1 | Shows forecast vs actual, alerts, model versions, serving vs training, queue depth |
| M13 | SKU share-of-category monitor (flag only) | T2 | Distinct alert type on dashboard |
| M14 | Report + paper writing | T0 | Start the report skeleton at M6, not at the end |

Stretch (T2, do not start before M10): K-S secondary detector, learned/adaptive lambda.

## Rules of engagement
- Do not start milestone N+1 until N is merged green (exceptions: M14 writing can start at M6; M8a runs right after M4, D-021).
- If a milestone is >50% over its time budget, stop and cut scope using the tiers — tell the team.
- Weekly: run `/spec-check` and a 15-minute team review of `docs/PROJECT_STATE.md`.
- Keep the sanity baseline (LightGBM) in scope even if simplified. If it wins, report it as a finding.
