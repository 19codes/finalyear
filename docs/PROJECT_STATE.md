# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M3 — Metrics + evaluation harness + baselines (Status: Slice 3a merged to main via PR #7, commit `78d3446`; Slice 3b implemented on branch `m3/baselines-3b`; next: PR review & merge)

## Completed
- Milestone M0 completed (repo initialized, environment verified with all checks passed, pre-commit installed, smoke tests passing)
- Decisions recorded in docs/DECISIONS.md: D-001 through D-018 (D-013 accepted; D-004 provisional with pre-registered warm-up selection rules; D-015 accepted by team agreement, supervisor pending; D-018 pre-registered M3 baseline protocol accepted (retrain_every_days = 20 after timing rule; 5 evaluation seeds 42..46))
- Spec issues recorded in docs/SPEC_ISSUES.md: entries 1 through 22 (#20 M3 baseline cadence/window, #21 §6.3.2 full lag windows instead of padding masks for MLP, #22 multi-seed count, resolved by D-018 #8)
- Raw dataset profiled and documented in docs/DATA_PROFILE.md (including Section 7 updated with business-day active tier shift explanation)
- Milestone M1 completed and verified:
  - `src/driftcl/data/loader.py`: `load_and_clean_csv`, `clean_demand_dataframe`, `parse_order_demand`, `CleaningReport`, `MissingDateSeriesReport`
  - `src/driftcl/data/series.py`: `roll_weekend_to_business_day` (Sat +2, Sun +1), `aggregate_series_daily`, `compute_series_metadata`, `build_series_tables`, `save_series_tables`
  - `scripts/build_series.py` CLI generating full audit report matching pure-Python cross-check exactly
  - Parquet generation: `data/processed/series.parquet` (114,897 rows, 1,305 business days) and `series_meta.parquet` (94 series: 41 core, 22 extended, 31 sparse)
- Milestone M2 Slice 1 completed and merged to `main` (PR #3):
  - `src/driftcl/config.py`: typed `SimulatorConfig` (`cohort`, `start_date`, `end_date`), validation rules in `ProjectConfig` enforcing cohort in `{"all", "core", "extended", "sparse"}`, `end_date >= start_date`, and date boundaries within `[axis_start, axis_end]`.
  - `src/driftcl/simulator/stream.py`: `DemandObservation`, `TickEvent` with canonical byte encoding, `StreamSimulator` forward-only pure emitter (`Iterator[TickEvent]`).
  - `tests/test_simulator.py`: truncation invariance, golden SHA-256, chronological ordering, sub-window absolute tick indexing, empty ticks, input validation, exhaustion, synthetic cohort filtering, and real Parquet integration test.
- Milestone M3 Slice 1 completed and merged to `main` (PR #4, commit `01b80f0`):
  - `src/driftcl/config.py` & `configs/project.yaml`: typed `EvaluationConfig` (`min_history_days: 60`, `min_eval_days: 1`, `mase_seasonal_period: 5`, `mase_warmup_days: 60`) with cross-field validation.
  - `src/driftcl/evaluation/metrics.py` & `__init__.py`: `mae`, `rmse`, `wape` (unitless ratio), `compute_mase_scale` (frozen lag-5 pre-eval window ending strictly before `t0` from series' first record per D-012), `mase`, `SeriesEvalInput`, `SeriesMetrics`, `CohortMetrics`, `evaluate_series`, `evaluate_cohort`.
- Milestone M3 Slice 2 completed and merged to `main` (PR #5, commit `7af5848`):
  - `configs/project.yaml` & `src/driftcl/config.py`: added `eval_start_tick: 261` (2013-01-01; calendar 2012 warm-up = 261 business days; 1,044 of 1,305 ticks = 80.0% scored, fixed in advance per SPEC_ISSUES #10 / D-017) and `d013_trailing_zero_days: 30`, plus validation against axis length (`eval_start_tick < axis_len`).
  - `src/driftcl/evaluation/harness.py` & `__init__.py`: `Forecaster` protocol (`update`, `predict` reusing `SeriesKey`), `IssuedForecast`, `MaskedSeriesInfo`, `StreamForecastResult`, `TierReport`, `EvaluationReport`, strictly causal Stage 1 loop (`score -> update -> predict`, immediate snapshot & validation, trailing post-stream forecast excluded from table/hash, SHA-256 `canonical_hash`), and Stage 2 side-by-side unmasked (default D-012) vs diagnostic D-013 masked scoring across present tiers + `all` (`build_series_eval_inputs`, `score_forecast_result`, `evaluate_forecaster`).
  - `src/driftcl/baselines/reference.py` & `__init__.py`: `PersistenceForecaster` (`"persistence"`) and `SeasonalNaiveForecaster` (`"seasonal-naive"`, lag 5 with cold-start persistence fallback `buf[-1]`).
  - `tests/helpers.py`, `tests/test_simulator.py`, `tests/test_config.py`, `tests/test_harness.py`: 104 tests total passing (`22 test_series.py + 18 test_simulator.py + 17 test_loader.py + 16 test_metrics.py + 14 test_config.py + 15 test_harness.py + 2 test_smoke.py`), `ruff` and `pyright` clean.
- Milestone M3 Slice 3a completed and merged to `main` (PR #7, commit `78d3446`):
  - `src/driftcl/config.py` & `configs/project.yaml`: typed `ModelConfig`, `BaselinesConfig` (`retrain_every_days = 20`), `SelectionConfigItem`, `SelectionConfig` (`len(grid) <= 8`, `val_end_tick < eval_start_tick`).
  - `src/driftcl/reproducibility.py`: `set_seed`, isolated `make_fit_generator(seed, fit_count)`.
  - `src/driftcl/models/mlp.py`: `SharedMLPBackbone` + `SharedBackboneForecasterNet`.
  - `src/driftcl/baselines/neural.py`: causal calendar features, causal lag windows, frozen per-series scalers, persistence fallback, non-negative clamp, `BaseMLPForecaster`, and `StaticBaselineForecaster`.
  - 120 tests total passing, `ruff` and `pyright` clean.

## In progress / resume point
- Milestone M3 Slice 3b implemented on branch `m3/baselines-3b`:
  - `src/driftcl/baselines/neural.py`: pure function `is_retrain_tick(tick, eval_start_tick, cadence)`, `retrain_ticks(eval_start_tick, cadence, last_tick)`, `FullRetrainBaselineForecaster` (`"full-retrain"`, fresh init per retrain tick), `NaiveRetrainBaselineForecaster` (`"naive-retrain"`, warm start, fresh AdamW, window W=20), coverage counters `neural_forecast_count` and `fallback_forecast_count`.
  - `src/driftcl/baselines/selection.py`: D-004 warm-up selection runner `run_selection` (ticks 0..260, train 0..200, val 201..260, <= 8 configs, core macro-MASE, <= 1.02x float-safe tolerance inclusive, parameter count tie-breaker, NaN raises, MLflow candidate logging to `driftcl-selection`, `--out` writes only to given path).
  - `src/driftcl/evaluation/mlflow_logger.py`: standardized `log_evaluation_report` (`driftcl-selection` and `driftcl-evaluation`, tag `phase`, tag `git_clean`, custom `artifact_dir` support, forecast coverage metrics, flattened config params, `forecasts.parquet` with `category` and `warehouse` columns, `masked_series.json`, `resolved_config.yaml`, safety assertion `fit_count >= 1`).
  - `scripts/run_baseline.py`: CLI (`--mode selection|evaluate`), with injectable repo-state provider refusing `--mode evaluate` unless `selected_model.yaml` exists, is committed, and git tree is clean; required `--out` in selection mode; evaluate mode passes selected model config to logger.
  - `scripts/summarize_runs.py`: reads finished MLflow runs only, verifies seed and sha consistency (exits non-zero on duplicates/mismatches), formats mean +/- std table across seeds for core tier with run IDs, displays N Runs and aggregation labels, core count from logged metric.
  - All test suites passing, `ruff` and `pyright` clean.
- Next after Slice 3b review: execute real selection run (`phase=selection`), commit `configs/selected_model.yaml`, and run evaluation sweep (`phase=evaluation`).

## Failing or skipped tests
- (none) — 200 collected test items (172 test functions) across 12 test files, ruff and pyright clean:
  - tests/test_baselines_neural.py: 37 (39 items)
  - tests/test_series.py: 22
  - tests/test_run_baseline.py: 14 (20 items)
  - tests/test_simulator.py: 18
  - tests/test_loader.py: 17
  - tests/test_selection.py: 18
  - tests/test_metrics.py: 16
  - tests/test_config.py: 15
  - tests/test_harness.py: 15
  - tests/test_mlflow_logger.py: 9
  - tests/test_summarize_runs.py: 9
  - tests/test_smoke.py: 2

## Experiments
| Date | MLflow run id | Config | Seeds | One-line takeaway |
|---|---|---|---|---|

## Open issues / questions for the team
- Supervisor: confirm novelty framing, that "baseline wins" is an acceptable reported outcome, and confirm D-015 `h = 1 business day` forecast horizon (team agreement relayed 2026-11-12; SPEC_ISSUES #16)
- Holiday calendar for the reference model is unverified (SPEC_ISSUES 15); test candidates in M5
- D-004 provisional: shared MLP backbone + per-series heads; pre-registered warm-up selection (ticks 0..260, at most 8 grid configs, macro MASE on core); confirm or replace by end of M4
- Extreme return day (Category_028 x Whse_A, -107,497): check outlier handling for drift in M5

## Next 3 actions
1. Review Slice 3b code and tests on branch `m3/baselines-3b`
2. Run selection sweep (`phase=selection`, seed 42) to produce `configs/selected_model.yaml` and commit it with clean working tree
3. Run evaluation sweep (`phase=evaluation`, 5 seeds 42..46) and summarize runs via `scripts/summarize_runs.py`

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
