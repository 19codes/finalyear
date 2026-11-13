# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M3 — Metrics + evaluation harness + baselines (Status: Slice 3a committed on branch `m3/baselines` (PR pending review); next: Slice 3b)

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

## In progress / resume point
- Milestone M3 Slice 3a committed on branch `m3/baselines` (PR pending review):
  - `src/driftcl/config.py` & `configs/project.yaml`: typed `ModelConfig`, `BaselinesConfig` (`retrain_every_days = 20`, derived `naive_window_days`), `SelectionConfigItem`, `SelectionConfig` with cross-field validation (`len(grid) <= 8`, `val_end_tick < eval_start_tick`, `train_end_tick >= lag_window`).
  - `src/driftcl/reproducibility.py`: `set_seed`, SHA-256-seeded `make_fit_generator` isolated from global RNG.
  - `src/driftcl/models/mlp.py`: provisional D-004 `SharedMLPBackbone` + `SharedBackboneForecasterNet` (generator-backed dropout, incremental series embedding + linear heads indexing `max_series_capacity=128`).
  - `src/driftcl/baselines/neural.py` & `__init__.py`: 7-dim causal `next_date` calendar features, causal contiguous lag windows, frozen per-series `(mean, max(std, 1.0))` scalers on first fit, persistence fallback for unfitted/short-history series, non-negative inference clamp, `BaseMLPForecaster`, and `StaticBaselineForecaster` (`"static"`, single fit at `eval_start_tick - 1`).
  - `src/driftcl/evaluation/harness.py`, `tests/test_harness.py`, `tests/test_metrics.py`, `tests/test_config.py`, `tests/test_baselines_neural.py`: added `EvaluationReport.meta_series_not_streamed`, tightened `test_metrics.py` regex match, comprehensive numerical/stub/learning/parameter/leaky tests, and 120 tests passing (`15 test_baselines_neural.py + 15 test_config.py + 15 test_harness.py + 17 test_loader.py + 16 test_metrics.py + 22 test_series.py + 18 test_simulator.py + 2 test_smoke.py`).
- Next after Slice 3a review/commit: M3 Slice 3b (`full-retrain`, `naive-retrain`, D-004 warm-up grid selection, MLflow runner, and first logged runs).

## Failing or skipped tests
- (none) — 120 tests passing, `ruff` and `pyright` clean.

## Experiments
| Date | MLflow run id | Config | Seeds | One-line takeaway |
|---|---|---|---|---|

## Open issues / questions for the team
- Supervisor: confirm novelty framing, that "baseline wins" is an acceptable reported outcome, and confirm D-015 `h = 1 business day` forecast horizon (team agreement relayed 2026-11-12; SPEC_ISSUES #16)
- Holiday calendar for the reference model is unverified (SPEC_ISSUES 15); test candidates in M5
- D-004 provisional: shared MLP backbone + per-series heads; pre-registered warm-up selection (ticks 0..260, at most 8 grid configs, macro MASE on core); confirm or replace by end of M4
- Extreme return day (Category_028 x Whse_A, -107,497): check outlier handling for drift in M5

## Next 3 actions
1. Merge the Milestone M3 Slice 3a PR (`m3/baselines`) and start Slice 3b on a new branch
2. Implement Slice 3b (`full-retrain`, `naive-retrain`, D-004 selection on `0..260`, MLflow runner with safety assertion `fit_count >= 1` after every run)
3. Run pre-registered `phase=selection` (seed 42) and `phase=evaluation` (5 seeds: 42..46) MLflow experiments under `retrain_every_days = 20`

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
