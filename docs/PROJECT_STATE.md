# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M3 — Metrics + evaluation harness + baselines (Status: Slice 2 evaluation harness and two non-learned reference forecasters implemented and verified on branch `m3/harness`, uncommitted)

## Completed
- Milestone M0 completed (repo initialized, environment verified with all checks passed, pre-commit installed, smoke tests passing)
- Decisions recorded in docs/DECISIONS.md: D-001 through D-017 (D-015 accepted by team agreement relayed by project lead 2026-11-12, supervisor consultation pending; D-014 accepted alongside D-015; D-013 remains open; D-017 evaluation harness protocol and reference forecasters accepted)
- Spec issues recorded in docs/SPEC_ISSUES.md: entries 1 through 19 (#16 updated to accepted assumption under D-015 pending supervisor consultation)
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
- Milestone M3 Slice 2 implemented and verified on branch `m3/harness` (uncommitted):
  - `configs/project.yaml` & `src/driftcl/config.py`: added `eval_start_tick: 261` (2013-01-01; calendar 2012 warm-up = 261 business days; 1,044 of 1,305 ticks = 80.0% scored, fixed in advance per SPEC_ISSUES #10 / D-017) and `d013_trailing_zero_days: 30`, plus validation against axis length (`eval_start_tick < axis_len`).
  - `src/driftcl/evaluation/harness.py` & `__init__.py`: `Forecaster` protocol (`update`, `predict` reusing `SeriesKey`), `IssuedForecast`, `MaskedSeriesInfo`, `StreamForecastResult`, `TierReport`, `EvaluationReport`, strictly causal Stage 1 loop (`score -> update -> predict`, immediate snapshot & validation, trailing post-stream forecast excluded from table/hash, SHA-256 `canonical_hash`), and Stage 2 side-by-side unmasked (default D-012) vs diagnostic D-013 masked scoring across present tiers + `all` (`build_series_eval_inputs`, `score_forecast_result`, `evaluate_forecaster`).
  - `src/driftcl/baselines/reference.py` & `__init__.py`: `PersistenceForecaster` (`"persistence"`) and `SeasonalNaiveForecaster` (`"seasonal-naive"`, lag 5 with cold-start persistence fallback `buf[-1]`).
  - `tests/helpers.py`, `tests/test_simulator.py`, `tests/test_config.py`, `tests/test_harness.py`: shared `assert_truncation_invariance` supporting issued-forecast prefix serialization (`issued_bytes_up_to(t)`), leaky forecaster proofs (global-mean + next-day peeking), protocol spy ordering check, hand-computed tiny stream, D-013 side-by-side + strict `>` boundary + `last_date` tests, validation/tier guards, `eval_start_tick=0`, trailing forecast checks, real-Parquet structural integration test, and 11 one-at-a-time fault-injection mutations verified and restored.
  - 104 tests total: 22 `test_series.py` + 18 `test_simulator.py` + 17 `test_loader.py` + 16 `test_metrics.py` + 14 `test_config.py` + 15 `test_harness.py` + 2 `test_smoke.py`, all passing.
  - Quality checks all clean: `ruff check .` (0 errors), `ruff format --check .` (clean), `pyright` (0 errors), `pytest -q` (104 passed).

## In progress / resume point
- Milestone M3 Slice 2 (`m3/harness` branch) is implemented and verified, awaiting user review/commit (uncommitted per instructions).
- Next after review/commit: M3 Slice 3 (neural baselines static / full-retrain / naive-retrain + MLflow logging on real data).

## Failing or skipped tests
- (none) — all 104 tests pass green.

## Experiments
| Date | MLflow run id | Config | Seeds | One-line takeaway |
|---|---|---|---|---|

## Open issues / questions for the team
- Supervisor: confirm novelty framing, that "baseline wins" is an acceptable reported outcome, and confirm D-015 `h = 1 business day` forecast horizon (team agreement relayed 2026-11-12; SPEC_ISSUES #16)
- Holiday calendar for the reference model is unverified (SPEC_ISSUES 15); test candidates in M5
- D-004 provisional: shared MLP backbone + per-series heads; pre-registered warm-up selection (ticks 0..260, at most 8 grid configs, macro MASE on core); confirm or replace by end of M4
- Extreme return day (Category_028 x Whse_A, -107,497): check outlier handling for drift in M5

## Next 3 actions
1. Review and commit Milestone M3 Slice 2 changes on branch `m3/harness` and merge to `main`
2. Consult supervisor on D-015 (`h = 1 business day`) and novelty framing
3. Plan Milestone M3 Slice 3 (static, full-retrain, naive-retrain neural baselines + MLflow logging)

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
