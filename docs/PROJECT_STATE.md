# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M3 — Metrics + three simple baselines (Status: Slice 1 metrics module implemented and verified on branch `m3/metrics`, uncommitted)

## Completed
- Milestone M0 completed (repo initialized, environment verified with all checks passed, pre-commit installed, smoke tests passing)
- Decisions recorded in docs/DECISIONS.md: D-001 through D-016 (D-015 remains proposed; D-016 accepted for evaluation metrics, frozen lag-5 MASE scale, exclusions, and cohort aggregation)
- Spec issues recorded in docs/SPEC_ISSUES.md: entries 1 through 19 (including #18 metric formulas/thresholds/aggregation and #19 standardized lag-5 MASE denominator vs M5)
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
- Milestone M3 Slice 1 implemented and verified on branch `m3/metrics` (uncommitted):
  - `configs/project.yaml` & `src/driftcl/config.py`: typed `EvaluationConfig` (`min_history_days: 60`, `min_eval_days: 1`, `mase_seasonal_period: 5`, `mase_warmup_days: 60`) with cross-field validation.
  - `src/driftcl/evaluation/metrics.py` & `__init__.py`: `mae`, `rmse`, `wape` (unitless ratio), `compute_mase_scale` (frozen lag-5 pre-eval window ending strictly before `t0` from series' first record per D-012), `mase`, `SeriesEvalInput`, `SeriesMetrics`, `CohortMetrics`, `evaluate_series`, `evaluate_cohort` (per-series first, pooled + macro aggregates, caller masking/flagging without hard-coding D-013, and exclusion count accounting).
  - `tests/test_metrics.py` & `tests/test_config.py`: hand-computed expected values with `pytest.approx`, zero-denominator `NaN` rules, `ValueError` validation checks, minimum-history/eval exclusions, masking, no-future-leakage scale check, and 13 one-at-a-time fault-injection mutations demonstrated and restored.
  - Fix-up: deduplicated `test_evaluation_config_defaults_and_validation`, added `tiers` str/bytes and unmatched-tier guards, moved `include=False` check before validation (`n_eval=0`), and verified 7 additional fix-up mutations.
  - 89 tests total (`grep -c "^def test_"`): 22 `test_series.py` + 18 `test_simulator.py` + 17 `test_loader.py` + 16 `test_metrics.py` + 14 `test_config.py` + 2 `test_smoke.py`, all passing.
  - Quality checks all clean: `ruff check .` (0 errors), `ruff format --check .` (clean), `pyright` (0 errors), `pytest -q` (89 passed).

## In progress / resume point
- Milestone M3 Slice 1 (`m3/metrics` branch) is implemented and verified, awaiting user review/commit (uncommitted per instructions).
- Next after review/commit: M3 Slice 2 (three simple baselines: static, full-retrain, naive-retrain on the simulator + MLflow logging).

## Failing or skipped tests
- (none) — all 89 tests pass green.

## Experiments
| Date | MLflow run id | Config | Seeds | One-line takeaway |
|---|---|---|---|---|

## Open issues / questions for the team
- Supervisor: confirm novelty framing and that "baseline wins" is an acceptable reported outcome
- Team confirmation needed: D-015 proposed forecast horizon `h = 1 business day` (SPEC_ISSUES #16)
- Holiday calendar for the reference model is unverified (SPEC_ISSUES 15); test candidates in M5
- D-013 OPEN: retirement of series that stop (6 Whse_S series with 124–329 trailing zero days), to be decided before M5
- Extreme return day (Category_028 x Whse_A, -107,497): check outlier handling for drift in M5

## Next 3 actions
1. Review and commit Milestone M3 Slice 1 changes on branch `m3/metrics` and merge to `main`
2. Confirm D-015 forecast horizon assumption (`h = 1 business day`) with the team
3. Plan Milestone M3 Slice 2 (static, full-retrain, naive-retrain baselines + MLflow logging)

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
