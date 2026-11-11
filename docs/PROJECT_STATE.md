# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M2 — Stream simulator in logical time (Status: Slice 1 walking skeleton completed and verified)

## Completed
- Milestone M0 completed (repo initialized, environment verified with all checks passed, pre-commit installed, smoke tests passing)
- Decisions recorded in docs/DECISIONS.md: D-001 through D-015 (including D-014 simulator contract & pure emitter, D-015 proposed h=1 forecast horizon)
- Spec issues recorded in docs/SPEC_ISSUES.md: entries 1 through 17 (including #16 unstated forecast horizon and #17 per-record advance vs business-day tick)
- Raw dataset profiled and documented in docs/DATA_PROFILE.md (including Section 7 updated with business-day active tier shift explanation)
- Milestone M1 completed and verified:
  - `src/driftcl/data/loader.py`: `load_and_clean_csv`, `clean_demand_dataframe`, `parse_order_demand`, `CleaningReport`, `MissingDateSeriesReport`
  - `src/driftcl/data/series.py`: `roll_weekend_to_business_day` (Sat +2, Sun +1), `aggregate_series_daily`, `compute_series_metadata`, `build_series_tables`, `save_series_tables`
  - `scripts/build_series.py` CLI generating full audit report matching pure-Python cross-check exactly
  - Parquet generation: `data/processed/series.parquet` (114,897 rows, 1,305 business days) and `series_meta.parquet` (94 series: 41 core, 22 extended, 31 sparse)
- Milestone M2 Slice 1 completed and verified:
  - `src/driftcl/config.py`: typed `SimulatorConfig` (`cohort`, `start_date`, `end_date`), validation rules in `ProjectConfig` enforcing cohort in `{"all", "core", "extended", "sparse"}`, `end_date >= start_date`, and date boundaries within `[axis_start, axis_end]`.
  - `src/driftcl/simulator/stream.py`: `DemandObservation`, `TickEvent` with canonical byte encoding, `StreamSimulator` forward-only pure emitter (`Iterator[TickEvent]`).
  - Construction-time input validation: required columns, no weekends, out-of-axis date count bounds check `[data.axis_start, data.axis_end]`, simulation window bounds & non-empty business-day range check, non-empty cohort match check, no duplicate (date, series) tuples, per-series contiguity across business days.
  - Deterministic internal stable sort by `["date", "warehouse", "category"]`.
  - Absolute tick indexing relative to global `data.axis_start` (tick 0 = 2012-01-02).
  - Empty tick emission (`records=()`) for calendar business days with no active demand.
  - Single-pass exhaustion protection: second iteration raises `RuntimeError`.
  - `tests/test_simulator.py`: reusable `assert_truncation_invariance` helper, mutation proof passing deliberately leaky stream factory, golden SHA-256 computed strictly from plain-Python loops, chronological ordering, sub-window absolute tick indexing, empty ticks, input validation (out-of-axis counts, simulation window outside axis, no-business-day window, missing meta, missing tier column, cohort matching no series, missing parquet file), first appearance without pre-announcement, weekend suppression, exhaustion / `has_next()` / second iteration, synthetic cohort filtering, and real Parquet integration test anchored via `Path(__file__)` matching direct pyarrow totals (1,305 ticks, 94 unique series, 114,897 records, 5,096,047,278 net demand sum; 41 core [53,437 records] / 22 extended [28,662 records] / 31 sparse [32,798 records]).
  - Targeted broken-test demonstrations executed and restored across all core invariants and guards.
  - 72 tests total: 22 `test_series.py` + 13 `test_config.py` + 17 `test_loader.py` + 18 `test_simulator.py` + 2 `test_smoke.py`, all passing.
  - Quality checks all clean: `ruff check` (0 errors), `ruff format` (clean), `pyright` (0 errors), `pytest` (72 passed).

## In progress / resume point
- Milestone M2 Slice 1 (including fix-ups) is fully implemented and verified on branch `m2/stream-simulator`.
- M2 slice 1 ready to commit on m2/stream-simulator; next: PR and merge, then M3.

## Failing or skipped tests
- (none) — all 72 tests pass green.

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
1. Review and commit M2 Slice 1 changes on branch `m2/stream-simulator` and merge to `main`
2. Plan Milestone M3 (MAE/RMSE/WAPE/MASE metrics + static, full-retrain, naive-retrain baselines)
3. Confirm D-015 forecast horizon assumption (`h = 1 business day`) with the team

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
