# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M1 — Data cleaning + Category x Warehouse daily series (Status: completed, Slices 1 and 2 verified)

## Completed
- Milestone M0 completed (repo initialized, environment verified with all checks passed, pre-commit installed, smoke tests passing)
- Decisions recorded in docs/DECISIONS.md: D-001 through D-013 (including D-010 updated to 41/22/31 business-day tiers, D-011 loader sorting, D-012 series lifecycle absent before first record / zero-filled after, D-013 OPEN on retirement of series that stop)
- Raw dataset profiled and documented in docs/DATA_PROFILE.md (including Section 7 updated with business-day active tier shift explanation)
- M1 Slice 1 completed and verified:
  - `src/driftcl/data/loader.py`: `load_and_clean_csv`, `clean_demand_dataframe`, `parse_order_demand`, `CleaningReport`, `MissingDateSeriesReport`
  - Strict ASCII numeric validation, negative parsing, whitespace stripping, missing date dropping without imputation, date window filtering to 2012-01-01..2016-12-31, deterministic 5-key sort
- M1 Slice 2 completed and verified (including fix-ups):
  - `src/driftcl/config.py`: typed Pydantic config loader (`PathsConfig`, `DataConfig`, `ProjectConfig`) dynamically deriving axis start/end from `window_start`/`window_end`
  - `src/driftcl/data/series.py`: `roll_weekend_to_business_day` (Sat +2, Sun +1), `aggregate_series_daily`, `compute_series_metadata`, `build_series_tables`, `save_series_tables`
  - Strict signed net demand aggregation, `max(net, 0)` clipped target, D-012 lifecycle zero-fill (absent before first record, zero-filled through 2016-12-30)
  - Explicit PyArrow schemas (`timestamp[ns]`, `int64`, `string`, `float64`, `bool`) for guaranteed cross-platform storage types
  - Pre-axis underflow validation raising `ValueError` naming record count; `clean_df` presence check with `cleaning_report`
  - Metadata table with tiers (41 core, 22 extended, 31 sparse), trailing zero days, hand-computed literal tests (active, negative, zero, total, last_date, trailing_zero_days, tier distinction), stated-denominator undated share and exact threshold boundary tests (0.05 vs 0.06)
  - Saturday 2016-12-31 overflow handling and exact demand conservation test ($5,096,047,278)
  - Pipeline determinism on shuffled input rows with identical SHA256 hashes
  - `scripts/build_series.py` executable CLI generating terminal audit report matching independent pure-Python cross-check exactly, including missing-date series output status check
  - 22 tests in `tests/test_series.py` + 5 tests in `tests/test_config.py` + 19 tests in `tests/test_loader.py` = 46 tests total, all passing
  - Core behaviors proven by targeted test failures when broken, then restored
  - Quality checks all clean: `ruff check` (0 errors), `ruff format` (clean), `pyright` (0 errors), `pytest` (46 passed)

## In progress / resume point
- Milestone M1 is fully implemented and verified.
- Resume point: PR/merge `m1/series-build` into `main`, then start Milestone M2 (Stream simulator in logical time).

## Failing or skipped tests
- (none) — all 46 tests pass green.

## Experiments
| Date | MLflow run id | Config | Seeds | One-line takeaway |
|---|---|---|---|---|

## Open issues / questions for the team
- Supervisor: confirm novelty framing and that "baseline wins" is an acceptable reported outcome
- Holiday calendar for the reference model is unverified (SPEC_ISSUES 15); test candidates in M5
- D-013 OPEN: retirement of series that stop (6 Whse_S series with 124–329 trailing zero days), to be decided before M5
- Extreme return day (Category_028 x Whse_A, -107,497): check outlier handling for drift in M5

## Next 3 actions
1. Commit M1 slice 2 changes to `m1/series-build` and open PR to merge into `main`
2. Plan Milestone M2 (Stream simulator replaying records in chronological logical time)
3. Implement Milestone M2 walking skeleton with logical time replay and leak-free lookahead tests

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
