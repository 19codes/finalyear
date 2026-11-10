# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M1 — Data cleaning + Category x Warehouse daily series (Status: in progress, Slice 1 completed)

## Completed
- Milestone M0 completed (repo initialized, environment verified with all checks passed, pre-commit installed, smoke tests passing)
- Decisions recorded in docs/DECISIONS.md: D-001 through D-012 (including D-011 deterministic 5-key loader sorting, D-012 series lifecycle absent before first record / zero-filled after)
- Raw dataset profiled and documented in docs/DATA_PROFILE.md (including verified per-series missing-date volume table and 100% series survival rate)
- M1 Slice 1 completed and verified:
  - `src/driftcl/data/loader.py`: `load_and_clean_csv`, `clean_demand_dataframe`, `parse_order_demand`, `CleaningReport`, `MissingDateSeriesReport`
  - Strict ASCII numeric validation (`fullmatch(r"[0-9]+", na=False)`), parenthesized negative parsing (`(123)` -> `-123`), whitespace stripping, empty text field rejection
  - Missing date identification (empty or `"NA"`), dropped without imputation (D-007), volume verified independently with both Python `csv` module and `pandas` (+10,090 net signed volume lost across 11,239 rows and 4,570 returns)
  - Date window filtering to 2012-01-01..2016-12-31 (D-006; 693 rows dropped), with 1,036,643 clean rows and all 94 observed series surviving
  - Deterministic sort on `(date, warehouse, category, product_code, demand_signed)` with input index reset to guard against duplicate index labels
  - 17 unit tests + 1 full-data integration test in `tests/test_loader.py`; each sort key proven to matter by targeted test failures when removed
  - Quality checks all clean: `ruff check` (0 errors), `ruff format` (clean), `pyright` (0 errors), `pytest` (19 passed)

## In progress / resume point
- M1 slice 2: business-day aggregation, zero-fill (D-012), `max(net, 0)` target (D-009), series tier partitioning (D-010: 43 core, 21 extended, 30 sparse), and generation of `data/processed/series.parquet`.
- Resume point: `/plan-slice` for M1 slice 2.

## Failing or skipped tests
- (none) — all 19 tests pass green.

## Experiments
| Date | MLflow run id | Config | Seeds | One-line takeaway |
|---|---|---|---|---|

## Open issues / questions for the team
- Supervisor: confirm novelty framing and that "baseline wins" is an acceptable reported outcome
- Holiday calendar for the reference model is unverified (SPEC_ISSUES 15); test candidates in M5
- Category_019 x Whse_A lost 14.8% of rows to missing dates; verified volume lost is net +10,000 out of 11M gross
- Three Whse_S series end 2015-12-28..31; check whether real discontinuation or data artefact
- Extreme return day (Category_028 x Whse_A, -107,497): check outlier handling for drift in M5

## Next 3 actions
1. `/plan-slice` for M1 slice 2 (business-day aggregation, zero-fill, target, tiers, series.parquet, audit report)
2. Implement and test M1 slice 2, validating tier counts (43 core, 21 extended, 30 sparse)
3. Run full verification (`/verify`), update docs, and open pull request for `m1/data-cleaning`

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
