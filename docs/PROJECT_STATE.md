# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M1 — Data cleaning + Category x Warehouse daily series

## Completed
- Milestone M0 completed (repo initialized, environment verified with all checks passed, pre-commit installed, smoke tests passing)
- Decisions recorded in docs/DECISIONS.md: D-001 (Python 3.11 + uv), D-002 (LightGBM baseline), D-003 (business-day axis), D-005 (MLflow SQLite backend), D-006 (2012-2016 date window), D-007 (drop missing dates without imputation), D-008 (retain duplicate rows), D-009 (signed demand sum and max(net, 0) target), D-010 (series tiers: core/extended/sparse), D-011 (loader date sorting)
- Raw dataset profiled and documented in docs/DATA_PROFILE.md

## In progress / resume point
- M1 slice 1: loader and cleaning only (read CSV, parse, drop missing-date and out-of-window rows,
  sort, count report). Aggregation, tiers and series.parquet are slice 2.

## Failing or skipped tests
- (none)

## Experiments
| Date | MLflow run id | Config | Seeds | One-line takeaway |
|---|---|---|---|---|

## Open issues / questions for the team
- Supervisor: confirm novelty framing and that "baseline wins" is an acceptable reported outcome
- Holiday calendar for the reference model is unverified (SPEC_ISSUES 15); test candidates in M5
- Category_019 x Whse_A lost 14.8% of rows to missing dates; check demand volume lost, flag the series
- Three Whse_S series end 2015-12-28..31; check whether real discontinuation or data artefact
- Extreme return day (Category_028 x Whse_A, -107,497): check outlier handling for drift in M5

## Next 3 actions
1. /plan-slice for M1 slice 1 (loader and cleaning, with tests)
2. Implement and verify slice 1, then merge via pull request
3. Plan M1 slice 2: business-day aggregation, zero-fill, target, tiers, series.parquet, report

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | ML / Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
