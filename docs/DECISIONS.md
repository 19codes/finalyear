# DECISIONS — lightweight decision log (examiners love this)

Format: ID, date, context, decision, alternatives rejected, status.

## D-001 Python 3.11 + uv
Context: PyTorch >= 2.0 needed for torch.func; river/statsmodels/lightgbm wheels are reliable on 3.11.
Decision: Python 3.11, dependencies managed by uv with a committed lockfile.
Rejected: conda (heavier, harder to reproduce for teammates), Python 3.13 (wheel gaps risk).
Status: accepted.

## D-002 Sanity baseline = LightGBM (not Prophet)
Context: Spec allows LightGBM or Prophet. Prophet installs are fragile on Windows.
Decision: LightGBM with lag/calendar features, retrained weekly in logical time. Holiday calendar comes
from the `holidays` package, shared with the reference model.
Status: accepted (revisit only if the team strongly prefers Prophet).

## D-003 Granularity (daily vs weekly)
Decision: Business-day axis (Mon–Fri), 1,305 days in 2012–2016. Weekend records (0.84%) are summed into the next business day. Business days with no record are zero-filled. “Days” in the cooldown config now means business days.
Status: accepted.

## D-004 Model architecture — OPEN, must be decided by end of M4 (spec week 4)
Candidates: (a) MLP over lag window + calendar features + series embedding; (b) small GRU backbone.
Default recommendation: (a) MLP backbone + per-series head. It is cheaper, easier to mask, and makes the
per-sample Fisher simple. Record the final choice and parameter count here.

## D-005 Experiment tracking
MLflow with SQLite backend (`sqlite:///mlflow.db`), local artifacts. No remote server.

## D-006 Date window
Decision: Date window is 2012-01-01 to 2016-12-31. This drops the 640 rows from 2011 and the 53 from 2017.
Status: accepted.

## D-007 Missing dates
Decision: Drop the 11,239 rows with no date and don’t impute. Flag series with more than 5% of rows lost, and report the demand volume lost. Evidence (M1 slice 1, verified with two independent implementations): the 11,239 undated rows have net signed demand +10,090 against gross absolute demand 11,159,390 and 4,570 negative rows. Category_019 x Whse_A accounts for 10,833 rows, net +10,000, gross 11,048,348. Dropping them removes almost no net demand. Missing date = empty string or the literal NA.
Status: accepted.

## D-008 Duplicate rows
Decision: Duplicate rows are retained and summed into daily demand totals. This is an explicit modeling assumption reflecting multiple orders placed on the same day.
Status: accepted.

## D-009 Net demand aggregation and target
Decision: Sum signed demand per business day. Forecasting target is max(net, 0). Keep the raw net in a separate column and log the count of negative days.
Status: accepted.

## D-010 Series tiers
Decision: Series are partitioned into three fixed tiers: core (900 or more active days, 43 series), extended (500–899 active days, 21 series), and sparse (under 500 active days, 30 series). Drift evaluation runs on the core tier, while all 94 series are retained in the data. "Active" is defined as net demand above zero (counts will shift slightly from raw record counts). Thresholds are fixed in advance of drift evaluation to avoid outcome-dependent tuning.
Note (2026-11-10, M1 Slice 2): Under D-003 business-day aggregation (weekend roll-forward) and D-010's net demand > 0 rule, final series tier counts shift from the preliminary 43/21/30 to 41 core, 22 extended, 31 sparse (total 94). The preliminary 43/21/30 was measured on raw calendar days with at least one record (any demand). Category_001 x Whse_C sits at exactly 900 active business days (qualifying for core), alongside Category_030 x Whse_J at 899 active business days (falling to extended by just 1 non-positive day). In total, exactly 3 series shifted at boundaries: Category_030 x Whse_J (900 cal_days -> 899 active bdays, 1 day net <= 0; moves core -> extended); Category_032 x Whse_S (926 cal_days -> 882 bdays after weekend collapse -> 876 active bdays; moves core -> extended); Category_022 x Whse_A (504 cal_days -> 498 bdays after weekend collapse -> 479 active bdays after 19 non-positive days; moves extended -> sparse). The fixed thresholds (900, 500) are preserved.
Status: accepted.

## D-011 Loader sorting
Decision: The loader always sorts by date, with a test. The sort key is (date, warehouse, category, product_code, demand_signed); the fifth key makes output independent of input row order. Tests prove each key matters.
Status: accepted.

## D-012 Series lifecycle
Decision: A (category, warehouse) series is absent before its first record and zero-filled from its first record to 2016-12-30.
Rationale: Zeros before a series exists would look like a huge fake step; zeros after it exists are real demand falling to zero, which the drift detector should see.
Note (2026-11-10, M1 Slice 2): In series metadata, last_date is defined as the last business day with non-zero net demand (a recorded net-zero day is indistinguishable from a filled zero), and trailing_zero_days is measured strictly from it through axis end.
Status: accepted.

## D-013 Retirement of series that stop
Context: 6 Whse_S series have their last recorded demand in late 2015 / early 2016 (>30 business days before axis end 2016-12-30), accumulating between 124 and 329 trailing zero days.
Decision: OPEN — retirement of series that stop (6 Whse_S series, evidence in the build report), to be decided before M5.
Status: open.
