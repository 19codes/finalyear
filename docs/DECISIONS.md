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
Decision: Drop the 11,239 rows with no date and don’t impute. Flag series with more than 5% of rows lost, and report the demand volume lost.
Status: accepted.

## D-008 Duplicate rows
Decision: Duplicate rows are retained and summed into daily demand totals. This is an explicit modeling assumption reflecting multiple orders placed on the same day.
Status: accepted.

## D-009 Net demand aggregation and target
Decision: Sum signed demand per business day. Forecasting target is max(net, 0). Keep the raw net in a separate column and log the count of negative days.
Status: accepted.

## D-010 Series tiers
Decision: Series are partitioned into three fixed tiers: core (900 or more active days, 43 series), extended (500–899 active days, 21 series), and sparse (under 500 active days, 30 series). Drift evaluation runs on the core tier, while all 94 series are retained in the data. "Active" is defined as net demand above zero (counts will shift slightly from raw record counts). Thresholds are fixed in advance of drift evaluation to avoid outcome-dependent tuning.
Status: accepted.

## D-011 Loader sorting
Decision: The loader always sorts by date, with a test.
Status: accepted.
