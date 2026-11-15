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
Pre-registered selection rules (appended 2026-11-12):
1. Provisional architecture: shared MLP backbone with per-series heads. All M3 baselines and later CL methods share the same backbone, input features, optimiser and training budget; only the update policy differs.
2. Selection data: warm-up ticks 0..260 only (train 0..200, validate 201..260). No tick >= 261 may be used to choose architecture or hyperparameters.
3. Search budget: at most 8 configurations from a grid declared in `configs/project.yaml` before any run; selection metric = macro MASE on the core tier over the validation window; if two configs are within 2% relative, take the smaller model.
4. Selection runs are logged as MLflow runs tagged `phase=selection`; evaluation runs tagged `phase=evaluation`.
5. Review point: confirm or replace by the end of M4. Any later change requires re-running all M3 baselines and is recorded as a new decision.
Selection outcome (recorded 2026-11-15):
- Selection run executed on warm-up data only (train ticks 0..200, validate ticks 201..260; seed 42, relative tolerance 0.02) from clean main commit `7777d81f28c2a33a69fbf172172752f626ea55c9`.
- Selected configuration: candidate 3 (`hidden_dims = [32, 16]`, `dropout = 0.1`, `learning_rate = 0.003`, 4,880 parameters), committed in `configs/selected_model.yaml`.
- Winning MLflow run ID: `d015bb02e69f4b4f8a364e780fdff601` (experiment `driftcl-selection`, `phase=selection`).
- Rule applied: smallest parameter count among eligible candidates within 2% relative tolerance of lowest validation core macro-MASE (ties broken by lowest MASE).
- Tolerance effect: candidate 3 was also the lowest-MASE candidate across the grid, so the 2% relative tolerance did not change the winner.
- Grid sensitivity: the grid was nearly flat across candidates on this single-seed validation split.
- Architecture family status: the D-004 architecture family (shared MLP backbone with per-series heads) remains provisional until the end of M4.
Status: provisional (not closed).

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
Decision:
1. The online stream, every forecaster, drift detector and retraining job sees all 94 series zero-filled to the end of the axis (D-012); no series is dropped, retired or masked online, because retirement is only knowable with hindsight.
2. Headline results are reported on the core tier (41 series; none of the 6 retired series is core).
3. The D-013 mask (`trailing_zero_days > 30`, active window `<= last_date`) is a Stage-2 side-by-side diagnostic for extended/sparse/all, always shown next to the unmasked numbers, never replacing them.
4. M5: drift alarms on the 6 retired Whse_S series are labelled "series-death events", listed separately and excluded from drift-detection precision/recall.
Alternatives rejected: dropping the series from training/stream (hindsight); masking in the headline (hides how methods handle a real demand collapse).
Status: accepted (2026-11-12).

## D-014 Stream Simulator Replay Granularity, Event Contract, and Pure Emitter Design
Context: Spec §5.2 Step 3 and §6.5 require chronological logical-time replay for benchmarking without wall-clock dependency or lookahead leakage.
Decision:
1. Replay granularity: The simulator advances in discrete business-day ticks (one tick per business day along the calendar axis).
2. Protocol contract: At tick t, day t's actual demand is revealed in `TickEvent.records`. At the end of tick t, a forecaster predicts day t+1 using only history up to t. Calendar covariates for future dates are known in advance and allowed.
3. Pure emitter design: The simulator is a single-pass forward iterator (`Iterator[TickEvent]`). There is no seek, reset, random access, or `get_history()` method. Consumers maintain their own observation buffers. A second iteration of an exhausted simulator raises `RuntimeError`.
4. Absolute tick numbering: `tick: int` is the 0-based business-day index relative to project global axis start (`data.axis_start`). Setting `start_date` or `end_date` preserves absolute tick indices.
5. Empty ticks: Any business day with zero active records emits `TickEvent(tick=t, date=d, records=())`.
6. Construction-time validation: The simulator inspects input DataFrames at initialization to fail fast on malformed data (schema mismatch, weekend timestamps, dates outside the axis, duplicate records, non-contiguous series). This check is read-only and does not announce series early or shape emitted values.
7. Declared limitation: Cohort selection (`cohort: core | extended | sparse`) queries tiers computed over the full historical period (hindsight), which is a declared evaluation limitation.
Status: accepted (D-015 accepted on 2026-11-12; supervisor consultation pending).

## D-015 Forecast Horizon Assumption (h = 1 business day)
Context: The spec refers to daily aggregation, demand forecasting, residuals, and next forecast, but never states an explicit numerical forecast horizon sentence (SPEC_ISSUES #16).
Decision: The benchmark forecasting task is defined as 1-business-day-ahead daily demand forecasting (h = 1 business day). At the end of business day t, models forecast demand for business day t+1.
Status: accepted (team agreement relayed by the project lead on 2026-11-12; supervisor not yet consulted).

## D-016 Evaluation Metrics, Frozen Lag-5 MASE Scale, Exclusions, and Cohort Aggregation
Context: Spec §8 requires MAE, RMSE, WAPE, and MASE and §12 #26 / Rule 22 require minimum-history exclusion, but the spec omits algebraic formulas, WAPE units, MASE pre-eval windowing and seasonal lag, degenerate-input handling, and cross-series aggregation (SPEC_ISSUES #18, #19). Also note target `demand = max(demand_net, 0)` (D-009), where raw calendar-day aggregation in DATA_PROFILE §6 has 496 of 69,915 series-days with net demand < 0 (0.709%).
Decision:
1. Formulas and target: Metrics evaluate aligned forecasts against `demand` (D-009). MAE and RMSE follow standard definitions; WAPE is the unitless ratio `sum(|y_true - y_pred|) / sum(|y_true|)` (e.g., `0.25` for 25%); MASE is `MAE / scale`.
2. Standardized MASE denominator (M3–M10): Standardize MASE across M3–M10 on the frozen pre-evaluation lag-5 seasonal-naive scale (`mase_seasonal_period = 5`, `mase_warmup_days = 60` trailing business days). Lag-5 is the seasonal-naive lag for a 5-day Mon–Fri business week (D-003, spec §8). `history_y` must end strictly before the first evaluated tick (for first evaluated tick `t0`, `history_y` ends at `t0 - 1`) and must start at the series' first record, never including zero-filled days before it (D-012). An optional `mase_scale` parameter is exposed on `SeriesEvalInput`; changing the denominator later requires recomputing all prior MASE numbers.
3. Fixed thresholds: `min_history_days = 60`, `min_eval_days = 1`, `mase_seasonal_period = 5`, and `mase_warmup_days = 60` are fixed in `configs/project.yaml` in advance and never tuned to improve results.
4. Validation and exclusions: Low-level metric functions raise `ValueError` on shape/length mismatch, non-1D inputs, non-boolean masks, unmasked `NaN`/`inf`, empty/all-masked arrays, or negative `scale`, and return `NaN` when `sum|y| == 0` (WAPE) or `scale == 0` (MASE). In `evaluate_series`: disagreements between `history_y` length and `history_length`, or missing `history_length` when `history_y` is absent, raise `ValueError`; caller masking (`include=False`, `eval_mask`) lets callers handle D-013 series without hard-coding; short-history series (`history_length < min_history_days`) keep MAE/RMSE and exclude WAPE/MASE (`"insufficient_history"`). Excluded series are never silently dropped or zero-filled and are counted in `CohortMetrics`. Caller-excluded series are not validated (`n_eval=0`), and `tiers` must be a collection of strings rather than a `str` (`ValueError` on `str`/`bytes` or non-empty inputs matching zero series).
5. Cohort aggregation: Compute per-series `SeriesMetrics` first, then report both pooled and macro cohort aggregates (`macro_mae`, `pooled_mae`, `macro_rmse`, `pooled_rmse`, `pooled_wape`, `macro_wape`, `macro_mase`, `macro_mase_median`), omitting `wape_excluded` series from both numerator and denominator of `pooled_wape`.
Alternatives rejected: Expanding or post-eval MASE denominators (leakage / shifting yardstick); lag-1 persistence denominator (ignores 5-day business-week seasonality); storing WAPE as 0–100 percentages; zero-filling or silently dropping excluded series; reporting only pooled WAPE (can mask forgetting on smaller series).
Status: accepted.

## D-017 Evaluation Harness Protocol, Reference Forecasters, and Limitations
Context: M3 slice 2 adds the strictly causal logical-time evaluation harness (`src/driftcl/evaluation/harness.py`), typed evaluation boundary parameters in `configs/project.yaml` / `EvaluationConfig`, and two non-learned reference forecasters (`PersistenceForecaster`, `SeasonalNaiveForecaster`) prior to implementing neural baselines, LightGBM, and MLflow experiment logging in subsequent slices.
Decision:
1. Forecaster interface (`Forecaster` protocol): exposes `update(event: TickEvent) -> None` and `predict(next_date: pd.Timestamp) -> Mapping[SeriesKey, float]`, reusing `SeriesKey` from `metrics.py`. Forecasters only receive past/current `TickEvent` records and the target `next_date`; they never see the simulator, raw DataFrame, `series_meta`, D-013 mask, or future events.
2. Strictly causal Stage 1 loop at tick `t`: (a) when `t >= eval_start_tick`, score the pending forecast issued at `t - 1` against `event.demand` before the forecaster sees tick `t` (first-appearance ticks are emitted with `y_pred = NaN`, `scored = False`); (b) collect pre-evaluation `history_y` from each series' first record (D-012) through strictly `eval_start_tick - 1` (`event.tick < eval_start_tick`), then call `forecaster.update(event)`; (c) when `t >= eval_start_tick - 1`, call `forecaster.predict(date_t + 1 business day)`, immediately snapshot into a plain dict, and reject non-Mapping outputs, missing observed series, unexpected extra series, or non-finite values with `ValueError`. The trailing post-stream forecast issued after the last tick is validated but excluded from the tidy `forecasts` table and `canonical_hash`.
3. Fixed evaluation start boundary (`eval_start_tick = 261`, `2013-01-01`): full calendar year 2012 (`261` business days, ticks `0..260`) serves as warm-up and `1,044` of `1,305` business days (`80.0%`) are scored. Chosen in advance so M3 slice 3's `static` baseline sees a complete yearly seasonal cycle rather than becoming a strawman (SPEC_ISSUES #10); never tuned on benchmark outcomes.
4. Side-by-side D-013 reporting (`d013_trailing_zero_days = 30`): Stage 2 defaults to `apply_d013_mask=False` (D-012). When `series_meta_df` is provided, `score_forecast_result` / `evaluate_forecaster` compute unmasked and D-013-masked (`trailing_zero_days > 30`, active window `<= last_date`) reports from identical Stage 1 `forecasts` across tiers present in `series_meta_df` plus `"all"`, requiring `primary_tier` (default `"core"`) to exist.
5. Reference forecasters (`src/driftcl/baselines/reference.py`): `"persistence"` forecasts each series' last observed demand; `"seasonal-naive"` forecasts lag-5 demand (`buf[0]`) once 5 observations exist and falls back to persistence (`buf[-1]`) during cold start (`< 5` observations).
6. Declared limitations: `d013_mask` uses full-window hindsight (`series_meta.last_date`) as permitted only for retrospective Stage 2 diagnostics (D-014); no accuracy figures are recorded until logged runs exist (Rule 23).
Status: accepted (D-013 accepted 2026-11-12; supervisor consultation on D-015 pending).

## D-018 Pre-registered M3 Baseline Protocol
Context: Objective 4 / §11 Phase 3 specify Static, Full Retrain, and Naive Retrain baselines without defining M3 update cadence, "new data only" window length, scaler policy, or shared training budget (`SPEC_ISSUES #20`), and M3 uses the provisional D-004 architecture ahead of M4 confirmation.
Decision:
1. Backbone/features (D-004 provisional): shared MLP backbone + per-series linear heads (`src/driftcl/models/mlp.py`), `lag_window = 20`, 7 calendar features from `next_date` only (5-dim day-of-week one-hot + sin/cos day-of-year), `series_embed_dim = 8`, `max_series_capacity = 128`, `L1Loss`, `AdamW` with `weight_decay = 1e-4`, `epochs = 15`, `batch_size = 1024`, output clamped `>= 0` at inference. Head indices are assigned in first-seen order from series observed `<= t`. Full contiguous lag windows are required in training and inference (`SPEC_ISSUES #21`); series with `< lag_window` observations or no head yet use persistence (last observed value) until the next fit.
2. Static (`"static"`): one fit on all valid full-lag data at `tick == eval_start_tick - 1` (`260`), never updated afterward (scaler frozen too).
3. Full-retrain (`"full-retrain"`): every `retrain_every_days` (`= 20`) business days starting from tick `260`: fresh parameter initialization (`torch.Generator` seeded deterministically from `(seed, fit_index)`), trained on all valid full-lag data `<= t`, same epochs/optimiser/batch budget.
4. Naive-retrain (`"naive-retrain"`): same cadence and retrain ticks; warm-started from current weights with a fresh `AdamW` optimiser, training ONLY on target days since the previous retrain (`W = retrain_every_days`), same epochs/lr/batch. Subsequent CL methods (EWC, replay) reuse this exact window/optimiser/epochs protocol and differ only by penalty/replay.
5. Scaler: per-series `(mean, max(std, 1.0))` fitted on the data of that series' first fit and then FROZEN for all methods (stationary units required for EWC). A series first fitted at a later retrain gets its scaler then.
6. Cadence timing rule: if a measured timing run of one full-retrain-size fit on real warm-up data (`0..260`, CPU deterministic mode), extrapolated across all scheduled retrains, exceeds 10 minutes per full-stream baseline run, use `retrain_every_days = 20` identically for all three baselines; decided strictly on runtime prior to any evaluation run. Measured on real data under deterministic CPU mode: warm-up fit 1.7s (20,543 obs), largest fit 10.3s (114,897 obs); linear extrapolation ~209 retrains at 5 days exceeds 10 min (~21 min), 53 retrains at 20 days ~5.4 min; rule triggered -> `retrain_every_days = 20` for static/full-retrain/naive-retrain (timing, not an accuracy result).
7. Selection grid (D-004 rules): `hidden_dims` in `{[32, 16], [64, 32]}` x `dropout` in `{0.0, 0.1}` x `lr` in `{1e-3, 3e-3}` (8 configs max in `configs/project.yaml`). Rule: among configs with core `macro_mase <= 1.02 * best`, choose the smallest parameter count (ties: lowest `macro_mase`); selection seed `42`; train ticks `0..200`, validate ticks `201..260` (harness `eval_start_tick = 201`, stream cut at `260`).
8. Seeds for evaluation runs: Evaluation seeds: 42, 43, 44, 45, 46 (5 seeds); results reported as mean and std across seeds; selection seed 42.
9. Pre-registration discipline: evaluation runs (`phase=evaluation`) are executed only after D-018, the selected selection config, and config values are committed; settings are never changed after viewing evaluation results without a new decision.
Evaluation outcome (recorded 2026-11-15):
- 5-seed baseline evaluation sweep executed across seeds 42..46 (reference models on seed 42) from clean commit `dad5e72ae264a8ea65e783fb2e07714a91f1952f`.
- 17 finished evaluation runs logged to MLflow experiment `driftcl-evaluation` under `phase=evaluation`.
- Full headline table, per-run MASE records, timings and provenance are documented in `docs/results/baseline_benchmark.md`.
Status: accepted.
