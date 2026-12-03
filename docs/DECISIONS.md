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
Status: accepted (revisit only if the team strongly prefers Prophet). The weekly retrain cadence is superseded by D-021.

## D-003 Granularity (daily vs weekly)
Decision: Business-day axis (Mon–Fri), 1,305 days in 2012–2016. Weekend records (0.84%) are summed into the next business day. Business days with no record are zero-filled. “Days” in the cooldown config now means business days.
Status: accepted.

## D-004 Model architecture - frozen at M4 (confirmed 2026-11-16)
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
M4 freeze (recorded 2026-11-16):
- Decision: CONFIRMED. The architecture family is frozen as implemented: shared MLP backbone (35 -> 32 -> 16) + series embedding (128 x 8) + per-series linear heads, 4,880 trainable parameters, hyperparameters from configs/selected_model.yaml (hidden_dims [32, 16], dropout 0.1, learning_rate 0.003). No replacement was considered after viewing evaluation results (D-018 #9).
- Change control: no change to the architecture, features or shared training budget without a new decision and a re-run of all baselines.
- Mask semantics (SPEC_ISSUES #21): the frozen MLP uses fixed 20-lag windows, so there is no timestep padding. Spec 6.3.2 masking is implemented as a per-sample boolean mask (True = real row) in src/driftcl/models/batching.py: SampleBatch, collate_samples (pads with whole dummy rows: zeros, series slot 0, mask False), masked_l1_loss (torch.where based; mask=None is exactly F.l1_loss) and masked_mean (the shared reduction for the M7 Fisher). Merged in PR #12 (slice 4a, commit 8452bce).
- Verified by tests: padding invariance of the loss, of all 7 parameter gradients and of the per-sample Fisher reduction (vmap + masked_mean) on the real SharedBackboneForecasterNet; padded-row contents (+/-1e6, other series slots) change neither loss nor gradients; NaN/inf in masked rows do not leak forward or backward. Train-mode invariance holds with dropout 0.0; with dropout > 0 the RNG stream depends on the batch shape, so exact invariance holds only in eval mode (the mode the Fisher pass uses).
- EWC scope (M7): backbone.layers.* only; series_embedding and the per-series heads (head_weights, head_biases) adapt freely and carry no penalty.
- AdamW weight decay on unused embedding/head slots is a documented property, unchanged (shrink per step = lr x weight_decay = 3e-7); changing it would alter the reported baseline numbers.
- Cold-start head for new series (spec 6.3.1) is deferred to M6/M7 as a separate code path (spec section 12 item 19); open item.
- Baseline code: src/driftcl/baselines/neural.py is intentionally NOT routed through the shared collate. It trains with nn.L1Loss on unpadded batches (the mask would always be all True), test_fit_uses_l1_criterion pins this, and the M3 baseline numbers stay tied to unchanged code. The shared collate/mask is used by the M7 EWC, replay and Fisher paths, where variable-size batches occur.
- Whether sharing helps is tested by the pre-declared per-series-only variant (M8) and reported either way (D-020 #5).
Status: accepted (confirmed at the M4 freeze, 2026-11-16).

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
Status: accepted (D-015 accepted on 2026-11-12; supervisor consultation pending). Update (2026-11-16): see D-019; the supervisor delegated these decisions to the team on 2026-11-15, so no consultation is pending.

## D-015 Forecast Horizon Assumption (h = 1 business day)
Context: The spec refers to daily aggregation, demand forecasting, residuals, and next forecast, but never states an explicit numerical forecast horizon sentence (SPEC_ISSUES #16).
Decision: The benchmark forecasting task is defined as 1-business-day-ahead daily demand forecasting (h = 1 business day). At the end of business day t, models forecast demand for business day t+1.
Status: accepted (team agreement relayed by the project lead on 2026-11-12; supervisor not yet consulted). Update (2026-11-16): see D-019; the supervisor delegated these decisions to the team on 2026-11-15, so no consultation is pending.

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
Status: accepted (D-013 accepted 2026-11-12; supervisor consultation on D-015 pending). Update (2026-11-16): see D-019; the supervisor delegated these decisions to the team on 2026-11-15, so no consultation is pending.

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

## D-019 Supervisor delegation, forecast horizons and protocol additions
Context: after the M3 baseline results the team asked the supervisor to confirm four design points (horizon, protocol, architecture, framing). On 2026-11-15 the supervisor replied that she has little domain knowledge of the project and delegated the decisions to the team: do what is best for the project and what can be demonstrated at the end; best does not mean easy; it must be achievable. D-019, D-020, D-021 and the D-004 closing entry are therefore team decisions under that delegation. They are not a supervisor confirmation.
Decision:
1. Primary horizon: h = 1 business day stays the single primary horizon (D-015), locked. The detect -> retrain loop needs fast 1-step residuals (ADWIN runs on 1-step residuals). The primary horizon is never changed after seeing results.
2. Secondary horizon, declared before any h = 5 run exists: h = 5 business days, direct strategy (the same frozen architecture and lag inputs, one separate model per horizon, target = demand at t + 5), evaluated for all methods in M10, tier T1. Purpose: test whether the case for retraining grows with the horizon. It is cut first if time is short and then stated as a limitation.
3. Protocol additions (the 2012 warm-up, the 2013-01-01 evaluation start, the 41-series core headline and the all-94-series stream stay as in D-017):
   (a) all three tiers are reported in every results table (core stays the locked headline; per-tier metrics are already logged);
   (b) the natural-drift evaluation population is chosen in M5 by a screening procedure declared in advance and run across all 94 series, before any continual-learning result is seen; reports distinguish all series, core and drift segments;
   (c) uncertainty: the seed standard deviation covers initialisation noise only; paired block-bootstrap 95% confidence intervals (resampling week blocks and series) are computed from the logged forecasts.parquet artifacts (no retraining) for every pairwise MASE difference, and a ranking claim is made only if the interval excludes zero;
   (d) compute is measured as optimizer steps / samples processed and fit wall time, not whole-process time (the whole-process timings in docs/results/baseline_benchmark.md include process start-up and are only a rough indication);
   (e) "single dataset" is stated as a limitation; a second public retail dataset is tier T2 and only if M10 finishes early.
Alternatives rejected: changing the primary horizon after the baselines were run; reporting only the seed standard deviation.
Status: accepted (2026-11-15, team decision under the supervisor's delegation).

## D-020 Decision-map framing, pre-declared "justified" criterion and drift-triggered comparator
Context: the headroom at h = 1 is small (docs/results/baseline_benchmark.md), so the contribution cannot be "beats full retrain". The current baselines retrain periodically on all series, so forgetting cannot show up in them (the spec's Naive Retrain on New Data Only is realised periodically in M3 under D-018).
Decision:
1. Deliverable: a decision map, not a single number: accuracy (absolute MASE and the fraction of the static -> full-retrain gap closed), compute (D-019 3d) and retention (forgetting on non-drifted series) across drift regimes: natural segments (primary) and synthetic injections at several severities (secondary, spec 5.3).
2. Reference point: periodic naive-retrain closes about 74% of the static -> full-retrain gap on the core headline at h = 1 (derived from the logged means; compute to be re-measured under D-019 3d).
3. Pre-declared meaning of "justified" in a drift regime: the drift-triggered EWC + replay method is justified there if (i) it is not Pareto-dominated on (accuracy, compute) by periodic naive-retrain, periodic full-retrain or the global LightGBM baseline (D-021), AND (ii) it forgets less than the matched triggered, segment-only naive fine-tune, with the bootstrap interval (D-019 3c) excluding zero. If no regime satisfies this, that is the reported finding.
4. Added comparator: M6 must include a triggered, segment-only naive fine-tune (same detector, window and optimiser protocol as D-018 #4, no penalty and no replay) alongside the periodic baselines. It is the matched comparator for forgetting.
5. Per-series test: the per-series-only variant (M8; identical features and retrain cadence, no shared backbone) is pre-declared and reported either way, to separate "sharing helps" from "EWC helps".
6. Fallback: if the M5 screening finds fewer than 5 qualifying natural drift segments, controlled injection on real series becomes the primary continual-learning evaluation and the report says so. The threshold is set now, before any continual-learning result exists; it may be adjusted only before M10 and never after seeing M10 results.
7. Novelty wording stays narrow (spec 2 and 13): domain transfer of online EWC + replay to retail demand, a detector-defined task boundary, and the empirical characterisation above.
Status: accepted (2026-11-15, team decision under the supervisor's delegation).

## D-021 Global LightGBM baseline pulled forward (M8a); supersedes the cadence in D-002
Context: D-002 chose LightGBM retrained weekly. Whether a tuned tree model beats the small MLP shapes the whole narrative, so it should be known early.
Decision:
1. A global LightGBM baseline (one model over all series, series id plus the same lag and calendar features as the MLP, h = 1) is built right after M4 as "M8a" and run through the same harness and metrics. Per-series variants stay in M8.
2. Retrain cadence: every retrain_every_days (= 20 business days) at the same ticks as the MLP baselines (D-018), replacing "weekly" in D-002, so the comparison is about the model family and not the update schedule.
3. Pre-registration: any hyperparameter choice uses warm-up data only (ticks 0..260, the same split as D-004); the model config is committed before any phase=evaluation run (D-018 #9).
4. Whatever the result, it is reported (rule 20 in .agents/rules/03-ml-invariants.md); if it wins, that is a finding.
Alternatives rejected: leaving LightGBM to M8 (too late, the narrative would be decided without it); a weekly cadence (confounds the model family with the update frequency).
Status: accepted (2026-11-15, team decision under the supervisor's delegation).

## D-022 Baseline determinism via isolated per-fit generators
Context: Neural baseline reproducibility previously risked reliance on global RNG state (e.g., torch.manual_seed, random.seed, np.random.seed). Any intervening RNG consumption across threads or scripts could silently compromise reproducibility.
Decision: Determinism is achieved with isolated per-fit generators (make_fit_generator(seed, fit_index)) and explicit dropout generators passed directly to network and training loops, verified by tests (test_static_baseline_determinism_global_rng_and_seed_sensitivity, test_determinism_full_and_naive_baselines, and the truncation-invariance tests in tests/test_baselines_neural.py and tests/test_harness.py). reproducibility.set_seed is kept for scripts and CLIs that need global seeding, but the baselines do not depend on it.
Alternatives rejected: relying solely on global torch.manual_seed; re-seeding the global RNG before every fit.
Status: accepted (2026-11-17, team decision under the supervisor's delegation).

## D-023 Compute and provenance logging contract
Context: Under D-019 3d and rule 02, MLflow evaluation runs must record data provenance and fine-grained compute metrics rather than coarse whole-process timings.
Decision:
1. Metric names and definitions:
   - `fit_wall_time_seconds`: accumulated wall-clock time spent inside forecaster fit calls (`fit_on_history`). Fit time is a strict subset of evaluation time (`eval_time_seconds`) and is never added to it.
   - `optimizer_steps_total`: total number of `optimizer.step()` executions across all fits.
   - `train_samples_total`: total training samples processed across all epochs and fits (`sum(epochs * n_samples)`). Fits with no training windows contribute zero steps and zero samples.
2. Provenance parameters:
   - `data_series_sha256`: lowercase SHA-256 hex digest of `processed_dir/series.parquet`.
   - `data_series_meta_sha256`: lowercase SHA-256 hex digest of `processed_dir/series_meta.parquet`.
3. Scope: Neural baseline forecasters expose these compute accumulators; reference baselines (`persistence`, `seasonal-naive`) do not and omit these metrics. M8a LightGBM must expose equivalent attributes (with its own definitions of steps and samples fixed in the M8a plan).
4. Historical runs: The 17 evaluation runs logged prior to H2 lack these keys; their data hashes are preserved in `docs/PROJECT_STATE.md`.
Alternatives rejected: logging whole-process wall time as compute; summing fit time and eval time.
Status: accepted (2026-11-17, team decision under the supervisor's delegation).

## D-024 Global LightGBM baseline (M8a): design, pre-registered selection grid, compute contract
Context: D-021 pulled the global LightGBM baseline forward as M8a. This entry fixes the design before any code or run exists.
Decision:
1. Model and features: one global LightGBM regressor over all series. 28 features: the same 20 causal lags and 7 calendar features as the frozen MLP (D-018 #1; lag_window is read from configs/selected_model.yaml) plus the series index as an integer categorical feature. Lags and targets are standardised with the frozen per-series scalers (D-018 #5); predictions are un-scaled and clamped >= 0. A series with no assigned index or scaler, or without a full contiguous lag window, uses persistence exactly as in the MLP baselines. A series first seen after a fit enters the training set at the next retrain tick.
2. Objective and cadence: objective regression_l1 (matches the MLP L1 loss and the MAE/MASE metrics). Full retrain from scratch at the same 53 ticks as full-retrain (260, 280, ..., 1300) on all valid windows <= t. Fixed number of boosting rounds, no early stopping (no validation data exists in the live stream). Model name: lightgbm.
3. Determinism: n_jobs=1, deterministic=True, force_row_wise=True, random_state=seed, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8 (so evaluation seeds 42..46 are meaningful), verbose=-1. Verified by repeat-run identity, truncation invariance, seed sensitivity on data large enough to split, and a test pinning the exact parameter dict passed to LightGBM.
4. Pre-registered selection (D-004 pattern): warm-up data only; one fit at tick 200 on windows with target ticks <= 200; validate on ticks 201..260 (harness eval_start_tick = 201, stream cut at 260); selection seed 42; metric core macro-MASE. Grid of 8 declared now: num_leaves {15, 31} x learning_rate {0.03, 0.1} x n_estimators {200, 400}; min_child_samples = 20 fixed; all other parameters as in item 3. Rule: among configs with core macro-MASE <= 1.02 x best, choose the smallest by (n_estimators x num_leaves, num_leaves, lower macro-MASE). The winner is committed as configs/selected_lightgbm.yaml before any phase=evaluation run. Evaluate mode for lightgbm refuses unless both configs/selected_model.yaml and configs/selected_lightgbm.yaml exist, are committed, and the git tree is clean. Selection runs are tagged phase=selection and model=lightgbm.
5. Compute contract (extends D-023): attributes fit_wall_time_seconds_total, optimizer_steps_total = boosting rounds actually trained (the booster's iteration count, not the configured n_estimators), train_samples_total = sum over fits of rows x rounds actually trained. Fit wall time is the only quantity comparable across model families.
6. Provenance: runs log the D-023 data hashes, the lightgbm package version, the selected LightGBM parameters, and selected_lightgbm_sha256 as a separate key. The key selected_model_sha256 keeps meaning the MLP file because scripts/summarize_runs.py checks it for consistency across models. As for selected_model.yaml, the hash is of the working-copy bytes (see the PROJECT_STATE open issue on line endings).
7. Implementation constraints: src/driftcl/baselines/neural.py stays byte-identical (verified by an empty git diff); the new forecaster lives in src/driftcl/baselines/gbm.py (not lightgbm.py, to avoid shadowing the package name) and subclasses FullRetrainBaselineForecaster, overriding only the model-specific fit and predict methods; slice 8a-1 verifies that this is possible without touching neural.py.
8. Reporting: whatever the result, it is reported (rule 20); if LightGBM wins, that is a finding.
Alternatives rejected: raw (unscaled) targets (the L1 loss would be dominated by large series, misaligned with macro-MASE); early stopping; a weekly cadence (D-021); a larger grid.
Status: accepted (2026-11-18, team decision under the supervisor's delegation).

## D-025 Compute reporting policy and deferred timing protocol
Context: After M8a, a controlled re-run of 20 evaluation runs (static, full-retrain, naive-retrain and lightgbm, seeds 42-46, commit e3c746e, separate MLflow store) reproduced every original canonical_hash bit for bit, so the compute counters (optimizer steps, training samples) are exact and identical across seeds. Fit wall time on the development laptop (plugged in, in use, Windows Balanced power plan; hardware model and thread settings not recorded) varied by 2.3x to 4.5x (max/min) across runs that did identical work; for example LightGBM seed 44 took 272.9 s in one session and 92.7 s in another. The cause of the variation is not established.
Decision:
1. Fit wall time is reported per model as n, min, median, max and the max/min spread. The minimum is named the best-case figure. Cross-family ratios are given as a range (ratio of minima to ratio of medians) and labelled indicative, not a precise measurement.
2. Compute counters (optimizer steps, training samples) are compared only within a model family (the three MLP baselines). A boosting round is not an SGD step and the LightGBM sample counter is rows x rounds (D-023, D-024), so fit wall time is the only quantity comparable across families.
3. No repeat timing session is run now. A controlled timing protocol is part of M10: laptop plugged in, High performance power plan, other applications closed, models interleaved per seed, at least 5 repeats per model, and the power plan, hardware and thread settings recorded with the results.
4. Headline accuracy results are unaffected; they remain the 22 evaluation runs in the main MLflow store.
Alternatives rejected: repeating the session until the timings look stable; reporting a mean or median alone; comparing counters across model families; suppressing wall times.
Status: accepted (2026-11-28, team decision under the supervisor's delegation).

## D-026 No-new-runs forecast analysis: pre-registered protocol
Context: D-019 requires paired block-bootstrap intervals for formal model comparisons; seed ranges cover seed noise only. The 22 phase=evaluation runs in the main MLflow store have logged forecasts.parquet files (verified 2026-11-28: all 22 present, identical (tick, series) rows across models, 94,354 rows, 94,342 scored, 94 series, ticks 261..1304, identical y_true). This entry fixes the analysis before any forecast file is analysed.
Decision:
1. Scope and data. No new model runs. Inputs: forecasts.parquet of the 22 evaluation runs (persistence, seasonal-naive, static, full-retrain, naive-retrain at commit dad5e72; lightgbm at commit e0edc69), the evaluation block of configs/project.yaml, and data/processed/series.parquet and series_meta.parquet (their SHA-256 must equal the hashes recorded in docs/results/baseline_benchmark.md, else stop). Formal comparisons cover static, full-retrain, naive-retrain and lightgbm (6 pairs). persistence and seasonal-naive are reported descriptively only.
2. Metrics. The frozen definitions are reused (D-012, D-016, D-017, D-018): unmasked scoring (D-013 masked variant not used), per-series MAE over scored ticks, frozen MASE scale from pre-evaluation history (lag 5, trailing 60 observations, history from the series' first record, ending at tick 260), the same series inclusion and exclusion rules as the logged runs (evaluate_cohort; macro-MAE and macro-MASE may use different series sets), macro averages over included series per tier (core, extended, sparse, all). Existing evaluation code is reused wherever possible and is not modified.
3. Gate (hard stop). For each of the 22 runs and each tier (core, extended, sparse, all) the recomputed unmasked macro-MASE and macro-MAE must equal the logged MLflow values (relative tolerance 1e-9) and the series counts must match exactly. If any run fails, the analysis stops, no result is reported, and the discrepancy is recorded as a finding.
4. Seed handling. For static, full-retrain, naive-retrain and lightgbm the per-(series, tick) absolute error is averaged over seeds 42..46. Macro-MASE and macro-MAE are linear in absolute errors, so the metric of the seed-averaged errors equals the mean of the per-seed metrics (the headline means); this identity is checked against the logged means (tolerance 1e-9) as part of the gate. persistence and seasonal-naive have one run.
5. Paired block bootstrap. Statistic: difference of tier macro-MASE (and, separately, of tier macro-MAE) between two models, A minus B. Resampling unit: moving blocks of consecutive evaluation ticks (ticks 261..1304, 1044 ticks). Primary block length L = 20 business days (the retrain cadence); sensitivity L = 5 and L = 60. A resample draws ceil(1044 / L) block start positions uniformly with replacement from the valid starts, concatenates the blocks, truncates to 1044 ticks, and gives each tick an integer weight equal to the number of times it is included. A series' resampled MAE is the weighted mean of its absolute errors over its scored ticks; a series with zero total weight in a resample is dropped from the macro mean of that resample for all models. The same weights are used for every model and series (paired). B = 10,000 resamples, numpy default_rng seed 20261128. Report the point estimate and the 2.5% and 97.5% percentile interval. Intervals are descriptive and uncorrected for multiplicity (6 pairs x 3 tiers x 2 metrics); the report states this. A pair is called distinguishable on a metric and tier only if the interval excludes 0 at L = 5, 20 and 60.
6. Over time. Macro-MASE per model, tier and calendar year (2013, 2014, 2015, 2016) with the frozen scale: per-series MAE over scored ticks falling in the year; series with no scored tick in the year are excluded from that year's mean and the number included is reported. Descriptive only, no intervals; differences to static are shown.
7. MASE-scale check. Per tier: the distribution of the frozen scale (min, 10th, 25th, 50th, 75th, 90th percentile, max), the distribution of scale divided by the series' mean demand over its pre-evaluation history, and the number of included series. Per model and tier: the share of the sum of per-series MASE contributed by the 3 series with the largest MASE (top-3 share) and the median per-series MASE. Per pair: the number of series where A has lower MAE than B. No series is trimmed or excluded from any headline number because of this check. Interpretation rule: a pair's MASE ordering in a tier is described as interpretable only if the L = 20 intervals of the macro-MAE difference and the macro-MASE difference have the same sign (both exclude 0 on the same side, or both include 0); otherwise the pair is reported as metric-dependent.
8. Lower-volume hypothesis. Volume v_s = mean demand of series s over its pre-evaluation history (ticks before 261, from its first record). For included series of all tiers, r_s = log(MAE_lightgbm,s / MAE_full-retrain,s) on seed-averaged errors; series with zero MAE for either model are dropped from this statistic and their number is reported. Primary statistic: Spearman rank correlation rho between v_s and r_s. The hypothesis (lightgbm relatively better on lower-volume series) predicts rho > 0. The 95% percentile interval comes from the same block bootstrap (r_s recomputed in each resample, v_s fixed, a series with zero MAE in a resample dropped from that resample) at L = 20, with L = 5 and L = 60 as sensitivity. The hypothesis is called supported only if the interval excludes 0 on the positive side at L = 5, 20 and 60; contradicted only if it excludes 0 on the negative side at all three; otherwise not established. Secondary, reported but not primary: the same statistic for lightgbm vs naive-retrain and lightgbm vs static, and the median r_s per tier. The MAE ratio is scale-free, so the MASE scale does not enter this test.
9. Reporting. Tables are generated by a script (scripts/analyze_forecasts.py) into docs/results/forecast_analysis.md with the exact command, commit, data hashes and MLflow run ids. Every output declared above is reported whatever it shows. No analysis choice (block lengths, seed, pairs, tiers, statistic, thresholds, hypothesis, interpretation rules) is changed after the first real run. Any additional analysis is labelled exploratory and placed in a separate section. Nothing is tuned and no model is re-run.
10. Implementation constraints. Analysis code lives in src/driftcl/analysis/ and scripts/analyze_forecasts.py. src/driftcl/baselines/neural.py, gbm.py, the evaluation harness, metrics and logger are not modified. Tests use synthetic data and cover the seed-average identity, gate failure detection, bootstrap pairing and determinism, block construction, and the volume statistic; they are mutation-checked in review.
Alternatives rejected: unpaired seed-range comparisons only; bootstrapping series instead of time (ignores serial correlation and the shared stream); choosing the block length from the data; trimming sparse series by MASE scale; picking a multiplicity correction or thresholds after seeing results.
Status: accepted (2026-11-28, team decision under the supervisor's delegation).

## D-027 D-026 implementation clarifications (fixed before the first real analysis run)
Context: D-026 fixes the analysis; this entry fixes implementation details it leaves open, before any real forecast file is analysed. It changes no D-026 choice.
Decision:
1. Resampling generator: for each block length L in {20, 5, 60} a fresh numpy default_rng(20261128) generates the B = 10,000 block-weight rows with make_block_weights. The weights for one L are shared by every model, pair, tier, metric and the volume statistic.
2. Formal pairs (A minus B, fixed order): full-retrain vs static; naive-retrain vs static; lightgbm vs static; naive-retrain vs full-retrain; lightgbm vs full-retrain; lightgbm vs naive-retrain. Formal tiers: core, extended, sparse (the 6 x 3 x 2 count in D-026). The "all" tier is reported in the gate and headline tables only; no interval or hypothesis rule is applied to it.
3. Distinguishable: the 95% interval excludes 0 at L = 5, 20 and 60 and lies on the same side of 0 at all three. If it excludes 0 at all three but on different sides, the pair is reported as not distinguishable (sign flips across L).
4. Interpretation rule (D-026 item 7): at L = 20 each of the macro-MAE-difference and macro-MASE-difference intervals is classed positive (lower bound > 0), negative (upper bound < 0) or includes_zero. The ordering is interpretable if the two classes are equal, otherwise metric-dependent.
5. Seed-average identity (D-026 item 4): for each of static, full-retrain, naive-retrain, lightgbm and each tier in core, extended, sparse, all, the macro-MAE and macro-MASE of the seed-averaged absolute errors must equal the mean of the five logged per-seed values, relative tolerance 1e-9; a failure is a hard stop like a gate failure.
6. Evaluation ticks must be exactly 261..1304 (1,044 ticks) and the series set must be identical across all 22 runs, else hard stop. Inclusion flags and MASE scales are taken from the official scorer and must be identical across the 22 runs, else hard stop.
7. Bootstrap samples of the lower-volume rho may be NaN when fewer than 3 valid pairs remain in a resample; percentiles are computed over finite samples and the number of NaN samples is reported.
8. Run discovery: exactly the 22 FINISHED runs with tag phase = evaluation in experiment driftcl-evaluation: persistence and seasonal-naive with 1 run each, static, full-retrain, naive-retrain and lightgbm with seeds 42..46 each. Any other count, a duplicate seed, or a missing seed is a hard stop. Data files series.parquet and series_meta.parquet must have SHA-256 equal to the values recorded in docs/results/baseline_benchmark.md (91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB and FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1, case-insensitive), else hard stop.
Alternatives rejected: one shared generator across block lengths (results would depend on execution order); applying intervals to the "all" tier (not in the D-026 multiplicity count).
Status: accepted (2026-12-01, team decision under the supervisor's delegation).
