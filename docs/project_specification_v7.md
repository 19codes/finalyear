# Drift-Aware Continual Learning MLOps Framework for Retail Demand Forecasting

**Final Year Engineering Project — Specification Document (v7)**
**Team size:** 4
**Status:** Revised after seven rounds of structured technical review

---

## 0. Changelog — What Changed and Why

Three review rounds have now been incorporated. Not every criticism was accepted at face value — some forced a redesign, some needed scoping/clarification, one was factually wrong, and one (round 3) is pushed back on rather than accepted, with the reasoning stated. Being able to walk an examiner through which critiques you accepted, partially accepted, or rejected -- and why -- is stronger defense material than a spec with no visible reasoning trail.

### Round 1-2

| # | Issue raised | Verdict | Fix applied |
|---|---|---|---|
| 1 | EWC needs discrete task boundaries; a continuous stream has none | Valid -- required redesign | Task boundaries defined as drift-triggered retrain events (online/streaming EWC, precedented in load-forecasting CL literature). |
| 2 | ADWIN can't distinguish drift from normal seasonality | Valid -- required redesign | Detection runs on deseasonalized residuals, not raw demand. |
| 3 | "Retention" metric contradicts forgetting obsolete patterns | Valid but overstated -- clarified | Retention measured on unrelated, non-drifted series, not the drifted series' own obsolete pattern. |
| 4 | Aggregation destroys SKU-level business value | Valid but overstated -- mitigated | Top-down reconciliation added. **(Revisited and weakened in round 3 -- see below.)** |
| 5 | Synthetic drift injection is "a fabricated problem" | Overstated -- reframed | Natural drift promoted to primary evaluation, synthetic to secondary ablation. |
| 6 | K-S assumes i.i.d.; time series violates this | Valid -- scoped down | K-S restricted to windowed feature-distribution comparison, flagged as heuristic; Page-Hinkley as fallback. |
| 7 | EWC requires expensive Hessians | Factually incorrect -- corrected | Diagonal FIM only, first-order. **(Refined further in round 3 -- see below.)** |
| 8 | No backpressure design -- does forecasting halt during retraining? | Valid -- required redesign | Asynchronous retraining, hot-swap only after validation gate. |
| 9 | Bloated stack, scope creep risk | Valid -- tightened further | Buffer week added; dashboard/MLflow scope reduced. |
| 10 | Naive-retrain baseline shouldn't be a stretch goal | Valid, adopted in full | Promoted to core baseline. |

### Round 3

| # | Issue raised | Verdict | Fix applied |
|---|---|---|---|
| 11 | Residual-based detection is a catch-22: a static reference model drifts itself and causes false positives; a dynamic one adapts and masks real drift | **Partially valid -- mitigated, not fully solved** | §6.1 revised: reference model's update cadence is now explicitly decoupled from the drift-detection loop -- refreshed on a slow, fixed schedule (e.g. quarterly), frozen in between. This prevents the "adapts and masks" failure mode. The "static and eventually stale" risk is reduced, not eliminated, and is now named as a residual, monitored risk rather than implied to be solved. |
| 12 | Top-down SKU reconciliation blindly hides cannibalization (SKU substitution within a stable category total) | **Valid, and the strongest point raised so far -- v2's claim was overstated** | §5.4 rewritten: reconciliation is now explicitly framed as a directional allocation for capacity planning, not SKU-level precision. Added a cheap supplementary signal -- rolling share-of-category volatility per SKU -- to flag likely cannibalization events even when the aggregate looks stable, without claiming to solve SKU-level forecasting. Cannibalization-accurate SKU forecasting is now stated as explicit non-goal / future work. |
| 13 | Frequent/noisy drift triggers create EWC "micro-tasks," washing out the Fisher regularization | **Valid -- standard fix was missing** | §6.3: added a minimum task duration / cooldown (hysteresis) between drift-triggered task boundaries, a standard debounce pattern for streaming detectors. |
| 14 | True empirical Fisher needs per-sample gradients, not a batch-averaged gradient; naive per-sample loops or BackPACK are the only options and are a bottleneck | **Valid correction to v2's oversimplification -- but "severe bottleneck" is overstated at this project's scale** | §6.3: corrected to specify per-sample gradients computed via `torch.func` (`vmap` + `grad`, built into PyTorch ≥2.0) rather than manual loops or an external dependency. At a replay-buffer scale of hundreds to low thousands of samples, this is tractable, not a pipeline bottleneck -- but it is real extra engineering v2 glossed over. |
| 15 | Async hot-swap will always lag fast, transient drift (e.g. a 4-day viral spike) -- the system deploys the fix as the event is already ending | **Valid, and not fixable by design tweaks -- accepted as a fundamental scope limitation** | §1 and §12: the framework's target is now explicitly scoped to sustained/structural drift (promotions, discontinuations, regime shifts over weeks), with transient spikes stated as out of scope for this architecture class. This is true of essentially all detect-then-retrain systems in the literature, not a flaw unique to this design -- but pretending otherwise would be dishonest, so it's stated as a limitation, not solved away. |
| 16 | The LightGBM/Prophet sanity baseline is "dangerous" -- if it wins, the whole project looks unjustified | **Rejected as framed -- the baseline stays, the research question is reframed instead** | §3 and §13: the aim is reframed from "prove our system is best" to "characterize when continual-learning complexity is/isn't justified over a cheap retrained baseline." A sanity-baseline win is now a valid, defensible, reportable outcome by design, not a risk to be engineered away. Removing the baseline to avoid this would be the actual academic problem. |

### Round 4

| # | Issue raised | Verdict | Fix applied |
|---|---|---|---|
| 17 | Experience Replay uniformly samples history, including a drifted series' own stale pre-drift data, which fights the adaptation the drift trigger just requested | **Valid -- buffer design gap** | §6.4 (new): replay sampling is scoped -- once a task boundary opens for a series, that series' pre-drift history is excluded/downweighted from replay for the duration of the task; replay for other, stable series continues unaffected. |
| 18 | Correlated/macro-level drift can shrink the "non-drifted" validation pool to nothing, causing the validation gate to fail every candidate against a corrupted baseline | **Valid -- fallback was missing** | §7: validation gate now falls back to a temporal holdout (pre-drift window of the same series) when the cross-sectional non-drifted pool drops below a minimum size; every fallback event is logged, not silent. |
| 19 | A frozen, quarterly-refreshed seasonal reference is blind to moving holidays (Easter, Diwali, Ramadan, Black Friday), which will misfire ADWIN into treating a holiday as structural drift | **Valid -- the strongest point this round** | §6.1 revised: reference model now includes explicit holiday-effect regressors (Prophet-style calendar lookup), not just fixed day-of-week/month decomposition. Known moving-holiday windows are excluded from triggering a task boundary even if the residual spikes. |
| 20 | MLflow is a registry/tracker, not a serving orchestrator; the hot-swap mechanism was undefined hand-waving | **Valid -- architecture gap** | §7 revised: explicit in-process model manager inside the FastAPI app -- background polling of the MLflow registry alias, load-off-path, atomic reference swap under a lock. In-flight requests keep their existing reference; production-grade serving infra (KServe/Seldon) explicitly stated as out of scope. |
| 21 | EWC's protection of "important" weights directly conflicts with adapting to structural drift; the ablation may show optimal lambda is ~0, making EWC pointless | **Valid concern, already anticipated by the planned ablation -- clarified, not newly broken** | §6.3 extended: model architecture now explicitly separates a **shared backbone** (protected by EWC, cross-series knowledge) from **per-series/category-specific parameters** (adapt freely, not EWC-penalized). This gives EWC a coherent job -- protect cross-series retention -- instead of fighting the very adaptation the drifted series needs. The ablation still runs; a result near lambda-to-zero is now a finding about how much is actually shared across series, not evidence the whole mechanism was misapplied. |

### Round 5

| # | Issue raised | Verdict | Fix applied |
|---|---|---|---|
| 22 | Shared backbone across heterogeneous series (e.g. Winter Coats vs Bread) risks negative transfer; a lambda-to-zero result would mean the architecture itself degrades accuracy, not just that EWC is unnecessary | **Partially valid -- real mechanism, overstated conclusion; missing comparison added** | §4/§6.3: baselines are now explicitly specified to include a **per-series (no shared backbone) variant**, isolating "does sharing help at all" from "does EWC regularization help" -- two different ablations that were being conflated. A negative-transfer finding is now directly measurable, not inferred from the lambda sweep alone. |
| 23 | Stream simulator (fast historical replay) and async wall-clock retraining run on different clocks; a candidate can be stale relative to the simulator's advanced position by the time it's promoted | **Valid -- the strongest point raised across all five rounds** | §6.5 (new): evaluation (Objective 4) and the live demo (Objective 5) are explicitly decoupled. Benchmarking runs in **logical/event time** (retrain is instantaneous in the simulated timeline; wall-clock cost is logged separately as the efficiency metric). Only the Objective 5 dashboard demo uses throttled real-time pacing, documented as a visualization choice, not a performance claim. |
| 24 | Fixed cooldown after a task boundary opens has no escape hatch -- a second, larger shock arriving mid-cooldown is either ignored or dumped as one destabilizing update once the cooldown lifts | **Valid -- missing severity override** | §6.3: cooldown now has a **severity override** -- if drift evidence during the cooldown exceeds a stricter secondary threshold, the cooldown ends early and a new task boundary opens immediately, rather than queuing a compounded shock. |
| 25 | Replay mixes new post-drift data from series A with old pre-drift data from series B/C in the same batch, "fabricating a joint distribution that never occurred" and corrupting stable series | **Rejected as stated -- assumes an architecture this spec doesn't have** | Not applied as a redesign. The shared-backbone/per-series-head design (§6.3) computes each series' loss independently through its own head; a batch mixing series/timepoints is standard multi-series SGD, not joint-distribution modeling, since no component models cross-series interaction at a shared timestamp. §12 (new item) flags this as a real constraint *if* cross-series interaction modeling is added later, not a flaw in the current design. |
| 26 | A single static lambda can't be right for both severe drift (discontinuation, needs near-total plasticity) and subtle drift (needs a delicate update) | **Valid -- added as a bounded heuristic, not a new adaptive subsystem** | §6.3: lambda is now scaled per-task by a cheap heuristic (inversely proportional to the triggering residual's magnitude) instead of one global constant. Full learned/adaptive lambda tuning is explicitly named a stretch goal, not core scope -- avoids reopening the scope-creep risk closed in earlier rounds. |

### Round 6

| # | Issue raised | Verdict | Fix applied |
|---|---|---|---|
| 27 | A new Category×Warehouse series appearing mid-stream (product introduction) has no embedding index / output head in a fixed-shape PyTorch graph -- will crash with a shape/index error, and standard EWC has no mechanism for expanding parameter shapes | **Valid -- required a missing onboarding path** | §6.3 (new subsection 6.3.1): dynamic series are handled by a **reserved-capacity or hashed embedding table** for per-series heads, sized beyond currently-known categories, plus a **cold-start default** (new series initialized from a nearest-neighbor or category-average head) instead of a from-scratch random head. New parameters have no prior-task Fisher entry, so EWC simply doesn't constrain them until they accumulate their own task history -- stated explicitly rather than left implicit. |
| 28 | Scaling lambda inversely to *absolute* residual magnitude confounds drift severity with sales volume -- a tiny relative dip in a high-volume category swamps a massive relative shift in a low-volume one | **Valid -- clean, cheap fix** | §6.3: the heuristic now scales lambda against a **normalized (relative) residual** -- e.g. a z-score against the series' own rolling residual std, or percentage deviation from its rolling mean -- not the raw absolute residual. |
| 29 | Replay's "currently stable" pool includes series that drifted long ago and haven't retriggered since; their old, superseded pre-drift-of-that-earlier-event data can still contaminate another series' replay batch | **Valid -- §6.4's original fix only covered the actively drifting series** | §6.4 extended: every series' replay-eligible pool is restricted to data **after that series' own most recent task boundary** (or exponentially decayed by recency), not just the currently-drifting series' pre-drift history. Applies the same task-aware logic uniformly instead of only to the active case. |
| 30 | The atomic hot-swap briefly holds old and new PyTorch models in memory simultaneously, risking an OOM kill on memory-constrained hardware | **Real mechanism, overstated conclusion for this project's scale** | Not treated as a redesign. §7 now states an explicit memory-budget check (expected single-model footprint, confirm 2x fits comfortably in available RAM) as an early Objective 3 sanity step. At the lightweight MLP/small-recurrent scale this spec calls for, a transient 2x footprint is tens of MB, not a real OOM risk on 8GB+ hardware -- flagged in §12 as a check-early item, revisited only if the base model later scales up significantly. |

### Round 7

| # | Issue raised | Verdict | Fix applied |
|---|---|---|---|
| 31 | The temporal-holdout validation fallback (§7) evaluates a post-drift-adapted candidate against *pre-drift* data -- guaranteeing rejection of a model that adapted correctly | **Valid -- a real logic bug from round 4, uncaught for three rounds** | §7 corrected: the fallback now validates against **sequential post-trigger data** (ground truth accumulated after the drift event), accepting a short delay to gather a few days of it, instead of pre-drift history. |
| 32 | No concurrency policy for a second drift trigger arriving while the retrainer is still processing the first -- risks a permanently forked model state or an ever-growing backlog | **Valid -- missing design** | §7 (new): a single global retrain lock serializes retraining; additional triggers arriving mid-retrain are queued and coalesced into one batched multi-series update once the active job finishes, always trained against whichever model is current at dequeue time -- never against a stale, already-superseded base. |
| 33 | The normalized-residual lambda heuristic (§6.3, round 6 fix) uses a *continuously rolling* std, which explodes during the very drift event it's meant to measure, flattening the signal exactly when plasticity is needed most | **Valid -- same class of bug as the un-frozen reference model in §6.1, now fixed the same way** | §6.3: the normalizer is now **frozen to the pre-trigger baseline** rolling std (computed before the task boundary opened), not a continuously updating window that includes the anomaly itself. |
| 34 | Batching variable-length series through the shared backbone requires zero-padding; backpropagating through padded positions corrupts the Fisher diagonal, causing EWC to "protect" dead padding weights | **Valid -- standard variable-length-sequence gotcha, unaddressed until now** | §6.3.1 (extended): explicit requirement for attention masks / sequence packing (e.g. `pack_padded_sequence`) in the forward pass, so gradients -- and therefore the Fisher diagonal -- are computed only on valid timesteps, never on padding. |
| 35 | sMAPE is unstable and asymmetrically biased near zero-demand periods, which this sparse retail dataset has even after aggregation | **Valid -- standard, well-documented forecasting-metric critique** | §8: sMAPE replaced with **WAPE** and **MASE**. MASE reuses the seasonal-naive reference model already built for drift detection (§6.1) as its naive-forecast denominator -- one less thing to build separately. |

---

## 1. Problem Statement

Machine learning models deployed in production, non-stationary retail environments experience performance degradation over time due to **concept drift** and **covariate shift** — changes in demand patterns caused by promotions, product discontinuation, and shifting consumer behavior, distinct from ordinary weekly/seasonal cycles that a well-fit model should already internalize. In inventory and supply-chain systems, static demand forecasting models become stale, leading to **overstock** (wasted capital, storage cost) or **stockouts** (lost sales, customer churn).

Full retraining from scratch on every drift event is computationally expensive and slow. Naive fine-tuning on only the newest batch is cheap but causes **catastrophic forgetting** of demand patterns unrelated to the drift (e.g., forgetting a stable category's baseline while overfitting to another category's promotional spike).

This project builds an MLOps framework that (a) separates true concept drift from routine seasonality before triggering anything, and (b) when genuine drift is confirmed, retrains using a hybrid of Elastic Weight Consolidation and Experience Replay so that the update is confined to the drifted segment rather than corrupting everything the model already knows.

**Explicit scope boundary:** this framework targets *sustained/structural* drift — promotions, discontinuations, and regime shifts unfolding over days to weeks — not transient, fast-moving spikes (e.g. a 3–4 day viral demand surge). Any detect-then-retrain architecture has a floor on reaction latency (detection delay + retrain time + validation), so by the time a candidate model is validated and hot-swapped, a sufficiently short-lived spike may already be reverting. This is a property of the entire architecture class, not a bug specific to this design, and it is stated here rather than implied to be solved.

---

## 2. Motivation

- **Real-world relevance:** inventory mismatched to true demand costs money directly. Small forecast accuracy gains compound across thousands of SKUs.
- **Gap in current MLOps practice:** most pipelines treat retraining as binary (full retrain or nothing), wasting compute re-learning patterns that haven't changed.
- **Genuine (narrower) research gap:** EWC/replay-style continual learning has already been applied to regression/forecasting outside retail — notably in **building energy load forecasting** and **smart-grid load forecasting**, where the same non-stationary-regression-vs-discrete-task tension this project faces has already been documented and partially solved via *online/streaming* EWC formulations. The contribution here is **not** "continual learning for regression is unexplored" — it is applying and evaluating that established online-EWC + replay pattern in the **retail demand forecasting domain**, with a drift-detector-defined task boundary and a top-down SKU reconciliation step, which has not been done. State the novelty claim this narrowly in the report; a broader claim will not survive a literature-aware examiner.

---

## 3. Aim

To design, implement, and evaluate a drift-aware MLOps framework for retail demand forecasting that (1) separates genuine concept drift from seasonal variation, (2) triggers parameter-efficient continual retraining (online EWC + Replay Buffer) confined to the affected segment of the model, and (3) **characterizes when this added complexity is and isn't justified**, by comparing it against a static baseline, a full-retrain baseline, a naive-fine-tune baseline, and a lightweight non-neural baseline (LightGBM/Prophet).

Note the deliberate reframing from earlier drafts: the aim is not "prove this system beats everything," it's "measure the retention/compute/accuracy trade-off honestly, including the case where a simple retrained tree ensemble is competitive." Framing it this way up front means a strong sanity-baseline result is a finding, not a failure — see §13.

---

## 4. Objectives

### Objective 1 — Pipeline Architecture & Stream Simulation
Build an end-to-end MLOps pipeline (FastAPI + MLflow) with a stream simulator that replays historical demand records chronologically. Forecast serving is decoupled from retraining (see §7) so ingestion never blocks on model updates.

### Objective 2 — Seasonality-Aware Drift Detection Engine
1. Fit a seasonal-naive or simple decomposition reference model per Category×Warehouse series to capture expected weekly/holiday cycles.
2. Run **ADWIN on the residual (actual − seasonal-adjusted forecast)**, not on raw demand — this is the fix for the seasonality-confusion issue. A holiday spike that the reference model already expects will not, by construction, show up as a large residual.
3. Use a windowed K-S test on feature-distribution snapshots as a **secondary, heuristic** signal only, with its i.i.d. assumption explicitly documented as a limitation in the report. If false-positive rate proves too high in testing, swap in the Page-Hinkley test (designed for streaming, autocorrelation-tolerant change detection) — decide by end of Objective 2's evaluation, not at the end of the project.

### Objective 3 — Continual Learning Integration
1. Define a **task boundary explicitly** as: every confirmed drift trigger from Objective 2 opens a new "task" over the affected series' subsequent window. This removes the ambiguity the classification-literature version of EWC assumes away.
2. Implement online EWC: after each drift-triggered retrain, recompute the **diagonal** of the Fisher Information Matrix (empirical Fisher, first-order gradients only — not a Hessian) over the just-completed task, and accumulate/decay it across tasks per the standard online-EWC update rule.
3. Combine with an Experience Replay Buffer (define buffer size and sampling strategy — e.g., reservoir sampling — explicitly; do not leave this undefined).
4. Run a **lambda (EWC regularization strength) ablation** as part of Objective 3, not as an afterthought: sweep at least 3–4 values and show the retention/adaptation trade-off curve. This directly answers "does EWC actually adapt or does it just resist updating" — the core defensibility question for the whole project.

### Objective 4 — Performance & Efficiency Benchmarking
Baselines, **all four now core**, plus one architecture-isolation variant added in round 5:
- **Static Model** (never updated)
- **Full Retrain from Scratch**
- **Naive Retrain on New Data Only** — *promoted from stretch goal; this is the comparison that actually proves EWC+Replay adds value over plain fine-tuning*
- **Lightweight non-neural sanity baseline** (e.g., LightGBM or Prophet, retrained weekly) — included specifically to answer the "is this system worth its complexity" question a defense panel will ask; if a simple retrained LightGBM performs within noise of the full framework, that is itself a reportable finding, not a failure.
- **Per-series variant, no shared backbone** *(new)* — the same online-EWC+Replay retrainer but with fully independent lightweight models per Category×Warehouse series instead of a shared backbone. This isolates whether the shared backbone helps or causes negative transfer (§6.3), separately from whether EWC regularization itself helps (the lambda ablation). Without this, a lambda-to-zero result would be ambiguous between "EWC isn't needed" and "the shared architecture itself is the problem" — this baseline resolves that ambiguity.

Compare MAE, RMSE, MAPE, sMAPE, retention (see §8), retraining time, and FLOPs. K-S secondary detection remains the one stretch-goal item.

### Objective 5 — Monitoring & Visualization Dashboard
Streamlit dashboard, **scoped to periodic refresh** (e.g., poll every N seconds) rather than a fully live streaming UI, showing forecast vs. actual, drift alerts, EWC/model version history, and the currently-serving vs. currently-training model status.

---

## 5. Dataset

**Source:** Product Demand Forecasting Dataset (Kaggle) — `Product_Code`, `Warehouse`, `Product_Category`, `Date`, `Order_Demand`.

### 5.1 Known data quality issues
- `Order_Demand` contains parenthesised values (returns/negative demand) — parse and sign-correct.
- Missing/inconsistent `Product_Category` values.
- Per-`Product_Code` series are highly sparse.

### 5.2 Preprocessing plan
1. Clean and type-cast `Order_Demand`, `Date`.
2. Aggregate to daily/weekly granularity at **Product_Category × Warehouse** level for continuous, streamable series.
3. Chronologically sort and replay via the stream simulator.

### 5.3 Drift evaluation methodology — natural drift is now primary
- **Primary evaluation:** search the cleaned historical series for organic drift-like segments (structural break tests / visual + statistical screening) and evaluate the framework on those first.
- **Secondary, controlled ablation:** inject synthetic drift events (step-change, discontinuation/introduction, gradual ramp) into held-out windows specifically to stress-test detection delay and false-positive rate under known ground truth — something natural data can't give you. Cite standard ADWIN/DDM benchmarking literature for this practice. Report both, but lead with natural-drift results so the project isn't read as evaluated only on a problem it manufactured.

### 5.4 SKU-level reconciliation — directional only, not a solved problem
Aggregation to Category×Warehouse is necessary for density. A top-down reconciliation step (allocate the category-level forecast to SKUs by rolling historical share) can turn a category total into an SKU-level number — **but this must not be oversold**. Top-down reconciliation is mathematically blind to *within-category substitution*: if a new SKU cannibalizes an older one, the category total stays flat, the reconciliation happily preserves the old share split, and the framework reports business-as-usual while one SKU stocks out and the other accumulates dead stock. This is a structural limitation of top-down hierarchical forecasting, not an edge case, and it directly undercuts the "avoids stockouts" motivation if left unaddressed.

Two things follow:
1. **State the limitation plainly in the report.** Cannibalization-accurate SKU-level forecasting is an explicit **non-goal** of this project; reconciliation here is for directional capacity planning at the warehouse/category level, not SKU-precise ordering decisions.
2. **Add a cheap detector, not a cheap fix.** Track each SKU's rolling share-of-category as its own monitored series. A sustained, significant shift in share — even while the category total is flat — is flagged as a likely substitution event and surfaced on the dashboard as a distinct alert type from category-level drift. This does not forecast the substitution, it *flags* it for a human to act on, which is an honest scope for the remaining project time.

---

## 6. Technical Design Notes (new section — makes decisions explicit instead of leaving them implicit)

### 6.1 Why residual-based, not raw-value, drift detection — and its own dependency risk
Feeding raw `Order_Demand` into ADWIN cannot separate "expected holiday spike" from "genuine regime change." Feeding the error against a seasonality-aware reference forecast fixes that — but only if the reference model itself is handled carefully. A reference model that continuously adapts will shrink its own residuals as it learns, which can mask real drift; a reference model that never updates will itself go stale and generate residual growth that looks like drift but is really just the reference model failing.

**Mitigation, not a full solve:** decouple the reference model's update cadence from the drift-detection loop entirely. Refresh the seasonal decomposition on a slow, fixed schedule — e.g. quarterly — independent of and much slower than the drift-check cycle, and freeze it between refreshes. This removes the "continuously adapts and masks drift" failure mode. It does not remove the "goes stale between refreshes" risk — that risk is real, smaller, and bounded by the refresh interval, and should be named explicitly as a residual limitation in the report rather than implied away.

**Moving-holiday fix (round 4):** a fixed day-of-week/month decomposition is blind to holidays that move on the calendar year to year — Easter, Diwali, Ramadan, Black Friday. Add explicit **holiday-effect regressors** to the reference model — a lookup table of known holiday dates (and a window around each, since retail effects lead/lag the date itself), Prophet-style, rather than relying on calendar-position seasonality alone. In addition, treat known holiday windows as an explicit exception in the drift-trigger logic: a residual spike that falls inside a declared holiday window does not open a task boundary, even if it exceeds the ADWIN threshold, because it's expected variance the reference model is intentionally modeling for, not unexplained drift. This keeps holiday effects from violating the sustained/structural-drift scope stated in §1.

### 6.2 K-S test scope and limitation
Time-series data is autocorrelated, which technically violates K-S's i.i.d. assumption. Rather than dropping K-S entirely, its role is scoped down to comparing **binned feature-distribution snapshots between two windows** (a common practical drift-detection pattern, e.g., in `evidently`/`river`-style tooling) and explicitly labeled in the report as a heuristic, not a formally valid hypothesis test on this data. Page-Hinkley is the documented fallback if false-positive rate is unacceptable.

### 6.3 EWC cost, task-boundary definition, and the fixes review round 3 forced

- **Cost, corrected precisely:** EWC's diagonal Fisher approximation is first-order (no Hessian) — that part of the earlier correction stands. But computing the *empirical* Fisher correctly requires **per-sample gradients**, not a single batch-averaged gradient; a plain batched backward pass gives you the gradient of the mean loss, not the average of per-sample squared gradients, and using it as if it were the Fisher diagonal is a common but real simplification, not the literature-accurate version. Implement this with `torch.func.vmap(torch.func.grad(...))` (available in PyTorch ≥2.0) to get efficient per-sample gradients without manual loops or an external dependency like BackPACK. At this project's scale — a replay buffer of hundreds to low thousands of examples, recomputed only at drift-triggered task boundaries, not every step — this is tractable engineering, not a pipeline bottleneck. Budget explicit implementation time for it in Objective 3 rather than treating it as a one-line addition.
- **Task boundaries:** defined operationally as the intervals between confirmed drift triggers from Objective 2. This is what makes EWC applicable at all to a continuous stream — the drift detector *is* the task-boundary generator.
- **Task-boundary cooldown with severity override (extended round 5):** enforce a **minimum task duration** (a fixed cooldown, e.g. N days, tuned empirically) before a new task boundary can open, to prevent micro-task fragmentation. But a fixed cooldown with no exception creates a blindspot: a second, larger shock arriving mid-cooldown would otherwise be silently absorbed or dumped as one compounded update once the cooldown lifts. Add a **severity override**: if drift evidence accumulated during the cooldown exceeds a stricter secondary threshold, end the cooldown early and open a new task boundary immediately rather than queuing the compounded shock. This keeps the debounce behavior for ordinary re-triggers while not blinding the system to genuinely cascading drift.
- **Coupling risk, stated plainly:** the continual-learning component's quality is now explicitly dependent on drift-detector quality — a noisy detector (even with the cooldown) will still produce lower-quality task boundaries than a clean one. This dependency is real and is carried into §12 as a named limitation, not hidden.
- **Shared-backbone architecture (round 4, resolves the regularization conflict — refined in round 5):** EWC only makes sense if it protects parameters that matter *beyond* the series currently drifting. Fix: a **shared backbone** (temporal encoding common across all Category×Warehouse series) feeding **lightweight per-series heads**; EWC penalizes only the shared backbone, per-series heads adapt freely. Round 5 adds an important caveat: this design risks *negative transfer* if series are genuinely heterogeneous (a slow-moving seasonal category and a high-velocity non-seasonal one may not share useful structure), and a lambda-to-zero ablation result would be ambiguous between "EWC isn't needed" and "the shared architecture itself is the problem." The **per-series, no-shared-backbone baseline** (§4 Objective 4) is added specifically to disambiguate this — it isolates the architecture question from the regularization question, which the lambda sweep alone cannot do.
- **Magnitude-scaled lambda, normalized against a frozen baseline (round 6 fix, corrected round 7):** a single static lambda is a poor fit for heterogeneous drift severity — a product discontinuation needs near-total plasticity, a subtle delivery-schedule shift needs a delicate update. Round 5 proposed scaling lambda inversely to the triggering residual's magnitude; round 6 caught a bug in that formula: an **absolute** residual confounds drift severity with sales volume — a small relative dip in a high-volume series produces a large absolute residual (spuriously driving lambda toward zero, causing unwarranted forgetting), while a large relative shift in a low-volume series produces a small absolute residual (spuriously keeping lambda high and blocking adaptation exactly where it's needed). Fix: scale lambda against a **normalized residual** — a z-score against that series' own rolling residual standard deviation. Round 7 caught a second bug in that fix: if the normalizing std is computed on a *continuously rolling* window, it explodes during the drift event itself (errors spike → rolling std spikes → the z-score shrinks back down), flattening the signal exactly when it should be most sensitive. Corrected fix: the normalizer is **frozen to the pre-trigger baseline** — the rolling std computed over the window *before* the task boundary opened, not a window that includes the anomaly. This mirrors the same frozen-baseline pattern already used for the seasonal reference model in §6.1. A fully learned or per-parameter-group adaptive lambda scheme remains an explicit **stretch goal**, not core scope.

### 6.3.1 Dynamic series onboarding (round 6, closes a real gap)
A new Category×Warehouse series appearing mid-stream (product introduction) has no existing embedding index or output head in a fixed-shape PyTorch graph — without explicit handling this is a shape-mismatch or index-out-of-bounds crash, not a "drift" the existing pipeline can process. This is a distinct case from a drift-triggered retrain and needs its own onboarding path:
- Size the per-series embedding table with **reserved headroom** beyond currently-known categories (or use a hashed/feature-based embedding that doesn't require a fixed enumeration), so a new series maps to an available slot instead of crashing.
- Initialize a new series' head from a **cold-start default** — e.g. copied from the nearest-neighbor or category-average existing head — rather than random initialization, so early forecasts aren't nonsensical before enough of its own history accumulates.
- New parameters have no prior-task Fisher entry, so EWC simply does not constrain them until they've been through their own task history — state this explicitly rather than leaving it implicit, since it's easy to assume EWC "just handles" new parameters when in fact it has nothing to say about them yet.
- The product-discontinuation half of the synthetic drift pattern (§5.3) doesn't have this problem — a series going to zero/near-zero demand is an ordinary drift event on an existing series, not a dimensionality change. Only *introduction* needs the onboarding path above.

### 6.3.2 Variable-length batching and the Fisher diagonal (new — round 7)
Category×Warehouse series have variable-length histories and missing days. Passing multiple series through the shared backbone in one batch (both for ordinary training and for replay, §6.4) requires padding to a common tensor shape. If the forward/backward pass isn't masked, gradients flow through the padded (zero) positions too — and since EWC's diagonal Fisher is built from squared gradients, padding-derived gradients corrupt it, causing EWC to "protect" weights whose apparent importance came from padding artifacts, not real data. Fix: implement strict **attention masks or sequence packing** (e.g. `torch.nn.utils.rnn.pack_padded_sequence` for a recurrent backbone, or an explicit boolean mask multiplied into the loss before backprop for an attention/MLP-style backbone) so that both the training loss and the Fisher computation only ever see gradients from valid timesteps. This applies to every batched forward pass through the shared backbone, not just the Fisher computation specifically — get it right once in the shared dataloader/collate function rather than re-implementing masking separately in each place the backbone is called.

### 6.5 Simulated time vs. wall-clock compute time (the round 5 desync fix)
A stream simulator replaying history faster than real time and an asynchronous retrainer that takes real wall-clock minutes operate on two different clocks. If unaddressed, a candidate model can be promoted after the simulator has already advanced simulated-time well past the point the candidate was trained for. The fix is to **stop treating evaluation and the live demo as needing the same timing model** — they don't:

- **Objective 4 (benchmarking):** run entirely in **logical/event time**. Each historical record advances the simulated clock by its actual timestamp delta, independent of retrain wall-clock duration. A retrain triggered at simulated time *t* takes effect for all subsequent records at simulated time *after t*, treated as instantaneous within the simulated timeline — appropriate because this is offline replay measuring "how would this framework have performed," not live serving. The real wall-clock time retraining took is measured and reported separately as the efficiency metric (§8); it never warps the evaluation timeline itself.
- **Objective 5 (dashboard demo only):** real-time pacing matters here for the visualization. Throttle simulator playback speed so wall-clock retrain time stays comfortably smaller than the simulated-time gap between a drift trigger and the next forecast shown. State explicitly in the report that this throttling is a **demo pacing choice**, not a claim about production-scale timing — the desync risk only ever surfaces in the demo, never in the reported benchmark numbers.

### 6.4 Experience Replay scoping (fixes the replay/adaptation conflict)
Uniform reservoir sampling across the entire history means that during a confirmed structural drift on series X, the replay buffer can still feed the model stale, pre-drift examples *from series X itself* — directly fighting the adaptation the drift trigger just requested. Fix: once a task boundary opens for a series, exclude (or heavily downweight) that series' pre-drift history from replay sampling for the duration of the task. Replay continues to draw normally from **other, currently-stable series**, which is where replay's actual job is — preventing the retrain from damaging series that weren't part of the drift event, not preserving the drifted series' own obsolete pattern. This keeps replay's purpose consistent with how retention is defined in §8.

**Round 5 challenge and response:** a critique argued this scoping still "fabricates a joint distribution" by mixing new data from series A with old data from series B/C in the same training batch. This objection assumes an architecture that models cross-series interaction at a shared timestamp (e.g. attention across series, or a joint context vector). The shared-backbone/per-series-head design in §6.3 does not do this — each series' loss is computed independently through its own head, so a batch mixing series and timepoints is standard multi-series SGD, not joint-distribution modeling. The objection would become valid if a future extension adds explicit cross-series interaction modeling; it is noted as a constraint on such extensions in §12, not treated as a flaw in the current design.

**Round 6 fix — "stable" isn't the same as "current":** the original scoping above only excluded the *actively drifting* series' pre-drift history. It didn't restrict what counts as eligible replay data from the rest of the pool. A series that had its own drift event three months ago, hasn't retriggered since, and is therefore "currently stable" by the detector's definition can still contribute its own long-superseded pre-drift-of-that-earlier-event data to someone else's replay batch. Fix: apply the same task-boundary-aware logic to **every** series, not just the one actively drifting — each series' replay-eligible pool is restricted to data **after that series' own most recent task boundary** (or exponentially decayed by recency within that window), so replay always draws from each contributing series' current regime, not its full raw history.

---

## 7. System Architecture (revised — asynchronous retraining, explicit hot-swap mechanism, validation fallback)

```
[ STREAMING DATA SOURCE ] → chronological replay
            │
            ▼
   [ FastAPI Ingestion Gateway ]
            │
   ┌────────┴─────────┐
   ▼                   ▼
[ Live Forecast     [ Drift Detection Engine ]
  Engine ]           1. Seasonal-adjust residual
(reads model via     2. Holiday-window exception check
 an in-process        3. ADWIN on residual (primary)
 model-manager        4. Windowed K-S (secondary, stretch)
 reference, never            │ Drift Score
 blocks)                     ▼
   │               ┌─────────────────────┐
   │ Predictions    │ Drift Confirmed?     │
   ▼                └─────────┬────────────┘
[ Forecast Output/       │           │
  Logs ]                NO          YES
                          │           │
                   (Continue     [ Retrain Lock ]
                    Stream)      Is a retrain already active?
                                     │           │
                                    NO           YES
                                     │           │
                            Async Trigger    Queue this trigger;
                            — forecast       coalesce with any
                            engine KEEPS     other queued triggers
                            serving current  into one batched
                            model reference  multi-series job
                                     │           │
                                     │  (dequeued once active
                                     │   retrain finishes, run
                                     │   against whichever model
                                     │   is current at that time)
                                     ▼
                    [ Parameter-Efficient Retrainer ]
                    (holds the Retrain Lock for its duration)
                    • Task boundary(ies) opened at drift point(s)
                      (subject to cooldown + severity override, §6.3)
                    • Online EWC — shared backbone only, masked
                      batching (§6.3, §6.3.2)
                    • Experience Replay — scoped per-series to each
                      contributing series' own current regime (§6.4)
                    • Produces a CANDIDATE model
                                     │
                                     ▼
                    [ Validation Gate ]
                    Primary: candidate must beat current model
                    on non-drifted cross-sectional retention set
                    Fallback (if non-drifted pool too small —
                    correlated/macro drift, §12): candidate
                    validated against SEQUENTIAL POST-TRIGGER
                    data accumulated since the drift event (not
                    pre-drift history — see note below), accepting
                    a short delay to gather enough of it
                    → fallback events are logged, not silent
                                     │
                          ┌──────────┴──────────┐
                          ▼ pass                 ▼ fail
              [ MLflow registry tagged;   [ Discard candidate,
                background poll picks       log failure, keep
                up new alias; model-        serving current
                manager loads off-path,     model; release
                does ATOMIC reference       Retrain Lock ]
                swap under a lock — new
                requests get new model,
                in-flight requests keep
                their existing reference;
                release Retrain Lock ]
                                     │
   ┌─────────────────────────────────┴───────────────────────────┐
   ▼                                                              ▼
┌───────────────────────────────────────────────────────────────────┐
│           STREAMLIT MONITORING DASHBOARD (periodic refresh)        │
│ Demand stream │ Forecast vs actual │ Drift alerts │ Model versions │
│ Fallback-validation events │ Holiday-exception events │ Queue depth│
└───────────────────────────────────────────────────────────────────┘
```

**Note on the hot-swap mechanism:** MLflow is the artifact/version registry, not a serving orchestrator — it does not push models anywhere. The actual swap is done by a small in-process model manager inside the FastAPI app: a background task polls the registry's tagged alias on an interval, loads a new candidate off the request-handling path, then performs an atomic pointer/reference reassignment under a lock. In-flight requests keep their already-held reference to the old model object; new requests after the swap get the new one. This is a lightweight, CPU-scale pattern appropriate for this project — production-grade zero-downtime serving infrastructure (KServe, Seldon) is explicitly out of scope and should be named as such in the report, not implied to be covered.

**Memory footprint check:** loading a candidate off-path briefly holds both the old and new model in memory at once. For the lightweight MLP/small-recurrent architecture this spec calls for (a shared backbone plus small per-series heads at Category×Warehouse granularity, not a large transformer), that transient footprint is realistically tens of megabytes — not a meaningful risk on typical 8GB+ development hardware. Confirm this with an actual measured model size early in Objective 3 rather than assuming it; if the base architecture later grows substantially, revisit with a sequential swap (release old reference before fully loading the new one, briefly serving from a cached last forecast during the gap) instead of the simultaneous load-then-swap pattern.

**Validation fallback direction, corrected (round 7):** the fallback introduced in round 4 originally validated a candidate against the *pre-drift* window of the same series when the cross-sectional non-drifted pool was too small. That's backwards — a candidate that successfully adapted to a new post-drift regime will, correctly, perform worse against the old regime's data, so this fallback was structured to reject exactly the models it should accept. Corrected: the fallback validates against **sequential data accumulated after the drift trigger** (the emerging post-drift ground truth), which requires waiting a short period after the trigger to accumulate a few days of it before the gate can run. This delay is a real, bounded cost — worth noting explicitly in the report as the price of a fallback path, not something to engineer away further.

**Concurrency policy (new, round 7):** a single global **retrain lock** ensures only one retrain job is active at a time. If a new drift trigger arrives while a retrain is already in progress, it is not discarded and does not train against stale weights — it's added to a queue. When the active job finishes and the lock releases, all queued triggers are coalesced into a single batched multi-series retrain job, run against whichever model is current at that moment (the just-promoted or just-rejected result of the prior job). This avoids both failure modes raised in review: a permanently forked model state (triggers never train against abandoned weights) and an unbounded backlog under a genuine cascade (triggers are batched together rather than processed one at a time). Queue depth is surfaced on the dashboard so a persistently growing queue — evidence the detector is firing faster than the pipeline can process — is visible rather than silently absorbed.

---

## 8. Evaluation Metrics (retention definition corrected; sMAPE replaced round 7)

| Category | Metrics |
|---|---|
| Forecast accuracy | MAE, RMSE, **WAPE** (Weighted Absolute Percentage Error), **MASE** (Mean Absolute Scaled Error) — **sMAPE dropped** (see note below) |
| Forgetting (retention) | Accuracy on a held-out set of **series that did NOT drift**, measured before vs. after a retrain triggered by a *different* series' drift. High retention = the update stayed local. (Not: retaining accuracy on the obsolete pre-drift pattern of the series that actually drifted — that would be the wrong target, per review feedback.) |
| Efficiency | Retraining time (s), FLOPs vs. full retrain — measured, not assumed |
| Drift detection quality | Detection delay, false positive rate (against both natural-drift screening and injected ground truth) |

**sMAPE replacement, explained:** sMAPE is known to behave erratically and asymmetrically near zero or near-zero actuals — exactly the condition this dataset's sparse, aggregated series still produce even after Category×Warehouse aggregation (§5.1–5.2). Since overstock and stockout have genuinely different financial penalties in this domain, an unstable, asymmetric metric is a poor fit. WAPE is stable at low volumes and interpretable as a percentage of total demand. MASE scales error against a naive-forecast baseline, and conveniently, the **seasonal-naive reference model already built for drift detection (§6.1) can be reused directly as MASE's naive-forecast denominator** — no separate model needed for it.

---

## 9. Technology Stack

| Layer | Tool | Notes |
|---|---|---|
| Ingestion API | FastAPI | |
| Model framework | PyTorch | base architecture to be fixed at start of Objective 3 (see §11 timeline) — do not leave undefined past week 4 |
| Drift detection | `river` (ADWIN, Page-Hinkley fallback), `scipy.stats` (K-S, secondary) | |
| Experiment tracking / registry | MLflow | logging + versioning only, no custom UI work |
| Dashboard | Streamlit | periodic refresh, not live-streaming |
| Data processing | pandas, numpy | |
| Sanity baseline | LightGBM or Prophet | new — Objective 4 |

---

## 10. Suggested Team Role Division (4 members)

| Role | Responsibilities |
|---|---|
| Data & Pipeline Engineer | Cleaning/aggregation, SKU reconciliation (§5.4), stream simulator, FastAPI gateway |
| Drift Detection Engineer | Seasonal-adjustment reference model, ADWIN, K-S/Page-Hinkley, synthetic + natural drift evaluation |
| ML/Continual Learning Engineer | Base forecasting model, online EWC + Replay, lambda ablation, MLflow integration |
| Evaluation & Dashboard Engineer | All four baselines (naive-retrain now core), benchmarking harness, Streamlit dashboard |

---

## 11. Suggested Timeline (2-semester project, buffer weeks added)

| Phase | Weeks | Deliverable |
|---|---|---|
| 1. Setup & literature review | 1–3 | Lit survey narrowed to retail-domain novelty claim (§2); dataset cleaned |
| 2. Core pipeline + fix base model choice | 4–7 | FastAPI + stream simulator working; **forecasting architecture finalized by end of week 4, including the shared-backbone / per-series-head split (§6.3) — this decision gates Objective 3 and cannot slip** |
| 3. Baseline models (3 of 4 core) | 8–10 | Static, Full Retrain, Naive Retrain implemented |
| 4. Drift detection engine | 11–13 | Seasonal-adjusted ADWIN validated; K-S/Page-Hinkley decision made |
| 5. Continual learning engine | 14–17 | Online EWC + Replay integrated (per-sample Fisher via `torch.func`), task-boundary cooldown wired to drift trigger, async retrain + validation gate working |
| 6. Buffer / integration hardening | 18 | *(new)* fix pipeline integration issues before benchmarking starts |
| 7. Benchmarking incl. lambda ablation | 19–20 | Full comparative evaluation, 4th baseline (LightGBM/Prophet) included |
| 8. Dashboard | 21–22 | Streamlit dashboard live |
| 9. Report & paper writeup | 23–24 | Final report, paper draft, changelog (§0) included as methodology defense material |

---

## 12. Risks & Limitations (expanded — round 7 additions marked *new*)

1. **Synthetic drift dependency** — mitigated by promoting natural-drift analysis to primary evaluation (§5.3).
2. **Sparse per-SKU data** forces aggregation — mitigated, not eliminated, by top-down reconciliation (§5.4); still document that detected "drift" is population-level, not individual-SKU-level.
3. **Cannibalization blindness** — top-down reconciliation cannot detect within-category SKU substitution by construction; the share-volatility monitor (§5.4) flags likely cases but does not forecast them. Hard non-goal, not a soft caveat.
4. **Task-boundary ambiguity in EWC** — resolved by defining boundaries operationally via the drift detector (§6.3) plus a cooldown period, but this makes the continual-learning component's quality *dependent on* drift-detector quality.
5. **Reference-model dependency** — decoupled from the detection loop (§6.1) but still carries a bounded staleness risk between refresh cycles; monitor and report rather than assume away.
6. **Empirical Fisher engineering cost** — per-sample gradients via `torch.func` are tractable at this scale but real extra implementation work; budget time explicitly (§6.3).
7. **Structural scope limit on drift speed** — any detect-then-retrain architecture lags fast/transient drift by construction. Framework explicitly scoped to sustained/structural drift (§1); transient spikes out of scope.
8. **K-S i.i.d. violation** — scoped to heuristic secondary use (§6.2); not presented as a rigorous statistical test.
9. **Scope risk** — buffer week (§11) and reduced dashboard/MLflow scope are the compensating cuts; sanity baseline (Objective 4) stays in plan even if simplified, must not be cut entirely.
10. **Replay/adaptation tension** — mitigated, not eliminated, by scoping replay away from a series' own pre-drift history during its active task (§6.4); the exact downweighting schedule is an open tuning question for Objective 3, not resolved on paper.
11. **Correlated/macro drift can degrade the validation gate** — the temporal-holdout fallback (§7) handles this, but a truly macro-wide shift may leave even the same-series temporal holdout unrepresentative. Report the fallback-trigger frequency; a high rate is evidence the non-stationarity is more global than the per-series framing assumes.
12. **Holiday-effect table is only as good as its coverage** — the moving-holiday fix (§6.1) depends on the team maintaining an accurate regional holiday calendar; an unlisted regional/local event will still misfire.
13. **Hot-swap is lightweight, not production-grade** — the atomic in-process reference swap (§7) suits this project's scale and demo purposes, not a real production deployment at higher volume or with GPU-resident models.
14. **EWC's coherence depends on the shared-backbone assumption holding** — if series don't genuinely share exploitable structure, the backbone carries little transferable signal. The per-series baseline (§4 Objective 4, new in round 5) makes this directly measurable rather than inferred.
15. **Negative transfer is a real risk of the shared backbone, not just a hypothetical** *(new)* — heterogeneous series (a slow seasonal category vs. a high-velocity non-seasonal one) may not share useful structure at all; forcing them through one backbone can degrade accuracy for both rather than merely fail to help. The per-series baseline is the direct test; if it beats the shared-backbone variant, that's the headline finding to report honestly, not a result to bury.
16. **Cross-series interaction modeling, if added later, would reopen the replay-scoping objection** *(new)* — the current per-series-head architecture makes mixed-series replay batches unproblematic (§6.4), but this only holds because series are modeled independently through separate heads. Any future extension that models cross-series interaction (attention across series, shared context vectors) would need to revisit replay scoping from scratch.
17. **Magnitude-scaled lambda is a heuristic, not a validated method** *(new)* — scaling lambda inversely to trigger residual magnitude (§6.3) is a reasonable, cheap first pass, not a literature-validated technique for this domain; treat its effectiveness as an open empirical question in Objective 3, and be ready to fall back to a single static lambda per the original ablation if the heuristic proves unstable.
18. **Cooldown severity override adds a second threshold to tune** — the override in §6.3 requires setting a second, stricter threshold on top of the primary drift threshold and the cooldown duration itself; this is one more hyperparameter surface for Objective 4's evaluation to characterize, not a free fix.
19. **New-series onboarding is a separate code path from drift-triggered retraining** *(new)* — §6.3.1's reserved-embedding/cold-start handling for product introductions must not be conflated with the drift-retrain pipeline; conflating them is the likely source of the shape-mismatch failure mode this round's review identified. Test onboarding and drift-retraining as separate cases in Objective 3, not as one code path with two entry points bolted together.
20. **Normalized-residual lambda scaling still needs a stable normalizer** *(new)* — using a series' rolling mean/std to normalize the residual (§6.3) requires that rolling statistic itself to be reasonably stable; a series with very little history (including a newly onboarded one, §6.3.1) won't have a trustworthy rolling std yet, so the lambda heuristic needs an explicit minimum-history fallback (e.g. default to the static lambda from the original ablation until enough history accumulates).
21. **Per-series replay eligibility windows add bookkeeping overhead** *(new)* — tracking each contributing series' own most recent task boundary for replay eligibility (§6.4) is more state to maintain than a single global reservoir buffer; budget this as real implementation surface in Objective 3, not a one-line change.
22. **Memory footprint assumption should be verified, not assumed** — §7's hot-swap memory note assumes a lightweight model architecture keeps the transient 2x footprint negligible; confirm this with an actual measurement early rather than discovering otherwise during Objective 4 benchmarking on shared/limited hardware.
23. **Fallback-validation delay is a real cost** *(new)* — the corrected fallback (§7) needs a short accumulation window of post-trigger ground truth before it can validate a candidate; during that window the system is running an as-yet-unvalidated adaptation with no gate feedback yet. Bound this window explicitly (e.g. a fixed number of days) and report how often the fallback path was exercised, since a validation gate that's frequently "pending" is a real operational gap worth discussing honestly.
24. **Coalesced multi-series retrain jobs are a new, untested code path** *(new)* — the retrain lock + trigger queue (§7) means the retrainer must handle a batch of task boundaries opened across multiple series simultaneously, not just one at a time as originally scoped. This is more implementation surface than a single-series retrain loop; budget for it explicitly in Objective 3 rather than treating queue coalescing as a minor addition to the single-trigger case.
25. **Masking/packing must be applied consistently everywhere the backbone is called** *(new)* — §6.3.2's masking requirement applies to ordinary training batches, replay batches, and Fisher computation alike; missing it in even one of the three silently reintroduces the padding-corruption bug for that path while appearing fixed everywhere else. Worth a shared, tested collate function rather than three separate implementations.
26. **WAPE and MASE need their own sanity checks against zero-history series** *(new)* — MASE's naive-forecast denominator (§8) can be undefined or unstable for a newly onboarded series (§6.3.1) that hasn't accumulated enough history for a meaningful seasonal-naive baseline yet; define an explicit minimum-history threshold below which a series is excluded from MASE reporting rather than producing a degenerate score.

---

## 13. Paper Angle (narrowed)

**"Cost-Efficient Continual Learning for Drift-Aware Retail Demand Forecasting: A Hybrid Online-EWC-Replay Approach"**

Contribution, stated narrowly and defensibly:
(a) applying online EWC + Replay — an approach already validated for regression in building/grid load forecasting — to the **retail demand forecasting** domain, where it has not been evaluated;
(b) an explicit operational definition of EWC task boundaries via a seasonality-aware drift detector with hysteresis, rather than assuming discrete tasks exist; and
(c) an empirical characterization of when this complexity is and isn't justified, via a direct, pre-registered-in-the-report comparison against a lightweight retrained baseline (LightGBM/Prophet).

Do not claim continual learning for regression itself is novel — cite the load-forecasting CL literature and position this as a domain transfer with a specific detector-defined task-boundary mechanism. And do not frame (c) as needing the neural/EWC system to "win" — a result showing the sanity baseline is competitive at a fraction of the complexity is a legitimate, citable finding about the domain, not a null result. Decide and state this framing in the report's introduction, not after the results are in, so it reads as intended methodology rather than a post-hoc excuse.
