---
trigger: always_on
description: Non-negotiable ML/statistical invariants from the v7 spec. Always loaded.
---

# ML and statistical invariants

Violating any of these silently invalidates results. If a change would break one, stop and ask.

## Data and time
1. **No future leakage.** Features, scalers, reference-model fits, seasonal decompositions, replay
   buffers, holiday lookups and validation sets only use data at or before the current logical time.
2. **Chronological everything.** No random train/test splits. No k-fold across time.
3. **Benchmarking runs in logical time** (spec 6.5). A retrain triggered at logical time t takes effect
   for records after t instantly. Wall-clock retrain time is MEASURED and reported, never allowed to
   change the evaluation timeline. Real-time pacing exists only in the dashboard demo.
4. Clean `Order_Demand` (parenthesised values = negative demand), fix categories, aggregate to
   Category x Warehouse daily series; record how many series survive filtering and why.

## Drift detection
5. ADWIN/Page-Hinkley run on **residuals** vs the reference model, not on raw demand.
6. The reference model is **frozen** between scheduled refreshes. It must never update inside the
   detection loop. Refresh cadence is a config value.
7. The reference model includes **holiday regressors** (calendar lookup + window). A residual spike
   inside a declared holiday window does NOT open a task boundary. Log every such suppressed event.
8. **Cooldown** between task boundaries on a series, with a **severity override** (stricter secondary
   threshold ends the cooldown early). Both are config values.
9. K-S is secondary/heuristic and labeled as such. Page-Hinkley is the fallback if K-S false-positive
   rate is too high; decide at the end of the drift milestone.

## Model, EWC, replay
10. **Shared backbone + per-series heads.** EWC penalizes the backbone only.
11. **Fisher diagonal uses per-sample gradients** (`torch.func.vmap` + `grad` + `functional_call`),
    squared and averaged — NOT the square of a batch-mean gradient.
12. **Masking everywhere.** Padded timesteps must never contribute to the loss, the gradient, or the
    Fisher. Use one shared collate/mask path for training, replay and Fisher. Test it.
13. **Online EWC**: accumulate Fisher across tasks with a decay (gamma); anchor = parameters at the end
    of the previous task.
14. **Lambda**: sweep a grid (ablation) first. The magnitude-scaled lambda heuristic normalizes by a
    z-score using the **frozen pre-trigger** residual std, with a minimum-history fallback to the static
    lambda. It is a heuristic, not a validated method.
15. **Replay scoping**: each series' replay-eligible data is only data AFTER that series' most recent
    task boundary (or exponentially decayed within it). The actively drifting series' pre-drift history
    is excluded for the duration of its task. Replay mainly protects the non-drifted series.
16. **New-series onboarding is a separate code path**: reserved embedding capacity + cold-start head
    from nearest-neighbour/category-average. New params have no Fisher entry yet; say so in code comments.

## Serving and validation
17. Serving never blocks on retraining. A global retrain lock serializes jobs; triggers arriving during
    a retrain are queued and coalesced, then run against whichever model is current at dequeue time.
18. Hot-swap = load candidate off the request path, atomic reference swap under a lock; in-flight
    requests keep the old reference.
19. Validation gate: primary = candidate beats current on the non-drifted retention set. Fallback when
    that pool is too small = validate on SEQUENTIAL POST-trigger data (never pre-drift data). Log every
    fallback event.

## Evaluation integrity
20. Baselines are all core: static, full retrain, naive retrain (new data only), LightGBM (global model,
    retrained every 20 business days, D-021 and D-024), and per-series no-shared-backbone variant. None
    may be dropped to improve the story.
21. Natural drift is the PRIMARY evaluation; synthetic drift injection is a secondary ablation.
22. MASE and WAPE must handle short-history/zero series with an explicit minimum-history exclusion.
23. Never report a number that was not produced by a logged run. Never cherry-pick seeds.
