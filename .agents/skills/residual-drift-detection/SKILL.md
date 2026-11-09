---
name: residual-drift-detection
description: Use when implementing or reviewing the frozen seasonal reference model, holiday regressors, ADWIN or Page-Hinkley on residuals, cooldown with severity override, or drift-detection evaluation (delay and false positives).
---

# Seasonality-aware residual drift detection

Spec refs: 4 Objective 2, 5.3, 6.1, 6.2, 6.3 (cooldown). Rules: `03-ml-invariants.md` items 5-9.

## When to use this skill
Writing or reviewing anything in `src/driftcl/drift/`, the synthetic drift injector, or the natural-drift
screening notebook/script.

## Pipeline per series, per logical day
1. `ref_forecast = reference_model.predict(day)` — reference is FROZEN between scheduled refreshes.
2. `residual = actual - ref_forecast`
3. Normalise for detection if needed (e.g. divide by frozen baseline residual std) so series are
   comparable.
4. If `day` is inside a declared holiday window: log `holiday_suppressed` and do NOT open a boundary.
5. Feed the residual to the detector (`river.drift.ADWIN`; Page-Hinkley as the fallback).
6. If the detector fires:
   - if within cooldown AND drift evidence < severity-override threshold: ignore (log it)
   - else open a task boundary, record the frozen pre-trigger residual std, start cooldown.

## Reference model requirements
- Day-of-week + yearly seasonality + holiday regressors with a lead/lag window around each holiday.
- Refreshed only on the configured schedule (default quarterly), using data up to that date only.
- Doubles as the MASE denominator (seasonal naive) — keep the two consistent.

## Evaluation
- PRIMARY: natural drift segments found by structural-break screening (e.g. `ruptures`, visual check).
- SECONDARY: injected step / ramp / discontinuation / introduction with known ground truth.
- Report detection delay (days) and false-positive rate against both. Report holiday suppressions.
- Decide K-S vs Page-Hinkley by the end of the drift milestone, using the measured false-positive rate.

## Checklist before declaring done
- [ ] Test: pure seasonal series produces no trigger
- [ ] Test: step change at known index is detected within a bounded delay
- [ ] Test: spike inside a holiday window is suppressed and logged
- [ ] Test: reference output is byte-identical between scheduled refreshes
- [ ] Test: cooldown blocks a minor re-trigger but the severity override lets a large shock through
- [ ] Config holds every threshold; nothing hard-coded
