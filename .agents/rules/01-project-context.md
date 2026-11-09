---
trigger: always_on
description: Core project context and vocabulary. Always loaded.
---

# Project context and vocabulary

Source of truth: `docs/project_specification_v7.md`. If code and spec disagree, stop and ask.
Known spec inconsistencies are tracked in `docs/SPEC_ISSUES.md` — follow the resolution listed there.

## Vocabulary (use these terms exactly)
- **Series**: one Product_Category x Warehouse daily demand series. NOT a SKU.
- **Reference model**: seasonal-naive/decomposition model WITH holiday regressors, used to produce the
  residual that ADWIN watches. It is FROZEN between scheduled refreshes (default quarterly).
- **Residual**: actual minus reference forecast. Drift detection runs on residuals, never raw demand.
- **Task boundary**: a confirmed drift trigger on a series. It opens a "task" for online EWC.
- **Cooldown**: minimum days between task boundaries on the same series; has a severity override.
- **Shared backbone**: temporal encoder common to all series. EWC penalizes ONLY this.
- **Per-series head**: small output head/embedding per series. Adapts freely, never EWC-penalized.
- **Candidate model**: output of a retrain, not serving until it passes the validation gate.
- **Retention set**: held-out series that did NOT drift. Retention = accuracy before vs after a retrain
  triggered by a different series.
- **Logical time**: the simulated clock in benchmarking (retrain is instantaneous in the timeline).

## Scope boundaries (do not silently expand)
- Targets sustained/structural drift (days-to-weeks). Transient spikes are out of scope.
- SKU-level reconciliation is directional only; cannibalization-accurate SKU forecasting is a non-goal.
  The share-of-category monitor only FLAGS, it does not forecast.
- Hot-swap is an in-process model manager, not KServe/Seldon. Not production-grade; say so.
- Learned/adaptive lambda and K-S detection are stretch goals. Do not start them before core is done.

## Metrics (fixed)
MAE, RMSE, WAPE, MASE (denominator = seasonal-naive reference). sMAPE is dropped. Plain MAPE is also
avoided (same near-zero problem) unless the spec owner explicitly re-adds it. Report retention,
retraining wall-clock time, FLOPs, detection delay, false-positive rate.
