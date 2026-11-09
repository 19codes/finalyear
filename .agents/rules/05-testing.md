---
trigger: glob
globs: "{src,tests}/**/*.py"
description: Testing expectations when touching source or test files.
---

# Testing rules

- Every new function in `src/driftcl/` ships with a pytest test in `tests/` mirroring the path.
- Statistical code gets property-style tests on tiny synthetic data with known answers
  (e.g. a step change at index 100 must be detected within N points; a pure seasonal series must not
  trigger; a holiday spike inside a declared window must be suppressed).
- Required regression tests (create them in the milestone where the feature lands, then never delete):
  - per-sample Fisher equals a manual per-sample loop on a tiny model
  - Fisher is invariant to the VALUES in padded positions (masking test)
  - reference model output does not change between scheduled refreshes
  - replay sampler never returns a series' pre-boundary rows
  - stream simulator never exposes a record with a timestamp after the current logical time
  - validation fallback uses post-trigger data only
  - hot-swap: in-flight request keeps old model object, new request gets new one
  - retrain queue coalesces N triggers into one job against the current model
- Tests must be fast (<10 s each), seeded, and not need network, GPU, Kaggle or a running MLflow server
  (use a temp SQLite URI).
- When a test fails, fix the code or explain why the test is wrong; do not loosen tolerances silently.
