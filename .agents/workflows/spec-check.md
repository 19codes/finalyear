---
description: Audit recent code against the v7 spec invariants and report violations (read-only).
---

# /spec-check

Read-only audit. Do not edit files.

1. List files changed since the last merge to `main` (`git diff --name-only main...HEAD`).
2. For each changed file under `src/driftcl/`, check it against `.agents/rules/03-ml-invariants.md`.
   Pay special attention to: future leakage, drift detection on raw demand, un-frozen reference model,
   missing holiday exception, Fisher from batch-mean gradients, unmasked padding, replay including
   pre-boundary data, benchmarking code that depends on wall-clock time, a dropped baseline.
3. Output a table: invariant number, file:line, verdict (OK / VIOLATION / UNSURE), one-line evidence.
4. List anything in the code that has no corresponding spec section (possible scope creep).
5. End with a recommended next action. Do not make the fix.
