---
trigger: always_on
description: How the agent should work in this repo: plan, slice, verify, hand off.
---

# Agent working protocol

1. **Start every session** by reading `docs/PROJECT_STATE.md` and the current milestone in
   `docs/BUILD_PLAN.md`. State which milestone you are working on.
2. **Plan first.** For anything beyond a one-file fix, write a short plan (files to touch, tests to add,
   risks) and wait for approval. Keep slices small enough to review in one sitting.
3. **Smallest thing that works.** Build the walking skeleton before polish. Do not add features,
   abstractions, config options or "future-proofing" that the current milestone does not need.
4. **Spec fidelity.** Cite the spec section you are implementing (e.g. "spec 6.3.2") in the plan and in
   docstrings. If the spec is ambiguous or inconsistent, check `docs/SPEC_ISSUES.md`, else ask.
5. **Verify before claiming done.** Run ruff, pyright and pytest. Paste the real summary lines. Never say
   "should work".
6. **Explain choices briefly** — this is a student project that must be defended to examiners. When you
   make a non-obvious design choice, add a 2-3 line entry to `docs/DECISIONS.md` (context, choice,
   alternatives rejected).
7. **Stay in lane.** Work only on the files the plan lists. If you notice an unrelated problem, add it to
   the "Open issues" list in `docs/PROJECT_STATE.md` instead of fixing it.
8. **End every session** with the /session-handoff workflow so the next session (or teammate) starts
   from a known state.
9. Prefer reading docs through the Context7 MCP (current PyTorch/river/MLflow/FastAPI APIs) over
   recalling APIs from memory; library APIs change.
10. Do not use more than the MCP tools the task needs.
