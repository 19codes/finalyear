---
description: Plan the next small slice of work for the current milestone before any code is written.
---

# /plan-slice

1. Read `docs/PROJECT_STATE.md` and the current milestone in `docs/BUILD_PLAN.md`.
2. Read the spec sections referenced by that milestone and `docs/SPEC_ISSUES.md`.
3. Propose ONE slice that can be finished and reviewed in under ~2 hours of work. Output:
   - Goal (one sentence) and the spec section(s) it implements
   - Files to create or edit (exact paths)
   - Tests to add (names + what each asserts)
   - Config keys needed in `configs/project.yaml`
   - Risks / open questions (anything that needs a human decision)
   - "Done when" checklist
4. Do NOT write code. Do NOT edit files. Wait for the user to approve or adjust the plan.
5. If the plan needs a new dependency or touches the model architecture, flag it explicitly.
