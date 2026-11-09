---
description: Implement an approved slice test-first, verify it, and commit on a milestone branch.
---

# /implement-slice

Precondition: the user approved a plan produced by /plan-slice. If not, stop and run /plan-slice.

1. Confirm you are on a milestone branch (not `main`). If not, create `mN/<short-name>`.
2. Create a checkpoint commit if the working tree is dirty (ask first if the changes are not yours).
3. Write the tests from the plan first. Run them and confirm they fail for the right reason.
4. Implement the minimum code to pass. Touch only files listed in the plan.
5. Run, in order, and paste the real summary output of each:
   - `uv run ruff check . && uv run ruff format --check .`
   - `uv run pyright`
   - `uv run pytest -q`
6. If anything fails, fix the code (not the test) unless the test is demonstrably wrong; explain why.
7. Add a `docs/DECISIONS.md` entry for any non-obvious choice.
8. Commit with a conventional message. Do not push or merge without being asked.
9. Run /session-handoff if the user is done for the day.
