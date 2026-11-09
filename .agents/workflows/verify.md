---
description: Run the full local quality gate (lint, types, tests, env check) and report honestly.
---

# /verify

1. `uv run python scripts/verify_env.py` — report any missing tool.
2. `uv run ruff check .` and `uv run ruff format --check .`
3. `uv run pyright`
4. `uv run pytest -q`
5. Report a compact table: step, pass/fail, one-line reason for failures.
6. Do not fix anything unless the user asks; this workflow only reports.
7. If any invariant test from `.agents/rules/05-testing.md` that should already exist for the current
   milestone is missing, list it under "Missing required tests".
