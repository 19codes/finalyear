---
trigger: always_on
description: Git discipline, destructive-command limits and secret handling. Always loaded.
---

# Safety, git and secrets

This project was derailed once before by uncontrolled agent edits. These rules exist to prevent that.

## Git
- Never work directly on `main`. One branch per milestone/slice: `m3/drift-adwin-residuals`.
- Commit early and often on the branch. Before any multi-file refactor, create a checkpoint commit or tag.
- Never `git push --force`, `git reset --hard`, `git clean -fd`, `git rebase` of shared branches, or
  `git checkout .`/`git restore .` without explicit approval in the current chat turn.
- Merge to `main` only when tests, ruff and pyright pass.

## Destructive operations — always ask first
Deleting or moving files outside `scratch/`; `rm -rf`; overwriting data in `data/`; dropping the MLflow DB;
editing `docs/project_specification_v7.md`; changing CI/pre-commit config; installing global packages;
touching anything outside the workspace folder.

## Environment
- Use the project virtualenv via `uv run ...`. Never `pip install` into the system Python.
- Do not upgrade pinned dependencies as a side effect of another task.

## Secrets
- Never print, log, echo, or commit tokens, API keys, Kaggle credentials or `.env` contents.
- Never write secrets into `mcp_config.json` inside the repo. MCP config is global to the user's
  machine; the repo contains only `mcp/mcp_config.template.json` with placeholders.
- If a secret appears in a diff, stop and tell the user.

## Data
- Raw data lives in `data/raw/` and is read-only after download. Derived data goes to `data/processed/`
  and must be regenerable by a script. Neither is committed.
- Do not send dataset contents to external services.

## Honesty
- If a command was not run, say it was not run. If a test fails, report the failure; do not weaken the
  test to make it pass. If you are unsure whether the spec allows something, ask.
