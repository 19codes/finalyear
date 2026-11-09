# PROJECT_STATE — the single source of truth for "where are we"

Updated by the /session-handoff workflow at the end of every session. Read this first every session.

## Current milestone
M0 — Repo, env, tooling (not started)

## Completed
- (nothing yet)

## In progress / resume point
- (nothing yet)

## Failing or skipped tests
- (none)

## Experiments
| Date | MLflow run id | Config | Seeds | One-line takeaway |
|---|---|---|---|---|

## Open issues / questions for the team
- Supervisor: confirm novelty framing and that "baseline wins" is an acceptable reported outcome
- Decide daily vs weekly granularity (see DECISIONS.md D-003)

## Next 3 actions
1. Finish SETUP_GUIDE.md checklist (tools installed, MCP configured, rules visible in Antigravity)
2. Run `uv run python scripts/verify_env.py`
3. Start M1 with /plan-slice

## Team roles (spec Sec 10)
| Person | Role | Owns milestones |
|---|---|---|
| A | Data & Pipeline | M1, M2, M11 |
| B | Drift Detection | M5, M9 (cooldown) |
| C | ML / Continual Learning | M4, M7, M9 (lock/queue) |
| D | Evaluation & Dashboard | M3, M8, M10, M12 |
