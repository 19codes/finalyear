---
description: End-of-session handoff. Updates PROJECT_STATE.md so the next session starts from facts.
---

# /session-handoff

1. Run `git status` and `git log --oneline -10`.
2. Update `docs/PROJECT_STATE.md`:
   - Current milestone and its status (not started / in progress / done)
   - What was completed this session (bullet list, factual)
   - What is half-done and exactly where to resume (file + function)
   - Failing or skipped tests and why
   - Open issues / questions for the team
   - Next 3 concrete actions
3. Do not claim anything is done that was not verified by a command run in this session.
4. Commit the file: `docs: update project state`.
5. Print a 5-line summary for the user.
