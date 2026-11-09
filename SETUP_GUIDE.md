# SETUP GUIDE — Drift-Aware Continual Learning for Retail Demand Forecasting

Everything to install, download, configure and paste, in order. Tick the boxes as you go.
Written for Windows first (commands for macOS/Linux alongside). Antigravity UI names change between
versions, so where I am less sure of an exact label I say so.

---------------------------------------------------------------------------------------------------

## 1. Project analysis (what you are actually building, and where it can go wrong)

### 1.1 One-paragraph summary
A pipeline that replays Kaggle retail demand history as a stream. For each Category x Warehouse daily
series it computes residuals against a frozen seasonal reference model (with holiday regressors), runs
ADWIN on those residuals, and when genuine structural drift is confirmed it retrains a PyTorch model
(shared backbone + per-series heads) with online EWC + scoped Experience Replay. A validation gate decides
whether the candidate is hot-swapped in. It is benchmarked against five comparators (static, full retrain,
naive retrain, LightGBM, per-series-no-backbone) on natural drift first, injected drift second, and shown
in a Streamlit dashboard. The honest research question: *when is continual-learning complexity justified?*

### 1.2 What is strong
- The reasoning trail (35 review items, accepted/rejected with reasons) is excellent defence material.
- The framing is honest: a simple baseline winning is an acceptable, reportable outcome.
- The narrow novelty claim (domain transfer of online-EWC+replay to retail) will survive a literature check.

### 1.3 What is risky (be honest with yourselves)
1. **Scope vs. team capacity.** The spec was refined seven times *on paper*, and every round added work
   (per-sample Fisher, masking, replay scoping, cooldown + override, lock + queue coalescing, fallback
   validation, hot-swap, onboarding path). It has 26 risks and 5 comparators for a 24-week, 4-person project.
   Weeks 14-17 alone contain about eight non-trivial components. This is the most likely way the project
   goes wrong again.
2. **Nothing has been run yet.** All thresholds (ADWIN delta, cooldown, severity threshold, lambda grid, buffer
   size) are untested guesses. Real data will force changes. Build the dumb end-to-end version first.
3. **Small number of series.** The Kaggle dataset has a handful of warehouses and ~30 product categories, so
   expect on the order of 100 Category x Warehouse series (measure it in M1). Retention sets, structural-break
   screening and per-series heads all depend on that count.
4. **Natural drift may be rare or messy.** Natural drift is the primary evaluation. If the data has few clean
   regime shifts, you must say so and lean harder on the synthetic ablation. Find out in M5, not week 20.
5. **Mixed-up clocks.** Benchmarks must run in logical time; the async hot-swap is demo-only. Building the async
   path first and benchmarking through it would invalidate results.
6. **Agent-driven mess.** If the last attempt was derailed by uncontrolled AI edits, the fix is process, not
   tools: branches, small slices, tests, a state file, and rules (all included in this kit).

### 1.4 Spec inconsistencies I found
Listed with resolutions in `docs/SPEC_ISSUES.md`. The important ones: Objective 4 still lists MAPE/sMAPE while
Section 8 dropped sMAPE; the per-series variant is never scheduled in the timeline; Section 0 says "three
rounds" but there are seven; the lambda-scaling formula is never given; and the exact Kaggle series count
is never stated.

### 1.5 The cure: tiers and a walking skeleton
`docs/BUILD_PLAN.md` splits the work into milestones M0-M14 with tiers (T0 must ship, T1 should, T2 optional).
Get a crude end-to-end loop (simulate -> detect -> naive retrain -> gate -> swap) working at M6, then replace
each part with the real thing. If you fall behind, cut T1/T2 — never cut the baselines or the honest evaluation.

---------------------------------------------------------------------------------------------------

## 2. Accounts and downloads checklist

| # | Item | Where | Needed for |
|---|---|---|---|
| [ ] | Google account | google.com | Antigravity sign-in |
| [ ] | Antigravity | antigravity.google/download | The IDE / agent |
| [ ] | GitHub account (all 4 members) | github.com | Shared repo, GitHub MCP |
| [ ] | Kaggle account | kaggle.com | Dataset download |
| [ ] | Git | git-scm.com | Version control |
| [ ] | uv (Python manager) | docs.astral.sh/uv | Python 3.11 + packages |
| [ ] | Node.js LTS | nodejs.org | Runs `npx` MCP servers |
| [ ] | Docker Desktop (OPTIONAL) | docker.com | Only if you prefer the local GitHub MCP; not required |
| [ ] | GitHub CLI (OPTIONAL) | cli.github.com | Convenience for PRs |

Hardware: 8 GB RAM minimum (16 GB comfortable), ~10 GB free disk, no GPU needed (everything is CPU-scale).

---------------------------------------------------------------------------------------------------

## 3. Install the tools

### Windows (PowerShell, as normal user)
```powershell
winget install --id Git.Git -e
winget install --id OpenJS.NodeJS.LTS -e
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# optional
winget install --id GitHub.cli -e
winget install --id Docker.DockerDesktop -e
```
Close and reopen PowerShell, then check:
```powershell
git --version ; node --version ; npx --version ; uv --version
```

### macOS / Linux
```bash
# macOS (Homebrew):   brew install git node uv
# Linux: install git + Node LTS via your package manager, then:
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Windows + WSL2 note
Native Windows is the simplest path. If you use WSL2, keep the repo inside the Linux home (`~/projects/...`),
NOT under `/mnt/c/...`; file watching and agent indexing are much slower and flakier across that boundary.
Python 3.11 will be installed by uv in either case.

---------------------------------------------------------------------------------------------------

## 4. Create the repo and Python environment

1. Unzip this kit; the folder is `drift-cl-forecasting`. One teammate creates the GitHub repo and pushes it;
   others clone it. Do this once:
```bash
cd drift-cl-forecasting
git init -b main
git add . && git commit -m "chore: project scaffold"
# create an empty PRIVATE repo on GitHub, then:
git remote add origin https://github.com/<you>/drift-cl-forecasting.git
git push -u origin main
```
2. Create the environment (everyone):
```bash
uv python install 3.11
uv sync --extra dev
```
`pyproject.toml` already points PyTorch at the CPU-only wheel index on Windows/Linux (a ~200 MB download
instead of a multi-GB CUDA build). I could not test that index from my environment, so if `uv sync` fails
fetching torch, fall back to: `uv pip install torch` (works, just bigger) and tell Antigravity's agent not to
touch that line.
3. Install the git hooks and verify:
```bash
uv run pre-commit install
uv run python scripts/verify_env.py
```
`verify_env.py` must end with `ALL REQUIRED CHECKS PASSED` (warnings about Docker or missing data are fine).
4. Tell the other three to do steps 2-3 on their own machines. Commit `uv.lock` (generated by `uv sync`) so
everyone gets identical versions.

Why these choices: Python 3.11 because PyTorch >= 2.0 is required for `torch.func` (per-sample Fisher) and all
wheels exist; `uv` because it gives reproducible installs in seconds; LightGBM (not Prophet) as the sanity
baseline because Prophet installs are fragile on Windows (decision D-002; change it if you disagree).

---------------------------------------------------------------------------------------------------

## 5. Antigravity setup

Antigravity (Google's agent-first IDE) has had several versions; its docs now cover a 2.x line. The setup
below follows the official docs plus community guides. Names of menus can differ slightly in your version.

### 5.1 Install and sign in
- [ ] Download from antigravity.google/download, install, sign in with your Google account.
- [ ] Open the folder: **File -> Open Folder -> `drift-cl-forecasting`**. (Open the repo root, not a parent.)
- [ ] Check which version you have (Help -> About). Docs differ for 1.x vs 2.x; the file layout below works for both.

### 5.2 Where rules, workflows, skills and MCP live (as of the official docs I read)
| Thing | Location | Scope |
|---|---|---|
| Global rules | `~/.gemini/GEMINI.md` | all projects (personal) |
| Project instructions | `AGENTS.md` in repo root (read since ~v1.20) and/or `GEMINI.md` | this project |
| Workspace rules | `.agents/rules/*.md` (older versions: `.agent/rules/`) | this project |
| Workspace workflows | `.agents/workflows/*.md` -> invoked as `/workflow-name` | this project |
| Workspace skills | `.agents/skills/<name>/SKILL.md` | this project |
| MCP servers | `~/.gemini/antigravity/mcp_config.json` (global only; no per-project copy) | whole machine |

Limits: each rule file and each workflow file is capped at **12,000 characters** (this kit stays well under).
If both `GEMINI.md` and `AGENTS.md` exist, `GEMINI.md` wins on conflicts. This kit uses only `AGENTS.md` +
`.agents/rules/` to avoid any precedence confusion.

**Older Antigravity (singular `.agent/`)?** If the Customizations panel shows no rules/workflows after step
5.3, rename `.agents` to `.agent` and reload the window. Newer versions default to `.agents` but still read `.agent`.

### 5.3 Confirm the kit is picked up
- [ ] Open the **agent panel**, click the **"..." menu -> Customizations**.
- [ ] **Rules** tab: you should see `01-project-context` ... `06-agent-workflow`. For each, check the activation
  mode shown in the UI. Set `01`, `02`, `03`, `04`, `06` to **Always On**; `05-testing` to **Glob**
  (`{src,tests}/**/*.py`). The `trigger:` front-matter in the files is my best match for the file format; the
  UI setting is what actually counts if they disagree.
- [ ] **Workflows** tab: you should see plan-slice, implement-slice, verify, spec-check, run-experiment,
  session-handoff. Test by typing `/verify` in the agent chat.
- [ ] **Skills**: `online-ewc-fisher` and `residual-drift-detection` should be listed. Skills load on demand
  when the agent decides they are relevant, so mention them by name in prompts when you want them used.
- [ ] Ask the agent: *"List the rules you currently have loaded and summarise invariant numbers 5 to 9."* If it
  cannot, the rules are not loaded — fix before doing anything else.

### 5.4 Global rules (personal)
Copy the content of `mcp/global_GEMINI.template.md` into `~/.gemini/GEMINI.md` (Windows:
`C:\Users\<you>\.gemini\GEMINI.md`). Back up the old file first: the Gemini CLI also writes there.

### 5.5 Permissions and safety (important, this is what protects the project)
Open Antigravity **Settings -> Agent** (and **Permissions**, if your version has it) and set:
- [ ] Terminal command execution: **ask / request review**, NOT "always proceed" / "turbo". You can allow-list
  safe read-only commands (`git status`, `git diff`, `git log`, `ls`, `uv run pytest`, `uv run ruff check`).
- [ ] Deny-list (if the UI offers one): `rm -rf`, `git push --force`, `git reset --hard`, `git clean`,
  `del /s`, `rmdir /s`, `pip install` (use `uv`).
- [ ] File edits: require review of diffs (Review Changes) before accepting, at least for the first month.
- [ ] Browser: keep the allow/deny list tight; the agent does not need the browser for this project except to
  read documentation.
- [ ] Prefer **Planning mode** for anything multi-file and **Fast mode** for tiny fixes.
- [ ] Run **one agent at a time** per repo. Parallel agents editing the same files is how projects get mangled.
- [ ] Check quota commands/panels (`/usage` or `/quota` in 2.x) now and then; heavy runs can exhaust limits.

### 5.6 Editor extensions (Antigravity uses the Open VSX marketplace)
Install what is available; skip what is not.
- [ ] **Ruff** (`charliermarsh.ruff`) — lint/format on save
- [ ] **Python** (`ms-python.python`) — interpreter selection. Known issue: the Open VSX build has had packaging
  bugs; if the interpreter is not detected, use *Python: Select Interpreter* and point to `.venv`.
- [ ] A language server: Microsoft **Pylance is not available/compatible** in Antigravity. Use **Pyrefly** or
  **basedpyright**/Pyright from Open VSX. (The CLI `uv run pyright` in the quality gate is authoritative.)
- [ ] **Jupyter** (`ms-toolsai.jupyter`), **YAML** (`redhat.vscode-yaml`), **Even Better TOML** (`tamasfe.even-better-toml`)
- [ ] Settings: Python interpreter = `.venv`, format on save = on, default formatter = Ruff.

---------------------------------------------------------------------------------------------------

## 6. MCP servers (connectors)

MCP servers give the agent tools. More is NOT better: Antigravity recommends keeping the total number of
*enabled tools* under about 50, and each server adds tools plus context cost. This project needs only four.

### 6.1 What to install and why
| Server | Why it helps this project | Needs |
|---|---|---|
| **Context7** | Fetches *current* docs for PyTorch (`torch.func`), river, MLflow, FastAPI, Streamlit so the agent stops hallucinating old APIs | Node (`npx`) |
| **GitHub** | Branches, issues, PR review for a team of 4 | GitHub fine-grained token |
| **MLflow MCP** (community server `mlflow-mcp`) | Lets the agent read experiments/runs/metrics, compare runs and inspect the model registry | `uv` + MLflow >= 3.4 server running |
| **Sequential Thinking** (optional) | Structured step-by-step reasoning for hard design questions (Fisher, replay scoping) | Node |

### 6.2 Do NOT install
Filesystem MCP (the IDE already has file access), Playwright/browser MCP (Antigravity has a built-in browser),
database MCPs (you have none), Docker MCP, "memory" MCP (use `docs/PROJECT_STATE.md` — it is versioned in git
and visible to humans), and any random server from a directory without reading its source.

### 6.3 Create the GitHub token
1. GitHub -> Settings -> Developer settings -> Personal access tokens -> **Fine-grained tokens** -> Generate.
2. Resource owner: yourself (or the team org). Repository access: **Only select repositories** -> your project repo.
3. Permissions: Contents (read/write), Pull requests (read/write), Issues (read/write), Metadata (read). Nothing else.
4. Expiration: 60-90 days. Copy the token once; never paste it into the repo or into chat.

### 6.4 Add the servers
1. Agent panel -> **"..." -> MCP Servers** (MCP Store) -> **Manage MCP Servers -> View raw config**. This opens
   `mcp_config.json` (usually `~/.gemini/antigravity/mcp_config.json`; Windows `C:\Users\<you>\.gemini\antigravity\`).
2. Merge the contents of `mcp/mcp_config.template.json` into it (keep existing servers if there are any).
3. Replace `PASTE_YOUR_FINE_GRAINED_GITHUB_PAT_HERE` with your token. **This file is global to your machine, not
   in the repo.** Antigravity requires `serverUrl` (not `url`) for remote servers; the template already does that.
4. Save, then **fully restart Antigravity**. Open Manage MCP Servers and confirm each server shows connected.
5. Windows only: if an `npx` server fails to start, change it to `"command": "cmd", "args": ["/c", "npx", "-y", ...]`.
6. In Manage MCP Servers, **toggle off destructive tools** you do not want the agent to call: in the MLflow
   server turn off the `delete_*` tools; in GitHub turn off anything that deletes repositories/branches or
   force-pushes (if listed).
7. Alternative for GitHub: the local Docker server (`ghcr.io/github/github-mcp-server`) instead of the remote URL,
   if your college network blocks `api.githubcopilot.com`.

### 6.5 MLflow server for the MLflow MCP (and for experiments)
```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000
```
Leave it running in its own terminal. UI: http://127.0.0.1:5000. The MLflow MCP server is a community project
(not official), so treat it as a convenience for reading runs, not as a dependency of the pipeline.

### 6.6 Smoke-test the MCPs
Ask the agent, one at a time:
- "Use context7 to look up `torch.func.vmap` and `functional_call` and show the current signature."
- "Use github to list open issues in my repo." (should return an empty list, not an error)
- "Use mlflow to list experiments." (after the MLflow server is up)

---------------------------------------------------------------------------------------------------

## 7. Dataset (Kaggle)

1. Kaggle -> Settings -> API -> create a token. Follow Kaggle's current instructions (a `kaggle.json` in
   `~/.kaggle/` or `%USERPROFILE%\.kaggle\`, or the environment-variable method). Never put it in the repo.
2. Download:
```bash
bash scripts/download_data.sh          # macOS/Linux/Git-Bash
powershell -File scripts/download_data.ps1   # Windows
```
The script uses the dataset slug `felixzhao/productdemandforecasting`. If you get a 404, search Kaggle for
"Product Demand Forecasting" (columns Product_Code, Warehouse, Product_Category, Date, Order_Demand), copy the
owner/slug from the URL and edit the script.
3. Do not edit the raw CSV. Raw and processed data are git-ignored; only scripts are committed. All four members
download it themselves.

---------------------------------------------------------------------------------------------------

## 8. Team git workflow (4 people, no chaos)

- `main` is always green (ruff, pyright, pytest pass). Nobody commits to it directly.
- One branch per milestone owner: `m3/baselines-metrics`. Short-lived. Merge via Pull Request with at least one
  teammate review. Turn on branch protection in GitHub (require PR + review).
- Milestone ownership is in `docs/PROJECT_STATE.md`. Two people never edit the same module in the same week.
- Interfaces first: agree the function signatures between modules (data -> simulator -> drift -> retrainer)
  in M4/M5 before building them in parallel. Write them as typed stubs with docstrings.
- Weekly: 15-minute sync reading `docs/PROJECT_STATE.md`, run `/spec-check`, update `docs/DECISIONS.md`.
- Tag a release at the end of each milestone: `git tag m3-done`. It is your undo button.

---------------------------------------------------------------------------------------------------

## 9. How to work with the agent day to day

1. Start: open the repo, `git pull`, new branch, start the MLflow server if needed.
2. First message of the session:
   > Read docs/PROJECT_STATE.md and docs/BUILD_PLAN.md. We are on milestone M<N>. Run /plan-slice.
3. Review the plan. Edit it. Approve it.
4. > Approved. Run /implement-slice.
5. Review the diff in Review Changes. Run `/verify` yourself. Commit.
6. End: `/session-handoff`.

Good prompts are narrow and spec-anchored:
- "Implement spec 6.3.2: one shared collate function that returns (x, y, mask), with the padding-invariance test."
- "Use the online-ewc-fisher skill and Context7 to write `fisher_diag`; do not run it on real data yet."
- "Run /spec-check on my branch."

Bad prompts: "build the whole pipeline", "make it work", "improve accuracy". Never ask the agent to hit a metric
target; ask it to measure.

Rules of thumb that prevent a repeat disaster:
- If the agent edits more files than the plan listed, reject the diff.
- If a test is changed in the same commit as the code it tests, look twice.
- If the agent says "should work", ask it to run the command.
- Commit before every agent session; tag every milestone.
- Examiners will ask "how do you know the results are real?" — your MLflow run ids, seeds and commit hashes are the answer.

---------------------------------------------------------------------------------------------------

## 10. Milestone 0 checklist (finish this before writing any project code)

- [ ] Tools installed (section 3), `uv sync --extra dev` succeeded on all four machines
- [ ] `uv run python scripts/verify_env.py` passes
- [ ] Repo on GitHub, branch protection on, all four invited
- [ ] Antigravity shows the rules, workflows and skills (section 5.3)
- [ ] Permissions set to ask-first (section 5.5)
- [ ] MCP servers connected and smoke-tested (section 6)
- [ ] Dataset downloaded on every machine
- [ ] MLflow server starts; UI opens
- [ ] `docs/project_specification_v7.md` is in the repo (included) and the team has read `docs/SPEC_ISSUES.md`
- [ ] Supervisor has confirmed the "baseline can win" framing
- [ ] `/verify` workflow runs end to end; first commit and `git tag m0-done`

---------------------------------------------------------------------------------------------------

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| Rules/workflows not shown | Rename `.agents` <-> `.agent`; reload window; check Customizations panel |
| MCP "serverUrl or command must be specified" | You used `url`; Antigravity needs `serverUrl` for remote servers |
| MCP server missing after edit | Restart Antigravity completely; validate JSON (no trailing commas) |
| `npx` server fails on Windows | Use the `cmd /c npx` form (6.4 step 5); make sure Node is on PATH |
| GitHub MCP 401/403 | Token expired or scoped to the wrong repo; regenerate |
| Interpreter not found / white code | Select `.venv` interpreter; use Pyrefly/Pyright instead of Pylance |
| Agent hangs after installing many skills | Do not bulk-install hundreds of community skills; keep the two project skills |
| `uv sync` cannot fetch torch | Use `uv pip install torch`; check college proxy settings |
| Agent slow or stalls on WSL | Move the repo off `/mnt/c` into the Linux home |
| MLflow MCP cannot connect | The MLflow server must be running on port 5000 first |

---------------------------------------------------------------------------------------------------

## 12. What I verified and what I could not

Verified from current docs/sources: rules/workflow/skill/MCP locations and the 12,000-character limit;
`serverUrl` (not `url`) for remote MCP; the GitHub MCP remote URL with a bearer token; the MLflow MCP
community server's config; Pylance being unsupported in Antigravity; `AGENTS.md` being read by Antigravity.
Also checked: all Python dependencies in `pyproject.toml` resolve together on PyPI.

NOT verified (do a quick check yourself):
- The PyTorch CPU index (`download.pytorch.org`) was not reachable from my environment, so the torch source
  override in `pyproject.toml` is untested. Fallback is in section 4.
- The `trigger:`/`globs:` front-matter in rule files, and the exact menu labels in your Antigravity version.
- The Fisher code snippet in `online-ewc-fisher/SKILL.md` is a pattern, not executed here (torch could not be
  installed in my sandbox). Milestone M4/M7 requires the tests that prove it.
- The Kaggle dataset slug and the exact series count (measure in M1).
- Version numbers: I did not pin versions; `uv.lock` will.
