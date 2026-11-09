"""Environment check. Run: uv run python scripts/verify_env.py"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from pathlib import Path

OK, BAD, WARN = "[ OK ]", "[FAIL]", "[WARN]"
failures = 0


def report(ok: bool, msg: str, warn_only: bool = False) -> None:
    global failures
    tag = OK if ok else (WARN if warn_only else BAD)
    if not ok and not warn_only:
        failures += 1
    print(f"{tag} {msg}")


def tool_version(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except Exception:
        return "found (version unreadable)"


def main() -> int:
    print("== Interpreter ==")
    report(sys.version_info >= (3, 11), f"Python {sys.version.split()[0]} (need >= 3.11)")

    print("== Command-line tools ==")
    for name, cmd, required in [
        ("git", ["git", "--version"], True),
        ("uv", ["uv", "--version"], True),
        ("node", ["node", "--version"], True),
        ("npx", ["npx", "--version"], True),
        ("docker", ["docker", "--version"], False),
    ]:
        v = tool_version(cmd)
        report(v is not None, f"{name}: {v or 'not found'}", warn_only=not required)

    print("== Python packages ==")
    for mod in [
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
        "sklearn",
        "river",
        "ruptures",
        "holidays",
        "lightgbm",
        "mlflow",
        "fastapi",
        "uvicorn",
        "streamlit",
        "yaml",
        "pytest",
    ]:
        try:
            m = importlib.import_module(mod)
            report(True, f"{mod} {getattr(m, '__version__', '')}".strip())
        except Exception as e:  # noqa: BLE001
            report(False, f"{mod}: {type(e).__name__}: {e}")

    print("== PyTorch ==")
    try:
        import torch
        from torch.func import functional_call, grad, vmap  # noqa: F401
        from torch.utils.flop_counter import FlopCounterMode  # noqa: F401

        report(True, f"torch {torch.__version__} with torch.func and FlopCounterMode")
        print(f"       CUDA available: {torch.cuda.is_available()} (CPU is fine for this project)")
    except Exception as e:  # noqa: BLE001
        report(False, f"torch: {type(e).__name__}: {e} (see SETUP_GUIDE.md section 4)")

    print("== Project files ==")
    root = Path(__file__).resolve().parents[1]
    for rel in [
        "AGENTS.md",
        ".agents/rules",
        ".agents/workflows",
        "docs/BUILD_PLAN.md",
        "docs/PROJECT_STATE.md",
        "configs/project.yaml",
    ]:
        report((root / rel).exists(), rel)
    report(
        (root / "docs" / "project_specification_v7.md").exists(),
        "docs/project_specification_v7.md (copy your spec here)",
        warn_only=True,
    )
    raw = list((root / "data" / "raw").glob("*.csv"))
    report(bool(raw), "data/raw has a CSV (run the Kaggle download)", warn_only=True)

    print()
    print("ALL REQUIRED CHECKS PASSED" if failures == 0 else f"{failures} REQUIRED CHECK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
