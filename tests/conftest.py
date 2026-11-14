"""Pytest session fixtures and safety guards."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def guard_repo_root_artifacts() -> Generator[None, None, None]:
    """Snapshot repo-root mlflow.db, mlruns, mlartifacts at session start.

    Fails at teardown if created or modified.
    """
    repo_root = Path(__file__).resolve().parent.parent
    targets = ["mlflow.db", "mlruns", "mlartifacts"]

    def _get_snapshot(name: str) -> tuple[bool, int, int]:
        p = repo_root / name
        if not p.exists():
            return (False, 0, 0)
        try:
            stat = p.stat()
            mtime = stat.st_mtime_ns
            count = len(list(p.iterdir())) if p.is_dir() else stat.st_size
            return (True, mtime, count)
        except OSError:
            return (True, 0, 0)

    initial_snapshots = {t: _get_snapshot(t) for t in targets}

    yield

    leaks: list[str] = []
    for t in targets:
        init_exists, init_mtime, init_count = initial_snapshots[t]
        curr_exists, curr_mtime, curr_count = _get_snapshot(t)
        p = repo_root / t
        if not init_exists and curr_exists:
            leaks.append(f"Newly created repo-root path: {p}")
        elif init_exists and (curr_mtime != init_mtime or curr_count != init_count):
            leaks.append(f"Modified repo-root path: {p}")

    if leaks:
        pytest.fail(
            "Safety violation: test suite created or modified repo-root artifacts:\n"
            + "\n".join(leaks)
        )
