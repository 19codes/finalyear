"""Execute pre-registered D-030 natural-drift screening and D-028 holiday counts."""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import holidays as holidays_lib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import ruptures as rpt

from driftcl.analysis.report import EXPECTED_META_SHA256, EXPECTED_SERIES_SHA256
from driftcl.config import load_config
from driftcl.drift.screening import (
    NaturalDriftScreeningResult,
    ScreeningProvenance,
    render_screening_markdown,
    run_natural_drift_screening,
)


class ScreeningDataError(RuntimeError):
    """Raised when input parquet files fail SHA-256 verification (D-030 item 1)."""


@dataclass(frozen=True)
class ScreeningRunOutcome:
    """Result container returned by run_screening."""

    result: NaturalDriftScreeningResult
    markdown: str


def compute_file_sha256_upper(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()


def _get_git_info(repo_dir: Path) -> tuple[str, bool]:
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_dir,
        )
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_dir,
        )
        return sha_proc.stdout.strip(), len(status_proc.stdout.strip()) == 0
    except Exception:
        return "unknown", False


def run_screening(
    *,
    config_path: Path = Path("configs/project.yaml"),
    output_path: Path = Path("docs/results/natural_drift_screening.md"),
    expected_series_sha256: str = EXPECTED_SERIES_SHA256,
    expected_meta_sha256: str = EXPECTED_META_SHA256,
    calibration_seed: int = 20261204,
    command_line: str | None = None,
) -> ScreeningRunOutcome:
    """Run D-030 natural-drift screening and write docs/results/natural_drift_screening.md."""
    cfg = load_config(config_path)
    processed_dir = Path(cfg.paths.processed_dir)
    series_path = processed_dir / "series.parquet"
    meta_path = processed_dir / "series_meta.parquet"

    if not series_path.is_file():
        raise FileNotFoundError(f"Missing processed series file: {series_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing processed metadata file: {meta_path}")

    actual_series_sha = compute_file_sha256_upper(series_path)
    actual_meta_sha = compute_file_sha256_upper(meta_path)
    if actual_series_sha.upper() != expected_series_sha256.upper():
        raise ScreeningDataError(
            f"series.parquet SHA-256 mismatch: expected {expected_series_sha256}, "
            f"got {actual_series_sha}"
        )
    if actual_meta_sha.upper() != expected_meta_sha256.upper():
        raise ScreeningDataError(
            f"series_meta.parquet SHA-256 mismatch: expected {expected_meta_sha256}, "
            f"got {actual_meta_sha}"
        )

    series_df = pq.read_table(series_path).to_pandas()
    series_meta_df = pq.read_table(meta_path).to_pandas()

    result = run_natural_drift_screening(
        series_df,
        series_meta_df,
        window_start=cfg.data.window_start,
        window_end=cfg.data.window_end,
        min_history_days=cfg.evaluation.min_history_days,
        eval_start_tick=cfg.evaluation.eval_start_tick,
        calibration_seed=calibration_seed,
    )

    repo_root = Path(__file__).resolve().parents[1]
    git_sha, git_clean = _get_git_info(repo_root)
    cmd_str = (
        command_line
        if command_line is not None
        else " ".join([Path(sys.argv[0]).name, *sys.argv[1:]])
    )
    provenance = ScreeningProvenance(
        command=cmd_str,
        git_commit=git_sha,
        git_clean=git_clean,
        series_sha256=actual_series_sha,
        series_meta_sha256=actual_meta_sha,
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        pandas_version=pd.__version__,
        ruptures_version=str(getattr(rpt, "__version__", "unknown")),
        holidays_version=str(getattr(holidays_lib, "__version__", "unknown")),
    )

    markdown = render_screening_markdown(result, provenance)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8", newline="\n")
    return ScreeningRunOutcome(result=result, markdown=markdown)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute pre-registered D-030 natural-drift screening."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/project.yaml"))
    parser.add_argument(
        "--output", type=Path, default=Path("docs/results/natural_drift_screening.md")
    )
    parser.add_argument("--calibration-seed", type=int, default=20261204)
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    expected_series_sha256: str = EXPECTED_SERIES_SHA256,
    expected_meta_sha256: str = EXPECTED_META_SHA256,
) -> int:
    """CLI entrypoint for D-030 natural-drift screening."""
    args = _parse_args(argv)
    arg_list = list(argv) if argv is not None else sys.argv[1:]
    cmd_str = " ".join(["scripts/screen_natural_drift.py", *arg_list])
    try:
        run_screening(
            config_path=args.config,
            output_path=args.output,
            expected_series_sha256=expected_series_sha256,
            expected_meta_sha256=expected_meta_sha256,
            calibration_seed=args.calibration_seed,
            command_line=cmd_str,
        )
        return 0
    except (ScreeningDataError, FileNotFoundError, ValueError) as exc:
        print(f"HARD STOP: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
