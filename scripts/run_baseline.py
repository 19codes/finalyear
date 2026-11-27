"""CLI runner for D-004 warm-up selection and M3 baseline evaluation (D-004, D-018)."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import pandas as pd
import pyarrow.parquet as pq

from driftcl.baselines import (
    FullRetrainBaselineForecaster,
    GlobalLightGBMBaselineForecaster,
    NaiveRetrainBaselineForecaster,
    PersistenceForecaster,
    SeasonalNaiveForecaster,
    SelectionResult,
    StaticBaselineForecaster,
    load_selected_lightgbm_config,
    load_selected_model_config,
    run_lightgbm_selection,
    run_selection,
)
from driftcl.config import ProjectConfig, load_config
from driftcl.evaluation import evaluate_forecaster, log_evaluation_report
from driftcl.simulator import StreamSimulator


@dataclass(frozen=True)
class RepoState:
    """Git working copy and file commit state for pre-flight verification."""

    is_clean: bool
    is_committed: bool
    git_sha: str
    file_exists: bool
    file_sha256: str | None = None


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file in binary chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def get_git_repo_state(selected_file_path: Path) -> RepoState:
    """Inspect local git repository state and file commit status."""
    repo_dir = selected_file_path.parent
    file_exists = selected_file_path.is_file()
    file_sha256 = (
        hashlib.sha256(selected_file_path.read_bytes()).hexdigest() if file_exists else None
    )
    if not file_exists:
        try:
            status_proc = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
                cwd=repo_dir,
            )
            is_clean = len(status_proc.stdout.strip()) == 0
            sha_proc = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                cwd=repo_dir,
            )
            git_sha = sha_proc.stdout.strip()
        except Exception:
            is_clean = False
            git_sha = "unknown"
        return RepoState(
            is_clean=is_clean,
            is_committed=False,
            git_sha=git_sha,
            file_exists=False,
            file_sha256=None,
        )

    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_dir,
        )
        git_sha = sha_proc.stdout.strip()

        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=repo_dir,
        )
        is_clean = len(status_proc.stdout.strip()) == 0

        # Check commit status using relative filename within repo_dir (G7)
        ls_proc = subprocess.run(
            ["git", "ls-files", "--error-unmatch", selected_file_path.name],
            capture_output=True,
            text=True,
            cwd=repo_dir,
        )
        is_committed = ls_proc.returncode == 0
        return RepoState(
            is_clean=is_clean,
            is_committed=is_committed,
            git_sha=git_sha,
            file_exists=True,
            file_sha256=file_sha256,
        )
    except Exception:
        return RepoState(
            is_clean=False,
            is_committed=False,
            git_sha="unknown",
            file_exists=True,
            file_sha256=file_sha256,
        )


def check_evaluate_guard(
    selected_file_path: Path,
    provider: Callable[[Path], RepoState] = get_git_repo_state,
) -> RepoState:
    """Pre-flight check: refuse evaluation if selected_model is missing/uncommitted/dirty."""
    state = provider(selected_file_path)
    if not state.file_exists:
        raise RuntimeError(
            f"Evaluation refused: selected model file {selected_file_path} does not exist."
        )
    if not state.is_committed:
        raise RuntimeError(
            f"Evaluation refused: selected model file {selected_file_path} is not committed to git."
        )
    if not state.is_clean:
        raise RuntimeError(
            "Evaluation refused: git working tree is dirty. Pre-registration discipline (D-018 #9) "
            "requires a clean working tree before running evaluation."
        )
    return state


def check_selection_guard(
    target_dir: Path,
    provider: Callable[[Path], RepoState] = get_git_repo_state,
) -> RepoState:
    """Pre-flight check: refuse selection if git working tree is dirty (G1)."""
    state = provider(target_dir / ".selection_check")
    if not state.is_clean:
        raise RuntimeError(
            "Selection refused: git working tree is dirty. Pre-registration discipline "
            "(D-004, D-018) requires a clean working tree before running selection."
        )
    return state


def execute_selection(
    stream_df: pd.DataFrame,
    series_meta_df: pd.DataFrame,
    config: ProjectConfig,
    *,
    out_path: Path,
    tracking_uri: str,
    artifact_dir: Path | str | None = None,
    git_sha: str | None = None,
    git_clean: bool | None = None,
) -> SelectionResult:
    """Execute warm-up model selection sweep."""
    return run_selection(
        stream_df,
        series_meta_df,
        config,
        out_path=out_path,
        tracking_uri=tracking_uri,
        artifact_dir=artifact_dir,
        git_sha=git_sha,
        git_clean=git_clean,
    )


def create_forecaster(
    model_name: str,
    selected_model_cfg: Any,
    config: ProjectConfig,
    *,
    seed: int,
    selected_lightgbm_cfg: Any = None,
) -> Any:
    """Instantiate forecaster corresponding to model_name."""
    norm_name = model_name.replace("_", "-")
    if norm_name == "lightgbm":
        if selected_lightgbm_cfg is None:
            raise ValueError("selected_lightgbm_cfg is required for model 'lightgbm'")
        return GlobalLightGBMBaselineForecaster(
            selected_model_cfg,
            config.evaluation,
            config.baselines,
            selected_lightgbm_cfg,
            seed=seed,
        )
    if norm_name == "static":
        return StaticBaselineForecaster(selected_model_cfg, config.evaluation, seed=seed)
    if norm_name == "full-retrain":
        return FullRetrainBaselineForecaster(
            selected_model_cfg, config.evaluation, config.baselines, seed=seed
        )
    if norm_name == "naive-retrain":
        return NaiveRetrainBaselineForecaster(
            selected_model_cfg, config.evaluation, config.baselines, seed=seed
        )
    if norm_name == "persistence":
        return PersistenceForecaster()
    if norm_name == "seasonal-naive":
        return SeasonalNaiveForecaster(seasonal_period=config.evaluation.mase_seasonal_period)
    raise ValueError(f"Unknown baseline model: {model_name}")


def main(
    argv: Sequence[str] | None = None,
    *,
    repo_state_provider: Callable[[Path], RepoState] = get_git_repo_state,
) -> int:
    parser = argparse.ArgumentParser(description="Run baseline selection or evaluation sweep.")
    parser.add_argument("--mode", choices=["selection", "evaluate"], required=True)
    parser.add_argument(
        "--model",
        choices=[
            "static",
            "full-retrain",
            "full_retrain",
            "naive-retrain",
            "naive_retrain",
            "persistence",
            "seasonal-naive",
            "seasonal_naive",
            "lightgbm",
        ],
        default="static",
    )
    parser.add_argument("--seed", type=str, default="42")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--selected-model", type=Path, default=Path("configs/selected_model.yaml"))
    parser.add_argument(
        "--selected-lightgbm",
        type=Path,
        default=Path("configs/selected_lightgbm.yaml"),
    )
    parser.add_argument("--config", type=Path, default=Path("configs/project.yaml"))
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    processed_dir = cfg.paths.processed_dir
    parquet_path = processed_dir / "series.parquet"
    meta_path = processed_dir / "series_meta.parquet"

    if args.mode == "selection":
        if args.out is None:
            parser.error("--out is required in --mode selection")
        repo_state = check_selection_guard(args.out.parent, provider=repo_state_provider)
        if not parquet_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Processed dataset files not found in {processed_dir}")
        stream_df = pq.read_table(parquet_path).to_pandas()
        meta_df = pq.read_table(meta_path).to_pandas()
        effective_tracking_uri = args.tracking_uri or cfg.paths.mlflow_uri
        norm_model = args.model.replace("_", "-")
        if norm_model == "lightgbm":
            res_lgbm = run_lightgbm_selection(
                stream_df,
                meta_df,
                cfg,
                out_path=args.out,
                tracking_uri=effective_tracking_uri,
                artifact_dir=args.artifact_dir,
                git_sha=repo_state.git_sha,
                git_clean=repo_state.is_clean,
            )
            print(f"Selection completed. Selected item: {res_lgbm.best_candidate.item}")
            print(f"Saved to: {args.out}")
            return 0
        res = execute_selection(
            stream_df,
            meta_df,
            cfg,
            out_path=args.out,
            tracking_uri=effective_tracking_uri,
            artifact_dir=args.artifact_dir,
            git_sha=repo_state.git_sha,
            git_clean=repo_state.is_clean,
        )
        print(f"Selection completed. Selected item: {res.best_candidate.item}")
        print(f"Saved to: {args.out}")
        return 0

    if args.mode == "evaluate":
        repo_state = check_evaluate_guard(args.selected_model, provider=repo_state_provider)
        selected_model_cfg = load_selected_model_config(args.selected_model)

        norm_model = args.model.replace("_", "-")
        selected_lgbm_cfg = None
        if norm_model == "lightgbm":
            check_evaluate_guard(args.selected_lightgbm, provider=repo_state_provider)
            selected_lgbm_cfg = load_selected_lightgbm_config(args.selected_lightgbm)

        if not parquet_path.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Processed dataset files not found in {processed_dir}")

        extra_eval_params: dict[str, str] = {
            "data_series_sha256": compute_file_sha256(parquet_path),
            "data_series_meta_sha256": compute_file_sha256(meta_path),
        }
        if norm_model == "lightgbm":
            assert selected_lgbm_cfg is not None
            extra_eval_params["selected_lightgbm_sha256"] = compute_file_sha256(
                args.selected_lightgbm
            )
            extra_eval_params["lightgbm_version"] = str(lgb.__version__)
            extra_eval_params["lgbm_num_leaves"] = str(selected_lgbm_cfg.num_leaves)
            extra_eval_params["lgbm_learning_rate"] = str(selected_lgbm_cfg.learning_rate)
            extra_eval_params["lgbm_n_estimators"] = str(selected_lgbm_cfg.n_estimators)
            extra_eval_params["lgbm_min_child_samples"] = str(selected_lgbm_cfg.min_child_samples)

        meta_df = pq.read_table(meta_path).to_pandas()
        seeds = [int(s.strip()) for s in args.seed.split(",") if s.strip()]

        for seed in seeds:
            forecaster = create_forecaster(
                args.model,
                selected_model_cfg,
                cfg,
                seed=seed,
                selected_lightgbm_cfg=selected_lgbm_cfg,
            )
            sim = StreamSimulator.from_parquet(
                processed_dir, config=cfg.simulator, data_config=cfg.data
            )
            t_start = time.perf_counter()
            report = evaluate_forecaster(
                sim,
                forecaster,
                series_meta_df=meta_df,
                eval_config=cfg.evaluation,
                model_name=getattr(forecaster, "name", args.model),
            )
            eval_duration = time.perf_counter() - t_start

            cfg_for_logging = cfg.model_copy(update={"model": selected_model_cfg})

            extra_metrics: dict[str, float] = {}
            for attr, key in [
                ("fit_wall_time_seconds_total", "fit_wall_time_seconds"),
                ("optimizer_steps_total", "optimizer_steps_total"),
                ("train_samples_total", "train_samples_total"),
            ]:
                val = getattr(forecaster, attr, None)
                if val is not None:
                    extra_metrics[key] = float(val)

            run_id = log_evaluation_report(
                report=report,
                forecaster=forecaster,
                config=cfg_for_logging,
                phase="evaluation",
                tracking_uri=args.tracking_uri,
                artifact_dir=args.artifact_dir,
                git_sha=repo_state.git_sha,
                git_clean=repo_state.is_clean,
                selected_model_path=args.selected_model,
                eval_time_seconds=eval_duration,
                extra_params=extra_eval_params,
                extra_metrics=extra_metrics or None,
            )
            print(f"Logged evaluation run {run_id} (model={args.model}, seed={seed})")

        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
