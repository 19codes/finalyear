"""Pre-registered warm-up model selection runner for global LightGBM (D-021, D-024)."""

from __future__ import annotations

import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import lightgbm as lgb
import pandas as pd
import yaml

from driftcl.baselines.gbm import GlobalLightGBMBaselineForecaster
from driftcl.baselines.selection import is_candidate_eligible
from driftcl.config import BaselinesConfig, LightGBMConfig, ProjectConfig
from driftcl.evaluation.harness import EvaluationReport, evaluate_forecaster
from driftcl.evaluation.mlflow_logger import log_evaluation_report
from driftcl.simulator import StreamSimulator


@dataclass(frozen=True)
class LightGBMCandidateResult:
    """Evaluation summary for a single LightGBM candidate in the selection grid."""

    item: LightGBMConfig
    core_macro_mase: float
    report: EvaluationReport
    forecaster: Any = None


@dataclass(frozen=True)
class LightGBMSelectionResult:
    """Complete outcome of the D-024 LightGBM warm-up selection sweep."""

    best_candidate: LightGBMCandidateResult
    all_candidates: tuple[LightGBMCandidateResult, ...]
    out_path: Path | None = None


def lightgbm_candidate_key(item: LightGBMConfig) -> tuple[int, int]:
    """Return complexity key (n_estimators * num_leaves, num_leaves) for candidate ordering."""
    return (item.n_estimators * item.num_leaves, item.num_leaves)


def select_best_lightgbm_candidate(
    candidates: Sequence[LightGBMCandidateResult],
    *,
    relative_tolerance: float = 0.02,
) -> LightGBMCandidateResult:
    """Select winning LightGBM candidate using D-024 / D-004 rules.

    Rule: Among configs with core macro-MASE <= (1.0 + relative_tolerance) * best_mase,
    select the candidate with the smallest (n_estimators * num_leaves, num_leaves).
    Break ties with lowest core_macro_mase.
    Raises ValueError if candidates is empty or any candidate's core_macro_mase is NaN/inf.
    """
    if not candidates:
        raise ValueError("Candidates sequence cannot be empty")

    for c in candidates:
        if math.isnan(c.core_macro_mase) or not math.isfinite(c.core_macro_mase):
            raise ValueError(f"Candidate {c.item} has invalid core_macro_mase: {c.core_macro_mase}")

    best_mase = min(c.core_macro_mase for c in candidates)

    eligible = [
        c
        for c in candidates
        if is_candidate_eligible(c.core_macro_mase, best_mase, relative_tolerance)
    ]

    return min(
        eligible,
        key=lambda c: (
            c.item.n_estimators * c.item.num_leaves,
            c.item.num_leaves,
            c.core_macro_mase,
        ),
    )


def load_selected_lightgbm_config(path: Path | str) -> LightGBMConfig:
    """Load LightGBMConfig from a selection output YAML file."""
    path_obj = Path(path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"Selected LightGBM config not found: {path_obj}")
    try:
        with path_obj.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if isinstance(data, dict) and "lightgbm" in data and isinstance(data["lightgbm"], dict):
            return LightGBMConfig(**data["lightgbm"])
    except Exception as e:
        raise ValueError(
            f"Invalid selected LightGBM config YAML structure in {path_obj}: {e}"
        ) from e
    raise ValueError(f"Invalid selected LightGBM config YAML structure in {path_obj}")


def run_lightgbm_selection(
    stream_df: pd.DataFrame,
    series_meta_df: pd.DataFrame,
    config: ProjectConfig,
    *,
    tracking_uri: str,
    out_path: Path | str | None = None,
    artifact_dir: Path | str | None = None,
    git_sha: str | None = None,
    git_clean: bool | None = None,
) -> LightGBMSelectionResult:
    """Execute pre-registered D-024 LightGBM selection sweep on warm-up data (ticks 0..260 only)."""
    val_end_tick = config.selection.val_end_tick
    val_start_tick = config.selection.val_start_tick
    selection_seed = config.selection.seed
    grid = config.lightgbm_grid

    # Resolve git_sha if not explicitly provided
    resolved_git_sha = git_sha
    if resolved_git_sha is None:
        try:
            sha_proc = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            resolved_git_sha = sha_proc.stdout.strip()
        except Exception:
            resolved_git_sha = "unknown"

    # Stream is strictly cut at tick val_end_tick (e.g. 260) via simulator end_date
    sim_b_days = pd.date_range(config.data.axis_start, periods=val_end_tick + 1, freq="B")
    val_end_date = cast(pd.Timestamp, sim_b_days[val_end_tick]).strftime("%Y-%m-%d")
    sim_cfg = config.simulator.model_copy(update={"end_date": val_end_date})

    # Evaluation starts at val_start_tick (e.g. 201), so first retrain fires at tick 200.
    eval_cfg = config.evaluation.model_copy(update={"eval_start_tick": val_start_tick})

    candidates: list[LightGBMCandidateResult] = []
    for idx, candidate in enumerate(grid):
        # retrain_every_days=1_000_000 ensures exactly ONE fit happens at tick 200
        # (train target ticks <= 200), scoring ticks 201..260 without further retraining.
        forecaster = GlobalLightGBMBaselineForecaster(
            config.model,
            eval_cfg,
            BaselinesConfig(retrain_every_days=1_000_000),
            candidate,
            seed=selection_seed,
        )
        sim = StreamSimulator(
            stream_df,
            series_meta_df=series_meta_df,
            config=sim_cfg,
            data_config=config.data,
        )
        report = evaluate_forecaster(
            sim,
            forecaster,
            series_meta_df=series_meta_df,
            eval_config=eval_cfg,
            model_name=f"lgbm_sel_{idx}",
        )

        core_rep = report.by_tier.get("core")
        if core_rep is None:
            raise ValueError("Core tier report missing from selection evaluation")
        mase = float(core_rep.unmasked_metrics.macro_mase)
        if math.isnan(mase) or not math.isfinite(mase):
            raise ValueError(f"Core macro MASE for candidate {candidate} is invalid: {mase}")

        # Safety: require fit_count == 1 and neural_forecast_count > 0
        fit_cnt = getattr(forecaster, "fit_count", 0)
        neural_cnt = getattr(forecaster, "neural_forecast_count", 0)
        if fit_cnt != 1 or neural_cnt <= 0:
            raise RuntimeError(
                f"Candidate {candidate} produced invalid counts "
                f"(fit_count={fit_cnt}, neural_forecast_count={neural_cnt}). "
                f"Expected fit_count == 1 and neural_forecast_count > 0."
            )

        candidates.append(
            LightGBMCandidateResult(
                item=candidate,
                core_macro_mase=mase,
                report=report,
                forecaster=forecaster,
            )
        )

    best = select_best_lightgbm_candidate(
        candidates, relative_tolerance=config.selection.relative_tolerance
    )
    best_mase = min(c.core_macro_mase for c in candidates)

    # Log EVERY candidate with log_evaluation_report
    candidate_run_ids: list[str] = []
    winner_run_id: str | None = None

    for idx, cand in enumerate(candidates):
        is_winner = cand is best
        is_eligible = is_candidate_eligible(
            cand.core_macro_mase, best_mase, config.selection.relative_tolerance
        )
        run_id = log_evaluation_report(
            report=cand.report,
            forecaster=cand.forecaster,
            config=config,
            phase="selection",
            tracking_uri=tracking_uri,
            artifact_dir=artifact_dir,
            git_sha=resolved_git_sha,
            git_clean=git_clean,
            run_name=f"lgbm_candidate_{idx}",
            extra_tags={
                "eligible": "true" if is_eligible else "false",
                "selected": "true" if is_winner else "false",
            },
            extra_params={
                "candidate_index": str(idx),
                "num_leaves": str(cand.item.num_leaves),
                "learning_rate": str(cand.item.learning_rate),
                "n_estimators": str(cand.item.n_estimators),
                "min_child_samples": str(cand.item.min_child_samples),
                "lightgbm_version": str(lgb.__version__),
            },
            extra_metrics={
                "val_core_macro_mase": float(cand.core_macro_mase),
                "fit_wall_time_seconds": float(
                    getattr(cand.forecaster, "fit_wall_time_seconds_total", 0.0)
                ),
                "optimizer_steps_total": float(
                    getattr(cand.forecaster, "optimizer_steps_total", 0.0)
                ),
                "train_samples_total": float(getattr(cand.forecaster, "train_samples_total", 0.0)),
            },
        )
        candidate_run_ids.append(run_id)
        if is_winner:
            winner_run_id = run_id

    if not winner_run_id:
        raise RuntimeError("No winner run ID was produced during LightGBM selection")

    resolved_out_path: Path | None = None
    if out_path is not None:
        resolved_out_path = Path(out_path)
        resolved_out_path.parent.mkdir(parents=True, exist_ok=True)
        data_to_write = {
            "lightgbm": {
                "num_leaves": best.item.num_leaves,
                "learning_rate": best.item.learning_rate,
                "n_estimators": best.item.n_estimators,
                "min_child_samples": best.item.min_child_samples,
            },
            "selection_metadata": {
                "seed": selection_seed,
                "val_core_macro_mase": float(best.core_macro_mase),
                "evaluated_candidates": len(candidates),
                "mlflow_run_id": winner_run_id,
                "git_sha": resolved_git_sha,
                "candidate_run_ids": candidate_run_ids,
                "lightgbm_version": str(lgb.__version__),
            },
        }
        with resolved_out_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(data_to_write, f, sort_keys=False)

    return LightGBMSelectionResult(
        best_candidate=best,
        all_candidates=tuple(candidates),
        out_path=resolved_out_path,
    )
