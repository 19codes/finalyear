"""Pre-registered warm-up model selection runner (D-004, D-018 #7, spec 6.3.2)."""

from __future__ import annotations

import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml

from driftcl.baselines.neural import CALENDAR_DIM, StaticBaselineForecaster
from driftcl.config import ModelConfig, ProjectConfig, SelectionConfigItem
from driftcl.evaluation.harness import EvaluationReport, evaluate_forecaster
from driftcl.evaluation.mlflow_logger import log_evaluation_report
from driftcl.models.mlp import SharedBackboneForecasterNet
from driftcl.simulator import StreamSimulator


@dataclass(frozen=True)
class SelectionCandidateResult:
    """Evaluation summary for a single candidate architecture in the selection grid."""

    item: SelectionConfigItem
    param_count: int
    core_macro_mase: float
    report: EvaluationReport
    model_config: ModelConfig
    forecaster: Any = None


@dataclass(frozen=True)
class SelectionResult:
    """Complete outcome of the D-004 warm-up selection sweep."""

    best_candidate: SelectionCandidateResult
    all_candidates: tuple[SelectionCandidateResult, ...]
    out_path: Path | None = None


def count_model_parameters(model_config: ModelConfig) -> int:
    """Count trainable parameters of SharedBackboneForecasterNet for the given config."""
    net = SharedBackboneForecasterNet(
        lag_window=model_config.lag_window,
        calendar_dim=CALENDAR_DIM,
        series_embed_dim=model_config.series_embed_dim,
        hidden_dims=model_config.hidden_dims,
        dropout=model_config.dropout,
        max_series_capacity=model_config.max_series_capacity,
    )
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def is_candidate_eligible(
    core_macro_mase: float,
    best_mase: float,
    relative_tolerance: float = 0.02,
) -> bool:
    """Determine whether a candidate's core_macro_mase is within relative tolerance of best_mase."""
    threshold = best_mase * (1.0 + relative_tolerance)
    return core_macro_mase <= threshold or math.isclose(core_macro_mase, threshold, rel_tol=1e-12)


def select_best_candidate(
    candidates: Sequence[SelectionCandidateResult],
    *,
    relative_tolerance: float = 0.02,
) -> SelectionCandidateResult:
    """Select winning architecture using D-004 / D-018 rules.

    Rule: Among configs within (1.0 + relative_tolerance) * best_mase (inclusive <=),
    select the candidate with the smallest parameter count. Break ties with lowest MASE.
    Raises ValueError if candidates is empty or any candidate's core_macro_mase is NaN/inf.
    """
    if not candidates:
        raise ValueError("Candidates sequence cannot be empty")

    for c in candidates:
        if math.isnan(c.core_macro_mase) or not math.isfinite(c.core_macro_mase):
            raise ValueError(f"Candidate {c.item} has invalid core_macro_mase: {c.core_macro_mase}")

    best_mase = min(c.core_macro_mase for c in candidates)

    # Use single shared eligibility helper (G2)
    eligible = [
        c
        for c in candidates
        if is_candidate_eligible(c.core_macro_mase, best_mase, relative_tolerance)
    ]

    # Primary key: smallest param count; Secondary key: lowest macro_mase
    return min(eligible, key=lambda c: (c.param_count, c.core_macro_mase))


def load_selected_model_config(path: Path) -> ModelConfig:
    """Load ModelConfig from a selection output YAML file."""
    if not path.is_file():
        raise FileNotFoundError(f"Selected model config not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if isinstance(data, dict) and "model" in data and isinstance(data["model"], dict):
        return ModelConfig(**data["model"])
    if isinstance(data, dict):
        return ModelConfig(**data)
    raise ValueError(f"Invalid selected model config YAML structure in {path}")


def run_selection(
    stream_df: pd.DataFrame,
    series_meta_df: pd.DataFrame,
    config: ProjectConfig,
    *,
    tracking_uri: str,
    out_path: Path | None = None,
    artifact_dir: Path | str | None = None,
    git_sha: str | None = None,
    git_clean: bool | None = None,
) -> SelectionResult:
    """Execute pre-registered D-004 selection sweep on warm-up data (ticks 0..260 only)."""
    val_end_tick = config.selection.val_end_tick
    val_start_tick = config.selection.val_start_tick
    selection_seed = config.selection.seed
    grid = config.selection.grid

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

    # Static baseline fits once at val_start_tick - 1 (train 0..200) and scores 201..260
    eval_cfg = config.evaluation.model_copy(update={"eval_start_tick": val_start_tick})

    candidates: list[SelectionCandidateResult] = []
    for idx, item in enumerate(grid):
        cand_model_cfg = config.model.model_copy(
            update={
                "hidden_dims": item.hidden_dims,
                "dropout": item.dropout,
                "learning_rate": item.learning_rate,
            }
        )
        param_cnt = count_model_parameters(cand_model_cfg)
        forecaster = StaticBaselineForecaster(cand_model_cfg, eval_cfg, seed=selection_seed)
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
            model_name=f"static_sel_{idx}",
        )

        core_rep = report.by_tier.get("core")
        if core_rep is None:
            raise ValueError("Core tier report missing from selection evaluation")
        mase = float(core_rep.unmasked_metrics.macro_mase)
        if math.isnan(mase) or not math.isfinite(mase):
            raise ValueError(f"Core macro MASE for candidate {item} is invalid: {mase}")

        # Safety: candidate must have fit_count >= 1 and neural_forecast_count > 0 (G2)
        fit_cnt = getattr(forecaster, "fit_count", 0)
        neural_cnt = getattr(forecaster, "neural_forecast_count", 0)
        if fit_cnt < 1 or neural_cnt <= 0:
            raise RuntimeError(
                f"Candidate {item} produced no neural forecasts "
                f"(fit_count={fit_cnt}, neural_forecast_count={neural_cnt}). "
                f"Lag window may exceed available history."
            )

        candidates.append(
            SelectionCandidateResult(
                item=item,
                param_count=param_cnt,
                core_macro_mase=mase,
                report=report,
                model_config=cand_model_cfg,
                forecaster=forecaster,
            )
        )

    best = select_best_candidate(candidates, relative_tolerance=config.selection.relative_tolerance)
    best_mase = min(c.core_macro_mase for c in candidates)

    # Log every candidate to MLflow via shared logger path (G1, G2)
    candidate_run_ids: list[str] = []
    winner_run_id: str | None = None

    for idx, cand in enumerate(candidates):
        is_winner = cand is best
        is_eligible = is_candidate_eligible(
            cand.core_macro_mase, best_mase, config.selection.relative_tolerance
        )
        cand_cfg = config.model_copy(update={"model": cand.model_config})
        run_id = log_evaluation_report(
            report=cand.report,
            forecaster=cand.forecaster,
            config=cand_cfg,
            phase="selection",
            tracking_uri=tracking_uri,
            artifact_dir=artifact_dir or getattr(config.paths, "artifacts_dir", None),
            git_sha=resolved_git_sha,
            git_clean=git_clean,
            run_name=f"candidate_{idx}",
            extra_tags={
                "eligible": "true" if is_eligible else "false",
                "selected": "true" if is_winner else "false",
            },
            extra_params={
                "param_count": str(cand.param_count),
                "candidate_index": str(idx),
                "hidden_dims": str(list(cand.item.hidden_dims)),
                "dropout": str(cand.item.dropout),
                "learning_rate": str(cand.item.learning_rate),
            },
            extra_metrics={
                "val_core_macro_mase": float(cand.core_macro_mase),
            },
        )
        candidate_run_ids.append(run_id)
        if is_winner:
            winner_run_id = run_id

    if not winner_run_id:
        raise RuntimeError("No winner run ID was produced during selection")

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model_dict: dict[str, Any] = best.model_config.model_dump()
        if isinstance(model_dict.get("hidden_dims"), tuple):
            model_dict["hidden_dims"] = list(model_dict["hidden_dims"])
        data_to_write = {
            "model": model_dict,
            "selection_metadata": {
                "seed": selection_seed,
                "param_count": best.param_count,
                "val_core_macro_mase": float(best.core_macro_mase),
                "evaluated_candidates": len(candidates),
                "mlflow_run_id": winner_run_id,
                "git_sha": resolved_git_sha,
                "candidate_run_ids": candidate_run_ids,
            },
        }
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data_to_write, f, sort_keys=False)

    return SelectionResult(
        best_candidate=best,
        all_candidates=tuple(candidates),
        out_path=out_path,
    )
