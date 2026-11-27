"""Generate markdown summary tables from logged MLflow evaluation runs (D-005, D-018)."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from mlflow import MlflowClient

from driftcl.config import load_config


def _format_stat(values: list[float], precision: int = 2, is_percentage: bool = False) -> str:
    """Format a list of float values as mean ± std (or single value if n=1)."""
    if not values:
        return "N/A"
    multiplier = 100.0 if is_percentage else 1.0
    scaled = [v * multiplier for v in values]
    if len(scaled) == 1:
        return f"{scaled[0]:.{precision}f}"
    mean_val = float(np.mean(scaled))
    std_val = float(np.std(scaled, ddof=1))
    return f"{mean_val:.{precision}f} ± {std_val:.{precision}f}"


def summarize_evaluation_runs(
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "driftcl-evaluation",
    raise_on_error: bool = True,
) -> str:
    """Read MLflow runs for experiment_name and format into a Markdown summary table."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        return (
            f"No evaluation runs found: experiment '{experiment_name}' "
            f"does not exist at {tracking_uri}."
        )

    all_runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="tags.phase = 'evaluation'",
    )
    # F5: Only FINISHED runs
    runs = [r for r in all_runs if getattr(r.info, "status", None) == "FINISHED"]
    if not runs:
        return (
            f"No finished evaluation runs found with phase='evaluation' in experiment "
            f"'{experiment_name}' at {tracking_uri}."
        )

    # Core series count from unmasked_core_series_count metric (not hard-coded 41)
    core_counts = [
        int(r.data.metrics["unmasked_core_series_count"])
        for r in runs
        if "unmasked_core_series_count" in r.data.metrics
    ]
    core_count_str = str(core_counts[0]) if core_counts else "N/A"

    # Validate selected_model_sha256 across ALL models (error if differing) (G6)
    all_model_shas: set[str] = {
        val for r in runs if (val := r.data.params.get("selected_model_sha256")) is not None
    }
    if len(all_model_shas) > 1:
        msg = (
            f"WARNING: Inconsistent selected_model_sha256 detected across models: "
            f"{sorted(all_model_shas)}"
        )
        print(msg, file=sys.stderr)
        if raise_on_error:
            raise ValueError(msg)
        return msg

    # Validate selected_lightgbm_sha256 across LightGBM models (error if differing)
    all_lgbm_shas: set[str] = {
        val for r in runs if (val := r.data.params.get("selected_lightgbm_sha256")) is not None
    }
    if len(all_lgbm_shas) > 1:
        msg = (
            f"WARNING: Inconsistent selected_lightgbm_sha256 detected across models: "
            f"{sorted(all_lgbm_shas)}"
        )
        print(msg, file=sys.stderr)
        if raise_on_error:
            raise ValueError(msg)
        return msg

    # Check git_sha across all models: differing is a printed NOTE (not error) (G6)
    all_git_shas: set[str] = {val for r in runs if (val := r.data.tags.get("git_sha")) is not None}
    if len(all_git_shas) > 1:
        print(
            f"NOTE: Differing git_sha detected across models: {sorted(all_git_shas)}",
            file=sys.stderr,
        )

    # Group runs by model name
    by_model: dict[str, list[Any]] = defaultdict(list)
    for run in runs:
        model = run.data.tags.get("model") or run.data.params.get("model_name") or "unknown"
        by_model[model].append(run)

    # Validate integrity per model: duplicate seeds, differing git_sha within one model
    for model, model_runs in by_model.items():
        seeds = [str(r.data.params.get("seed", "?")) for r in model_runs]
        if len(seeds) != len(set(seeds)):
            msg = f"WARNING: Duplicate seeds detected for model '{model}': {seeds}"
            print(msg, file=sys.stderr)
            if raise_on_error:
                raise ValueError(msg)
            return msg

        git_shas = {
            r.data.tags.get("git_sha") for r in model_runs if r.data.tags.get("git_sha") is not None
        }
        if len(git_shas) > 1:
            msg = f"WARNING: Inconsistent git_sha detected for model '{model}': {sorted(git_shas)}"
            print(msg, file=sys.stderr)
            if raise_on_error:
                raise ValueError(msg)
            return msg

    # Order models logically: reference first, then static, full-retrain, naive-retrain
    canonical_order = [
        "persistence",
        "seasonal-naive",
        "static",
        "full-retrain",
        "naive-retrain",
        "lightgbm",
    ]
    sorted_models = sorted(
        by_model.keys(),
        key=lambda m: (canonical_order.index(m) if m in canonical_order else 99, m),
    )

    lines: list[str] = [
        f"### Headline Benchmark Results (Core Tier — {core_count_str} Series)",
        "",
        (
            "| Model | N Runs | Seeds | Macro-MAE | Pooled RMSE | "
            "Pooled WAPE (%) | Macro-MASE | Fits | Run IDs |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for model in sorted_models:
        model_runs = by_model[model]
        # Sort runs by seed
        model_runs.sort(key=lambda r: str(r.data.params.get("seed", "")))

        n_runs = len(model_runs)
        seeds = [str(r.data.params.get("seed", "?")) for r in model_runs]
        run_ids = [f"`{r.info.run_id}`" for r in model_runs]

        maes = [
            r.data.metrics["unmasked_core_macro_mae"]
            for r in model_runs
            if "unmasked_core_macro_mae" in r.data.metrics
        ]
        rmses = [
            r.data.metrics["unmasked_core_pooled_rmse"]
            for r in model_runs
            if "unmasked_core_pooled_rmse" in r.data.metrics
        ]
        wapes = [
            r.data.metrics["unmasked_core_pooled_wape"]
            for r in model_runs
            if "unmasked_core_pooled_wape" in r.data.metrics
        ]
        mases = [
            r.data.metrics["unmasked_core_macro_mase"]
            for r in model_runs
            if "unmasked_core_macro_mase" in r.data.metrics
        ]
        fit_counts = [
            int(r.data.metrics["fit_count"]) for r in model_runs if "fit_count" in r.data.metrics
        ]

        mae_str = _format_stat(maes, precision=2)
        rmse_str = _format_stat(rmses, precision=2)
        wape_str = _format_stat(wapes, precision=2, is_percentage=True)
        mase_str = _format_stat(mases, precision=4)
        retrain_str = str(fit_counts[0]) if fit_counts else "N/A"

        seeds_str = ", ".join(seeds)
        run_ids_str = ", ".join(run_ids)

        row = (
            f"| {model} | {n_runs} | {seeds_str} | {mae_str} | {rmse_str} | "
            f"{wape_str} | {mase_str} | {retrain_str} | {run_ids_str} |"
        )
        lines.append(row)

    lines.append("")
    lines.append("### Full Evaluation Run IDs")
    for model in sorted_models:
        model_runs = by_model[model]
        for r in model_runs:
            s_val = str(r.data.params.get("seed", "?"))
            lines.append(f"- {model} (seed {s_val}): `{r.info.run_id}`")

    lines.append("")
    return "\n".join(lines)


def generate_summary_tables(tracking_uri: str = "sqlite:///mlflow.db") -> str:
    """Entry point for generating summary tables."""
    return summarize_evaluation_runs(tracking_uri=tracking_uri)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize logged MLflow evaluation runs.")
    parser.add_argument("--config", type=Path, default=Path("configs/project.yaml"))
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args(argv)

    if args.tracking_uri is not None:
        uri = args.tracking_uri
    elif args.config.is_file():
        cfg = load_config(args.config)
        uri = cfg.paths.mlflow_uri
    else:
        uri = "sqlite:///mlflow.db"

    try:
        output = summarize_evaluation_runs(tracking_uri=uri)
        print(output)
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
