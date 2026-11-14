"""Standardized MLflow tracking, artifacts, and safety assertions (D-004, D-005, D-018)."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient

from driftcl.config import ProjectConfig
from driftcl.evaluation.harness import EvaluationReport, MaskedSeriesInfo


def flatten_config(d: Mapping[str, Any], prefix: str = "", max_len: int = 250) -> dict[str, str]:
    """Recursively flatten nested configuration into dot-delimited string key-value pairs."""
    items: dict[str, str] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            items.update(flatten_config(v, key, max_len=max_len))
        elif isinstance(v, (list, tuple)):
            items[key] = str(list(v))[:max_len]
        elif v is None:
            items[key] = "null"
        elif isinstance(v, bool):
            items[key] = "true" if v else "false"
        else:
            items[key] = str(v)[:max_len]
    return items


def format_forecasts_df_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Split series tuple `(category, warehouse)` into separate columns for parquet storage."""
    out = df.copy()
    if "series" in out.columns:
        series_col = out["series"]
        out["category"] = [s[0] for s in series_col]
        out["warehouse"] = [s[1] for s in series_col]
        out = out.drop(columns=["series"])
        # Reorder columns standardly if present
        cols = [
            c
            for c in ["tick", "date", "category", "warehouse", "y_true", "y_pred", "scored"]
            if c in out.columns
        ]
        extra_cols = [c for c in out.columns if c not in cols]
        out = cast(pd.DataFrame, out[cols + extra_cols])
    return out


def reconstruct_forecasts_df_from_parquet(path: Path | str) -> pd.DataFrame:
    """Read parquet forecasts and reconstruct the `series` tuple column."""
    df = pd.read_parquet(path)
    if "category" in df.columns and "warehouse" in df.columns and "series" not in df.columns:
        df["series"] = list(zip(df["category"], df["warehouse"], strict=True))
        df = df.drop(columns=["category", "warehouse"])
        cols = [
            c for c in ["tick", "date", "series", "y_true", "y_pred", "scored"] if c in df.columns
        ]
        extra_cols = [c for c in df.columns if c not in cols]
        df = cast(pd.DataFrame, df[cols + extra_cols])
    return df


def _serialize_masked_series(masked_series: tuple[MaskedSeriesInfo, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in masked_series:
        rows.append(
            {
                "category": m.series_id[0],
                "warehouse": m.series_id[1],
                "tier": m.tier,
                "last_date": m.last_date.strftime("%Y-%m-%d"),
                "trailing_zero_days": m.trailing_zero_days,
                "masked_eval_ticks": m.masked_eval_ticks,
                "fully_excluded": m.fully_excluded,
            }
        )
    return rows


def _log_params_chunked(params: dict[str, str], chunk_size: int = 100) -> None:
    items = list(params.items())
    for i in range(0, len(items), chunk_size):
        chunk = dict(items[i : i + chunk_size])
        mlflow.log_params(chunk)


def log_evaluation_report(
    report: EvaluationReport,
    forecaster: Any,
    config: ProjectConfig,
    *,
    phase: Literal["selection", "evaluation"] = "evaluation",
    tracking_uri: str | None = None,
    artifact_dir: Path | str | None = None,
    git_sha: str | None = None,
    git_clean: bool | None = None,
    selected_model_path: Path | str | None = None,
    fit_time_seconds: float | None = None,
    eval_time_seconds: float | None = None,
    run_name: str | None = None,
    extra_tags: dict[str, str] | None = None,
    extra_params: dict[str, str] | None = None,
    extra_metrics: dict[str, float] | None = None,
) -> str:
    """Log an EvaluationReport and associated run metadata to MLflow."""
    fit_count = getattr(forecaster, "fit_count", None)
    if fit_count is not None and fit_count < 1:
        raise AssertionError(
            f"Safety assertion failed: forecaster.fit_count ({fit_count}) must be >= 1"
        )

    uri = tracking_uri or config.paths.mlflow_uri
    mlflow.set_tracking_uri(uri)

    experiment_name = "driftcl-selection" if phase == "selection" else "driftcl-evaluation"
    client = MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        if artifact_dir is not None:
            art_dir_path = Path(artifact_dir)
        elif uri.startswith("sqlite:///"):
            raw_path = uri.removeprefix("sqlite:///")
            db_path = Path(raw_path)
            art_dir_path = db_path.parent / "mlartifacts"
        elif uri.startswith("file:"):
            raw_path = uri.removeprefix("file:///")
            art_dir_path = Path(raw_path) / "mlartifacts"
        else:
            art_dir_path = Path(getattr(config.paths, "artifacts_dir", "./mlartifacts"))
        art_loc = art_dir_path.resolve().as_uri()
        exp_id = client.create_experiment(experiment_name, artifact_location=art_loc)
    else:
        exp_id = exp.experiment_id

    model_name = getattr(forecaster, "name", report.forecast_result.model_name)
    seed = getattr(forecaster, "seed", config.seed)

    with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
        # 1. Tags
        mlflow.set_tag("phase", phase)
        mlflow.set_tag("model", model_name)
        if git_sha is not None:
            mlflow.set_tag("git_sha", git_sha)
        if git_clean is not None:
            mlflow.set_tag("git_clean", "true" if git_clean else "false")
        if extra_tags:
            for tag_k, tag_v in extra_tags.items():
                mlflow.set_tag(tag_k, tag_v)

        # 2. Params
        all_params = flatten_config(config.model_dump(mode="json"))
        all_params["seed"] = str(seed)
        all_params["model_name"] = str(model_name)
        all_params["canonical_hash"] = str(report.forecast_result.canonical_hash)

        # Log net_param_count if forecaster has net with count_parameters
        if (
            hasattr(forecaster, "net")
            and forecaster.net is not None
            and hasattr(forecaster.net, "count_parameters")
        ):
            all_params["net_param_count"] = str(forecaster.net.count_parameters())

        if phase == "evaluation" and selected_model_path is not None:
            sel_path = Path(selected_model_path)
            if sel_path.is_file():
                sha256 = hashlib.sha256(sel_path.read_bytes()).hexdigest()
                all_params["selected_model_sha256"] = sha256

        if extra_params:
            for p_k, p_v in extra_params.items():
                all_params[p_k] = str(p_v)

        _log_params_chunked(all_params)

        # 3. Metrics
        metrics: dict[str, float] = {}
        if fit_count is not None:
            metrics["fit_count"] = float(fit_count)
        if fit_time_seconds is not None:
            metrics["fit_time_seconds"] = float(fit_time_seconds)
        if eval_time_seconds is not None:
            metrics["eval_time_seconds"] = float(eval_time_seconds)
        if fit_time_seconds is not None and eval_time_seconds is not None:
            metrics["total_time_seconds"] = float(fit_time_seconds + eval_time_seconds)

        # Coverage counters metrics (F4)
        neural_count = getattr(forecaster, "neural_forecast_count", None)
        fallback_count = getattr(forecaster, "fallback_forecast_count", None)
        if isinstance(neural_count, (int, float)) and isinstance(fallback_count, (int, float)):
            metrics["neural_forecast_count"] = float(neural_count)
            metrics["fallback_forecast_count"] = float(fallback_count)
            total_eval = neural_count + fallback_count
            share = (neural_count / total_eval) if total_eval > 0 else 0.0
            metrics["neural_forecast_share"] = float(share)

        for tier, tier_rep in report.by_tier.items():
            unm = tier_rep.unmasked_metrics
            metrics[f"unmasked_{tier}_macro_mae"] = float(unm.macro_mae)
            metrics[f"unmasked_{tier}_pooled_mae"] = float(unm.pooled_mae)
            metrics[f"unmasked_{tier}_macro_rmse"] = float(unm.macro_rmse)
            metrics[f"unmasked_{tier}_pooled_rmse"] = float(unm.pooled_rmse)
            metrics[f"unmasked_{tier}_pooled_wape"] = float(unm.pooled_wape)
            metrics[f"unmasked_{tier}_macro_wape"] = float(unm.macro_wape)
            metrics[f"unmasked_{tier}_macro_mase"] = float(unm.macro_mase)
            metrics[f"unmasked_{tier}_macro_mase_median"] = float(unm.macro_mase_median)
            metrics[f"unmasked_{tier}_series_count"] = float(unm.n_series_in_cohort)

            msk = tier_rep.masked_metrics
            metrics[f"masked_{tier}_macro_mae"] = float(msk.macro_mae)
            metrics[f"masked_{tier}_pooled_mae"] = float(msk.pooled_mae)
            metrics[f"masked_{tier}_macro_rmse"] = float(msk.macro_rmse)
            metrics[f"masked_{tier}_pooled_rmse"] = float(msk.pooled_rmse)
            metrics[f"masked_{tier}_pooled_wape"] = float(msk.pooled_wape)
            metrics[f"masked_{tier}_macro_wape"] = float(msk.macro_wape)
            metrics[f"masked_{tier}_macro_mase"] = float(msk.macro_mase)
            metrics[f"masked_{tier}_macro_mase_median"] = float(msk.macro_mase_median)
            metrics[f"masked_{tier}_series_count"] = float(msk.n_series_in_cohort)

        if extra_metrics:
            for m_k, m_v in extra_metrics.items():
                metrics[m_k] = float(m_v)

        mlflow.log_metrics(metrics)

        # 4. Artifacts
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_p = Path(tmp_dir)

            # forecasts.parquet
            parquet_df = format_forecasts_df_for_parquet(report.forecast_result.forecasts)
            parquet_path = tmp_p / "forecasts.parquet"
            parquet_df.to_parquet(parquet_path, index=False)
            mlflow.log_artifact(str(parquet_path))

            # masked_series.json
            masked_path = tmp_p / "masked_series.json"
            with open(masked_path, "w", encoding="utf-8") as f:
                json.dump(_serialize_masked_series(report.masked_series), f, indent=2)
            mlflow.log_artifact(str(masked_path))

            # resolved_config.yaml
            config_path = tmp_p / "resolved_config.yaml"
            with open(config_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(config.model_dump(mode="json"), f, sort_keys=False)
            mlflow.log_artifact(str(config_path))

        return run.info.run_id
