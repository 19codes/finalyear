"""Tests for standardized MLflow tracking, artifacts, and safety assertions."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from mlflow import MlflowClient

from driftcl.config import (
    ProjectConfig,
)
from driftcl.evaluation.harness import (
    CohortMetrics,
    EvaluationReport,
    MaskedSeriesInfo,
    StreamForecastResult,
    TierReport,
)
from driftcl.evaluation.mlflow_logger import (
    flatten_config,
    format_forecasts_df_for_parquet,
    log_evaluation_report,
    reconstruct_forecasts_df_from_parquet,
)


# 1. Config flattening
def test_flatten_config() -> None:
    nested = {
        "model": {"hidden_dims": (32, 16), "lr": 0.001},
        "data": {"granularity": "business_day"},
        "seed": 42,
        "empty": None,
    }
    flattened = flatten_config(nested)
    assert flattened["model.hidden_dims"] == "[32, 16]"
    assert flattened["model.lr"] == "0.001"
    assert flattened["data.granularity"] == "business_day"
    assert flattened["seed"] == "42"
    assert flattened["empty"] == "null"


# 2. forecasts.parquet split into category and warehouse with round-trip reconstruction
def test_forecasts_parquet_split_and_roundtrip(tmp_path: Path) -> None:
    original_df = pd.DataFrame(
        {
            "tick": [10, 11],
            "date": pd.to_datetime(["2012-01-16", "2012-01-17"]),
            "series": [("Cat_A", "W1"), ("Cat_B", "W2")],
            "y_true": [15.0, 25.0],
            "y_pred": [14.5, 26.0],
            "scored": [True, True],
        }
    )
    formatted_df = format_forecasts_df_for_parquet(original_df)
    assert "series" not in formatted_df.columns
    assert "category" in formatted_df.columns
    assert "warehouse" in formatted_df.columns
    assert list(formatted_df["category"]) == ["Cat_A", "Cat_B"]
    assert list(formatted_df["warehouse"]) == ["W1", "W2"]

    parquet_path = tmp_path / "forecasts.parquet"
    formatted_df.to_parquet(parquet_path, index=False)

    # Inspect schema with pyarrow
    table = pq.read_table(parquet_path)
    assert "category" in table.column_names
    assert "warehouse" in table.column_names
    assert "series" not in table.column_names

    reconstructed_df = reconstruct_forecasts_df_from_parquet(parquet_path)
    assert "series" in reconstructed_df.columns
    assert list(reconstructed_df["series"]) == [("Cat_A", "W1"), ("Cat_B", "W2")]
    assert original_df.equals(reconstructed_df)


def _build_dummy_report(
    fit_count: int = 1,
    distinct_metrics: bool = False,
) -> tuple[EvaluationReport, Any, ProjectConfig]:
    if distinct_metrics:
        unmasked_cohort = CohortMetrics(
            selected_tiers=("core",),
            n_series_input=41,
            n_series_in_cohort=41,
            n_series_outside_cohort=0,
            n_series_valid_mae=41,
            n_series_valid_wape=41,
            n_series_valid_mase=41,
            n_series_excluded=0,
            n_wape_excluded=0,
            n_mase_excluded=0,
            macro_mae=1.11,
            pooled_mae=1.22,
            macro_rmse=2.33,
            pooled_rmse=2.44,
            pooled_wape=0.155,
            macro_wape=0.166,
            macro_mase=0.911,
            macro_mase_median=0.922,
            series_exclusion_counts={},
            wape_exclusion_counts={},
            mase_exclusion_counts={},
            per_series=(),
        )
        masked_cohort = CohortMetrics(
            selected_tiers=("core",),
            n_series_input=41,
            n_series_in_cohort=41,
            n_series_outside_cohort=0,
            n_series_valid_mae=41,
            n_series_valid_wape=41,
            n_series_valid_mase=41,
            n_series_excluded=0,
            n_wape_excluded=0,
            n_mase_excluded=0,
            macro_mae=3.11,
            pooled_mae=3.22,
            macro_rmse=4.33,
            pooled_rmse=4.44,
            pooled_wape=0.355,
            macro_wape=0.366,
            macro_mase=0.811,
            macro_mase_median=0.822,
            series_exclusion_counts={},
            wape_exclusion_counts={},
            mase_exclusion_counts={},
            per_series=(),
        )
    else:
        unmasked_cohort = CohortMetrics(
            selected_tiers=("core",),
            n_series_input=1,
            n_series_in_cohort=1,
            n_series_outside_cohort=0,
            n_series_valid_mae=1,
            n_series_valid_wape=1,
            n_series_valid_mase=1,
            n_series_excluded=0,
            n_wape_excluded=0,
            n_mase_excluded=0,
            macro_mae=2.0,
            pooled_mae=2.0,
            macro_rmse=2.5,
            pooled_rmse=2.5,
            pooled_wape=0.15,
            macro_wape=0.15,
            macro_mase=0.95,
            macro_mase_median=0.95,
            series_exclusion_counts={},
            wape_exclusion_counts={},
            mase_exclusion_counts={},
            per_series=(),
        )
        masked_cohort = unmasked_cohort

    tier_rep = TierReport(
        tier="core",
        unmasked_inputs=(),
        unmasked_metrics=unmasked_cohort,
        masked_inputs=(),
        masked_metrics=masked_cohort,
    )
    fcasts_df = pd.DataFrame(
        {
            "tick": [10],
            "date": pd.to_datetime(["2012-01-16"]),
            "series": [("Cat_A", "W1")],
            "y_true": [10.0],
            "y_pred": [9.0],
            "scored": [True],
        }
    )
    f_res = StreamForecastResult(
        model_name="test_model",
        eval_start_tick=10,
        n_ticks=1,
        forecasts=fcasts_df,
        issued_forecasts=(),
        history_by_series={("Cat_A", "W1"): np.array([10.0])},
        first_seen_tick={("Cat_A", "W1"): 0},
        canonical_hash="abcd1234efgh5678",
    )
    masked_info = MaskedSeriesInfo(
        series_id=("Cat_A", "W1"),
        tier="core",
        last_date=cast(pd.Timestamp, pd.Timestamp("2012-12-31")),
        trailing_zero_days=0,
        masked_eval_ticks=1,
        fully_excluded=False,
    )
    rep = EvaluationReport(
        forecast_result=f_res,
        primary_tier="core",
        by_tier={"core": tier_rep},
        masked_series=(masked_info,),
        meta_series_not_streamed=(),
    )
    forecaster = MagicMock()
    forecaster.name = "mock_forecaster"
    forecaster.seed = 42
    forecaster.fit_count = fit_count

    project_cfg = ProjectConfig()
    return rep, forecaster, project_cfg


# 3. Experiment names, phase tag, and metrics
def test_mlflow_logger_experiment_and_phase_tag(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    rep, forecaster, cfg = _build_dummy_report(fit_count=1)

    # Phase = selection
    run_id_sel = log_evaluation_report(
        rep,
        forecaster,
        cfg,
        phase="selection",
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
        git_sha="git_sha_sel_123",
    )
    client = MlflowClient(tracking_uri=tracking_uri)
    run_sel = client.get_run(run_id_sel)
    exp_sel = client.get_experiment(run_sel.info.experiment_id)
    assert exp_sel.name == "driftcl-selection"
    assert run_sel.data.tags["phase"] == "selection"
    assert run_sel.data.tags["git_sha"] == "git_sha_sel_123"

    # Phase = evaluation
    dummy_yaml = tmp_path / "selected_model.yaml"
    dummy_yaml.write_text("model: {}\n", encoding="utf-8")
    expected_sha256 = hashlib.sha256(dummy_yaml.read_bytes()).hexdigest()

    run_id_eval = log_evaluation_report(
        rep,
        forecaster,
        cfg,
        phase="evaluation",
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
        git_sha="git_sha_eval_456",
        selected_model_path=dummy_yaml,
        fit_time_seconds=1.23,
        eval_time_seconds=4.56,
    )
    run_eval = client.get_run(run_id_eval)
    exp_eval = client.get_experiment(run_eval.info.experiment_id)
    assert exp_eval.name == "driftcl-evaluation"
    assert run_eval.data.tags["phase"] == "evaluation"
    assert run_eval.data.tags["git_sha"] == "git_sha_eval_456"
    assert run_eval.data.params["selected_model_sha256"] == expected_sha256
    assert run_eval.data.params["canonical_hash"] == "abcd1234efgh5678"
    assert run_eval.data.metrics["unmasked_core_macro_mase"] == pytest.approx(0.95)
    assert run_eval.data.metrics["masked_core_macro_mase"] == pytest.approx(0.95)
    assert run_eval.data.metrics["fit_count"] == 1
    assert run_eval.data.metrics["fit_time_seconds"] == pytest.approx(1.23)
    assert run_eval.data.metrics["eval_time_seconds"] == pytest.approx(4.56)

    # Verify artifacts exist
    artifacts = [a.path for a in client.list_artifacts(run_id_eval)]
    assert "forecasts.parquet" in artifacts
    assert "masked_series.json" in artifacts
    assert "resolved_config.yaml" in artifacts


# 4. Safety assertion: fit_count >= 1
def test_mlflow_logger_safety_asserts_fit_count_positive(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    rep, forecaster, cfg = _build_dummy_report(fit_count=0)

    with pytest.raises(AssertionError, match="fit_count"):
        log_evaluation_report(
            rep,
            forecaster,
            cfg,
            phase="evaluation",
            tracking_uri=tracking_uri,
            artifact_dir=tmp_path / "artifacts",
        )


# 5. Logger honours custom artifact_dir
def test_mlflow_logger_honours_artifact_dir(tmp_path: Path) -> None:
    custom_art_dir = tmp_path / "my_custom_artifacts"
    tracking_uri = f"sqlite:///{tmp_path / 'art_test_mlflow.db'}"
    rep, forecaster, cfg = _build_dummy_report(fit_count=1)

    run_id = log_evaluation_report(
        rep,
        forecaster,
        cfg,
        phase="evaluation",
        tracking_uri=tracking_uri,
        artifact_dir=custom_art_dir,
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    # Check that artifact URI references custom_art_dir
    art_uri = run.info.artifact_uri or ""
    assert custom_art_dir.name in art_uri or custom_art_dir.exists()
    # Check that files actually land in custom_art_dir
    found_parquets = list(custom_art_dir.rglob("forecasts.parquet"))
    assert len(found_parquets) >= 1, f"forecasts.parquet not found in {custom_art_dir}"


# 6. Logger logs git_clean and forecast coverage metrics
def test_mlflow_logger_logs_git_clean_and_coverage_metrics(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'cov_mlflow.db'}"
    rep, forecaster, cfg = _build_dummy_report(fit_count=1)
    forecaster.neural_forecast_count = 80
    forecaster.fallback_forecast_count = 20

    run_id = log_evaluation_report(
        rep,
        forecaster,
        cfg,
        phase="evaluation",
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
        git_clean=True,
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    assert run.data.tags.get("git_clean") == "true"
    assert run.data.metrics.get("neural_forecast_count") == pytest.approx(80.0)
    assert run.data.metrics.get("fallback_forecast_count") == pytest.approx(20.0)
    assert run.data.metrics.get("neural_forecast_share") == pytest.approx(0.8)


# 7. Logger logs all distinct metrics and keys correctly (G4)
def test_mlflow_logger_logs_distinct_values_and_correct_keys(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'distinct_mlflow.db'}"
    rep, forecaster, cfg = _build_dummy_report(fit_count=3, distinct_metrics=True)
    forecaster.seed = 99

    run_id = log_evaluation_report(
        rep,
        forecaster,
        cfg,
        phase="evaluation",
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)

    # Seed param and series count checks
    assert run.data.params.get("seed") == "99"
    assert run.data.metrics.get("unmasked_core_series_count") == pytest.approx(41.0)
    assert run.data.metrics.get("masked_core_series_count") == pytest.approx(41.0)

    # Unmasked metrics match exact distinct values
    assert run.data.metrics.get("unmasked_core_macro_mae") == pytest.approx(1.11)
    assert run.data.metrics.get("unmasked_core_pooled_mae") == pytest.approx(1.22)
    assert run.data.metrics.get("unmasked_core_macro_rmse") == pytest.approx(2.33)
    assert run.data.metrics.get("unmasked_core_pooled_rmse") == pytest.approx(2.44)
    assert run.data.metrics.get("unmasked_core_pooled_wape") == pytest.approx(0.155)
    assert run.data.metrics.get("unmasked_core_macro_wape") == pytest.approx(0.166)
    assert run.data.metrics.get("unmasked_core_macro_mase") == pytest.approx(0.911)
    assert run.data.metrics.get("unmasked_core_macro_mase_median") == pytest.approx(0.922)

    # Masked metrics match exact distinct values
    assert run.data.metrics.get("masked_core_macro_mae") == pytest.approx(3.11)
    assert run.data.metrics.get("masked_core_pooled_mae") == pytest.approx(3.22)
    assert run.data.metrics.get("masked_core_macro_rmse") == pytest.approx(4.33)
    assert run.data.metrics.get("masked_core_pooled_rmse") == pytest.approx(4.44)
    assert run.data.metrics.get("masked_core_pooled_wape") == pytest.approx(0.355)
    assert run.data.metrics.get("masked_core_macro_wape") == pytest.approx(0.366)
    assert run.data.metrics.get("masked_core_macro_mase") == pytest.approx(0.811)
    assert run.data.metrics.get("masked_core_macro_mase_median") == pytest.approx(0.822)


# 8. Logger supports extra tags, params, and metrics (G2)
def test_mlflow_logger_extra_tags_params_metrics(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'extra_mlflow.db'}"
    rep, forecaster, cfg = _build_dummy_report(fit_count=1)

    run_id = log_evaluation_report(
        rep,
        forecaster,
        cfg,
        phase="selection",
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
        extra_tags={"eligible": "true", "selected": "false"},
        extra_params={"param_count": "5000", "candidate_index": "2"},
        extra_metrics={"val_core_macro_mase": 0.85},
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    assert run.data.tags.get("eligible") == "true"
    assert run.data.tags.get("selected") == "false"
    assert run.data.params.get("param_count") == "5000"
    assert run.data.params.get("candidate_index") == "2"
    assert run.data.metrics.get("val_core_macro_mase") == pytest.approx(0.85)


# 9. Artifact fallback when artifact_dir is omitted (H4)
def test_mlflow_logger_artifact_fallback_to_db_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(cwd_dir)

    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    db_file = db_dir / "x.db"
    tracking_uri = f"sqlite:///{db_file}"

    rep, forecaster, cfg = _build_dummy_report(fit_count=1)

    run_id = log_evaluation_report(
        rep,
        forecaster,
        cfg,
        phase="evaluation",
        tracking_uri=tracking_uri,
        # artifact_dir omitted
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    expected_artifact_base = (db_dir / "mlartifacts").resolve().as_uri()
    assert run.info.artifact_uri is not None
    assert run.info.artifact_uri.startswith(expected_artifact_base)
    assert not (cwd_dir / "mlartifacts").exists()
