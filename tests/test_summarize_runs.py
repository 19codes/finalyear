"""Tests for scripts/summarize_runs.py MLflow run aggregation and markdown table formatting."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pytest
from scripts.summarize_runs import main, summarize_evaluation_runs


def _init_experiment(tracking_uri: str, tmp_path: Path) -> str:
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("driftcl-evaluation")
    if exp is None:
        art_dir = tmp_path / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        return client.create_experiment(
            "driftcl-evaluation",
            artifact_location=art_dir.resolve().as_uri(),
        )
    return exp.experiment_id


def test_summarize_runs_empty_db(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'empty_mlflow.db'}"
    summary = summarize_evaluation_runs(tracking_uri=tracking_uri)
    assert "No evaluation runs found" in summary


def test_summarize_runs_formats_mean_std_correctly(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'test_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    # Log 2 runs for static
    with mlflow.start_run(run_name="static_42") as r1:
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.log_params({"seed": "42", "model_name": "static"})
        mlflow.log_metrics(
            {
                "unmasked_core_macro_mae": 10.0,
                "unmasked_core_pooled_rmse": 15.0,
                "unmasked_core_pooled_wape": 0.20,
                "unmasked_core_macro_mase": 1.10,
                "fit_count": 1.0,
            }
        )
        r1_id = r1.info.run_id

    with mlflow.start_run(run_name="static_43") as r2:
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.log_params({"seed": "43", "model_name": "static"})
        mlflow.log_metrics(
            {
                "unmasked_core_macro_mae": 12.0,
                "unmasked_core_pooled_rmse": 17.0,
                "unmasked_core_pooled_wape": 0.22,
                "unmasked_core_macro_mase": 1.14,
                "fit_count": 1.0,
            }
        )
        r2_id = r2.info.run_id

    # Log 1 run for persistence
    with mlflow.start_run(run_name="persistence_42") as r3:
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "persistence")
        mlflow.log_params({"seed": "42", "model_name": "persistence"})
        mlflow.log_metrics(
            {
                "unmasked_core_macro_mae": 15.0,
                "unmasked_core_pooled_rmse": 20.0,
                "unmasked_core_pooled_wape": 0.25,
                "unmasked_core_macro_mase": 1.30,
                "fit_count": 0.0,
            }
        )
        r3_id = r3.info.run_id

    summary = summarize_evaluation_runs(tracking_uri=tracking_uri)
    assert "| static |" in summary
    assert "| persistence |" in summary

    # Exact formatted row check for 2-run static case (G6)
    expected_row_prefix = (
        "| static | 2 | 42, 43 | 11.00 ± 1.41 | 16.00 ± 1.41 | 21.00 ± 1.41 | 1.1200 ± 0.0283 | 1 |"
    )
    assert expected_row_prefix in summary

    # Full run IDs check (G6: print full run ids, not 8-char prefixes)
    assert r1_id in summary
    assert r2_id in summary
    assert r3_id in summary

    # Assert run IDs appear in their model's table row (H7)
    assert "| Fits |" in summary
    assert "| Retrains |" not in summary
    static_row = [line for line in summary.splitlines() if line.startswith("| static |")][0]
    assert r1_id in static_row
    assert r2_id in static_row
    assert r3_id not in static_row

    pers_row = [line for line in summary.splitlines() if line.startswith("| persistence |")][0]
    assert r3_id in pers_row
    assert r1_id not in pers_row
    assert r2_id not in pers_row


# 3. Filters only FINISHED runs
def test_summarize_runs_filters_only_finished(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'finished_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    with mlflow.start_run(run_name="failed_run") as r_fail:
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.log_params({"seed": "42", "model_name": "static"})
        mlflow.log_metrics({"unmasked_core_macro_mae": 99.0})
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    client.set_terminated(r_fail.info.run_id, status="FAILED")

    with mlflow.start_run(run_name="finished_run") as r_fin:
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.log_params({"seed": "42", "model_name": "static"})
        mlflow.log_metrics(
            {
                "unmasked_core_macro_mae": 10.0,
                "unmasked_core_pooled_rmse": 15.0,
                "unmasked_core_pooled_wape": 0.20,
                "unmasked_core_macro_mase": 1.10,
                "fit_count": 1.0,
            }
        )

    summary = summarize_evaluation_runs(tracking_uri=tracking_uri)
    assert r_fin.info.run_id in summary
    assert r_fail.info.run_id not in summary


# 4. Duplicate seeds detection
def test_summarize_runs_detects_duplicate_seeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'dup_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    for i in range(2):
        with mlflow.start_run(run_name=f"static_dup_{i}"):
            mlflow.set_tag("phase", "evaluation")
            mlflow.set_tag("model", "static")
            mlflow.log_params({"seed": "42", "model_name": "static"})
            mlflow.log_metrics({"unmasked_core_macro_mae": 10.0})

    with pytest.raises(ValueError, match="Duplicate seed"):
        summarize_evaluation_runs(tracking_uri=tracking_uri)

    ret = main(["--tracking-uri", tracking_uri])
    assert ret != 0
    captured = capsys.readouterr()
    assert "WARNING" in captured.out or "WARNING" in captured.err


# 5. Differing git_sha detection
def test_summarize_runs_detects_differing_git_sha(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'git_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    # Within one model: differing git_sha raises ValueError (G6)
    with mlflow.start_run(run_name="static_sha1"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.set_tag("git_sha", "sha_one")
        mlflow.log_params({"seed": "42", "model_name": "static"})
        mlflow.log_metrics({"unmasked_core_macro_mae": 10.0})

    with mlflow.start_run(run_name="static_sha2"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.set_tag("git_sha", "sha_two")
        mlflow.log_params({"seed": "43", "model_name": "static"})
        mlflow.log_metrics({"unmasked_core_macro_mae": 10.0})

    with pytest.raises(ValueError, match="git_sha"):
        summarize_evaluation_runs(tracking_uri=tracking_uri)

    ret = main(["--tracking-uri", tracking_uri])
    assert ret != 0
    captured = capsys.readouterr()
    assert "WARNING" in captured.out or "WARNING" in captured.err


# 5b. Differing git_sha across different models is a printed NOTE, not an error (G6)
def test_summarize_runs_differing_git_sha_across_models_prints_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'git_note_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    with mlflow.start_run(run_name="static_run"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.set_tag("git_sha", "sha_static_commit")
        mlflow.log_params(
            {"seed": "42", "model_name": "static", "selected_model_sha256": "same_hash"}
        )
        mlflow.log_metrics({"unmasked_core_macro_mae": 10.0})

    with mlflow.start_run(run_name="persistence_run"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "persistence")
        mlflow.set_tag("git_sha", "sha_pers_commit")
        mlflow.log_params(
            {"seed": "42", "model_name": "persistence", "selected_model_sha256": "same_hash"}
        )
        mlflow.log_metrics({"unmasked_core_macro_mae": 12.0})

    # Across models, differing git_sha does NOT raise error
    summary = summarize_evaluation_runs(tracking_uri=tracking_uri)
    captured = capsys.readouterr()
    assert "NOTE" in captured.out or "NOTE" in captured.err
    assert "sha_static_commit" in (captured.out + captured.err)
    assert "sha_pers_commit" in (captured.out + captured.err)
    assert "| static |" in summary
    assert "| persistence |" in summary


# 6. Differing selected_model_sha256 detection across models (G6)
def test_summarize_runs_detects_differing_selected_model_sha256(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'model_sha_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    with mlflow.start_run(run_name="static_m1"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.log_params(
            {
                "seed": "42",
                "model_name": "static",
                "selected_model_sha256": "hash_aaa",
            }
        )
        mlflow.log_metrics({"unmasked_core_macro_mae": 10.0})

    with mlflow.start_run(run_name="full_retrain_m2"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "full-retrain")
        mlflow.log_params(
            {
                "seed": "42",
                "model_name": "full-retrain",
                "selected_model_sha256": "hash_bbb",
            }
        )
        mlflow.log_metrics({"unmasked_core_macro_mae": 10.0})

    # selected_model_sha256 must be identical across ALL models (error)
    with pytest.raises(ValueError, match="selected_model_sha256"):
        summarize_evaluation_runs(tracking_uri=tracking_uri)

    ret = main(["--tracking-uri", tracking_uri])
    assert ret != 0
    captured = capsys.readouterr()
    assert "WARNING" in captured.out or "WARNING" in captured.err


# 7. Displays n_runs, column labels, and missing core count -> N/A (G6)
def test_summarize_runs_displays_n_runs_column_labels_and_core_count(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'cols_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    # (a) When unmasked_core_series_count is logged
    with mlflow.start_run(run_name="static_42"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.log_params({"seed": "42", "model_name": "static"})
        mlflow.log_metrics(
            {
                "unmasked_core_macro_mae": 10.0,
                "unmasked_core_pooled_rmse": 15.0,
                "unmasked_core_pooled_wape": 0.20,
                "unmasked_core_macro_mase": 1.10,
                "unmasked_core_series_count": 10.0,
                "fit_count": 1.0,
            }
        )

    summary = summarize_evaluation_runs(tracking_uri=tracking_uri)
    assert "Core Tier — 10 Series" in summary
    assert "Macro-MAE" in summary
    assert "Pooled RMSE" in summary
    assert "Pooled WAPE (%)" in summary
    assert "Macro-MASE" in summary
    assert "N Runs" in summary

    # (b) Missing core series count -> N/A (no hard-coded 41)
    tracking_uri_na = f"sqlite:///{tmp_path / 'na_mlflow.db'}"
    _init_experiment(tracking_uri_na, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")
    with mlflow.start_run(run_name="static_na"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.log_params({"seed": "42", "model_name": "static"})
        mlflow.log_metrics({"unmasked_core_macro_mae": 10.0})

    summary_na = summarize_evaluation_runs(tracking_uri=tracking_uri_na)
    assert "Core Tier — N/A Series" in summary_na


# 9. Model ordering: canonical order regardless of insertion order (H7)
def test_summarize_runs_canonical_model_ordering(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'order_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    # Insert runs in reverse/scrambled order
    scrambled_models = [
        "static",
        "persistence",
        "naive-retrain",
        "seasonal-naive",
        "full-retrain",
    ]
    for model_name in scrambled_models:
        with mlflow.start_run(run_name=f"{model_name}_run"):
            mlflow.set_tag("phase", "evaluation")
            mlflow.set_tag("model", model_name)
            mlflow.log_params(
                {
                    "seed": "42",
                    "model_name": model_name,
                    "selected_model_sha256": "same_hash",
                }
            )
            mlflow.log_metrics({"unmasked_core_macro_mae": 1.0, "fit_count": 1.0})

    summary = summarize_evaluation_runs(tracking_uri=tracking_uri)
    lines = [
        line
        for line in summary.splitlines()
        if line.startswith("|") and not line.startswith("| Model") and not line.startswith("|---")
    ]
    row_models = [line.split("|")[1].strip() for line in lines]
    assert row_models == [
        "persistence",
        "seasonal-naive",
        "static",
        "full-retrain",
        "naive-retrain",
    ]


def test_summarize_runs_detects_differing_selected_lightgbm_sha256(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'lgbm_sha_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    with mlflow.start_run(run_name="lightgbm_42"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "lightgbm")
        mlflow.log_params(
            {
                "seed": "42",
                "model_name": "lightgbm",
                "selected_model_sha256": "same_model_hash",
                "selected_lightgbm_sha256": "lgbm_aaa",
            }
        )
        mlflow.log_metrics({"unmasked_core_macro_mae": 10.0})

    with mlflow.start_run(run_name="lightgbm_43"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "lightgbm")
        mlflow.log_params(
            {
                "seed": "43",
                "model_name": "lightgbm",
                "selected_model_sha256": "same_model_hash",
                "selected_lightgbm_sha256": "lgbm_bbb",
            }
        )
        mlflow.log_metrics({"unmasked_core_macro_mae": 10.0})

    with pytest.raises(ValueError, match="selected_lightgbm_sha256"):
        summarize_evaluation_runs(tracking_uri=tracking_uri)

    res_no_raise = summarize_evaluation_runs(tracking_uri=tracking_uri, raise_on_error=False)
    assert "selected_lightgbm_sha256" in res_no_raise
    assert "WARNING" in res_no_raise

    ret = main(["--tracking-uri", tracking_uri])
    assert ret != 0


def test_summarize_runs_accepts_consistent_selected_lightgbm_sha256(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'lgbm_consistent_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    with mlflow.start_run(run_name="static_42"):
        mlflow.set_tag("phase", "evaluation")
        mlflow.set_tag("model", "static")
        mlflow.log_params(
            {
                "seed": "42",
                "model_name": "static",
                "selected_model_sha256": "same_model_hash",
            }
        )
        mlflow.log_metrics(
            {
                "unmasked_core_macro_mae": 10.0,
                "unmasked_core_macro_mase": 1.10,
                "fit_count": 1.0,
            }
        )

    for seed in ("42", "43"):
        with mlflow.start_run(run_name=f"lightgbm_{seed}"):
            mlflow.set_tag("phase", "evaluation")
            mlflow.set_tag("model", "lightgbm")
            mlflow.log_params(
                {
                    "seed": seed,
                    "model_name": "lightgbm",
                    "selected_model_sha256": "same_model_hash",
                    "selected_lightgbm_sha256": "lgbm_hash_123",
                }
            )
            mlflow.log_metrics(
                {
                    "unmasked_core_macro_mae": 9.0,
                    "unmasked_core_macro_mase": 0.95,
                    "fit_count": 53.0,
                }
            )

    summary = summarize_evaluation_runs(tracking_uri=tracking_uri)
    assert "| lightgbm | 2 |" in summary
    captured = capsys.readouterr()
    assert "selected_lightgbm_sha256" not in captured.err


def test_summarize_runs_orders_lightgbm_after_naive_retrain_before_unknown(
    tmp_path: Path,
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'order_lgbm_mlflow.db'}"
    _init_experiment(tracking_uri, tmp_path)
    mlflow.set_experiment("driftcl-evaluation")

    scrambled_models = [
        "lightgbm",
        "naive-retrain",
        "aaa-unknown-model",
        "static",
        "persistence",
        "full-retrain",
        "seasonal-naive",
    ]
    for model_name in scrambled_models:
        with mlflow.start_run(run_name=f"{model_name}_run"):
            mlflow.set_tag("phase", "evaluation")
            mlflow.set_tag("model", model_name)
            mlflow.log_params(
                {
                    "seed": "42",
                    "model_name": model_name,
                    "selected_model_sha256": "same_hash",
                }
            )
            mlflow.log_metrics({"unmasked_core_macro_mae": 1.0, "fit_count": 1.0})

    summary = summarize_evaluation_runs(tracking_uri=tracking_uri)
    lines = [
        line
        for line in summary.splitlines()
        if line.startswith("|") and not line.startswith("| Model") and not line.startswith("|---")
    ]
    row_models = [line.split("|")[1].strip() for line in lines]
    assert row_models == [
        "persistence",
        "seasonal-naive",
        "static",
        "full-retrain",
        "naive-retrain",
        "lightgbm",
        "aaa-unknown-model",
    ]
