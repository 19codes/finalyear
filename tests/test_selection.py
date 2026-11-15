"""Tests for D-004 / D-018 warm-up model selection logic and runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pandas as pd
import pytest

from driftcl.baselines.selection import (
    SelectionCandidateResult,
    count_model_parameters,
    is_candidate_eligible,
    run_selection,
    select_best_candidate,
)
from driftcl.config import (
    DataConfig,
    EvaluationConfig,
    ModelConfig,
    ProjectConfig,
    SelectionConfig,
    SelectionConfigItem,
)
from driftcl.evaluation.harness import (
    CohortMetrics,
    EvaluationReport,
    StreamForecastResult,
    TierReport,
)


def _make_candidate(
    hidden_dims: tuple[int, ...],
    dropout: float,
    learning_rate: float,
    param_count: int,
    core_macro_mase: float,
) -> SelectionCandidateResult:
    item = SelectionConfigItem(
        hidden_dims=hidden_dims,
        dropout=dropout,
        learning_rate=learning_rate,
    )
    model_cfg = ModelConfig(
        lag_window=4,
        series_embed_dim=4,
        hidden_dims=hidden_dims,
        dropout=dropout,
        max_series_capacity=16,
        learning_rate=learning_rate,
    )
    # Minimal mock report containing the core tier macro_mase
    dummy_cohort = CohortMetrics(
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
        macro_mae=1.0,
        pooled_mae=1.0,
        macro_rmse=1.0,
        pooled_rmse=1.0,
        pooled_wape=0.1,
        macro_wape=0.1,
        macro_mase=core_macro_mase,
        macro_mase_median=core_macro_mase,
        series_exclusion_counts={},
        wape_exclusion_counts={},
        mase_exclusion_counts={},
        per_series=(),
    )
    tier_rep = TierReport(
        tier="core",
        unmasked_inputs=(),
        unmasked_metrics=dummy_cohort,
        masked_inputs=(),
        masked_metrics=dummy_cohort,
    )
    dummy_report = EvaluationReport(
        forecast_result=MagicMock(spec=StreamForecastResult),
        primary_tier="core",
        by_tier={"core": tier_rep},
        masked_series=(),
        meta_series_not_streamed=(),
    )
    return SelectionCandidateResult(
        item=item,
        param_count=param_count,
        core_macro_mase=core_macro_mase,
        report=dummy_report,
        model_config=model_cfg,
    )


# 1. Parameter counting logic
def test_count_model_parameters() -> None:
    cfg1 = ModelConfig(
        lag_window=4, series_embed_dim=4, hidden_dims=(16, 8), max_series_capacity=16
    )
    cfg2 = ModelConfig(
        lag_window=4, series_embed_dim=4, hidden_dims=(32, 16), max_series_capacity=16
    )
    p1 = count_model_parameters(cfg1)
    p2 = count_model_parameters(cfg2)
    assert p1 > 0
    assert p2 > p1


# 2. 2% tolerance rule: config within 1.02x with smaller param count wins
def test_select_best_candidate_two_percent_tolerance() -> None:
    c_best_mase = _make_candidate((64, 32), 0.0, 0.001, param_count=2000, core_macro_mase=1.00)
    c_within_tol = _make_candidate((32, 16), 0.0, 0.001, param_count=800, core_macro_mase=1.018)
    c_outside_tol = _make_candidate((16, 8), 0.0, 0.001, param_count=400, core_macro_mase=1.025)

    winner = select_best_candidate(
        [c_best_mase, c_within_tol, c_outside_tol], relative_tolerance=0.02
    )
    assert winner.item.hidden_dims == (32, 16)
    assert winner.param_count == 800


# 3. Exactly 1.02x boundary is eligible (<=)
def test_select_best_candidate_exact_boundary_tolerance_eligible() -> None:
    c_best_mase = _make_candidate((64, 32), 0.0, 0.001, param_count=2000, core_macro_mase=1.00)
    c_exact_tol = _make_candidate((32, 16), 0.0, 0.001, param_count=800, core_macro_mase=1.020000)

    winner = select_best_candidate([c_best_mase, c_exact_tol], relative_tolerance=0.02)
    assert winner.item.hidden_dims == (32, 16)
    assert winner.param_count == 800


# 4. Tie-break with equal param count chooses lowest MASE
def test_select_best_candidate_param_tie_break_by_mase() -> None:
    c1 = _make_candidate((32, 16), 0.0, 0.001, param_count=800, core_macro_mase=1.015)
    c2 = _make_candidate((32, 16), 0.1, 0.001, param_count=800, core_macro_mase=1.008)

    winner = select_best_candidate([c1, c2], relative_tolerance=0.02)
    assert winner.core_macro_mase == pytest.approx(1.008)


# 5. NaN metric raises ValueError, never silently selects
def test_select_best_candidate_nan_mase_raises() -> None:
    c_valid = _make_candidate((32, 16), 0.0, 0.001, param_count=800, core_macro_mase=1.01)
    c_nan = _make_candidate((64, 32), 0.0, 0.001, param_count=2000, core_macro_mase=float("nan"))

    with pytest.raises(ValueError, match="core_macro_mase"):
        select_best_candidate([c_valid, c_nan], relative_tolerance=0.02)


# 6. Grid size > 8 raises ValueError
def test_grid_size_limit_max_eight() -> None:
    items = tuple(
        SelectionConfigItem(hidden_dims=(16, 8), dropout=0.0, learning_rate=0.001) for _ in range(9)
    )
    with pytest.raises(ValueError, match="grid size"):
        SelectionConfig(grid=items)


def _bday(b_days: pd.DatetimeIndex, idx: int) -> pd.Timestamp:
    return cast(pd.Timestamp, b_days[idx])


def _build_warmup_stream_df(
    num_days: int = 270,
) -> tuple[pd.DataFrame, pd.DataFrame, ProjectConfig]:
    b_days = pd.date_range("2012-01-02", periods=num_days, freq="B")
    rows: list[dict[str, Any]] = []
    for t in range(num_days):
        d = _bday(b_days, t)
        rows.append(
            {
                "category": "Cat_A",
                "warehouse": "W1",
                "date": d,
                "demand": int(20 + (t % 7) * 3),
                "demand_net": int(20 + (t % 7) * 3),
            }
        )
    df = pd.DataFrame(rows)
    meta_df = pd.DataFrame(
        [
            {
                "category": "Cat_A",
                "warehouse": "W1",
                "first_date": _bday(b_days, 0),
                "last_date": _bday(b_days, num_days - 1),
                "active_days": num_days,
                "trailing_zero_days": 0,
                "tier": "core",
            }
        ]
    )
    project_cfg = ProjectConfig(
        data=DataConfig(
            window_start=_bday(b_days, 0).strftime("%Y-%m-%d"),
            window_end=_bday(b_days, num_days - 1).strftime("%Y-%m-%d"),
        ),
        evaluation=EvaluationConfig(
            eval_start_tick=261,
            min_history_days=20,
            min_eval_days=1,
            mase_seasonal_period=1,
            mase_warmup_days=30,
        ),
        model=ModelConfig(
            lag_window=3,
            series_embed_dim=4,
            hidden_dims=(16, 8),
            dropout=0.0,
            max_series_capacity=16,
            epochs=2,
            batch_size=32,
        ),
        selection=SelectionConfig(
            train_end_tick=200,
            val_start_tick=201,
            val_end_tick=260,
            seed=42,
            relative_tolerance=0.02,
            grid=(
                SelectionConfigItem(hidden_dims=(16, 8), dropout=0.0, learning_rate=0.01),
                SelectionConfigItem(hidden_dims=(32, 16), dropout=0.0, learning_rate=0.01),
            ),
        ),
    )
    return df, meta_df, project_cfg


def _snapshot_file(path: Path) -> tuple[bytes, int] | None:
    if not path.exists():
        return None
    return (path.read_bytes(), path.stat().st_mtime_ns)


# 7. run_selection writes ONLY to specified out_path and never touches configs/selected_model.yaml
def test_selection_writes_only_to_specified_out_path(tmp_path: Path) -> None:
    repo_selected_yaml = Path(__file__).resolve().parents[1] / "configs" / "selected_model.yaml"
    snapshot_before = _snapshot_file(repo_selected_yaml)

    df, meta_df, project_cfg = _build_warmup_stream_df(num_days=270)
    out_file = tmp_path / "custom_selected.yaml"
    tracking_uri = f"sqlite:///{tmp_path / 'sel_out.db'}"

    res = run_selection(
        df,
        meta_df,
        project_cfg,
        out_path=out_file,
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
    )

    snapshot_after = _snapshot_file(repo_selected_yaml)

    assert out_file.is_file(), "run_selection did not write to out_path"
    assert snapshot_after == snapshot_before, "configs/selected_model.yaml was created or touched!"
    assert res.out_path == out_file
    assert res.best_candidate is not None
    assert len(res.all_candidates) == 2


# 8. Selection is invariant to data after tick 260
def test_selection_invariance_to_post_warmup_data(tmp_path: Path) -> None:
    df_clean, meta_df, project_cfg = _build_warmup_stream_df(num_days=270)
    df_corrupted = df_clean.copy()
    b_days = pd.date_range("2012-01-02", periods=270, freq="B")
    date_260 = _bday(b_days, 260)
    mask_post_260 = pd.to_datetime(df_corrupted["date"]) > date_260
    df_corrupted.loc[mask_post_260, "demand"] = (
        df_corrupted.loc[mask_post_260, "demand"] * 1000 + 9999
    )

    out_clean = tmp_path / "clean_selected.yaml"
    out_corrupt = tmp_path / "corrupt_selected.yaml"

    res_clean = run_selection(
        df_clean,
        meta_df,
        project_cfg,
        out_path=out_clean,
        tracking_uri=f"sqlite:///{tmp_path / 'sel_clean.db'}",
        artifact_dir=tmp_path / "artifacts",
    )
    res_corrupt = run_selection(
        df_corrupted,
        meta_df,
        project_cfg,
        out_path=out_corrupt,
        tracking_uri=f"sqlite:///{tmp_path / 'sel_corrupt.db'}",
        artifact_dir=tmp_path / "artifacts",
    )

    assert res_clean.best_candidate.item == res_corrupt.best_candidate.item
    assert res_clean.best_candidate.param_count == res_corrupt.best_candidate.param_count
    assert res_clean.best_candidate.core_macro_mase == pytest.approx(
        res_corrupt.best_candidate.core_macro_mase, rel=1e-6
    )


# 9. Selection tolerance float-safe comparison on boundary imprecision
def test_select_best_candidate_float_tolerance_boundary_imprecision() -> None:
    # 0.8 * 1.02 can have representation imprecision (0.8160000000000001)
    # Candidate 2 with exactly 0.816 must be eligible via math.isclose / float-safe check
    c1 = _make_candidate(
        hidden_dims=(64, 32),
        dropout=0.1,
        learning_rate=0.001,
        param_count=10000,
        core_macro_mase=0.8,
    )
    c2 = _make_candidate(
        hidden_dims=(16, 8),
        dropout=0.1,
        learning_rate=0.001,
        param_count=2000,
        core_macro_mase=0.816,
    )
    selected = select_best_candidate([c1, c2], relative_tolerance=0.02)
    assert selected.item == c2.item
    assert selected.param_count == 2000


# 10. run_selection logs every candidate to MLflow when tracking_uri is provided
def test_run_selection_mlflow_logging(tmp_path: Path) -> None:
    from mlflow import MlflowClient

    df, meta_df, project_cfg = _build_warmup_stream_df(num_days=270)
    tracking_uri = f"sqlite:///{tmp_path / 'selection_mlflow.db'}"
    out_yaml = tmp_path / "logged_selected.yaml"

    res = run_selection(
        df,
        meta_df,
        project_cfg,
        out_path=out_yaml,
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("driftcl-selection")
    assert exp is not None, "driftcl-selection experiment was not created"

    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == len(project_cfg.selection.grid)
    assert len(runs) == 2

    # Check phase tag
    for r in runs:
        assert r.data.tags.get("phase") == "selection"
        assert "git_sha" in r.data.tags
        assert "eligible" in r.data.tags
        assert "hidden_dims" in r.data.params
        assert "dropout" in r.data.params
        assert "learning_rate" in r.data.params
        assert "param_count" in r.data.params
        assert "candidate_index" in r.data.params
        assert "val_core_macro_mase" in r.data.metrics

    # Exactly one run selected
    selected_runs = [r for r in runs if r.data.tags.get("selected") == "true"]
    assert len(selected_runs) == 1
    winner_run = selected_runs[0]

    # Verify YAML selection_metadata
    import yaml

    with open(out_yaml, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    meta = data["selection_metadata"]
    assert meta["mlflow_run_id"] == winner_run.info.run_id
    assert "git_sha" in meta
    assert len(meta["candidate_run_ids"]) == 2
    assert winner_run.info.run_id in meta["candidate_run_ids"]

    # YAML run id exists in store and val_core_macro_mase matches
    stored_winner = client.get_run(meta["mlflow_run_id"])
    assert stored_winner is not None
    assert stored_winner.data.metrics["val_core_macro_mase"] == pytest.approx(
        meta["val_core_macro_mase"], rel=1e-6
    )
    assert meta["val_core_macro_mase"] == pytest.approx(
        res.best_candidate.core_macro_mase, rel=1e-6
    )


# 11. run_selection preserves simulator cohort from config
def test_run_selection_preserves_simulator_cohort(tmp_path: Path) -> None:
    df, meta_df, project_cfg = _build_warmup_stream_df(num_days=270)
    cfg_with_core = project_cfg.model_copy(
        update={"simulator": project_cfg.simulator.model_copy(update={"cohort": "core"})}
    )
    out_yaml = tmp_path / "cohort_selected.yaml"

    res = run_selection(
        df,
        meta_df,
        cfg_with_core,
        out_path=out_yaml,
        tracking_uri=f"sqlite:///{tmp_path / 'sel_cohort.db'}",
        artifact_dir=tmp_path / "artifacts",
    )
    assert res.best_candidate is not None


# 12. Shared eligibility helper and tag values with 3 candidates (G2)
def test_is_candidate_eligible_helper_and_tags(tmp_path: Path) -> None:
    from mlflow import MlflowClient

    best_mase = 1.0
    # Candidate 1: exact best -> eligible
    assert is_candidate_eligible(1.0, best_mase=best_mase, relative_tolerance=0.02)
    # Candidate 2: 1.019 (within 2%) -> eligible
    assert is_candidate_eligible(1.019, best_mase=best_mase, relative_tolerance=0.02)
    # Candidate 3: 1.05 (5% worse, outside 2% tolerance) -> not eligible
    assert not is_candidate_eligible(1.05, best_mase=best_mase, relative_tolerance=0.02)

    # Test MLflow logged eligible tag values with a 3-candidate grid
    df, meta_df, project_cfg = _build_warmup_stream_df(num_days=270)
    three_grid_cfg = project_cfg.model_copy(
        update={
            "selection": project_cfg.selection.model_copy(
                update={
                    "grid": (
                        SelectionConfigItem(hidden_dims=(16, 8), dropout=0.0, learning_rate=0.001),
                        SelectionConfigItem(hidden_dims=(32, 16), dropout=0.0, learning_rate=0.001),
                        SelectionConfigItem(hidden_dims=(64, 32), dropout=0.5, learning_rate=0.05),
                    ),
                    "relative_tolerance": 0.02,
                }
            )
        }
    )
    tracking_uri = f"sqlite:///{tmp_path / 'elig_mlflow.db'}"
    out_yaml = tmp_path / "elig_selected.yaml"
    run_selection(
        df,
        meta_df,
        three_grid_cfg,
        out_path=out_yaml,
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("driftcl-selection")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 3
    tags_eligible = [r.data.tags.get("eligible") for r in runs]
    assert "true" in tags_eligible
    assert set(tags_eligible).issubset({"true", "false"})


# 13. Safety assertion: candidates must have fit_count >= 1 and neural_forecast_count > 0 (G2)
def test_run_selection_safety_asserts_positive_neural_forecasts(tmp_path: Path) -> None:
    df, meta_df, project_cfg = _build_warmup_stream_df(num_days=270)
    # Set lag_window huge (e.g. 300) so no training windows can be formed before tick 200
    huge_lag_cfg = project_cfg.model_copy(
        update={
            "model": project_cfg.model.model_copy(update={"lag_window": 300}),
            "selection": project_cfg.selection.model_copy(
                update={
                    "grid": (
                        SelectionConfigItem(hidden_dims=(16, 8), dropout=0.0, learning_rate=0.001),
                    )
                }
            ),
        }
    )
    with pytest.raises(RuntimeError, match="neural forecast"):
        run_selection(
            df,
            meta_df,
            huge_lag_cfg,
            out_path=tmp_path / "huge_lag.yaml",
            tracking_uri=f"sqlite:///{tmp_path / 'huge_lag.db'}",
            artifact_dir=tmp_path / "artifacts",
        )


# 14. Tolerance and selection seed are truly used (G2)
def test_run_selection_respects_relative_tolerance_and_seed(tmp_path: Path) -> None:
    from mlflow import MlflowClient

    df, meta_df, project_cfg = _build_warmup_stream_df(num_days=270)
    # Test with custom selection seed 7 and custom tolerance
    custom_cfg = project_cfg.model_copy(
        update={
            "selection": project_cfg.selection.model_copy(
                update={"seed": 7, "relative_tolerance": 0.10}
            )
        }
    )
    tracking_uri = f"sqlite:///{tmp_path / 'seed_tol_mlflow.db'}"
    out_yaml = tmp_path / "custom_seed.yaml"
    run_selection(
        df,
        meta_df,
        custom_cfg,
        out_path=out_yaml,
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("driftcl-selection")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == len(custom_cfg.selection.grid)
    for r in runs:
        assert r.data.params.get("seed") == "7"


# 15. Candidate logged completely with all model.* params, coverage, and hashes (G2)
def test_candidate_logged_completely_with_model_params_and_coverage(tmp_path: Path) -> None:
    from mlflow import MlflowClient

    df, meta_df, project_cfg = _build_warmup_stream_df(num_days=270)
    tracking_uri = f"sqlite:///{tmp_path / 'full_cand_mlflow.db'}"
    out_yaml = tmp_path / "full_cand.yaml"

    run_selection(
        df,
        meta_df,
        project_cfg,
        out_path=out_yaml,
        tracking_uri=tracking_uri,
        artifact_dir=tmp_path / "artifacts",
        git_sha="sha_full_cand_test",
        git_clean=True,
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("driftcl-selection")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    for r in runs:
        # G2 requirements: seed, canonical_hash, fit_count, coverage, param_count,
        # all model.* params
        assert "seed" in r.data.params
        assert "canonical_hash" in r.data.params
        assert "param_count" in r.data.params
        assert "model.lag_window" in r.data.params
        assert "model.epochs" in r.data.params
        assert "model.batch_size" in r.data.params
        assert "model.weight_decay" in r.data.params
        assert "model.hidden_dims" in r.data.params
        assert "model.dropout" in r.data.params
        assert "model.learning_rate" in r.data.params

        assert r.data.tags.get("git_sha") == "sha_full_cand_test"
        assert r.data.tags.get("git_clean") == "true"
        assert r.data.tags.get("phase") == "selection"

        assert "fit_count" in r.data.metrics
        assert "neural_forecast_count" in r.data.metrics
        assert "fallback_forecast_count" in r.data.metrics
        assert "neural_forecast_share" in r.data.metrics


# 16. run_selection requires tracking_uri (G1)
def test_run_selection_requires_tracking_uri(tmp_path: Path) -> None:
    import inspect

    sig = inspect.signature(run_selection)
    param = sig.parameters.get("tracking_uri")
    assert param is not None
    assert param.default is inspect.Parameter.empty, "tracking_uri must be a required keyword"


# 17. run_selection raises if winner_run_id is missing (G1)
def test_run_selection_raises_if_no_winner_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df, meta_df, project_cfg = _build_warmup_stream_df(num_days=270)
    tracking_uri = f"sqlite:///{tmp_path / 'no_winner_mlflow.db'}"

    # If log_evaluation_report returns empty or None
    from driftcl.baselines import selection

    monkeypatch.setattr(selection, "log_evaluation_report", lambda *a, **k: "")

    with pytest.raises(RuntimeError, match="winner run"):
        run_selection(
            df,
            meta_df,
            project_cfg,
            out_path=tmp_path / "fail.yaml",
            tracking_uri=tracking_uri,
            artifact_dir=tmp_path / "artifacts",
        )


# 18. Deterministic selection test with recording stubs and scripted reports (H2)
def test_deterministic_selection_with_recording_stubs_and_scripted_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    import yaml
    from mlflow import MlflowClient

    from driftcl.baselines import selection
    from driftcl.evaluation.harness import MaskedSeriesInfo

    df, meta_df, project_cfg = _build_warmup_stream_df(num_days=270)

    # Grid of 3 items with distinct hidden_dims, dropout, learning_rate
    grid_items = (
        SelectionConfigItem(hidden_dims=(32, 16), dropout=0.15, learning_rate=0.0025),
        SelectionConfigItem(hidden_dims=(16, 8), dropout=0.25, learning_rate=0.0035),
        SelectionConfigItem(hidden_dims=(64, 32), dropout=0.35, learning_rate=0.0045),
    )

    sel_cfg = SelectionConfig(
        grid=grid_items,
        train_end_tick=200,
        val_start_tick=201,
        val_end_tick=260,
        relative_tolerance=0.02,
        seed=7,
    )
    sim_cfg = project_cfg.simulator.model_copy(update={"cohort": "core"})
    cfg = project_cfg.model_copy(update={"selection": sel_cfg, "simulator": sim_cfg})

    # Scripted MASEs for the 3 candidates:
    # Cand 0: unmasked 1.000 (best MASE), masked 2.000
    # Cand 1: unmasked 1.015 (<= 1.000 * 1.02 = 1.020, eligible! smallest params!), masked 2.015
    # Cand 2: unmasked 1.050 (> 1.020, ineligible!), masked 2.050
    scripted_unmasked_mases = [1.000, 1.015, 1.050]
    scripted_masked_mases = [2.000, 2.015, 2.050]

    recorded_stubs: list[Any] = []

    class RecordingForecasterStub:
        def __init__(self, model_cfg: ModelConfig, eval_cfg: EvaluationConfig, seed: int) -> None:
            self.model_cfg = model_cfg
            self.eval_cfg = eval_cfg
            self.seed = seed
            self.name = "recording_forecaster"
            self.fit_count = 1
            self.neural_forecast_count = 10
            self.fallback_forecast_count = 0
            self.net = None
            recorded_stubs.append(self)

    monkeypatch.setattr(selection, "StaticBaselineForecaster", RecordingForecasterStub)

    recorded_sim_configs: list[Any] = []
    real_simulator = selection.StreamSimulator

    class RecordingSimulatorWrapper:
        def __init__(self, s_df: Any, *args: Any, config: Any = None, **kwargs: Any) -> None:
            recorded_sim_configs.append(config)
            self.sim = real_simulator(s_df, *args, config=config, **kwargs)

        def __iter__(self) -> Any:
            return iter(self.sim)

    monkeypatch.setattr(selection, "StreamSimulator", RecordingSimulatorWrapper)

    call_index = [0]

    def scripted_evaluate_forecaster(
        sim: Any,
        forecaster: Any,
        *,
        series_meta_df: Any = None,
        eval_config: Any = None,
        model_name: str = "model",
    ) -> EvaluationReport:
        idx = call_index[0]
        call_index[0] += 1
        mase_unm = scripted_unmasked_mases[idx % len(scripted_unmasked_mases)]
        mase_msk = scripted_masked_mases[idx % len(scripted_masked_mases)]

        unm_cohort = CohortMetrics(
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
            macro_mase=mase_unm,
            macro_mase_median=mase_unm,
            series_exclusion_counts={},
            wape_exclusion_counts={},
            mase_exclusion_counts={},
            per_series=(),
        )
        msk_cohort = CohortMetrics(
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
            macro_mae=4.0,
            pooled_mae=4.0,
            macro_rmse=4.5,
            pooled_rmse=4.5,
            pooled_wape=0.35,
            macro_wape=0.35,
            macro_mase=mase_msk,
            macro_mase_median=mase_msk,
            series_exclusion_counts={},
            wape_exclusion_counts={},
            mase_exclusion_counts={},
            per_series=(),
        )
        tier_rep = TierReport(
            tier="core",
            unmasked_inputs=(),
            unmasked_metrics=unm_cohort,
            masked_inputs=(),
            masked_metrics=msk_cohort,
        )
        fcasts_df = pd.DataFrame(
            {
                "tick": [201],
                "date": pd.to_datetime(["2012-10-15"]),
                "series": [("Cat_A", "W1")],
                "y_true": [10.0],
                "y_pred": [9.0],
                "scored": [True],
            }
        )
        f_res = StreamForecastResult(
            model_name=model_name,
            eval_start_tick=201,
            n_ticks=1,
            forecasts=fcasts_df,
            issued_forecasts=(),
            history_by_series={("Cat_A", "W1"): np.array([10.0])},
            first_seen_tick={("Cat_A", "W1"): 0},
            canonical_hash=f"hash_cand_{idx}",
        )
        return EvaluationReport(
            forecast_result=f_res,
            primary_tier="core",
            by_tier={"core": tier_rep},
            masked_series=(
                MaskedSeriesInfo(
                    series_id=("Cat_A", "W1"),
                    tier="core",
                    last_date=cast(pd.Timestamp, pd.Timestamp("2012-12-31")),
                    trailing_zero_days=0,
                    masked_eval_ticks=1,
                    fully_excluded=False,
                ),
            ),
            meta_series_not_streamed=(),
        )

    monkeypatch.setattr(selection, "evaluate_forecaster", scripted_evaluate_forecaster)

    # RUN 1: with relative_tolerance=0.02
    tracking_uri1 = f"sqlite:///{tmp_path / 'det_sel_1.db'}"
    out_yaml1 = tmp_path / "det_selected_1.yaml"
    art_dir1 = tmp_path / "artifacts1"

    res1 = run_selection(
        df,
        meta_df,
        cfg,
        out_path=out_yaml1,
        tracking_uri=tracking_uri1,
        artifact_dir=art_dir1,
        git_sha="sha_det_test",
        git_clean=True,
    )

    # (a) Stub received for candidate i:
    assert len(recorded_stubs) >= 3
    for i, stub in enumerate(recorded_stubs[:3]):
        assert stub.model_cfg.hidden_dims == grid_items[i].hidden_dims
        assert stub.model_cfg.dropout == pytest.approx(grid_items[i].dropout)
        assert stub.model_cfg.learning_rate == pytest.approx(grid_items[i].learning_rate)
        assert stub.seed == 7
        assert stub.eval_cfg.eval_start_tick == 201

    # (b) Simulator wrapper saw cohort == "core" and end_date == date of tick val_end_tick (260)
    b_days = pd.date_range("2012-01-02", periods=270, freq="B")
    expected_end_date = b_days[260].strftime("%Y-%m-%d")
    assert len(recorded_sim_configs) >= 3
    for sim_c in recorded_sim_configs[:3]:
        assert sim_c.cohort == "core"
        assert sim_c.end_date == expected_end_date

    # (c) Logged tags eligible are EXACTLY ["true", "true", "false"] for tolerance 0.02
    client1 = MlflowClient(tracking_uri=tracking_uri1)
    with open(out_yaml1, encoding="utf-8") as f:
        doc1 = yaml.safe_load(f)
    cand_ids1 = doc1["selection_metadata"]["candidate_run_ids"]
    assert len(cand_ids1) == 3
    runs1 = [client1.get_run(rid) for rid in cand_ids1]
    eligible_tags1 = [r.data.tags.get("eligible") for r in runs1]
    assert eligible_tags1 == ["true", "true", "false"]
    selected_tags1 = [r.data.tags.get("selected") for r in runs1]
    # Winner = smallest param count among eligible -> candidate 1 (item with (16, 8))
    assert selected_tags1 == ["false", "true", "false"]
    assert res1.best_candidate.item == grid_items[1]

    # (d) val_core_macro_mase metric and YAML val_core_macro_mase equal UNMASKED
    # scripted value (1.015)
    winner_run1 = client1.get_run(doc1["selection_metadata"]["mlflow_run_id"])
    assert winner_run1.data.metrics["val_core_macro_mase"] == pytest.approx(1.015)
    assert doc1["selection_metadata"]["val_core_macro_mase"] == pytest.approx(1.015)

    # (e) Candidate params model.* and flat params match grid item,
    # and resolved_config artifact does too
    for i, r in enumerate(runs1):
        assert r.data.params.get("model.hidden_dims") == str(list(grid_items[i].hidden_dims))
        assert float(r.data.params.get("model.dropout", 0)) == pytest.approx(grid_items[i].dropout)
        assert float(r.data.params.get("model.learning_rate", 0)) == pytest.approx(
            grid_items[i].learning_rate
        )
        assert r.data.params.get("hidden_dims") == str(list(grid_items[i].hidden_dims))
        assert float(r.data.params.get("dropout", 0)) == pytest.approx(grid_items[i].dropout)
        assert float(r.data.params.get("learning_rate", 0)) == pytest.approx(
            grid_items[i].learning_rate
        )

        art_path = Path(client1.download_artifacts(cand_ids1[i], "resolved_config.yaml"))
        with open(art_path, encoding="utf-8") as af:
            cfg_loaded = yaml.safe_load(af)
        assert tuple(cfg_loaded["model"]["hidden_dims"]) == grid_items[i].hidden_dims
        assert cfg_loaded["model"]["dropout"] == pytest.approx(grid_items[i].dropout)
        assert cfg_loaded["model"]["learning_rate"] == pytest.approx(grid_items[i].learning_rate)

    # (f) YAML selection_metadata assertions
    meta1 = doc1["selection_metadata"]
    assert meta1["seed"] == 7
    assert meta1["param_count"] == count_model_parameters(res1.best_candidate.model_config)
    assert meta1["evaluated_candidates"] == 3
    assert meta1["val_core_macro_mase"] == pytest.approx(1.015)
    assert meta1["git_sha"] == "sha_det_test"
    assert meta1["mlflow_run_id"] == cand_ids1[1]
    assert meta1["candidate_run_ids"] == cand_ids1

    # RUN 2: with relative_tolerance=0.10 and re-scripted MASEs (J1)
    # Re-script MASEs in place so candidate 1 (smallest params) is eligible under 0.10 but NOT 0.02
    scripted_unmasked_mases[:] = [1.000, 1.050, 1.080]
    scripted_masked_mases[:] = [2.000, 2.050, 2.080]
    call_index[0] = 0

    sel_cfg_tol10 = sel_cfg.model_copy(update={"relative_tolerance": 0.10})
    cfg_tol10 = cfg.model_copy(update={"selection": sel_cfg_tol10})
    tracking_uri2 = f"sqlite:///{tmp_path / 'det_sel_2.db'}"
    out_yaml2 = tmp_path / "det_selected_2.yaml"
    art_dir2 = tmp_path / "artifacts2"

    res2 = run_selection(
        df,
        meta_df,
        cfg_tol10,
        out_path=out_yaml2,
        tracking_uri=tracking_uri2,
        artifact_dir=art_dir2,
        git_sha="sha_det_test",
        git_clean=True,
    )

    client2 = MlflowClient(tracking_uri=tracking_uri2)
    with open(out_yaml2, encoding="utf-8") as f:
        doc2 = yaml.safe_load(f)
    cand_ids2 = doc2["selection_metadata"]["candidate_run_ids"]
    runs2 = [client2.get_run(rid) for rid in cand_ids2]
    eligible_tags2 = [r.data.tags.get("eligible") for r in runs2]
    assert eligible_tags2 == ["true", "true", "true"]
    selected_tags2 = [r.data.tags.get("selected") for r in runs2]
    assert selected_tags2 == ["false", "true", "false"]
    assert res2.best_candidate.item == grid_items[1]
    assert doc2["selection_metadata"]["val_core_macro_mase"] == pytest.approx(1.050)
    assert doc2["selection_metadata"]["mlflow_run_id"] == cand_ids2[1]

    # RUN 3: with same re-scripted MASEs and relative_tolerance=0.02 (J1)
    sel_cfg_tol02 = sel_cfg.model_copy(update={"relative_tolerance": 0.02})
    cfg_tol02 = cfg.model_copy(update={"selection": sel_cfg_tol02})
    tracking_uri3 = f"sqlite:///{tmp_path / 'det_sel_3.db'}"
    out_yaml3 = tmp_path / "det_selected_3.yaml"
    art_dir3 = tmp_path / "artifacts3"
    call_index[0] = 0

    res3 = run_selection(
        df,
        meta_df,
        cfg_tol02,
        out_path=out_yaml3,
        tracking_uri=tracking_uri3,
        artifact_dir=art_dir3,
        git_sha="sha_det_test",
        git_clean=True,
    )

    client3 = MlflowClient(tracking_uri=tracking_uri3)
    with open(out_yaml3, encoding="utf-8") as f:
        doc3 = yaml.safe_load(f)
    cand_ids3 = doc3["selection_metadata"]["candidate_run_ids"]
    runs3 = [client3.get_run(rid) for rid in cand_ids3]
    eligible_tags3 = [r.data.tags.get("eligible") for r in runs3]
    assert eligible_tags3 == ["true", "false", "false"]
    selected_tags3 = [r.data.tags.get("selected") for r in runs3]
    assert selected_tags3 == ["true", "false", "false"]
    assert res3.best_candidate.item == grid_items[0]
    assert doc3["selection_metadata"]["val_core_macro_mase"] == pytest.approx(1.000)
