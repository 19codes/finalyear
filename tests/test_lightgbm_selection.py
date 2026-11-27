"""Tests for LightGBM selection runner, rules, and integration (M8a-2, D-024)."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient
from scripts.summarize_runs import summarize_evaluation_runs

from driftcl.baselines.gbm_selection import (
    LightGBMCandidateResult,
    lightgbm_candidate_key,
    load_selected_lightgbm_config,
    run_lightgbm_selection,
    select_best_lightgbm_candidate,
)
from driftcl.config import (
    BaselinesConfig,
    DataConfig,
    EvaluationConfig,
    LightGBMConfig,
    ModelConfig,
    PathsConfig,
    ProjectConfig,
    SelectionConfig,
    SimulatorConfig,
)
from driftcl.evaluation.harness import (
    CohortMetrics,
    EvaluationReport,
    StreamForecastResult,
    TierReport,
)
from driftcl.evaluation.mlflow_logger import log_evaluation_report


def _dummy_report(mase: float) -> EvaluationReport:
    metrics = CohortMetrics(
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
        macro_mae=10.0,
        pooled_mae=10.0,
        macro_rmse=15.0,
        pooled_rmse=15.0,
        pooled_wape=0.2,
        macro_wape=0.2,
        macro_mase=mase,
        macro_mase_median=mase,
        series_exclusion_counts={},
        wape_exclusion_counts={},
        mase_exclusion_counts={},
        per_series=(),
    )
    tier_rep = TierReport(
        tier="core",
        unmasked_inputs=(),
        unmasked_metrics=metrics,
        masked_inputs=(),
        masked_metrics=metrics,
    )
    fcasts_df = pd.DataFrame(
        [
            {
                "tick": 0,
                "date": pd.Timestamp("2012-01-02"),
                "series": ("Cat_A", "Whse_A"),
                "y_true": 10.0,
                "y_pred": 10.0,
                "scored": True,
            }
        ]
    )
    res = StreamForecastResult(
        model_name="lightgbm",
        eval_start_tick=0,
        n_ticks=1,
        forecasts=fcasts_df,
        issued_forecasts=(),
        history_by_series={("Cat_A", "Whse_A"): np.array([10.0])},
        first_seen_tick={("Cat_A", "Whse_A"): 0},
        canonical_hash="abc",
    )
    return EvaluationReport(
        forecast_result=res,
        primary_tier="core",
        by_tier={"core": tier_rep},
        masked_series=(),
        meta_series_not_streamed=(),
    )


def test_lightgbm_candidate_key() -> None:
    item = LightGBMConfig(num_leaves=15, learning_rate=0.03, n_estimators=200, min_child_samples=20)
    assert lightgbm_candidate_key(item) == (3000, 15)


def test_select_best_lightgbm_candidate_rules() -> None:
    # Rule 1: Among eligible (within 2% of best MASE), select smallest (n_estimators * num_leaves)
    cand_a = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=31, learning_rate=0.03, n_estimators=200, min_child_samples=20
        ),
        core_macro_mase=1.00,  # best MASE, complexity = 200 * 31 = 6200
        report=_dummy_report(1.00),
    )
    cand_b = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=15, learning_rate=0.03, n_estimators=200, min_child_samples=20
        ),
        core_macro_mase=1.015,  # 1.5% above best <= 2% tol; complexity = 200 * 15 = 3000
        report=_dummy_report(1.015),
    )
    cand_c = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=15, learning_rate=0.03, n_estimators=100, min_child_samples=20
        ),
        core_macro_mase=1.025,  # 2.5% above best > 2% tol (ineligible!)
        report=_dummy_report(1.025),
    )
    winner = select_best_lightgbm_candidate([cand_a, cand_b, cand_c], relative_tolerance=0.02)
    assert winner is cand_b

    # Rule 2: Tie on complexity broken by smaller num_leaves
    # Complexity = 3000 for both, but cand_d has num_leaves 15 < 30
    cand_d = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=15, learning_rate=0.1, n_estimators=200, min_child_samples=20
        ),
        core_macro_mase=1.00,
        report=_dummy_report(1.00),
    )
    cand_e = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=30, learning_rate=0.1, n_estimators=100, min_child_samples=20
        ),
        core_macro_mase=1.00,
        report=_dummy_report(1.00),
    )
    winner_tie_leaves = select_best_lightgbm_candidate([cand_e, cand_d], relative_tolerance=0.02)
    assert winner_tie_leaves is cand_d

    # Rule 3: Tie on both complexity and num_leaves broken by lower MASE
    cand_f = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=15, learning_rate=0.03, n_estimators=200, min_child_samples=20
        ),
        core_macro_mase=1.01,
        report=_dummy_report(1.01),
    )
    cand_g = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=15, learning_rate=0.1, n_estimators=200, min_child_samples=20
        ),
        core_macro_mase=1.00,
        report=_dummy_report(1.00),
    )
    winner_tie_mase = select_best_lightgbm_candidate([cand_f, cand_g], relative_tolerance=0.02)
    assert winner_tie_mase is cand_g

    # Key order separation: cand_x (num_leaves=2, n_estimators=1000, product 2000)
    # vs cand_y (num_leaves=3, n_estimators=100, product 300), same MASE.
    # Winner must be Y (smaller product wins even though it has more leaves).
    cand_x = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=2, learning_rate=0.1, n_estimators=1000, min_child_samples=20
        ),
        core_macro_mase=1.00,
        report=_dummy_report(1.00),
    )
    cand_y = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=3, learning_rate=0.1, n_estimators=100, min_child_samples=20
        ),
        core_macro_mase=1.00,
        report=_dummy_report(1.00),
    )
    winner_key_order = select_best_lightgbm_candidate([cand_x, cand_y], relative_tolerance=0.02)
    assert winner_key_order is cand_y

    # Rule 4: Boundary test: exactly at 1.02 x best is eligible, just above is not
    cand_best = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=31, learning_rate=0.03, n_estimators=200, min_child_samples=20
        ),
        core_macro_mase=1.00,
        report=_dummy_report(1.00),
    )
    cand_boundary_in = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=15, learning_rate=0.03, n_estimators=200, min_child_samples=20
        ),
        core_macro_mase=1.02,  # exactly 1.02 x best
        report=_dummy_report(1.02),
    )
    cand_boundary_out = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=15, learning_rate=0.03, n_estimators=200, min_child_samples=20
        ),
        core_macro_mase=1.02001,  # just above
        report=_dummy_report(1.02001),
    )
    assert (
        select_best_lightgbm_candidate([cand_best, cand_boundary_in], relative_tolerance=0.02)
        is cand_boundary_in
    )
    assert (
        select_best_lightgbm_candidate([cand_best, cand_boundary_out], relative_tolerance=0.02)
        is cand_best
    )

    # Rule 5: Empty raises ValueError
    with pytest.raises(ValueError, match="cannot be empty"):
        select_best_lightgbm_candidate([])

    # Rule 6: NaN or inf raises ValueError
    cand_nan = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=15, learning_rate=0.03, n_estimators=200, min_child_samples=20
        ),
        core_macro_mase=float("nan"),
        report=_dummy_report(float("nan")),
    )
    with pytest.raises(ValueError, match="invalid core_macro_mase"):
        select_best_lightgbm_candidate([cand_nan])

    cand_inf = LightGBMCandidateResult(
        item=LightGBMConfig(
            num_leaves=15, learning_rate=0.03, n_estimators=200, min_child_samples=20
        ),
        core_macro_mase=float("inf"),
        report=_dummy_report(float("inf")),
    )
    with pytest.raises(ValueError, match="invalid core_macro_mase"):
        select_best_lightgbm_candidate([cand_inf])


def test_load_selected_lightgbm_config(tmp_path: Path) -> None:
    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_selected_lightgbm_config(tmp_path / "nonexistent.yaml")

    # Bad structure raises ValueError
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("invalid: [1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid selected LightGBM config"):
        load_selected_lightgbm_config(bad_yaml)

    # Valid YAML loads correctly
    good_yaml = tmp_path / "selected_lgbm.yaml"
    good_yaml.write_text(
        """
lightgbm:
  num_leaves: 15
  learning_rate: 0.03
  n_estimators: 200
  min_child_samples: 20
selection_metadata:
  seed: 42
  val_core_macro_mase: 0.6521
  evaluated_candidates: 8
  mlflow_run_id: run123
  git_sha: sha123
  candidate_run_ids: [run1, run2]
  lightgbm_version: 4.5.0
""",
        encoding="utf-8",
    )
    cfg = load_selected_lightgbm_config(good_yaml)
    assert isinstance(cfg, LightGBMConfig)
    assert cfg.num_leaves == 15
    assert cfg.learning_rate == 0.03
    assert cfg.n_estimators == 200
    assert cfg.min_child_samples == 20


def test_run_lightgbm_selection_synthetic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 25 business days, 2 series
    b_days = list(pd.date_range("2012-01-02", periods=25, freq="B"))
    rows: list[dict[str, Any]] = []
    for cat, whse, base in [("Cat_01", "W1", 50), ("Cat_02", "W2", 100)]:
        for t in range(25):
            rows.append(
                {
                    "category": cat,
                    "warehouse": whse,
                    "date": b_days[t],
                    "demand": base + t * 2,
                    "demand_net": base + t * 2,
                }
            )
    stream_df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    meta_df = pd.DataFrame(
        [
            {"category": "Cat_01", "warehouse": "W1", "tier": "core", "last_date": b_days[-1]},
            {"category": "Cat_02", "warehouse": "W2", "tier": "core", "last_date": b_days[-1]},
        ]
    )

    # 3-candidate grid differing in num_leaves, learning_rate, and n_estimators
    # Products are 24, 12, 4
    grid = (
        LightGBMConfig(num_leaves=4, learning_rate=0.1, n_estimators=6, min_child_samples=1),
        LightGBMConfig(num_leaves=3, learning_rate=0.05, n_estimators=4, min_child_samples=1),
        LightGBMConfig(num_leaves=2, learning_rate=0.2, n_estimators=2, min_child_samples=1),
    )

    # -------------------------------------------------------------------------
    # Case 1: relative_tolerance=1000.0 (everything eligible)
    # Winner must be grid[2] (smallest product: 4)
    # -------------------------------------------------------------------------
    tracking_uri_1 = f"sqlite:///{tmp_path / 'mlflow_case1.db'}"
    out_path_1 = tmp_path / "configs" / "selected_case1.yaml"
    art_dir_1 = tmp_path / "mlartifacts_case1"

    cfg_case1 = ProjectConfig(
        data=DataConfig(
            window_start=b_days[0].strftime("%Y-%m-%d"),
            window_end=b_days[-1].strftime("%Y-%m-%d"),
        ),
        simulator=SimulatorConfig(cohort="core"),
        model=ModelConfig(lag_window=3),
        selection=SelectionConfig(
            train_end_tick=8,
            val_start_tick=9,
            val_end_tick=14,
            seed=42,
            relative_tolerance=1000.0,
        ),
        evaluation=EvaluationConfig(
            eval_start_tick=15,
            min_history_days=2,
            min_eval_days=1,
            mase_seasonal_period=1,
            mase_warmup_days=None,
        ),
        baselines=BaselinesConfig(retrain_every_days=100),
        lightgbm_grid=grid,
    )

    captured_X_fit: list[np.ndarray] = []
    orig_fit = lgb.LGBMRegressor.fit

    def spy_fit(self: lgb.LGBMRegressor, X: Any, y: Any, **kwargs: Any) -> Any:
        captured_X_fit.append(np.asarray(X).copy())
        return orig_fit(self, X, y, **kwargs)

    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy_fit)

    res_1 = run_lightgbm_selection(
        stream_df,
        meta_df,
        cfg_case1,
        tracking_uri=tracking_uri_1,
        out_path=out_path_1,
        artifact_dir=art_dir_1,
    )

    # 1. Exactly one fit per candidate -> 3 fits total
    assert len(captured_X_fit) == 3

    # 2. Training rows only use target ticks <= train_end_tick (8).
    # With lag_window=3, target ticks are [3, 8] -> 6 rows per series * 2 series = 12 rows.
    for X_fit in captured_X_fit:
        assert X_fit.shape[0] == 12

    # 3. Winner must be the last candidate (smallest product)
    assert res_1.best_candidate.item == grid[2]
    assert len(res_1.all_candidates) == 3

    # 4. Check MLflow runs for Case 1
    client_1 = MlflowClient(tracking_uri=tracking_uri_1)
    exp_1 = client_1.get_experiment_by_name("driftcl-selection")
    assert exp_1 is not None
    runs_1 = client_1.search_runs(experiment_ids=[exp_1.experiment_id])
    assert len(runs_1) == 3

    run_by_name_1 = {r.info.run_name: r for r in runs_1}
    # Exactly one run has tag selected=true and it is the run named lgbm_candidate_2
    assert run_by_name_1["lgbm_candidate_2"].data.tags.get("selected") == "true"
    assert run_by_name_1["lgbm_candidate_0"].data.tags.get("selected") == "false"
    assert run_by_name_1["lgbm_candidate_1"].data.tags.get("selected") == "false"

    # All three runs have eligible=true; params equal own grid entry; lightgbm_version matches
    for i in range(3):
        r = run_by_name_1[f"lgbm_candidate_{i}"]
        assert r.data.tags.get("eligible") == "true"
        assert r.data.params.get("candidate_index") == str(i)
        assert r.data.params.get("num_leaves") == str(grid[i].num_leaves)
        assert r.data.params.get("learning_rate") == str(grid[i].learning_rate)
        assert r.data.params.get("n_estimators") == str(grid[i].n_estimators)
        assert r.data.params.get("min_child_samples") == str(grid[i].min_child_samples)
        assert r.data.params.get("lightgbm_version") == str(lgb.__version__)

    # 5. Check out_path YAML block equals all four values of grid[2] and selection_metadata
    assert out_path_1.is_file()
    with out_path_1.open("r", encoding="utf-8") as f:
        yaml_data_1 = yaml.safe_load(f)

    assert yaml_data_1["lightgbm"] == {
        "num_leaves": grid[2].num_leaves,
        "learning_rate": grid[2].learning_rate,
        "n_estimators": grid[2].n_estimators,
        "min_child_samples": grid[2].min_child_samples,
    }

    meta_1 = yaml_data_1["selection_metadata"]
    assert meta_1["seed"] == cfg_case1.selection.seed
    assert meta_1["evaluated_candidates"] == 3
    assert meta_1["val_core_macro_mase"] == pytest.approx(res_1.best_candidate.core_macro_mase)
    assert meta_1["lightgbm_version"] == str(lgb.__version__)
    assert meta_1["candidate_run_ids"] == [
        run_by_name_1[f"lgbm_candidate_{i}"].info.run_id for i in range(3)
    ]
    assert meta_1["mlflow_run_id"] == run_by_name_1["lgbm_candidate_2"].info.run_id

    # -------------------------------------------------------------------------
    # Case 2: relative_tolerance=0.0
    # Winner must be candidate with lowest core_macro_mase (argmin)
    # -------------------------------------------------------------------------
    tracking_uri_2 = f"sqlite:///{tmp_path / 'mlflow_case2.db'}"
    out_path_2 = tmp_path / "configs" / "selected_case2.yaml"
    art_dir_2 = tmp_path / "mlartifacts_case2"

    cfg_case2 = cfg_case1.model_copy(
        update={"selection": cfg_case1.selection.model_copy(update={"relative_tolerance": 0.0})}
    )

    res_2 = run_lightgbm_selection(
        stream_df,
        meta_df,
        cfg_case2,
        tracking_uri=tracking_uri_2,
        out_path=out_path_2,
        artifact_dir=art_dir_2,
    )

    mase_values = [c.core_macro_mase for c in res_2.all_candidates]
    # Require three MASE values to be pairwise different
    assert len(set(mase_values)) == 3, f"MASE values not pairwise different: {mase_values}"
    best_idx = int(np.argmin(mase_values))
    assert res_2.best_candidate is res_2.all_candidates[best_idx]

    client_2 = MlflowClient(tracking_uri=tracking_uri_2)
    exp_2 = client_2.get_experiment_by_name("driftcl-selection")
    assert exp_2 is not None
    runs_2 = client_2.search_runs(experiment_ids=[exp_2.experiment_id])
    assert len(runs_2) == 3

    run_by_name_2 = {r.info.run_name: r for r in runs_2}
    # selected=true run is that candidate's run
    assert run_by_name_2[f"lgbm_candidate_{best_idx}"].data.tags.get("selected") == "true"
    for i in range(3):
        if i != best_idx:
            assert run_by_name_2[f"lgbm_candidate_{i}"].data.tags.get("selected") == "false"

    # eligible=true only for candidates whose MASE equals the best
    min_mase = min(mase_values)
    for i in range(3):
        r = run_by_name_2[f"lgbm_candidate_{i}"]
        if res_2.all_candidates[i].core_macro_mase == min_mase:
            assert r.data.tags.get("eligible") == "true"
        else:
            assert r.data.tags.get("eligible") == "false"

    # -------------------------------------------------------------------------
    # Leakage guard: changing stream values AFTER tick val_end_tick (14) does not change MASE
    # -------------------------------------------------------------------------
    stream_df_leaked = stream_df.copy()
    mask = stream_df_leaked["date"] == b_days[18]
    stream_df_leaked.loc[mask, "demand"] = 999999.0
    stream_df_leaked.loc[mask, "demand_net"] = 999999.0

    res_leaked = run_lightgbm_selection(
        stream_df_leaked,
        meta_df,
        cfg_case1,
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow_leaked.db'}",
        out_path=tmp_path / "configs" / "selected_leaked.yaml",
        artifact_dir=tmp_path / "mlartifacts_leaked",
    )
    for c_orig, c_leak in zip(res_1.all_candidates, res_leaked.all_candidates, strict=True):
        assert c_orig.core_macro_mase == pytest.approx(c_leak.core_macro_mase)


def test_run_lightgbm_selection_uses_selection_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b_days = list(pd.date_range("2012-01-02", periods=25, freq="B"))
    rows: list[dict[str, Any]] = []
    for cat, whse, base in [("Cat_01", "W1", 50), ("Cat_02", "W2", 100)]:
        for t in range(25):
            rows.append(
                {
                    "category": cat,
                    "warehouse": whse,
                    "date": b_days[t],
                    "demand": base + t * 2,
                    "demand_net": base + t * 2,
                }
            )
    stream_df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    meta_df = pd.DataFrame(
        [
            {"category": "Cat_01", "warehouse": "W1", "tier": "core", "last_date": b_days[-1]},
            {"category": "Cat_02", "warehouse": "W2", "tier": "core", "last_date": b_days[-1]},
        ]
    )

    grid = (LightGBMConfig(num_leaves=4, learning_rate=0.1, n_estimators=2, min_child_samples=1),)

    cfg = ProjectConfig(
        data=DataConfig(
            window_start=b_days[0].strftime("%Y-%m-%d"),
            window_end=b_days[-1].strftime("%Y-%m-%d"),
        ),
        simulator=SimulatorConfig(cohort="core"),
        model=ModelConfig(lag_window=3),
        selection=SelectionConfig(
            train_end_tick=8,
            val_start_tick=9,
            val_end_tick=14,
            seed=7,
            relative_tolerance=0.02,
        ),
        evaluation=EvaluationConfig(
            eval_start_tick=15,
            min_history_days=2,
            min_eval_days=1,
            mase_seasonal_period=1,
            mase_warmup_days=None,
        ),
        baselines=BaselinesConfig(retrain_every_days=100),
        lightgbm_grid=grid,
    )

    captured_seeds: list[Any] = []
    orig_init = lgb.LGBMRegressor.__init__

    @functools.wraps(orig_init)
    def spy_init(self: lgb.LGBMRegressor, *args: Any, **kwargs: Any) -> None:
        captured_seeds.append(kwargs.get("random_state"))
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(lgb.LGBMRegressor, "__init__", spy_init)

    run_lightgbm_selection(
        stream_df,
        meta_df,
        cfg,
        tracking_uri=f"sqlite:///{tmp_path / 'seed_mlflow.db'}",
    )

    assert len(captured_seeds) > 0
    assert all(s == 7 for s in captured_seeds)


def test_run_lightgbm_selection_rejects_multi_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from driftcl.baselines.gbm import GlobalLightGBMBaselineForecaster

    b_days = list(pd.date_range("2012-01-02", periods=25, freq="B"))
    rows: list[dict[str, Any]] = []
    for cat, whse, base in [("Cat_01", "W1", 50), ("Cat_02", "W2", 100)]:
        for t in range(25):
            rows.append(
                {
                    "category": cat,
                    "warehouse": whse,
                    "date": b_days[t],
                    "demand": base + t * 2,
                    "demand_net": base + t * 2,
                }
            )
    stream_df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    meta_df = pd.DataFrame(
        [
            {"category": "Cat_01", "warehouse": "W1", "tier": "core", "last_date": b_days[-1]},
            {"category": "Cat_02", "warehouse": "W2", "tier": "core", "last_date": b_days[-1]},
        ]
    )

    grid = (LightGBMConfig(num_leaves=4, learning_rate=0.1, n_estimators=2, min_child_samples=1),)

    cfg = ProjectConfig(
        data=DataConfig(
            window_start=b_days[0].strftime("%Y-%m-%d"),
            window_end=b_days[-1].strftime("%Y-%m-%d"),
        ),
        simulator=SimulatorConfig(cohort="core"),
        model=ModelConfig(lag_window=3),
        selection=SelectionConfig(
            train_end_tick=8,
            val_start_tick=9,
            val_end_tick=14,
            seed=42,
            relative_tolerance=0.02,
        ),
        evaluation=EvaluationConfig(
            eval_start_tick=15,
            min_history_days=2,
            min_eval_days=1,
            mase_seasonal_period=1,
            mase_warmup_days=None,
        ),
        baselines=BaselinesConfig(retrain_every_days=100),
        lightgbm_grid=grid,
    )

    class MultiFitForecaster(GlobalLightGBMBaselineForecaster):
        def fit_on_history(
            self,
            fit_tick: int,
            *,
            target_start_tick: int = 0,
            reset_weights: bool = True,
        ) -> None:
            super().fit_on_history(
                fit_tick, target_start_tick=target_start_tick, reset_weights=reset_weights
            )
            super().fit_on_history(
                fit_tick, target_start_tick=target_start_tick, reset_weights=reset_weights
            )

    monkeypatch.setattr(
        "driftcl.baselines.gbm_selection.GlobalLightGBMBaselineForecaster",
        MultiFitForecaster,
    )

    with pytest.raises(RuntimeError, match="fit_count"):
        run_lightgbm_selection(
            stream_df,
            meta_df,
            cfg,
            tracking_uri=f"sqlite:///{tmp_path / 'multi_fit.db'}",
        )


def test_summarize_runs_with_lightgbm(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    art_dir = tmp_path / "mlartifacts"

    # Create dummy evaluation reports for static and lightgbm
    rep_static = _dummy_report(0.95)
    rep_lgbm = _dummy_report(0.85)

    cfg = ProjectConfig(
        paths=PathsConfig(mlflow_uri=tracking_uri),
    )

    class DummyForecaster:
        def __init__(self, name: str, seed: int = 42) -> None:
            self.name = name
            self.seed = seed
            self.fit_count = 1
            self.neural_forecast_count = 10
            self.fallback_forecast_count = 0
            self.fit_wall_time_seconds_total = 1.2
            self.optimizer_steps_total = 10
            self.train_samples_total = 100

    f_static = DummyForecaster("static")
    f_lgbm = DummyForecaster("lightgbm")

    # Log static evaluation run
    log_evaluation_report(
        report=rep_static,
        forecaster=f_static,
        config=cfg,
        phase="evaluation",
        tracking_uri=tracking_uri,
        artifact_dir=art_dir,
        extra_params={
            "selected_model_sha256": "sha_mlp_111",
        },
    )

    # Log lightgbm evaluation run
    log_evaluation_report(
        report=rep_lgbm,
        forecaster=f_lgbm,
        config=cfg,
        phase="evaluation",
        tracking_uri=tracking_uri,
        artifact_dir=art_dir,
        extra_params={
            "selected_model_sha256": "sha_mlp_111",
            "selected_lightgbm_sha256": "sha_lgbm_222",
        },
    )

    # Summarize runs should succeed without error and contain both models
    summary = summarize_evaluation_runs(tracking_uri=tracking_uri, raise_on_error=True)
    assert "| static |" in summary
    assert "| lightgbm |" in summary

    # Now log an inconsistent lightgbm run with different selected_lightgbm_sha256
    f_lgbm_diff = DummyForecaster("lightgbm", seed=43)
    log_evaluation_report(
        report=rep_lgbm,
        forecaster=f_lgbm_diff,
        config=cfg,
        phase="evaluation",
        tracking_uri=tracking_uri,
        artifact_dir=art_dir,
        extra_params={
            "selected_model_sha256": "sha_mlp_111",
            "selected_lightgbm_sha256": "sha_lgbm_DIFFERENT",
        },
    )

    with pytest.raises(ValueError, match="Inconsistent selected_lightgbm_sha256"):
        summarize_evaluation_runs(tracking_uri=tracking_uri, raise_on_error=True)
