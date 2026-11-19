"""Tests for GlobalLightGBMBaselineForecaster (M8a-1, D-021, D-024)."""

from __future__ import annotations

import types
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from driftcl.baselines.gbm import GlobalLightGBMBaselineForecaster
from driftcl.baselines.neural import (
    FullRetrainBaselineForecaster,
    build_calendar_features,
    retrain_ticks,
)
from driftcl.config import (
    BaselinesConfig,
    DataConfig,
    EvaluationConfig,
    LightGBMConfig,
    ModelConfig,
)
from driftcl.evaluation import (
    Forecaster,
    evaluate_forecaster,
    run_stream_evaluation,
)
from driftcl.simulator import DemandObservation, StreamSimulator, TickEvent
from tests.helpers import assert_truncation_invariance


def _build_series_df(
    series_values: dict[tuple[str, str], list[tuple[int, int]]],
    num_days: int = 15,
    start_date: str = "2012-01-02",
) -> tuple[pd.DataFrame, DataConfig, list[pd.Timestamp]]:
    b_days: list[pd.Timestamp] = list(pd.date_range(start_date, periods=num_days, freq="B"))
    data_cfg = DataConfig(
        window_start=b_days[0].strftime("%Y-%m-%d"),
        window_end=b_days[-1].strftime("%Y-%m-%d"),
    )
    rows: list[dict[str, Any]] = []
    for (cat, whse), tick_demands in series_values.items():
        for tick_idx, dem in tick_demands:
            rows.append(
                {
                    "category": cat,
                    "warehouse": whse,
                    "date": b_days[tick_idx],
                    "demand": int(dem),
                    "demand_net": int(dem),
                }
            )
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df, data_cfg, b_days


def _build_meta_df(series_keys: list[tuple[str, str]], last_date: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"category": cat, "warehouse": whse, "tier": "core", "last_date": last_date}
            for cat, whse in series_keys
        ]
    )


# 1. Config validation
def test_lightgbm_config_validation() -> None:
    cfg = LightGBMConfig(num_leaves=15, learning_rate=0.03, n_estimators=100)
    assert cfg.num_leaves == 15
    assert cfg.learning_rate == 0.03
    assert cfg.n_estimators == 100
    assert cfg.min_child_samples == 20

    with pytest.raises(ValueError, match="num_leaves"):
        LightGBMConfig(num_leaves=1, learning_rate=0.03, n_estimators=100)

    with pytest.raises(ValueError, match="learning_rate"):
        LightGBMConfig(num_leaves=15, learning_rate=0.0, n_estimators=100)

    with pytest.raises(ValueError, match="n_estimators"):
        LightGBMConfig(num_leaves=15, learning_rate=0.03, n_estimators=0)

    with pytest.raises(ValueError, match="min_child_samples"):
        LightGBMConfig(num_leaves=15, learning_rate=0.03, n_estimators=100, min_child_samples=0)

    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        LightGBMConfig.model_validate(
            {"num_leaves": 15, "learning_rate": 0.03, "n_estimators": 100, "extra_key": 1}
        )


# a. Parameter capture
def test_parameter_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    df, data_cfg, _ = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 10 + t) for t in range(45)],
            ("Cat_B", "W2"): [(t, 20 + 2 * t) for t in range(45)],
        },
        num_days=45,
    )
    model_cfg = ModelConfig(lag_window=20)
    eval_cfg = EvaluationConfig(eval_start_tick=25, min_history_days=21)
    baselines_cfg = BaselinesConfig(retrain_every_days=10)
    lgbm_cfg = LightGBMConfig(
        num_leaves=15,
        learning_rate=0.05,
        n_estimators=10,
        min_child_samples=5,
    )

    captured_kwargs: dict[str, Any] = {}
    captured_fit_kwargs: dict[str, Any] = {}
    captured_X: list[np.ndarray] = []

    orig_init = lgb.LGBMRegressor.__init__
    orig_fit = lgb.LGBMRegressor.fit

    def spy_init(self: lgb.LGBMRegressor, **kwargs: Any) -> None:
        captured_kwargs.update(kwargs)
        orig_init(self, **kwargs)

    def spy_fit(self: lgb.LGBMRegressor, X: Any, y: Any, **kwargs: Any) -> Any:
        captured_fit_kwargs.update(kwargs)
        captured_X.append(np.asarray(X).copy())
        return orig_fit(self, X, y, **kwargs)

    monkeypatch.setattr(lgb.LGBMRegressor, "__init__", spy_init)
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy_fit)

    forecaster = GlobalLightGBMBaselineForecaster(
        model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42
    )

    for event in StreamSimulator(df, data_config=data_cfg):
        forecaster.update(event)

    expected_kwargs = {
        "objective": "regression_l1",
        "num_leaves": 15,
        "learning_rate": 0.05,
        "n_estimators": 10,
        "min_child_samples": 5,
        "n_jobs": 1,
        "deterministic": True,
        "force_row_wise": True,
        "random_state": 42,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "verbose": -1,
    }
    assert captured_kwargs == expected_kwargs
    assert captured_fit_kwargs.get("categorical_feature") == [27]
    assert len(captured_X) > 0
    assert captured_X[0].shape[1] == 28

    cat_col_values = set(captured_X[0][:, 27])
    expected_indices = {float(forecaster.series_to_idx[sid]) for sid in forecaster.series_to_idx}
    assert cat_col_values == expected_indices


# b. Standardisation
def test_standardisation(monkeypatch: pytest.MonkeyPatch) -> None:
    # 6 business days with demands [10, 10, 30, 30, 10, 30]
    # mean = 120 / 6 = 20.0, scale = std = 10.0
    # lag_window = 3:
    # tick 3: lags [10, 10, 30], target 30 -> std lags [-1, -1, 1], std target 1.0
    # tick 4: lags [10, 30, 30], target 10 -> std lags [-1, 1, 1], std target -1.0
    # tick 5: lags [30, 30, 10], target 30 -> std lags [1, 1, -1], std target 1.0
    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(0, 10), (1, 10), (2, 30), (3, 30), (4, 10), (5, 30)]},
        num_days=6,
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=6,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    model_cfg = ModelConfig(lag_window=3)
    baselines_cfg = BaselinesConfig(retrain_every_days=10)
    lgbm_cfg = LightGBMConfig(num_leaves=2, learning_rate=0.1, n_estimators=1, min_child_samples=1)

    captured_X: list[np.ndarray] = []
    captured_y: list[np.ndarray] = []

    orig_fit = lgb.LGBMRegressor.fit

    def spy_fit(self: lgb.LGBMRegressor, X: Any, y: Any, **kwargs: Any) -> Any:
        captured_X.append(np.asarray(X).copy())
        captured_y.append(np.asarray(y).copy())
        return orig_fit(self, X, y, **kwargs)

    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy_fit)

    forecaster = GlobalLightGBMBaselineForecaster(
        model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42
    )
    for event in StreamSimulator(df, data_config=data_cfg):
        forecaster.update(event)

    # First retrain is at tick eval_start_tick - 1 = 5
    assert len(captured_X) == 1
    assert len(captured_y) == 1
    X_fit = captured_X[0]
    y_fit = captured_y[0]
    assert X_fit.shape[0] == 3
    np.testing.assert_allclose(
        X_fit[:, :3],
        [[-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]],
        atol=1e-5,
    )
    np.testing.assert_allclose(y_fit, [1.0, -1.0, 1.0], atol=1e-5)


# c. Repeat-run determinism
def test_repeat_run_determinism() -> None:
    series_values = {
        ("Cat_01", "W1"): [(t, 100 + int(10 * np.sin(t / 5.0))) for t in range(150)],
        ("Cat_02", "W2"): [(t, 500 + int(30 * np.cos(t / 4.0))) for t in range(150)],
        ("Cat_03", "W1"): [(t, 50 + int(5 * (t % 7))) for t in range(150)],
    }
    df, data_cfg, b_days = _build_series_df(series_values, num_days=150)
    meta_df = _build_meta_df(list(series_values.keys()), b_days[-1])

    model_cfg = ModelConfig(lag_window=5)
    eval_cfg = EvaluationConfig(eval_start_tick=30, min_history_days=10)
    baselines_cfg = BaselinesConfig(retrain_every_days=20)
    lgbm_cfg = LightGBMConfig(
        num_leaves=15,
        learning_rate=0.05,
        n_estimators=30,
        min_child_samples=5,
    )

    f1 = GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42)
    sim1 = StreamSimulator(df, data_config=data_cfg)
    res1 = evaluate_forecaster(sim1, f1, series_meta_df=meta_df, eval_config=eval_cfg)

    f2 = GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42)
    sim2 = StreamSimulator(df, data_config=data_cfg)
    res2 = evaluate_forecaster(sim2, f2, series_meta_df=meta_df, eval_config=eval_cfg)

    assert res1.forecast_result.canonical_hash == res2.forecast_result.canonical_hash
    assert res1.forecast_result.forecasts.equals(res2.forecast_result.forecasts)


# d. Seed sensitivity
def test_seed_sensitivity() -> None:
    # Requires sufficient variability and samples so bagging/feature fraction creates distinct trees
    np.random.seed(42)  # noqa: NPY002
    series_values = {
        ("Cat_01", "W1"): [
            (t, int(100 + 20 * np.sin(t) + np.random.randint(-15, 15)))  # noqa: NPY002
            for t in range(150)
        ],
        ("Cat_02", "W2"): [
            (t, int(200 + 40 * np.cos(t) + np.random.randint(-20, 20)))  # noqa: NPY002
            for t in range(150)
        ],
    }
    df, data_cfg, b_days = _build_series_df(series_values, num_days=150)
    meta_df = _build_meta_df(list(series_values.keys()), b_days[-1])

    model_cfg = ModelConfig(lag_window=5)
    eval_cfg = EvaluationConfig(eval_start_tick=30, min_history_days=10)
    baselines_cfg = BaselinesConfig(retrain_every_days=20)
    lgbm_cfg = LightGBMConfig(
        num_leaves=15,
        learning_rate=0.05,
        n_estimators=30,
        min_child_samples=5,
    )

    f42 = GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42)
    sim42 = StreamSimulator(df, data_config=data_cfg)
    res42 = evaluate_forecaster(sim42, f42, series_meta_df=meta_df, eval_config=eval_cfg)

    f43 = GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=43)
    sim43 = StreamSimulator(df, data_config=data_cfg)
    res43 = evaluate_forecaster(sim43, f43, series_meta_df=meta_df, eval_config=eval_cfg)

    # Must be non-vacuous: verify predictions vary
    fc42 = res42.forecast_result.forecasts["y_pred"].to_numpy()
    assert np.std(fc42) > 1.0, "Predictions should not be constant"
    assert res42.forecast_result.canonical_hash != res43.forecast_result.canonical_hash


# e. Truncation invariance
def test_truncation_invariance() -> None:
    df, data_cfg, b_days = _build_series_df(
        {
            ("Cat_01", "Whse_A"): [(t, 15 + 3 * t) for t in range(15)],
            ("Cat_02", "Whse_B"): [(t, 60 - 2 * t) for t in range(15)],
        },
        num_days=15,
    )
    model_cfg = ModelConfig(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=4,
        min_history_days=4,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=4)
    lgbm_cfg = LightGBMConfig(num_leaves=5, learning_rate=0.1, n_estimators=5, min_child_samples=2)
    tick_dates = list(b_days)

    assert_truncation_invariance(
        lambda sub_df: run_stream_evaluation(
            StreamSimulator(sub_df, data_config=data_cfg),
            GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42),
            eval_cfg,
        ),
        df,
        cut_ticks=[3, 4, 5, 8],
        tick_dates=tick_dates,
        prefix_bytes=lambda res, t, _d: res.issued_bytes_up_to(t),
    )


# f. Fallbacks: cold start, unindexed/unscaled series, and gaps with fitted model
def test_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    b_days: list[pd.Timestamp] = list(pd.date_range("2012-01-02", periods=10, freq="B"))
    model_cfg = ModelConfig(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=6,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)
    lgbm_cfg = LightGBMConfig(num_leaves=4, learning_rate=0.1, n_estimators=2, min_child_samples=1)

    f = GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42)

    # Ticks 0..5: Feed Cat_Gap and Cat_Norm contiguous observations
    # First retrain happens at tick 5 (eval_start_tick - 1 = 5)
    for t in range(6):
        records = (
            DemandObservation("Cat_Gap", "W1", b_days[t], 10 + t * 2, 10 + t * 2),
            DemandObservation("Cat_Norm", "W2", b_days[t], 100 + t * 2, 100 + t * 2),
        )
        f.update(TickEvent(tick=t, date=b_days[t], records=records))

    # Verify a model is fitted at tick 5
    assert f.fit_count == 1
    assert f._model is not None
    assert ("Cat_Gap", "W1") in f.series_to_idx
    assert ("Cat_Norm", "W2") in f.series_to_idx

    # Tick 6: Cat_Norm observed; Cat_Gap skips tick 6 (gap in last lag_window observations)
    f.update(
        TickEvent(
            tick=6,
            date=b_days[6],
            records=(DemandObservation("Cat_Norm", "W2", b_days[6], 112, 112),),
        )
    )

    # Tick 7:
    # (a) Cat_Gap returns at tick 7 (value 25) -> fitted at 5, but last 3 ticks [4, 5, 7] (gap at 6)
    # (b) Cat_New first seen at tick 7 (value 50) -> no index, no scaler
    # (c) Cat_Norm observed at tick 7 (value 114) -> normal fitted contiguous series [5, 6, 7]
    f.update(
        TickEvent(
            tick=7,
            date=b_days[7],
            records=(
                DemandObservation("Cat_Gap", "W1", b_days[7], 25, 25),
                DemandObservation("Cat_New", "W3", b_days[7], 50, 50),
                DemandObservation("Cat_Norm", "W2", b_days[7], 114, 114),
            ),
        )
    )

    # Stub model.predict to return a known sentinel (7.0)
    sentinel = 7.0
    monkeypatch.setattr(f._model, "predict", lambda X: np.full(len(X), sentinel))

    # Predict at tick 7 for tick 8
    # Track counters before and after predict call
    prev_neural = f.neural_forecast_count
    prev_fallback = f.fallback_forecast_count

    preds = f.predict(b_days[8])

    # (a) Cat_Gap: fitted at tick 5, but gap in last 3 ticks -> persistence value
    assert preds[("Cat_Gap", "W1")] == 25.0

    # (b) Cat_New: first seen after fit at tick 5 (no index/scaler) -> persistence value
    assert preds[("Cat_New", "W3")] == 50.0

    # (c) Cat_Norm: normal fitted contiguous series -> model prediction unscaled (not 114.0)
    scaler_norm = f.scalers[("Cat_Norm", "W2")]
    expected_norm = sentinel * scaler_norm.scale + scaler_norm.mean
    assert expected_norm != 114.0
    assert preds[("Cat_Norm", "W2")] == pytest.approx(expected_norm)

    # Assert exact forecast counters for the call:
    # 1 neural forecast (Cat_Norm) and 2 fallback forecasts (Cat_Gap, Cat_New)
    assert f.neural_forecast_count == prev_neural + 1
    assert f.fallback_forecast_count == prev_fallback + 2


# g. Non-negative clamp
def test_non_negative_clamp(monkeypatch: pytest.MonkeyPatch) -> None:
    df, data_cfg, b_days = _build_series_df(
        {("Cat_A", "W1"): [(t, 10) for t in range(10)]},
        num_days=10,
    )
    model_cfg = ModelConfig(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=5,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=5)
    lgbm_cfg = LightGBMConfig(num_leaves=2, learning_rate=0.1, n_estimators=1, min_child_samples=1)

    f = GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42)
    for event in StreamSimulator(df, data_config=data_cfg):
        f.update(event)

    # Stub predict of the fitted model to return a large negative value
    assert f._model is not None
    monkeypatch.setattr(f._model, "predict", lambda X: np.full(len(X), -100.0))

    preds = f.predict(b_days[-1])
    assert preds[("Cat_A", "W1")] == 0.0


# h. Un-scaling
def test_unscaling(monkeypatch: pytest.MonkeyPatch) -> None:
    # 6 days: values [10, 10, 30, 30, 10, 30] -> mean=20.0, scale=10.0
    df, data_cfg, b_days = _build_series_df(
        {("Cat_A", "W1"): [(0, 10), (1, 10), (2, 30), (3, 30), (4, 10), (5, 30)]},
        num_days=6,
    )
    model_cfg = ModelConfig(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=6,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)
    lgbm_cfg = LightGBMConfig(num_leaves=2, learning_rate=0.1, n_estimators=1, min_child_samples=1)

    f = GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42)
    for event in StreamSimulator(df, data_config=data_cfg):
        f.update(event)

    assert f._model is not None
    scaler = f.scalers[("Cat_A", "W1")]
    # Stub model.predict to return constant 2.0
    monkeypatch.setattr(f._model, "predict", lambda X: np.full(len(X), 2.0))

    preds = f.predict(b_days[-1])
    expected = 2.0 * scaler.scale + scaler.mean
    assert preds[("Cat_A", "W1")] == pytest.approx(expected)


# i. Schedule parity with FullRetrainBaselineForecaster
def test_schedule_parity() -> None:
    df, data_cfg, _ = _build_series_df(
        {
            ("Cat_A", "W1"): [(t, 10 + t) for t in range(50)],
            ("Cat_B", "W2"): [(t, 20 + 2 * t) for t in range(50)],
        },
        num_days=50,
    )
    model_cfg = ModelConfig(lag_window=5)
    eval_cfg = EvaluationConfig(
        eval_start_tick=15,
        min_history_days=10,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)
    lgbm_cfg = LightGBMConfig(num_leaves=5, learning_rate=0.1, n_estimators=5, min_child_samples=2)

    f_lgbm = GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42)
    f_neural = FullRetrainBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, seed=42)

    for event in StreamSimulator(df, data_config=data_cfg):
        f_lgbm.update(event)
        f_neural.update(event)

    expected_ticks = retrain_ticks(eval_cfg.eval_start_tick, baselines_cfg.retrain_every_days, 49)
    assert f_lgbm.fit_count == len(expected_ticks)
    assert f_lgbm.fit_count == f_neural.fit_count
    assert f_lgbm.series_to_idx == f_neural.series_to_idx
    assert f_lgbm.scalers == f_neural.scalers


# j. Series first seen after fit gets persistence then enters model
def test_series_first_seen_after_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Eval start tick 10. First retrain at tick 9. Next retrain at tick 19.
    # Cat_A runs ticks 0..25.
    # Cat_B first appears at tick 10.
    b_days: list[pd.Timestamp] = list(pd.date_range("2012-01-02", periods=25, freq="B"))
    model_cfg = ModelConfig(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=10,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)
    lgbm_cfg = LightGBMConfig(num_leaves=4, learning_rate=0.1, n_estimators=5, min_child_samples=2)

    f = GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42)

    for t in range(10):
        f.update(
            TickEvent(
                tick=t,
                date=b_days[t],
                records=(DemandObservation("Cat_A", "W1", b_days[t], 10 + t, 10 + t),),
            )
        )

    # First retrain happened at tick 9. Cat_B is not observed yet.
    assert ("Cat_B", "W2") not in f.series_to_idx
    assert f._model is not None

    # Introduce Cat_B at tick 10 through 18
    for t in range(10, 19):
        f.update(
            TickEvent(
                tick=t,
                date=b_days[t],
                records=(
                    DemandObservation("Cat_A", "W1", b_days[t], 10 + t, 10 + t),
                    DemandObservation("Cat_B", "W2", b_days[t], 50 + t, 50 + t),
                ),
            )
        )

    # Cat_B has 9 observations (>= lag_window 3) but retrain has not occurred yet
    assert ("Cat_B", "W2") not in f.series_to_idx

    # Stub predict of the fitted model to return sentinel 5.0
    monkeypatch.setattr(f._model, "predict", lambda X: np.full(len(X), 5.0))
    prev_neural = f.neural_forecast_count
    prev_fallback = f.fallback_forecast_count

    preds_before_retrain = f.predict(b_days[19])

    # Cat_A is fitted: uses LightGBM path
    scaler_A = f.scalers[("Cat_A", "W1")]
    expected_A_before = 5.0 * scaler_A.scale + scaler_A.mean
    assert expected_A_before != 10 + 18  # not persistence
    assert preds_before_retrain[("Cat_A", "W1")] == pytest.approx(expected_A_before)

    # Cat_B is not in model: gets persistence
    assert preds_before_retrain[("Cat_B", "W2")] == 50 + 18

    # Exactly 1 neural forecast and 1 fallback forecast
    assert f.neural_forecast_count == prev_neural + 1
    assert f.fallback_forecast_count == prev_fallback + 1

    # Tick 19 is next retrain tick (9 + 10 = 19)
    f.update(
        TickEvent(
            tick=19,
            date=b_days[19],
            records=(
                DemandObservation("Cat_A", "W1", b_days[19], 10 + 19, 10 + 19),
                DemandObservation("Cat_B", "W2", b_days[19], 50 + 19, 50 + 19),
            ),
        )
    )

    # Now Cat_B has entered the model
    assert ("Cat_B", "W2") in f.series_to_idx
    assert ("Cat_B", "W2") in f.scalers
    assert f._model is not None

    # After retrain, both Cat_A and Cat_B use the LightGBM path
    monkeypatch.setattr(f._model, "predict", lambda X: np.full(len(X), 6.0))
    prev_neural_post = f.neural_forecast_count
    prev_fallback_post = f.fallback_forecast_count

    preds_after_retrain = f.predict(b_days[20])
    expected_A_after = 6.0 * scaler_A.scale + scaler_A.mean
    scaler_B = f.scalers[("Cat_B", "W2")]
    expected_B_after = 6.0 * scaler_B.scale + scaler_B.mean
    assert preds_after_retrain[("Cat_A", "W1")] == pytest.approx(expected_A_after)
    assert preds_after_retrain[("Cat_B", "W2")] == pytest.approx(expected_B_after)
    assert preds_after_retrain[("Cat_B", "W2")] != 50 + 19  # no longer persistence

    assert f.neural_forecast_count == prev_neural_post + 2
    assert f.fallback_forecast_count == prev_fallback_post + 0


# k. Compute accounting
def test_compute_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    import driftcl.baselines.gbm as gbm_module

    fake_time = 100.0

    def fake_perf_counter() -> float:
        nonlocal fake_time
        fake_time += 1.5
        return fake_time

    fake_clock = types.SimpleNamespace(perf_counter=fake_perf_counter)
    monkeypatch.setattr(gbm_module, "time", fake_clock)

    df, data_cfg, _ = _build_series_df(
        {("Cat_A", "W1"): [(t, 10 + t) for t in range(25)]},
        num_days=25,
    )
    model_cfg = ModelConfig(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=6,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=8)
    lgbm_cfg = LightGBMConfig(num_leaves=4, learning_rate=0.1, n_estimators=7, min_child_samples=2)

    captured_booster_rounds: list[int] = []
    orig_fit = lgb.LGBMRegressor.fit

    def spy_fit(self: lgb.LGBMRegressor, X: Any, y: Any, **kwargs: Any) -> Any:
        res = orig_fit(self, X, y, **kwargs)
        captured_booster_rounds.append(int(self.booster_.current_iteration()))
        return res

    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy_fit)

    f = GlobalLightGBMBaselineForecaster(model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42)

    for event in StreamSimulator(df, data_config=data_cfg):
        f.update(event)

    # Retrain ticks: 5, 13, 21 -> 3 fits
    assert f.fit_count == 3
    # Fake clock advanced 1.5s per fit -> 3 * 1.5 = 4.5s
    assert f.fit_wall_time_seconds_total == pytest.approx(4.5)

    assert f._model is not None
    # Booster trained rounds recorded across fits:
    assert len(captured_booster_rounds) == 3
    # Proves optimizer_steps_total tracks sum of rounds actually trained:
    assert f.optimizer_steps_total == sum(captured_booster_rounds)
    # Notice: fit 0 has 3 samples and only trained 1 round, so sum is 1 + 7 + 7 = 15 < 3 * 7 = 21
    assert f.optimizer_steps_total == 15

    # Compute expected rows independently from the fixture:
    # ("Cat_A", "W1") has contiguous records for ticks 0..24.
    # For a fit at tick T with lag_window=3, valid target ticks are in [3, T],
    # producing exactly (T - 3 + 1) rows per fit.
    lag_w = 3
    fit_ticks = [5, 13, 21]
    expected_rows_per_fit = [t - lag_w + 1 for t in fit_ticks]  # [3, 11, 19]
    expected_train_samples = sum(
        rows * rounds
        for rows, rounds in zip(expected_rows_per_fit, captured_booster_rounds, strict=True)
    )
    assert f.train_samples_total == expected_train_samples
    assert f.train_samples_total == 3 * 1 + 11 * 7 + 19 * 7  # 213

    # Test case where LightGBM trains fewer rounds than configured (constant target):
    # Constant target yields current_iteration() == 1 even when n_estimators == 10
    df_const, data_cfg_const, _ = _build_series_df(
        {("Cat_Const", "W1"): [(t, 5) for t in range(10)]},
        num_days=10,
    )
    eval_cfg_const = EvaluationConfig(
        eval_start_tick=5,
        min_history_days=2,
        min_eval_days=1,
        mase_seasonal_period=1,
        mase_warmup_days=None,
    )
    baselines_cfg_const = BaselinesConfig(retrain_every_days=10)
    lgbm_cfg_const = LightGBMConfig(
        num_leaves=4, learning_rate=0.1, n_estimators=10, min_child_samples=2
    )

    f_const = GlobalLightGBMBaselineForecaster(
        model_cfg, eval_cfg_const, baselines_cfg_const, lgbm_cfg_const, seed=42
    )
    for event in StreamSimulator(df_const, data_config=data_cfg_const):
        f_const.update(event)

    # 1 fit at tick 4 (eval_start_tick - 1)
    assert f_const.fit_count == 1
    assert f_const._model is not None
    actual_rounds = int(f_const._model.booster_.current_iteration())
    assert actual_rounds == 1  # fewer than configured 10
    assert f_const.optimizer_steps_total == 1
    # 2 target ticks in [3, 4] * 1 round actually trained = 2 samples
    assert f_const.train_samples_total == 2 * 1


# l. Protocol satisfaction and evaluate_forecaster end-to-end
def test_forecaster_protocol_and_evaluation() -> None:
    series_values = {
        ("Cat_01", "W1"): [(t, 20 + t) for t in range(30)],
    }
    df, data_cfg, b_days = _build_series_df(series_values, num_days=30)
    meta_df = _build_meta_df(list(series_values.keys()), b_days[-1])

    model_cfg = ModelConfig(lag_window=3)
    eval_cfg = EvaluationConfig(
        eval_start_tick=10,
        min_history_days=6,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)
    lgbm_cfg = LightGBMConfig(num_leaves=4, learning_rate=0.1, n_estimators=5, min_child_samples=2)

    forecaster = GlobalLightGBMBaselineForecaster(
        model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42
    )
    assert isinstance(forecaster, Forecaster)
    assert forecaster.net is None

    sim = StreamSimulator(df, data_config=data_cfg)
    report = evaluate_forecaster(
        sim,
        forecaster,
        series_meta_df=meta_df,
        eval_config=eval_cfg,
        model_name=forecaster.name,
    )

    assert report.forecast_result.model_name == "lightgbm"
    assert report.forecast_result.canonical_hash != ""
    assert forecaster.neural_forecast_count > 0


# m. Feature vector layout in training and inference
def test_predict_feature_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    sid1 = ("Cat_01", "W1")
    sid2 = ("Cat_02", "W2")
    series_values = {
        sid1: [(t, 100 + t * 5) for t in range(30)],
        sid2: [(t, 500 + t * 10) for t in range(30)],
    }
    df, data_cfg, b_days = _build_series_df(series_values, num_days=30)
    model_cfg = ModelConfig(lag_window=20)
    eval_cfg = EvaluationConfig(
        eval_start_tick=25,
        min_history_days=21,
        min_eval_days=1,
        mase_seasonal_period=5,
        mase_warmup_days=None,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=10)
    lgbm_cfg = LightGBMConfig(
        num_leaves=15,
        learning_rate=0.05,
        n_estimators=5,
        min_child_samples=2,
    )

    captured_fit_X: list[np.ndarray] = []
    orig_fit = lgb.LGBMRegressor.fit

    def spy_fit(self: lgb.LGBMRegressor, X: Any, y: Any, **kwargs: Any) -> Any:
        captured_fit_X.append(np.asarray(X).copy())
        return orig_fit(self, X, y, **kwargs)

    captured_pred_X: list[np.ndarray] = []
    orig_predict = lgb.LGBMRegressor.predict

    def spy_predict(self: lgb.LGBMRegressor, X: Any, **kwargs: Any) -> Any:
        captured_pred_X.append(np.asarray(X).copy())
        return orig_predict(self, X, **kwargs)

    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy_fit)
    monkeypatch.setattr(lgb.LGBMRegressor, "predict", spy_predict)

    forecaster = GlobalLightGBMBaselineForecaster(
        model_cfg, eval_cfg, baselines_cfg, lgbm_cfg, seed=42
    )

    # Stream through tick 24 (triggers fit at tick eval_start_tick - 1 = 24)
    sim = StreamSimulator(df, data_config=data_cfg)
    for event in sim:
        forecaster.update(event)
        if event.tick == 24:
            break

    # 1. Assert training X layout:
    assert len(captured_fit_X) == 1
    X_train = captured_fit_X[0]
    # For lag_window=20 and fit_tick=24, each series has 5 target ticks [20..24] -> 10 rows
    assert X_train.shape == (10, 28)
    idx1 = forecaster.series_to_idx[sid1]
    idx2 = forecaster.series_to_idx[sid2]
    assert idx1 != idx2
    # Training X column 27 contains both indices
    assert set(np.unique(X_train[:, 27])) == {float(idx1), float(idx2)}

    # 2. Assert predict X layout:
    next_date = b_days[25]
    forecaster.predict(next_date)
    assert len(captured_pred_X) == 1
    X_pred = captured_pred_X[0]
    # Rows follow sorted series keys: sid1 ("Cat_01", "W1") is row 0, sid2 ("Cat_02", "W2") is row 1
    assert X_pred.shape == (2, 28)

    # Column 27 equals series index and indices differ
    assert X_pred[0, 27] == float(idx1)
    assert X_pred[1, 27] == float(idx2)
    assert X_pred[0, 27] != X_pred[1, 27]
    assert X_pred[0, 27] != 0.0 or X_pred[1, 27] != 0.0

    # Columns 0..19: standardised lags (ticks 5..24) using each series' own scaler
    raw_lags1 = np.asarray([100 + t * 5 for t in range(5, 25)], dtype=np.float32)
    scaler1 = forecaster.scalers[sid1]
    expected_scaled_lags1 = (raw_lags1 - scaler1.mean) / scaler1.scale
    np.testing.assert_allclose(X_pred[0, :20], expected_scaled_lags1, atol=1e-5)

    raw_lags2 = np.asarray([500 + t * 10 for t in range(5, 25)], dtype=np.float32)
    scaler2 = forecaster.scalers[sid2]
    expected_scaled_lags2 = (raw_lags2 - scaler2.mean) / scaler2.scale
    np.testing.assert_allclose(X_pred[1, :20], expected_scaled_lags2, atol=1e-5)

    # Columns 20..26: calendar features of next_date for both rows
    expected_pred_cal = build_calendar_features(next_date)
    np.testing.assert_allclose(X_pred[0, 20:27], expected_pred_cal, atol=1e-5)
    np.testing.assert_allclose(X_pred[1, 20:27], expected_pred_cal, atol=1e-5)
