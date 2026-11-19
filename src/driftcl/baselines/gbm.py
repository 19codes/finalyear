"""Global LightGBM baseline forecaster (D-021, D-024)."""

from __future__ import annotations

import time
from collections.abc import Mapping

import lightgbm as lgb
import numpy as np
import pandas as pd

from driftcl.baselines.neural import (
    CALENDAR_DIM,
    FullRetrainBaselineForecaster,
    TrainingWindow,
    build_calendar_features,
)
from driftcl.config import BaselinesConfig, EvaluationConfig, LightGBMConfig, ModelConfig
from driftcl.evaluation.harness import SeriesKey


class GlobalLightGBMBaselineForecaster(FullRetrainBaselineForecaster):
    """Causal global LightGBM baseline forecaster implementing the Forecaster protocol.

    Reuses causal history tracking, frozen per-series scalers, cold-start persistence fallback,
    and non-negative clamping from FullRetrainBaselineForecaster.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        evaluation_config: EvaluationConfig,
        baselines_config: BaselinesConfig,
        lgbm_config: LightGBMConfig,
        *,
        seed: int = 42,
    ) -> None:
        super().__init__(model_config, evaluation_config, baselines_config, seed=seed)
        self.name = "lightgbm"
        self.lgbm_config = lgbm_config
        self._model: lgb.LGBMRegressor | None = None

    @property
    def model(self) -> lgb.LGBMRegressor | None:
        """The currently fitted LightGBM Regressor instance, or None if not fitted yet."""
        return self._model

    def fit_on_history(
        self,
        fit_tick: int,
        *,
        target_start_tick: int = 0,
        reset_weights: bool = True,
    ) -> None:
        """Fit a fresh global LightGBM model on history with tick <= fit_tick (D-024)."""
        t0 = time.perf_counter()
        try:
            eligible_series = sorted(
                (
                    sid
                    for sid in self._observed_series
                    if self._ticks[sid] and self._ticks[sid][0] <= fit_tick
                ),
                key=lambda sid: (self._ticks[sid][0], sid),
            )

            all_windows: list[TrainingWindow] = []
            for sid in eligible_series:
                all_windows.extend(
                    self.build_training_windows(
                        sid,
                        min_target_tick=target_start_tick,
                        max_target_tick=fit_tick,
                    )
                )

            self._fit_count += 1

            if not all_windows:
                return

            window_series = sorted(
                {w.series_id for w in all_windows},
                key=lambda sid: (self._ticks[sid][0], sid),
            )
            for sid in window_series:
                self._assign_series_index(sid)
                self._fit_frozen_scaler_if_missing(sid, fit_tick=fit_tick)

            n_samples = len(all_windows)
            lag_w = self.model_config.lag_window
            cat_col = lag_w + CALENDAR_DIM

            X = np.empty((n_samples, cat_col + 1), dtype=np.float32)
            y = np.empty(n_samples, dtype=np.float32)

            for i, win in enumerate(all_windows):
                scaler = self._scalers[win.series_id]
                X[i, :lag_w] = (win.lags - scaler.mean) / scaler.scale
                X[i, lag_w:cat_col] = win.calendar
                X[i, cat_col] = float(self._series_to_idx[win.series_id])
                y[i] = (win.target - scaler.mean) / scaler.scale

            model = lgb.LGBMRegressor(
                objective="regression_l1",
                num_leaves=self.lgbm_config.num_leaves,
                learning_rate=self.lgbm_config.learning_rate,
                n_estimators=self.lgbm_config.n_estimators,
                min_child_samples=self.lgbm_config.min_child_samples,
                n_jobs=1,
                deterministic=True,
                force_row_wise=True,
                random_state=self.seed,
                bagging_fraction=0.8,
                bagging_freq=1,
                feature_fraction=0.8,
                verbose=-1,
            )
            model.fit(X, y, categorical_feature=[cat_col])
            self._model = model

            rounds_trained = int(self._model.booster_.current_iteration())
            self._optimizer_steps_total += rounds_trained
            self._train_samples_total += n_samples * rounds_trained
        finally:
            self._fit_wall_time_seconds_total += time.perf_counter() - t0

    def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
        """Predict one step ahead (next_date) for all series observed so far."""
        if self._last_tick is None:
            return {}

        lag_w = self.model_config.lag_window
        cat_col = lag_w + CALENDAR_DIM
        cal_feat = build_calendar_features(next_date)
        is_eval = (self._last_tick + 1) >= self.evaluation_config.eval_start_tick

        preds: dict[SeriesKey, float] = {}
        lgb_sids: list[SeriesKey] = []
        lgb_features: list[np.ndarray] = []

        for sid in sorted(self._observed_series):
            idx = self._series_to_idx.get(sid)
            scaler = self._scalers.get(sid)
            if (
                self._model is not None
                and idx is not None
                and scaler is not None
                and self._has_contiguous_inference_window(sid)
            ):
                raw_lags = np.asarray(self._values[sid][-lag_w:], dtype=np.float32)
                scaled_lags = (raw_lags - scaler.mean) / scaler.scale
                feat = np.empty(cat_col + 1, dtype=np.float32)
                feat[:lag_w] = scaled_lags
                feat[lag_w:cat_col] = cal_feat
                feat[cat_col] = float(idx)
                lgb_sids.append(sid)
                lgb_features.append(feat)
                if is_eval:
                    self.neural_forecast_count += 1
            else:
                preds[sid] = max(0.0, float(self._values[sid][-1]))
                if is_eval:
                    self.fallback_forecast_count += 1

        if lgb_sids:
            assert self._model is not None
            X_pred = np.stack(lgb_features, axis=0)
            scaled_out = np.asarray(self._model.predict(X_pred))
            for sid, y_scaled in zip(lgb_sids, scaled_out, strict=True):
                scaler = self._scalers[sid]
                y_raw = float(y_scaled) * scaler.scale + scaler.mean
                preds[sid] = max(0.0, y_raw)

        return preds
