"""Baseline and reference forecaster implementations."""

from __future__ import annotations

from driftcl.baselines.gbm import GlobalLightGBMBaselineForecaster
from driftcl.baselines.gbm_selection import (
    LightGBMCandidateResult,
    LightGBMSelectionResult,
    lightgbm_candidate_key,
    load_selected_lightgbm_config,
    run_lightgbm_selection,
    select_best_lightgbm_candidate,
)
from driftcl.baselines.neural import (
    BaseMLPForecaster,
    FullRetrainBaselineForecaster,
    NaiveRetrainBaselineForecaster,
    StaticBaselineForecaster,
    is_retrain_tick,
    retrain_ticks,
)
from driftcl.baselines.reference import PersistenceForecaster, SeasonalNaiveForecaster
from driftcl.baselines.selection import (
    SelectionCandidateResult,
    SelectionResult,
    count_model_parameters,
    is_candidate_eligible,
    load_selected_model_config,
    run_selection,
    select_best_candidate,
)
from driftcl.config import LightGBMConfig

__all__ = [
    "BaseMLPForecaster",
    "FullRetrainBaselineForecaster",
    "GlobalLightGBMBaselineForecaster",
    "LightGBMCandidateResult",
    "LightGBMConfig",
    "LightGBMSelectionResult",
    "NaiveRetrainBaselineForecaster",
    "PersistenceForecaster",
    "SeasonalNaiveForecaster",
    "SelectionCandidateResult",
    "SelectionResult",
    "StaticBaselineForecaster",
    "count_model_parameters",
    "is_candidate_eligible",
    "is_retrain_tick",
    "lightgbm_candidate_key",
    "load_selected_lightgbm_config",
    "load_selected_model_config",
    "retrain_ticks",
    "run_lightgbm_selection",
    "run_selection",
    "select_best_candidate",
    "select_best_lightgbm_candidate",
]
