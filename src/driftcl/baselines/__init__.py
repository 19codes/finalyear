"""Baseline and reference forecaster implementations."""

from __future__ import annotations

from driftcl.baselines.gbm import GlobalLightGBMBaselineForecaster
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
    "LightGBMConfig",
    "NaiveRetrainBaselineForecaster",
    "PersistenceForecaster",
    "SeasonalNaiveForecaster",
    "SelectionCandidateResult",
    "SelectionResult",
    "StaticBaselineForecaster",
    "count_model_parameters",
    "is_candidate_eligible",
    "is_retrain_tick",
    "load_selected_model_config",
    "retrain_ticks",
    "run_selection",
    "select_best_candidate",
]
