"""Evaluation metrics, cohort aggregation, and logical-time stream harness."""

from __future__ import annotations

from driftcl.evaluation.harness import (
    EvaluationReport,
    Forecaster,
    IssuedForecast,
    MaskedSeriesInfo,
    StreamForecastResult,
    TierReport,
    build_series_eval_inputs,
    evaluate_forecaster,
    run_stream_evaluation,
    score_forecast_result,
)
from driftcl.evaluation.metrics import (
    CohortMetrics,
    SeriesEvalInput,
    SeriesKey,
    SeriesMetrics,
    compute_mase_scale,
    evaluate_cohort,
    evaluate_series,
    mae,
    mase,
    rmse,
    wape,
)
from driftcl.evaluation.mlflow_logger import log_evaluation_report

__all__ = [
    "CohortMetrics",
    "EvaluationReport",
    "Forecaster",
    "IssuedForecast",
    "MaskedSeriesInfo",
    "SeriesEvalInput",
    "SeriesKey",
    "SeriesMetrics",
    "StreamForecastResult",
    "TierReport",
    "build_series_eval_inputs",
    "compute_mase_scale",
    "evaluate_cohort",
    "evaluate_forecaster",
    "evaluate_series",
    "log_evaluation_report",
    "mae",
    "mase",
    "rmse",
    "run_stream_evaluation",
    "score_forecast_result",
    "wape",
]
