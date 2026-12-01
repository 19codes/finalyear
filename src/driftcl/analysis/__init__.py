"""Analysis library for the pre-registered forecast analysis protocol (D-026)."""

from __future__ import annotations

from driftcl.analysis.bootstrap import (
    log_mae_ratio,
    lower_volume_point,
    lower_volume_samples,
    macro_metric_point,
    macro_metric_samples,
    make_block_weights,
    paired_difference,
    paired_macro_samples,
    percentile_interval,
    spearman_rho,
    spearman_rows,
    weighted_series_mae,
)
from driftcl.analysis.gate import (
    GateError,
    StreamContext,
    TierSummary,
    compare_to_logged,
    load_stream_context,
    logged_tier_summary,
    score_forecasts_like_logger,
)
from driftcl.analysis.panel import (
    SeriesInfo,
    SeriesKey,
    assert_same_valid_pattern,
    average_abs_errors,
    build_abs_error_matrix,
    build_series_info,
    tier_mask,
)
from driftcl.analysis.summaries import (
    quantile_summary,
    top_k_share,
    win_counts,
    yearly_macro_mase,
)

__all__ = [
    "GateError",
    "SeriesInfo",
    "SeriesKey",
    "StreamContext",
    "TierSummary",
    "assert_same_valid_pattern",
    "average_abs_errors",
    "build_abs_error_matrix",
    "build_series_info",
    "compare_to_logged",
    "load_stream_context",
    "log_mae_ratio",
    "logged_tier_summary",
    "lower_volume_point",
    "lower_volume_samples",
    "macro_metric_point",
    "macro_metric_samples",
    "make_block_weights",
    "paired_difference",
    "paired_macro_samples",
    "percentile_interval",
    "quantile_summary",
    "score_forecasts_like_logger",
    "spearman_rho",
    "spearman_rows",
    "tier_mask",
    "top_k_share",
    "weighted_series_mae",
    "win_counts",
    "yearly_macro_mase",
]
