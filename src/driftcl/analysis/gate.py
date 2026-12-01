"""Verification gate, stream context loading, and metric comparison (D-026 items 1, 3)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.typing import NDArray

from driftcl.analysis.panel import SeriesKey
from driftcl.config import DataConfig, EvaluationConfig, SimulatorConfig
from driftcl.evaluation.harness import (
    StreamForecastResult,
    _format_series_key,
    score_forecast_result,
)
from driftcl.evaluation.mlflow_logger import reconstruct_forecasts_df_from_parquet
from driftcl.simulator import StreamSimulator


class GateError(RuntimeError):
    """Raised when recomputed metrics or series counts mismatch logged values (D-026 item 3)."""


@dataclass(frozen=True)
class StreamContext:
    """Pre-evaluation stream history and series metadata for scoring (D-026 items 1, 3)."""

    history_by_series: dict[SeriesKey, NDArray[np.float64]]
    first_seen_tick: dict[SeriesKey, int]
    tiers: Mapping[SeriesKey, str]
    series_meta_df: pd.DataFrame


@dataclass(frozen=True)
class TierSummary:
    """Unmasked tier metrics and series counts for gating (D-026 item 3).

    Valid-series counts are not logged by the logger, so gating against logged values
    uses series_count only.
    """

    macro_mae: float
    macro_mase: float
    n_valid_mae: int | None = None
    n_valid_mase: int | None = None
    series_count: int | None = None


def load_stream_context(
    processed_dir: Path | str,
    eval_config: EvaluationConfig,
    simulator_config: SimulatorConfig | None = None,
    data_config: DataConfig | None = None,
) -> StreamContext:
    """Replay StreamSimulator up to eval_start_tick to collect pre-eval history (D-026 items 1, 3).

    Pass the same simulator_config and data_config as the run being analysed (None means library
    defaults, which may differ from the project config). Collects pre-evaluation history
    (records with tick < eval_start_tick) and first_seen_tick.
    """
    p_dir = Path(processed_dir)
    meta_path = p_dir / "series_meta.parquet"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing {meta_path}")

    series_meta_df = pq.read_table(meta_path).to_pandas()

    tiers: dict[SeriesKey, str] = {}
    for c_val, w_val, t_val in zip(
        series_meta_df["category"],
        series_meta_df["warehouse"],
        series_meta_df["tier"],
        strict=True,
    ):
        tiers[(str(c_val), str(w_val))] = str(t_val)

    sim = StreamSimulator.from_parquet(p_dir, config=simulator_config, data_config=data_config)

    first_seen_tick: dict[SeriesKey, int] = {}
    history_buffers: dict[SeriesKey, list[float]] = {}

    for event in sim:
        for rec in event.records:
            sid: SeriesKey = (str(rec.category), str(rec.warehouse))
            if sid not in first_seen_tick:
                first_seen_tick[sid] = event.tick
            if event.tick < eval_config.eval_start_tick:
                history_buffers.setdefault(sid, []).append(float(rec.demand))

    history_by_series: dict[SeriesKey, NDArray[np.float64]] = {
        sid: np.asarray(history_buffers.get(sid, []), dtype=np.float64)
        for sid in sorted(first_seen_tick.keys(), key=_format_series_key)
    }

    return StreamContext(
        history_by_series=history_by_series,
        first_seen_tick=first_seen_tick,
        tiers=tiers,
        series_meta_df=series_meta_df,
    )


def score_forecasts_like_logger(
    forecasts_df: pd.DataFrame | Path | str,
    context: StreamContext,
    eval_config: EvaluationConfig,
) -> dict[str, TierSummary]:
    """Rebuild StreamForecastResult and score unmasked metrics identically to logger.

    Implements D-026 items 1, 3. Reconstructs the series column using
    reconstruct_forecasts_df_from_parquet layout, invokes score_forecast_result with
    context metadata, and returns TierSummary per tier.
    """
    if isinstance(forecasts_df, (Path, str)):
        table_df = reconstruct_forecasts_df_from_parquet(forecasts_df)
    else:
        table_df = forecasts_df.copy()
        if "category" in table_df.columns and "warehouse" in table_df.columns:
            if "series" not in table_df.columns:
                table_df["series"] = list(
                    zip(table_df["category"], table_df["warehouse"], strict=True)
                )
                table_df = table_df.drop(columns=["category", "warehouse"])
            cols = [
                c
                for c in ["tick", "date", "series", "y_true", "y_pred", "scored"]
                if c in table_df.columns
            ]
            extra_cols = [c for c in table_df.columns if c not in cols]
            table_df = cast(pd.DataFrame, table_df[cols + extra_cols])

    n_ticks = len(table_df["tick"].unique()) if not table_df.empty else 0
    forecast_result = StreamForecastResult(
        model_name="evaluated",
        eval_start_tick=eval_config.eval_start_tick,
        n_ticks=n_ticks,
        forecasts=table_df,
        issued_forecasts=(),
        history_by_series=cast(dict[Any, Any], context.history_by_series),
        first_seen_tick=cast(dict[Any, int], context.first_seen_tick),
        canonical_hash="",
    )

    report = score_forecast_result(
        forecast_result=forecast_result,
        series_meta_df=context.series_meta_df,
        eval_config=eval_config,
    )

    summaries: dict[str, TierSummary] = {}
    for tier_name in ("core", "extended", "sparse", "all"):
        if tier_name in report.by_tier:
            unm = report.by_tier[tier_name].unmasked_metrics
            summaries[tier_name] = TierSummary(
                macro_mae=float(unm.macro_mae),
                macro_mase=float(unm.macro_mase),
                n_valid_mae=int(unm.n_series_valid_mae),
                n_valid_mase=int(unm.n_series_valid_mase),
                series_count=int(unm.n_series_in_cohort),
            )

    return summaries


def compare_to_logged(
    recomputed: Mapping[str, TierSummary],
    logged: Mapping[str, TierSummary],
    rtol: float = 1e-9,
) -> None:
    """Verify that recomputed tier summaries match logged values (D-026 items 3, 4).

    Raises GateError listing every mismatch. Counts must match exactly; floats match
    within relative tolerance (NaN equals NaN).
    """
    mismatches: list[str] = []

    all_tiers = sorted(set(recomputed.keys()) | set(logged.keys()))
    for tier in all_tiers:
        if tier not in recomputed:
            mismatches.append(f"Tier '{tier}' missing from recomputed summaries")
            continue
        if tier not in logged:
            mismatches.append(f"Tier '{tier}' missing from logged summaries")
            continue

        r = recomputed[tier]
        lg = logged[tier]

        # Float check: macro_mae
        if math.isnan(r.macro_mae) != math.isnan(lg.macro_mae):
            mismatches.append(
                f"[{tier}] macro_mae mismatch: recomputed={r.macro_mae}, logged={lg.macro_mae}"
            )
        elif not math.isnan(r.macro_mae):
            diff = abs(r.macro_mae - lg.macro_mae)
            denom = max(abs(r.macro_mae), abs(lg.macro_mae))
            if denom > 0 and (diff / denom) > rtol:
                mismatches.append(
                    f"[{tier}] macro_mae relative mismatch {diff / denom:.2e} > {rtol:.2e}: "
                    f"recomputed={r.macro_mae}, logged={lg.macro_mae}"
                )

        # Float check: macro_mase
        if math.isnan(r.macro_mase) != math.isnan(lg.macro_mase):
            mismatches.append(
                f"[{tier}] macro_mase mismatch: recomputed={r.macro_mase}, logged={lg.macro_mase}"
            )
        elif not math.isnan(r.macro_mase):
            diff = abs(r.macro_mase - lg.macro_mase)
            denom = max(abs(r.macro_mase), abs(lg.macro_mase))
            if denom > 0 and (diff / denom) > rtol:
                mismatches.append(
                    f"[{tier}] macro_mase relative mismatch {diff / denom:.2e} > {rtol:.2e}: "
                    f"recomputed={r.macro_mase}, logged={lg.macro_mase}"
                )

        # Counts: series_count (if present in both)
        if (
            r.series_count is not None
            and lg.series_count is not None
            and r.series_count != lg.series_count
        ):
            mismatches.append(
                f"[{tier}] series_count mismatch: recomputed={r.series_count}, "
                f"logged={lg.series_count}"
            )

        # Counts: n_valid_mae (if present in both)
        if (
            r.n_valid_mae is not None
            and lg.n_valid_mae is not None
            and r.n_valid_mae != lg.n_valid_mae
        ):
            mismatches.append(
                f"[{tier}] n_valid_mae mismatch: recomputed={r.n_valid_mae}, "
                f"logged={lg.n_valid_mae}"
            )

        # Counts: n_valid_mase (if present in both)
        if (
            r.n_valid_mase is not None
            and lg.n_valid_mase is not None
            and r.n_valid_mase != lg.n_valid_mase
        ):
            mismatches.append(
                f"[{tier}] n_valid_mase mismatch: recomputed={r.n_valid_mase}, "
                f"logged={lg.n_valid_mase}"
            )

    if mismatches:
        raise GateError("Gate check failed with mismatches:\n  " + "\n  ".join(mismatches))


def logged_tier_summary(metrics: Mapping[str, float]) -> dict[str, TierSummary]:
    """Extract TierSummary mapping from MLflow logged metrics dict (D-026 item 3)."""
    tiers = ("core", "extended", "sparse", "all")
    out: dict[str, TierSummary] = {}
    for t in tiers:
        mae_key = f"unmasked_{t}_macro_mae"
        mase_key = f"unmasked_{t}_macro_mase"
        count_key = f"unmasked_{t}_series_count"

        if mae_key not in metrics or mase_key not in metrics:
            continue

        macro_mae = float(metrics[mae_key])
        macro_mase = float(metrics[mase_key])
        sc = int(metrics[count_key]) if count_key in metrics else None

        nv_mae_key = f"unmasked_{t}_n_valid_mae"
        nv_mase_key = f"unmasked_{t}_n_valid_mase"
        nv_mae = int(metrics[nv_mae_key]) if nv_mae_key in metrics else None
        nv_mase = int(metrics[nv_mase_key]) if nv_mase_key in metrics else None

        out[t] = TierSummary(
            macro_mae=macro_mae,
            macro_mase=macro_mase,
            n_valid_mae=nv_mae,
            n_valid_mase=nv_mase,
            series_count=sc,
        )

    return out
