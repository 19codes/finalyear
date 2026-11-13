"""Logical-time evaluation harness for streaming forecasters (spec §§5, 6.5, 8; D-017).

Separates strictly causal forecast collection (Stage 1: no metadata or D-013 mask)
from post-hoc metric aggregation and D-013 diagnostic masking (Stage 2).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from driftcl.config import EvaluationConfig
from driftcl.evaluation.metrics import (
    CohortMetrics,
    SeriesEvalInput,
    SeriesKey,
    evaluate_cohort,
)
from driftcl.simulator import TickEvent

FORECAST_COLUMNS = ["tick", "date", "series", "y_true", "y_pred", "scored"]
TIER_ORDER = ("core", "extended", "sparse")


@runtime_checkable
class Forecaster(Protocol):
    """Strictly causal online forecaster driven tick-by-tick by the harness."""

    def update(self, event: TickEvent) -> None:
        """Ingest tick t's realized observations after any scoring of tick t."""
        ...

    def predict(self, next_date: pd.Timestamp) -> Mapping[SeriesKey, float]:
        """Predict demand on next_date (t + 1) for every series observed so far."""
        ...


def _format_series_key(sid: SeriesKey) -> str:
    """Serialize a series key deterministically for canonical byte encoding."""
    if isinstance(sid, tuple):
        return f"{sid[0]}|{sid[1]}"
    return str(sid)


def _format_float_canonical(value: float) -> str:
    """Format a finite float deterministically, normalizing -0.0 to 0.0."""
    if math.isnan(value):
        return "nan"
    norm = 0.0 if value == 0.0 else float(value)
    return repr(norm)


def _snapshot_and_validate_predictions(
    raw_pred: Mapping[SeriesKey, float],
    observed_series: set[SeriesKey],
    *,
    tick: int,
) -> dict[SeriesKey, float]:
    """Copy forecaster output immediately into a plain dict and validate keys/values."""
    if not isinstance(raw_pred, Mapping):
        raise ValueError(f"predict() at tick {tick} must return a Mapping, got {type(raw_pred)}")

    raw_dict = dict(raw_pred)
    pred_keys = set(raw_dict.keys())
    missing = observed_series - pred_keys
    if missing:
        sample = sorted(_format_series_key(k) for k in missing)[:5]
        raise ValueError(
            f"Forecaster output at tick {tick} missing {len(missing)} observed series: {sample}"
        )

    extra = pred_keys - observed_series
    if extra:
        sample = sorted(_format_series_key(k) for k in extra)[:5]
        raise ValueError(
            f"Forecaster output at tick {tick} contains {len(extra)} unexpected extra series: "
            f"{sample}"
        )

    snapshot: dict[SeriesKey, float] = {}
    for sid, val in raw_dict.items():
        if isinstance(val, bool):
            raise ValueError(
                f"Forecast for {_format_series_key(sid)} at tick {tick} cannot be bool"
            )
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Forecast for {_format_series_key(sid)} at tick {tick} is not numeric: {val!r}"
            ) from exc
        if not math.isfinite(fval):
            raise ValueError(
                f"Forecast for {_format_series_key(sid)} at tick {tick} must be finite, got {val!r}"
            )
        snapshot[sid] = 0.0 if fval == 0.0 else fval

    return snapshot


@dataclass(frozen=True)
class IssuedForecast:
    """Snapshot of forecasts issued at the end of tick `issued_tick` for `target_date`."""

    issued_tick: int
    target_date: pd.Timestamp
    predictions: dict[SeriesKey, float]

    def canonical_bytes(self) -> bytes:
        """Serialize issued y_pred values only (no y_true) for truncation invariance."""
        date_str = self.target_date.strftime("%Y-%m-%d")
        if not self.predictions:
            return f"{self.issued_tick}|{date_str}|EMPTY\n".encode()
        lines = [
            f"{self.issued_tick}|{date_str}|{_format_series_key(sid)}|"
            f"{_format_float_canonical(self.predictions[sid])}\n"
            for sid in sorted(self.predictions.keys(), key=_format_series_key)
        ]
        return "".join(lines).encode("utf-8")


@dataclass(frozen=True)
class MaskedSeriesInfo:
    """Diagnostic summary of a series masked under open decision D-013."""

    series_id: SeriesKey
    tier: str
    last_date: pd.Timestamp
    trailing_zero_days: int
    masked_eval_ticks: int
    fully_excluded: bool


@dataclass(frozen=True)
class StreamForecastResult:
    """Output of Stage 1 strictly causal stream replay and forecasting."""

    model_name: str
    eval_start_tick: int
    n_ticks: int
    forecasts: pd.DataFrame
    issued_forecasts: tuple[IssuedForecast, ...]
    history_by_series: dict[SeriesKey, NDArray[np.float64]]
    first_seen_tick: dict[SeriesKey, int]
    canonical_hash: str

    def canonical_bytes_up_to(self, max_tick: int) -> bytes:
        """Serialize forecast table rows with tick <= max_tick deterministically."""
        if self.forecasts.empty:
            return b""
        sub = self.forecasts[self.forecasts["tick"] <= max_tick]
        lines = [
            f"{int(tick)}|{pd.Timestamp(dt).strftime('%Y-%m-%d')}|"
            f"{_format_series_key(sid)}|{float(yt)!r}|"
            f"{_format_float_canonical(float(yp))}|{int(bool(sc))}\n"
            for tick, dt, sid, yt, yp, sc in zip(
                sub["tick"],
                sub["date"],
                sub["series"],
                sub["y_true"],
                sub["y_pred"],
                sub["scored"],
                strict=True,
            )
        ]
        return "".join(lines).encode("utf-8")

    def issued_bytes_up_to(self, max_issued_tick: int) -> bytes:
        """Serialize all forecasts issued at or before max_issued_tick (y_pred only)."""
        chunks = [
            item.canonical_bytes()
            for item in self.issued_forecasts
            if item.issued_tick <= max_issued_tick
        ]
        return b"".join(chunks)


@dataclass(frozen=True)
class TierReport:
    """Side-by-side unmasked (D-012 default) and masked (D-013 diagnostic) metrics per tier."""

    tier: str
    unmasked_inputs: tuple[SeriesEvalInput, ...]
    unmasked_metrics: CohortMetrics
    masked_inputs: tuple[SeriesEvalInput, ...]
    masked_metrics: CohortMetrics


@dataclass(frozen=True)
class EvaluationReport:
    """Complete evaluation report across present tiers and D-013 diagnostic breakdown."""

    forecast_result: StreamForecastResult
    primary_tier: str
    by_tier: dict[str, TierReport]
    masked_series: tuple[MaskedSeriesInfo, ...]
    meta_series_not_streamed: tuple[SeriesKey, ...] = ()


def run_stream_evaluation(
    stream: Iterable[TickEvent],
    forecaster: Forecaster,
    eval_config: EvaluationConfig | None = None,
    *,
    model_name: str = "forecaster",
) -> StreamForecastResult:
    """Execute the strictly causal tick-by-tick evaluation loop (Stage 1).

    At tick t >= eval_start_tick:
      1. Score pending forecast for t against event t's `demand` BEFORE update.
      2. Feed event t to `forecaster.update(event)`.
      3. Call `forecaster.predict(next_date)` and immediately snapshot/validate.

    Accepts no `series_meta_df` or D-013 mask, guaranteeing forecasters cannot observe
    metadata, tiers, retirement dates, or future records.
    """
    cfg = eval_config or EvaluationConfig()

    observed_series: set[SeriesKey] = set()
    first_seen_tick: dict[SeriesKey, int] = {}
    history_buffers: dict[SeriesKey, list[float]] = {}
    pending_pred: dict[SeriesKey, float] | None = None
    pending_target_date: pd.Timestamp | None = None
    issued_forecasts: list[IssuedForecast] = []
    rows: list[dict[str, Any]] = []

    n_ticks = 0
    first_tick: int | None = None
    last_tick: int | None = None
    prev_tick: int | None = None

    for event in stream:
        if prev_tick is not None and event.tick <= prev_tick:
            raise ValueError(
                f"Stream ticks must be strictly increasing, got {event.tick} after {prev_tick}"
            )
        if first_tick is None:
            first_tick = event.tick
        last_tick = event.tick
        prev_tick = event.tick
        n_ticks += 1

        # Step 1: Score pending forecast for tick t BEFORE forecaster sees event t.
        if event.tick >= cfg.eval_start_tick:
            if observed_series and pending_pred is None:
                raise ValueError(
                    f"Missing pending forecast entering eval tick {event.tick}; "
                    "ensure stream covers eval_start_tick - 1"
                )
            if pending_target_date is not None and pending_target_date != event.date:
                raise ValueError(
                    f"Pending forecast target date {pending_target_date} does not match "
                    f"event tick {event.tick} date {event.date}"
                )

            for rec in event.records:
                sid: SeriesKey = (rec.category, rec.warehouse)
                if sid in observed_series:
                    assert pending_pred is not None
                    y_pred = pending_pred[sid]
                    scored = True
                else:
                    # Series' first-appearance tick cannot be forecast (D-012 / D-017).
                    y_pred = float("nan")
                    scored = False
                rows.append(
                    {
                        "tick": int(event.tick),
                        "date": pd.Timestamp(event.date),
                        "series": sid,
                        "y_true": float(rec.demand),
                        "y_pred": float(y_pred),
                        "scored": scored,
                    }
                )

        # Step 2: Record pre-eval history strictly < eval_start_tick, then update forecaster.
        for rec in event.records:
            sid = (rec.category, rec.warehouse)
            if sid not in first_seen_tick:
                first_seen_tick[sid] = event.tick
            observed_series.add(sid)
            if event.tick < cfg.eval_start_tick:
                history_buffers.setdefault(sid, []).append(float(rec.demand))

        forecaster.update(event)

        # Step 3: Issue forecast for next business day, snapshot & validate immediately.
        if event.tick >= cfg.eval_start_tick - 1:
            next_date = cast(pd.Timestamp, event.date + pd.offsets.BDay(1))
            raw_pred = forecaster.predict(next_date)
            snapshot = _snapshot_and_validate_predictions(
                raw_pred, observed_series, tick=event.tick
            )
            issued_forecasts.append(
                IssuedForecast(
                    issued_tick=event.tick,
                    target_date=next_date,
                    predictions=snapshot,
                )
            )
            pending_pred = snapshot
            pending_target_date = next_date

    if n_ticks == 0 or first_tick is None or last_tick is None:
        raise ValueError("Stream emitted no events")
    if cfg.eval_start_tick < first_tick or cfg.eval_start_tick > last_tick:
        raise ValueError(
            f"eval_start_tick ({cfg.eval_start_tick}) must lie within stream ticks "
            f"[{first_tick}, {last_tick}]"
        )

    if rows:
        forecasts_df = pd.DataFrame(rows, columns=FORECAST_COLUMNS)
        forecasts_df["tick"] = forecasts_df["tick"].astype("int64")
        forecasts_df["y_true"] = forecasts_df["y_true"].astype("float64")
        forecasts_df["y_pred"] = forecasts_df["y_pred"].astype("float64")
        forecasts_df["scored"] = forecasts_df["scored"].astype("bool")
        forecasts_df = forecasts_df.sort_values(
            by=["tick", "series"], kind="stable", ignore_index=True
        )
    else:
        forecasts_df = pd.DataFrame(
            {
                "tick": pd.Series(dtype="int64"),
                "date": pd.Series(dtype="datetime64[ns]"),
                "series": pd.Series(dtype="object"),
                "y_true": pd.Series(dtype="float64"),
                "y_pred": pd.Series(dtype="float64"),
                "scored": pd.Series(dtype="bool"),
            }
        )

    history_by_series: dict[SeriesKey, NDArray[np.float64]] = {
        sid: np.asarray(history_buffers.get(sid, []), dtype=np.float64)
        for sid in sorted(first_seen_tick.keys(), key=_format_series_key)
    }

    prelim = StreamForecastResult(
        model_name=model_name,
        eval_start_tick=cfg.eval_start_tick,
        n_ticks=n_ticks,
        forecasts=forecasts_df,
        issued_forecasts=tuple(issued_forecasts),
        history_by_series=history_by_series,
        first_seen_tick=first_seen_tick,
        canonical_hash="",
    )
    digest = hashlib.sha256(prelim.canonical_bytes_up_to(last_tick)).hexdigest()
    return StreamForecastResult(
        model_name=prelim.model_name,
        eval_start_tick=prelim.eval_start_tick,
        n_ticks=prelim.n_ticks,
        forecasts=prelim.forecasts,
        issued_forecasts=prelim.issued_forecasts,
        history_by_series=prelim.history_by_series,
        first_seen_tick=prelim.first_seen_tick,
        canonical_hash=digest,
    )


def build_series_eval_inputs(
    forecast_result: StreamForecastResult,
    series_meta_df: pd.DataFrame | None = None,
    eval_config: EvaluationConfig | None = None,
    *,
    apply_d013_mask: bool = False,
) -> tuple[list[SeriesEvalInput], list[MaskedSeriesInfo]]:
    """Build per-series `SeriesEvalInput` objects from Stage 1 forecasts (Stage 2).

    Default (`apply_d013_mask=False`) reflects D-012 (trailing zeros are real demand;
    only first-appearance ticks are masked). Setting `apply_d013_mask=True` applies
    the diagnostic D-013 caller mask derived from `series_meta_df.last_date`.
    """
    cfg = eval_config or EvaluationConfig()
    forecasts = forecast_result.forecasts

    if apply_d013_mask and series_meta_df is None:
        raise ValueError("series_meta_df must be provided when apply_d013_mask=True")

    meta_tier: dict[SeriesKey, str] = {}
    meta_last_date: dict[SeriesKey, pd.Timestamp] = {}
    if series_meta_df is not None:
        required_cols = {"category", "warehouse", "tier"}
        if apply_d013_mask:
            required_cols.add("last_date")
        missing_cols = sorted(required_cols - set(series_meta_df.columns))
        if missing_cols:
            raise ValueError(f"series_meta_df missing required columns: {missing_cols}")

        if apply_d013_mask:
            for cat, whse, tier_val, ld_val in zip(
                series_meta_df["category"],
                series_meta_df["warehouse"],
                series_meta_df["tier"],
                series_meta_df["last_date"],
                strict=True,
            ):
                sid: SeriesKey = (str(cat), str(whse))
                meta_tier[sid] = str(tier_val)
                meta_last_date[sid] = cast(pd.Timestamp, pd.Timestamp(ld_val))
        else:
            for cat, whse, tier_val in zip(
                series_meta_df["category"],
                series_meta_df["warehouse"],
                series_meta_df["tier"],
                strict=True,
            ):
                sid = (str(cat), str(whse))
                meta_tier[sid] = str(tier_val)

    if forecasts.empty:
        return [], []

    stream_end_date = cast(pd.Timestamp, pd.Timestamp(cast(Any, forecasts["date"].max())))
    inputs: list[SeriesEvalInput] = []
    masked_info: list[MaskedSeriesInfo] = []

    for sid_raw, group_raw in forecasts.groupby("series", sort=True):
        sid = cast(SeriesKey, sid_raw)
        group = cast(pd.DataFrame, group_raw).sort_values("tick", kind="stable")

        tier: str | None = None
        if series_meta_df is not None:
            if sid not in meta_tier:
                raise ValueError(f"Series {sid!r} not found in series_meta_df")
            tier = meta_tier[sid]

        y_true = group["y_true"].to_numpy(dtype=np.float64)
        y_pred = group["y_pred"].to_numpy(dtype=np.float64)
        base_mask = group["scored"].to_numpy(dtype=bool)
        history_y = forecast_result.history_by_series.get(sid, np.empty(0, dtype=np.float64))

        include = True
        exclusion_tag: str | None = None
        eval_mask = base_mask

        if apply_d013_mask:
            last_date = meta_last_date[sid]
            if last_date >= stream_end_date:
                trailing_bdays = 0
            else:
                trailing_bdays = len(pd.date_range(last_date, stream_end_date, freq="B")) - 1

            if trailing_bdays > cfg.d013_trailing_zero_days:
                dates = pd.to_datetime(group["date"])
                active_window_mask = (dates <= last_date).to_numpy(dtype=bool)
                eval_mask = base_mask & active_window_mask
                masked_eval_ticks = int((base_mask & (~active_window_mask)).sum())
                fully_excluded = not bool(np.any(eval_mask))
                if fully_excluded:
                    include = False
                    exclusion_tag = "retired_d013"
                assert tier is not None
                masked_info.append(
                    MaskedSeriesInfo(
                        series_id=sid,
                        tier=tier,
                        last_date=last_date,
                        trailing_zero_days=trailing_bdays,
                        masked_eval_ticks=masked_eval_ticks,
                        fully_excluded=fully_excluded,
                    )
                )

        inputs.append(
            SeriesEvalInput(
                series_id=sid,
                y_true=y_true,
                y_pred=y_pred,
                history_y=history_y,
                eval_mask=eval_mask,
                include=include,
                exclusion_tag=exclusion_tag,
                tier=tier,
            )
        )

    return inputs, masked_info


def score_forecast_result(
    forecast_result: StreamForecastResult,
    series_meta_df: pd.DataFrame | None = None,
    eval_config: EvaluationConfig | None = None,
    *,
    primary_tier: str | None = None,
) -> EvaluationReport:
    """Score Stage 1 forecasts across present tiers + `all`, unmasked vs D-013 masked."""
    cfg = eval_config or EvaluationConfig()
    unmasked_inputs, _ = build_series_eval_inputs(
        forecast_result,
        series_meta_df=series_meta_df,
        eval_config=cfg,
        apply_d013_mask=False,
    )

    if series_meta_df is not None:
        masked_inputs, masked_info = build_series_eval_inputs(
            forecast_result,
            series_meta_df=series_meta_df,
            eval_config=cfg,
            apply_d013_mask=True,
        )
        present_tiers = {inp.tier for inp in unmasked_inputs if inp.tier is not None}
        ordered_tiers = [t for t in TIER_ORDER if t in present_tiers] + sorted(
            t for t in present_tiers if t not in TIER_ORDER
        )
        resolved_primary = "core" if primary_tier is None else primary_tier
        streamed_series = set(forecast_result.first_seen_tick)
        meta_keys = {
            (str(cat), str(whse))
            for cat, whse in zip(
                series_meta_df["category"],
                series_meta_df["warehouse"],
                strict=True,
            )
        }
        meta_not_streamed = tuple(sorted(meta_keys - streamed_series))
    else:
        masked_inputs = list(unmasked_inputs)
        masked_info = []
        ordered_tiers = []
        resolved_primary = "all" if primary_tier is None else primary_tier
        meta_not_streamed = ()

    by_tier: dict[str, TierReport] = {}
    for tier_name in ordered_tiers:
        tier_unmasked_inputs = tuple(inp for inp in unmasked_inputs if inp.tier == tier_name)
        tier_masked_inputs = tuple(inp for inp in masked_inputs if inp.tier == tier_name)
        by_tier[tier_name] = TierReport(
            tier=tier_name,
            unmasked_inputs=tier_unmasked_inputs,
            unmasked_metrics=evaluate_cohort(unmasked_inputs, config=cfg, tiers={tier_name}),
            masked_inputs=tier_masked_inputs,
            masked_metrics=evaluate_cohort(masked_inputs, config=cfg, tiers={tier_name}),
        )

    by_tier["all"] = TierReport(
        tier="all",
        unmasked_inputs=tuple(unmasked_inputs),
        unmasked_metrics=evaluate_cohort(unmasked_inputs, config=cfg, tiers=None),
        masked_inputs=tuple(masked_inputs),
        masked_metrics=evaluate_cohort(masked_inputs, config=cfg, tiers=None),
    )

    if resolved_primary not in by_tier:
        raise ValueError(
            f"primary_tier '{resolved_primary}' not found in evaluated tiers {sorted(by_tier)}"
        )

    return EvaluationReport(
        forecast_result=forecast_result,
        primary_tier=resolved_primary,
        by_tier=by_tier,
        masked_series=tuple(masked_info),
        meta_series_not_streamed=meta_not_streamed,
    )


def evaluate_forecaster(
    stream: Iterable[TickEvent],
    forecaster: Forecaster,
    series_meta_df: pd.DataFrame | None = None,
    eval_config: EvaluationConfig | None = None,
    *,
    model_name: str = "forecaster",
    primary_tier: str | None = None,
) -> EvaluationReport:
    """Run Stage 1 strictly causal forecasting and Stage 2 side-by-side scoring."""
    forecast_result = run_stream_evaluation(
        stream=stream,
        forecaster=forecaster,
        eval_config=eval_config,
        model_name=model_name,
    )
    return score_forecast_result(
        forecast_result=forecast_result,
        series_meta_df=series_meta_df,
        eval_config=eval_config,
        primary_tier=primary_tier,
    )
