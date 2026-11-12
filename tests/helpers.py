"""Shared test helpers for stream and harness leakage verification."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar, cast

import pandas as pd

from driftcl.simulator import TickEvent

T = TypeVar("T")


def assert_truncation_invariance(
    factory: Callable[[pd.DataFrame], T],
    full_df: pd.DataFrame,
    cut_ticks: list[int],
    *,
    tick_dates: Sequence[pd.Timestamp] | None = None,
    prefix_bytes: Callable[[T, int, pd.Timestamp], bytes] | None = None,
) -> None:
    """Assert that outputs up to any cut tick t are invariant to future data changes.

    When `prefix_bytes` and `tick_dates` are omitted, `factory` is treated as returning
    an `Iterable[TickEvent]` (backwards-compatible with simulator tests).
    """
    baseline = factory(full_df)
    if prefix_bytes is None:
        baseline_events = list(cast(Iterable[TickEvent], baseline))
        assert baseline_events, "Baseline stream must not be empty"
        baseline = cast(T, baseline_events)
        resolved_dates: list[pd.Timestamp] = [e.date for e in baseline_events]

        def _bytes_fn(out: Any, t: int, _d: pd.Timestamp) -> bytes:
            evs = out if isinstance(out, list) else list(cast(Iterable[TickEvent], out))
            return b"".join(e.canonical_bytes() for e in evs[: t + 1])

        get_bytes = _bytes_fn
    else:
        if tick_dates is None:
            raise ValueError("tick_dates must be provided when prefix_bytes is given")
        resolved_dates = list(tick_dates)
        get_bytes = prefix_bytes

    for t in cut_ticks:
        assert 0 <= t < len(resolved_dates), f"cut tick {t} out of range"
        date_t = resolved_dates[t]
        baseline_bytes = get_bytes(baseline, t, date_t)
        assert baseline_bytes, f"Baseline prefix bytes at cut tick {t} must not be empty"

        # Variant (a): Drop all rows with date > date_t
        df_a = cast(pd.DataFrame, full_df[pd.to_datetime(full_df["date"]) <= date_t].copy())
        out_a = factory(df_a)
        bytes_a = get_bytes(out_a, t, date_t)
        assert bytes_a == baseline_bytes, (
            f"Variant (a) [dropped future] diverged at cut tick {t} ({date_t})"
        )

        # Variant (b): Corrupt demand for all rows with date > date_t
        df_b = full_df.copy()
        mask_future = pd.to_datetime(df_b["date"]) > date_t
        df_b.loc[mask_future, "demand"] = df_b.loc[mask_future, "demand"] * 1000 + 99999
        df_b.loc[mask_future, "demand_net"] = df_b.loc[mask_future, "demand_net"] * 1000 + 99999
        out_b = factory(df_b)
        bytes_b = get_bytes(out_b, t, date_t)
        assert bytes_b == baseline_bytes, (
            f"Variant (b) [corrupted future] diverged at cut tick {t} ({date_t})"
        )

        # Variant (c): Introduce phantom series that exists only for date > date_t
        future_dates = [
            d for d in pd.to_datetime(full_df["date"]).unique() if pd.Timestamp(d) > date_t
        ]
        if future_dates:
            phantom_rows = [
                {
                    "category": "Phantom_Cat",
                    "warehouse": "Phantom_Whse",
                    "date": pd.Timestamp(fd),
                    "demand": 777,
                    "demand_net": 777,
                }
                for fd in sorted(future_dates)
            ]
            df_c = pd.concat([full_df, pd.DataFrame(phantom_rows)], ignore_index=True)
            out_c = factory(df_c)
            bytes_c = get_bytes(out_c, t, date_t)
            assert bytes_c == baseline_bytes, (
                f"Variant (c) [phantom future series] diverged at cut tick {t} ({date_t})"
            )
