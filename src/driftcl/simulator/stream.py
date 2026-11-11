"""Deterministic logical-time stream simulator replaying business-day series.

Protocol (D-014, D-015):
- Advances by discrete business-day ticks along the project calendar axis.
- At tick t, day t's actual demand is revealed in TickEvent.records.
- At the end of tick t, a forecaster predicts day t+1 using only history up to t.
- Calendar covariates for future dates are known in advance and allowed.
- Single-pass forward iterator: no seek, reset, random access, or history lookups.
- Construction-time validation inspects future rows strictly to fail fast on malformed data,
  and does not shape emitted values.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pandas as pd
import pyarrow.parquet as pq

from driftcl.config import DataConfig, SimulatorConfig

REQUIRED_COLUMNS = ["category", "warehouse", "date", "demand", "demand_net"]


@dataclass(frozen=True)
class DemandObservation:
    """An observation for a single series on a specific business day."""

    category: str
    warehouse: str
    date: pd.Timestamp
    demand: int
    demand_net: int


@dataclass(frozen=True)
class TickEvent:
    """A business-day event emitted at logical time tick t."""

    tick: int
    date: pd.Timestamp
    records: tuple[DemandObservation, ...]

    def canonical_bytes(self) -> bytes:
        """Serialize event to canonical bytes for determinism hashing."""
        date_str = self.date.strftime("%Y-%m-%d")
        if not self.records:
            return f"{self.tick}|{date_str}|||||\n".encode()
        lines = [
            f"{self.tick}|{date_str}|{r.warehouse}|{r.category}|{r.demand}|{r.demand_net}\n"
            for r in self.records
        ]
        return "".join(lines).encode()


class StreamSimulator:
    """Deterministic, forward-only stream simulator operating in logical business-day time."""

    def __init__(
        self,
        series_df: pd.DataFrame,
        series_meta_df: pd.DataFrame | None = None,
        config: SimulatorConfig | None = None,
        data_config: DataConfig | None = None,
    ) -> None:
        self._config = config or SimulatorConfig()
        self._data_config = data_config or DataConfig()

        # Validate input schema and invariants
        self._validate_input(series_df)

        # Apply cohort filtering if specified (D-010, D-014 hindsight selection)
        filtered_df = self._apply_cohort_filter(series_df, series_meta_df)

        # Stable internal sort by [date, warehouse, category]
        sorted_df = filtered_df.sort_values(
            by=["date", "warehouse", "category"],
            kind="stable",
            ignore_index=True,
        )

        # Precompute global axis and tick mapping
        global_b_days = pd.date_range(
            self._data_config.axis_start,
            self._data_config.axis_end,
            freq="B",
        )
        date_to_tick: dict[pd.Timestamp, int] = {
            cast(pd.Timestamp, pd.Timestamp(d)): i for i, d in enumerate(global_b_days)
        }

        # Determine active simulation range
        sim_start = (
            pd.Timestamp(self._config.start_date)
            if self._config.start_date
            else self._data_config.axis_start
        )
        sim_end = (
            pd.Timestamp(self._config.end_date)
            if self._config.end_date
            else self._data_config.axis_end
        )
        sim_b_days = pd.date_range(sim_start, sim_end, freq="B")
        if sim_b_days.empty:
            raise ValueError(
                f"Configured simulation window [{sim_start.strftime('%Y-%m-%d')}, "
                f"{sim_end.strftime('%Y-%m-%d')}] contains no business days"
            )

        # Group pre-sorted records by date
        records_by_date: dict[pd.Timestamp, list[DemandObservation]] = {}
        for c_val, w_val, d_val, dem_val, dem_net_val in sorted_df[
            ["category", "warehouse", "date", "demand", "demand_net"]
        ].itertuples(index=False):
            d_ts = cast(pd.Timestamp, pd.Timestamp(d_val))
            if sim_start <= d_ts <= sim_end:
                obs = DemandObservation(
                    category=str(c_val),
                    warehouse=str(w_val),
                    date=d_ts,
                    demand=int(cast(int, dem_val)),
                    demand_net=int(cast(int, dem_net_val)),
                )
                records_by_date.setdefault(d_ts, []).append(obs)

        # Build immutable tick events for every business day in simulation range
        events: list[TickEvent] = []
        for d in sim_b_days:
            d_ts = cast(pd.Timestamp, pd.Timestamp(d))
            tick_idx = date_to_tick.get(d_ts)
            if tick_idx is None:
                raise ValueError(
                    f"Date {d_ts} not found in project axis "
                    f"[{self._data_config.axis_start}, {self._data_config.axis_end}]"
                )
            records = tuple(records_by_date.get(d_ts, []))
            events.append(TickEvent(tick=tick_idx, date=d_ts, records=records))

        self._events: tuple[TickEvent, ...] = tuple(events)
        self._cursor: int = 0
        self._started: bool = False
        self._exhausted: bool = False

    def _validate_input(self, df: pd.DataFrame) -> None:
        """Validate input DataFrame schema, weekends, duplicates, and contiguity."""
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Input DataFrame missing required columns: {missing}")

        if df.empty:
            return

        dates = pd.to_datetime(df["date"])

        # Check for weekend dates
        if (dates.dt.day_of_week >= 5).any():
            raise ValueError("Input DataFrame contains weekend dates (Saturday or Sunday)")

        # Check for dates outside [data.axis_start, data.axis_end]
        axis_start = self._data_config.axis_start
        axis_end = self._data_config.axis_end
        outside_mask = (dates < axis_start) | (dates > axis_end)
        outside_count = int(cast(int, outside_mask.sum()))
        if outside_count > 0:
            raise ValueError(
                f"Input DataFrame contains {outside_count} record(s) with dates outside "
                f"project axis [{axis_start.strftime('%Y-%m-%d')}, {axis_end.strftime('%Y-%m-%d')}]"
            )

        # Check for duplicates
        if df.duplicated(subset=["date", "category", "warehouse"]).any():
            raise ValueError(
                "Input DataFrame contains duplicate (date, category, warehouse) records"
            )

        # Check per-series business-day contiguity
        grouped = df.groupby(["category", "warehouse"], sort=False)
        for key_tuple, group in grouped:
            key = cast(tuple[str, str], key_tuple)
            cat, whse = str(key[0]), str(key[1])
            group_df = cast(pd.DataFrame, group)
            g_dates = pd.to_datetime(group_df["date"]).sort_values()
            first_d = cast(pd.Timestamp, g_dates.iloc[0])
            last_d = cast(pd.Timestamp, g_dates.iloc[-1])
            expected_bdays = pd.date_range(first_d, last_d, freq="B")
            if len(g_dates) != len(expected_bdays) or not g_dates.reset_index(drop=True).equals(
                pd.Series(expected_bdays)
            ):
                raise ValueError(
                    f"Series ({cat}, {whse}) has non-contiguous business-day records "
                    f"between {first_d} and {last_d}"
                )

    def _apply_cohort_filter(
        self,
        df: pd.DataFrame,
        meta_df: pd.DataFrame | None,
    ) -> pd.DataFrame:
        """Filter series cohort based on metadata tier (D-010, D-014)."""
        cohort = self._config.cohort
        if cohort == "all":
            return df

        if meta_df is None:
            raise ValueError(f"series_meta_df must be provided when filtering by cohort '{cohort}'")

        if "tier" not in meta_df.columns:
            raise ValueError("series_meta_df must contain 'tier' column for cohort filtering")

        matching_series = cast(
            pd.DataFrame,
            meta_df[meta_df["tier"] == cohort][["category", "warehouse"]],
        )
        if matching_series.empty:
            raise ValueError(f"Cohort '{cohort}' matched no series in series_meta_df")
        merged = cast(
            pd.DataFrame,
            df.merge(matching_series, on=["category", "warehouse"], how="inner"),
        )
        return merged

    @classmethod
    def from_parquet(
        cls,
        processed_dir: Path | str,
        config: SimulatorConfig | None = None,
        data_config: DataConfig | None = None,
    ) -> StreamSimulator:
        """Load series.parquet and series_meta.parquet and construct simulator."""
        p_dir = Path(processed_dir)
        series_path = p_dir / "series.parquet"
        meta_path = p_dir / "series_meta.parquet"

        if not series_path.is_file():
            raise FileNotFoundError(f"Missing {series_path}")

        series_df = pq.read_table(series_path).to_pandas()
        meta_df = pq.read_table(meta_path).to_pandas() if meta_path.is_file() else None

        return cls(
            series_df=series_df,
            series_meta_df=meta_df,
            config=config,
            data_config=data_config,
        )

    def has_next(self) -> bool:
        """Return True if more tick events remain in the stream."""
        return not self._exhausted and self._cursor < len(self._events)

    def step(self) -> TickEvent:
        """Advance logical time by one tick and return the TickEvent."""
        if self._cursor >= len(self._events):
            self._exhausted = True
            raise StopIteration("Stream simulator is exhausted")

        self._started = True
        event = self._events[self._cursor]
        self._cursor += 1
        if self._cursor == len(self._events):
            self._exhausted = True
        return event

    @property
    def current_tick(self) -> int | None:
        """Return current logical tick index, or None if stream hasn't started."""
        if not self._started or self._cursor == 0:
            return None
        return self._events[self._cursor - 1].tick

    @property
    def current_date(self) -> pd.Timestamp | None:
        """Return current logical date, or None if stream hasn't started."""
        if not self._started or self._cursor == 0:
            return None
        return self._events[self._cursor - 1].date

    def __iter__(self) -> Iterator[TickEvent]:
        """Iterate forward through tick events. Raises RuntimeError on replay attempts."""
        if self._started or self._exhausted:
            raise RuntimeError(
                "StreamSimulator is single-pass and already exhausted. "
                "Create a new StreamSimulator instance to replay."
            )
        self._started = True
        for event in self._events:
            self._cursor += 1
            yield event
        self._exhausted = True
