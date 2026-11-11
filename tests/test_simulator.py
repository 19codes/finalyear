"""Tests for the logical-time stream simulator."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import cast

import pandas as pd
import pyarrow.parquet as pq
import pytest

from driftcl.config import DataConfig, SimulatorConfig
from driftcl.simulator import DemandObservation, StreamSimulator, TickEvent


def assert_truncation_invariance(
    stream_factory: Callable[[pd.DataFrame], Iterable[TickEvent]],
    full_df: pd.DataFrame,
    cut_ticks: list[int],
) -> None:
    """Assert that for any cut tick t, events for 0..t are invariant to future changes."""
    baseline_events = list(stream_factory(full_df))
    assert baseline_events, "Baseline stream must not be empty"

    for t in cut_ticks:
        assert 0 <= t < len(baseline_events), f"cut tick {t} out of range"
        date_t = baseline_events[t].date
        baseline_bytes = b"".join(e.canonical_bytes() for e in baseline_events[: t + 1])

        # Variant (a): Drop all rows with date > date_t
        df_a = cast(pd.DataFrame, full_df[pd.to_datetime(full_df["date"]) <= date_t].copy())
        events_a = list(stream_factory(df_a))
        bytes_a = b"".join(e.canonical_bytes() for e in events_a[: t + 1])
        assert bytes_a == baseline_bytes, (
            f"Variant (a) [dropped future] diverged at cut tick {t} ({date_t})"
        )

        # Variant (b): Corrupt demand for all rows with date > date_t
        df_b = full_df.copy()
        mask_future = pd.to_datetime(df_b["date"]) > date_t
        df_b.loc[mask_future, "demand"] = df_b.loc[mask_future, "demand"] * 1000 + 99999
        df_b.loc[mask_future, "demand_net"] = df_b.loc[mask_future, "demand_net"] * 1000 + 99999
        events_b = list(stream_factory(df_b))
        bytes_b = b"".join(e.canonical_bytes() for e in events_b[: t + 1])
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
            events_c = list(stream_factory(df_c))
            bytes_c = b"".join(e.canonical_bytes() for e in events_c[: t + 1])
            assert bytes_c == baseline_bytes, (
                f"Variant (c) [phantom future series] diverged at cut tick {t} ({date_t})"
            )


def _make_synthetic_df(
    num_days: int = 10,
    start_date: str = "2012-01-02",
) -> tuple[pd.DataFrame, DataConfig]:
    """Helper to build a small synthetic contiguous business-day DataFrame."""
    b_days = pd.date_range(start_date, periods=num_days, freq="B")
    first_bday = cast(pd.Timestamp, b_days[0])
    last_bday = cast(pd.Timestamp, b_days[-1])
    data_cfg = DataConfig(
        window_start=str(first_bday.date()),
        window_end=str(last_bday.date()),
    )
    rows = []
    for d in b_days:
        # Series 1: Cat_01 x Whse_A
        rows.append(
            {
                "category": "Cat_01",
                "warehouse": "Whse_A",
                "date": d,
                "demand": 100,
                "demand_net": 100,
            }
        )
        # Series 2: Cat_02 x Whse_B
        rows.append(
            {
                "category": "Cat_02",
                "warehouse": "Whse_B",
                "date": d,
                "demand": 50,
                "demand_net": 50,
            }
        )
    return pd.DataFrame(rows), data_cfg


# 1. Leakage truncation invariance test
def test_leakage_truncation_invariance() -> None:
    synthetic_df, data_cfg = _make_synthetic_df(num_days=10)

    def factory(df: pd.DataFrame) -> Iterable[TickEvent]:
        return StreamSimulator(df, data_config=data_cfg)

    assert_truncation_invariance(factory, synthetic_df, cut_ticks=[1, 4, 7])


# 2. Mutation proof
def test_leakage_mutation_proof() -> None:
    synthetic_df, data_cfg = _make_synthetic_df(num_days=10)

    # Deliberately leaky stream factory computing global maximum demand across whole DataFrame
    def leaky_factory(df: pd.DataFrame) -> Iterable[TickEvent]:
        sim = StreamSimulator(df, data_config=data_cfg)
        global_max_demand = int(cast(int, df["demand"].max()))
        leaky_events = []
        for ev in sim:
            leaky_records = tuple(
                DemandObservation(
                    category=r.category,
                    warehouse=r.warehouse,
                    date=r.date,
                    demand=global_max_demand,  # Leaking whole-dataset knowledge into tick!
                    demand_net=r.demand_net,
                )
                for r in ev.records
            )
            leaky_events.append(TickEvent(tick=ev.tick, date=ev.date, records=leaky_records))
        return leaky_events

    with pytest.raises(AssertionError, match="diverged"):
        assert_truncation_invariance(leaky_factory, synthetic_df, cut_ticks=[1, 4, 7])


# 3. Golden hash and plain-Python expected events
def test_golden_hash_and_plain_python_expected_events() -> None:
    # 2 categories, 2 warehouses, 3 business days
    dates = [
        pd.Timestamp("2012-01-02"),
        pd.Timestamp("2012-01-03"),
        pd.Timestamp("2012-01-04"),
    ]
    data_cfg = DataConfig(window_start="2012-01-02", window_end="2012-01-04")

    # Raw rows (deliberately unsorted in input)
    raw_rows = [
        {
            "category": "Cat_B",
            "warehouse": "Whse_2",
            "date": dates[1],
            "demand": 22,
            "demand_net": 20,
        },
        {
            "category": "Cat_A",
            "warehouse": "Whse_1",
            "date": dates[0],
            "demand": 10,
            "demand_net": 10,
        },
        {
            "category": "Cat_B",
            "warehouse": "Whse_1",
            "date": dates[0],
            "demand": 15,
            "demand_net": 15,
        },
        {
            "category": "Cat_A",
            "warehouse": "Whse_2",
            "date": dates[0],
            "demand": 12,
            "demand_net": 12,
        },
        {
            "category": "Cat_B",
            "warehouse": "Whse_2",
            "date": dates[0],
            "demand": 18,
            "demand_net": 18,
        },
        {
            "category": "Cat_A",
            "warehouse": "Whse_1",
            "date": dates[1],
            "demand": 11,
            "demand_net": 11,
        },
        {
            "category": "Cat_B",
            "warehouse": "Whse_1",
            "date": dates[1],
            "demand": 16,
            "demand_net": 16,
        },
        {
            "category": "Cat_A",
            "warehouse": "Whse_2",
            "date": dates[1],
            "demand": 14,
            "demand_net": 14,
        },
        {
            "category": "Cat_A",
            "warehouse": "Whse_1",
            "date": dates[2],
            "demand": 13,
            "demand_net": 13,
        },
        {
            "category": "Cat_B",
            "warehouse": "Whse_1",
            "date": dates[2],
            "demand": 17,
            "demand_net": 17,
        },
        {
            "category": "Cat_A",
            "warehouse": "Whse_2",
            "date": dates[2],
            "demand": 19,
            "demand_net": 19,
        },
        {
            "category": "Cat_B",
            "warehouse": "Whse_2",
            "date": dates[2],
            "demand": 25,
            "demand_net": 25,
        },
    ]
    df = pd.DataFrame(raw_rows)

    # Compute expected events using plain Python loops (no simulator code)
    expected_events: list[TickEvent] = []
    plain_bytes_chunks: list[bytes] = []

    for tick_idx, d_raw in enumerate(dates):
        d_ts = cast(pd.Timestamp, d_raw)
        # Filter rows for this date
        date_rows = [r for r in raw_rows if r["date"] == d_ts]
        # Sort stably by (warehouse, category)
        sorted_date_rows = sorted(date_rows, key=lambda r: (r["warehouse"], r["category"]))
        obs_tuple = tuple(
            DemandObservation(
                category=str(r["category"]),
                warehouse=str(r["warehouse"]),
                date=d_ts,
                demand=int(r["demand"]),
                demand_net=int(r["demand_net"]),
            )
            for r in sorted_date_rows
        )
        ev = TickEvent(tick=tick_idx, date=d_ts, records=obs_tuple)
        expected_events.append(ev)
        for r in obs_tuple:
            d_str = d_ts.strftime("%Y-%m-%d")
            line = f"{tick_idx}|{d_str}|{r.warehouse}|{r.category}|{r.demand}|{r.demand_net}\n"
            plain_bytes_chunks.append(line.encode("utf-8"))

    # Compute golden SHA-256 strictly from plain-Python encoding
    golden_sha256 = hashlib.sha256(b"".join(plain_bytes_chunks)).hexdigest()

    # Run simulator
    sim = StreamSimulator(df, data_config=data_cfg)
    actual_events = list(sim)

    # Assert exact match of events and byte digest
    assert actual_events == expected_events
    actual_sha256 = hashlib.sha256(b"".join(e.canonical_bytes() for e in actual_events)).hexdigest()
    assert actual_sha256 == golden_sha256


# 4. Chronological ordering and absolute tick numbering
def test_chronological_ordering_and_absolute_tick_numbering() -> None:
    # 10 business days: 2012-01-02 (Mon) .. 2012-01-13 (Fri)
    synthetic_df, data_cfg = _make_synthetic_df(num_days=10, start_date="2012-01-02")

    # Full run
    sim_full = StreamSimulator(synthetic_df, data_config=data_cfg)
    events_full = list(sim_full)
    assert len(events_full) == 10

    for i, ev in enumerate(events_full):
        assert ev.tick == i
        assert ev.date.weekday() < 5
        if i > 0:
            assert ev.date > events_full[i - 1].date

    # Sub-window run: start_date at day index 4 (Friday), end_date at day index 6 (Tuesday)
    sub_cfg = SimulatorConfig(start_date="2012-01-06", end_date="2012-01-10")
    sim_sub = StreamSimulator(synthetic_df, config=sub_cfg, data_config=data_cfg)
    events_sub = list(sim_sub)
    assert len(events_sub) == 3

    # Absolute tick indices must be 4, 5, 6
    assert [e.tick for e in events_sub] == [4, 5, 6]
    assert [e.date for e in events_sub] == [
        pd.Timestamp("2012-01-06"),
        pd.Timestamp("2012-01-09"),
        pd.Timestamp("2012-01-10"),
    ]


# 5. Empty ticks emitted
def test_empty_ticks_emitted() -> None:
    # Axis spans 3 days: 2012-01-02, 2012-01-03, 2012-01-04
    data_cfg = DataConfig(window_start="2012-01-02", window_end="2012-01-04")
    # Series contiguity validation expects per-series contiguous business days;
    # disjoint series: C1 exists on Day 0, C2 exists on Day 2
    df_disjoint = pd.DataFrame(
        [
            {
                "category": "C1",
                "warehouse": "W1",
                "date": pd.Timestamp("2012-01-02"),
                "demand": 10,
                "demand_net": 10,
            },
            {
                "category": "C2",
                "warehouse": "W2",
                "date": pd.Timestamp("2012-01-04"),
                "demand": 20,
                "demand_net": 20,
            },
        ]
    )
    sim = StreamSimulator(df_disjoint, data_config=data_cfg)
    events = list(sim)
    assert len(events) == 3

    assert events[0].tick == 0
    assert len(events[0].records) == 1
    assert events[0].records[0].category == "C1"

    # Day 1 is an empty tick!
    assert events[1].tick == 1
    assert events[1].date == pd.Timestamp("2012-01-03")
    assert events[1].records == ()
    assert events[1].canonical_bytes() == b"1|2012-01-03|||||\n"

    assert events[2].tick == 2
    assert len(events[2].records) == 1
    assert events[2].records[0].category == "C2"


# 6. Input validation and internal sorting
def test_input_validation_and_internal_sorting() -> None:
    data_cfg = DataConfig(window_start="2012-01-02", window_end="2012-01-09")

    # A. Missing columns
    df_missing = pd.DataFrame(
        [{"category": "C", "warehouse": "W", "date": pd.Timestamp("2012-01-02")}]
    )
    with pytest.raises(ValueError, match="missing required columns"):
        StreamSimulator(df_missing, data_config=data_cfg)

    # B. Weekend dates
    df_weekend = pd.DataFrame(
        [
            {
                "category": "C",
                "warehouse": "W",
                "date": pd.Timestamp("2012-01-07"),
                "demand": 1,
                "demand_net": 1,
            }  # Saturday
        ]
    )
    with pytest.raises(ValueError, match="contains weekend dates"):
        StreamSimulator(df_weekend, data_config=data_cfg)

    # C. Duplicate records
    df_dup = pd.DataFrame(
        [
            {
                "category": "C",
                "warehouse": "W",
                "date": pd.Timestamp("2012-01-02"),
                "demand": 1,
                "demand_net": 1,
            },
            {
                "category": "C",
                "warehouse": "W",
                "date": pd.Timestamp("2012-01-02"),
                "demand": 2,
                "demand_net": 2,
            },
        ]
    )
    with pytest.raises(ValueError, match="duplicate"):
        StreamSimulator(df_dup, data_config=data_cfg)

    # D. Non-contiguous business days for a series
    df_gap = pd.DataFrame(
        [
            {
                "category": "C",
                "warehouse": "W",
                "date": pd.Timestamp("2012-01-02"),
                "demand": 1,
                "demand_net": 1,
            },
            {
                "category": "C",
                "warehouse": "W",
                "date": pd.Timestamp("2012-01-04"),
                "demand": 2,
                "demand_net": 2,
            },
        ]
    )
    with pytest.raises(ValueError, match="non-contiguous"):
        StreamSimulator(df_gap, data_config=data_cfg)

    # E. Internal stable sort check: unsorted input is sorted deterministically
    df_unsorted = pd.DataFrame(
        [
            {
                "category": "Cat_Z",
                "warehouse": "Whse_B",
                "date": pd.Timestamp("2012-01-02"),
                "demand": 1,
                "demand_net": 1,
            },
            {
                "category": "Cat_A",
                "warehouse": "Whse_B",
                "date": pd.Timestamp("2012-01-02"),
                "demand": 2,
                "demand_net": 2,
            },
            {
                "category": "Cat_A",
                "warehouse": "Whse_A",
                "date": pd.Timestamp("2012-01-02"),
                "demand": 3,
                "demand_net": 3,
            },
        ]
    )
    sim = StreamSimulator(df_unsorted, data_config=data_cfg)
    ev = next(iter(sim))
    expected_order = [("Whse_A", "Cat_A"), ("Whse_B", "Cat_A"), ("Whse_B", "Cat_Z")]
    actual_order = [(r.warehouse, r.category) for r in ev.records]
    assert actual_order == expected_order


# 7. New series first appearance synthetic
def test_new_series_first_appearance_synthetic() -> None:
    # 4 business days: 2012-01-02 (Mon), 2012-01-03 (Tue), 2012-01-04 (Wed), 2012-01-05 (Thu)
    data_cfg = DataConfig(window_start="2012-01-02", window_end="2012-01-05")

    # Series A exists all 4 days
    rows_a = [
        {
            "category": "Cat_A",
            "warehouse": "Whse_1",
            "date": pd.Timestamp("2012-01-02"),
            "demand": 10,
            "demand_net": 10,
        },
        {
            "category": "Cat_A",
            "warehouse": "Whse_1",
            "date": pd.Timestamp("2012-01-03"),
            "demand": 10,
            "demand_net": 10,
        },
        {
            "category": "Cat_A",
            "warehouse": "Whse_1",
            "date": pd.Timestamp("2012-01-04"),
            "demand": 10,
            "demand_net": 10,
        },
        {
            "category": "Cat_A",
            "warehouse": "Whse_1",
            "date": pd.Timestamp("2012-01-05"),
            "demand": 10,
            "demand_net": 10,
        },
    ]
    # Series B first appears on Day 2 (2012-01-04, Wed) and continues on Day 3
    rows_b = [
        {
            "category": "Cat_B",
            "warehouse": "Whse_1",
            "date": pd.Timestamp("2012-01-04"),
            "demand": 5,
            "demand_net": 5,
        },
        {
            "category": "Cat_B",
            "warehouse": "Whse_1",
            "date": pd.Timestamp("2012-01-05"),
            "demand": 0,
            "demand_net": 0,
        },
    ]

    df = pd.DataFrame(rows_a + rows_b)
    sim = StreamSimulator(df, data_config=data_cfg)
    events = list(sim)
    assert len(events) == 4

    # Day 0: only Cat_A
    assert [r.category for r in events[0].records] == ["Cat_A"]
    # Day 1: only Cat_A
    assert [r.category for r in events[1].records] == ["Cat_A"]
    # Day 2: Cat_B first appears!
    assert [r.category for r in events[2].records] == ["Cat_A", "Cat_B"]
    # Day 3: both present (Cat_B zero-filled per D-012)
    assert [r.category for r in events[3].records] == ["Cat_A", "Cat_B"]


# 8. No weekend ticks emitted synthetic
def test_no_weekend_ticks_emitted_synthetic() -> None:
    # 2012-01-06 (Fri) to 2012-01-09 (Mon)
    data_cfg = DataConfig(window_start="2012-01-06", window_end="2012-01-09")
    df = pd.DataFrame(
        [
            {
                "category": "C",
                "warehouse": "W",
                "date": pd.Timestamp("2012-01-06"),
                "demand": 10,
                "demand_net": 10,
            },
            {
                "category": "C",
                "warehouse": "W",
                "date": pd.Timestamp("2012-01-09"),
                "demand": 20,
                "demand_net": 20,
            },
        ]
    )
    sim = StreamSimulator(df, data_config=data_cfg)
    events = list(sim)
    assert len(events) == 2
    assert events[0].date == pd.Timestamp("2012-01-06")
    assert events[1].date == pd.Timestamp("2012-01-09")
    # Assert neither Saturday (01-07) nor Sunday (01-08) is emitted
    emitted_dates = [e.date for e in events]
    assert pd.Timestamp("2012-01-07") not in emitted_dates
    assert pd.Timestamp("2012-01-08") not in emitted_dates


# 9. End-of-stream and second iteration
def test_end_of_stream_and_second_iteration() -> None:
    synthetic_df, data_cfg = _make_synthetic_df(num_days=3)
    sim = StreamSimulator(synthetic_df, data_config=data_cfg)

    assert sim.current_tick is None
    assert sim.current_date is None
    assert sim.has_next()
    ev0 = sim.step()
    assert ev0.tick == 0
    assert sim.current_tick == 0
    assert sim.current_date == pd.Timestamp("2012-01-02")

    ev1 = sim.step()
    assert ev1.tick == 1
    ev2 = sim.step()
    assert ev2.tick == 2

    assert not sim.has_next()
    with pytest.raises(StopIteration, match="exhausted"):
        sim.step()

    # Attempting to iterate on exhausted simulator raises RuntimeError
    with pytest.raises(RuntimeError, match="single-pass and already exhausted"):
        for _ in sim:
            pass

    # Verify current_tick/date before loop and has_next() inside for-loop
    sim_loop = StreamSimulator(synthetic_df, data_config=data_cfg)
    assert sim_loop.current_tick is None
    assert sim_loop.current_date is None
    for idx, _ev in enumerate(sim_loop):
        if idx < 2:
            assert sim_loop.has_next() is True
        else:
            assert sim_loop.has_next() is False


# 10. Cohort selection via metadata synthetic
def test_cohort_selection_via_meta_synthetic() -> None:
    dates = pd.date_range("2012-01-02", periods=2, freq="B")
    data_cfg = DataConfig(window_start="2012-01-02", window_end="2012-01-03")
    df = pd.DataFrame(
        [
            {"category": "Cat_1", "warehouse": "W", "date": dates[0], "demand": 1, "demand_net": 1},
            {"category": "Cat_1", "warehouse": "W", "date": dates[1], "demand": 1, "demand_net": 1},
            {"category": "Cat_2", "warehouse": "W", "date": dates[0], "demand": 2, "demand_net": 2},
            {"category": "Cat_2", "warehouse": "W", "date": dates[1], "demand": 2, "demand_net": 2},
        ]
    )
    meta_df = pd.DataFrame(
        [
            {"category": "Cat_1", "warehouse": "W", "tier": "core"},
            {"category": "Cat_2", "warehouse": "W", "tier": "sparse"},
        ]
    )

    # Core cohort
    sim_core = StreamSimulator(
        df,
        series_meta_df=meta_df,
        config=SimulatorConfig(cohort="core"),
        data_config=data_cfg,
    )
    events_core = list(sim_core)
    assert len(events_core) == 2
    for ev in events_core:
        assert len(ev.records) == 1
        assert ev.records[0].category == "Cat_1"

    # All cohort
    sim_all = StreamSimulator(
        df,
        series_meta_df=meta_df,
        config=SimulatorConfig(cohort="all"),
        data_config=data_cfg,
    )
    events_all = list(sim_all)
    for ev in events_all:
        assert len(ev.records) == 2


# 11. Dates outside [data.axis_start, data.axis_end]
def test_input_dates_outside_axis_raises_with_count() -> None:
    # Axis: 2012-01-03 (Tue) .. 2012-01-05 (Thu)
    data_cfg = DataConfig(window_start="2012-01-03", window_end="2012-01-05")
    # Series spans 2012-01-02 (Mon, before start) .. 2012-01-06 (Fri, after end)
    dates = pd.date_range("2012-01-02", "2012-01-06", freq="B")
    df_both = pd.DataFrame(
        [
            {"category": "C", "warehouse": "W", "date": d, "demand": 5, "demand_net": 5}
            for d in dates
        ]
    )
    with pytest.raises(ValueError, match=r"2 record\(s\) with dates outside project axis"):
        StreamSimulator(df_both, data_config=data_cfg)

    # Only before start
    df_before = df_both[df_both["date"] <= pd.Timestamp("2012-01-05")].copy()
    with pytest.raises(ValueError, match=r"1 record\(s\) with dates outside project axis"):
        StreamSimulator(cast(pd.DataFrame, df_before), data_config=data_cfg)

    # Only after end
    df_after = df_both[df_both["date"] >= pd.Timestamp("2012-01-03")].copy()
    with pytest.raises(ValueError, match=r"1 record\(s\) with dates outside project axis"):
        StreamSimulator(cast(pd.DataFrame, df_after), data_config=data_cfg)


# 12. Cohort & Parquet guards
def test_cohort_without_meta_raises_value_error() -> None:
    synthetic_df, data_cfg = _make_synthetic_df(num_days=2)
    with pytest.raises(ValueError, match="series_meta_df must be provided"):
        StreamSimulator(
            synthetic_df,
            series_meta_df=None,
            config=SimulatorConfig(cohort="core"),
            data_config=data_cfg,
        )


def test_cohort_meta_without_tier_column_raises_value_error() -> None:
    synthetic_df, data_cfg = _make_synthetic_df(num_days=2)
    bad_meta = pd.DataFrame([{"category": "Cat_01", "warehouse": "Whse_A"}])
    with pytest.raises(ValueError, match="must contain 'tier' column"):
        StreamSimulator(
            synthetic_df,
            series_meta_df=bad_meta,
            config=SimulatorConfig(cohort="core"),
            data_config=data_cfg,
        )


def test_from_parquet_missing_series_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing"):
        StreamSimulator.from_parquet(tmp_path)


def test_simulator_window_outside_axis_raises_value_error() -> None:
    # Axis: 2012-01-03 (Tue) .. 2012-01-05 (Thu)
    data_cfg = DataConfig(window_start="2012-01-03", window_end="2012-01-05")
    df = pd.DataFrame(
        [
            {"category": "C", "warehouse": "W", "date": d, "demand": 10, "demand_net": 10}
            for d in pd.date_range("2012-01-03", "2012-01-05", freq="B")
        ]
    )
    # Direct construction bypassing ProjectConfig cross-validator:
    # start_date before axis_start
    with pytest.raises(ValueError, match="not found in project axis"):
        StreamSimulator(
            df,
            config=SimulatorConfig(start_date="2012-01-02"),
            data_config=data_cfg,
        )

    # end_date after axis_end
    with pytest.raises(ValueError, match="not found in project axis"):
        StreamSimulator(
            df,
            config=SimulatorConfig(end_date="2012-01-06"),
            data_config=data_cfg,
        )


def test_cohort_matches_no_series_raises_value_error() -> None:
    synthetic_df, data_cfg = _make_synthetic_df(num_days=2)
    meta_df = pd.DataFrame(
        [
            {"category": "Cat_01", "warehouse": "Whse_A", "tier": "sparse"},
            {"category": "Cat_02", "warehouse": "Whse_B", "tier": "sparse"},
        ]
    )
    with pytest.raises(ValueError, match="matched no series"):
        StreamSimulator(
            synthetic_df,
            series_meta_df=meta_df,
            config=SimulatorConfig(cohort="core"),
            data_config=data_cfg,
        )


def test_simulation_window_no_business_days_raises_value_error() -> None:
    # Global axis spans Mon 2012-01-02 .. Fri 2012-01-13
    synthetic_df, data_cfg = _make_synthetic_df(num_days=10, start_date="2012-01-02")
    # Weekend-only window: Saturday 2012-01-07 .. Sunday 2012-01-08
    with pytest.raises(ValueError, match="contains no business days"):
        StreamSimulator(
            synthetic_df,
            config=SimulatorConfig(start_date="2012-01-07", end_date="2012-01-08"),
            data_config=data_cfg,
        )


# 13. Real Parquet integration test
@pytest.mark.integration
def test_real_parquet_stream_integration() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    processed_dir = repo_root / "data" / "processed"
    series_path = processed_dir / "series.parquet"
    if not series_path.is_file():
        pytest.skip("Processed series.parquet not found")

    # Compute expected record count and demand_net sum straight from parquet via pyarrow
    series_table = pq.read_table(series_path)
    expected_record_count = series_table.num_rows
    expected_demand_net_sum = sum(series_table.column("demand_net").to_pylist())

    sim = StreamSimulator.from_parquet(processed_dir)
    total_ticks = 0
    all_record_count = 0
    all_demand_net_sum = 0
    all_series_seen: set[tuple[str, str]] = set()

    for ev in sim:
        total_ticks += 1
        all_record_count += len(ev.records)
        for r in ev.records:
            all_series_seen.add((r.category, r.warehouse))
            all_demand_net_sum += r.demand_net

    # Invariants for 2012-01-02..2016-12-30
    assert total_ticks == 1305
    assert len(all_series_seen) == 94
    assert all_record_count == expected_record_count
    assert all_demand_net_sum == expected_demand_net_sum

    # Verify cohort filtering sizes on real metadata (D-010 counts: 41 core, 22 extended, 31 sparse)
    sim_core = StreamSimulator.from_parquet(processed_dir, config=SimulatorConfig(cohort="core"))
    core_seen: set[tuple[str, str]] = set()
    core_record_count = 0
    for ev in sim_core:
        core_record_count += len(ev.records)
        for r in ev.records:
            core_seen.add((r.category, r.warehouse))
    assert len(core_seen) == 41

    sim_ext = StreamSimulator.from_parquet(processed_dir, config=SimulatorConfig(cohort="extended"))
    ext_seen: set[tuple[str, str]] = set()
    ext_record_count = 0
    for ev in sim_ext:
        ext_record_count += len(ev.records)
        for r in ev.records:
            ext_seen.add((r.category, r.warehouse))
    assert len(ext_seen) == 22

    sim_sparse = StreamSimulator.from_parquet(
        processed_dir, config=SimulatorConfig(cohort="sparse")
    )
    sparse_seen: set[tuple[str, str]] = set()
    sparse_record_count = 0
    for ev in sim_sparse:
        sparse_record_count += len(ev.records)
        for r in ev.records:
            sparse_seen.add((r.category, r.warehouse))
    assert len(sparse_seen) == 31

    assert core_record_count + ext_record_count + sparse_record_count == all_record_count
