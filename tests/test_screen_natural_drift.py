from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scripts.screen_natural_drift import main as screen_main

from driftcl.drift.screening import (
    SCREEN_END_TICK,
    SCREEN_START_TICK,
    ChangePointEvent,
    compute_d028_holiday_counts,
    compute_sigma_hat,
    flag_recurrent_events,
    run_natural_drift_screening,
    run_synthetic_calibration,
)


def _build_synthetic_series_tables(
    series_specs: list[tuple[str, str, str, int, np.ndarray, np.ndarray | None]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic series_df and series_meta_df on the 2012-2016 business-day axis."""
    b_range = pd.date_range("2012-01-01", "2016-12-31", freq="B")
    rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, object]] = []

    for cat, whse, tier, first_tick, demand_arr, demand_net_arr in series_specs:
        net_arr = demand_arr if demand_net_arr is None else demand_net_arr
        ticks = np.arange(first_tick, len(b_range), dtype=np.int64)
        assert len(demand_arr) == len(ticks)
        assert len(net_arr) == len(ticks)
        for offset, tick in enumerate(ticks):
            rows.append(
                {
                    "category": cat,
                    "warehouse": whse,
                    "date": b_range[int(tick)],
                    "demand_net": int(net_arr[offset]),
                    "demand": int(demand_arr[offset]),
                }
            )
        meta_rows.append(
            {
                "category": cat,
                "warehouse": whse,
                "tier": tier,
            }
        )

    return pd.DataFrame(rows), pd.DataFrame(meta_rows)


def test_d028_holiday_counts_selects_w0_on_locked_holidays() -> None:
    b_range = pd.date_range("2012-01-01", "2016-12-31", freq="B")
    summary = compute_d028_holiday_counts(b_range, eval_start_tick=261)

    assert summary.axis_len == 1305
    assert summary.warmup_len == 261
    assert summary.selected_window_days == 0

    union_w0 = next(r for r in summary.rows if r.calendar_name == "union" and r.window_days == 0)
    union_w1 = next(r for r in summary.rows if r.calendar_name == "union" and r.window_days == 1)
    assert union_w0.suppressed_warmup_share <= 0.10
    assert union_w1.suppressed_warmup_share > 0.10


def test_compute_sigma_hat_exact_and_constant() -> None:
    const = np.ones(20, dtype=np.float64) * 5.0
    assert compute_sigma_hat(const) == 0.0

    arr = np.array([1.0, 2.0, 4.0, 7.0, 11.0, 16.0], dtype=np.float64)
    d = np.diff(arr)
    expected_diff = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2.0)
    expected_marg = 1.4826 * float(np.median(np.abs(arr - np.median(arr))))
    assert compute_sigma_hat(arr) == pytest.approx(max(expected_diff, expected_marg))


def test_recurrence_guard_flags_same_sign_52k_pm_4_only() -> None:
    def _ev(
        sid: tuple[str, str], block: int, direction: str, qualifying: bool = True
    ) -> ChangePointEvent:
        return ChangePointEvent(
            series_id=sid,
            tier="core",
            block_index=block,
            transition_tick=261 + 5 * block,
            transition_date="2013-06-01",
            seg_a_start_tick=261,
            seg_a_end_tick=261 + 5 * block - 1,
            seg_b_start_tick=261 + 5 * block,
            seg_b_end_tick=1300,
            seg_a_start_date="2013-01-01",
            seg_b_end_date="2016-12-26",
            direction="+" if direction == "+" else "-",
            delta=2.0 if direction == "+" else -2.0,
            sigma_hat=0.5,
            qualifying=qualifying,
            strong=True,
            recurrent=False,
        )

    events = [
        _ev(("CatA", "Whse_J"), 20, "+"),
        _ev(("CatA", "Whse_J"), 74, "+"),  # diff = 54 (within 52 +/- 4) -> both recurrent
        _ev(("CatA", "Whse_J"), 126, "-"),  # diff from 74 is 52, opposite sign -> NOT recurrent
        _ev(("CatA", "Whse_J"), 180, "+"),  # diff from 20 is 160 (52*3 +/- 4) -> recurrent with 20
        _ev(("CatB", "Whse_J"), 20, "+"),  # different series -> NOT recurrent
        _ev(("CatB", "Whse_J"), 72, "+", qualifying=False),  # non-qualifying ignored
    ]

    flagged = flag_recurrent_events(events)
    assert [e.recurrent for e in flagged] == [True, True, False, True, False, False]


def test_screening_eligibility_step_detection_and_demand_net_isolation() -> None:
    rng = np.random.default_rng(123)
    axis_len = 1305

    # 1. Eligible core series with a strong step jump at block 100 (tick 261 + 500 = 761)
    s1_demand = rng.integers(80, 120, size=axis_len)
    post_len = axis_len - (SCREEN_START_TICK + 500)
    s1_demand[SCREEN_START_TICK + 500 :] = rng.integers(1800, 2200, size=post_len)
    # Inject extreme negative demand_net in screened window (target demand stays 0)
    s1_demand[300] = 0
    s1_net = s1_demand.copy()
    s1_net[300] = -107497

    # 2. Degenerate series (constant zero demand -> sigma_hat == 0)
    s2_demand = np.zeros(axis_len, dtype=np.int64)

    # 3. Ineligible insufficient pre-eval history (first_tick=236 -> 25 obs < 60)
    s3_demand = np.ones(axis_len - 236, dtype=np.int64) * 50

    # 4. Ineligible series introduction (first_tick=300 >= 261)
    s4_demand = np.ones(axis_len - 300, dtype=np.int64) * 50

    series_df, meta_df = _build_synthetic_series_tables(
        [
            ("Category_001", "Whse_J", "core", 0, s1_demand, s1_net),
            ("Category_002", "Whse_S", "sparse", 0, s2_demand, None),
            ("Category_003", "Whse_A", "sparse", 236, s3_demand, None),
            ("Category_004", "Whse_C", "sparse", 300, s4_demand, None),
        ]
    )

    res = run_natural_drift_screening(series_df, meta_df, calibration_seed=20261204)
    assert res.total_series == 4
    assert res.unscreened_tail_ticks == (1301, 1302, 1303, 1304)
    assert res.return_days_screened_window == 1
    assert res.return_days_all_ticks == 1

    status_map = {s.series_id: s for s in res.series_statuses}
    assert status_map[("Category_001", "Whse_J")].status == "screened"
    assert status_map[("Category_002", "Whse_S")].status == "degenerate"
    assert status_map[("Category_003", "Whse_A")].status == "ineligible"
    assert "insufficient pre-eval history" in status_map[("Category_003", "Whse_A")].reason
    assert status_map[("Category_004", "Whse_C")].status == "ineligible"
    assert "series introduction" in status_map[("Category_004", "Whse_C")].reason

    # Verify step near block 100 was caught and qualified as strong
    assert res.n_qual_total >= 1
    assert res.n_strong_total >= 1
    assert any(
        abs(e.block_index - 100) <= 4 and e.strong and e.direction == "+" for e in res.events
    )
    assert res.d020_outcome == "controlled_injection_primary"  # < 5 qualifying events

    # Verify demand_net isolation: changing demand_net gives identical events
    s1_net_changed = s1_demand.copy()
    s1_net_changed[300] = -1
    series_df_2, _ = _build_synthetic_series_tables(
        [
            ("Category_001", "Whse_J", "core", 0, s1_demand, s1_net_changed),
            ("Category_002", "Whse_S", "sparse", 0, s2_demand, None),
            ("Category_003", "Whse_A", "sparse", 236, s3_demand, None),
            ("Category_004", "Whse_C", "sparse", 300, s4_demand, None),
        ]
    )
    res_2 = run_natural_drift_screening(series_df_2, meta_df, calibration_seed=20261204)
    assert res_2.events == res.events


def test_d020_outcome_switches_to_natural_primary_when_n_qual_ge_5() -> None:
    rng = np.random.default_rng(77)
    axis_len = 1305
    specs = []
    for i in range(6):
        arr = rng.integers(40, 60, size=axis_len)
        post_len = axis_len - (SCREEN_START_TICK + 500)
        arr[SCREEN_START_TICK + 500 :] = rng.integers(1500, 2000, size=post_len)
        specs.append((f"Category_{i + 1:03d}", "Whse_J", "core", 0, arr, None))

    series_df, meta_df = _build_synthetic_series_tables(specs)
    res = run_natural_drift_screening(series_df, meta_df, calibration_seed=20261204)
    assert res.n_qual_total >= 5
    assert res.d020_outcome == "natural_drift_primary"


def test_synthetic_calibration_reproducible_and_sane() -> None:
    rows1 = run_synthetic_calibration(n_replicates=40, seed=20261204)
    rows2 = run_synthetic_calibration(n_replicates=40, seed=20261204)
    assert rows1 == rows2

    row_map = {r.scenario: r.rate for r in rows1}
    assert row_map["null: iid N(0, 0.5^2)"] <= 0.05
    assert row_map["step +1.5 at block 100 on AR(1) phi=0.5 (within +/-8 blocks)"] >= 0.80


def test_cli_sha256_hard_stop_and_clean_run(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    arr = rng.integers(90, 110, size=1305)
    arr[SCREEN_START_TICK + 500 : SCREEN_END_TICK + 1] = 2000
    series_df, meta_df = _build_synthetic_series_tables(
        [("Category_001", "Whse_J", "core", 0, arr, None)]
    )

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)
    series_path = proc_dir / "series.parquet"
    meta_path = proc_dir / "series_meta.parquet"
    pq.write_table(pa.Table.from_pandas(series_df, preserve_index=False), series_path)
    pq.write_table(pa.Table.from_pandas(meta_df, preserve_index=False), meta_path)

    s_sha = hashlib.sha256(series_path.read_bytes()).hexdigest().upper()
    m_sha = hashlib.sha256(meta_path.read_bytes()).hexdigest().upper()

    cfg_path = tmp_path / "project.yaml"
    cfg_path.write_text(
        f"paths:\n  processed_dir: {proc_dir}\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "natural_drift_screening.md"

    # Wrong SHA-256 -> hard stop exit code 2, no report written
    rc_bad = screen_main(
        ["--config", str(cfg_path), "--output", str(out_path)],
        expected_series_sha256="0" * 64,
        expected_meta_sha256=m_sha,
    )
    assert rc_bad == 2
    assert not out_path.exists()

    # Matching SHA-256 -> exit code 0, report contains required sections
    rc_ok = screen_main(
        ["--config", str(cfg_path), "--output", str(out_path)],
        expected_series_sha256=s_sha,
        expected_meta_sha256=m_sha,
    )
    assert rc_ok == 0
    text = out_path.read_text(encoding="utf-8")
    assert "## 1. Provenance" in text
    assert "## 3. Summary Counts & D-020 #6 Outcome" in text
    assert "## 6. D-028 Holiday Suppression Counts" in text
    assert "## 7. Synthetic Calibration (D-030 Item 8)" in text
