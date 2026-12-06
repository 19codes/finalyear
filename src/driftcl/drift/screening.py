"""Pre-registered natural-drift screening (D-030) and holiday-window counts (D-028)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal, cast

import holidays as holidays_lib
import numpy as np
import pandas as pd
import ruptures as rpt
from numpy.typing import NDArray

from driftcl.evaluation.harness import SeriesKey, _format_series_key

# D-030 fixed protocol constants (must not be tuned on project data)
SCREEN_START_TICK = 261
SCREEN_END_TICK = 1300
SCREEN_BLOCK_SIZE = 5
SCREEN_N_BLOCKS = 208
PELT_MODEL = "l2"
PELT_MIN_SIZE = 8
PELT_JUMP = 2
PENALTY_FACTOR = 3.0
MAD_SCALE = 1.4826
QUALIFYING_ABS_FLOOR = 0.5
STRONG_ABS_FLOOR = 1.0
STRONG_SIGMA_MULT = 2.0
RECURRENCE_PERIOD_BLOCKS = 52
RECURRENCE_TOLERANCE_BLOCKS = 4
RECURRENCE_HARMONICS = (1, 2, 3)
MIN_QUALIFYING_FLOOR = 5

D028_WINDOW_CANDIDATES = (0, 1, 2, 3)
D028_MAX_WARMUP_SHARE = 0.10


@dataclass(frozen=True)
class HolidayWindowCountRow:
    """Suppression counts for one calendar choice and business-tick half-window w (D-028)."""

    calendar_name: str
    window_days: int
    holiday_ticks_total: int
    suppressed_all_ticks: int
    suppressed_all_share: float
    suppressed_warmup_ticks: int
    suppressed_warmup_share: float


@dataclass(frozen=True)
class HolidayCalendarSummary:
    """Summary of D-028 calendar-only suppression counts on the locked holidays package."""

    holidays_version: str
    axis_len: int
    warmup_len: int
    selected_window_days: int
    rows: tuple[HolidayWindowCountRow, ...]


@dataclass(frozen=True)
class SeriesStatusEntry:
    """Accounting entry for one of the 94 series (D-030 #1, #2, #4)."""

    series_id: SeriesKey
    tier: str
    status: Literal["screened", "ineligible", "degenerate"]
    reason: str
    first_tick: int | None
    pre_eval_observations: int
    sigma_hat: float | None = None


@dataclass(frozen=True)
class ChangePointEvent:
    """Single Pelt change-point event from D-030 screening."""

    series_id: SeriesKey
    tier: str
    block_index: int
    transition_tick: int
    transition_date: str
    seg_a_start_tick: int
    seg_a_end_tick: int
    seg_b_start_tick: int
    seg_b_end_tick: int
    seg_a_start_date: str
    seg_b_end_date: str
    direction: Literal["+", "-"]
    delta: float
    sigma_hat: float
    qualifying: bool
    strong: bool
    recurrent: bool


@dataclass(frozen=True)
class TierScreeningCounts:
    """Per-tier event counts for D-030 reporting."""

    tier: str
    eligible_count: int
    screened_count: int
    degenerate_count: int
    total_changepoints: int
    qualifying_including_recurrent: int
    recurrent_qualifying: int
    n_qual: int
    n_strong: int


@dataclass(frozen=True)
class SyntheticCalibrationRow:
    """Single row of the D-030 #8 synthetic calibration benchmark."""

    scenario: str
    n_replicates: int
    rate: float
    metric_name: str


@dataclass(frozen=True)
class ScreeningProvenance:
    """Provenance metadata recorded in docs/results/natural_drift_screening.md (D-030 #9)."""

    command: str
    git_commit: str
    git_clean: bool
    series_sha256: str
    series_meta_sha256: str
    python_version: str
    numpy_version: str
    pandas_version: str
    ruptures_version: str
    holidays_version: str


@dataclass(frozen=True)
class NaturalDriftScreeningResult:
    """Complete output of D-030 natural-drift screening."""

    total_series: int
    screened_start_tick: int
    screened_end_tick: int
    unscreened_tail_ticks: tuple[int, ...]
    return_days_screened_window: int
    return_days_all_ticks: int
    series_statuses: tuple[SeriesStatusEntry, ...]
    events: tuple[ChangePointEvent, ...]
    tier_counts: tuple[TierScreeningCounts, ...]
    n_qual_total: int
    n_strong_total: int
    d020_outcome: Literal["natural_drift_primary", "controlled_injection_primary"]
    holiday_summary: HolidayCalendarSummary
    calibration_rows: tuple[SyntheticCalibrationRow, ...]


def compute_d028_holiday_counts(
    axis_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    *,
    eval_start_tick: int = SCREEN_START_TICK,
    countries: Sequence[str] = ("IN", "US"),
    window_candidates: Sequence[int] = D028_WINDOW_CANDIDATES,
    max_warmup_share: float = D028_MAX_WARMUP_SHARE,
) -> HolidayCalendarSummary:
    """Compute calendar-only D-028 suppression shares on the business-day axis.

    Uses no demand data. Selects the largest w in window_candidates for which the union
    of `countries` suppresses at most `max_warmup_share` of ticks `0 .. eval_start_tick - 1`.
    """
    b_dates = pd.DatetimeIndex(axis_dates)
    axis_len = len(b_dates)
    if axis_len == 0:
        raise ValueError("axis_dates must be non-empty")
    if not (1 <= eval_start_tick <= axis_len):
        raise ValueError(f"eval_start_tick ({eval_start_tick}) must be in [1, {axis_len}]")

    years = sorted({int(ts.year) for ts in b_dates})
    calendar_sets: dict[str, set[date]] = {}
    union_dates: set[date] = set()
    for code in countries:
        c_holidays = holidays_lib.country_holidays(code, years=years, observed=True)
        c_dates = {d for d in c_holidays}
        calendar_sets[code] = c_dates
        union_dates |= c_dates

    named_sets: list[tuple[str, set[date]]] = [("none", set())]
    for code in countries:
        named_sets.append((code, calendar_sets[code]))
    if len(countries) > 1:
        named_sets.append(("union", union_dates))

    axis_date_objs = [ts.date() for ts in b_dates]
    rows: list[HolidayWindowCountRow] = []
    union_warmup_shares: dict[int, float] = {}
    union_key = "union" if len(countries) > 1 else countries[0]

    for cal_name, h_dates in named_sets:
        base_mask = np.asarray([d in h_dates for d in axis_date_objs], dtype=bool)
        holiday_ticks_total = int(base_mask.sum())
        for w in window_candidates:
            if w < 0:
                raise ValueError(f"window_days must be >= 0, got {w}")
            if w == 0:
                sup_mask = base_mask
            else:
                sup_mask = base_mask.copy()
                hit_indices = np.flatnonzero(base_mask)
                for idx in hit_indices:
                    lo = max(0, int(idx) - w)
                    hi = min(axis_len, int(idx) + w + 1)
                    sup_mask[lo:hi] = True
            sup_all = int(sup_mask.sum())
            sup_warm = int(sup_mask[:eval_start_tick].sum())
            all_share = sup_all / axis_len
            warm_share = sup_warm / eval_start_tick
            rows.append(
                HolidayWindowCountRow(
                    calendar_name=cal_name,
                    window_days=w,
                    holiday_ticks_total=holiday_ticks_total,
                    suppressed_all_ticks=sup_all,
                    suppressed_all_share=all_share,
                    suppressed_warmup_ticks=sup_warm,
                    suppressed_warmup_share=warm_share,
                )
            )
            if cal_name == union_key:
                union_warmup_shares[w] = warm_share

    eligible_ws = [
        w for w in window_candidates if union_warmup_shares[w] <= max_warmup_share + 1e-12
    ]
    if not eligible_ws:
        raise ValueError(
            f"No window candidate in {list(window_candidates)} satisfies "
            f"warmup suppression share <= {max_warmup_share:.2%}"
        )
    selected_w = max(eligible_ws)

    return HolidayCalendarSummary(
        holidays_version=str(getattr(holidays_lib, "__version__", "unknown")),
        axis_len=axis_len,
        warmup_len=eval_start_tick,
        selected_window_days=selected_w,
        rows=tuple(rows),
    )


def compute_sigma_hat(x: NDArray[np.float64]) -> float:
    """Compute D-030 #4 robust scale estimate max(sigma_diff, sigma_marg)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError(f"x must be 1D with length >= 2, got shape {arr.shape}")
    d = np.diff(arr)
    med_d = float(np.median(d))
    sigma_diff = MAD_SCALE * float(np.median(np.abs(d - med_d))) / math.sqrt(2.0)
    med_x = float(np.median(arr))
    sigma_marg = MAD_SCALE * float(np.median(np.abs(arr - med_x)))
    return max(sigma_diff, sigma_marg)


def detect_pelt_breakpoints(x: NDArray[np.float64], sigma_hat: float) -> list[int]:
    """Run D-030 #4 ruptures Pelt(l2, min_size=8, jump=2) with pen = 3 * sigma_hat^2 * ln(n)."""
    n = len(x)
    if sigma_hat <= 0.0:
        return []
    penalty = PENALTY_FACTOR * (sigma_hat**2) * math.log(n)
    algo = rpt.Pelt(model=PELT_MODEL, min_size=PELT_MIN_SIZE, jump=PELT_JUMP).fit(x)
    raw_bkps = cast(list[int], algo.predict(pen=penalty))
    return [int(b) for b in raw_bkps if 0 < int(b) < n]


def flag_recurrent_events(events: Sequence[ChangePointEvent]) -> tuple[ChangePointEvent, ...]:
    """Apply D-030 #6 seasonal-recurrence guard to qualifying events of the same series & sign.

    Two qualifying events of the same series with the same sign are both flagged recurrent
    if their block positions differ by 52k ± 4 blocks for some k in {1, 2, 3}.
    """
    n = len(events)
    recurrent_flags = [False] * n
    qual_indices_by_group: dict[tuple[SeriesKey, str], list[int]] = {}
    for idx, ev in enumerate(events):
        if ev.qualifying:
            qual_indices_by_group.setdefault((ev.series_id, ev.direction), []).append(idx)

    for indices in qual_indices_by_group.values():
        for a_pos in range(len(indices)):
            i = indices[a_pos]
            b_i = events[i].block_index
            for b_pos in range(a_pos + 1, len(indices)):
                j = indices[b_pos]
                b_j = events[j].block_index
                diff = abs(b_j - b_i)
                if any(
                    abs(diff - RECURRENCE_PERIOD_BLOCKS * k) <= RECURRENCE_TOLERANCE_BLOCKS
                    for k in RECURRENCE_HARMONICS
                ):
                    recurrent_flags[i] = True
                    recurrent_flags[j] = True

    return tuple(
        ChangePointEvent(
            series_id=ev.series_id,
            tier=ev.tier,
            block_index=ev.block_index,
            transition_tick=ev.transition_tick,
            transition_date=ev.transition_date,
            seg_a_start_tick=ev.seg_a_start_tick,
            seg_a_end_tick=ev.seg_a_end_tick,
            seg_b_start_tick=ev.seg_b_start_tick,
            seg_b_end_tick=ev.seg_b_end_tick,
            seg_a_start_date=ev.seg_a_start_date,
            seg_b_end_date=ev.seg_b_end_date,
            direction=ev.direction,
            delta=ev.delta,
            sigma_hat=ev.sigma_hat,
            qualifying=ev.qualifying,
            strong=ev.strong,
            recurrent=recurrent_flags[idx],
        )
        for idx, ev in enumerate(events)
    )


def screen_series_signal(
    series_id: SeriesKey,
    tier: str,
    x: NDArray[np.float64],
    axis_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    *,
    start_tick: int = SCREEN_START_TICK,
    block_size: int = SCREEN_BLOCK_SIZE,
) -> tuple[float, list[ChangePointEvent]]:
    """Screen one 1D block-log-demand signal `x` under D-030 #4-#5."""
    n = len(x)
    sigma_hat = compute_sigma_hat(x)
    if sigma_hat <= 0.0:
        return 0.0, []

    internal_bkps = detect_pelt_breakpoints(x, sigma_hat)
    if not internal_bkps:
        return sigma_hat, []

    boundaries = [0, *internal_bkps, n]
    events: list[ChangePointEvent] = []
    qual_thresh = max(QUALIFYING_ABS_FLOOR, sigma_hat)
    strong_thresh = max(STRONG_ABS_FLOOR, STRONG_SIGMA_MULT * sigma_hat)

    for idx in range(1, len(boundaries) - 1):
        prev_b = boundaries[idx - 1]
        b = boundaries[idx]
        next_b = boundaries[idx + 1]

        delta = float(np.mean(x[b:next_b]) - np.mean(x[prev_b:b]))
        abs_delta = abs(delta)
        qualifying = abs_delta >= qual_thresh
        strong = abs_delta >= strong_thresh
        direction: Literal["+", "-"] = "+" if delta >= 0.0 else "-"

        seg_a_start_tick = start_tick + block_size * prev_b
        seg_a_end_tick = start_tick + block_size * b - 1
        seg_b_start_tick = start_tick + block_size * b
        seg_b_end_tick = start_tick + block_size * next_b - 1

        events.append(
            ChangePointEvent(
                series_id=series_id,
                tier=tier,
                block_index=b,
                transition_tick=seg_b_start_tick,
                transition_date=cast(pd.Timestamp, axis_dates[seg_b_start_tick]).strftime(
                    "%Y-%m-%d"
                ),
                seg_a_start_tick=seg_a_start_tick,
                seg_a_end_tick=seg_a_end_tick,
                seg_b_start_tick=seg_b_start_tick,
                seg_b_end_tick=seg_b_end_tick,
                seg_a_start_date=cast(pd.Timestamp, axis_dates[seg_a_start_tick]).strftime(
                    "%Y-%m-%d"
                ),
                seg_b_end_date=cast(pd.Timestamp, axis_dates[seg_b_end_tick]).strftime("%Y-%m-%d"),
                direction=direction,
                delta=delta,
                sigma_hat=sigma_hat,
                qualifying=qualifying,
                strong=strong,
                recurrent=False,
            )
        )

    return sigma_hat, events


def run_synthetic_calibration(
    *,
    n_points: int = SCREEN_N_BLOCKS,
    noise_sd: float = 0.5,
    n_replicates: int = 100,
    seed: int = 20261204,
) -> tuple[SyntheticCalibrationRow, ...]:
    """Reproduce D-030 #8 synthetic null and step-detection calibration rates."""
    rng = np.random.default_rng(seed)

    def _ar1(phi: float) -> NDArray[np.float64]:
        # Innovation noise_sd matched so marginal variance scales naturally or fixed innovation
        arr = np.empty(n_points, dtype=np.float64)
        eps = rng.normal(0.0, noise_sd, size=n_points)
        arr[0] = eps[0]
        for t in range(1, n_points):
            arr[t] = phi * arr[t - 1] + eps[t]
        return arr

    def _has_qualifying(sig: NDArray[np.float64]) -> bool:
        sigma_hat = compute_sigma_hat(sig)
        if sigma_hat <= 0.0:
            return False
        bkps = detect_pelt_breakpoints(sig, sigma_hat)
        if not bkps:
            return False
        boundaries = [0, *bkps, len(sig)]
        thresh = max(QUALIFYING_ABS_FLOOR, sigma_hat)
        for i in range(1, len(boundaries) - 1):
            delta = float(
                np.mean(sig[boundaries[i] : boundaries[i + 1]])
                - np.mean(sig[boundaries[i - 1] : boundaries[i]])
            )
            if abs(delta) >= thresh:
                return True
        return False

    def _detects_step(sig: NDArray[np.float64], step_idx: int = 100, tol: int = 8) -> bool:
        sigma_hat = compute_sigma_hat(sig)
        if sigma_hat <= 0.0:
            return False
        bkps = detect_pelt_breakpoints(sig, sigma_hat)
        if not bkps:
            return False
        boundaries = [0, *bkps, len(sig)]
        thresh = max(QUALIFYING_ABS_FLOOR, sigma_hat)
        for i in range(1, len(boundaries) - 1):
            b = boundaries[i]
            if abs(b - step_idx) <= tol:
                delta = float(
                    np.mean(sig[boundaries[i] : boundaries[i + 1]])
                    - np.mean(sig[boundaries[i - 1] : b])
                )
                if abs(delta) >= thresh:
                    return True
        return False

    results: list[SyntheticCalibrationRow] = []

    # Null scenarios
    iid_hits = sum(
        1 for _ in range(n_replicates) if _has_qualifying(rng.normal(0.0, noise_sd, size=n_points))
    )
    results.append(
        SyntheticCalibrationRow(
            scenario="null: iid N(0, 0.5^2)",
            n_replicates=n_replicates,
            rate=iid_hits / n_replicates,
            metric_name="qualifying_false_alarm_rate",
        )
    )

    ar05_hits = sum(1 for _ in range(n_replicates) if _has_qualifying(_ar1(0.5)))
    results.append(
        SyntheticCalibrationRow(
            scenario="null: AR(1) phi=0.5",
            n_replicates=n_replicates,
            rate=ar05_hits / n_replicates,
            metric_name="qualifying_false_alarm_rate",
        )
    )

    ar08_hits = sum(1 for _ in range(n_replicates) if _has_qualifying(_ar1(0.8)))
    results.append(
        SyntheticCalibrationRow(
            scenario="null: AR(1) phi=0.8",
            n_replicates=n_replicates,
            rate=ar08_hits / n_replicates,
            metric_name="qualifying_false_alarm_rate",
        )
    )

    t_grid = np.arange(n_points, dtype=np.float64)
    sinusoid = 0.6 * np.sin((2.0 * math.pi * t_grid) / RECURRENCE_PERIOD_BLOCKS)
    sin_hits = sum(
        1
        for _ in range(n_replicates)
        if _has_qualifying(sinusoid + rng.normal(0.0, noise_sd, size=n_points))
    )
    results.append(
        SyntheticCalibrationRow(
            scenario="null: sinusoid amp=0.6 period=52 + iid noise (before recurrence guard)",
            n_replicates=n_replicates,
            rate=sin_hits / n_replicates,
            metric_name="qualifying_false_alarm_rate",
        )
    )

    # Step detection scenarios (step at block 100 on AR(1) phi=0.5 noise, within +/- 8 blocks)
    for step_mag in (0.5, 1.0, 1.5):
        step_vec = np.zeros(n_points, dtype=np.float64)
        step_vec[100:] = step_mag
        hits = sum(1 for _ in range(n_replicates) if _detects_step(_ar1(0.5) + step_vec))
        results.append(
            SyntheticCalibrationRow(
                scenario=f"step +{step_mag:.1f} at block 100 on AR(1) phi=0.5 (within +/-8 blocks)",
                n_replicates=n_replicates,
                rate=hits / n_replicates,
                metric_name="step_detection_rate",
            )
        )

    return tuple(results)


def run_natural_drift_screening(
    series_df: pd.DataFrame,
    series_meta_df: pd.DataFrame,
    *,
    window_start: str = "2012-01-01",
    window_end: str = "2016-12-31",
    min_history_days: int = 60,
    eval_start_tick: int = SCREEN_START_TICK,
    calibration_seed: int = 20261204,
) -> NaturalDriftScreeningResult:
    """Execute the full D-030 screening pipeline using `demand` only (D-029 #2)."""
    b_range = pd.date_range(window_start, window_end, freq="B")
    axis_len = len(b_range)
    if axis_len <= SCREEN_END_TICK:
        raise ValueError(f"SCREEN_END_TICK ({SCREEN_END_TICK}) must be < axis length ({axis_len})")
    expected_screen_len = SCREEN_N_BLOCKS * SCREEN_BLOCK_SIZE
    if expected_screen_len != (SCREEN_END_TICK - SCREEN_START_TICK + 1):
        raise ValueError("Screened tick range length does not match 208 * 5 blocks")

    date_to_tick = {pd.Timestamp(d): idx for idx, d in enumerate(b_range)}

    work_df = cast(pd.DataFrame, series_df[["category", "warehouse", "date", "demand"]].copy())
    tick_mapped = pd.to_datetime(work_df["date"]).map(date_to_tick)
    if bool(tick_mapped.isna().any()):
        raise ValueError("series_df contains dates outside the business-day axis")
    work_df["tick"] = tick_mapped.astype("int64")

    # D-029 #3 reporting count only (never passed to signal or detector)
    return_days_all = 0
    return_days_screened = 0
    if "demand_net" in series_df.columns:
        is_ret = series_df["demand_net"].to_numpy() < 0
        return_days_all = int(np.sum(is_ret))
        tick_np = work_df["tick"].to_numpy()
        in_screen_win = (tick_np >= SCREEN_START_TICK) & (tick_np <= SCREEN_END_TICK)
        return_days_screened = int(np.sum(is_ret & in_screen_win))

    meta_tiers: dict[SeriesKey, str] = {}
    for c_val, w_val, t_val in zip(
        series_meta_df["category"],
        series_meta_df["warehouse"],
        series_meta_df["tier"],
        strict=True,
    ):
        meta_tiers[(str(c_val), str(w_val))] = str(t_val)

    all_series_keys = sorted(meta_tiers.keys(), key=_format_series_key)

    grouped: dict[SeriesKey, pd.DataFrame] = {}
    for key_tuple, grp in work_df.groupby(["category", "warehouse"], sort=False):
        c_val, w_val = cast(tuple[object, object], key_tuple)
        grouped[(str(c_val), str(w_val))] = cast(pd.DataFrame, grp)

    statuses: list[SeriesStatusEntry] = []
    raw_events: list[ChangePointEvent] = []

    for sid in all_series_keys:
        tier = meta_tiers[sid]
        grp = grouped.get(sid)
        if grp is None or grp.empty:
            statuses.append(
                SeriesStatusEntry(
                    series_id=sid,
                    tier=tier,
                    status="ineligible",
                    reason="no records in series table",
                    first_tick=None,
                    pre_eval_observations=0,
                )
            )
            continue

        grp_ticks = grp["tick"].to_numpy(dtype=np.int64)
        first_tick = int(np.min(grp_ticks))
        pre_eval_obs = int(np.sum(grp_ticks < eval_start_tick))

        if first_tick >= eval_start_tick:
            statuses.append(
                SeriesStatusEntry(
                    series_id=sid,
                    tier=tier,
                    status="ineligible",
                    reason="series introduction (first record at or after eval_start_tick)",
                    first_tick=first_tick,
                    pre_eval_observations=pre_eval_obs,
                )
            )
            continue

        if pre_eval_obs < min_history_days:
            statuses.append(
                SeriesStatusEntry(
                    series_id=sid,
                    tier=tier,
                    status="ineligible",
                    reason=(
                        f"insufficient pre-eval history "
                        f"({pre_eval_obs} < min_history_days={min_history_days})"
                    ),
                    first_tick=first_tick,
                    pre_eval_observations=pre_eval_obs,
                )
            )
            continue

        screen_slice = cast(
            pd.DataFrame,
            grp[(grp["tick"] >= SCREEN_START_TICK) & (grp["tick"] <= SCREEN_END_TICK)],
        )
        screen_sorted = screen_slice.sort_values(by=["tick"], kind="stable")
        ticks_arr = screen_sorted["tick"].to_numpy(dtype=np.int64)
        expected_ticks = np.arange(SCREEN_START_TICK, SCREEN_END_TICK + 1, dtype=np.int64)
        if len(ticks_arr) != expected_screen_len or not np.array_equal(ticks_arr, expected_ticks):
            raise ValueError(
                f"Eligible series {_format_series_key(sid)} missing ticks in "
                f"[{SCREEN_START_TICK}, {SCREEN_END_TICK}]"
            )

        demands = screen_sorted["demand"].to_numpy(dtype=np.float64)
        block_sums = demands.reshape(SCREEN_N_BLOCKS, SCREEN_BLOCK_SIZE).sum(axis=1)
        x = np.log1p(block_sums)

        sigma_hat, s_events = screen_series_signal(sid, tier, x, b_range)
        if sigma_hat <= 0.0:
            statuses.append(
                SeriesStatusEntry(
                    series_id=sid,
                    tier=tier,
                    status="degenerate",
                    reason="sigma_hat == 0",
                    first_tick=first_tick,
                    pre_eval_observations=pre_eval_obs,
                    sigma_hat=0.0,
                )
            )
            continue

        statuses.append(
            SeriesStatusEntry(
                series_id=sid,
                tier=tier,
                status="screened",
                reason="eligible",
                first_tick=first_tick,
                pre_eval_observations=pre_eval_obs,
                sigma_hat=sigma_hat,
            )
        )
        raw_events.extend(s_events)

    flagged_events = flag_recurrent_events(raw_events)

    tier_order = ("core", "extended", "sparse")
    tier_counts: list[TierScreeningCounts] = []
    for t_name in tier_order:
        t_statuses = [s for s in statuses if s.tier == t_name]
        t_screened = sum(1 for s in t_statuses if s.status == "screened")
        t_degen = sum(1 for s in t_statuses if s.status == "degenerate")
        t_elig = t_screened + t_degen
        t_evs = [e for e in flagged_events if e.tier == t_name]
        t_qual_all = sum(1 for e in t_evs if e.qualifying)
        t_rec = sum(1 for e in t_evs if e.qualifying and e.recurrent)
        t_n_qual = sum(1 for e in t_evs if e.qualifying and not e.recurrent)
        t_n_strong = sum(1 for e in t_evs if e.qualifying and e.strong and not e.recurrent)
        tier_counts.append(
            TierScreeningCounts(
                tier=t_name,
                eligible_count=t_elig,
                screened_count=t_screened,
                degenerate_count=t_degen,
                total_changepoints=len(t_evs),
                qualifying_including_recurrent=t_qual_all,
                recurrent_qualifying=t_rec,
                n_qual=t_n_qual,
                n_strong=t_n_strong,
            )
        )

    n_qual_total = sum(tc.n_qual for tc in tier_counts)
    n_strong_total = sum(tc.n_strong for tc in tier_counts)
    d020_outcome: Literal["natural_drift_primary", "controlled_injection_primary"] = (
        "controlled_injection_primary"
        if n_qual_total < MIN_QUALIFYING_FLOOR
        else "natural_drift_primary"
    )

    holiday_summary = compute_d028_holiday_counts(
        b_range,
        eval_start_tick=eval_start_tick,
    )
    calibration_rows = run_synthetic_calibration(seed=calibration_seed)

    return NaturalDriftScreeningResult(
        total_series=len(all_series_keys),
        screened_start_tick=SCREEN_START_TICK,
        screened_end_tick=SCREEN_END_TICK,
        unscreened_tail_ticks=tuple(range(SCREEN_END_TICK + 1, axis_len)),
        return_days_screened_window=return_days_screened,
        return_days_all_ticks=return_days_all,
        series_statuses=tuple(statuses),
        events=flagged_events,
        tier_counts=tuple(tier_counts),
        n_qual_total=n_qual_total,
        n_strong_total=n_strong_total,
        d020_outcome=d020_outcome,
        holiday_summary=holiday_summary,
        calibration_rows=calibration_rows,
    )


def render_screening_markdown(
    result: NaturalDriftScreeningResult,
    provenance: ScreeningProvenance,
) -> str:
    """Render docs/results/natural_drift_screening.md deterministically (D-030 #9)."""
    lines: list[str] = []
    lines.append("# Natural-Drift Screening Report (D-030 / D-028 / D-029)")
    lines.append("")
    lines.append(
        "Pre-registered natural-drift screening executed strictly on `demand` "
        "(D-029 item 2) with zero forecast, baseline, or detector inputs."
    )
    lines.append("")

    # 1. Provenance
    lines.append("## 1. Provenance")
    lines.append("")
    lines.append(f"- Command: `{provenance.command}`")
    lines.append(f"- Git commit SHA: `{provenance.git_commit}` (clean: `{provenance.git_clean}`)")
    lines.append(f"- `series.parquet` SHA-256: `{provenance.series_sha256}`")
    lines.append(f"- `series_meta.parquet` SHA-256: `{provenance.series_meta_sha256}`")
    lines.append(
        f"- Versions: python={provenance.python_version}, numpy={provenance.numpy_version}, "
        f"pandas={provenance.pandas_version}, ruptures={provenance.ruptures_version}, "
        f"holidays={provenance.holidays_version}"
    )
    lines.append("")

    # 2. Parameters & Limitations
    lines.append("## 2. Protocol Parameters & Limitations (D-030)")
    lines.append("")
    lines.append(
        f"- Screened ticks: `{result.screened_start_tick}..{result.screened_end_tick}` "
        f"({SCREEN_N_BLOCKS} blocks x {SCREEN_BLOCK_SIZE} business ticks = "
        f"{SCREEN_N_BLOCKS * SCREEN_BLOCK_SIZE} ticks)."
    )
    lines.append(
        f"- Unscreened evaluation tail ticks: `{list(result.unscreened_tail_ticks)}` "
        "(4 ticks excluded by the exact 208-block partition)."
    )
    lines.append(
        "- Signal: `x_j = ln(1 + sum(demand over block j))` (`demand` only, no holiday removal)."
    )
    lines.append(
        f"- Change-point detector: `ruptures.Pelt(model='{PELT_MODEL}', "
        f"min_size={PELT_MIN_SIZE}, jump={PELT_JUMP})`, "
        f"penalty = `{PENALTY_FACTOR:.1f} * sigma_hat^2 * ln({SCREEN_N_BLOCKS})`."
    )
    lines.append(
        f"- Qualifying threshold: `|delta| >= max({QUALIFYING_ABS_FLOOR}, sigma_hat)`; "
        "strong threshold: "
        f"`|delta| >= max({STRONG_ABS_FLOOR}, {STRONG_SIGMA_MULT:.1f} * sigma_hat)`."
    )
    lines.append(
        "- Seasonal-recurrence guard: pairs of same-series, same-sign qualifying events "
        f"separated by `{RECURRENCE_PERIOD_BLOCKS}k +/- {RECURRENCE_TOLERANCE_BLOCKS}` blocks "
        f"(`k in {list(RECURRENCE_HARMONICS)}`) are both flagged recurrent and excluded from "
        "`N_qual` / `N_strong`."
    )
    lines.append(
        f"- Return days (`demand_net < 0`, target `0`, D-029 item 3): "
        f"`{result.return_days_screened_window}` series-days in the screened window "
        f"(`{result.return_days_all_ticks}` across all ticks `0..1304`)."
    )
    lines.append(
        "- Stated limitations: (1) no holiday removal is applied to the block signal; "
        "(2) seasonality visible in only a single year is not caught by the recurrence guard, "
        "and genuine events coinciding with a 52k-block echo are excluded; "
        "(3) autocorrelated series can produce spurious level-shift candidates (see Section 7)."
    )
    lines.append("")

    # 3. D-020 #6 Outcome & Summary Counts
    lines.append("## 3. Summary Counts & D-020 #6 Outcome")
    lines.append("")
    if result.d020_outcome == "natural_drift_primary":
        outcome_desc = (
            f"`N_qual = {result.n_qual_total} >= {MIN_QUALIFYING_FLOOR}`: "
            "**natural drift remains the primary continual-learning evaluation** "
            "(per D-030 item 7, both all non-recurrent qualifying segments `N_qual` and "
            "strong-only segments `N_strong` are reported in M10 because autocorrelation "
            "alone can exceed the floor)."
        )
    else:
        outcome_desc = (
            f"`N_qual = {result.n_qual_total} < {MIN_QUALIFYING_FLOOR}`: "
            "**controlled injection on real series becomes the primary continual-learning "
            "evaluation** (D-020 item 6)."
        )
    lines.append(f"- **D-020 #6 Outcome (`{result.d020_outcome}`):** {outcome_desc}")
    lines.append(
        f"- **Overall non-recurrent qualifying events (`N_qual`):** `{result.n_qual_total}`"
    )
    lines.append(
        f"- **Overall non-recurrent strong events (`N_strong`):** `{result.n_strong_total}`"
    )
    lines.append("")
    lines.append(
        "| Tier | Eligible | Screened | Degenerate | Total Pelt CPs | "
        "Qualifying (incl. recurrent) | Recurrent Qualifying | N_qual | N_strong |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tc in result.tier_counts:
        lines.append(
            f"| {tc.tier} | {tc.eligible_count} | {tc.screened_count} | {tc.degenerate_count} | "
            f"{tc.total_changepoints} | {tc.qualifying_including_recurrent} | "
            f"{tc.recurrent_qualifying} | {tc.n_qual} | {tc.n_strong} |"
        )
    tot_elig = sum(tc.eligible_count for tc in result.tier_counts)
    tot_scr = sum(tc.screened_count for tc in result.tier_counts)
    tot_deg = sum(tc.degenerate_count for tc in result.tier_counts)
    tot_cps = sum(tc.total_changepoints for tc in result.tier_counts)
    tot_q_all = sum(tc.qualifying_including_recurrent for tc in result.tier_counts)
    tot_rec = sum(tc.recurrent_qualifying for tc in result.tier_counts)
    lines.append(
        f"| **total** | **{tot_elig}** | **{tot_scr}** | **{tot_deg}** | "
        f"**{tot_cps}** | **{tot_q_all}** | **{tot_rec}** | "
        f"**{result.n_qual_total}** | **{result.n_strong_total}** |"
    )
    lines.append("")

    # 4. Series Accounting (all 94)
    screened_s = [s for s in result.series_statuses if s.status == "screened"]
    inelig_s = [s for s in result.series_statuses if s.status == "ineligible"]
    degen_s = [s for s in result.series_statuses if s.status == "degenerate"]
    lines.append("## 4. Series Accounting (All 94 Series)")
    lines.append("")
    lines.append(
        f"- Total series: `{result.total_series}` (`screened={len(screened_s)}`, "
        f"`ineligible={len(inelig_s)}`, `degenerate={len(degen_s)}`)"
    )
    lines.append("")
    lines.append("### 4.1 Ineligible & Degenerate Series")
    lines.append("")
    if not inelig_s and not degen_s:
        lines.append("None.")
    else:
        lines.append("| Series | Tier | Status | First Tick | Pre-Eval Obs | Reason |")
        lines.append("|---|---|---|---:|---:|---|")
        for s in [*inelig_s, *degen_s]:
            ft = str(s.first_tick) if s.first_tick is not None else "N/A"
            lines.append(
                f"| {_format_series_key(s.series_id)} | {s.tier} | {s.status} | {ft} | "
                f"{s.pre_eval_observations} | {s.reason} |"
            )
    lines.append("")
    lines.append("### 4.2 Screened Series")
    lines.append("")
    lines.append("| Series | Tier | First Tick | Pre-Eval Obs | sigma_hat |")
    lines.append("|---|---|---:|---:|---:|")
    for s in screened_s:
        ft = str(s.first_tick) if s.first_tick is not None else "N/A"
        sig = f"{s.sigma_hat:.4f}" if s.sigma_hat is not None else "N/A"
        lines.append(
            f"| {_format_series_key(s.series_id)} | {s.tier} | {ft} | "
            f"{s.pre_eval_observations} | {sig} |"
        )
    lines.append("")

    # 5. Detected Change Points
    lines.append("## 5. Detected Change Points")
    lines.append("")
    if not result.events:
        lines.append("No change points detected.")
    else:
        lines.append(
            "| Series | Tier | Block | Tick (Date) | Seg A -> Seg B Ticks | "
            "Seg A -> Seg B Dates | Dir | delta | sigma_hat | Qualifying | Strong | Recurrent |"
        )
        lines.append("|---|---|---:|---|---|---|---:|---:|---:|---|---|---|")
        for ev in result.events:
            lines.append(
                f"| {_format_series_key(ev.series_id)} | {ev.tier} | {ev.block_index} | "
                f"{ev.transition_tick} ({ev.transition_date}) | "
                f"{ev.seg_a_start_tick}..{ev.seg_a_end_tick} -> "
                f"{ev.seg_b_start_tick}..{ev.seg_b_end_tick} | "
                f"{ev.seg_a_start_date}..{ev.seg_b_end_date} | "
                f"{ev.direction} | {ev.delta:+.4f} | {ev.sigma_hat:.4f} | "
                f"{ev.qualifying} | {ev.strong} | {ev.recurrent} |"
            )
    lines.append("")

    # 6. D-028 Holiday Counts
    hs = result.holiday_summary
    lines.append("## 6. D-028 Holiday Suppression Counts (Locked `holidays` Package)")
    lines.append("")
    lines.append(
        f"- Locked `holidays` version: `{hs.holidays_version}`; axis ticks: `{hs.axis_len}`; "
        f"warm-up ticks (`0..{hs.warmup_len - 1}`): `{hs.warmup_len}`."
    )
    lines.append(
        "- **Selected primary half-window `w` (`<= 10%` warm-up union budget):** "
        f"`w = {hs.selected_window_days}` business ticks."
    )
    lines.append("")
    lines.append(
        "| Calendar | Window w (bdays) | Holiday Ticks | "
        "Suppressed All (Share) | Suppressed Warm-up (Share) |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for row in hs.rows:
        lines.append(
            f"| {row.calendar_name} | {row.window_days} | {row.holiday_ticks_total} | "
            f"{row.suppressed_all_ticks} ({row.suppressed_all_share:.1%}) | "
            f"{row.suppressed_warmup_ticks} ({row.suppressed_warmup_share:.1%}) |"
        )
    lines.append("")

    # 7. Synthetic Calibration
    lines.append("## 7. Synthetic Calibration (D-030 Item 8)")
    lines.append("")
    lines.append("| Scenario | Replicates | Metric | Rate |")
    lines.append("|---|---:|---|---:|")
    for cr in result.calibration_rows:
        lines.append(f"| {cr.scenario} | {cr.n_replicates} | {cr.metric_name} | {cr.rate:.2%} |")
    lines.append("")

    return "\n".join(lines)
