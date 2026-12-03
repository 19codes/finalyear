"""Pure analysis computations and deterministic markdown rendering (D-026, D-027)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from driftcl.analysis.bootstrap import (
    log_mae_ratio,
    lower_volume_point,
    macro_metric_point,
    macro_metric_samples,
    make_block_weights,
    paired_difference,
    percentile_interval,
    spearman_rows,
    weighted_series_mae,
)
from driftcl.analysis.gate import GateError, TierSummary
from driftcl.analysis.panel import SeriesInfo, assert_same_valid_pattern, tier_mask
from driftcl.analysis.summaries import (
    quantile_summary,
    top_k_share,
    win_counts,
    yearly_macro_mase,
)
from driftcl.config import EvaluationConfig

ExpectedRunsSpec: TypeAlias = Mapping[str, tuple[int, ...] | None]

EXPECTED_SERIES_SHA256: str = "91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB"
EXPECTED_META_SHA256: str = "FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1"

DEFAULT_SEED: int = 20261128
DEFAULT_N_RESAMPLES: int = 10000
BLOCK_LENGTHS: tuple[int, int, int] = (20, 5, 60)
PRIMARY_BLOCK_LENGTH: int = 20

MODEL_ORDER: tuple[str, ...] = (
    "persistence",
    "seasonal-naive",
    "static",
    "full-retrain",
    "naive-retrain",
    "lightgbm",
)
ALL_TIERS: tuple[str, ...] = ("core", "extended", "sparse", "all")
FORMAL_TIERS: tuple[str, ...] = ("core", "extended", "sparse")
FORMAL_PAIRS: tuple[tuple[str, str], ...] = (
    ("full-retrain", "static"),
    ("naive-retrain", "static"),
    ("lightgbm", "static"),
    ("naive-retrain", "full-retrain"),
    ("lightgbm", "full-retrain"),
    ("lightgbm", "naive-retrain"),
)
LOWER_VOLUME_PRIMARY_PAIR: tuple[str, str] = ("lightgbm", "full-retrain")
LOWER_VOLUME_SECONDARY_PAIRS: tuple[tuple[str, str], ...] = (
    ("lightgbm", "naive-retrain"),
    ("lightgbm", "static"),
)
DEFAULT_EXPECTED_RUNS: dict[str, tuple[int, ...] | None] = {
    "persistence": None,
    "seasonal-naive": None,
    "static": (42, 43, 44, 45, 46),
    "full-retrain": (42, 43, 44, 45, 46),
    "naive-retrain": (42, 43, 44, 45, 46),
    "lightgbm": (42, 43, 44, 45, 46),
}
EXPECTED_EVAL_TICKS: tuple[int, ...] = tuple(range(261, 1305))
DEFAULT_CALENDAR_YEARS: tuple[int, ...] = (2013, 2014, 2015, 2016)
GATE_RTOL: float = 1e-9


@dataclass(frozen=True)
class RunRecord:
    """Metadata and gate summaries for one finished evaluation run (D-026 item 3; D-027 item 8)."""

    model: str
    seed: int
    run_id: str
    logged_summaries: Mapping[str, TierSummary]
    recomputed_summaries: Mapping[str, TierSummary]


@dataclass(frozen=True)
class GateCheckRow:
    """Per-run and per-tier verification outcome (D-026 item 3)."""

    model: str
    seed: int
    run_id: str
    tier: str
    passed: bool
    recomputed_mae: float
    logged_mae: float
    recomputed_mase: float
    logged_mase: float
    recomputed_series_count: int | None
    logged_series_count: int | None


@dataclass(frozen=True)
class SeedIdentityRow:
    """Seed-averaged versus mean-of-logged verification row (D-026 item 4; D-027 item 5)."""

    model: str
    tier: str
    metric: str
    recomputed: float
    logged_mean: float
    rel_diff: float
    passed: bool


@dataclass(frozen=True)
class ProvenanceMetadata:
    """Reproducibility and input provenance metadata for the analysis report (D-026 item 9)."""

    command_line: str
    git_sha: str
    git_clean: bool
    data_series_sha256: str
    data_meta_sha256: str
    eval_config: EvaluationConfig
    n_resamples: int
    seed: int
    block_lengths: tuple[int, ...]
    python_version: str
    numpy_version: str
    pandas_version: str
    runs: tuple[RunRecord, ...]


@dataclass(frozen=True)
class HeadlineRow:
    """Headline seed-averaged macro metrics row (D-026 item 4)."""

    model: str
    tier: str
    macro_mase: float
    macro_mae: float
    n_valid_mase: int
    n_valid_mae: int


@dataclass(frozen=True)
class PairedBootstrapRow:
    """Paired block-bootstrap comparison row across block lengths (D-026 item 5; D-027 item 3)."""

    metric: str
    tier: str
    model_a: str
    model_b: str
    point_diff: float
    ci_by_l: dict[int, tuple[float, float]]
    label: str


@dataclass(frozen=True)
class InterpretationRow:
    """Consistency classification between macro-MAE and macro-MASE at L=20 (D-027 item 4)."""

    tier: str
    model_a: str
    model_b: str
    mae_class: str
    mase_class: str
    label: str


@dataclass(frozen=True)
class OverTimeRow:
    """Calendar-year macro-MASE and difference to static (D-026 item 6)."""

    tier: str
    year: int
    model: str
    macro_mase: float
    n_included: int
    diff_to_static: float


@dataclass(frozen=True)
class ScaleDistRow:
    """Distribution quantiles of scale or scale/volume per tier (D-026 item 7)."""

    tier: str
    stat_name: str
    quantiles: dict[str, float]
    n_included: int


@dataclass(frozen=True)
class ModelScaleCheckRow:
    """Per-model per-series MASE concentration and median (D-026 item 7)."""

    tier: str
    model: str
    top3_share: float
    median_mase: float
    n_included: int


@dataclass(frozen=True)
class WinCountRow:
    """Pairwise win counts on MAE-included series (D-026 item 7)."""

    tier: str
    model_a: str
    model_b: str
    a_lower: int
    b_lower: int
    ties: int


@dataclass(frozen=True)
class LowerVolumeRow:
    """Lower-volume Spearman rho point, intervals, NaN counts, and verdict (D-026 item 8)."""

    role: str
    model_a: str
    model_b: str
    rho_point: float
    n_used: int
    n_dropped: int
    ci_by_l: dict[int, tuple[float, float]]
    n_nan_by_l: dict[int, int]
    verdict: str


@dataclass(frozen=True)
class MedianLogRatioRow:
    """Median log MAE ratio per formal tier for primary pair (D-026 item 8)."""

    tier: str
    model_a: str
    model_b: str
    median_r_s: float
    n_valid: int


@dataclass(frozen=True)
class ForecastAnalysisResult:
    """Complete structured output of the D-026/D-027 forecast analysis protocol."""

    provenance: ProvenanceMetadata
    is_non_default: bool
    gate_rows: tuple[GateCheckRow, ...]
    seed_identity_rows: tuple[SeedIdentityRow, ...]
    headline_rows: tuple[HeadlineRow, ...]
    bootstrap_rows: tuple[PairedBootstrapRow, ...]
    interpretation_rows: tuple[InterpretationRow, ...]
    over_time_rows: tuple[OverTimeRow, ...]
    scale_dist_rows: tuple[ScaleDistRow, ...]
    model_scale_rows: tuple[ModelScaleCheckRow, ...]
    win_count_rows: tuple[WinCountRow, ...]
    lower_volume_rows: tuple[LowerVolumeRow, ...]
    median_log_ratio_rows: tuple[MedianLogRatioRow, ...]


def classify_interval_sign(interval: tuple[float, float]) -> str:
    """Classify an interval as positive, negative, or includes_zero (D-027 item 4)."""
    lo, hi = interval
    if math.isnan(lo) or math.isnan(hi):
        return "includes_zero"
    if lo > 0.0:
        return "positive"
    if hi < 0.0:
        return "negative"
    return "includes_zero"


def classify_distinguishability(
    intervals_by_l: Mapping[int, tuple[float, float]],
    block_lengths: Sequence[int] = BLOCK_LENGTHS,
) -> str:
    """Classify distinguishability across block lengths (D-026 item 5; D-027 item 3).

    Returns 'distinguishable' if the 95% interval excludes 0 at all L on the same side;
    'not distinguishable (sign flips across L)' if it excludes 0 at all L on differing sides;
    otherwise 'not distinguishable'.
    """
    signs = [classify_interval_sign(intervals_by_l[lbl]) for lbl in block_lengths]
    if all(s == "positive" for s in signs) or all(s == "negative" for s in signs):
        return "distinguishable"
    if all(s in ("positive", "negative") for s in signs):
        return "not distinguishable (sign flips across L)"
    return "not distinguishable"


def classify_interpretation(
    mae_interval_l20: tuple[float, float],
    mase_interval_l20: tuple[float, float],
) -> tuple[str, str, str]:
    """Classify MAE and MASE interval alignment at L=20 (D-026 item 7; D-027 item 4).

    Returns (mae_class, mase_class, label) where label is 'interpretable' if classes match,
    else 'metric-dependent'.
    """
    mae_class = classify_interval_sign(mae_interval_l20)
    mase_class = classify_interval_sign(mase_interval_l20)
    label = "interpretable" if mae_class == mase_class else "metric-dependent"
    return (mae_class, mase_class, label)


def classify_lower_volume_verdict(
    intervals_by_l: Mapping[int, tuple[float, float]],
    block_lengths: Sequence[int] = BLOCK_LENGTHS,
) -> str:
    """Classify lower-volume hypothesis verdict across block lengths (D-026 item 8).

    Returns 'supported' only if interval > 0 at all L; 'contradicted' only if interval < 0
    at all L; otherwise 'not established'.
    """
    for lbl in block_lengths:
        lo, hi = intervals_by_l[lbl]
        if math.isnan(lo) or math.isnan(hi):
            return "not established"
    signs = [classify_interval_sign(intervals_by_l[lbl]) for lbl in block_lengths]
    if all(s == "positive" for s in signs):
        return "supported"
    if all(s == "negative" for s in signs):
        return "contradicted"
    return "not established"


def evaluate_seed_average_identity(
    seed_averaged_abs_err: Mapping[str, NDArray[np.float64]],
    runs_by_model: Mapping[str, Sequence[RunRecord]],
    series_info: SeriesInfo,
    *,
    tiers: Sequence[str] = ALL_TIERS,
    rtol: float = GATE_RTOL,
) -> list[SeedIdentityRow]:
    """Verify seed-averaged macro metrics match mean of logged per-seed values (D-027 item 5).

    Evaluated for every model with more than 1 run across all specified tiers and both metrics.
    """
    rows: list[SeedIdentityRow] = []
    ordered_models = [m for m in MODEL_ORDER if m in seed_averaged_abs_err]
    for m in sorted(seed_averaged_abs_err.keys()):
        if m not in ordered_models:
            ordered_models.append(m)

    for model in ordered_models:
        model_runs = runs_by_model.get(model, ())
        if len(model_runs) <= 1:
            continue
        mat = seed_averaged_abs_err[model]

        for tier in tiers:
            for r in model_runs:
                if tier not in r.logged_summaries:
                    raise GateError(
                        f"Run '{r.run_id}' (model={model}) missing tier '{tier}' "
                        f"in logged_summaries"
                    )
            t_mask = tier_mask(series_info, tier)

            # macro_mae
            recomp_mae = macro_metric_point(mat, series_info.mae_included & t_mask, scale=None)
            logged_maes = [r.logged_summaries[tier].macro_mae for r in model_runs]
            logged_mae_mean = float(np.mean(logged_maes))
            mae_passed, mae_rel = _compare_scalar(recomp_mae, logged_mae_mean, rtol)
            rows.append(
                SeedIdentityRow(
                    model=model,
                    tier=tier,
                    metric="macro_mae",
                    recomputed=recomp_mae,
                    logged_mean=logged_mae_mean,
                    rel_diff=mae_rel,
                    passed=mae_passed,
                )
            )

            # macro_mase
            recomp_mase = macro_metric_point(
                mat, series_info.mase_included & t_mask, scale=series_info.scale
            )
            logged_mases = [r.logged_summaries[tier].macro_mase for r in model_runs]
            logged_mase_mean = float(np.mean(logged_mases))
            mase_passed, mase_rel = _compare_scalar(recomp_mase, logged_mase_mean, rtol)
            rows.append(
                SeedIdentityRow(
                    model=model,
                    tier=tier,
                    metric="macro_mase",
                    recomputed=recomp_mase,
                    logged_mean=logged_mase_mean,
                    rel_diff=mase_rel,
                    passed=mase_passed,
                )
            )

    return rows


def _compare_scalar(a: float, b: float, rtol: float) -> tuple[bool, float]:
    """Compare two scalars under NaN==NaN and relative tolerance rtol."""
    if math.isnan(a) and math.isnan(b):
        return (True, 0.0)
    if math.isnan(a) or math.isnan(b):
        return (False, float("nan"))
    diff = abs(a - b)
    denom = max(abs(a), abs(b))
    rel = (diff / denom) if denom > 0.0 else 0.0
    return (rel <= rtol, rel)


def _ordered_models_from_keys(keys: Sequence[str]) -> list[str]:
    ordered = [m for m in MODEL_ORDER if m in keys]
    for m in sorted(keys):
        if m not in ordered:
            ordered.append(m)
    return ordered


def _per_series_valid_mae(abs_err: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute unweighted MAE per series over valid (non-NaN) ticks, NaN if all-NaN."""
    T, S = abs_err.shape
    out = np.full(S, np.nan, dtype=np.float64)
    for s in range(S):
        col = abs_err[:, s]
        fin = col[~np.isnan(col)]
        if fin.size > 0:
            out[s] = float(np.mean(fin))
    return out


def compute_analysis_results(
    abs_err_by_model: Mapping[str, NDArray[np.float64]],
    series_info: SeriesInfo,
    tick_years: NDArray[np.integer[Any]],
    provenance: ProvenanceMetadata,
    gate_rows: Sequence[GateCheckRow],
    seed_identity_rows: Sequence[SeedIdentityRow],
    *,
    block_lengths: Sequence[int] = BLOCK_LENGTHS,
    years: Sequence[int] = DEFAULT_CALENDAR_YEARS,
    pairs: Sequence[tuple[str, str]] | None = None,
    lower_volume_primary: tuple[str, str] | None = LOWER_VOLUME_PRIMARY_PAIR,
    lower_volume_secondary: Sequence[tuple[str, str]] | None = LOWER_VOLUME_SECONDARY_PAIRS,
) -> ForecastAnalysisResult:
    """Compute all tables and rule-derived labels for D-026/D-027 (pure in-memory computation)."""
    assert_same_valid_pattern(abs_err_by_model)

    first_mat = next(iter(abs_err_by_model.values()))
    n_ticks, n_series = first_mat.shape
    if n_series != len(series_info.series_ids):
        raise ValueError(
            f"Matrix series count {n_series} disagrees with SeriesInfo "
            f"({len(series_info.series_ids)})"
        )
    if tick_years.shape != (n_ticks,):
        raise ValueError(f"tick_years shape {tick_years.shape} disagrees with n_ticks {n_ticks}")

    models = _ordered_models_from_keys(list(abs_err_by_model.keys()))
    active_pairs = (
        list(pairs)
        if pairs is not None
        else [p for p in FORMAL_PAIRS if p[0] in abs_err_by_model and p[1] in abs_err_by_model]
    )

    is_non_default = (
        provenance.n_resamples != DEFAULT_N_RESAMPLES or provenance.seed != DEFAULT_SEED
    )

    # Precompute block weights per L using a fresh default_rng(seed) (D-027 item 1)
    weights_by_l: dict[int, NDArray[np.int32]] = {}
    for lbl in block_lengths:
        rng = np.random.default_rng(provenance.seed)
        weights_by_l[lbl] = make_block_weights(n_ticks, lbl, provenance.n_resamples, rng)

    # Precompute weighted_series_mae once per (model, L)
    w_mae_cache: dict[tuple[str, int], NDArray[np.float64]] = {}
    per_series_mae_cache: dict[str, NDArray[np.float64]] = {}
    for model in models:
        mat = abs_err_by_model[model]
        per_series_mae_cache[model] = _per_series_valid_mae(mat)
        for lbl in block_lengths:
            w_mae_cache[(model, lbl)] = weighted_series_mae(mat, weights_by_l[lbl])

    # Precompute tier masks & point metrics
    t_masks = {t: tier_mask(series_info, t) for t in ALL_TIERS}
    valid_scale_mask = np.isfinite(series_info.scale) & (series_info.scale > 0.0)

    headline_rows: list[HeadlineRow] = []
    macro_point_cache: dict[tuple[str, str, str], float] = {}
    for tier in ALL_TIERS:
        inc_mae = series_info.mae_included & t_masks[tier]
        inc_mase = series_info.mase_included & t_masks[tier]
        n_mae = int(np.sum(inc_mae))
        n_mase = int(np.sum(inc_mase & valid_scale_mask))
        for model in models:
            mat = abs_err_by_model[model]
            pt_mae = macro_metric_point(mat, inc_mae, scale=None)
            pt_mase = macro_metric_point(mat, inc_mase, scale=series_info.scale)
            macro_point_cache[(model, tier, "macro_mae")] = pt_mae
            macro_point_cache[(model, tier, "macro_mase")] = pt_mase
            headline_rows.append(
                HeadlineRow(
                    model=model,
                    tier=tier,
                    macro_mase=pt_mase,
                    macro_mae=pt_mae,
                    n_valid_mase=n_mase,
                    n_valid_mae=n_mae,
                )
            )

    # Precompute macro_metric_samples per (model, L, tier, metric)
    macro_samples_cache: dict[tuple[str, int, str, str], NDArray[np.float64] | None] = {}
    for model in models:
        for lbl in block_lengths:
            s_mae = w_mae_cache[(model, lbl)]
            for tier in FORMAL_TIERS:
                inc_mae = series_info.mae_included & t_masks[tier]
                inc_mase = series_info.mase_included & t_masks[tier] & valid_scale_mask
                macro_samples_cache[(model, lbl, tier, "macro_mae")] = (
                    macro_metric_samples(s_mae, inc_mae, scale=None) if np.any(inc_mae) else None
                )
                macro_samples_cache[(model, lbl, tier, "macro_mase")] = (
                    macro_metric_samples(s_mae, inc_mase, scale=series_info.scale)
                    if np.any(inc_mase)
                    else None
                )

    # Section 4: Paired block bootstrap (macro_mase and macro_mae)
    bootstrap_rows: list[PairedBootstrapRow] = []
    pair_ci_l20: dict[tuple[str, str, str, str], tuple[float, float]] = {}

    for metric in ("macro_mase", "macro_mae"):
        for tier in FORMAL_TIERS:
            for model_a, model_b in active_pairs:
                pt_diff = (
                    macro_point_cache[(model_a, tier, metric)]
                    - macro_point_cache[(model_b, tier, metric)]
                )
                ci_by_l: dict[int, tuple[float, float]] = {}
                for lbl in block_lengths:
                    sa = macro_samples_cache[(model_a, lbl, tier, metric)]
                    sb = macro_samples_cache[(model_b, lbl, tier, metric)]
                    if sa is None or sb is None:
                        ci_by_l[lbl] = (float("nan"), float("nan"))
                    else:
                        diff_s = paired_difference(sa, sb)
                        ci_by_l[lbl] = percentile_interval(diff_s, 2.5, 97.5)
                label = classify_distinguishability(ci_by_l, block_lengths)
                bootstrap_rows.append(
                    PairedBootstrapRow(
                        metric=metric,
                        tier=tier,
                        model_a=model_a,
                        model_b=model_b,
                        point_diff=pt_diff,
                        ci_by_l=ci_by_l,
                        label=label,
                    )
                )
                primary_l = (
                    PRIMARY_BLOCK_LENGTH if PRIMARY_BLOCK_LENGTH in ci_by_l else block_lengths[0]
                )
                pair_ci_l20[(metric, tier, model_a, model_b)] = ci_by_l[primary_l]

    # Section 5: Interpretation rule per pair and formal tier at L = 20
    interpretation_rows: list[InterpretationRow] = []
    for tier in FORMAL_TIERS:
        for model_a, model_b in active_pairs:
            mae_ci = pair_ci_l20[("macro_mae", tier, model_a, model_b)]
            mase_ci = pair_ci_l20[("macro_mase", tier, model_a, model_b)]
            mae_cls, mase_cls, lbl = classify_interpretation(mae_ci, mase_ci)
            interpretation_rows.append(
                InterpretationRow(
                    tier=tier,
                    model_a=model_a,
                    model_b=model_b,
                    mae_class=mae_cls,
                    mase_class=mase_cls,
                    label=lbl,
                )
            )

    # Section 6: Over time
    over_time_raw: dict[tuple[str, str, int], tuple[float, int]] = {}
    for tier in FORMAL_TIERS:
        inc_mase = series_info.mase_included & t_masks[tier]
        for model in models:
            ym = yearly_macro_mase(
                abs_err_by_model[model], tick_years, inc_mase, series_info.scale, years
            )
            for yr in years:
                over_time_raw[(tier, model, yr)] = ym[yr]

    over_time_rows: list[OverTimeRow] = []
    for tier in FORMAL_TIERS:
        for yr in years:
            static_mase = over_time_raw.get((tier, "static", yr), (float("nan"), 0))[0]
            for model in models:
                mase_val, n_inc = over_time_raw[(tier, model, yr)]
                diff_static = (
                    mase_val - static_mase
                    if not (math.isnan(mase_val) or math.isnan(static_mase))
                    else float("nan")
                )
                over_time_rows.append(
                    OverTimeRow(
                        tier=tier,
                        year=yr,
                        model=model,
                        macro_mase=mase_val,
                        n_included=n_inc,
                        diff_to_static=diff_static,
                    )
                )

    # Section 7: MASE-scale check
    scale_dist_rows: list[ScaleDistRow] = []
    model_scale_rows: list[ModelScaleCheckRow] = []
    win_count_rows: list[WinCountRow] = []

    for tier in FORMAL_TIERS:
        inc_mase = series_info.mase_included & t_masks[tier] & valid_scale_mask
        n_inc_mase = int(np.sum(inc_mase))
        scale_vals = series_info.scale[inc_mase]
        if scale_vals.size > 0 and np.any(np.isfinite(scale_vals)):
            scale_q = quantile_summary(scale_vals)
        else:
            scale_q = {k: float("nan") for k in ("min", "p10", "p25", "p50", "p75", "p90", "max")}
        scale_dist_rows.append(
            ScaleDistRow(
                tier=tier,
                stat_name="scale",
                quantiles=scale_q,
                n_included=n_inc_mase,
            )
        )

        # scale / volume on MASE-included series with finite positive volume
        vol_vals = series_info.volume[inc_mase]
        sv_valid = np.isfinite(vol_vals) & (vol_vals > 0.0)
        if np.any(sv_valid):
            sv_ratios = scale_vals[sv_valid] / vol_vals[sv_valid]
            sv_q = quantile_summary(sv_ratios)
            n_sv = int(np.sum(sv_valid))
        else:
            sv_q = {k: float("nan") for k in ("min", "p10", "p25", "p50", "p75", "p90", "max")}
            n_sv = 0
        scale_dist_rows.append(
            ScaleDistRow(
                tier=tier,
                stat_name="scale_over_volume",
                quantiles=sv_q,
                n_included=n_sv,
            )
        )

        for model in models:
            mae_vec = per_series_mae_cache[model]
            mase_mask = inc_mase & np.isfinite(mae_vec)
            if np.any(mase_mask):
                per_s_mase = mae_vec[mase_mask] / series_info.scale[mase_mask]
                med_mase = float(np.median(per_s_mase))
                total_mase = float(np.sum(per_s_mase))
                top3 = top_k_share(per_s_mase, k=3) if total_mase > 0.0 else float("nan")
                n_m = int(np.sum(mase_mask))
            else:
                med_mase = float("nan")
                top3 = float("nan")
                n_m = 0
            model_scale_rows.append(
                ModelScaleCheckRow(
                    tier=tier,
                    model=model,
                    top3_share=top3,
                    median_mase=med_mase,
                    n_included=n_m,
                )
            )

        inc_mae = series_info.mae_included & t_masks[tier]
        for model_a, model_b in active_pairs:
            a_low, b_low, ties = win_counts(
                per_series_mae_cache[model_a],
                per_series_mae_cache[model_b],
                inc_mae,
            )
            win_count_rows.append(
                WinCountRow(
                    tier=tier,
                    model_a=model_a,
                    model_b=model_b,
                    a_lower=a_low,
                    b_lower=b_low,
                    ties=ties,
                )
            )

    # Section 8: Lower-volume hypothesis
    lv_pairs_spec: list[tuple[str, str, str]] = []
    if (
        lower_volume_primary is not None
        and lower_volume_primary[0] in abs_err_by_model
        and lower_volume_primary[1] in abs_err_by_model
    ):
        lv_pairs_spec.append(("primary", lower_volume_primary[0], lower_volume_primary[1]))
    if lower_volume_secondary is not None:
        for pa, pb in lower_volume_secondary:
            if pa in abs_err_by_model and pb in abs_err_by_model:
                lv_pairs_spec.append(("secondary", pa, pb))

    lv_candidates = series_info.mae_included & np.isfinite(series_info.volume)
    v_cand = series_info.volume[lv_candidates]

    lower_volume_rows: list[LowerVolumeRow] = []
    for role, pa, pb in lv_pairs_spec:
        rho_pt, n_used, n_dropped = lower_volume_point(
            abs_err_by_model[pa],
            abs_err_by_model[pb],
            series_info.volume,
            series_info.mae_included,
        )
        ci_by_l_lv: dict[int, tuple[float, float]] = {}
        n_nan_by_l: dict[int, int] = {}
        for lbl in block_lengths:
            r_all = log_mae_ratio(w_mae_cache[(pa, lbl)], w_mae_cache[(pb, lbl)])
            r_cand = r_all[:, lv_candidates]
            samples_rho = spearman_rows(v_cand, r_cand)
            fin_rho = samples_rho[np.isfinite(samples_rho)]
            n_nan = int(samples_rho.size - fin_rho.size)
            n_nan_by_l[lbl] = n_nan
            if fin_rho.size > 0:
                ci_by_l_lv[lbl] = percentile_interval(fin_rho, 2.5, 97.5)
            else:
                ci_by_l_lv[lbl] = (float("nan"), float("nan"))

        verdict = classify_lower_volume_verdict(ci_by_l_lv, block_lengths)
        lower_volume_rows.append(
            LowerVolumeRow(
                role=role,
                model_a=pa,
                model_b=pb,
                rho_point=rho_pt,
                n_used=n_used,
                n_dropped=n_dropped,
                ci_by_l=ci_by_l_lv,
                n_nan_by_l=n_nan_by_l,
                verdict=verdict,
            )
        )

    median_log_ratio_rows: list[MedianLogRatioRow] = []
    if (
        lower_volume_primary is not None
        and lower_volume_primary[0] in abs_err_by_model
        and lower_volume_primary[1] in abs_err_by_model
    ):
        pa, pb = lower_volume_primary
        r_vec = log_mae_ratio(per_series_mae_cache[pa], per_series_mae_cache[pb])
        for tier in FORMAL_TIERS:
            mask_r = series_info.mae_included & t_masks[tier] & np.isfinite(r_vec)
            if np.any(mask_r):
                med_r = float(np.median(r_vec[mask_r]))
                n_r = int(np.sum(mask_r))
            else:
                med_r = float("nan")
                n_r = 0
            median_log_ratio_rows.append(
                MedianLogRatioRow(
                    tier=tier,
                    model_a=pa,
                    model_b=pb,
                    median_r_s=med_r,
                    n_valid=n_r,
                )
            )

    return ForecastAnalysisResult(
        provenance=provenance,
        is_non_default=is_non_default,
        gate_rows=tuple(gate_rows),
        seed_identity_rows=tuple(seed_identity_rows),
        headline_rows=tuple(headline_rows),
        bootstrap_rows=tuple(bootstrap_rows),
        interpretation_rows=tuple(interpretation_rows),
        over_time_rows=tuple(over_time_rows),
        scale_dist_rows=tuple(scale_dist_rows),
        model_scale_rows=tuple(model_scale_rows),
        win_count_rows=tuple(win_count_rows),
        lower_volume_rows=tuple(lower_volume_rows),
        median_log_ratio_rows=tuple(median_log_ratio_rows),
    )


def _fmt_f4(val: float) -> str:
    if math.isnan(val):
        return "N/A"
    return f"{val:.4f}"


def _fmt_f3(val: float) -> str:
    if math.isnan(val):
        return "N/A"
    return f"{val:.3f}"


def _fmt_ci4(ci: tuple[float, float]) -> str:
    lo, hi = ci
    if math.isnan(lo) or math.isnan(hi):
        return "[N/A, N/A]"
    return f"[{lo:.4f}, {hi:.4f}]"


def _fmt_ci3(ci: tuple[float, float]) -> str:
    lo, hi = ci
    if math.isnan(lo) or math.isnan(hi):
        return "[N/A, N/A]"
    return f"[{lo:.3f}, {hi:.3f}]"


def _fmt_rel(val: float) -> str:
    if math.isnan(val):
        return "N/A"
    return f"{val:.2e}"


def render_forecast_analysis_markdown(result: ForecastAnalysisResult) -> str:
    """Render structured analysis results into deterministic ASCII markdown (D-026, D-027)."""
    prov = result.provenance
    lines: list[str] = []

    # Title and config header
    lines.append("# Forecast Analysis Report (D-026 / D-027)")
    lines.append("")
    header_flags = "NON-DEFAULT, EXPLORATORY | " if result.is_non_default else ""
    lines.append(
        f"Configuration: {header_flags}n_resamples = {prov.n_resamples}, "
        f"seed = {prov.seed}, block_lengths = {list(prov.block_lengths)}"
    )
    lines.append("")

    # Section 1: Provenance
    lines.append("## 1. Provenance")
    lines.append("")
    lines.append("- Protocol references: D-026, D-027")
    lines.append(f"- Command: `{prov.command_line}`")
    lines.append(f"- Git commit SHA: `{prov.git_sha}` (clean: `{prov.git_clean}`)")
    lines.append(f"- Data `series.parquet` SHA-256: `{prov.data_series_sha256}`")
    lines.append(f"- Data `series_meta.parquet` SHA-256: `{prov.data_meta_sha256}`")
    ev = prov.eval_config
    lines.append(
        f"- Evaluation config: eval_start_tick={ev.eval_start_tick}, "
        f"min_history_days={ev.min_history_days}, min_eval_days={ev.min_eval_days}, "
        f"mase_seasonal_period={ev.mase_seasonal_period}, mase_warmup_days={ev.mase_warmup_days}, "
        f"d013_trailing_zero_days={ev.d013_trailing_zero_days}"
    )
    lines.append(
        f"- Bootstrap settings: B={prov.n_resamples}, seed={prov.seed}, "
        f"block_lengths={list(prov.block_lengths)}"
    )
    lines.append(
        f"- Runtime versions: python={prov.python_version}, "
        f"numpy={prov.numpy_version}, pandas={prov.pandas_version}"
    )
    lines.append("")
    lines.append("### Run IDs")
    lines.append("")
    lines.append("| Model | Seed | Run ID |")
    lines.append("|---|---|---|")
    runs_by_model: dict[str, list[RunRecord]] = {}
    for r in prov.runs:
        runs_by_model.setdefault(r.model, []).append(r)
    for model in _ordered_models_from_keys(list(runs_by_model.keys())):
        for r in sorted(runs_by_model[model], key=lambda x: (x.seed, x.run_id)):
            lines.append(f"| {r.model} | {r.seed} | `{r.run_id}` |")
    lines.append("")

    # Section 2: Gate
    lines.append("## 2. Gate")
    lines.append("")
    lines.append("### Per-Run Verification (Recomputed vs Logged, rtol=1e-9)")
    lines.append("")
    lines.append(
        "| Model | Seed | Run ID | Tier | Status | Recomputed MAE | Logged MAE | "
        "Recomputed MASE | Logged MASE | Series Count |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for g in result.gate_rows:
        status = "PASS" if g.passed else "FAIL"
        sc_str = str(g.recomputed_series_count) if g.recomputed_series_count is not None else "N/A"
        lines.append(
            f"| {g.model} | {g.seed} | `{g.run_id}` | {g.tier} | {status} | "
            f"{_fmt_f4(g.recomputed_mae)} | {_fmt_f4(g.logged_mae)} | "
            f"{_fmt_f4(g.recomputed_mase)} | {_fmt_f4(g.logged_mase)} | {sc_str} |"
        )
    lines.append("")
    lines.append("### Seed-Average Identity Verification (rtol=1e-9)")
    lines.append("")
    lines.append("| Model | Tier | Metric | Recomputed | Logged Mean | Relative Diff | Status |")
    lines.append("|---|---|---|---|---|---|---|")
    for s in result.seed_identity_rows:
        status = "PASS" if s.passed else "FAIL"
        lines.append(
            f"| {s.model} | {s.tier} | {s.metric} | {_fmt_f4(s.recomputed)} | "
            f"{_fmt_f4(s.logged_mean)} | {_fmt_rel(s.rel_diff)} | {status} |"
        )
    lines.append("")

    # Section 3: Headline
    lines.append("## 3. Headline (Seed-Averaged)")
    lines.append("")
    lines.append("| Tier | Model | Macro-MASE | Macro-MAE | N Valid MASE | N Valid MAE |")
    lines.append("|---|---|---|---|---|---|")
    for h in result.headline_rows:
        lines.append(
            f"| {h.tier} | {h.model} | {_fmt_f4(h.macro_mase)} | {_fmt_f4(h.macro_mae)} | "
            f"{h.n_valid_mase} | {h.n_valid_mae} |"
        )
    lines.append("")

    # Section 4: Paired block bootstrap
    lines.append("## 4. Paired Block Bootstrap")
    lines.append("")
    lines.append(
        "Intervals are descriptive and uncorrected for multiplicity "
        "(6 pairs x 3 tiers x 2 metrics)."
    )
    lines.append("")
    for metric in ("macro_mase", "macro_mae"):
        metric_title = "Macro-MASE" if metric == "macro_mase" else "Macro-MAE"
        lines.append(f"### {metric_title} Differences (A minus B)")
        lines.append("")
        for tier in FORMAL_TIERS:
            lines.append(f"#### Tier: {tier}")
            lines.append("")
            lines.append(
                "| Pair (A vs B) | Point Diff | 95% CI (L=20) | 95% CI (L=5) | "
                "95% CI (L=60) | Label |"
            )
            lines.append("|---|---|---|---|---|---|")
            tier_rows = [b for b in result.bootstrap_rows if b.metric == metric and b.tier == tier]
            for b in tier_rows:
                ci20 = _fmt_ci4(b.ci_by_l.get(20, (float("nan"), float("nan"))))
                ci5 = _fmt_ci4(b.ci_by_l.get(5, (float("nan"), float("nan"))))
                ci60 = _fmt_ci4(b.ci_by_l.get(60, (float("nan"), float("nan"))))
                lines.append(
                    f"| {b.model_a} vs {b.model_b} | {_fmt_f4(b.point_diff)} | "
                    f"{ci20} | {ci5} | {ci60} | {b.label} |"
                )
            lines.append("")

    # Section 5: Interpretation rule
    lines.append("## 5. Interpretation Rule (L = 20)")
    lines.append("")
    lines.append("| Tier | Pair (A vs B) | MAE Class | MASE Class | Label |")
    lines.append("|---|---|---|---|---|")
    for ir in result.interpretation_rows:
        lines.append(
            f"| {ir.tier} | {ir.model_a} vs {ir.model_b} | {ir.mae_class} | "
            f"{ir.mase_class} | {ir.label} |"
        )
    lines.append("")

    # Section 6: Over time
    lines.append("## 6. Over Time (Calendar-Year Macro-MASE)")
    lines.append("")
    for tier in FORMAL_TIERS:
        lines.append(f"### Tier: {tier}")
        lines.append("")
        lines.append("| Year | Model | Macro-MASE | N Included | Diff to Static |")
        lines.append("|---|---|---|---|---|")
        ot_rows = [r for r in result.over_time_rows if r.tier == tier]
        for r in ot_rows:
            lines.append(
                f"| {r.year} | {r.model} | {_fmt_f4(r.macro_mase)} | "
                f"{r.n_included} | {_fmt_f4(r.diff_to_static)} |"
            )
        lines.append("")

    # Section 7: MASE-scale check
    lines.append("## 7. MASE-Scale Check")
    lines.append("")
    lines.append("### Frozen Scale and Scale-to-Volume Distributions")
    lines.append("")
    lines.append("| Tier | Statistic | N Included | min | p10 | p25 | p50 | p75 | p90 | max |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for sd in result.scale_dist_rows:
        q = sd.quantiles
        lines.append(
            f"| {sd.tier} | {sd.stat_name} | {sd.n_included} | "
            f"{_fmt_f4(q['min'])} | {_fmt_f4(q['p10'])} | {_fmt_f4(q['p25'])} | "
            f"{_fmt_f4(q['p50'])} | {_fmt_f4(q['p75'])} | {_fmt_f4(q['p90'])} | "
            f"{_fmt_f4(q['max'])} |"
        )
    lines.append("")
    lines.append("### Per-Series MASE Concentration (Seed-Averaged)")
    lines.append("")
    lines.append("| Tier | Model | N Included | Top-3 Share | Median MASE |")
    lines.append("|---|---|---|---|---|")
    for ms in result.model_scale_rows:
        lines.append(
            f"| {ms.tier} | {ms.model} | {ms.n_included} | "
            f"{_fmt_f4(ms.top3_share)} | {_fmt_f4(ms.median_mase)} |"
        )
    lines.append("")
    lines.append("### Pairwise MAE Win Counts (MAE-Included Series)")
    lines.append("")
    lines.append("| Tier | Pair (A vs B) | A Lower | B Lower | Ties |")
    lines.append("|---|---|---|---|---|")
    for wc in result.win_count_rows:
        lines.append(
            f"| {wc.tier} | {wc.model_a} vs {wc.model_b} | {wc.a_lower} | "
            f"{wc.b_lower} | {wc.ties} |"
        )
    lines.append("")

    # Section 8: Lower-volume hypothesis
    lines.append("## 8. Lower-Volume Hypothesis")
    lines.append("")
    lines.append("### Spearman Correlation (Volume vs log(MAE_A / MAE_B))")
    lines.append("")
    lines.append(
        "| Role | Pair (A vs B) | Rho Point | N Used | N Dropped | "
        "95% CI (L=20) | 95% CI (L=5) | 95% CI (L=60) | NaN Samples (L=20/5/60) | Verdict |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for lv in result.lower_volume_rows:
        ci20 = _fmt_ci3(lv.ci_by_l.get(20, (float("nan"), float("nan"))))
        ci5 = _fmt_ci3(lv.ci_by_l.get(5, (float("nan"), float("nan"))))
        ci60 = _fmt_ci3(lv.ci_by_l.get(60, (float("nan"), float("nan"))))
        nan_str = f"{lv.n_nan_by_l.get(20, 0)}/{lv.n_nan_by_l.get(5, 0)}/{lv.n_nan_by_l.get(60, 0)}"
        lines.append(
            f"| {lv.role} | {lv.model_a} vs {lv.model_b} | {_fmt_f3(lv.rho_point)} | "
            f"{lv.n_used} | {lv.n_dropped} | {ci20} | {ci5} | {ci60} | "
            f"{nan_str} | {lv.verdict} |"
        )
    lines.append("")
    lines.append("### Median r_s per Formal Tier (Primary Pair)")
    lines.append("")
    lines.append("| Tier | Pair (A vs B) | Median r_s | N Valid |")
    lines.append("|---|---|---|---|")
    for mlr in result.median_log_ratio_rows:
        lines.append(
            f"| {mlr.tier} | {mlr.model_a} vs {mlr.model_b} | "
            f"{_fmt_f3(mlr.median_r_s)} | {mlr.n_valid} |"
        )
    lines.append("")

    # Section 9: Implementation notes
    lines.append("## 9. Implementation Notes")
    lines.append("")
    lines.append(
        "- D-027 item 1: Fresh numpy default_rng(seed) per block length L in {20, 5, 60}; "
        "shared block weights across all models, pairs, tiers, metrics, and volume statistics."
    )
    lines.append(
        "- D-027 item 2: Formal pairs and tiers restricted to the 6 pairs x 3 tiers x 2 metrics; "
        "'all' tier appears in gate and headline tables only."
    )
    lines.append(
        "- D-027 item 3: Distinguishable only when the 95% interval excludes 0 on the "
        "same side at L = 5, 20, and 60."
    )
    lines.append(
        "- D-027 item 4: Interpretation rule compares L = 20 sign classes of macro-MAE "
        "and macro-MASE intervals."
    )
    lines.append(
        "- D-027 item 5: Seed-average identity verified for all multi-seed models "
        "across all 4 tiers (rtol = 1e-9)."
    )
    lines.append(
        "- D-027 item 6: Evaluation ticks, series sets, inclusion flags, and MASE scales "
        "verified identical across all runs."
    )
    lines.append(
        "- D-027 item 7: Lower-volume bootstrap intervals computed over finite samples "
        "with NaN sample counts reported."
    )
    lines.append(
        "- D-027 item 8: Run discovery and processed data SHA-256 hashes verified "
        "against pre-registered values."
    )
    lines.append("- Nothing was tuned and no model was re-run.")
    lines.append("")

    # Section 10: Exploratory
    lines.append("## 10. Exploratory")
    lines.append("")
    lines.append("None.")
    lines.append("")

    return "\n".join(lines)


def analyze_and_render(
    abs_err_by_model: Mapping[str, NDArray[np.float64]],
    series_info: SeriesInfo,
    tick_years: NDArray[np.integer[Any]],
    provenance: ProvenanceMetadata,
    gate_rows: Sequence[GateCheckRow],
    seed_identity_rows: Sequence[SeedIdentityRow],
    *,
    block_lengths: Sequence[int] = BLOCK_LENGTHS,
    years: Sequence[int] = DEFAULT_CALENDAR_YEARS,
    pairs: Sequence[tuple[str, str]] | None = None,
    lower_volume_primary: tuple[str, str] | None = LOWER_VOLUME_PRIMARY_PAIR,
    lower_volume_secondary: Sequence[tuple[str, str]] | None = LOWER_VOLUME_SECONDARY_PAIRS,
) -> tuple[ForecastAnalysisResult, str]:
    """Compute analysis results and render deterministic markdown report (D-026, D-027)."""
    res = compute_analysis_results(
        abs_err_by_model=abs_err_by_model,
        series_info=series_info,
        tick_years=tick_years,
        provenance=provenance,
        gate_rows=gate_rows,
        seed_identity_rows=seed_identity_rows,
        block_lengths=block_lengths,
        years=years,
        pairs=pairs,
        lower_volume_primary=lower_volume_primary,
        lower_volume_secondary=lower_volume_secondary,
    )
    return res, render_forecast_analysis_markdown(res)
