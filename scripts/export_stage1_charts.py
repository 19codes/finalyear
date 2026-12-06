"""Generate Stage-I presentation charts from verified repository artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from driftcl.config import load_config
from driftcl.drift.screening import run_natural_drift_screening

# Seed-42 logged evaluation run IDs from docs/results/baseline_benchmark.md
SEED42_RUN_IDS: dict[str, str] = {
    "static": "e4df0a1df82f4a0fb595567ba7354650",
    "full-retrain": "e395181a9ac74602b731776502d9a691",
    "naive-retrain": "b4b5f013fd4849138b6efd58695c5d5a",
    "lightgbm": "908f3275fb514a37a678c68b30213ff3",
}


def _load_seed42_forecasts(artifacts_dir: Path, model: str) -> pd.DataFrame:
    run_id = SEED42_RUN_IDS[model]
    path = artifacts_dir / run_id / "artifacts" / "forecasts.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing forecasts artifact for {model}: {path}")
    return pq.read_table(path).to_pandas()


def _plot_core_macro_mase(out_dir: Path) -> None:
    models = [
        "persistence",
        "seasonal-naive",
        "static (MLP)",
        "lightgbm",
        "naive-retrain (MLP)",
        "full-retrain (MLP)",
    ]
    means = [1.3785, 1.3589, 0.9466, 0.9256, 0.9249, 0.9171]
    stds = [0.0, 0.0, 0.0015, 0.0004, 0.0008, 0.0008]
    colors = ["#94a3b8", "#94a3b8", "#ef4444", "#f59e0b", "#3b82f6", "#1e3a8a"]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y_pos = np.arange(len(models))
    bars = ax.barh(y_pos, means, xerr=stds, color=colors, capsize=4, height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Core Tier Macro-MASE (lower is better)", fontsize=10)
    ax.set_title(
        "Stage-I Baseline Comparison: Core Tier (41 Series, 5-Seed Mean +/- Std)", fontsize=12
    )
    ax.axvline(1.0, color="#475569", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlim(0.0, 1.56)
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    for bar, val in zip(bars, means, strict=True):
        ax.text(
            val + 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_dir / "01_core_macro_mase.png", dpi=200)
    plt.close(fig)


def _plot_drift_over_time(out_dir: Path) -> None:
    years = [2013, 2014, 2015, 2016]
    diff_full = [-0.0073, -0.0265, -0.0247, -0.0593]
    diff_naive = [-0.0007, -0.0163, -0.0130, -0.0566]
    diff_lgbm = [-0.0060, -0.0179, -0.0130, -0.0471]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.axhline(
        0.0, color="#ef4444", linestyle="--", linewidth=1.4, label="Static MLP (0.0 baseline)"
    )
    ax.plot(
        years, diff_full, marker="o", linewidth=2.4, color="#1e3a8a", label="full-retrain vs static"
    )
    ax.plot(
        years,
        diff_naive,
        marker="s",
        linewidth=2.2,
        color="#3b82f6",
        label="naive-retrain vs static",
    )
    ax.plot(
        years, diff_lgbm, marker="^", linewidth=2.2, color="#f59e0b", label="lightgbm vs static"
    )

    ax.annotate(
        "~8x wider drift gap\nin 2016 (-0.0593)",
        xy=(2016, -0.0593),
        xytext=(2014.85, -0.056),
        arrowprops={"arrowstyle": "->", "color": "#1e3a8a", "lw": 1.2},
        fontsize=9.5,
        fontweight="bold",
        color="#1e3a8a",
    )

    ax.set_xticks(years)
    ax.set_xlabel("Calendar Year", fontsize=10)
    ax.set_ylabel("Core Macro-MASE Difference vs. Static (negative = better)", fontsize=10)
    ax.set_title("Empirical Proof of Concept Drift: Static Model Decay (2013-2016)", fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "02_drift_over_time_2013_2016.png", dpi=200)
    plt.close(fig)


def _plot_compute_tradeoff(out_dir: Path) -> None:
    labels = ["static", "naive-retrain", "full-retrain"]
    steps = [285, 1845, 50670]
    mase = [0.9466, 0.9249, 0.9171]
    colors = ["#ef4444", "#3b82f6", "#1e3a8a"]

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.scatter(steps, mase, s=160, c=colors, zorder=4)
    ax.plot(steps, mase, color="#94a3b8", linestyle="--", linewidth=1.2, zorder=2)

    offsets = [(12, 6), (12, -14), (-165, 10)]
    for lbl, x, y, (dx, dy) in zip(labels, steps, mase, offsets, strict=True):
        ax.annotate(
            f"{lbl}\n({x:,} steps, MASE {y:.4f})",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Total Optimizer Steps (log scale, 53 scheduled fits)", fontsize=10)
    ax.set_ylabel("Core Tier Macro-MASE (lower is better)", fontsize=10)
    ax.set_title(
        "Accuracy vs. Compute Trade-Off (Naive closes 74% of gap at 27.5x fewer steps)",
        fontsize=11.5,
    )
    ax.set_ylim(0.910, 0.955)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "03_accuracy_vs_compute_tradeoff.png", dpi=200)
    plt.close(fig)


def _plot_screening_summary(out_dir: Path, series_df: pd.DataFrame, meta_df: pd.DataFrame) -> None:
    cfg = load_config()
    res = run_natural_drift_screening(
        series_df,
        meta_df,
        window_start=cfg.data.window_start,
        window_end=cfg.data.window_end,
        min_history_days=cfg.evaluation.min_history_days,
        eval_start_tick=cfg.evaluation.eval_start_tick,
    )

    tiers = [tc.tier for tc in res.tier_counts]
    strong_vals = [tc.n_strong for tc in res.tier_counts]
    moderate_vals = [tc.n_qual - tc.n_strong for tc in res.tier_counts]
    recurrent_vals = [tc.recurrent_qualifying for tc in res.tier_counts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    x_idx = np.arange(len(tiers))
    ax1.bar(x_idx, strong_vals, label="Strong non-recurrent (N_strong=38)", color="#1e3a8a")
    ax1.bar(
        x_idx,
        moderate_vals,
        bottom=strong_vals,
        label="Moderate non-recurrent (15)",
        color="#3b82f6",
    )
    bottom_rec = [s + m for s, m in zip(strong_vals, moderate_vals, strict=True)]
    ax1.bar(
        x_idx,
        recurrent_vals,
        bottom=bottom_rec,
        label="Seasonal-recurrent excluded (10)",
        color="#f59e0b",
    )
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([t.capitalize() for t in tiers])
    ax1.set_ylabel("Detected Qualifying Events")
    ax1.set_title("M5-1 Natural-Drift Screening by Tier (N_qual = 53)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    qual_years = [
        int(ev.transition_date[:4]) for ev in res.events if ev.qualifying and not ev.recurrent
    ]
    year_labels = [2013, 2014, 2015, 2016]
    year_counts = [sum(1 for y in qual_years if y == yr) for yr in year_labels]
    ax2.bar([str(y) for y in year_labels], year_counts, color="#0f766e", width=0.55)
    for idx, cnt in enumerate(year_counts):
        ax2.text(idx, cnt + 0.6, str(cnt), ha="center", fontweight="bold")
    ax2.set_xlabel("Transition Year")
    ax2.set_ylabel("Non-Recurrent Qualifying Drift Events")
    ax2.set_title("Detected Structural Shifts by Year (2015-2016 Peak)")
    ax2.set_ylim(0, max(year_counts) + 5)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_dir / "04_natural_drift_screening_summary.png", dpi=200)
    plt.close(fig)


def _plot_sample_series(
    out_dir: Path,
    series_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    artifacts_dir: Path,
) -> None:
    cfg = load_config()
    res = run_natural_drift_screening(
        series_df,
        meta_df,
        window_start=cfg.data.window_start,
        window_end=cfg.data.window_end,
        min_history_days=cfg.evaluation.min_history_days,
        eval_start_tick=cfg.evaluation.eval_start_tick,
    )
    static_df = _load_seed42_forecasts(artifacts_dir, "static")
    full_df = _load_seed42_forecasts(artifacts_dir, "full-retrain")

    cases = [
        ("Category_001", "Whse_J", "Core Series: Category_001 | Whse_J"),
        ("Category_003", "Whse_S", "Extended Series: Category_003 | Whse_S"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)

    for ax, (cat, whse, title) in zip(axes, cases, strict=True):
        s_mask = (static_df["category"] == cat) & (static_df["warehouse"] == whse)
        f_mask = (full_df["category"] == cat) & (full_df["warehouse"] == whse)
        sdf = cast(pd.DataFrame, static_df[s_mask]).sort_values(by=["date"])
        fdf = cast(pd.DataFrame, full_df[f_mask]).sort_values(by=["date"])

        dates = pd.to_datetime(sdf["date"])
        # 10-business-day (~2-week) rolling mean for clean visual readability
        y_true_sm = sdf["y_true"].rolling(10, min_periods=1).mean()
        y_stat_sm = sdf["y_pred"].rolling(10, min_periods=1).mean()
        y_full_sm = fdf["y_pred"].rolling(10, min_periods=1).mean()

        ax.plot(dates, y_true_sm, color="#0f172a", linewidth=1.6, label="Actual (10d MA)")
        ax.plot(dates, y_stat_sm, color="#ef4444", linewidth=1.3, alpha=0.85, label="Static MLP")
        ax.plot(
            dates, y_full_sm, color="#1d4ed8", linewidth=1.3, alpha=0.9, label="Full-Retrain MLP"
        )

        ev_list = [
            ev
            for ev in res.events
            if ev.series_id == (cat, whse) and ev.qualifying and not ev.recurrent
        ]
        for idx, ev in enumerate(ev_list):
            lbl = "M5-1 Pelt drift break" if idx == 0 else None
            ax.axvline(
                pd.Timestamp(ev.transition_date),
                color="#d97706",
                linestyle="--",
                linewidth=1.6,
                label=lbl,
            )

        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Demand (10-day avg)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8.5)

    axes[-1].set_xlabel("Date (Evaluation Window: 2013-2016)")
    fig.tight_layout()
    fig.savefig(out_dir / "05_sample_series_forecasts_and_breaks.png", dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Stage-I presentation PNG charts.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("scratch/stage1_charts"),
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    proc_dir = Path(cfg.paths.processed_dir)
    series_df = pq.read_table(proc_dir / "series.parquet").to_pandas()
    meta_df = pq.read_table(proc_dir / "series_meta.parquet").to_pandas()
    artifacts_dir = Path("mlartifacts")

    _plot_core_macro_mase(out_dir)
    _plot_drift_over_time(out_dir)
    _plot_compute_tradeoff(out_dir)
    _plot_screening_summary(out_dir, series_df, meta_df)
    _plot_sample_series(out_dir, series_df, meta_df, artifacts_dir)
    print(f"Exported 5 Stage-I charts to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
