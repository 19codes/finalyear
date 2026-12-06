"""Read-only Stage-I Streamlit demo for stream replay, baseline forecasts, and M5-1 drift."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st

from driftcl.config import SimulatorConfig, load_config
from driftcl.drift.screening import NaturalDriftScreeningResult, run_natural_drift_screening
from driftcl.simulator import StreamSimulator

SEED42_RUN_IDS: dict[str, str] = {
    "persistence": "b08993c1c8ef4c649fe173556a692842",
    "seasonal-naive": "0e0dcd2011584c20b08d8d1fe3b2be1c",
    "static": "e4df0a1df82f4a0fb595567ba7354650",
    "full-retrain": "e395181a9ac74602b731776502d9a691",
    "naive-retrain": "b4b5f013fd4849138b6efd58695c5d5a",
    "lightgbm": "908f3275fb514a37a678c68b30213ff3",
}


@st.cache_data
def _load_core_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    proc_dir = Path(cfg.paths.processed_dir)
    series_df = pq.read_table(proc_dir / "series.parquet").to_pandas()
    meta_df = pq.read_table(proc_dir / "series_meta.parquet").to_pandas()
    return series_df, meta_df


@st.cache_data
def _load_screening() -> NaturalDriftScreeningResult:
    cfg = load_config()
    series_df, meta_df = _load_core_tables()
    return run_natural_drift_screening(
        series_df,
        meta_df,
        window_start=cfg.data.window_start,
        window_end=cfg.data.window_end,
        min_history_days=cfg.evaluation.min_history_days,
        eval_start_tick=cfg.evaluation.eval_start_tick,
    )


@st.cache_data
def _load_model_forecasts(model_name: str) -> pd.DataFrame:
    run_id = SEED42_RUN_IDS[model_name]
    path = Path("mlartifacts") / run_id / "artifacts" / "forecasts.parquet"
    return pq.read_table(path).to_pandas()


@st.cache_data
def _replay_series_stream(category: str, warehouse: str) -> pd.DataFrame:
    cfg = load_config()
    series_df, meta_df = _load_core_tables()
    sub_df = cast(
        pd.DataFrame,
        series_df[(series_df["category"] == category) & (series_df["warehouse"] == warehouse)],
    )
    sim = StreamSimulator(
        sub_df,
        meta_df,
        config=SimulatorConfig(cohort="all"),
        data_config=cfg.data,
    )
    rows: list[dict[str, object]] = []
    for event in sim:
        for rec in event.records:
            rows.append(
                {
                    "tick": event.tick,
                    "date": rec.date,
                    "demand": rec.demand,
                    "demand_net": rec.demand_net,
                    "is_return_day": rec.demand_net < 0,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(
        page_title="driftcl — Stage-I Demo",
        layout="wide",
    )
    st.title("Drift-Aware Continual Learning MLOps Framework (Stage-I Demo)")
    st.caption(
        "Read-only Stage-I Explorer: Data Pipeline (M1) • Causal Stream (M2) • "
        "6 Baselines & Bootstrap Analysis (M3/M8a/AN1) • Natural-Drift Screening (M5-1)"
    )

    series_df, meta_df = _load_core_tables()
    screening = _load_screening()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Scope & Stage-I Progress",
            "2. Stream Replay & Drift Breaks",
            "3. Forecast vs. Actual",
            "4. Benchmark & Drift Proof",
        ]
    )

    with tab1:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Category x Whse Series", "94", "41 Core / 22 Ext / 31 Sparse")
        c2.metric("Business-Day Axis", "1,305", "2012-01-02 to 2016-12-30")
        c3.metric("MLflow Eval Runs", "22", "6 Baselines (Seeds 42-46)")
        c4.metric(
            "M5-1 Natural Breaks", str(screening.n_qual_total), f"{screening.n_strong_total} Strong"
        )
        c5.metric("Unit/Integration Tests", "344", "Ruff & Pyright Clean")

        st.subheader("Stage-I Completed vs. Stage-II Planned Scope")
        roadmap = pd.DataFrame(
            [
                {
                    "Milestone": "M0-M1",
                    "Scope": "Data cleaning, return parsing, 94 series Parquet",
                    "Stage": "Stage I",
                    "Status": "Done",
                },
                {
                    "Milestone": "M2",
                    "Scope": "Causal forward-only StreamSimulator (logical time)",
                    "Stage": "Stage I",
                    "Status": "Done",
                },
                {
                    "Milestone": "M3 / M4",
                    "Scope": "Shared-backbone MLP (4,880 params) + masking + 5 baselines",
                    "Stage": "Stage I",
                    "Status": "Done",
                },
                {
                    "Milestone": "M8a / AN1",
                    "Scope": "Global LightGBM baseline + 10k-resample paired block bootstrap",
                    "Stage": "Stage I",
                    "Status": "Done",
                },
                {
                    "Milestone": "M5-0 / M5-1",
                    "Scope": "Holiday window D-028 (w=0) + Pelt natural-drift screening (D-030)",
                    "Stage": "Stage I",
                    "Status": "Done",
                },
                {
                    "Milestone": "M5-2",
                    "Scope": "Frozen seasonal-holiday reference + ADWIN / Page-Hinkley detector",
                    "Stage": "Stage II",
                    "Status": "Next",
                },
                {
                    "Milestone": "M6-M9",
                    "Scope": "Online EWC (torch.func Fisher) + Scoped Replay + Lock/Gate",
                    "Stage": "Stage II",
                    "Status": "Planned",
                },
                {
                    "Milestone": "M10-M14",
                    "Scope": "Full multi-seed CL benchmark, FastAPI hot-swap, live UI, paper",
                    "Stage": "Stage II",
                    "Status": "Planned",
                },
            ]
        )
        st.dataframe(roadmap, use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("Chronological StreamSimulator Replay & M5-1 Detected Structural Breaks")
        tier_choice = st.selectbox("Tier", ["core", "extended", "sparse"], index=0)
        tier_meta = cast(pd.DataFrame, meta_df[meta_df["tier"] == tier_choice]).sort_values(
            ["category", "warehouse"]
        )
        series_options = [
            f"{c} | {w}" for c, w in zip(tier_meta["category"], tier_meta["warehouse"], strict=True)
        ]
        chosen = st.selectbox("Series (Category | Warehouse)", series_options)
        cat_sel, whse_sel = [p.strip() for p in chosen.split("|")]

        stream_df = _replay_series_stream(cat_sel, whse_sel)
        tick_vals = stream_df["tick"].to_numpy(dtype=np.int64)
        max_tick = int(np.max(tick_vals))
        min_tick = int(np.min(tick_vals))
        replay_tick = st.slider(
            "Logical Clock Cursor (Business-Day Tick)",
            min_value=min_tick,
            max_value=max_tick,
            value=max_tick,
        )
        visible = cast(pd.DataFrame, stream_df[stream_df["tick"] <= replay_tick])

        fig_stream = go.Figure()
        fig_stream.add_trace(
            go.Scatter(
                x=visible["date"],
                y=visible["demand"],
                mode="lines",
                name="Daily Demand",
                line={"color": "#1e3a8a", "width": 1.4},
            )
        )
        ret_pts = cast(pd.DataFrame, visible[visible["is_return_day"]])
        if not ret_pts.empty:
            fig_stream.add_trace(
                go.Scatter(
                    x=ret_pts["date"],
                    y=ret_pts["demand"],
                    mode="markers",
                    name="Return Day (demand_net < 0)",
                    marker={"color": "#dc2626", "size": 7, "symbol": "x"},
                )
            )

        ev_hits = [
            ev
            for ev in screening.events
            if ev.series_id == (cat_sel, whse_sel) and ev.transition_tick <= replay_tick
        ]
        for ev in ev_hits:
            color = "#d97706" if (ev.qualifying and not ev.recurrent) else "#94a3b8"
            dash = "dash" if ev.qualifying else "dot"
            ts = pd.Timestamp(ev.transition_date)
            if isinstance(ts, pd.Timestamp):
                fig_stream.add_vline(
                    x=ts.timestamp() * 1000,
                    line_dash=dash,
                    line_color=color,
                )

        fig_stream.update_layout(
            height=420,
            xaxis_title="Business Date",
            yaxis_title="Demand (max(net, 0))",
            margin={"l": 20, "r": 20, "t": 30, "b": 20},
        )
        st.plotly_chart(fig_stream, use_container_width=True)

        if ev_hits:
            st.markdown("**Detected Pelt Change Points up to Cursor:**")
            ev_table = pd.DataFrame(
                [
                    {
                        "Block": ev.block_index,
                        "Tick": ev.transition_tick,
                        "Date": ev.transition_date,
                        "Direction": ev.direction,
                        "Delta (log-block)": round(ev.delta, 4),
                        "Sigma_hat": round(ev.sigma_hat, 4),
                        "Qualifying": ev.qualifying,
                        "Strong": ev.strong,
                        "Recurrent": ev.recurrent,
                    }
                    for ev in ev_hits
                ]
            )
            st.dataframe(ev_table, use_container_width=True, hide_index=True)
        else:
            st.info("No Pelt change points detected for this series up to the selected tick.")

    with tab3:
        st.subheader("Evaluation Window Forecasts vs. Actual (2013-2016, Seed 42)")
        all_labels = [
            f"{c} | {w}"
            for c, w in zip(
                meta_df.sort_values(["tier", "category", "warehouse"])["category"],
                meta_df.sort_values(["tier", "category", "warehouse"])["warehouse"],
                strict=True,
            )
        ]
        chosen_f = st.selectbox("Series for Forecast Inspection", all_labels, key="fc_series")
        fc_cat, fc_whse = [p.strip() for p in chosen_f.split("|")]
        selected_models = st.multiselect(
            "Baselines to Overlay",
            list(SEED42_RUN_IDS.keys()),
            default=["static", "full-retrain", "naive-retrain", "lightgbm"],
        )
        smooth_days = st.slider("Rolling Smoothing Window (business days, 1 = raw)", 1, 20, 5)

        fig_fc = go.Figure()
        metric_rows: list[dict[str, object]] = []
        actual_plotted = False

        for m_name in selected_models:
            mdf = _load_model_forecasts(m_name)
            sub = cast(
                pd.DataFrame,
                mdf[(mdf["category"] == fc_cat) & (mdf["warehouse"] == fc_whse)],
            ).sort_values("date")
            if not actual_plotted:
                y_act = sub["y_true"].rolling(smooth_days, min_periods=1).mean()
                fig_fc.add_trace(
                    go.Scatter(
                        x=sub["date"],
                        y=y_act,
                        mode="lines",
                        name="Actual",
                        line={"color": "#0f172a", "width": 2.0},
                    )
                )
                actual_plotted = True
            y_p = sub["y_pred"].rolling(smooth_days, min_periods=1).mean()
            fig_fc.add_trace(
                go.Scatter(
                    x=sub["date"],
                    y=y_p,
                    mode="lines",
                    name=m_name,
                    line={"width": 1.5},
                )
            )
            scored_sub = sub[sub["scored"]]
            mae_val = float(np.mean(np.abs(scored_sub["y_true"] - scored_sub["y_pred"])))
            wape_denom = float(np.sum(np.abs(scored_sub["y_true"])))
            wape_val = (
                float(np.sum(np.abs(scored_sub["y_true"] - scored_sub["y_pred"]))) / wape_denom
                if wape_denom > 0
                else float("nan")
            )
            metric_rows.append(
                {
                    "Model": m_name,
                    "Series MAE": round(mae_val, 2),
                    "Series WAPE (%)": round(wape_val * 100.0, 2)
                    if np.isfinite(wape_val)
                    else None,
                    "Scored Ticks": len(scored_sub),
                }
            )

        fig_fc.update_layout(
            height=430,
            xaxis_title="Evaluation Date",
            yaxis_title=f"Demand ({smooth_days}d rolling avg)",
            margin={"l": 20, "r": 20, "t": 30, "b": 20},
        )
        st.plotly_chart(fig_fc, use_container_width=True)
        if metric_rows:
            st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Headline Stage-I Findings (22 Verified Runs + 10k Bootstrap)")
        col_a, col_b = st.columns(2)

        with col_a:
            core_df = pd.DataFrame(
                {
                    "Model": [
                        "persistence",
                        "seasonal-naive",
                        "static",
                        "lightgbm",
                        "naive-retrain",
                        "full-retrain",
                    ],
                    "Core Macro-MASE": [1.3785, 1.3589, 0.9466, 0.9256, 0.9249, 0.9171],
                }
            )
            fig_bar = px.bar(
                core_df,
                x="Core Macro-MASE",
                y="Model",
                orientation="h",
                title="Core Tier (41 Series) Macro-MASE",
                text="Core Macro-MASE",
            )
            fig_bar.update_layout(height=360, yaxis={"categoryorder": "total descending"})
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_b:
            drift_yr_df = pd.DataFrame(
                {
                    "Year": [2013, 2014, 2015, 2016] * 3,
                    "Diff vs Static (MASE)": [
                        -0.0073,
                        -0.0265,
                        -0.0247,
                        -0.0593,
                        -0.0007,
                        -0.0163,
                        -0.0130,
                        -0.0566,
                        -0.0060,
                        -0.0179,
                        -0.0130,
                        -0.0471,
                    ],
                    "Model": (["full-retrain"] * 4 + ["naive-retrain"] * 4 + ["lightgbm"] * 4),
                }
            )
            fig_yr = px.line(
                drift_yr_df,
                x="Year",
                y="Diff vs Static (MASE)",
                color="Model",
                markers=True,
                title="Core Drift Proof: Gap vs. Static (2013-2016)",
            )
            fig_yr.add_hline(y=0.0, line_dash="dash", line_color="#ef4444")
            fig_yr.update_layout(height=360, xaxis={"dtick": 1})
            st.plotly_chart(fig_yr, use_container_width=True)

        st.markdown(
            "**Compute & Screening Takeaways:** "
            "`naive-retrain` closes ~74% of the `static`-to-`full-retrain` MASE gap using "
            "**27.5x fewer optimizer steps** (`1,845` vs. `50,670`), motivating Stage-II "
            "Online EWC + Replay. "
            f"M5-1 natural-drift screening found **{screening.n_qual_total} qualifying** "
            f"(**{screening.n_strong_total} strong**) non-recurrent structural shifts, confirming "
            f"`{screening.d020_outcome}`."
        )


if __name__ == "__main__":
    main()
