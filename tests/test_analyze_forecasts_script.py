"""Integration tests for scripts/analyze_forecasts.py using isolated SQLite MLflow stores."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient
from scripts.analyze_forecasts import (
    _check_series_info_equal,
    _extract_tick_years,
    _parse_args,
    main,
    run_analysis,
)

from driftcl.analysis.gate import GateError
from driftcl.analysis.panel import SeriesInfo
from driftcl.analysis.report import (
    BLOCK_LENGTHS,
    DEFAULT_EXPECTED_RUNS,
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    EXPECTED_META_SHA256,
    EXPECTED_SERIES_SHA256,
    PRIMARY_BLOCK_LENGTH,
    render_forecast_analysis_markdown,
)
from driftcl.baselines import (
    FullRetrainBaselineForecaster,
    GlobalLightGBMBaselineForecaster,
    NaiveRetrainBaselineForecaster,
    PersistenceForecaster,
    SeasonalNaiveForecaster,
    StaticBaselineForecaster,
)
from driftcl.config import (
    BaselinesConfig,
    DataConfig,
    EvaluationConfig,
    LightGBMConfig,
    ModelConfig,
    ProjectConfig,
)
from driftcl.evaluation.harness import evaluate_forecaster
from driftcl.evaluation.mlflow_logger import log_evaluation_report
from driftcl.simulator import StreamSimulator


@dataclass
class _SyntheticStore:
    config_path: Path
    tracking_uri: str
    art_dir: Path
    proj_cfg: ProjectConfig
    series_df: pd.DataFrame
    meta_df: pd.DataFrame
    data_cfg: DataConfig
    eval_cfg: EvaluationConfig
    model_cfg: ModelConfig
    baselines_cfg: BaselinesConfig
    lgbm_cfg: LightGBMConfig
    series_sha: str
    meta_sha: str
    eval_ticks: tuple[int, ...]
    years: tuple[int, ...]
    expected_runs: dict[str, tuple[int, ...] | None]
    run_ids: dict[tuple[str, int], list[str]]


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _artifact_file_path(tracking_uri: str, run_id: str, rel_path: str) -> Path:
    client = MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(run_id)
    parsed = urlparse(run.info.artifact_uri)
    art_dir = Path(url2pathname(str(parsed.path)))
    return art_dir / rel_path


def _log_extra_model_run(
    store: _SyntheticStore,
    model_name: str,
    seed: int,
    *,
    phase: str = "evaluation",
) -> str:
    if model_name == "persistence":
        fc: Any = PersistenceForecaster()
    elif model_name == "seasonal-naive":
        fc = SeasonalNaiveForecaster(seasonal_period=store.eval_cfg.mase_seasonal_period)
    elif model_name == "static":
        fc = StaticBaselineForecaster(store.model_cfg, store.eval_cfg, seed=seed)
    elif model_name == "full-retrain":
        fc = FullRetrainBaselineForecaster(
            store.model_cfg, store.eval_cfg, store.baselines_cfg, seed=seed
        )
    elif model_name == "naive-retrain":
        fc = NaiveRetrainBaselineForecaster(
            store.model_cfg, store.eval_cfg, store.baselines_cfg, seed=seed
        )
    elif model_name == "lightgbm":
        fc = GlobalLightGBMBaselineForecaster(
            store.model_cfg, store.eval_cfg, store.baselines_cfg, store.lgbm_cfg, seed=seed
        )
    else:
        raise ValueError(f"Unknown model {model_name}")

    sim = StreamSimulator(
        series_df=store.series_df,
        series_meta_df=store.meta_df,
        data_config=store.data_cfg,
    )
    rep = evaluate_forecaster(
        sim,
        fc,
        series_meta_df=store.meta_df,
        eval_config=store.eval_cfg,
        model_name=model_name,
    )
    return log_evaluation_report(
        rep,
        fc,
        store.proj_cfg,
        phase=cast(Any, phase),
        tracking_uri=store.tracking_uri,
        artifact_dir=store.art_dir,
        git_sha="synthetic_sha",
        git_clean=True,
    )


def _build_synthetic_store(
    base_dir: Path,
    *,
    models_to_log: dict[str, tuple[int, ...] | None],
    num_days: int = 20,
    eval_start_tick: int = 12,
    min_history_days: int = 10,
) -> _SyntheticStore:
    """Create a fresh synthetic processed parquet dataset, config, and MLflow runs."""
    base_dir.mkdir(parents=True, exist_ok=True)
    b_days = pd.date_range("2012-12-10", periods=num_days, freq="B")

    data_cfg = DataConfig(
        window_start=cast(pd.Timestamp, b_days[0]).strftime("%Y-%m-%d"),
        window_end=cast(pd.Timestamp, b_days[-1]).strftime("%Y-%m-%d"),
    )
    eval_cfg = EvaluationConfig(
        eval_start_tick=eval_start_tick,
        min_history_days=min_history_days,
        mase_warmup_days=min_history_days,
        mase_seasonal_period=2,
    )
    model_cfg = ModelConfig(
        lag_window=3,
        series_embed_dim=4,
        hidden_dims=(4,),
        dropout=0.0,
        epochs=1,
        batch_size=64,
    )
    baselines_cfg = BaselinesConfig(retrain_every_days=20)
    lgbm_cfg = LightGBMConfig(
        num_leaves=2,
        learning_rate=0.1,
        n_estimators=2,
        min_child_samples=2,
    )

    series_specs = [
        ("Cat_1", "Whse_A", "core", 10, 1.0),
        ("Cat_2", "Whse_A", "core", 25, 2.0),
        ("Cat_3", "Whse_A", "core", 45, 3.0),
        ("Cat_4", "Whse_B", "extended", 12, 1.5),
        ("Cat_5", "Whse_B", "extended", 30, 2.5),
        ("Cat_6", "Whse_B", "extended", 55, 3.5),
        ("Cat_7", "Whse_C", "sparse", 8, 1.2),
        ("Cat_8", "Whse_C", "sparse", 20, 2.2),
        ("Cat_9", "Whse_C", "sparse", 60, 4.0),
    ]

    series_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    for s_idx, (cat, whse, tier, base_val, step) in enumerate(series_specs):
        meta_rows.append(
            {
                "category": cat,
                "warehouse": whse,
                "tier": tier,
                "first_date": b_days[0].strftime("%Y-%m-%d"),
                "last_date": b_days[-1].strftime("%Y-%m-%d"),
            }
        )
        for t in range(num_days):
            dem = int(base_val + ((t * 7 + s_idx * 5) % 19) + step)
            series_rows.append(
                {
                    "category": cat,
                    "warehouse": whse,
                    "date": b_days[t],
                    "demand": dem,
                    "demand_net": dem,
                }
            )

    series_df = pd.DataFrame(series_rows)
    meta_df = pd.DataFrame(meta_rows)

    proc_dir = base_dir / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    series_path = proc_dir / "series.parquet"
    meta_path = proc_dir / "series_meta.parquet"
    series_df.to_parquet(series_path, index=False)
    meta_df.to_parquet(meta_path, index=False)

    tracking_uri = f"sqlite:///{base_dir / 'mlflow.db'}"
    art_dir = base_dir / "mlartifacts"

    cfg_dict = {
        "paths": {
            "raw_dir": str(base_dir / "raw"),
            "processed_dir": str(proc_dir),
            "mlflow_uri": tracking_uri,
        },
        "data": data_cfg.model_dump(mode="json"),
        "simulator": {"cohort": "all", "start_date": None, "end_date": None},
        "evaluation": eval_cfg.model_dump(mode="json"),
        "model": model_cfg.model_dump(mode="json"),
        "baselines": baselines_cfg.model_dump(mode="json"),
        "selection": {
            "train_end_tick": eval_start_tick - 2,
            "val_start_tick": eval_start_tick - 1,
            "val_end_tick": eval_start_tick - 1,
        },
    }
    config_path = base_dir / "project.yaml"
    config_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")
    proj_cfg = ProjectConfig.model_validate(cfg_dict)

    years = tuple(sorted({int(pd.Timestamp(d).year) for d in b_days[eval_start_tick:]}))
    store = _SyntheticStore(
        config_path=config_path,
        tracking_uri=tracking_uri,
        art_dir=art_dir,
        proj_cfg=proj_cfg,
        series_df=series_df,
        meta_df=meta_df,
        data_cfg=data_cfg,
        eval_cfg=eval_cfg,
        model_cfg=model_cfg,
        baselines_cfg=baselines_cfg,
        lgbm_cfg=lgbm_cfg,
        series_sha=_sha256_upper(series_path),
        meta_sha=_sha256_upper(meta_path),
        eval_ticks=tuple(range(eval_start_tick, num_days)),
        years=years,
        expected_runs=models_to_log,
        run_ids={},
    )

    for model_name, seeds_spec in models_to_log.items():
        seeds = (42,) if seeds_spec is None else seeds_spec
        for seed in seeds:
            rid = _log_extra_model_run(store, model_name, seed)
            store.run_ids.setdefault((model_name, seed), []).append(rid)

    return store


@pytest.fixture(scope="module")
def full_synthetic_store(tmp_path_factory: pytest.TempPathFactory) -> _SyntheticStore:
    root = tmp_path_factory.mktemp("synth_full_store")
    return _build_synthetic_store(
        root,
        models_to_log={
            "persistence": None,
            "seasonal-naive": None,
            "static": (42, 43),
            "full-retrain": (42, 43),
            "naive-retrain": (42, 43),
            "lightgbm": (42, 43),
        },
        num_days=75,
        eval_start_tick=15,
        min_history_days=10,
    )


def test_gate_tamper_and_tolerance_on_single_run_model(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test A1: gate tamper on single-run model (persistence) at 1e-6 fails; 5e-10 passes."""
    spec: dict[str, tuple[int, ...] | None] = {"persistence": None}

    # 1. Tolerance boundary (5e-10 relative) passes --gate-only
    store_ok = _build_synthetic_store(tmp_path / "a1_ok", models_to_log=spec)
    client_ok = MlflowClient(tracking_uri=store_ok.tracking_uri)
    rid_ok = store_ok.run_ids[("persistence", 42)][0]
    orig_ok = client_ok.get_run(rid_ok).data.metrics["unmasked_core_macro_mase"]
    client_ok.log_metric(rid_ok, "unmasked_core_macro_mase", orig_ok * (1.0 + 5e-10))

    out_ok = tmp_path / "a1_ok.md"
    code_ok = main(
        [
            "--config",
            str(store_ok.config_path),
            "--tracking-uri",
            store_ok.tracking_uri,
            "--output",
            str(out_ok),
            "--gate-only",
        ],
        expected_runs=spec,
        expected_series_sha256=store_ok.series_sha,
        expected_meta_sha256=store_ok.meta_sha,
        expected_eval_ticks=store_ok.eval_ticks,
        years=store_ok.years,
    )
    assert code_ok == 0
    assert not out_ok.exists()
    capsys.readouterr()

    # 2. Tamper (1e-6 relative) fails with exit 2 and specific stderr message
    store_fail = _build_synthetic_store(tmp_path / "a1_fail", models_to_log=spec)
    client_fail = MlflowClient(tracking_uri=store_fail.tracking_uri)
    rid_fail = store_fail.run_ids[("persistence", 42)][0]
    orig_fail = client_fail.get_run(rid_fail).data.metrics["unmasked_core_macro_mase"]
    client_fail.log_metric(rid_fail, "unmasked_core_macro_mase", orig_fail * (1.0 + 1e-6))

    out_fail = tmp_path / "a1_fail.md"
    code_fail = main(
        [
            "--config",
            str(store_fail.config_path),
            "--tracking-uri",
            store_fail.tracking_uri,
            "--output",
            str(out_fail),
            "--n-resamples",
            "50",
        ],
        expected_runs=spec,
        expected_series_sha256=store_fail.series_sha,
        expected_meta_sha256=store_fail.meta_sha,
        expected_eval_ticks=store_fail.eval_ticks,
        years=store_fail.years,
    )
    assert code_fail == 2
    assert not out_fail.exists()
    err = capsys.readouterr().err
    assert "macro_mase" in err
    assert "mismatch" in err


def test_wrong_model_set(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test A3: extra model in expected_runs and extra model in store both fail."""
    store = _build_synthetic_store(
        tmp_path / "a3",
        models_to_log={"persistence": None, "static": (42,)},
    )

    # 1. Expected has an extra model not in store
    out1 = tmp_path / "out_a3_1.md"
    code1 = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out1),
            "--n-resamples",
            "50",
        ],
        expected_runs={"persistence": None, "static": (42,), "lightgbm": (42,)},
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code1 == 2
    assert not out1.exists()
    assert "Model set mismatch" in capsys.readouterr().err

    # 2. Store has a model that expected lacks
    out2 = tmp_path / "out_a3_2.md"
    code2 = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out2),
            "--n-resamples",
            "50",
        ],
        expected_runs={"persistence": None},
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code2 == 2
    assert not out2.exists()
    assert "Model set mismatch" in capsys.readouterr().err


def test_missing_seed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test A4: expected static seeds (42, 43, 44) when store has (42, 43) fails."""
    store = _build_synthetic_store(
        tmp_path / "a4",
        models_to_log={"persistence": None, "static": (42, 43)},
    )
    out = tmp_path / "out_a4.md"
    code = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out),
            "--n-resamples",
            "50",
        ],
        expected_runs={"persistence": None, "static": (42, 43, 44)},
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code == 2
    assert not out.exists()
    assert "seed mismatch" in capsys.readouterr().err


def test_duplicate_seed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test A5: two FINISHED static runs with seed 42 vs expected (42,) fails."""
    store = _build_synthetic_store(
        tmp_path / "a5",
        models_to_log={"persistence": None, "static": (42,)},
    )
    _log_extra_model_run(store, "static", 42)

    out = tmp_path / "out_a5.md"
    code = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out),
            "--n-resamples",
            "50",
        ],
        expected_runs={"persistence": None, "static": (42,)},
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code == 2
    assert not out.exists()
    assert "duplicate seeds" in capsys.readouterr().err


def test_single_run_model_wrong_count(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test A6: two persistence runs when 1 expected fails with 'expected exactly 1 run'."""
    store = _build_synthetic_store(
        tmp_path / "a6",
        models_to_log={"persistence": None},
    )
    _log_extra_model_run(store, "persistence", 43)

    out = tmp_path / "out_a6.md"
    code = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out),
            "--n-resamples",
            "50",
        ],
        expected_runs={"persistence": None},
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code == 2
    assert not out.exists()
    assert "expected exactly 1 run" in capsys.readouterr().err


def test_data_hash_verification_and_case_insensitivity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test A7: series/meta SHA-256 mismatches fail; lowercase valid hashes pass."""
    spec: dict[str, tuple[int, ...] | None] = {"persistence": None}
    store = _build_synthetic_store(tmp_path / "a7", models_to_log=spec)

    # 1. series.parquet hash mismatch
    out1 = tmp_path / "out_a7_1.md"
    code1 = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out1),
            "--n-resamples",
            "50",
        ],
        expected_runs=spec,
        expected_series_sha256="0" * 64,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code1 == 2
    assert not out1.exists()
    assert "series.parquet SHA-256 mismatch" in capsys.readouterr().err

    # 2. series_meta.parquet hash mismatch
    out2 = tmp_path / "out_a7_2.md"
    code2 = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out2),
            "--n-resamples",
            "50",
        ],
        expected_runs=spec,
        expected_series_sha256=store.series_sha,
        expected_meta_sha256="F" * 64,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code2 == 2
    assert not out2.exists()
    assert "series_meta.parquet SHA-256 mismatch" in capsys.readouterr().err

    # 3. Lowercase hashes pass
    out3 = tmp_path / "out_a7_3.md"
    code3 = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out3),
            "--gate-only",
        ],
        expected_runs=spec,
        expected_series_sha256=store.series_sha.lower(),
        expected_meta_sha256=store.meta_sha.lower(),
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code3 == 0
    assert not out3.exists()


def test_unfinished_and_other_phase_runs_ignored(tmp_path: Path) -> None:
    """Test A8: FAILED, RUNNING, and non-evaluation phase runs are ignored by discovery."""
    spec: dict[str, tuple[int, ...] | None] = {"persistence": None, "static": (42,)}
    store = _build_synthetic_store(tmp_path / "a8", models_to_log=spec)
    client = MlflowClient(tracking_uri=store.tracking_uri)
    exp = client.get_experiment_by_name("driftcl-evaluation")
    assert exp is not None

    # Add FAILED evaluation run
    r_fail = client.create_run(exp.experiment_id, tags={"phase": "evaluation", "model": "static"})
    client.log_param(r_fail.info.run_id, "seed", "42")
    client.set_terminated(r_fail.info.run_id, status="FAILED")

    # Add RUNNING evaluation run
    r_run = client.create_run(exp.experiment_id, tags={"phase": "evaluation", "model": "static"})
    client.log_param(r_run.info.run_id, "seed", "42")

    # Add FINISHED selection-phase run in same experiment
    _log_extra_model_run(store, "static", 42, phase="selection")

    out = tmp_path / "out_a8.md"
    code = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out),
            "--gate-only",
        ],
        expected_runs=spec,
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code == 0
    assert not out.exists()


def test_evaluation_ticks_mismatch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test A9: missing last tick and extra tick both trigger 'Evaluation ticks mismatch'."""
    spec: dict[str, tuple[int, ...] | None] = {"persistence": None}
    store = _build_synthetic_store(tmp_path / "a9", models_to_log=spec)

    # 1. Missing last tick
    out1 = tmp_path / "out_a9_1.md"
    code1 = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out1),
            "--n-resamples",
            "50",
        ],
        expected_runs=spec,
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks[:-1],
        years=store.years,
    )
    assert code1 == 2
    assert not out1.exists()
    assert "Evaluation ticks mismatch" in capsys.readouterr().err

    # 2. Extra tick
    out2 = tmp_path / "out_a9_2.md"
    extra_ticks = (*store.eval_ticks, store.eval_ticks[-1] + 1)
    code2 = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out2),
            "--n-resamples",
            "50",
        ],
        expected_runs=spec,
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=extra_ticks,
        years=store.years,
    )
    assert code2 == 2
    assert not out2.exists()
    assert "Evaluation ticks mismatch" in capsys.readouterr().err


def test_series_set_mismatch_across_runs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test A10: removing one series from one run's forecasts.parquet raises Series set mismatch."""
    spec: dict[str, tuple[int, ...] | None] = {"persistence": None, "static": (42,)}
    store = _build_synthetic_store(tmp_path / "a10", models_to_log=spec)

    # Overwrite static run's artifact removing all rows of Cat_1
    static_rid = store.run_ids[("static", 42)][0]
    art_path = _artifact_file_path(store.tracking_uri, static_rid, "forecasts.parquet")
    df = pd.read_parquet(art_path)
    df_filtered = df[df["category"] != "Cat_1"].copy()
    df_filtered.to_parquet(art_path, index=False)

    out = tmp_path / "out_a10.md"
    code = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out),
            "--n-resamples",
            "50",
        ],
        expected_runs=spec,
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code == 2
    assert not out.exists()
    assert "Series set mismatch" in capsys.readouterr().err


def test_tick_calendar_year_mismatch_across_runs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test A11: altering one tick's date year in one run fails with Tick calendar year mismatch."""
    spec: dict[str, tuple[int, ...] | None] = {"persistence": None, "static": (42,)}
    store = _build_synthetic_store(tmp_path / "a11", models_to_log=spec)

    # Overwrite static run's artifact shifting the last tick's date by +2 years
    static_rid = store.run_ids[("static", 42)][0]
    art_path = _artifact_file_path(store.tracking_uri, static_rid, "forecasts.parquet")
    df = pd.read_parquet(art_path)
    last_tick = int(df["tick"].to_numpy().max())
    mask = df["tick"] == last_tick
    df.loc[mask, "date"] = pd.to_datetime(df.loc[mask, "date"]) + pd.DateOffset(years=2)
    df.to_parquet(art_path, index=False)

    out = tmp_path / "out_a11.md"
    code = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out),
            "--n-resamples",
            "50",
        ],
        expected_runs=spec,
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code == 2
    assert not out.exists()
    assert "Tick calendar year mismatch" in capsys.readouterr().err


def test_seed_identity_failure_hard_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test A12: isolated seed-identity failure exits 2 with Seed identity failed."""
    spec: dict[str, tuple[int, ...] | None] = {"persistence": None, "static": (42, 43)}
    store = _build_synthetic_store(tmp_path / "a12", models_to_log=spec)

    client = MlflowClient(tracking_uri=store.tracking_uri)
    rid = store.run_ids[("static", 42)][0]
    orig = client.get_run(rid).data.metrics["unmasked_core_macro_mase"]
    client.log_metric(rid, "unmasked_core_macro_mase", orig * (1.0 + 1e-5))

    monkeypatch.setattr("scripts.analyze_forecasts.compare_to_logged", lambda *a, **kw: None)
    out = tmp_path / "out_a12.md"
    code = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out),
            "--n-resamples",
            "50",
        ],
        expected_runs=spec,
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code == 2
    assert not out.exists()
    assert "Seed identity failed" in capsys.readouterr().err


def test_missing_tier_in_logged_summaries_hard_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test S (script): missing tier in logged_summaries exits 2 naming run, model, tier."""
    spec: dict[str, tuple[int, ...] | None] = {"persistence": None, "static": (42, 43)}
    store = _build_synthetic_store(tmp_path / "s_int", models_to_log=spec)
    target_rid = store.run_ids[("static", 42)][0]

    from driftcl.analysis.gate import logged_tier_summary as real_logged_tier_summary

    call_idx = {"n": 0}

    def _drop_sparse_on_second_run(metrics: dict[str, float]) -> Any:
        out = real_logged_tier_summary(metrics)
        # Drop "sparse" on static seed 42 run (discovered 2nd after persistence)
        if call_idx["n"] == 1:
            out.pop("sparse", None)
        call_idx["n"] += 1
        return out

    monkeypatch.setattr("scripts.analyze_forecasts.compare_to_logged", lambda *a, **kw: None)
    monkeypatch.setattr("scripts.analyze_forecasts.logged_tier_summary", _drop_sparse_on_second_run)

    out = tmp_path / "out_s.md"
    code = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out),
            "--n-resamples",
            "50",
        ],
        expected_runs=spec,
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert target_rid in err
    assert "static" in err
    assert "sparse" in err


def test_check_series_info_equal_variants() -> None:
    """Test A13: _check_series_info_equal accepts NaN-equal copy and rejects each field diff."""
    base = SeriesInfo(
        series_ids=(("C1", "W1"), ("C2", "W2")),
        tiers=("core", "extended"),
        scale=np.array([1.5, np.nan]),
        mae_included=np.array([True, True]),
        mase_included=np.array([True, False]),
        volume=np.array([10.0, 20.0]),
    )
    copy_same = SeriesInfo(
        series_ids=(("C1", "W1"), ("C2", "W2")),
        tiers=("core", "extended"),
        scale=np.array([1.5, np.nan]),
        mae_included=np.array([True, True]),
        mase_included=np.array([True, False]),
        volume=np.array([10.0, 20.0]),
    )
    _check_series_info_equal(base, copy_same, "r_same")

    with pytest.raises(GateError, match="Series IDs mismatch"):
        _check_series_info_equal(
            base,
            SeriesInfo(
                series_ids=(("C1", "W1"), ("C3", "W2")),
                tiers=base.tiers,
                scale=base.scale,
                mae_included=base.mae_included,
                mase_included=base.mase_included,
                volume=base.volume,
            ),
            "r1",
        )

    with pytest.raises(GateError, match="Series tiers mismatch"):
        _check_series_info_equal(
            base,
            SeriesInfo(
                series_ids=base.series_ids,
                tiers=("core", "sparse"),
                scale=base.scale,
                mae_included=base.mae_included,
                mase_included=base.mase_included,
                volume=base.volume,
            ),
            "r2",
        )

    with pytest.raises(GateError, match="mae_included flags mismatch"):
        _check_series_info_equal(
            base,
            SeriesInfo(
                series_ids=base.series_ids,
                tiers=base.tiers,
                scale=base.scale,
                mae_included=np.array([True, False]),
                mase_included=base.mase_included,
                volume=base.volume,
            ),
            "r3",
        )

    with pytest.raises(GateError, match="mase_included flags mismatch"):
        _check_series_info_equal(
            base,
            SeriesInfo(
                series_ids=base.series_ids,
                tiers=base.tiers,
                scale=base.scale,
                mae_included=base.mae_included,
                mase_included=np.array([True, True]),
                volume=base.volume,
            ),
            "r4",
        )

    with pytest.raises(GateError, match="MASE scale mismatch"):
        _check_series_info_equal(
            base,
            SeriesInfo(
                series_ids=base.series_ids,
                tiers=base.tiers,
                scale=np.array([2.5, np.nan]),
                mae_included=base.mae_included,
                mase_included=base.mase_included,
                volume=base.volume,
            ),
            "r5",
        )


def test_extract_tick_years_validation() -> None:
    """Test A14: _extract_tick_years passes consistent dates and raises on conflicting year."""
    good_df = pd.DataFrame(
        {
            "tick": [10, 10, 11, 11],
            "date": pd.to_datetime(["2013-01-02", "2013-01-02", "2013-01-03", "2013-01-03"]),
        }
    )
    np.testing.assert_array_equal(_extract_tick_years(good_df, [10, 11]), [2013, 2013])

    bad_df = pd.DataFrame(
        {
            "tick": [10, 10],
            "date": pd.to_datetime(["2013-01-02", "2014-01-02"]),
        }
    )
    with pytest.raises(GateError, match="Inconsistent date year for tick 10"):
        _extract_tick_years(bad_df, [10])


def test_report_file_writing_and_preservation_on_hard_stop(
    full_synthetic_store: _SyntheticStore,
    tmp_path: Path,
) -> None:
    """Test A15: file bytes match render, no CR, --gate-only no file, hard stop preserves old."""
    out_p = tmp_path / "report_a15.md"
    outcome = run_analysis(
        config_path=full_synthetic_store.config_path,
        tracking_uri=full_synthetic_store.tracking_uri,
        output_path=out_p,
        gate_only=False,
        n_resamples=50,
        seed=20261128,
        expected_runs=full_synthetic_store.expected_runs,
        expected_series_sha256=full_synthetic_store.series_sha,
        expected_meta_sha256=full_synthetic_store.meta_sha,
        expected_eval_ticks=full_synthetic_store.eval_ticks,
        years=full_synthetic_store.years,
        command_line="test-a15",
    )
    assert outcome.analysis_result is not None
    assert outcome.markdown is not None
    raw_bytes = out_p.read_bytes()
    assert b"\r" not in raw_bytes
    assert out_p.read_text(encoding="utf-8") == outcome.markdown
    assert outcome.markdown == render_forecast_analysis_markdown(outcome.analysis_result)

    # --gate-only writes no file
    gate_out = tmp_path / "gate_only_no_file.md"
    code_g = main(
        [
            "--config",
            str(full_synthetic_store.config_path),
            "--tracking-uri",
            full_synthetic_store.tracking_uri,
            "--output",
            str(gate_out),
            "--gate-only",
        ],
        expected_runs=full_synthetic_store.expected_runs,
        expected_series_sha256=full_synthetic_store.series_sha,
        expected_meta_sha256=full_synthetic_store.meta_sha,
        expected_eval_ticks=full_synthetic_store.eval_ticks,
        years=full_synthetic_store.years,
    )
    assert code_g == 0
    assert not gate_out.exists()

    # Hard stop when out_p already exists does NOT delete or modify previous file
    code_stop = main(
        [
            "--config",
            str(full_synthetic_store.config_path),
            "--tracking-uri",
            full_synthetic_store.tracking_uri,
            "--output",
            str(out_p),
            "--n-resamples",
            "50",
        ],
        expected_runs=full_synthetic_store.expected_runs,
        expected_series_sha256="0" * 64,
        expected_meta_sha256=full_synthetic_store.meta_sha,
        expected_eval_ticks=full_synthetic_store.eval_ticks,
        years=full_synthetic_store.years,
    )
    assert code_stop == 2
    assert out_p.read_bytes() == raw_bytes


def test_invalid_n_resamples_exits_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test A16: --n-resamples 0 exits 2 with stderr mentioning n_resamples and writes no file."""
    spec: dict[str, tuple[int, ...] | None] = {"persistence": None}
    store = _build_synthetic_store(tmp_path / "a16", models_to_log=spec)
    out = tmp_path / "out_a16.md"
    code = main(
        [
            "--config",
            str(store.config_path),
            "--tracking-uri",
            store.tracking_uri,
            "--output",
            str(out),
            "--n-resamples",
            "0",
        ],
        expected_runs=spec,
        expected_series_sha256=store.series_sha,
        expected_meta_sha256=store.meta_sha,
        expected_eval_ticks=store.eval_ticks,
        years=store.years,
    )
    assert code == 2
    assert not out.exists()
    assert "n_resamples" in capsys.readouterr().err


def test_gate_only_clean_store_passes_and_writes_no_file(
    full_synthetic_store: _SyntheticStore,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test A17a: clean temporary sqlite MLflow store passes --gate-only with exit 0."""
    out_file = tmp_path / "should_not_exist.md"
    code = main(
        [
            "--config",
            str(full_synthetic_store.config_path),
            "--tracking-uri",
            full_synthetic_store.tracking_uri,
            "--output",
            str(out_file),
            "--gate-only",
        ],
        expected_runs=full_synthetic_store.expected_runs,
        expected_series_sha256=full_synthetic_store.series_sha,
        expected_meta_sha256=full_synthetic_store.meta_sha,
        expected_eval_ticks=full_synthetic_store.eval_ticks,
        years=full_synthetic_store.years,
    )
    assert code == 0
    assert not out_file.exists()
    captured = capsys.readouterr().out
    assert "PER-RUN GATE TABLE:" in captured
    assert "SEED-AVERAGE IDENTITY TABLE:" in captured
    assert "PASS" in captured
    assert "FAIL" not in captured


def test_end_to_end_full_run_writes_all_sections_and_no_prose(
    full_synthetic_store: _SyntheticStore,
    tmp_path: Path,
) -> None:
    """Test A17b & (h): synthetic run writes deterministic 10-section report with no prose."""
    out_p = tmp_path / "report.md"

    texts: list[str] = []
    for _ in range(2):
        if out_p.exists():
            out_p.unlink()
        code = main(
            [
                "--config",
                str(full_synthetic_store.config_path),
                "--tracking-uri",
                full_synthetic_store.tracking_uri,
                "--output",
                str(out_p),
                "--n-resamples",
                "100",
                "--seed",
                "20261128",
            ],
            expected_runs=full_synthetic_store.expected_runs,
            expected_series_sha256=full_synthetic_store.series_sha,
            expected_meta_sha256=full_synthetic_store.meta_sha,
            expected_eval_ticks=full_synthetic_store.eval_ticks,
            years=full_synthetic_store.years,
        )
        assert code == 0
        assert out_p.is_file()
        texts.append(out_p.read_text(encoding="utf-8"))

    text1, text2 = texts
    assert text1 == text2
    assert "NON-DEFAULT, EXPLORATORY" in text1

    expected_headings = [
        "## 1. Provenance",
        "## 2. Gate",
        "## 3. Headline (Seed-Averaged)",
        "## 4. Paired Block Bootstrap",
        "## 5. Interpretation Rule (L = 20)",
        "## 6. Over Time (Calendar-Year Macro-MASE)",
        "## 7. MASE-Scale Check",
        "## 8. Lower-Volume Hypothesis",
        "## 9. Implementation Notes",
        "## 10. Exploratory",
    ]
    last_pos = -1
    for heading in expected_headings:
        pos = text1.find(heading)
        assert pos > last_pos, f"Missing or out-of-order heading: {heading}"
        last_pos = pos

    assert (
        "Intervals are descriptive and uncorrected for multiplicity "
        "(6 pairs x 3 tiers x 2 metrics)." in text1
    )
    assert "\nNone.\n" in text1

    lowered = text1.lower()
    for word in ("because", "therefore", "suggests", "shows that", "proves"):
        assert word not in lowered, f"Forbidden prose word found: {word}"

    assert all(ord(c) <= 127 for c in text1)


def test_cli_defaults_match_d027() -> None:
    """Test (i): CLI parser defaults and report constants match D-027."""
    args = _parse_args([])
    assert args.config == Path("configs/project.yaml")
    assert args.tracking_uri == "sqlite:///mlflow.db"
    assert args.experiment == "driftcl-evaluation"
    assert args.output == Path("docs/results/forecast_analysis.md")
    assert args.gate_only is False
    assert args.n_resamples == DEFAULT_N_RESAMPLES == 10000
    assert args.seed == DEFAULT_SEED == 20261128
    assert BLOCK_LENGTHS == (20, 5, 60)
    assert PRIMARY_BLOCK_LENGTH == 20
    assert sum(1 if v is None else len(v) for v in DEFAULT_EXPECTED_RUNS.values()) == 22
    assert (
        EXPECTED_SERIES_SHA256 == "91D393FCEE9F5F5CF9F3D2EB0B6D0FF4A0BA60BC33DD548099BE9387AD1708AB"
    )
    assert (
        EXPECTED_META_SHA256 == "FE8641EC002DBC7410FB83611FC41E8916F5F7B7F453B801560187381E42F9C1"
    )
