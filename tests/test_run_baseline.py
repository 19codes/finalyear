"""Tests for scripts/run_baseline.py CLI and evaluation pre-flight guards."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
import yaml
from scripts.run_baseline import (
    RepoState,
    check_evaluate_guard,
    compute_file_sha256,
    execute_selection,
    main,
)

from driftcl.config import (
    DataConfig,
    EvaluationConfig,
    ModelConfig,
    ProjectConfig,
    SelectionConfig,
    SelectionConfigItem,
)


# 1. Guard refuses when selected model file is missing
def test_evaluate_guard_missing_file_refuses(tmp_path: Path) -> None:
    missing_file = tmp_path / "nonexistent.yaml"

    def mock_provider(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=False,
            git_sha="sha123",
            file_exists=False,
            file_sha256=None,
        )

    with pytest.raises(RuntimeError, match="does not exist"):
        check_evaluate_guard(missing_file, provider=mock_provider)


# 2. Guard refuses when selected model file is uncommitted
def test_evaluate_guard_uncommitted_file_refuses(tmp_path: Path) -> None:
    f = tmp_path / "selected_model.yaml"
    f.write_text("model: {}\n", encoding="utf-8")

    def mock_provider(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=False,
            git_sha="sha123",
            file_exists=True,
            file_sha256="abc",
        )

    with pytest.raises(RuntimeError, match="not committed"):
        check_evaluate_guard(f, provider=mock_provider)


# 3. Guard refuses when git working tree is dirty
def test_evaluate_guard_dirty_tree_refuses(tmp_path: Path) -> None:
    f = tmp_path / "selected_model.yaml"
    f.write_text("model: {}\n", encoding="utf-8")

    def mock_provider(p: Path) -> RepoState:
        return RepoState(
            is_clean=False,
            is_committed=True,
            git_sha="sha123",
            file_exists=True,
            file_sha256="abc",
        )

    with pytest.raises(RuntimeError, match="dirty"):
        check_evaluate_guard(f, provider=mock_provider)


# 4. Guard passes when file exists, is committed, and tree is clean
def test_evaluate_guard_clean_and_committed_passes(tmp_path: Path) -> None:
    f = tmp_path / "selected_model.yaml"
    f.write_text("model: {}\n", encoding="utf-8")

    def mock_provider(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="clean_sha_999",
            file_exists=True,
            file_sha256="hash_999",
        )

    state = check_evaluate_guard(f, provider=mock_provider)
    assert state.git_sha == "clean_sha_999"
    assert state.file_sha256 == "hash_999"
    assert state.is_clean
    assert state.is_committed


def _bday(b_days: pd.DatetimeIndex, idx: int) -> pd.Timestamp:
    return cast(pd.Timestamp, b_days[idx])


def _build_test_stream_data(
    num_days: int = 270,
) -> tuple[pd.DataFrame, pd.DataFrame, ProjectConfig]:
    b_days = pd.date_range("2012-01-02", periods=num_days, freq="B")
    rows: list[dict[str, Any]] = []
    for t in range(num_days):
        d = _bday(b_days, t)
        rows.append(
            {
                "category": "Cat_A",
                "warehouse": "W1",
                "date": d,
                "demand": int(20 + (t % 7) * 3),
                "demand_net": int(20 + (t % 7) * 3),
            }
        )
    df = pd.DataFrame(rows)
    meta_df = pd.DataFrame(
        [
            {
                "category": "Cat_A",
                "warehouse": "W1",
                "first_date": _bday(b_days, 0),
                "last_date": _bday(b_days, num_days - 1),
                "active_days": num_days,
                "trailing_zero_days": 0,
                "tier": "core",
            }
        ]
    )
    project_cfg = ProjectConfig(
        data=DataConfig(
            window_start=_bday(b_days, 0).strftime("%Y-%m-%d"),
            window_end=_bday(b_days, num_days - 1).strftime("%Y-%m-%d"),
        ),
        evaluation=EvaluationConfig(
            eval_start_tick=261,
            min_history_days=20,
            min_eval_days=1,
            mase_seasonal_period=1,
            mase_warmup_days=30,
        ),
        model=ModelConfig(
            lag_window=3,
            series_embed_dim=4,
            hidden_dims=(16, 8),
            dropout=0.0,
            max_series_capacity=16,
            epochs=2,
            batch_size=32,
        ),
        selection=SelectionConfig(
            train_end_tick=200,
            val_start_tick=201,
            val_end_tick=260,
            seed=42,
            relative_tolerance=0.02,
            grid=(
                SelectionConfigItem(hidden_dims=(16, 8), dropout=0.0, learning_rate=0.01),
                SelectionConfigItem(hidden_dims=(32, 16), dropout=0.0, learning_rate=0.01),
            ),
        ),
    )
    return df, meta_df, project_cfg


def _snapshot_file(path: Path) -> tuple[bytes, int] | None:
    if not path.exists():
        return None
    return (path.read_bytes(), path.stat().st_mtime_ns)


# 5. CLI in selection mode writes only to --out and never to configs/selected_model.yaml
def test_cli_selection_mode_writes_only_to_out(tmp_path: Path) -> None:
    repo_selected_yaml = Path(__file__).resolve().parents[1] / "configs" / "selected_model.yaml"
    snapshot_before = _snapshot_file(repo_selected_yaml)

    df, meta_df, project_cfg = _build_test_stream_data(num_days=270)
    out_file = tmp_path / "cli_selected.yaml"
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    res = execute_selection(
        df,
        meta_df,
        project_cfg,
        out_path=out_file,
        tracking_uri=tracking_uri,
    )

    snapshot_after = _snapshot_file(repo_selected_yaml)

    assert out_file.is_file()
    assert snapshot_after == snapshot_before, "configs/selected_model.yaml was created or touched!"
    assert res.best_candidate is not None


# 6. CLI selection mode requires --out
def test_cli_selection_mode_requires_out_flag() -> None:
    from scripts.run_baseline import main

    with pytest.raises(SystemExit):
        main(["--mode", "selection"])


# 7. Evaluate mode logs the selected model architecture
def test_evaluate_logs_selected_model_architecture(tmp_path: Path) -> None:
    import yaml
    from mlflow import MlflowClient
    from scripts.run_baseline import main

    # Setup dummy selected model YAML with non-default architecture
    selected_yaml = tmp_path / "custom_selected.yaml"
    selected_yaml.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "hidden_dims": [128, 64],
                    "learning_rate": 0.005,
                    "dropout": 0.25,
                    "lag_window": 3,
                    "series_embed_dim": 4,
                    "max_series_capacity": 16,
                    "epochs": 1,
                    "batch_size": 32,
                }
            }
        ),
        encoding="utf-8",
    )

    # Setup dummy project config
    df, meta_df, project_cfg = _build_test_stream_data(num_days=270)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)
    df.to_parquet(proc_dir / "series.parquet", index=False)
    meta_df.to_parquet(proc_dir / "series_meta.parquet", index=False)

    tracking_uri = f"sqlite:///{tmp_path / 'eval_mlflow.db'}"
    proj_cfg_path = tmp_path / "project.yaml"
    cfg_dict = project_cfg.model_dump(mode="json")
    cfg_dict["paths"]["processed_dir"] = str(proc_dir)
    cfg_dict["paths"]["mlflow_uri"] = tracking_uri
    proj_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    def clean_provider(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha_selected_eval_test",
            file_exists=True,
            file_sha256="fake_sha",
        )

    ret = main(
        [
            "--mode",
            "evaluate",
            "--model",
            "static",
            "--seed",
            "42",
            "--selected-model",
            str(selected_yaml),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=clean_provider,
    )
    assert ret == 0

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("driftcl-evaluation")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 1
    eval_run = runs[0]

    # Model architecture params must reflect the selected YAML, not project.yaml defaults
    assert eval_run.data.params.get("model.hidden_dims") == "[128, 64]"
    assert eval_run.data.params.get("model.learning_rate") == "0.005"
    assert eval_run.data.params.get("model.dropout") == "0.25"


# 8. CLI selection mode: with --tracking-uri, without --tracking-uri, and dirty provider (G1)
def test_cli_selection_mode_wiring_and_guards(tmp_path: Path) -> None:
    import yaml
    from mlflow import MlflowClient
    from scripts.run_baseline import main

    df, meta_df, project_cfg = _build_test_stream_data(num_days=270)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(proc_dir / "series.parquet", index=False)
    meta_df.to_parquet(proc_dir / "series_meta.parquet", index=False)

    proj_cfg_path = tmp_path / "project.yaml"
    cfg_dict = project_cfg.model_dump(mode="json")
    cfg_dict["paths"]["processed_dir"] = str(proc_dir)
    cfg_dict["paths"]["mlflow_uri"] = f"sqlite:///{tmp_path / 'default_mlflow.db'}"
    proj_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    out_yaml_1 = tmp_path / "selected_explicit.yaml"
    explicit_uri = f"sqlite:///{tmp_path / 'explicit_mlflow.db'}"

    def clean_prov(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha_clean_sel",
            file_exists=True,
            file_sha256="fake_sha",
        )

    # (a) With explicit --tracking-uri
    ret1 = main(
        [
            "--mode",
            "selection",
            "--out",
            str(out_yaml_1),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            explicit_uri,
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=clean_prov,
    )
    assert ret1 == 0
    with open(out_yaml_1, encoding="utf-8") as f:
        meta1 = yaml.safe_load(f)["selection_metadata"]
    assert meta1["mlflow_run_id"] is not None
    client_exp = MlflowClient(tracking_uri=explicit_uri)
    stored_run1 = client_exp.get_run(meta1["mlflow_run_id"])
    assert stored_run1.data.metrics["val_core_macro_mase"] == pytest.approx(
        meta1["val_core_macro_mase"], rel=1e-6
    )

    # (b) WITHOUT --tracking-uri: uses project config's paths.mlflow_uri
    out_yaml_2 = tmp_path / "selected_default_uri.yaml"
    ret2 = main(
        [
            "--mode",
            "selection",
            "--out",
            str(out_yaml_2),
            "--config",
            str(proj_cfg_path),
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=clean_prov,
    )
    assert ret2 == 0
    with open(out_yaml_2, encoding="utf-8") as f:
        meta2 = yaml.safe_load(f)["selection_metadata"]
    assert meta2["mlflow_run_id"] is not None
    client_def = MlflowClient(tracking_uri=cfg_dict["paths"]["mlflow_uri"])
    stored_run2 = client_def.get_run(meta2["mlflow_run_id"])
    assert stored_run2 is not None

    # (c) Dirty provider: selection refuses and no run is logged
    out_yaml_3 = tmp_path / "selected_dirty.yaml"
    dirty_uri = f"sqlite:///{tmp_path / 'dirty_sel_mlflow.db'}"

    def dirty_prov(p: Path) -> RepoState:
        return RepoState(
            is_clean=False,
            is_committed=True,
            git_sha="sha_dirty",
            file_exists=True,
            file_sha256="fake_sha",
        )

    with pytest.raises(RuntimeError, match="refused|dirty"):
        main(
            [
                "--mode",
                "selection",
                "--out",
                str(out_yaml_3),
                "--config",
                str(proj_cfg_path),
                "--tracking-uri",
                dirty_uri,
                "--artifact-dir",
                str(tmp_path / "artifacts"),
            ],
            repo_state_provider=dirty_prov,
        )
    assert not out_yaml_3.exists()


# 9. CLI evaluate guard refuses on dirty/uncommitted/missing file and logs NO run (G3)
def test_cli_evaluate_refuses_dirty_or_missing_and_logs_no_run(tmp_path: Path) -> None:
    from scripts.run_baseline import main

    tracking_uri = f"sqlite:///{tmp_path / 'guard_eval_mlflow.db'}"
    selected_yaml = tmp_path / "nonexistent_model.yaml"

    def missing_prov(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=False,
            git_sha="sha_m",
            file_exists=False,
            file_sha256=None,
        )

    with pytest.raises(RuntimeError, match="does not exist"):
        main(
            [
                "--mode",
                "evaluate",
                "--model",
                "static",
                "--selected-model",
                str(selected_yaml),
                "--tracking-uri",
                tracking_uri,
            ],
            repo_state_provider=missing_prov,
        )
    # Check that database does not even have any runs
    assert not Path(tmp_path / "guard_eval_mlflow.db").exists()


# 10. Forecaster net_param_count logged and matches count_model_parameters(selected cfg) (G3)
def test_cli_evaluate_net_param_count_matches_selected_model(tmp_path: Path) -> None:
    import yaml
    from mlflow import MlflowClient
    from scripts.run_baseline import main

    from driftcl.baselines.selection import count_model_parameters

    selected_yaml = tmp_path / "arch_selected.yaml"
    selected_model_dict = {
        "model": {
            "hidden_dims": [64, 32],
            "learning_rate": 0.002,
            "dropout": 0.15,
            "lag_window": 3,
            "series_embed_dim": 4,
            "max_series_capacity": 16,
            "epochs": 1,
            "batch_size": 32,
        }
    }
    selected_yaml.write_text(yaml.safe_dump(selected_model_dict), encoding="utf-8")
    expected_param_count = count_model_parameters(ModelConfig(**selected_model_dict["model"]))

    df, meta_df, project_cfg = _build_test_stream_data(num_days=270)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(proc_dir / "series.parquet", index=False)
    meta_df.to_parquet(proc_dir / "series_meta.parquet", index=False)

    tracking_uri = f"sqlite:///{tmp_path / 'param_cnt_mlflow.db'}"
    proj_cfg_path = tmp_path / "project.yaml"
    cfg_dict = project_cfg.model_dump(mode="json")
    cfg_dict["paths"]["processed_dir"] = str(proc_dir)
    cfg_dict["paths"]["mlflow_uri"] = tracking_uri
    proj_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    project_default_param_count = count_model_parameters(project_cfg.model)
    assert expected_param_count != project_default_param_count

    def clean_prov(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha_pc",
            file_exists=True,
            file_sha256="pc_sha",
        )

    ret = main(
        [
            "--mode",
            "evaluate",
            "--model",
            "static",
            "--seed",
            "42",
            "--selected-model",
            str(selected_yaml),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=clean_prov,
    )
    assert ret == 0

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("driftcl-evaluation")
    assert exp is not None
    run = client.search_runs(experiment_ids=[exp.experiment_id])[0]
    logged_param_cnt = int(run.data.params.get("net_param_count", 0))
    assert logged_param_cnt == expected_param_count
    assert logged_param_cnt != project_default_param_count


# 11. Parametrized model creation across all baseline names (G3)
@pytest.mark.parametrize(
    "model_name",
    [
        "static",
        "full-retrain",
        "full_retrain",
        "naive-retrain",
        "naive_retrain",
        "persistence",
        "seasonal-naive",
    ],
)
def test_create_forecaster_all_models(model_name: str) -> None:
    from scripts.run_baseline import create_forecaster

    from driftcl.baselines.neural import (
        FullRetrainBaselineForecaster,
        NaiveRetrainBaselineForecaster,
        StaticBaselineForecaster,
    )
    from driftcl.baselines.reference import PersistenceForecaster, SeasonalNaiveForecaster

    cfg = ProjectConfig()
    selected_cfg = cfg.model
    f = create_forecaster(model_name, selected_cfg, cfg, seed=99)

    norm = model_name.replace("_", "-")
    if norm == "static":
        assert isinstance(f, StaticBaselineForecaster)
        assert f.seed == 99
    elif norm == "full-retrain":
        assert isinstance(f, FullRetrainBaselineForecaster)
        assert f.seed == 99
        assert f.baselines_config == cfg.baselines
    elif norm == "naive-retrain":
        assert isinstance(f, NaiveRetrainBaselineForecaster)
        assert f.seed == 99
        assert f.baselines_config == cfg.baselines
    elif norm == "persistence":
        assert isinstance(f, PersistenceForecaster)
    elif norm == "seasonal-naive":
        assert isinstance(f, SeasonalNaiveForecaster)


# 12. Evaluate logged tags and multi-seed logging (G3)
def test_cli_evaluate_tags_and_multiseed(tmp_path: Path) -> None:
    import hashlib

    import yaml
    from mlflow import MlflowClient
    from scripts.run_baseline import main

    selected_yaml = tmp_path / "tag_selected.yaml"
    selected_yaml.write_text(yaml.safe_dump({"model": {}}), encoding="utf-8")
    actual_file_sha = hashlib.sha256(selected_yaml.read_bytes()).hexdigest()

    df, meta_df, project_cfg = _build_test_stream_data(num_days=270)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(proc_dir / "series.parquet", index=False)
    meta_df.to_parquet(proc_dir / "series_meta.parquet", index=False)

    tracking_uri = f"sqlite:///{tmp_path / 'multi_mlflow.db'}"
    proj_cfg_path = tmp_path / "project.yaml"
    cfg_dict = project_cfg.model_dump(mode="json")
    cfg_dict["paths"]["processed_dir"] = str(proc_dir)
    cfg_dict["paths"]["mlflow_uri"] = tracking_uri
    proj_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    def clean_prov(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha_prov_exact_456",
            file_exists=True,
            file_sha256=actual_file_sha,
        )

    ret = main(
        [
            "--mode",
            "evaluate",
            "--model",
            "static",
            "--seed",
            "42,43",
            "--selected-model",
            str(selected_yaml),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=clean_prov,
    )
    assert ret == 0

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("driftcl-evaluation")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 2

    seeds_logged = {r.data.params.get("seed") for r in runs}
    assert seeds_logged == {"42", "43"}

    for r in runs:
        assert r.data.tags.get("git_sha") == "sha_prov_exact_456"
        assert r.data.tags.get("git_clean") == "true"
        assert r.data.params.get("selected_model_sha256") == actual_file_sha


# 13. get_git_repo_state with temporary git repository in tmp_path (G7)
def test_get_git_repo_state_in_temp_repo(tmp_path: Path) -> None:
    import shutil
    import subprocess

    from scripts.run_baseline import get_git_repo_state

    if not shutil.which("git"):
        pytest.skip("git CLI not available")

    # Initialize a new git repository in a subfolder of tmp_path
    repo_dir = tmp_path / "test_repo"
    repo_dir.mkdir()
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@test.com",
            "commit",
            "--allow-empty",
            "-m",
            "init",
        ],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )

    test_file = repo_dir / "model.yaml"

    # State 1: Untracked file -> file_exists=True, is_committed=False
    test_file.write_text("dummy: 1\n", encoding="utf-8")
    s1 = get_git_repo_state(test_file)
    assert s1.file_exists
    assert not s1.is_committed

    # State 2: Tracked and committed -> clean passes
    subprocess.run(["git", "add", "model.yaml"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@test.com",
            "commit",
            "-m",
            "add model",
        ],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    s2 = get_git_repo_state(test_file)
    assert s2.file_exists
    assert s2.is_committed
    assert s2.is_clean
    expected_head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert s2.git_sha == expected_head

    # State 3: Modified tracked file -> dirty
    test_file.write_text("dummy: 2\n", encoding="utf-8")
    s3 = get_git_repo_state(test_file)
    assert s3.is_committed
    assert not s3.is_clean

    # State 4: Staged-but-uncommitted -> dirty
    subprocess.run(["git", "add", "model.yaml"], cwd=repo_dir, check=True, capture_output=True)
    s4 = get_git_repo_state(test_file)
    assert not s4.is_clean


# 14. CLI selection and evaluate evidence trail (tags and artifact_uri) (H3)
def test_cli_selection_and_evaluate_evidence_trail(tmp_path: Path) -> None:
    import yaml
    from mlflow import MlflowClient
    from scripts.run_baseline import main

    df, meta_df, project_cfg = _build_test_stream_data(num_days=270)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(proc_dir / "series.parquet", index=False)
    meta_df.to_parquet(proc_dir / "series_meta.parquet", index=False)

    tracking_uri = f"sqlite:///{tmp_path / 'trail_mlflow.db'}"
    proj_cfg_path = tmp_path / "project.yaml"
    cfg_dict = project_cfg.model_dump(mode="json")
    cfg_dict["paths"]["processed_dir"] = str(proc_dir)
    cfg_dict["paths"]["mlflow_uri"] = tracking_uri
    proj_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    out_yaml = tmp_path / "selected_trail.yaml"
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    def trail_provider(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha_sel_x",
            file_exists=True,
            file_sha256="fake_sha",
        )

    # 1. Selection via main()
    ret_sel = main(
        [
            "--mode",
            "selection",
            "--out",
            str(out_yaml),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(art_dir),
        ],
        repo_state_provider=trail_provider,
    )
    assert ret_sel == 0

    with open(out_yaml, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
        meta = doc["selection_metadata"]

    assert meta["git_sha"] == "sha_sel_x"
    cand_ids = meta["candidate_run_ids"]
    assert len(cand_ids) > 0

    client = MlflowClient(tracking_uri=tracking_uri)
    expected_art_base = art_dir.resolve().as_uri()

    for cand_id in cand_ids:
        cand_run = client.get_run(cand_id)
        assert cand_run.data.tags.get("git_sha") == "sha_sel_x"
        assert cand_run.data.tags.get("git_clean") == "true"
        assert cand_run.info.artifact_uri is not None
        assert cand_run.info.artifact_uri.startswith(expected_art_base)

    # 2. Evaluate via main()
    ret_eval = main(
        [
            "--mode",
            "evaluate",
            "--model",
            "static",
            "--seed",
            "42",
            "--selected-model",
            str(out_yaml),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(art_dir),
        ],
        repo_state_provider=trail_provider,
    )
    assert ret_eval == 0

    exp_eval = client.get_experiment_by_name("driftcl-evaluation")
    assert exp_eval is not None
    eval_runs = client.search_runs(experiment_ids=[exp_eval.experiment_id])
    assert len(eval_runs) == 1
    eval_run = eval_runs[0]
    assert eval_run.data.tags.get("git_sha") == "sha_sel_x"
    assert eval_run.data.tags.get("git_clean") == "true"
    assert eval_run.info.artifact_uri is not None
    assert eval_run.info.artifact_uri.startswith(expected_art_base)


def test_compute_file_sha256_helper(tmp_path: Path) -> None:
    test_file = tmp_path / "sample.bin"
    payload = b"driftcl baseline reproducible hashing test bytes"
    test_file.write_bytes(payload)
    expected_hash = hashlib.sha256(payload).hexdigest().lower()
    actual_hash = compute_file_sha256(test_file)
    assert actual_hash == expected_hash


def test_cli_evaluate_logs_data_hashes_and_compute_metrics(tmp_path: Path) -> None:
    from mlflow import MlflowClient

    df, meta_df, project_cfg = _build_test_stream_data(num_days=270)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(proc_dir / "series.parquet", index=False)
    meta_df.to_parquet(proc_dir / "series_meta.parquet", index=False)

    expected_series_sha = (
        hashlib.sha256((proc_dir / "series.parquet").read_bytes()).hexdigest().lower()
    )
    expected_meta_sha = (
        hashlib.sha256((proc_dir / "series_meta.parquet").read_bytes()).hexdigest().lower()
    )

    selected_yaml = tmp_path / "selected.yaml"
    selected_yaml.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "hidden_dims": [32, 16],
                    "learning_rate": 0.003,
                    "dropout": 0.1,
                    "lag_window": 3,
                    "series_embed_dim": 4,
                    "max_series_capacity": 16,
                    "epochs": 1,
                    "batch_size": 32,
                }
            }
        ),
        encoding="utf-8",
    )

    tracking_uri = f"sqlite:///{tmp_path / 'provenance_mlflow.db'}"
    proj_cfg_path = tmp_path / "project.yaml"
    cfg_dict = project_cfg.model_dump(mode="json")
    cfg_dict["paths"]["processed_dir"] = str(proc_dir)
    cfg_dict["paths"]["mlflow_uri"] = tracking_uri
    proj_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    def prov_provider(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha_prov_test",
            file_exists=True,
            file_sha256="fake_sha",
        )

    # 1. Neural model (static): logs data hashes and compute metrics
    ret_static = main(
        [
            "--mode",
            "evaluate",
            "--model",
            "static",
            "--seed",
            "42",
            "--selected-model",
            str(selected_yaml),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=prov_provider,
    )
    assert ret_static == 0

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("driftcl-evaluation")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 1
    static_run = runs[0]

    assert static_run.data.params.get("data_series_sha256") == expected_series_sha
    assert static_run.data.params.get("data_series_meta_sha256") == expected_meta_sha
    assert "fit_wall_time_seconds" in static_run.data.metrics
    assert static_run.data.metrics["fit_wall_time_seconds"] > 0
    assert "optimizer_steps_total" in static_run.data.metrics
    assert static_run.data.metrics["optimizer_steps_total"] > 0
    assert "train_samples_total" in static_run.data.metrics
    assert static_run.data.metrics["train_samples_total"] > 0

    # 2. Persistence model: logs data hashes, but compute metrics must be ABSENT
    ret_persistence = main(
        [
            "--mode",
            "evaluate",
            "--model",
            "persistence",
            "--seed",
            "42",
            "--selected-model",
            str(selected_yaml),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=prov_provider,
    )
    assert ret_persistence == 0

    runs_after = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs_after) == 2
    persist_run = (
        runs_after[0] if runs_after[0].info.run_id != static_run.info.run_id else runs_after[1]
    )

    assert persist_run.data.params.get("data_series_sha256") == expected_series_sha
    assert persist_run.data.params.get("data_series_meta_sha256") == expected_meta_sha
    assert "fit_wall_time_seconds" not in persist_run.data.metrics
    assert "optimizer_steps_total" not in persist_run.data.metrics
    assert "train_samples_total" not in persist_run.data.metrics


# =========================================================================
# LightGBM CLI and guard integration tests (M8a-2, D-024)
# =========================================================================


def test_evaluate_guard_lightgbm_missing_uncommitted_or_dirty(tmp_path: Path) -> None:
    # 1. Missing selected_lightgbm file refuses, naming the file
    valid_selected_model = tmp_path / "selected_model.yaml"
    valid_selected_model.write_text(yaml.safe_dump({"model": {"lag_window": 3}}), encoding="utf-8")
    missing_lgbm = tmp_path / "missing_lgbm.yaml"

    proj_cfg_path = tmp_path / "project.yaml"
    _, _, project_cfg = _build_test_stream_data(num_days=270)
    proj_cfg_path.write_text(yaml.safe_dump(project_cfg.model_dump(mode="json")), encoding="utf-8")

    def mock_provider(p: Path) -> RepoState:
        if p == missing_lgbm:
            return RepoState(
                is_clean=True,
                is_committed=False,
                git_sha="sha123",
                file_exists=False,
                file_sha256=None,
            )
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha123",
            file_exists=True,
            file_sha256="abc",
        )

    with pytest.raises(RuntimeError, match="missing_lgbm.yaml"):
        main(
            [
                "--mode",
                "evaluate",
                "--model",
                "lightgbm",
                "--selected-model",
                str(valid_selected_model),
                "--selected-lightgbm",
                str(missing_lgbm),
                "--config",
                str(proj_cfg_path),
            ],
            repo_state_provider=mock_provider,
        )

    # 2. Uncommitted selected_lightgbm file refuses, naming the file
    existing_lgbm = tmp_path / "selected_lgbm.yaml"
    existing_lgbm.write_text(
        "lightgbm:\n"
        "  num_leaves: 15\n"
        "  learning_rate: 0.1\n"
        "  n_estimators: 200\n"
        "  min_child_samples: 20\n",
        encoding="utf-8",
    )

    def mock_uncommitted(p: Path) -> RepoState:
        if p == existing_lgbm:
            return RepoState(
                is_clean=True,
                is_committed=False,
                git_sha="sha123",
                file_exists=True,
                file_sha256="abc",
            )
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha123",
            file_exists=True,
            file_sha256="abc",
        )

    with pytest.raises(RuntimeError, match="selected_lgbm.yaml"):
        main(
            [
                "--mode",
                "evaluate",
                "--model",
                "lightgbm",
                "--selected-model",
                str(valid_selected_model),
                "--selected-lightgbm",
                str(existing_lgbm),
                "--config",
                str(proj_cfg_path),
            ],
            repo_state_provider=mock_uncommitted,
        )

    # 3. Dirty tree refuses, mentioning dirty
    def mock_dirty(p: Path) -> RepoState:
        if p == existing_lgbm:
            return RepoState(
                is_clean=False,
                is_committed=True,
                git_sha="sha123",
                file_exists=True,
                file_sha256="abc",
            )
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha123",
            file_exists=True,
            file_sha256="abc",
        )

    with pytest.raises(RuntimeError, match="dirty"):
        main(
            [
                "--mode",
                "evaluate",
                "--model",
                "lightgbm",
                "--selected-model",
                str(valid_selected_model),
                "--selected-lightgbm",
                str(existing_lgbm),
                "--config",
                str(proj_cfg_path),
            ],
            repo_state_provider=mock_dirty,
        )


def test_evaluate_guard_lightgbm_refuses_before_touching_data(tmp_path: Path) -> None:
    valid_selected_model = tmp_path / "selected_model.yaml"
    valid_selected_model.write_text(yaml.safe_dump({"model": {"lag_window": 3}}), encoding="utf-8")
    missing_lgbm = tmp_path / "missing_lgbm.yaml"

    proj_cfg_path = tmp_path / "project.yaml"
    _, _, project_cfg = _build_test_stream_data(num_days=270)
    cfg_dict = project_cfg.model_dump(mode="json")
    cfg_dict["paths"]["processed_dir"] = str(tmp_path / "nonexistent_processed_dir")
    proj_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    def mock_provider(p: Path) -> RepoState:
        if p == missing_lgbm:
            return RepoState(
                is_clean=True,
                is_committed=False,
                git_sha="sha123",
                file_exists=False,
                file_sha256=None,
            )
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha123",
            file_exists=True,
            file_sha256="abc",
        )

    # Must raise RuntimeError from guard, NOT FileNotFoundError from parquet checking
    with pytest.raises(RuntimeError, match="missing_lgbm.yaml"):
        main(
            [
                "--mode",
                "evaluate",
                "--model",
                "lightgbm",
                "--selected-model",
                str(valid_selected_model),
                "--selected-lightgbm",
                str(missing_lgbm),
                "--config",
                str(proj_cfg_path),
            ],
            repo_state_provider=mock_provider,
        )


def test_evaluate_static_runs_when_selected_lightgbm_missing(tmp_path: Path) -> None:
    df, meta_df, project_cfg = _build_test_stream_data(num_days=270)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(proc_dir / "series.parquet", index=False)
    meta_df.to_parquet(proc_dir / "series_meta.parquet", index=False)

    valid_selected_model = tmp_path / "selected_model.yaml"
    valid_selected_model.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "hidden_dims": [16, 8],
                    "learning_rate": 0.003,
                    "dropout": 0.1,
                    "lag_window": 3,
                    "series_embed_dim": 4,
                    "max_series_capacity": 16,
                    "epochs": 1,
                    "batch_size": 32,
                }
            }
        ),
        encoding="utf-8",
    )
    missing_lgbm = tmp_path / "completely_missing_lgbm.yaml"

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    proj_cfg_path = tmp_path / "project.yaml"
    cfg_dict = project_cfg.model_dump(mode="json")
    cfg_dict["paths"]["processed_dir"] = str(proc_dir)
    cfg_dict["paths"]["mlflow_uri"] = tracking_uri
    proj_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    def mock_provider(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha123",
            file_exists=True,
            file_sha256="abc",
        )

    ret = main(
        [
            "--mode",
            "evaluate",
            "--model",
            "static",
            "--seed",
            "42",
            "--selected-model",
            str(valid_selected_model),
            "--selected-lightgbm",
            str(missing_lgbm),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=mock_provider,
    )
    assert ret == 0


def test_cli_evaluate_lightgbm_provenance_and_compute_metrics(tmp_path: Path) -> None:
    import lightgbm as lgb
    from mlflow import MlflowClient

    df, meta_df, project_cfg = _build_test_stream_data(num_days=270)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(proc_dir / "series.parquet", index=False)
    meta_df.to_parquet(proc_dir / "series_meta.parquet", index=False)

    expected_series_sha = (
        hashlib.sha256((proc_dir / "series.parquet").read_bytes()).hexdigest().lower()
    )
    expected_meta_sha = (
        hashlib.sha256((proc_dir / "series_meta.parquet").read_bytes()).hexdigest().lower()
    )

    selected_yaml = tmp_path / "selected_model.yaml"
    selected_yaml.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "hidden_dims": [16, 8],
                    "learning_rate": 0.003,
                    "dropout": 0.1,
                    "lag_window": 3,
                    "series_embed_dim": 4,
                    "max_series_capacity": 16,
                    "epochs": 1,
                    "batch_size": 32,
                }
            }
        ),
        encoding="utf-8",
    )
    expected_mlp_sha = hashlib.sha256(selected_yaml.read_bytes()).hexdigest().lower()

    selected_lgbm_yaml = tmp_path / "selected_lightgbm.yaml"
    selected_lgbm_yaml.write_text(
        yaml.safe_dump(
            {
                "lightgbm": {
                    "num_leaves": 4,
                    "learning_rate": 0.1,
                    "n_estimators": 2,
                    "min_child_samples": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    expected_lgbm_sha = hashlib.sha256(selected_lgbm_yaml.read_bytes()).hexdigest().lower()

    tracking_uri = f"sqlite:///{tmp_path / 'lgbm_eval_mlflow.db'}"
    proj_cfg_path = tmp_path / "project.yaml"
    cfg_dict = project_cfg.model_dump(mode="json")
    cfg_dict["paths"]["processed_dir"] = str(proc_dir)
    cfg_dict["paths"]["mlflow_uri"] = tracking_uri
    proj_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    def mock_provider(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha_lgbm_eval",
            file_exists=True,
            file_sha256="fake_sha",
        )

    ret = main(
        [
            "--mode",
            "evaluate",
            "--model",
            "lightgbm",
            "--seed",
            "42",
            "--selected-model",
            str(selected_yaml),
            "--selected-lightgbm",
            str(selected_lgbm_yaml),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=mock_provider,
    )
    assert ret == 0

    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("driftcl-evaluation")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 1
    run = runs[0]

    assert run.data.tags.get("model") == "lightgbm"
    assert run.data.params.get("selected_model_sha256") == expected_mlp_sha
    assert run.data.params.get("selected_lightgbm_sha256") == expected_lgbm_sha
    assert run.data.params.get("lightgbm_version") == str(lgb.__version__)
    assert run.data.params.get("data_series_sha256") == expected_series_sha
    assert run.data.params.get("data_series_meta_sha256") == expected_meta_sha
    assert run.data.params.get("lgbm_num_leaves") == "4"
    assert run.data.params.get("lgbm_learning_rate") == "0.1"
    assert run.data.params.get("lgbm_n_estimators") == "2"
    assert run.data.params.get("lgbm_min_child_samples") == "1"

    assert "fit_wall_time_seconds" in run.data.metrics
    assert run.data.metrics["fit_wall_time_seconds"] > 0
    assert "optimizer_steps_total" in run.data.metrics
    assert run.data.metrics["optimizer_steps_total"] > 0
    assert "train_samples_total" in run.data.metrics
    assert run.data.metrics["train_samples_total"] > 0


def test_cli_selection_mode_lightgbm_and_default(tmp_path: Path) -> None:
    df, meta_df, project_cfg = _build_test_stream_data(num_days=270)
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(proc_dir / "series.parquet", index=False)
    meta_df.to_parquet(proc_dir / "series_meta.parquet", index=False)

    tracking_uri = f"sqlite:///{tmp_path / 'sel_mlflow.db'}"
    proj_cfg_path = tmp_path / "project.yaml"
    cfg_dict = project_cfg.model_dump(mode="json")
    cfg_dict["paths"]["processed_dir"] = str(proc_dir)
    cfg_dict["paths"]["mlflow_uri"] = tracking_uri
    # Use a tiny grid for fast testing
    cfg_dict["model"]["epochs"] = 1
    cfg_dict["lightgbm_grid"] = [
        {"num_leaves": 4, "learning_rate": 0.1, "n_estimators": 2, "min_child_samples": 1}
    ]
    cfg_dict["selection"]["grid"] = [{"hidden_dims": [8, 4], "learning_rate": 0.01, "dropout": 0.0}]
    proj_cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    def mock_provider(p: Path) -> RepoState:
        return RepoState(
            is_clean=True,
            is_committed=True,
            git_sha="sha_sel",
            file_exists=True,
            file_sha256="fake_sha",
        )

    # 1. Selection with --model lightgbm
    out_lgbm = tmp_path / "selected_lightgbm.yaml"
    ret_lgbm = main(
        [
            "--mode",
            "selection",
            "--model",
            "lightgbm",
            "--out",
            str(out_lgbm),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=mock_provider,
    )
    assert ret_lgbm == 0
    assert out_lgbm.is_file()
    data_lgbm = yaml.safe_load(out_lgbm.read_text(encoding="utf-8"))
    assert "lightgbm" in data_lgbm
    assert data_lgbm["lightgbm"]["num_leaves"] == 4
    assert data_lgbm["lightgbm"]["n_estimators"] == 2

    # 2. Selection with default model (full-retrain)
    out_mlp = tmp_path / "selected_model.yaml"
    ret_mlp = main(
        [
            "--mode",
            "selection",
            "--out",
            str(out_mlp),
            "--config",
            str(proj_cfg_path),
            "--tracking-uri",
            tracking_uri,
            "--artifact-dir",
            str(tmp_path / "artifacts"),
        ],
        repo_state_provider=mock_provider,
    )
    assert ret_mlp == 0
    assert out_mlp.is_file()
    data_mlp = yaml.safe_load(out_mlp.read_text(encoding="utf-8"))
    assert "model" in data_mlp
    assert "hidden_dims" in data_mlp["model"]
