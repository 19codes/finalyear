from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from driftcl.baselines.selection import load_selected_model_config
from driftcl.config import (
    DEFAULT_LIGHTGBM_GRID,
    BaselinesConfig,
    DataConfig,
    DriftConfig,
    EvaluationConfig,
    LightGBMConfig,
    ModelConfig,
    PathsConfig,
    ProjectConfig,
    ReferenceModelConfig,
    SelectionConfig,
    SelectionConfigItem,
    SimulatorConfig,
    load_config,
)


def test_load_config_default() -> None:
    config = load_config()
    assert isinstance(config, ProjectConfig)
    assert isinstance(config.paths, PathsConfig)
    assert isinstance(config.data, DataConfig)
    assert isinstance(config.paths.raw_dir, Path)
    assert isinstance(config.paths.processed_dir, Path)
    assert config.seed == 42
    assert config.data.granularity == "business_day"
    assert config.data.window_start == "2012-01-01"
    assert config.data.window_end == "2016-12-31"
    assert config.data.tier_threshold_core == 900
    assert config.data.tier_threshold_extended == 500
    assert config.data.undated_flag_share == 0.05
    assert isinstance(config.reference_model, ReferenceModelConfig)
    assert config.reference_model.refresh_every_days == 90
    assert config.reference_model.holiday_window_days == 0
    assert config.reference_model.country_calendars == ("IN", "US")
    assert isinstance(config.drift, DriftConfig)
    assert config.drift.detector == "adwin"
    assert config.drift.adwin_delta == pytest.approx(0.002)
    assert config.drift.cooldown_days == 14
    assert config.drift.severity_override_z == pytest.approx(6.0)
    assert config.drift.baseline_std_window_days == 60


def test_load_config_missing_file() -> None:
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config("non_existent_config.yaml")


def test_axis_dates_derived() -> None:
    data_cfg = DataConfig(window_start="2012-01-01", window_end="2016-12-31")
    # 2012-01-01 was Sunday -> first business day is 2012-01-02 (Monday)
    assert data_cfg.axis_start == pd.Timestamp("2012-01-02")
    # 2016-12-31 was Saturday -> last business day is 2016-12-30 (Friday)
    assert data_cfg.axis_end == pd.Timestamp("2016-12-30")


def test_load_config_custom_file(tmp_path: Path) -> None:
    custom_yaml = tmp_path / "custom.yaml"
    custom_yaml.write_text(
        """
seed: 123
paths:
  raw_dir: custom/raw
  processed_dir: custom/processed
data:
  tier_threshold_core: 800
  tier_threshold_extended: 400
  undated_flag_share: 0.10
""",
        encoding="utf-8",
    )
    config = load_config(custom_yaml)
    assert config.seed == 123
    assert config.paths.raw_dir == Path("custom/raw")
    assert config.data.tier_threshold_core == 800
    assert config.data.tier_threshold_extended == 400
    assert config.data.undated_flag_share == 0.10


def test_load_config_invalid_schema(tmp_path: Path) -> None:
    invalid_yaml = tmp_path / "invalid.yaml"
    invalid_yaml.write_text(
        """
seed: "not-a-number"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_config(invalid_yaml)


def test_simulator_config_defaults() -> None:
    cfg = SimulatorConfig()
    assert cfg.cohort == "all"
    assert cfg.start_date is None
    assert cfg.end_date is None


def test_simulator_config_invalid_cohort() -> None:
    with pytest.raises(ValidationError, match="Invalid cohort 'ultra'"):
        SimulatorConfig(cohort="ultra")


def test_simulator_config_end_before_start() -> None:
    with pytest.raises(ValidationError, match="cannot be before start_date"):
        SimulatorConfig(start_date="2014-01-01", end_date="2013-01-01")


def test_simulator_config_start_outside_axis() -> None:
    # Axis for 2012-01-01..2016-12-31 is 2012-01-02..2016-12-30
    with pytest.raises(ValidationError, match="outside project business-day axis"):
        ProjectConfig(
            data=DataConfig(window_start="2012-01-01", window_end="2016-12-31"),
            simulator=SimulatorConfig(start_date="2011-12-30"),
        )


def test_simulator_config_end_outside_axis() -> None:
    with pytest.raises(ValidationError, match="outside project business-day axis"):
        ProjectConfig(
            data=DataConfig(window_start="2012-01-01", window_end="2016-12-31"),
            simulator=SimulatorConfig(end_date="2017-01-02"),
        )


def test_simulator_config_single_day_window() -> None:
    cfg = SimulatorConfig(start_date="2014-03-05", end_date="2014-03-05")
    assert cfg.start_date == "2014-03-05"
    assert cfg.end_date == "2014-03-05"
    project_cfg = ProjectConfig(
        data=DataConfig(window_start="2012-01-01", window_end="2016-12-31"),
        simulator=cfg,
    )
    assert project_cfg.simulator.start_date == "2014-03-05"


def test_simulator_config_accepts_exact_axis_boundaries() -> None:
    data = DataConfig(window_start="2012-01-01", window_end="2016-12-31")
    for sim_cfg in [
        SimulatorConfig(start_date="2012-01-02"),
        SimulatorConfig(start_date="2016-12-30"),
        SimulatorConfig(end_date="2012-01-02"),
        SimulatorConfig(end_date="2016-12-30"),
    ]:
        cfg = ProjectConfig(data=data, simulator=sim_cfg)
        assert cfg.simulator == sim_cfg


def test_simulator_config_rejects_opposite_axis_boundaries() -> None:
    data = DataConfig(window_start="2012-01-01", window_end="2016-12-31")
    with pytest.raises(ValidationError, match="outside project business-day axis"):
        ProjectConfig(data=data, simulator=SimulatorConfig(start_date="2017-01-02"))
    with pytest.raises(ValidationError, match="outside project business-day axis"):
        ProjectConfig(data=data, simulator=SimulatorConfig(end_date="2011-12-30"))


def test_evaluation_config_defaults_and_validation() -> None:
    cfg = load_config()
    assert isinstance(cfg.evaluation, EvaluationConfig)
    assert cfg.evaluation.min_history_days == 60
    assert cfg.evaluation.min_eval_days == 1
    assert cfg.evaluation.mase_seasonal_period == 5
    assert cfg.evaluation.mase_warmup_days == 60
    assert cfg.evaluation.eval_start_tick == 261
    assert cfg.evaluation.d013_trailing_zero_days == 30

    cfg_none_warmup = EvaluationConfig(mase_warmup_days=None)
    assert cfg_none_warmup.mase_warmup_days is None

    with pytest.raises(ValidationError, match="mase_seasonal_period"):
        EvaluationConfig(mase_seasonal_period=0)
    with pytest.raises(ValidationError, match="min_eval_days"):
        EvaluationConfig(min_eval_days=0)
    with pytest.raises(ValidationError, match="min_history_days"):
        EvaluationConfig(min_history_days=5, mase_seasonal_period=5)
    with pytest.raises(ValidationError, match="mase_warmup_days"):
        EvaluationConfig(mase_warmup_days=5, mase_seasonal_period=5)
    with pytest.raises(ValidationError, match="eval_start_tick"):
        EvaluationConfig(eval_start_tick=-1)
    with pytest.raises(ValidationError, match="d013_trailing_zero_days"):
        EvaluationConfig(d013_trailing_zero_days=0)

    data_cfg = DataConfig(window_start="2012-01-01", window_end="2016-12-31")
    valid_boundary = ProjectConfig(data=data_cfg, evaluation=EvaluationConfig(eval_start_tick=1304))
    assert valid_boundary.evaluation.eval_start_tick == 1304
    with pytest.raises(ValidationError, match="eval_start_tick"):
        ProjectConfig(data=data_cfg, evaluation=EvaluationConfig(eval_start_tick=1305))


def test_model_baselines_selection_config_validation() -> None:
    cfg = load_config()
    assert cfg.model.lag_window == 20
    assert cfg.model.series_embed_dim == 8
    assert cfg.model.hidden_dims == (32, 16)
    assert cfg.model.dropout == 0.1
    assert cfg.model.max_series_capacity == 128
    assert cfg.model.loss == "l1"
    assert cfg.model.learning_rate == pytest.approx(0.003)
    assert cfg.model.weight_decay == pytest.approx(0.0001)
    assert cfg.model.epochs == 15
    assert cfg.model.batch_size == 1024

    assert cfg.baselines.retrain_every_days == 20
    assert cfg.baselines.naive_window_days == 20

    assert cfg.selection.train_end_tick == 200
    assert cfg.selection.val_start_tick == 201
    assert cfg.selection.val_end_tick == 260
    assert cfg.selection.seed == 42
    assert cfg.selection.relative_tolerance == pytest.approx(0.02)
    assert len(cfg.selection.grid) == 8

    with pytest.raises(ValidationError, match="lag_window"):
        ModelConfig(lag_window=0)
    with pytest.raises(ValidationError, match="hidden_dims"):
        ModelConfig(hidden_dims=())
    with pytest.raises(ValidationError, match="hidden_dims"):
        ModelConfig(hidden_dims=(32, 0))
    with pytest.raises(ValidationError, match="dropout"):
        ModelConfig(dropout=1.0)
    with pytest.raises(ValidationError, match="dropout"):
        ModelConfig(dropout=-0.1)
    with pytest.raises(ValidationError):
        ModelConfig(loss="mse")  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="retrain_every_days"):
        BaselinesConfig(retrain_every_days=0)

    valid_item = SelectionConfigItem(hidden_dims=(32, 16), dropout=0.0, learning_rate=0.001)
    with pytest.raises(ValidationError, match="grid"):
        SelectionConfig(grid=())
    with pytest.raises(ValidationError, match="grid"):
        SelectionConfig(grid=tuple(valid_item for _ in range(9)))
    with pytest.raises(ValidationError, match="val_start_tick"):
        SelectionConfig(
            train_end_tick=200, val_start_tick=200, val_end_tick=260, grid=(valid_item,)
        )
    with pytest.raises(ValidationError, match="val_end_tick"):
        SelectionConfig(
            train_end_tick=200, val_start_tick=201, val_end_tick=200, grid=(valid_item,)
        )

    # Cross-field constraints on ProjectConfig
    with pytest.raises(ValidationError, match="val_end_tick"):
        ProjectConfig(
            evaluation=EvaluationConfig(eval_start_tick=260),
            selection=SelectionConfig(
                train_end_tick=200, val_start_tick=201, val_end_tick=260, grid=(valid_item,)
            ),
        )
    with pytest.raises(ValidationError, match="train_end_tick"):
        ProjectConfig(
            model=ModelConfig(lag_window=25),
            evaluation=EvaluationConfig(eval_start_tick=261),
            selection=SelectionConfig(
                train_end_tick=20, val_start_tick=21, val_end_tick=260, grid=(valid_item,)
            ),
        )


def test_forbid_extra_keys_in_typed_configs() -> None:
    # 1. Direct model instantiations with unknown keys reject extra fields
    with pytest.raises(ValidationError, match="extra_forbidden"):
        PathsConfig(extra_param=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        DataConfig(extra_param=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        SimulatorConfig(extra_param=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        EvaluationConfig(extra_param=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        ModelConfig(extra_param=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        BaselinesConfig(extra_param=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        SelectionConfigItem(
            hidden_dims=(32, 16),
            dropout=0.0,
            learning_rate=0.001,
            extra_param=123,  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError, match="extra_forbidden"):
        SelectionConfig(extra_param=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        ReferenceModelConfig(extra_param=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        DriftConfig(extra_param=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        ProjectConfig(extra_param=123)  # type: ignore[call-arg]

    # 2. Nested unknown key within typed section of ProjectConfig raises ValidationError
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ProjectConfig(paths={"extra_param": 123})  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        ProjectConfig(reference_model={"extra_param": 123})  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="extra_forbidden"):
        ProjectConfig(drift={"extra_param": 123})  # type: ignore[arg-type]

    # 3. Untyped sections still accept arbitrary keys
    cfg = ProjectConfig(
        ewc={"custom_param": 30},
        replay={"custom_param": 40},
        retrain={"custom_param": 50},
        serving={"custom_param": 60},
    )
    assert cfg.ewc["custom_param"] == 30
    assert cfg.replay["custom_param"] == 40
    assert cfg.retrain["custom_param"] == 50
    assert cfg.serving["custom_param"] == 60


def test_reference_model_and_drift_config_validation() -> None:
    with pytest.raises(ValidationError, match="refresh_every_days"):
        ReferenceModelConfig(refresh_every_days=0)
    with pytest.raises(ValidationError, match="holiday_window_days"):
        ReferenceModelConfig(holiday_window_days=-1)
    with pytest.raises(ValidationError, match="country_calendars"):
        ReferenceModelConfig(country_calendars=("",))

    with pytest.raises(ValidationError):
        DriftConfig(detector="ks")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="adwin_delta"):
        DriftConfig(adwin_delta=0.0)
    with pytest.raises(ValidationError, match="adwin_delta"):
        DriftConfig(adwin_delta=1.0)
    with pytest.raises(ValidationError, match="cooldown_days"):
        DriftConfig(cooldown_days=-1)
    with pytest.raises(ValidationError, match="severity_override_z"):
        DriftConfig(severity_override_z=0.0)
    with pytest.raises(ValidationError, match="baseline_std_window_days"):
        DriftConfig(baseline_std_window_days=0)


def test_real_configs_load_successfully() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    project_cfg = load_config(repo_root / "configs" / "project.yaml")
    assert isinstance(project_cfg, ProjectConfig)

    selected_cfg = load_selected_model_config(repo_root / "configs" / "selected_model.yaml")
    assert isinstance(selected_cfg, ModelConfig)


def test_project_model_config_matches_selected_model() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    project_path = repo_root / "configs" / "project.yaml"
    selected_path = repo_root / "configs" / "selected_model.yaml"

    with project_path.open("r", encoding="utf-8") as f:
        project_raw = yaml.safe_load(f)
    with selected_path.open("r", encoding="utf-8") as f:
        selected_raw = yaml.safe_load(f)

    assert isinstance(project_raw, dict) and "model" in project_raw
    assert isinstance(selected_raw, dict) and "model" in selected_raw

    project_model = project_raw["model"]
    selected_model = selected_raw["model"]

    assert isinstance(project_model, dict)
    assert isinstance(selected_model, dict)

    for key, val in project_model.items():
        assert key in selected_model, (
            f"Key '{key}' in project.yaml model missing from selected_model.yaml"
        )
        assert val == selected_model[key], (
            f"Model key '{key}' mismatch: project.yaml has {val!r}, "
            f"selected_model.yaml has {selected_model[key]!r}"
        )


def test_lightgbm_grid_config() -> None:
    expected_grid = (
        LightGBMConfig(num_leaves=15, learning_rate=0.03, n_estimators=200, min_child_samples=20),
        LightGBMConfig(num_leaves=15, learning_rate=0.03, n_estimators=400, min_child_samples=20),
        LightGBMConfig(num_leaves=15, learning_rate=0.1, n_estimators=200, min_child_samples=20),
        LightGBMConfig(num_leaves=15, learning_rate=0.1, n_estimators=400, min_child_samples=20),
        LightGBMConfig(num_leaves=31, learning_rate=0.03, n_estimators=200, min_child_samples=20),
        LightGBMConfig(num_leaves=31, learning_rate=0.03, n_estimators=400, min_child_samples=20),
        LightGBMConfig(num_leaves=31, learning_rate=0.1, n_estimators=200, min_child_samples=20),
        LightGBMConfig(num_leaves=31, learning_rate=0.1, n_estimators=400, min_child_samples=20),
    )
    assert expected_grid == DEFAULT_LIGHTGBM_GRID
    assert len(DEFAULT_LIGHTGBM_GRID) == 8

    # Default ProjectConfig uses DEFAULT_LIGHTGBM_GRID
    cfg = ProjectConfig()
    assert cfg.lightgbm_grid == DEFAULT_LIGHTGBM_GRID

    # Real configs/project.yaml matches the default
    project_cfg = load_config()
    assert project_cfg.lightgbm_grid == DEFAULT_LIGHTGBM_GRID

    # Empty grid is rejected
    with pytest.raises(ValidationError, match="lightgbm_grid must have between 1 and 8 entries"):
        ProjectConfig(lightgbm_grid=())

    # Grid > 8 is rejected
    too_large = DEFAULT_LIGHTGBM_GRID + (
        LightGBMConfig(num_leaves=15, learning_rate=0.05, n_estimators=100, min_child_samples=20),
    )
    with pytest.raises(ValidationError, match="lightgbm_grid must have between 1 and 8 entries"):
        ProjectConfig(lightgbm_grid=too_large)

    # Extra keys rejected in LightGBMConfig
    with pytest.raises(ValidationError):
        LightGBMConfig(
            num_leaves=15,
            learning_rate=0.03,
            n_estimators=200,
            min_child_samples=20,
            extra_field="rejected",  # type: ignore[call-arg]
        )
