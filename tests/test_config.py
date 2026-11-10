from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from driftcl.config import DataConfig, PathsConfig, ProjectConfig, load_config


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
    assert isinstance(config.drift, dict)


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
