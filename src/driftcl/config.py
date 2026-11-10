from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml
from pydantic import BaseModel, Field


class PathsConfig(BaseModel):
    """File system paths and tracking URIs used by the project."""

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    mlflow_uri: str = "sqlite:///mlflow.db"


class DataConfig(BaseModel):
    """Configuration for data windowing, granularity, and tier thresholds."""

    granularity: str = "business_day"
    window_start: str = "2012-01-01"
    window_end: str = "2016-12-31"
    tier_threshold_core: int = 900
    tier_threshold_extended: int = 500
    undated_flag_share: float = 0.05

    @property
    def axis_start(self) -> pd.Timestamp:
        """Derive axis start as the first business day within [window_start, window_end]."""
        b_range = pd.date_range(self.window_start, self.window_end, freq="B")
        if b_range.empty:
            raise ValueError(
                f"No business days found between {self.window_start} and {self.window_end}"
            )
        return cast(pd.Timestamp, b_range[0])

    @property
    def axis_end(self) -> pd.Timestamp:
        """Derive axis end as the last business day <= window_end (never hard-coded)."""
        b_range = pd.date_range(self.window_start, self.window_end, freq="B")
        if b_range.empty:
            raise ValueError(
                f"No business days found between {self.window_start} and {self.window_end}"
            )
        return cast(pd.Timestamp, b_range[-1])


class ProjectConfig(BaseModel):
    """Root configuration object loaded from configs/project.yaml.

    Paths and data sections are strictly typed. Other sections are preserved as dicts
    until their respective milestones.
    """

    seed: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)

    # Untyped sections (to be typed in subsequent milestones)
    reference_model: dict[str, Any] = Field(default_factory=dict)
    drift: dict[str, Any] = Field(default_factory=dict)
    ewc: dict[str, Any] = Field(default_factory=dict)
    replay: dict[str, Any] = Field(default_factory=dict)
    retrain: dict[str, Any] = Field(default_factory=dict)
    serving: dict[str, Any] = Field(default_factory=dict)


def load_config(config_path: Path | str | None = None) -> ProjectConfig:
    """Load and validate the project YAML configuration.

    If config_path is None, defaults to 'configs/project.yaml'.
    Raises FileNotFoundError if the specified file does not exist.
    """
    path = Path("configs/project.yaml") if config_path is None else Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        data = {}

    return ProjectConfig.model_validate(data)
