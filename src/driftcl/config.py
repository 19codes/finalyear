from __future__ import annotations

from pathlib import Path
from typing import Any, Self, cast

import pandas as pd
import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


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


VALID_COHORTS = {"all", "core", "extended", "sparse"}


class SimulatorConfig(BaseModel):
    """Configuration for stream simulation window and series cohort."""

    cohort: str = "all"
    start_date: str | None = None
    end_date: str | None = None

    @field_validator("cohort")
    @classmethod
    def validate_cohort(cls, v: str) -> str:
        if v not in VALID_COHORTS:
            raise ValueError(f"Invalid cohort '{v}'. Must be one of: {sorted(VALID_COHORTS)}")
        return v

    @model_validator(mode="after")
    def validate_dates_order(self) -> Self:
        if (
            self.start_date is not None
            and self.end_date is not None
            and pd.Timestamp(self.end_date) < pd.Timestamp(self.start_date)
        ):
            raise ValueError(
                f"Simulator end_date ({self.end_date}) cannot be before "
                f"start_date ({self.start_date})"
            )
        return self


class EvaluationConfig(BaseModel):
    """Configuration for evaluation metrics, minimum-history exclusions, and MASE scaling."""

    min_history_days: int = 60
    min_eval_days: int = 1
    mase_seasonal_period: int = 5
    mase_warmup_days: int | None = 60
    eval_start_tick: int = 261
    d013_trailing_zero_days: int = 30

    @model_validator(mode="after")
    def validate_thresholds(self) -> Self:
        if self.mase_seasonal_period < 1:
            raise ValueError(f"mase_seasonal_period must be >= 1, got {self.mase_seasonal_period}")
        if self.min_eval_days < 1:
            raise ValueError(f"min_eval_days must be >= 1, got {self.min_eval_days}")
        if self.min_history_days <= self.mase_seasonal_period:
            raise ValueError(
                f"min_history_days ({self.min_history_days}) must be > "
                f"mase_seasonal_period ({self.mase_seasonal_period})"
            )
        if self.mase_warmup_days is not None and self.mase_warmup_days <= self.mase_seasonal_period:
            raise ValueError(
                f"mase_warmup_days ({self.mase_warmup_days}) must be > "
                f"mase_seasonal_period ({self.mase_seasonal_period})"
            )
        if self.eval_start_tick < 0:
            raise ValueError(f"eval_start_tick must be >= 0, got {self.eval_start_tick}")
        if self.d013_trailing_zero_days < 1:
            raise ValueError(
                f"d013_trailing_zero_days must be >= 1, got {self.d013_trailing_zero_days}"
            )
        return self


class ProjectConfig(BaseModel):
    """Root configuration object loaded from configs/project.yaml.

    Paths, data, simulator, and evaluation sections are strictly typed. Other sections are
    preserved as dicts until their respective milestones.
    """

    seed: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    simulator: SimulatorConfig = Field(default_factory=SimulatorConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @model_validator(mode="after")
    def validate_simulator_against_data(self) -> Self:
        axis_start = self.data.axis_start
        axis_end = self.data.axis_end
        axis_repr = f"[{axis_start.strftime('%Y-%m-%d')}, {axis_end.strftime('%Y-%m-%d')}]"
        if self.simulator.start_date is not None:
            sim_start = pd.Timestamp(self.simulator.start_date)
            if sim_start < axis_start or sim_start > axis_end:
                raise ValueError(
                    f"Simulator start_date ({self.simulator.start_date}) is outside "
                    f"project business-day axis {axis_repr}"
                )
        if self.simulator.end_date is not None:
            sim_end = pd.Timestamp(self.simulator.end_date)
            if sim_end < axis_start or sim_end > axis_end:
                raise ValueError(
                    f"Simulator end_date ({self.simulator.end_date}) is outside "
                    f"project business-day axis {axis_repr}"
                )
        axis_len = len(pd.date_range(axis_start, axis_end, freq="B"))
        if self.evaluation.eval_start_tick >= axis_len:
            raise ValueError(
                f"Evaluation eval_start_tick ({self.evaluation.eval_start_tick}) must be < "
                f"project business-day axis length ({axis_len})"
            )
        return self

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
