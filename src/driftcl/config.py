from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Self, cast

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PathsConfig(BaseModel):
    """File system paths and tracking URIs used by the project."""

    model_config = ConfigDict(extra="forbid")

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    mlflow_uri: str = "sqlite:///mlflow.db"


class DataConfig(BaseModel):
    """Configuration for data windowing, granularity, and tier thresholds."""

    model_config = ConfigDict(extra="forbid")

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

    model_config = ConfigDict(extra="forbid")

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

    model_config = ConfigDict(extra="forbid")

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


class ModelConfig(BaseModel):
    """D-004 provisional / D-018 shared-backbone neural forecaster architecture and budget."""

    model_config = ConfigDict(extra="forbid")

    lag_window: int = 20
    series_embed_dim: int = 8
    hidden_dims: tuple[int, ...] = (32, 16)
    dropout: float = 0.0
    max_series_capacity: int = 128
    loss: Literal["l1"] = "l1"
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    epochs: int = 15
    batch_size: int = 1024

    @model_validator(mode="after")
    def _validate_model_config(self) -> Self:
        if self.lag_window <= 0:
            raise ValueError(f"Model lag_window ({self.lag_window}) must be > 0")
        if self.series_embed_dim <= 0:
            raise ValueError(f"Model series_embed_dim ({self.series_embed_dim}) must be > 0")
        if not self.hidden_dims or any(dim <= 0 for dim in self.hidden_dims):
            raise ValueError(f"Model hidden_dims ({self.hidden_dims}) must be non-empty and > 0")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"Model dropout ({self.dropout}) must satisfy 0.0 <= dropout < 1.0")
        if self.max_series_capacity <= 0:
            raise ValueError(f"Model max_series_capacity ({self.max_series_capacity}) must be > 0")
        if self.learning_rate <= 0.0:
            raise ValueError(f"Model learning_rate ({self.learning_rate}) must be > 0.0")
        if self.weight_decay < 0.0:
            raise ValueError(f"Model weight_decay ({self.weight_decay}) must be >= 0.0")
        if self.epochs <= 0:
            raise ValueError(f"Model epochs ({self.epochs}) must be > 0")
        if self.batch_size <= 0:
            raise ValueError(f"Model batch_size ({self.batch_size}) must be > 0")
        return self


class LightGBMConfig(BaseModel):
    """Configuration for global LightGBM baseline forecaster (D-021, D-024)."""

    model_config = ConfigDict(extra="forbid")

    num_leaves: int
    learning_rate: float
    n_estimators: int
    min_child_samples: int = 20

    @model_validator(mode="after")
    def _validate_lgbm_config(self) -> Self:
        if self.num_leaves < 2:
            raise ValueError(f"LightGBM num_leaves ({self.num_leaves}) must be >= 2")
        if self.learning_rate <= 0.0:
            raise ValueError(f"LightGBM learning_rate ({self.learning_rate}) must be > 0.0")
        if self.n_estimators < 1:
            raise ValueError(f"LightGBM n_estimators ({self.n_estimators}) must be >= 1")
        if self.min_child_samples < 1:
            raise ValueError(f"LightGBM min_child_samples ({self.min_child_samples}) must be >= 1")
        return self


DEFAULT_LIGHTGBM_GRID: tuple[LightGBMConfig, ...] = tuple(
    LightGBMConfig(num_leaves=nl, learning_rate=lr, n_estimators=ne, min_child_samples=20)
    for nl in (15, 31)
    for lr in (0.03, 0.1)
    for ne in (200, 400)
)


class BaselinesConfig(BaseModel):
    """D-018 schedule and derived recent-target window for M3 neural baselines."""

    model_config = ConfigDict(extra="forbid")

    retrain_every_days: int = 20

    @property
    def naive_window_days(self) -> int:
        """Derived recent-target window length W = retrain_every_days (D-018 #4)."""
        return self.retrain_every_days

    @model_validator(mode="after")
    def _validate_baselines_config(self) -> Self:
        if self.retrain_every_days <= 0:
            raise ValueError(
                f"Baselines retrain_every_days ({self.retrain_every_days}) must be > 0"
            )
        return self


class SelectionConfigItem(BaseModel):
    """Single architecture/training candidate in the D-004 pre-registered warm-up grid."""

    model_config = ConfigDict(extra="forbid")

    hidden_dims: tuple[int, ...]
    dropout: float
    learning_rate: float

    @model_validator(mode="after")
    def _validate_selection_item(self) -> Self:
        if not self.hidden_dims or any(dim <= 0 for dim in self.hidden_dims):
            raise ValueError(
                f"Selection hidden_dims ({self.hidden_dims}) must be non-empty and > 0"
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(
                f"Selection dropout ({self.dropout}) must satisfy 0.0 <= dropout < 1.0"
            )
        if self.learning_rate <= 0.0:
            raise ValueError(f"Selection learning_rate ({self.learning_rate}) must be > 0.0")
        return self


def _default_selection_grid() -> tuple[SelectionConfigItem, ...]:
    return tuple(
        SelectionConfigItem(hidden_dims=hd, dropout=drop, learning_rate=lr)
        for hd in ((32, 16), (64, 32))
        for drop in (0.0, 0.1)
        for lr in (0.001, 0.003)
    )


class SelectionConfig(BaseModel):
    """D-004 / D-018 pre-registered warm-up selection split and grid constraints."""

    model_config = ConfigDict(extra="forbid")

    train_end_tick: int = 200
    val_start_tick: int = 201
    val_end_tick: int = 260
    seed: int = 42
    relative_tolerance: float = 0.02
    grid: tuple[SelectionConfigItem, ...] = Field(default_factory=_default_selection_grid)

    @model_validator(mode="after")
    def _validate_selection_config(self) -> Self:
        if self.train_end_tick < 0:
            raise ValueError(f"Selection train_end_tick ({self.train_end_tick}) must be >= 0")
        if self.val_start_tick <= self.train_end_tick:
            raise ValueError(
                f"Selection val_start_tick ({self.val_start_tick}) must be > "
                f"train_end_tick ({self.train_end_tick})"
            )
        if self.val_end_tick < self.val_start_tick:
            raise ValueError(
                f"Selection val_end_tick ({self.val_end_tick}) must be >= "
                f"val_start_tick ({self.val_start_tick})"
            )
        if self.relative_tolerance < 0.0:
            raise ValueError(
                f"Selection relative_tolerance ({self.relative_tolerance}) must be >= 0.0"
            )
        if not (1 <= len(self.grid) <= 8):
            raise ValueError(f"Selection grid size ({len(self.grid)}) must be between 1 and 8")
        return self


class ReferenceModelConfig(BaseModel):
    """Quarterly-frozen seasonal reference model and holiday suppression config (D-028, M5)."""

    model_config = ConfigDict(extra="forbid")

    refresh_every_days: int = 90
    holiday_window_days: int = 0
    country_calendars: tuple[str, ...] = ("IN", "US")

    @model_validator(mode="after")
    def _validate_reference_model_config(self) -> Self:
        if self.refresh_every_days < 1:
            raise ValueError(
                f"reference_model.refresh_every_days ({self.refresh_every_days}) must be >= 1"
            )
        if self.holiday_window_days < 0:
            raise ValueError(
                f"reference_model.holiday_window_days ({self.holiday_window_days}) must be >= 0"
            )
        if any(not c.strip() for c in self.country_calendars):
            raise ValueError("reference_model.country_calendars entries must be non-empty")
        return self


class DriftConfig(BaseModel):
    """Residual drift detector, cooldown, and frozen-std normalizer config (D-028..D-030, M5)."""

    model_config = ConfigDict(extra="forbid")

    detector: Literal["adwin", "page_hinkley"] = "adwin"
    adwin_delta: float = 0.002
    cooldown_days: int = 14
    severity_override_z: float = 6.0
    baseline_std_window_days: int = 60

    @model_validator(mode="after")
    def _validate_drift_config(self) -> Self:
        if not (0.0 < self.adwin_delta < 1.0):
            raise ValueError(
                f"drift.adwin_delta ({self.adwin_delta}) must satisfy 0.0 < adwin_delta < 1.0"
            )
        if self.cooldown_days < 0:
            raise ValueError(f"drift.cooldown_days ({self.cooldown_days}) must be >= 0")
        if self.severity_override_z <= 0.0:
            raise ValueError(
                f"drift.severity_override_z ({self.severity_override_z}) must be > 0.0"
            )
        if self.baseline_std_window_days < 1:
            raise ValueError(
                f"drift.baseline_std_window_days ({self.baseline_std_window_days}) must be >= 1"
            )
        return self


class ProjectConfig(BaseModel):
    """Root configuration object loaded from configs/project.yaml.

    Paths, data, simulator, evaluation, model, baselines, selection, lightgbm_grid,
    reference_model, and drift sections are strictly typed.
    Other sections are preserved as dicts until their respective milestones.
    """

    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    simulator: SimulatorConfig = Field(default_factory=SimulatorConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    baselines: BaselinesConfig = Field(default_factory=BaselinesConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    lightgbm_grid: tuple[LightGBMConfig, ...] = Field(default=DEFAULT_LIGHTGBM_GRID)

    @field_validator("lightgbm_grid")
    @classmethod
    def validate_lightgbm_grid(cls, v: tuple[LightGBMConfig, ...]) -> tuple[LightGBMConfig, ...]:
        if not (1 <= len(v) <= 8):
            raise ValueError(f"lightgbm_grid must have between 1 and 8 entries, got {len(v)}")
        return v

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
        if self.selection.val_end_tick >= self.evaluation.eval_start_tick:
            raise ValueError(
                f"Selection val_end_tick ({self.selection.val_end_tick}) must be < "
                f"evaluation.eval_start_tick ({self.evaluation.eval_start_tick})"
            )
        if self.selection.train_end_tick < self.model.lag_window:
            raise ValueError(
                f"Selection train_end_tick ({self.selection.train_end_tick}) must be >= "
                f"model.lag_window ({self.model.lag_window})"
            )
        return self

    reference_model: ReferenceModelConfig = Field(default_factory=ReferenceModelConfig)
    drift: DriftConfig = Field(default_factory=DriftConfig)

    # Untyped sections (to be typed in subsequent milestones)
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
