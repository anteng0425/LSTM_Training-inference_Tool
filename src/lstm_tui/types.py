from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MissingStrategy = Literal["drop", "ffill", "mean", "median"]
ScalerType = Literal["none", "standard", "minmax", "robust"]
SplitMode = Literal["holdout", "rolling"]
ModelKind = Literal[
    "vanilla_lstm",
    "stacked_lstm",
    "bilstm",
    "seq2seq_lstm",
]
OptimizerName = Literal["adam", "adamw"]
LossName = Literal["mse", "mae", "huber"]
DeviceName = Literal["auto", "cpu", "cuda"]


class DataSchema(BaseModel):
    source_path: Path
    source_hash: str = ""
    time_column: str
    group_column: str | None = None
    feature_columns: list[str]
    target_columns: list[str]
    input_window: int = Field(default=24, ge=1)
    forecast_horizon: int = Field(default=1, ge=1)

    @field_validator("feature_columns", "target_columns")
    @classmethod
    def non_empty_columns(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("At least one column is required.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Columns must not contain duplicates.")
        return cleaned

    @model_validator(mode="after")
    def validate_columns(self) -> DataSchema:
        overlap = set(self.feature_columns) & set(self.target_columns)
        if overlap:
            joined = ", ".join(sorted(overlap))
            raise ValueError(f"Feature and target columns must be separate: {joined}")
        if self.time_column in set(self.feature_columns) | set(self.target_columns):
            raise ValueError("Time column cannot also be a feature or target.")
        return self


class PreprocessConfig(BaseModel):
    missing_strategy: MissingStrategy = "ffill"
    scaler_type: ScalerType = "standard"
    strict_numeric: bool = True


class SplitConfig(BaseModel):
    mode: SplitMode = "holdout"
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    rolling_windows: int = Field(default=3, ge=1)
    min_train_size: int = Field(default=64, ge=1)

    @model_validator(mode="after")
    def validate_ratios(self) -> SplitConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 0.001:
            raise ValueError("Split ratios must sum to 1.0.")
        return self


class ModelConfig(BaseModel):
    kind: ModelKind = "vanilla_lstm"
    hidden_size: int = Field(default=64, ge=4)
    num_layers: int = Field(default=1, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    bidirectional: bool = False

    @model_validator(mode="after")
    def normalize_kind(self) -> ModelConfig:
        if self.kind == "vanilla_lstm":
            self.num_layers = 1
            self.bidirectional = False
        if self.kind == "seq2seq_lstm":
            self.bidirectional = False
        if self.kind == "stacked_lstm" and self.num_layers < 2:
            self.num_layers = 2
        if self.kind == "bilstm":
            self.bidirectional = True
        if self.num_layers == 1:
            self.dropout = 0.0
        return self


class TrainConfig(BaseModel):
    run_name: str = "lstm_run"
    epochs: int = Field(default=20, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    optimizer: OptimizerName = "adam"
    loss: LossName = "mse"
    patience: int = Field(default=8, ge=1)
    seed: int = 42
    device: DeviceName = "auto"
    num_workers: int = Field(default=0, ge=0)


class TuningConfig(BaseModel):
    study_name: str = "lstm_tuning"
    n_trials: int = Field(default=10, ge=1)
    timeout_seconds: int | None = Field(default=None, ge=1)
    direction: Literal["minimize"] = "minimize"
    pruner: Literal["median", "hyperband", "none"] = "median"
    hidden_sizes: list[int] = Field(default_factory=lambda: [32, 64, 96, 128])
    batch_sizes: list[int] = Field(default_factory=lambda: [16, 32, 64])
    min_layers: int = Field(default=1, ge=1)
    max_layers: int = Field(default=3, ge=1)
    max_dropout: float = Field(default=0.35, ge=0.0, lt=1.0)
    min_learning_rate: float = Field(default=1e-4, gt=0.0)
    max_learning_rate: float = Field(default=5e-3, gt=0.0)
    trial_epochs: int = Field(default=12, ge=1)

    @model_validator(mode="after")
    def validate_search_space(self) -> TuningConfig:
        if not self.hidden_sizes:
            raise ValueError("At least one hidden size is required.")
        if not self.batch_sizes:
            raise ValueError("At least one batch size is required.")
        if self.max_layers < self.min_layers:
            raise ValueError("max_layers must be greater than or equal to min_layers.")
        if self.max_learning_rate < self.min_learning_rate:
            raise ValueError("max_learning_rate must be greater than or equal to min_learning_rate.")
        return self


class MetricSnapshot(BaseModel):
    train_loss: float | None = None
    val_loss: float | None = None
    mae: float | None = None
    rmse: float | None = None
    mape: float | None = None
    r2: float | None = None
    direction_accuracy: float | None = None


class TrainingEvent(BaseModel):
    event_type: Literal[
        "started",
        "epoch_started",
        "batch",
        "metric",
        "checkpoint",
        "early_stop",
        "failed",
        "finished",
        "stopped",
    ]
    message: str
    epoch: int | None = None
    total_epochs: int | None = None
    batch: int | None = None
    total_batches: int | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PredictionResult(BaseModel):
    manifest_path: Path
    data_path: Path
    output_path: Path
    rows: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ExperimentManifest(BaseModel):
    run_id: str
    run_dir: Path
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    data_schema: DataSchema
    preprocessing: PreprocessConfig
    split: SplitConfig
    model: ModelConfig
    training: TrainConfig
    data_profile: dict[str, Any] = Field(default_factory=dict)
    package_versions: dict[str, str] = Field(default_factory=dict)
    best_epoch: int | None = None
    best_checkpoint: Path | None = None
    last_checkpoint: Path | None = None
    validation_metrics: dict[str, float] = Field(default_factory=dict)
    test_metrics: dict[str, float] = Field(default_factory=dict)
    baseline_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
