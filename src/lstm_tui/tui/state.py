from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lstm_tui.types import (
    DataSchema,
    ModelConfig,
    PreprocessConfig,
    SplitConfig,
    TrainConfig,
    TuningConfig,
)


@dataclass
class PlatformState:
    data_path: Path | None = None
    data_profile: dict[str, Any] = field(default_factory=dict)
    data_preview_columns: list[str] = field(default_factory=list)
    data_preview_rows: list[dict[str, Any]] = field(default_factory=list)
    schema: DataSchema | None = None
    preprocessing: PreprocessConfig = field(default_factory=PreprocessConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    last_manifest_path: Path | None = None
