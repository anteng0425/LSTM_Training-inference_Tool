from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from lstm_tui.models.lstm import build_lstm_model
from lstm_tui.types import DataSchema, ModelConfig


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    model_config: ModelConfig,
    schema: DataSchema,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_config.model_dump(mode="json"),
            "schema": schema.model_dump(mode="json"),
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_model_from_checkpoint(
    checkpoint_path: Path,
    input_size: int,
    target_size: int,
    horizon: int,
    map_location: str | torch.device = "cpu",
) -> torch.nn.Module:
    payload = load_checkpoint(checkpoint_path, map_location=map_location)
    model_config = ModelConfig.model_validate(payload["model_config"])
    model = build_lstm_model(model_config, input_size=input_size, target_size=target_size, horizon=horizon)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model
