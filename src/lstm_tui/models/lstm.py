from __future__ import annotations

import torch
from torch import nn

from lstm_tui.types import ModelConfig


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        input_size: int,
        target_size: int,
        horizon: int,
        config: ModelConfig,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size
        self.horizon = horizon
        self.config = config
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
            batch_first=True,
        )
        directions = 2 if config.bidirectional else 1
        self.head = nn.Sequential(
            nn.LayerNorm(config.hidden_size * directions),
            nn.Linear(config.hidden_size * directions, horizon * target_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        last = output[:, -1, :]
        return self.head(last)


def build_lstm_model(
    config: ModelConfig, input_size: int, target_size: int, horizon: int
) -> LSTMForecaster:
    normalized = config.model_copy(deep=True)
    if normalized.kind == "bilstm":
        normalized.bidirectional = True
    if normalized.kind == "stacked_lstm" and normalized.num_layers < 2:
        normalized.num_layers = 2
    return LSTMForecaster(input_size=input_size, target_size=target_size, horizon=horizon, config=normalized)
