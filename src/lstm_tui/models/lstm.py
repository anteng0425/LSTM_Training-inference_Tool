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


class Seq2SeqLSTMForecaster(nn.Module):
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
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=config.hidden_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            nn.Linear(config.hidden_size, target_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, cell) = self.encoder(x)
        decoder_input = hidden[-1].unsqueeze(1).repeat(1, self.horizon, 1)
        decoded, _ = self.decoder(decoder_input, (hidden, cell))
        predictions = self.head(decoded)
        return predictions.reshape(x.size(0), self.horizon * self.target_size)


def normalize_model_config(config: ModelConfig) -> ModelConfig:
    return ModelConfig.model_validate(config.model_dump())


def build_lstm_model(
    config: ModelConfig, input_size: int, target_size: int, horizon: int
) -> LSTMForecaster | Seq2SeqLSTMForecaster:
    normalized = normalize_model_config(config)
    if normalized.kind == "seq2seq_lstm":
        return Seq2SeqLSTMForecaster(
            input_size=input_size,
            target_size=target_size,
            horizon=horizon,
            config=normalized,
        )
    return LSTMForecaster(input_size=input_size, target_size=target_size, horizon=horizon, config=normalized)
