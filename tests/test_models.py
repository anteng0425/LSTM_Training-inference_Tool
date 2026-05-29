from __future__ import annotations

import torch

from lstm_tui.models.lstm import build_lstm_model
from lstm_tui.types import ModelConfig


def test_lstm_forward_shape():
    model = build_lstm_model(
        ModelConfig(kind="bilstm", hidden_size=16, num_layers=2, dropout=0.1),
        input_size=3,
        target_size=2,
        horizon=4,
    )
    output = model(torch.randn(5, 7, 3))
    assert output.shape == (5, 8)
