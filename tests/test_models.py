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


def test_model_kinds_build_matching_backend_architectures():
    vanilla = build_lstm_model(
        ModelConfig(kind="vanilla_lstm", hidden_size=16, num_layers=3, dropout=0.2),
        input_size=3,
        target_size=1,
        horizon=2,
    )
    assert vanilla.config.kind == "vanilla_lstm"
    assert vanilla.config.num_layers == 1
    assert not vanilla.config.bidirectional

    stacked = build_lstm_model(
        ModelConfig(kind="stacked_lstm", hidden_size=16, num_layers=1),
        input_size=3,
        target_size=1,
        horizon=2,
    )
    assert stacked.config.kind == "stacked_lstm"
    assert stacked.lstm.num_layers == 2
    assert not stacked.lstm.bidirectional

    bilstm = build_lstm_model(
        ModelConfig(kind="bilstm", hidden_size=16, num_layers=1),
        input_size=3,
        target_size=1,
        horizon=2,
    )
    assert bilstm.config.kind == "bilstm"
    assert bilstm.lstm.bidirectional

    seq2seq = build_lstm_model(
        ModelConfig(kind="seq2seq_lstm", hidden_size=16, num_layers=1),
        input_size=3,
        target_size=1,
        horizon=2,
    )
    assert seq2seq.config.kind == "seq2seq_lstm"
    assert hasattr(seq2seq, "encoder")
    assert hasattr(seq2seq, "decoder")


def test_seq2seq_lstm_uses_encoder_decoder_and_forward_shape():
    model = build_lstm_model(
        ModelConfig(kind="seq2seq_lstm", hidden_size=16, num_layers=2, dropout=0.1),
        input_size=3,
        target_size=2,
        horizon=4,
    )
    assert hasattr(model, "encoder")
    assert hasattr(model, "decoder")
    output = model(torch.randn(5, 7, 3))
    assert output.shape == (5, 8)
