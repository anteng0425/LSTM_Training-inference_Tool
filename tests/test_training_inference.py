from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from lstm_tui.inference.predictor import predict_file
from lstm_tui.storage.artifacts import read_json
from lstm_tui.training.checkpoint import load_model_from_checkpoint
from lstm_tui.training.trainer import run_training
from lstm_tui.types import DataSchema, ModelConfig, PreprocessConfig, SplitConfig, TrainConfig


def test_training_creates_manifest_and_inference_output(synthetic_csv: Path, tmp_path: Path):
    schema = DataSchema(
        source_path=synthetic_csv,
        time_column="timestamp",
        feature_columns=["signal", "trend", "seasonal"],
        target_columns=["target"],
        input_window=5,
        forecast_horizon=1,
    )
    result = run_training(
        schema,
        PreprocessConfig(missing_strategy="ffill", scaler_type="standard"),
        SplitConfig(),
        ModelConfig(kind="vanilla_lstm", hidden_size=12, num_layers=1),
        TrainConfig(run_name="pytest_run", epochs=2, batch_size=8, patience=3, device="cpu"),
        base_run_dir=tmp_path / "runs",
    )

    assert result.manifest_path.exists()
    assert result.manifest.best_checkpoint is not None
    assert result.manifest.best_checkpoint.exists()
    assert (result.manifest.run_dir / "outputs" / "test_predictions.csv").exists()
    assert "rmse" in result.manifest.test_metrics

    inference = predict_file(
        result.manifest_path,
        synthetic_csv,
        tmp_path / "predictions.csv",
        device_name="cpu",
    )
    assert inference.output_path.exists()
    assert inference.rows > 0

    split_windows = read_json(result.manifest.run_dir / "splits.json")
    assert "window_1" in split_windows
    assert "train" in split_windows["window_1"]


def test_seq2seq_training_checkpoint_and_inference_match_manifest(
    synthetic_csv: Path, tmp_path: Path
):
    schema = DataSchema(
        source_path=synthetic_csv,
        time_column="timestamp",
        feature_columns=["signal", "trend", "seasonal"],
        target_columns=["target"],
        input_window=5,
        forecast_horizon=2,
    )
    result = run_training(
        schema,
        PreprocessConfig(missing_strategy="ffill", scaler_type="standard"),
        SplitConfig(),
        ModelConfig(kind="seq2seq_lstm", hidden_size=8, num_layers=1),
        TrainConfig(run_name="pytest_seq2seq", epochs=1, batch_size=8, patience=3, device="cpu"),
        base_run_dir=tmp_path / "runs",
    )

    assert result.manifest.model.kind == "seq2seq_lstm"
    assert result.manifest.best_checkpoint is not None
    payload = torch.load(result.manifest.best_checkpoint, map_location="cpu", weights_only=True)
    assert payload["model_config"]["kind"] == "seq2seq_lstm"

    loaded_model = load_model_from_checkpoint(
        result.manifest.best_checkpoint,
        input_size=len(schema.feature_columns),
        target_size=len(schema.target_columns),
        horizon=schema.forecast_horizon,
    )
    assert hasattr(loaded_model, "encoder")
    assert hasattr(loaded_model, "decoder")

    inference = predict_file(
        result.manifest_path,
        synthetic_csv,
        tmp_path / "seq2seq_predictions.csv",
        device_name="cpu",
    )
    assert inference.output_path.exists()
    assert inference.rows > 0


def test_grouped_training_and_inference_preserve_entity_column(tmp_path: Path):
    rows: list[dict[str, object]] = []
    for entity, offset in (("A", 0.0), ("B", 100.0)):
        for day in range(40):
            signal = offset + float(day)
            rows.append(
                {
                    "timestamp": str(pd.Timestamp("2024-01-01") + pd.Timedelta(days=day)),
                    "entity": entity,
                    "signal": signal,
                    "trend": float(day) / 10.0,
                    "target": signal * 0.5,
                }
            )
    data_path = tmp_path / "grouped.csv"
    pd.DataFrame(rows).sample(frac=1.0, random_state=3).to_csv(data_path, index=False)
    schema = DataSchema(
        source_path=data_path,
        time_column="timestamp",
        group_column="entity",
        feature_columns=["signal", "trend"],
        target_columns=["target"],
        input_window=4,
        forecast_horizon=1,
    )
    result = run_training(
        schema,
        PreprocessConfig(missing_strategy="ffill", scaler_type="standard"),
        SplitConfig(),
        ModelConfig(kind="vanilla_lstm", hidden_size=8),
        TrainConfig(run_name="pytest_grouped", epochs=1, batch_size=8, patience=3, device="cpu"),
        base_run_dir=tmp_path / "runs",
    )
    test_predictions = pd.read_csv(result.manifest.run_dir / "outputs" / "test_predictions.csv")
    assert "entity" in test_predictions.columns
    assert set(test_predictions["entity"]) <= {"A", "B"}

    inference = predict_file(
        result.manifest_path,
        data_path,
        tmp_path / "grouped_predictions.csv",
        device_name="cpu",
    )
    inference_frame = pd.read_csv(inference.output_path)
    assert "entity" in inference_frame.columns
    assert set(inference_frame["entity"]) == {"A", "B"}
