from __future__ import annotations

from pathlib import Path

from lstm_tui.inference.predictor import predict_file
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
