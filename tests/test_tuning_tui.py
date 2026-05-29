from __future__ import annotations

from pathlib import Path

from lstm_tui.app import LSTMTuiApp
from lstm_tui.tuning.tuner import run_tuning
from lstm_tui.types import (
    DataSchema,
    ModelConfig,
    PreprocessConfig,
    SplitConfig,
    TrainConfig,
    TuningConfig,
)


def test_tui_modes_are_registered():
    app = LSTMTuiApp()
    assert {"dashboard", "data", "schema", "train", "eval", "infer", "tune"} <= set(app.MODES)


def test_optuna_tuning_runs_two_trials(synthetic_csv: Path, tmp_path: Path):
    schema = DataSchema(
        source_path=synthetic_csv,
        time_column="timestamp",
        feature_columns=["signal", "trend", "seasonal"],
        target_columns=["target"],
        input_window=5,
        forecast_horizon=1,
    )
    report = run_tuning(
        schema,
        PreprocessConfig(),
        SplitConfig(),
        ModelConfig(hidden_size=8, num_layers=1),
        TrainConfig(run_name="tune_pytest", epochs=1, batch_size=16, device="cpu"),
        TuningConfig(study_name="pytest_tuning", n_trials=2, pruner="none"),
        base_run_dir=tmp_path / "runs",
    )
    assert report["best_params"]
    assert len(report["trials"]) == 2
