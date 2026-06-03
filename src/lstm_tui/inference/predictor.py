from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from lstm_tui.data.loaders import load_table
from lstm_tui.data.preprocessing import JsonScaler, apply_missing_strategy
from lstm_tui.data.splits import sort_by_time
from lstm_tui.data.windowing import make_inference_windows
from lstm_tui.models.lstm import build_lstm_model
from lstm_tui.storage.artifacts import read_json, read_manifest
from lstm_tui.training.checkpoint import load_checkpoint
from lstm_tui.types import PredictionResult
from lstm_tui.utils.device import resolve_device


def _validate_inference_columns(df: pd.DataFrame, manifest_path: Path) -> None:
    manifest = read_manifest(manifest_path)
    required = {manifest.data_schema.time_column, *manifest.data_schema.feature_columns}
    if manifest.data_schema.group_column:
        required.add(manifest.data_schema.group_column)
    missing = sorted(column for column in required if column not in df.columns)
    if missing:
        raise ValueError(f"Inference data is missing required columns: {', '.join(missing)}")


def predict_file(
    manifest_path: str | Path,
    data_path: str | Path,
    output_path: str | Path | None = None,
    device_name: str = "auto",
) -> PredictionResult:
    manifest_file = Path(manifest_path).expanduser().resolve()
    manifest = read_manifest(manifest_file)
    data_file = Path(data_path).expanduser().resolve()
    output_file = (
        Path(output_path).expanduser().resolve()
        if output_path
        else manifest.run_dir / "outputs" / "inference_predictions.csv"
    )
    df = load_table(data_file)
    _validate_inference_columns(df, manifest_file)
    schema = manifest.data_schema
    sorted_df = sort_by_time(df, schema.time_column)
    placeholder_targets = list(schema.target_columns)
    for target in placeholder_targets:
        if target not in sorted_df.columns:
            sorted_df[target] = 0.0
    ready = apply_missing_strategy(sorted_df, schema, manifest.preprocessing)
    scaler = JsonScaler.from_dict(read_json(manifest.run_dir / "scaler.json"))
    scaled = scaler.transform_frame(ready)
    x_values, target_times, target_groups = make_inference_windows(scaled, schema)
    checkpoint_path = manifest.best_checkpoint or manifest.last_checkpoint
    if not checkpoint_path:
        raise ValueError("Manifest does not reference a checkpoint.")
    payload = load_checkpoint(Path(checkpoint_path), map_location="cpu")
    model_config = manifest.model
    model = build_lstm_model(
        model_config,
        input_size=len(schema.feature_columns),
        target_size=len(schema.target_columns),
        horizon=schema.forecast_horizon,
    )
    model.load_state_dict(payload["model_state_dict"])
    device = resolve_device(device_name)
    model.to(device)
    model.eval()
    with torch.inference_mode():
        tensor = torch.from_numpy(x_values).to(device)
        scaled_predictions = model(tensor).detach().cpu().numpy()
    predictions = scaler.inverse_targets(
        scaled_predictions, schema.target_columns, schema.forecast_horizon
    )
    output: dict[str, object] = {"target_time": target_times}
    if schema.group_column and target_groups is not None:
        output[schema.group_column] = target_groups
    shaped = predictions.reshape(len(predictions), schema.forecast_horizon, len(schema.target_columns))
    for horizon_index in range(schema.forecast_horizon):
        for target_index, target_name in enumerate(schema.target_columns):
            output[f"{target_name}_h{horizon_index + 1}_predicted"] = shaped[
                :, horizon_index, target_index
            ]
    output_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output).to_csv(output_file, index=False)
    return PredictionResult(
        manifest_path=manifest_file,
        data_path=data_file,
        output_path=output_file,
        rows=len(predictions),
    )
