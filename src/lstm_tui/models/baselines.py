from __future__ import annotations

import numpy as np
import pandas as pd

from lstm_tui.data.windowing import WindowArrays
from lstm_tui.types import DataSchema


def baseline_predictions_from_frame(
    df: pd.DataFrame, schema: DataSchema, method: str = "naive"
) -> np.ndarray:
    target_values = df[schema.target_columns].astype(float).to_numpy(dtype=np.float32)
    rows: list[np.ndarray] = []
    limit = len(df) - schema.input_window - schema.forecast_horizon + 1
    if limit <= 0:
        raise ValueError("Not enough rows to create baseline predictions.")
    for start in range(limit):
        input_end = start + schema.input_window
        if method == "moving_average":
            base = target_values[start:input_end].mean(axis=0)
        else:
            base = target_values[input_end - 1]
        forecast = np.tile(base, (schema.forecast_horizon, 1)).reshape(-1)
        rows.append(forecast)
    return np.stack(rows).astype(np.float32)


def align_baseline_to_windows(predictions: np.ndarray, windows: WindowArrays) -> np.ndarray:
    if len(predictions) != len(windows.y):
        raise ValueError("Baseline prediction rows do not match window rows.")
    return predictions
