from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from lstm_tui.types import DataSchema


@dataclass(frozen=True)
class WindowArrays:
    x: np.ndarray
    y: np.ndarray
    target_times: list[str]


def make_supervised_windows(df: pd.DataFrame, schema: DataSchema) -> WindowArrays:
    feature_values = df[schema.feature_columns].astype(float).to_numpy(dtype=np.float32)
    target_values = df[schema.target_columns].astype(float).to_numpy(dtype=np.float32)
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    times: list[str] = []
    limit = len(df) - schema.input_window - schema.forecast_horizon + 1
    if limit <= 0:
        raise ValueError(
            "Not enough rows to create windows. Increase split size or reduce input window/horizon."
        )
    for start in range(limit):
        input_end = start + schema.input_window
        target_end = input_end + schema.forecast_horizon
        x_rows.append(feature_values[start:input_end])
        y_rows.append(target_values[input_end:target_end].reshape(-1))
        times.append(str(df[schema.time_column].iloc[input_end]))
    return WindowArrays(
        x=np.stack(x_rows).astype(np.float32),
        y=np.stack(y_rows).astype(np.float32),
        target_times=times,
    )


def make_inference_windows(df: pd.DataFrame, schema: DataSchema) -> tuple[np.ndarray, list[str]]:
    feature_values = df[schema.feature_columns].astype(float).to_numpy(dtype=np.float32)
    x_rows: list[np.ndarray] = []
    times: list[str] = []
    limit = len(df) - schema.input_window + 1
    if limit <= 0:
        raise ValueError("Not enough rows to create inference windows.")
    for start in range(limit):
        end = start + schema.input_window
        x_rows.append(feature_values[start:end])
        times.append(str(df[schema.time_column].iloc[end - 1]))
    return np.stack(x_rows).astype(np.float32), times


class TimeSeriesWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, windows: WindowArrays) -> None:
        self.x = torch.from_numpy(windows.x)
        self.y = torch.from_numpy(windows.y)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]
