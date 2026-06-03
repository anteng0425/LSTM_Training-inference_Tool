from __future__ import annotations

from collections.abc import Iterator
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
    target_groups: list[str] | None = None


def _iter_series_frames(df: pd.DataFrame, schema: DataSchema) -> Iterator[tuple[str | None, pd.DataFrame]]:
    if schema.group_column:
        for group_value, group_df in df.groupby(schema.group_column, sort=False):
            yield str(group_value), group_df.sort_values(schema.time_column).reset_index(drop=True)
    else:
        yield None, df.sort_values(schema.time_column).reset_index(drop=True)


def make_supervised_windows(df: pd.DataFrame, schema: DataSchema) -> WindowArrays:
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    times: list[str] = []
    groups: list[str] = []
    for group_value, series_df in _iter_series_frames(df, schema):
        _append_supervised_series(series_df, schema, x_rows, y_rows, times, groups, group_value)
    if not x_rows:
        raise ValueError(
            "Not enough rows to create windows. Increase split size or reduce input window/horizon."
        )
    return WindowArrays(
        x=np.stack(x_rows).astype(np.float32),
        y=np.stack(y_rows).astype(np.float32),
        target_times=times,
        target_groups=groups if schema.group_column else None,
    )


def _append_supervised_series(
    df: pd.DataFrame,
    schema: DataSchema,
    x_rows: list[np.ndarray],
    y_rows: list[np.ndarray],
    times: list[str],
    groups: list[str],
    group_value: str | None,
) -> None:
    feature_values = df[schema.feature_columns].astype(float).to_numpy(dtype=np.float32)
    target_values = df[schema.target_columns].astype(float).to_numpy(dtype=np.float32)
    limit = len(df) - schema.input_window - schema.forecast_horizon + 1
    for start in range(limit):
        input_end = start + schema.input_window
        target_end = input_end + schema.forecast_horizon
        x_rows.append(feature_values[start:input_end])
        y_rows.append(target_values[input_end:target_end].reshape(-1))
        times.append(str(df[schema.time_column].iloc[input_end]))
        if group_value is not None:
            groups.append(group_value)


def make_inference_windows(df: pd.DataFrame, schema: DataSchema) -> tuple[np.ndarray, list[str], list[str] | None]:
    x_rows: list[np.ndarray] = []
    times: list[str] = []
    groups: list[str] = []
    for group_value, series_df in _iter_series_frames(df, schema):
        _append_inference_series(series_df, schema, x_rows, times, groups, group_value)
    if not x_rows:
        raise ValueError("Not enough rows to create inference windows.")
    return np.stack(x_rows).astype(np.float32), times, groups if schema.group_column else None


def _append_inference_series(
    df: pd.DataFrame,
    schema: DataSchema,
    x_rows: list[np.ndarray],
    times: list[str],
    groups: list[str],
    group_value: str | None,
) -> None:
    feature_values = df[schema.feature_columns].astype(float).to_numpy(dtype=np.float32)
    limit = len(df) - schema.input_window + 1
    for start in range(limit):
        end = start + schema.input_window
        x_rows.append(feature_values[start:end])
        times.append(str(df[schema.time_column].iloc[end - 1]))
        if group_value is not None:
            groups.append(group_value)


class TimeSeriesWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, windows: WindowArrays) -> None:
        self.x = torch.from_numpy(windows.x)
        self.y = torch.from_numpy(windows.y)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]
