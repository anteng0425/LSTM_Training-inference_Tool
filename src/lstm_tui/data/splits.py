from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from lstm_tui.types import SplitConfig


@dataclass(frozen=True)
class SplitFrames:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def sort_by_time(df: pd.DataFrame, time_column: str) -> pd.DataFrame:
    if time_column not in df.columns:
        raise ValueError(f"Time column not found: {time_column}")
    sorted_df = df.copy()
    sorted_df[time_column] = pd.to_datetime(sorted_df[time_column], errors="coerce")
    if sorted_df[time_column].isna().any():
        raise ValueError(f"Time column contains values that cannot be parsed: {time_column}")
    return sorted_df.sort_values(time_column).reset_index(drop=True)


def build_holdout_splits(df: pd.DataFrame, config: SplitConfig) -> SplitFrames:
    row_count = len(df)
    train_end = int(row_count * config.train_ratio)
    val_end = train_end + int(row_count * config.val_ratio)
    if train_end <= 0 or val_end <= train_end or val_end >= row_count:
        raise ValueError("Not enough rows for the requested train/val/test split.")
    return SplitFrames(
        train=df.iloc[:train_end].reset_index(drop=True),
        val=df.iloc[train_end:val_end].reset_index(drop=True),
        test=df.iloc[val_end:].reset_index(drop=True),
    )


def build_rolling_splits(df: pd.DataFrame, config: SplitConfig) -> list[SplitFrames]:
    row_count = len(df)
    val_size = max(1, int(row_count * config.val_ratio))
    test_size = max(1, int(row_count * config.test_ratio))
    max_train_end = row_count - val_size - test_size
    if max_train_end <= config.min_train_size:
        return [build_holdout_splits(df, config)]
    if config.rolling_windows == 1:
        train_ends = [max_train_end]
    else:
        step = max(1, (max_train_end - config.min_train_size) // (config.rolling_windows - 1))
        train_ends = list(range(config.min_train_size, max_train_end + 1, step))
        if train_ends[-1] != max_train_end:
            train_ends.append(max_train_end)
        train_ends = train_ends[-config.rolling_windows :]
    windows: list[SplitFrames] = []
    for train_end in train_ends:
        val_end = train_end + val_size
        test_end = min(row_count, val_end + test_size)
        if test_end <= val_end:
            continue
        windows.append(
            SplitFrames(
                train=df.iloc[:train_end].reset_index(drop=True),
                val=df.iloc[train_end:val_end].reset_index(drop=True),
                test=df.iloc[val_end:test_end].reset_index(drop=True),
            )
        )
    if not windows:
        raise ValueError("Unable to create rolling splits for the provided data.")
    return windows


def build_splits(df: pd.DataFrame, config: SplitConfig) -> tuple[SplitFrames, list[SplitFrames]]:
    if config.mode == "rolling":
        windows = build_rolling_splits(df, config)
        return windows[-1], windows
    holdout = build_holdout_splits(df, config)
    return holdout, [holdout]


def describe_splits(frames: SplitFrames, time_column: str) -> dict[str, dict[str, object]]:
    output: dict[str, dict[str, object]] = {}
    for name in ("train", "val", "test"):
        frame = getattr(frames, name)
        output[name] = {
            "rows": int(len(frame)),
            "start": str(frame[time_column].iloc[0]) if len(frame) else None,
            "end": str(frame[time_column].iloc[-1]) if len(frame) else None,
        }
    return output


def describe_split_windows(
    windows: list[SplitFrames], time_column: str
) -> dict[str, dict[str, dict[str, object]]]:
    return {
        f"window_{index + 1}": describe_splits(frames, time_column)
        for index, frames in enumerate(windows)
    }
