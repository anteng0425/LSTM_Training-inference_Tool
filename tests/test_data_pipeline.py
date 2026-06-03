from __future__ import annotations

import pandas as pd

from lstm_tui.data.loaders import load_table
from lstm_tui.data.preprocessing import apply_missing_strategy, fit_train_only_scaler
from lstm_tui.data.splits import build_holdout_splits, build_rolling_splits, sort_by_time
from lstm_tui.data.windowing import make_inference_windows, make_supervised_windows
from lstm_tui.types import DataSchema, PreprocessConfig, SplitConfig


def test_split_scaler_and_windows_are_train_only(synthetic_csv):
    schema = DataSchema(
        source_path=synthetic_csv,
        time_column="timestamp",
        feature_columns=["signal", "trend", "seasonal"],
        target_columns=["target"],
        input_window=5,
        forecast_horizon=2,
    )
    df = load_table(synthetic_csv)
    sorted_df = sort_by_time(df, schema.time_column)
    splits = build_holdout_splits(sorted_df, SplitConfig())
    train = apply_missing_strategy(splits.train, schema, PreprocessConfig(missing_strategy="mean"))
    val = apply_missing_strategy(
        splits.val, schema, PreprocessConfig(missing_strategy="mean"), reference_df=train
    )
    scaler = fit_train_only_scaler(train, schema, PreprocessConfig(scaler_type="standard"))

    expected_train_mean = float(pd.to_numeric(train["target"]).mean())
    assert scaler.params["target"]["mean"] == expected_train_mean
    assert len(val) == len(splits.val)

    windows = make_supervised_windows(scaler.transform_frame(train), schema)
    assert windows.x.shape[1:] == (5, 3)
    assert windows.y.shape[1] == 2


def test_rolling_splits_create_walk_forward_windows(synthetic_csv):
    schema = DataSchema(
        source_path=synthetic_csv,
        time_column="timestamp",
        feature_columns=["signal", "trend", "seasonal"],
        target_columns=["target"],
        input_window=5,
        forecast_horizon=1,
    )
    df = sort_by_time(load_table(synthetic_csv), schema.time_column)
    windows = build_rolling_splits(df, SplitConfig(mode="rolling", rolling_windows=3, min_train_size=30))
    assert len(windows) == 3
    assert len(windows[0].train) < len(windows[-1].train)
    assert windows[-1].train["timestamp"].iloc[-1] < windows[-1].val["timestamp"].iloc[0]


def test_grouped_windows_do_not_cross_entity_boundaries(tmp_path):
    frame = pd.DataFrame(
        {
            "timestamp": list(pd.date_range("2024-01-01", periods=6, freq="D").astype(str)) * 2,
            "entity": ["A"] * 6 + ["B"] * 6,
            "feature": [0, 1, 2, 3, 4, 5, 100, 101, 102, 103, 104, 105],
            "target": [10, 11, 12, 13, 14, 15, 200, 201, 202, 203, 204, 205],
        }
    )
    path = tmp_path / "grouped.csv"
    frame.sample(frac=1.0, random_state=7).to_csv(path, index=False)
    schema = DataSchema(
        source_path=path,
        time_column="timestamp",
        group_column="entity",
        feature_columns=["feature"],
        target_columns=["target"],
        input_window=2,
        forecast_horizon=1,
    )
    sorted_frame = sort_by_time(load_table(path), schema.time_column)

    supervised = make_supervised_windows(sorted_frame, schema)
    assert supervised.target_groups is not None
    assert set(supervised.target_groups) == {"A", "B"}
    for window in supervised.x[:, :, 0]:
        assert window.max() < 50 or window.min() > 50

    inference_x, _, inference_groups = make_inference_windows(sorted_frame, schema)
    assert inference_groups is not None
    assert set(inference_groups) == {"A", "B"}
    for window in inference_x[:, :, 0]:
        assert window.max() < 50 or window.min() > 50
