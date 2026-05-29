from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from lstm_tui.types import DataSchema, PreprocessConfig

EPSILON = 1e-8


def _model_columns(schema: DataSchema) -> list[str]:
    return [*schema.feature_columns, *schema.target_columns]


def validate_schema_columns(df: pd.DataFrame, schema: DataSchema) -> None:
    required = {schema.time_column, *schema.feature_columns, *schema.target_columns}
    if schema.group_column:
        required.add(schema.group_column)
    missing = sorted(column for column in required if column not in df.columns)
    if missing:
        raise ValueError(f"Data is missing required columns: {', '.join(missing)}")


def apply_missing_strategy(
    df: pd.DataFrame,
    schema: DataSchema,
    config: PreprocessConfig,
    reference_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    validate_schema_columns(df, schema)
    result = df.copy()
    numeric_columns = _model_columns(schema)
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if config.strict_numeric and result[numeric_columns].isna().all(axis=None):
        raise ValueError("Selected model columns did not contain numeric values.")
    if config.missing_strategy == "drop":
        result = result.dropna(subset=numeric_columns)
    elif config.missing_strategy == "ffill":
        result[numeric_columns] = result[numeric_columns].ffill().bfill()
    elif config.missing_strategy == "mean":
        reference = result if reference_df is None else reference_df
        result[numeric_columns] = result[numeric_columns].fillna(reference[numeric_columns].mean())
    elif config.missing_strategy == "median":
        reference = result if reference_df is None else reference_df
        result[numeric_columns] = result[numeric_columns].fillna(reference[numeric_columns].median())
    if result[numeric_columns].isna().any(axis=None):
        raise ValueError("Missing values remain after preprocessing.")
    return result.reset_index(drop=True)


@dataclass
class JsonScaler:
    scaler_type: str
    columns: list[str]
    params: dict[str, dict[str, float]]

    @classmethod
    def fit(cls, df: pd.DataFrame, columns: list[str], scaler_type: str) -> JsonScaler:
        params: dict[str, dict[str, float]] = {}
        for column in columns:
            values = df[column].astype(float).to_numpy()
            if scaler_type == "standard":
                params[column] = {
                    "mean": float(np.mean(values)),
                    "scale": float(np.std(values) or 1.0),
                }
            elif scaler_type == "minmax":
                minimum = float(np.min(values))
                maximum = float(np.max(values))
                params[column] = {
                    "min": minimum,
                    "range": float((maximum - minimum) or 1.0),
                }
            elif scaler_type == "robust":
                q1 = float(np.quantile(values, 0.25))
                q3 = float(np.quantile(values, 0.75))
                params[column] = {
                    "median": float(np.median(values)),
                    "iqr": float((q3 - q1) or 1.0),
                }
            else:
                params[column] = {"offset": 0.0, "scale": 1.0}
        return cls(scaler_type=scaler_type, columns=list(columns), params=params)

    def transform_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        for column in self.columns:
            if column not in result.columns:
                continue
            values = result[column].astype(float)
            result[column] = self._transform_values(column, values)
        return result

    def inverse_targets(self, values: np.ndarray, target_columns: list[str], horizon: int) -> np.ndarray:
        reshaped = values.reshape(values.shape[0], horizon, len(target_columns)).copy()
        for index, column in enumerate(target_columns):
            reshaped[:, :, index] = self._inverse_values(column, reshaped[:, :, index])
        return reshaped.reshape(values.shape[0], horizon * len(target_columns))

    def _transform_values(self, column: str, values: Any) -> Any:
        if self.scaler_type == "standard":
            return (values - self.params[column]["mean"]) / (self.params[column]["scale"] + EPSILON)
        if self.scaler_type == "minmax":
            return (values - self.params[column]["min"]) / (self.params[column]["range"] + EPSILON)
        if self.scaler_type == "robust":
            return (values - self.params[column]["median"]) / (self.params[column]["iqr"] + EPSILON)
        return values

    def _inverse_values(self, column: str, values: Any) -> Any:
        if self.scaler_type == "standard":
            return values * (self.params[column]["scale"] + EPSILON) + self.params[column]["mean"]
        if self.scaler_type == "minmax":
            return values * (self.params[column]["range"] + EPSILON) + self.params[column]["min"]
        if self.scaler_type == "robust":
            return values * (self.params[column]["iqr"] + EPSILON) + self.params[column]["median"]
        return values

    def to_dict(self) -> dict[str, Any]:
        return {"scaler_type": self.scaler_type, "columns": self.columns, "params": self.params}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JsonScaler:
        return cls(
            scaler_type=str(data["scaler_type"]),
            columns=[str(item) for item in data["columns"]],
            params={
                str(column): {str(key): float(value) for key, value in params.items()}
                for column, params in dict(data["params"]).items()
            },
        )


def fit_train_only_scaler(
    train_df: pd.DataFrame, schema: DataSchema, config: PreprocessConfig
) -> JsonScaler:
    return JsonScaler.fit(train_df, _model_columns(schema), config.scaler_type)
