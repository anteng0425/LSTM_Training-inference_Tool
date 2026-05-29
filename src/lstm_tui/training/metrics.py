from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    true = y_true.reshape(len(y_true), -1)
    pred = y_pred.reshape(len(y_pred), -1)
    mae = float(mean_absolute_error(true, pred))
    rmse = float(math.sqrt(np.mean((true - pred) ** 2)))
    denominator = np.maximum(np.abs(true), 1e-8)
    mape = float(np.mean(np.abs((true - pred) / denominator)) * 100.0)
    try:
        r2 = float(r2_score(true, pred))
    except Exception:
        r2 = float("nan")
    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
        "direction_accuracy": direction_accuracy(true, pred),
    }


def direction_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.shape[0] < 2:
        return float("nan")
    true_delta = np.diff(y_true[:, 0])
    pred_delta = np.diff(y_pred[:, 0])
    if true_delta.size == 0:
        return float("nan")
    return float(np.mean(np.sign(true_delta) == np.sign(pred_delta)))
