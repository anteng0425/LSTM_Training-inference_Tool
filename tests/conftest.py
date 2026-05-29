from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def synthetic_csv(tmp_path: Path) -> Path:
    rows = 80
    timestamp = pd.date_range("2024-01-01", periods=rows, freq="D")
    signal = np.linspace(0.0, 8.0, rows)
    trend = np.linspace(0.0, 4.0, rows)
    seasonal = np.sin(np.arange(rows) / 3.0)
    target = signal * 0.6 + trend * 0.4 + seasonal * 0.2
    frame = pd.DataFrame(
        {
            "timestamp": timestamp.astype(str),
            "signal": signal,
            "trend": trend,
            "seasonal": seasonal,
            "target": target,
        }
    )
    path = tmp_path / "synthetic.csv"
    frame.to_csv(path, index=False)
    return path
