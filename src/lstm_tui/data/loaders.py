from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_SUFFIXES = {".csv", ".xlsx", ".xls", ".parquet"}


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_table(path: str | Path) -> pd.DataFrame:
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Data file does not exist: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"Unsupported file type '{suffix}'. Supported: {allowed}")
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    return pd.read_parquet(file_path)


def profile_dataframe(df: pd.DataFrame, max_preview_rows: int = 12) -> dict[str, Any]:
    columns = []
    row_count = int(len(df))
    for name in df.columns:
        series = df[name]
        missing = int(series.isna().sum())
        columns.append(
            {
                "name": str(name),
                "dtype": str(series.dtype),
                "missing": missing,
                "missing_pct": float(missing / row_count) if row_count else 0.0,
                "unique": int(series.nunique(dropna=True)),
                "numeric": bool(pd.api.types.is_numeric_dtype(series)),
            }
        )
    return {
        "rows": row_count,
        "columns": int(len(df.columns)),
        "column_profiles": columns,
        "preview": df.head(max_preview_rows).astype(object).where(pd.notna(df), "").to_dict("records"),
    }
