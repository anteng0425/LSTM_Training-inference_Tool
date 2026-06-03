from __future__ import annotations

import json
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from lstm_tui import __version__
from lstm_tui.types import ExperimentManifest


def project_root() -> Path:
    return Path.cwd()


def safe_run_name(name: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in name.strip())
    return cleaned or "lstm_run"


def create_run_dir(run_name: str, base_dir: Path | None = None) -> Path:
    root = base_dir or (project_root() / "runs")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root / f"{timestamp}_{safe_run_name(run_name)}"
    for child in ("checkpoints", "outputs", "reports"):
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, default=str)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)


def write_manifest(manifest: ExperimentManifest) -> Path:
    path = manifest.run_dir / "manifest.json"
    write_json(path, manifest.model_dump(mode="json"))
    return path


def read_manifest(path: Path) -> ExperimentManifest:
    return ExperimentManifest.model_validate(read_json(path))


def write_training_configs(manifest: ExperimentManifest) -> None:
    write_yaml(
        manifest.run_dir / "config.yaml",
        {
            "schema": manifest.data_schema.model_dump(mode="json"),
            "preprocessing": manifest.preprocessing.model_dump(mode="json"),
            "split": manifest.split.model_dump(mode="json"),
            "model": manifest.model.model_dump(mode="json"),
            "training": manifest.training.model_dump(mode="json"),
        },
    )
    write_json(manifest.run_dir / "schema.json", manifest.data_schema.model_dump(mode="json"))
    write_json(manifest.run_dir / "preprocessing.json", manifest.preprocessing.model_dump(mode="json"))
    write_json(manifest.run_dir / "split_config.json", manifest.split.model_dump(mode="json"))


def package_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "lstm_tui": __version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    try:
        import optuna

        versions["optuna"] = optuna.__version__
    except Exception:
        versions["optuna"] = "unavailable"
    return versions


def append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(message.rstrip() + "\n")
