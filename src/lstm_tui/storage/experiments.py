from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from lstm_tui.storage.artifacts import read_manifest


class ExperimentIndex:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (Path.cwd() / "runs" / "experiment_index.sqlite")

    def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    run_id TEXT PRIMARY KEY,
                    run_dir TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    model_kind TEXT NOT NULL,
                    target_columns TEXT NOT NULL,
                    best_epoch INTEGER,
                    val_loss REAL,
                    test_rmse REAL
                )
                """
            )

    def upsert_manifest(self, manifest_path: Path) -> None:
        self.initialize()
        manifest = read_manifest(manifest_path)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    run_id, run_dir, created_at, model_kind, target_columns,
                    best_epoch, val_loss, test_rmse
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    run_dir=excluded.run_dir,
                    created_at=excluded.created_at,
                    model_kind=excluded.model_kind,
                    target_columns=excluded.target_columns,
                    best_epoch=excluded.best_epoch,
                    val_loss=excluded.val_loss,
                    test_rmse=excluded.test_rmse
                """,
                (
                    manifest.run_id,
                    str(manifest.run_dir),
                    manifest.created_at.isoformat(),
                    manifest.model.kind,
                    ",".join(manifest.data_schema.target_columns),
                    manifest.best_epoch,
                    manifest.validation_metrics.get("loss"),
                    manifest.test_metrics.get("rmse"),
                ),
            )

    def rebuild_from_runs(self, runs_dir: Path | None = None) -> None:
        self.initialize()
        root = runs_dir or (Path.cwd() / "runs")
        for manifest_path in root.glob("*/manifest.json"):
            try:
                self.upsert_manifest(manifest_path)
            except Exception:
                continue

    def list_experiments(self, limit: int = 100) -> list[dict[str, Any]]:
        self.initialize()
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM experiments
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
