from __future__ import annotations

import csv
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from lstm_tui.data.loaders import hash_file, load_table, profile_dataframe
from lstm_tui.data.preprocessing import (
    JsonScaler,
    apply_missing_strategy,
    fit_train_only_scaler,
)
from lstm_tui.data.splits import build_splits, describe_split_windows, sort_by_time
from lstm_tui.data.windowing import TimeSeriesWindowDataset, make_supervised_windows
from lstm_tui.models.baselines import baseline_predictions_from_frame
from lstm_tui.models.lstm import build_lstm_model, normalize_model_config
from lstm_tui.storage.artifacts import (
    append_log,
    create_run_dir,
    package_versions,
    write_json,
    write_manifest,
    write_training_configs,
)
from lstm_tui.storage.experiments import ExperimentIndex
from lstm_tui.training.checkpoint import save_checkpoint
from lstm_tui.training.metrics import regression_metrics
from lstm_tui.types import (
    DataSchema,
    ExperimentManifest,
    ModelConfig,
    PreprocessConfig,
    SplitConfig,
    TrainConfig,
    TrainingEvent,
)
from lstm_tui.utils.device import resolve_device
from lstm_tui.utils.seed import set_global_seed

EventSink = queue.Queue[TrainingEvent] | Callable[[TrainingEvent], None] | None


@dataclass
class TrainingRunResult:
    manifest: ExperimentManifest
    manifest_path: Path


def _emit(event_sink: EventSink, event: TrainingEvent, log_path: Path | None = None) -> None:
    if log_path:
        append_log(log_path, f"{event.timestamp.isoformat()} [{event.event_type}] {event.message}")
    if event_sink is None:
        return
    if isinstance(event_sink, queue.Queue):
        event_sink.put(event)
    else:
        event_sink(event)


def _loss_function(name: str) -> nn.Module:
    if name == "mae":
        return nn.L1Loss()
    if name == "huber":
        return nn.SmoothL1Loss()
    return nn.MSELoss()


def _optimizer(name: str, model: nn.Module, config: TrainConfig) -> torch.optim.Optimizer:
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
    return torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)


def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for x_batch, _ in loader:
            output = model(x_batch.to(device)).detach().cpu().numpy()
            predictions.append(output)
    return np.concatenate(predictions, axis=0)


def _evaluate_loss(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            losses.append(float(criterion(model(x_batch), y_batch).item()))
    return float(np.mean(losses)) if losses else float("nan")


def _write_metrics_header(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()


def _append_metrics(path: Path, epoch: int, train_loss: float, val_loss: float) -> None:
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writerow({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})


def _prediction_frame(
    times: list[str],
    groups: list[str] | None,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    schema: DataSchema,
) -> pd.DataFrame:
    data: dict[str, object] = {"target_time": times}
    if schema.group_column and groups is not None:
        data[schema.group_column] = groups
    true = y_true.reshape(len(y_true), schema.forecast_horizon, len(schema.target_columns))
    pred = y_pred.reshape(len(y_pred), schema.forecast_horizon, len(schema.target_columns))
    for horizon_index in range(schema.forecast_horizon):
        for target_index, target_name in enumerate(schema.target_columns):
            label = f"{target_name}_h{horizon_index + 1}"
            data[f"{label}_actual"] = true[:, horizon_index, target_index]
            data[f"{label}_predicted"] = pred[:, horizon_index, target_index]
    return pd.DataFrame(data)


def _prepare_frames(
    df: pd.DataFrame,
    schema: DataSchema,
    preprocess_config: PreprocessConfig,
    split_config: SplitConfig,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    JsonScaler,
    dict[str, dict[str, dict[str, object]]],
]:
    sorted_df = sort_by_time(df, schema.time_column)
    raw_splits, split_windows = build_splits(sorted_df, split_config)
    train_ready = apply_missing_strategy(raw_splits.train, schema, preprocess_config)
    val_ready = apply_missing_strategy(raw_splits.val, schema, preprocess_config, reference_df=train_ready)
    test_ready = apply_missing_strategy(raw_splits.test, schema, preprocess_config, reference_df=train_ready)
    scaler = fit_train_only_scaler(train_ready, schema, preprocess_config)
    train_scaled = scaler.transform_frame(train_ready)
    val_scaled = scaler.transform_frame(val_ready)
    test_scaled = scaler.transform_frame(test_ready)
    split_description = describe_split_windows(split_windows, schema.time_column)
    return train_scaled, val_scaled, test_scaled, scaler, split_description


def run_training(
    schema: DataSchema,
    preprocess_config: PreprocessConfig,
    split_config: SplitConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    *,
    base_run_dir: Path | None = None,
    event_sink: EventSink = None,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
) -> TrainingRunResult:
    set_global_seed(train_config.seed)
    model_config = normalize_model_config(model_config)
    run_dir = create_run_dir(train_config.run_name, base_run_dir)
    log_path = run_dir / "train.log"
    metrics_path = run_dir / "metrics.csv"
    _write_metrics_header(metrics_path)
    _emit(
        event_sink,
        TrainingEvent(
            event_type="started",
            message=f"Training run created at {run_dir}",
            total_epochs=train_config.epochs,
        ),
        log_path,
    )

    try:
        source_path = Path(schema.source_path).expanduser().resolve()
        df = load_table(source_path)
        source_hash = hash_file(source_path)
        schema = schema.model_copy(update={"source_path": source_path, "source_hash": source_hash})
        data_profile = profile_dataframe(df)
        train_df, val_df, test_df, scaler, split_description = _prepare_frames(
            df, schema, preprocess_config, split_config
        )
        write_json(run_dir / "scaler.json", scaler.to_dict())
        write_json(run_dir / "splits.json", split_description)

        train_windows = make_supervised_windows(train_df, schema)
        val_windows = make_supervised_windows(val_df, schema)
        test_windows = make_supervised_windows(test_df, schema)
        train_loader = DataLoader(
            TimeSeriesWindowDataset(train_windows),
            batch_size=train_config.batch_size,
            shuffle=True,
            num_workers=train_config.num_workers,
        )
        val_loader = DataLoader(
            TimeSeriesWindowDataset(val_windows),
            batch_size=train_config.batch_size,
            shuffle=False,
            num_workers=train_config.num_workers,
        )
        test_loader = DataLoader(
            TimeSeriesWindowDataset(test_windows),
            batch_size=train_config.batch_size,
            shuffle=False,
            num_workers=train_config.num_workers,
        )

        device = resolve_device(train_config.device)
        model = build_lstm_model(
            model_config,
            input_size=len(schema.feature_columns),
            target_size=len(schema.target_columns),
            horizon=schema.forecast_horizon,
        ).to(device)
        criterion = _loss_function(train_config.loss)
        optimizer = _optimizer(train_config.optimizer, model, train_config)

        best_val_loss = float("inf")
        best_epoch: int | None = None
        epochs_without_improvement = 0
        best_path = run_dir / "checkpoints" / "best.pt"
        last_path = run_dir / "checkpoints" / "last.pt"

        for epoch in range(1, train_config.epochs + 1):
            if stop_event and stop_event.is_set():
                _emit(
                    event_sink,
                    TrainingEvent(event_type="stopped", message="Training stopped by user.", epoch=epoch),
                    log_path,
                )
                break
            while pause_event and pause_event.is_set():
                if stop_event and stop_event.is_set():
                    break
                time.sleep(0.2)
            if stop_event and stop_event.is_set():
                _emit(
                    event_sink,
                    TrainingEvent(event_type="stopped", message="Training stopped by user.", epoch=epoch),
                    log_path,
                )
                break
            _emit(
                event_sink,
                TrainingEvent(
                    event_type="epoch_started",
                    message=f"Epoch {epoch}/{train_config.epochs}",
                    epoch=epoch,
                    total_epochs=train_config.epochs,
                ),
                log_path,
            )
            model.train()
            batch_losses: list[float] = []
            total_batches = len(train_loader)
            for batch_index, (x_batch, y_batch) in enumerate(train_loader, start=1):
                if stop_event and stop_event.is_set():
                    break
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x_batch), y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                batch_loss = float(loss.item())
                batch_losses.append(batch_loss)
                _emit(
                    event_sink,
                    TrainingEvent(
                        event_type="batch",
                        message=f"Epoch {epoch} batch {batch_index}/{total_batches}: loss={batch_loss:.6f}",
                        epoch=epoch,
                        total_epochs=train_config.epochs,
                        batch=batch_index,
                        total_batches=total_batches,
                        metrics={"batch_loss": batch_loss},
                    ),
                    log_path,
                )
            train_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")
            val_loss = _evaluate_loss(model, val_loader, criterion, device)
            _append_metrics(metrics_path, epoch, train_loss, val_loss)
            save_checkpoint(last_path, model, model_config, schema, epoch, {"val_loss": val_loss})
            _emit(
                event_sink,
                TrainingEvent(
                    event_type="metric",
                    message=f"Epoch {epoch}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}",
                    epoch=epoch,
                    total_epochs=train_config.epochs,
                    metrics={"train_loss": train_loss, "val_loss": val_loss},
                ),
                log_path,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(best_path, model, model_config, schema, epoch, {"val_loss": val_loss})
                _emit(
                    event_sink,
                    TrainingEvent(
                        event_type="checkpoint",
                        message=f"Saved best checkpoint for epoch {epoch}",
                        epoch=epoch,
                        metrics={"val_loss": val_loss},
                    ),
                    log_path,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= train_config.patience:
                    _emit(
                        event_sink,
                        TrainingEvent(
                            event_type="early_stop",
                            message=f"Early stopping at epoch {epoch}",
                            epoch=epoch,
                        ),
                        log_path,
                    )
                    break

        if best_path.exists():
            try:
                payload = torch.load(best_path, map_location=device, weights_only=True)
            except TypeError:
                payload = torch.load(best_path, map_location=device)
            model.load_state_dict(payload["model_state_dict"])
            model.eval()

        scaled_test_pred = _predict(model, test_loader, device)
        raw_test_pred = scaler.inverse_targets(
            scaled_test_pred, schema.target_columns, schema.forecast_horizon
        )
        raw_test_true = scaler.inverse_targets(
            test_windows.y, schema.target_columns, schema.forecast_horizon
        )
        test_metrics = regression_metrics(raw_test_true, raw_test_pred)
        test_predictions = _prediction_frame(
            test_windows.target_times,
            test_windows.target_groups,
            raw_test_true,
            raw_test_pred,
            schema,
        )
        test_predictions.to_csv(run_dir / "outputs" / "test_predictions.csv", index=False)

        baseline_metrics: dict[str, dict[str, float]] = {}
        raw_test_df = scaler.transform_frame(test_df)
        _ = raw_test_df
        unscaled_test_df = test_df
        for baseline_name in ("naive", "moving_average"):
            baseline_pred = baseline_predictions_from_frame(unscaled_test_df, schema, baseline_name)
            baseline_metrics[baseline_name] = regression_metrics(raw_test_true, baseline_pred)

        manifest = ExperimentManifest(
            run_id=run_dir.name,
            run_dir=run_dir.resolve(),
            data_schema=schema,
            preprocessing=preprocess_config,
            split=split_config,
            model=model_config,
            training=train_config,
            data_profile=data_profile,
            package_versions=package_versions(),
            best_epoch=best_epoch,
            best_checkpoint=best_path.resolve() if best_path.exists() else None,
            last_checkpoint=last_path.resolve() if last_path.exists() else None,
            validation_metrics={"loss": best_val_loss},
            test_metrics=test_metrics,
            baseline_metrics=baseline_metrics,
        )
        write_training_configs(manifest)
        manifest_path = write_manifest(manifest)
        write_json(
            run_dir / "reports" / "model_report.json",
            {
                "validation_metrics": manifest.validation_metrics,
                "test_metrics": test_metrics,
                "baseline_metrics": baseline_metrics,
                "split_description": split_description,
            },
        )
        ExperimentIndex().upsert_manifest(manifest_path)
        _emit(
            event_sink,
            TrainingEvent(
                event_type="finished",
                message=f"Training finished. Test RMSE={test_metrics['rmse']:.6f}",
                epoch=best_epoch,
                metrics=test_metrics,
                payload={"manifest_path": str(manifest_path)},
            ),
            log_path,
        )
        return TrainingRunResult(manifest=manifest, manifest_path=manifest_path)
    except Exception as exc:
        _emit(
            event_sink,
            TrainingEvent(event_type="failed", message=str(exc)),
            log_path,
        )
        raise
