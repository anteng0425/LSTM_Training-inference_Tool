from __future__ import annotations

import queue
from pathlib import Path

import optuna

from lstm_tui.models.lstm import normalize_model_config
from lstm_tui.storage.artifacts import create_run_dir, write_json
from lstm_tui.training.trainer import run_training
from lstm_tui.types import (
    DataSchema,
    ModelConfig,
    PreprocessConfig,
    SplitConfig,
    TrainConfig,
    TrainingEvent,
    TuningConfig,
)


def _pruner(config: TuningConfig) -> optuna.pruners.BasePruner:
    if config.pruner == "hyperband":
        return optuna.pruners.HyperbandPruner()
    if config.pruner == "none":
        return optuna.pruners.NopPruner()
    return optuna.pruners.MedianPruner(n_warmup_steps=1)


def run_tuning(
    schema: DataSchema,
    preprocess_config: PreprocessConfig,
    split_config: SplitConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    tuning_config: TuningConfig,
    *,
    event_sink: queue.Queue[TrainingEvent] | None = None,
    base_run_dir: Path | None = None,
) -> dict[str, object]:
    base_model_config = normalize_model_config(model_config)
    tuning_dir = create_run_dir(tuning_config.study_name, base_run_dir)
    storage_url = f"sqlite:///{(tuning_dir / 'study.sqlite').as_posix()}"
    study = optuna.create_study(
        study_name=tuning_config.study_name,
        direction=tuning_config.direction,
        storage=storage_url,
        load_if_exists=True,
        pruner=_pruner(tuning_config),
    )

    def objective(trial: optuna.Trial) -> float:
        model_updates: dict[str, object] = {
            "hidden_size": trial.suggest_categorical(
                "hidden_size", tuning_config.hidden_sizes
            )
        }
        if base_model_config.kind != "vanilla_lstm":
            min_layers = 2 if base_model_config.kind == "stacked_lstm" else tuning_config.min_layers
            max_layers = max(min_layers, tuning_config.max_layers)
            sampled_layers = trial.suggest_int("num_layers", min_layers, max_layers)
            model_updates["num_layers"] = sampled_layers
            model_updates["dropout"] = (
                trial.suggest_float("dropout", 0.0, tuning_config.max_dropout)
                if sampled_layers > 1
                else 0.0
            )
        trial_model = normalize_model_config(
            base_model_config.model_copy(update=model_updates)
        )
        trial_train = train_config.model_copy(
            update={
                "run_name": f"{train_config.run_name}_trial_{trial.number}",
                "learning_rate": trial.suggest_float(
                    "learning_rate",
                    tuning_config.min_learning_rate,
                    tuning_config.max_learning_rate,
                    log=True,
                ),
                "batch_size": trial.suggest_categorical("batch_size", tuning_config.batch_sizes),
                "epochs": min(train_config.epochs, tuning_config.trial_epochs),
            }
        )

        result = run_training(
            schema,
            preprocess_config,
            split_config,
            trial_model,
            trial_train,
            base_run_dir=tuning_dir,
            event_sink=event_sink,
        )
        value = float(result.manifest.validation_metrics["loss"])
        trial.set_user_attr("manifest_path", str(result.manifest_path))
        trial.report(value, step=0)
        if trial.should_prune():
            raise optuna.TrialPruned()
        return value

    study.optimize(
        objective,
        n_trials=tuning_config.n_trials,
        timeout=tuning_config.timeout_seconds,
        show_progress_bar=False,
    )
    output: dict[str, object] = {
        "study_name": study.study_name,
        "storage": storage_url,
        "best_value": study.best_value if study.best_trial else None,
        "best_params": study.best_params if study.best_trial else {},
        "best_trial": study.best_trial.number if study.best_trial else None,
        "trials": [
            {
                "number": trial.number,
                "state": str(trial.state),
                "value": trial.value,
                "params": trial.params,
                "manifest_path": trial.user_attrs.get("manifest_path"),
            }
            for trial in study.trials
        ],
    }
    write_json(tuning_dir / "reports" / "tuning_report.json", output)
    return output
