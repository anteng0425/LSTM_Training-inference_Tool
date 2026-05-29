from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any, cast

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Header,
    Input,
    ProgressBar,
    RichLog,
    Select,
    Static,
)

from lstm_tui.data.loaders import load_table, profile_dataframe
from lstm_tui.inference.predictor import predict_file
from lstm_tui.storage.artifacts import read_manifest
from lstm_tui.storage.experiments import ExperimentIndex
from lstm_tui.training.trainer import run_training
from lstm_tui.tui.state import PlatformState
from lstm_tui.tui.widgets import AsciiLogo
from lstm_tui.tuning.tuner import run_tuning
from lstm_tui.types import (
    DataSchema,
    MissingStrategy,
    ModelConfig,
    ModelKind,
    PreprocessConfig,
    ScalerType,
    SplitConfig,
    SplitMode,
    TrainConfig,
    TrainingEvent,
    TuningConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DATA = PROJECT_ROOT / "examples" / "synthetic_series.csv"


def _state(screen: Screen[Any]) -> PlatformState:
    return screen.app.platform_state  # type: ignore[attr-defined]


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _csv_int(value: str) -> list[int]:
    return [int(item) for item in _csv(value)]


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _form_row(label: str, help_text: str, control: Input | Select) -> ComposeResult:
    with Horizontal(classes="form-row"):
        with Vertical(classes="form-copy"):
            yield Static(label, classes="field-label")
            yield Static(help_text, classes="field-help")
        yield control


def _primary_action(label: str, button_id: str) -> ComposeResult:
    with Horizontal(classes="action-row"):
        yield Button(label, id=button_id, variant="primary", classes="primary-action")


class BaseScreen(Screen[None]):
    def compose_header(self, title: str) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(classes="workspace"):
            yield Static(title, classes="title")

    def nav_buttons(self) -> ComposeResult:
        with Horizontal():
            yield Button("Data Lab", id="nav_data")
            yield Button("Schema", id="nav_schema")
            yield Button("Preprocess", id="nav_preprocess")
            yield Button("Split", id="nav_split")
            yield Button("Model", id="nav_model")
            yield Button("Train", id="nav_train")
            yield Button("Evaluate", id="nav_eval")
            yield Button("Inference", id="nav_infer")
            yield Button("Tuning", id="nav_tune")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        target = {
            "nav_data": "data",
            "nav_schema": "schema",
            "nav_preprocess": "preprocess",
            "nav_split": "split",
            "nav_model": "model",
            "nav_train": "train",
            "nav_eval": "eval",
            "nav_infer": "infer",
            "nav_tune": "tune",
            "nav_experiments": "experiments",
            "nav_settings": "settings",
        }.get(event.button.id or "")
        if target:
            self.app.switch_mode(target)


class DashboardScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(classes="workspace"):
            yield AsciiLogo(classes="section logo")
            yield Static(
                "No-code LSTM forecasting platform: data -> schema -> train -> evaluate -> infer.",
                classes="muted",
            )
            with Horizontal(classes="section dashboard-actions"):
                yield Button("Start With Data", id="nav_data", variant="primary")
                yield Button("Experiment Library", id="nav_experiments")
                yield Button("Settings", id="nav_settings")
            yield Static(
                "Recommended flow: Data Lab -> Schema -> Preprocess -> Split -> Model -> Train -> Evaluate -> Inference.",
                classes="section",
            )
        yield Footer()


class DataLabScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(classes="workspace"):
            yield Static("Data Lab", classes="title")
            yield Static("Step 1: confirm the data file path, then press Load Data File.", classes="muted")
            yield from _form_row(
                "Data file path",
                "CSV, XLSX, or Parquet. Example data is prefilled.",
                Input(
                    value=str(EXAMPLE_DATA),
                    placeholder="Path to CSV, XLSX, or Parquet",
                    id="data_path",
                ),
            )
            yield from _primary_action("Load Data File", "load_data")
            yield Static("Column profile", classes="muted")
            yield DataTable(id="profile_table")
            yield Static(id="data_status", classes="section")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#profile_table", DataTable)
        table.add_columns("column", "dtype", "missing", "unique", "numeric")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        super().on_button_pressed(event)
        if event.button.id != "load_data":
            return
        path = _resolve_project_path(self.query_one("#data_path", Input).value)
        try:
            df = load_table(path)
            profile = profile_dataframe(df)
            state = _state(self)
            state.data_path = path
            state.data_profile = profile
            table = self.query_one("#profile_table", DataTable)
            table.clear()
            for column in profile["column_profiles"]:
                table.add_row(
                    column["name"],
                    column["dtype"],
                    str(column["missing"]),
                    str(column["unique"]),
                    "yes" if column["numeric"] else "no",
                )
            self.query_one("#data_status", Static).update(
                f"Loaded {profile['rows']} rows x {profile['columns']} columns."
            )
        except Exception as exc:
            self.query_one("#data_status", Static).update(f"Load failed: {exc}")


class SchemaDesignerScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        state = _state(self)
        path = str(state.data_path or EXAMPLE_DATA)
        yield Header(show_clock=True)
        with VerticalScroll(classes="workspace"):
            yield Static("Schema Designer", classes="title")
            yield Static(
                "Step 2: choose time, feature, and target columns. Comma-separate multiple feature columns.",
                classes="muted",
            )
            yield from _form_row(
                "Data file path",
                "Training source file; usually the Data Lab file.",
                Input(value=path, id="schema_source", placeholder="Data file path"),
            )
            yield from _form_row(
                "Time column",
                "Sort key for time order, such as timestamp or date.",
                Input(value="timestamp", id="time_column", placeholder="Time column"),
            )
            yield from _form_row(
                "Group/entity column",
                "Optional entity id. Leave blank for one series.",
                Input(value="", id="group_column", placeholder="Optional group/entity column"),
            )
            yield from _form_row(
                "Feature columns",
                "Inputs the model can see. Use commas for many.",
                Input(value="signal,trend,seasonal", id="feature_columns", placeholder="Feature columns"),
            )
            yield from _form_row(
                "Target columns",
                "Column or columns to forecast. Comma-separated.",
                Input(value="target", id="target_columns", placeholder="Target columns"),
            )
            yield from _form_row(
                "Input window",
                "Past rows per sample. 8 means previous 8 steps.",
                Input(value="8", id="input_window", placeholder="Input window"),
            )
            yield from _form_row(
                "Forecast horizon",
                "Future steps to predict. 1 means next step.",
                Input(value="1", id="forecast_horizon", placeholder="Forecast horizon"),
            )
            yield from _primary_action("Save Schema", "save_schema")
            yield Static(id="schema_status", classes="section")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        super().on_button_pressed(event)
        if event.button.id != "save_schema":
            return
        try:
            group_value = self.query_one("#group_column", Input).value.strip()
            schema = DataSchema(
                source_path=_resolve_project_path(self.query_one("#schema_source", Input).value),
                time_column=self.query_one("#time_column", Input).value.strip(),
                group_column=group_value or None,
                feature_columns=_csv(self.query_one("#feature_columns", Input).value),
                target_columns=_csv(self.query_one("#target_columns", Input).value),
                input_window=int(self.query_one("#input_window", Input).value),
                forecast_horizon=int(self.query_one("#forecast_horizon", Input).value),
            )
            state = _state(self)
            state.schema = schema
            state.data_path = schema.source_path
            self.query_one("#schema_status", Static).update("Schema saved.")
        except Exception as exc:
            self.query_one("#schema_status", Static).update(f"Schema error: {exc}")


class PreprocessScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(classes="workspace"):
            yield Static("Preprocess Studio", classes="title")
            yield Static("Step 3: choose missing-value handling and scaling. Defaults are safe for the example data.", classes="muted")
            yield from _form_row(
                "Missing-value strategy",
                "How missing cells are handled before windowing.",
                Select(
                    [("Forward/back fill", "ffill"), ("Drop rows", "drop"), ("Train mean", "mean"), ("Train median", "median")],
                    value="ffill",
                    id="missing_strategy",
                ),
            )
            yield from _form_row(
                "Scaler",
                "Numeric normalization fitted on train data only.",
                Select(
                    [("Standard", "standard"), ("MinMax", "minmax"), ("Robust", "robust"), ("None", "none")],
                    value="standard",
                    id="scaler_type",
                ),
            )
            yield from _primary_action("Save Preprocessing", "save_preprocess")
            yield Static(id="preprocess_status", classes="section")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        super().on_button_pressed(event)
        if event.button.id != "save_preprocess":
            return
        state = _state(self)
        state.preprocessing = PreprocessConfig(
            missing_strategy=cast(
                MissingStrategy, str(self.query_one("#missing_strategy", Select).value)
            ),
            scaler_type=cast(ScalerType, str(self.query_one("#scaler_type", Select).value)),
        )
        self.query_one("#preprocess_status", Static).update("Preprocessing saved.")


class SplitScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(classes="workspace"):
            yield Static("Split & Backtest", classes="title")
            yield Static("Step 4: keep holdout defaults for a first run, or choose rolling for walk-forward validation.", classes="muted")
            yield from _form_row(
                "Split mode",
                "Holdout once, or rolling walk-forward windows.",
                Select([("Holdout", "holdout"), ("Rolling", "rolling")], value="holdout", id="split_mode"),
            )
            yield from _form_row(
                "Train ratio",
                "Early time range used to fit model and scalers.",
                Input(value="0.70", id="train_ratio", placeholder="Train ratio"),
            )
            yield from _form_row(
                "Validation ratio",
                "Middle range for model selection and tuning.",
                Input(value="0.15", id="val_ratio", placeholder="Validation ratio"),
            )
            yield from _form_row(
                "Test ratio",
                "Final holdout range for reported metrics.",
                Input(value="0.15", id="test_ratio", placeholder="Test ratio"),
            )
            yield from _form_row(
                "Rolling windows",
                "Walk-forward windows used in Rolling mode.",
                Input(value="3", id="rolling_windows", placeholder="Rolling windows"),
            )
            yield from _primary_action("Save Split", "save_split")
            yield Static(id="split_status", classes="section")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        super().on_button_pressed(event)
        if event.button.id != "save_split":
            return
        try:
            _state(self).split = SplitConfig(
                mode=cast(SplitMode, str(self.query_one("#split_mode", Select).value)),
                train_ratio=float(self.query_one("#train_ratio", Input).value),
                val_ratio=float(self.query_one("#val_ratio", Input).value),
                test_ratio=float(self.query_one("#test_ratio", Input).value),
                rolling_windows=int(self.query_one("#rolling_windows", Input).value),
            )
            self.query_one("#split_status", Static).update("Split saved.")
        except Exception as exc:
            self.query_one("#split_status", Static).update(f"Split error: {exc}")


class ModelForgeScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(classes="workspace"):
            yield Static("Model Forge", classes="title")
            yield Static("Step 5: choose model and training parameters. For first validation, set epochs to 2.", classes="muted")
            yield from _form_row(
                "Model kind",
                "LSTM architecture. Vanilla is safest first.",
                Select(
                    [
                        ("Vanilla LSTM", "vanilla_lstm"),
                        ("Stacked LSTM", "stacked_lstm"),
                        ("Bidirectional LSTM", "bilstm"),
                        ("Seq2Seq LSTM", "seq2seq_lstm"),
                    ],
                    value="vanilla_lstm",
                    id="model_kind",
                ),
            )
            yield from _form_row(
                "Hidden size",
                "LSTM capacity. Larger can learn more, slower.",
                Input(value="64", id="hidden_size", placeholder="Hidden size"),
            )
            yield from _form_row(
                "Layers",
                "Recurrent layers. Start with 1.",
                Input(value="1", id="num_layers", placeholder="Layers"),
            )
            yield from _form_row(
                "Dropout",
                "Regularization. Try 0.1-0.3 for deeper models.",
                Input(value="0.0", id="dropout", placeholder="Dropout"),
            )
            yield from _form_row(
                "Epochs",
                "Training passes. Use 2 for smoke testing.",
                Input(value="20", id="epochs", placeholder="Epochs"),
            )
            yield from _form_row(
                "Batch size",
                "Windows per optimizer step.",
                Input(value="32", id="batch_size", placeholder="Batch size"),
            )
            yield from _form_row(
                "Learning rate",
                "Optimizer step size. 0.001 is a good start.",
                Input(value="0.001", id="learning_rate", placeholder="Learning rate"),
            )
            yield from _form_row(
                "Run name",
                "Name used in the run artifact folder.",
                Input(value="lstm_run", id="run_name", placeholder="Run name"),
            )
            yield from _primary_action("Save Model & Training", "save_model")
            yield Static(id="model_status", classes="section")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        super().on_button_pressed(event)
        if event.button.id != "save_model":
            return
        try:
            state = _state(self)
            state.model = ModelConfig(
                kind=cast(ModelKind, str(self.query_one("#model_kind", Select).value)),
                hidden_size=int(self.query_one("#hidden_size", Input).value),
                num_layers=int(self.query_one("#num_layers", Input).value),
                dropout=float(self.query_one("#dropout", Input).value),
            )
            state.training = TrainConfig(
                run_name=self.query_one("#run_name", Input).value.strip() or "lstm_run",
                epochs=int(self.query_one("#epochs", Input).value),
                batch_size=int(self.query_one("#batch_size", Input).value),
                learning_rate=float(self.query_one("#learning_rate", Input).value),
            )
            self.query_one("#model_status", Static).update("Model and training config saved.")
        except Exception as exc:
            self.query_one("#model_status", Static).update(f"Model config error: {exc}")


class TrainingMonitorScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(classes="workspace"):
            yield Static("Training Monitor", classes="title")
            yield Static("Step 6: press Start Training. Watch logs, progress, checkpoints, and final metrics here.", classes="muted")
            with Horizontal(classes="training-actions"):
                yield Button("Start Training", id="start_training", variant="primary")
                yield Button("Pause Between Epochs", id="pause_training")
                yield Button("Resume", id="resume_training")
                yield Button("Stop", id="stop_training", variant="error")
            yield ProgressBar(total=100, id="train_progress")
            yield Static(id="train_metrics", classes="section")
            yield RichLog(id="train_log", wrap=True, highlight=True)
        yield Footer()

    def on_mount(self) -> None:
        self.event_queue: queue.Queue[TrainingEvent] = queue.Queue()
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.set_interval(0.2, self.poll_events)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        super().on_button_pressed(event)
        if event.button.id == "start_training":
            self.start_training()
        elif event.button.id == "stop_training":
            self.stop_event.set()
        elif event.button.id == "pause_training":
            self.pause_event.set()
            self.query_one("#train_log", RichLog).write("Pause requested; training will pause between epochs.")
        elif event.button.id == "resume_training":
            self.pause_event.clear()
            self.query_one("#train_log", RichLog).write("Training resumed.")

    def start_training(self) -> None:
        state = _state(self)
        schema = state.schema
        if schema is None:
            self.query_one("#train_log", RichLog).write("Schema is required before training.")
            return
        if self.worker and self.worker.is_alive():
            self.query_one("#train_log", RichLog).write("Training is already running.")
            return
        self.stop_event.clear()
        self.pause_event.clear()

        def target() -> None:
            try:
                result = run_training(
                    schema,
                    state.preprocessing,
                    state.split,
                    state.model,
                    state.training,
                    event_sink=self.event_queue,
                    stop_event=self.stop_event,
                    pause_event=self.pause_event,
                )
                state.last_manifest_path = result.manifest_path
            except Exception:
                pass

        self.worker = threading.Thread(target=target, daemon=True)
        self.worker.start()

    def poll_events(self) -> None:
        log = self.query_one("#train_log", RichLog)
        metrics = self.query_one("#train_metrics", Static)
        progress = self.query_one("#train_progress", ProgressBar)
        while True:
            try:
                event = self.event_queue.get_nowait()
            except queue.Empty:
                break
            log.write(f"[{event.event_type}] {event.message}")
            if event.epoch and event.total_epochs:
                progress.update(progress=int(event.epoch / event.total_epochs * 100), total=100)
            if event.metrics:
                metrics.update(" | ".join(f"{key}: {value:.6f}" for key, value in event.metrics.items()))
            if event.event_type == "finished" and event.payload.get("manifest_path"):
                _state(self).last_manifest_path = Path(str(event.payload["manifest_path"]))


class EvaluationScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(classes="workspace"):
            yield Static("Evaluation Room", classes="title")
            yield Static("Step 7: refresh the last completed run to inspect test metrics and baselines.", classes="muted")
            yield Button("Refresh Last Report", id="refresh_eval", variant="primary")
            yield DataTable(id="eval_table")
            yield Static(id="eval_status", classes="section")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#eval_table", DataTable)
        table.add_columns("metric", "value")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        super().on_button_pressed(event)
        if event.button.id != "refresh_eval":
            return
        table = self.query_one("#eval_table", DataTable)
        table.clear()
        manifest_path = _state(self).last_manifest_path
        if not manifest_path:
            self.query_one("#eval_status", Static).update("No completed run yet.")
            return
        manifest = read_manifest(manifest_path)
        for key, value in manifest.test_metrics.items():
            table.add_row(f"test.{key}", f"{value:.6f}")
        for name, metrics in manifest.baseline_metrics.items():
            for key, value in metrics.items():
                table.add_row(f"{name}.{key}", f"{value:.6f}")
        self.query_one("#eval_status", Static).update(f"Report: {manifest_path}")


class InferenceScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(classes="workspace"):
            yield Static("Inference Console", classes="title")
            yield Static("Step 8: leave manifest blank to use the last run, choose data, then export predictions.", classes="muted")
            yield from _form_row(
                "Manifest path",
                "Saved run manifest. Blank uses this session.",
                Input(value="", id="manifest_path", placeholder="Manifest path"),
            )
            yield from _form_row(
                "Data path",
                "Prediction data with the same feature columns.",
                Input(value=str(EXAMPLE_DATA), id="infer_data_path", placeholder="Data path"),
            )
            yield from _form_row(
                "Output CSV path",
                "Optional prediction CSV destination.",
                Input(value="", id="infer_output_path", placeholder="Output CSV path, optional"),
            )
            yield from _primary_action("Run Inference", "run_inference")
            yield Static(id="infer_status", classes="section")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        super().on_button_pressed(event)
        if event.button.id != "run_inference":
            return
        try:
            state = _state(self)
            manifest_value = self.query_one("#manifest_path", Input).value.strip()
            manifest_path = Path(manifest_value) if manifest_value else state.last_manifest_path
            if not manifest_path:
                raise ValueError("Manifest path is required.")
            output_value = self.query_one("#infer_output_path", Input).value.strip()
            result = predict_file(
                manifest_path,
                _resolve_project_path(self.query_one("#infer_data_path", Input).value),
                output_value or None,
            )
            self.query_one("#infer_status", Static).update(
                f"Wrote {result.rows} prediction rows to {result.output_path}"
            )
        except Exception as exc:
            self.query_one("#infer_status", Static).update(f"Inference failed: {exc}")


class TuningLabScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(classes="workspace"):
            yield Static("Tuning Lab", classes="title")
            yield Static("Optional: run Optuna trials after the basic training flow works.", classes="muted")
            yield from _form_row(
                "Number of trials",
                "Optuna configurations to try. Start with 3.",
                Input(value="3", id="n_trials", placeholder="Number of trials"),
            )
            yield from _form_row(
                "Hidden sizes",
                "Candidate hidden sizes. Comma-separated.",
                Input(value="32,64,96,128", id="tune_hidden_sizes", placeholder="Hidden sizes"),
            )
            yield from _form_row(
                "Batch sizes",
                "Candidate batch sizes. Comma-separated.",
                Input(value="16,32,64", id="tune_batch_sizes", placeholder="Batch sizes"),
            )
            yield from _form_row(
                "Minimum layers",
                "Smallest LSTM layer count.",
                Input(value="1", id="tune_min_layers", placeholder="Minimum layers"),
            )
            yield from _form_row(
                "Maximum layers",
                "Largest LSTM layer count.",
                Input(value="3", id="tune_max_layers", placeholder="Maximum layers"),
            )
            yield from _form_row(
                "Maximum dropout",
                "Upper bound for sampled dropout.",
                Input(value="0.35", id="tune_max_dropout", placeholder="Maximum dropout"),
            )
            yield from _form_row(
                "Minimum learning rate",
                "Lower bound for learning-rate search.",
                Input(value="0.0001", id="tune_min_lr", placeholder="Minimum learning rate"),
            )
            yield from _form_row(
                "Maximum learning rate",
                "Upper bound for learning-rate search.",
                Input(value="0.005", id="tune_max_lr", placeholder="Maximum learning rate"),
            )
            yield from _form_row(
                "Trial epoch cap",
                "Max epochs per trial. Lower is faster.",
                Input(value="12", id="tune_trial_epochs", placeholder="Trial epoch cap"),
            )
            yield from _primary_action("Run Optuna Tuning", "run_tuning")
            yield RichLog(id="tuning_log", wrap=True)
        yield Footer()

    def on_mount(self) -> None:
        self.event_queue: queue.Queue[TrainingEvent] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.set_interval(0.2, self.poll_events)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        super().on_button_pressed(event)
        if event.button.id != "run_tuning":
            return
        state = _state(self)
        schema = state.schema
        if schema is None:
            self.query_one("#tuning_log", RichLog).write("Schema is required before tuning.")
            return
        try:
            state.tuning = TuningConfig(
                n_trials=int(self.query_one("#n_trials", Input).value),
                hidden_sizes=_csv_int(self.query_one("#tune_hidden_sizes", Input).value),
                batch_sizes=_csv_int(self.query_one("#tune_batch_sizes", Input).value),
                min_layers=int(self.query_one("#tune_min_layers", Input).value),
                max_layers=int(self.query_one("#tune_max_layers", Input).value),
                max_dropout=float(self.query_one("#tune_max_dropout", Input).value),
                min_learning_rate=float(self.query_one("#tune_min_lr", Input).value),
                max_learning_rate=float(self.query_one("#tune_max_lr", Input).value),
                trial_epochs=int(self.query_one("#tune_trial_epochs", Input).value),
            )
        except Exception as exc:
            self.query_one("#tuning_log", RichLog).write(f"Tuning config error: {exc}")
            return

        def target() -> None:
            try:
                report = run_tuning(
                    schema,
                    state.preprocessing,
                    state.split,
                    state.model,
                    state.training,
                    state.tuning,
                    event_sink=self.event_queue,
                )
                self.event_queue.put(
                    TrainingEvent(
                        event_type="finished",
                        message=f"Tuning finished. Best value: {report.get('best_value')}",
                    )
                )
            except Exception as exc:
                self.event_queue.put(TrainingEvent(event_type="failed", message=str(exc)))

        if not self.worker or not self.worker.is_alive():
            self.worker = threading.Thread(target=target, daemon=True)
            self.worker.start()

    def poll_events(self) -> None:
        log = self.query_one("#tuning_log", RichLog)
        while True:
            try:
                event = self.event_queue.get_nowait()
            except queue.Empty:
                break
            log.write(f"[{event.event_type}] {event.message}")


class ExperimentLibraryScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical(classes="workspace"):
            yield Static("Experiment Library", classes="title")
            yield Static("Browse saved runs from ./runs after training or tuning.", classes="muted")
            yield Button("Refresh Experiments", id="refresh_experiments", variant="primary")
            yield DataTable(id="experiments_table")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#experiments_table", DataTable)
        table.add_columns("run_id", "model", "targets", "best_epoch", "val_loss", "test_rmse", "run_dir")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        super().on_button_pressed(event)
        if event.button.id != "refresh_experiments":
            return
        index = ExperimentIndex()
        index.rebuild_from_runs()
        table = self.query_one("#experiments_table", DataTable)
        table.clear()
        for row in index.list_experiments():
            table.add_row(
                str(row["run_id"]),
                str(row["model_kind"]),
                str(row["target_columns"]),
                str(row["best_epoch"]),
                str(row["val_loss"]),
                str(row["test_rmse"]),
                str(row["run_dir"]),
            )


class SettingsScreen(BaseScreen):
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with VerticalScroll(classes="workspace"):
            yield Static("Settings", classes="title")
            yield Static("Artifact root: ./runs", classes="section")
            yield Static("Ignored local folders: data, runs, models, logs, .venv", classes="section")
            yield Static("Supported Python: 3.12", classes="section")
        yield Footer()
