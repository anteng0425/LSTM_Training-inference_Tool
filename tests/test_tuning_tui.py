from __future__ import annotations

import asyncio
import html
from pathlib import Path

from textual.containers import ScrollableContainer
from textual.widgets import DataTable, Input, ProgressBar, Select

from lstm_tui.app import LSTMTuiApp
from lstm_tui.tuning.tuner import run_tuning
from lstm_tui.types import (
    DataSchema,
    ModelConfig,
    PreprocessConfig,
    SplitConfig,
    TrainConfig,
    TrainingEvent,
    TuningConfig,
)


def test_tui_modes_are_registered():
    app = LSTMTuiApp()
    assert {"dashboard", "data", "schema", "train", "eval", "infer", "tune"} <= set(app.MODES)


def test_data_lab_load_refreshes_schema_defaults_and_preview(tmp_path: Path):
    custom_csv = tmp_path / "market.csv"
    rows = ["Date,OpenP,HighP,LowP,CloseP"]
    rows.extend(
        f"202401{day:02d},{float(day):.1f},{float(day + 1):.1f},{float(day - 1):.1f},{float(day) + 0.5:.1f}"
        for day in range(1, 41)
    )
    custom_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    async def run_flow() -> None:
        app = LSTMTuiApp()
        async with app.run_test(size=(206, 56)) as pilot:
            await pilot.press("2")
            await pilot.pause(0.1)
            await pilot.press("1")
            await pilot.pause(0.1)

            await pilot.click("#clear_data_path")
            await pilot.pause(0.1)
            assert app.screen.query_one("#data_path", Input).value == ""

            app.screen.query_one("#data_path", Input).value = str(custom_csv)
            await pilot.click("#load_data")
            await pilot.pause(0.3)

            preview = app.screen.query_one("#preview_table", DataTable)
            assert app.platform_state.data_path == custom_csv.resolve()
            assert len(preview.rows) == 40
            assert preview.max_scroll_y > 0

            await pilot.press("2")
            await pilot.pause(0.3)

            assert app.screen.query_one("#schema_source", Input).value == str(custom_csv.resolve())
            assert app.screen.query_one("#time_column", Input).value == "Date"
            assert app.screen.query_one("#feature_columns", Input).value == "OpenP,HighP,LowP"
            assert app.screen.query_one("#target_columns", Input).value == "CloseP"

    asyncio.run(run_flow())


def test_model_forge_renders_architecture_preview():
    async def run_flow() -> None:
        app = LSTMTuiApp()
        async with app.run_test(size=(206, 56)) as pilot:
            await pilot.press("5")
            await pilot.pause(0.3)
            svg = app.export_screenshot(title="model forge architecture test", simplify=True)
            text = html.unescape(svg).replace("\xa0", " ")
            assert "Architecture Preview" in text
            assert "LIVE ARCHITECTURE PREVIEW" in text
            assert "UNIDIRECTIONAL LSTM ARCHITECTURE" in text
            assert "LSTM encoder" in text
            assert "H8 -> forecast head" in text

    asyncio.run(run_flow())


def test_model_forge_architecture_changes_by_model_kind():
    async def run_flow() -> None:
        app = LSTMTuiApp()
        async with app.run_test(size=(206, 56)) as pilot:
            await pilot.press("5")
            await pilot.pause(0.3)
            model_kind = app.screen.query_one("#model_kind", Select)
            layers = app.screen.query_one("#num_layers", Input)

            model_kind.value = "stacked_lstm"
            layers.value = "3"
            await pilot.pause(0.3)
            assert app.platform_state.model.kind == "stacked_lstm"
            assert app.platform_state.model.num_layers == 3
            stacked = html.unescape(
                app.export_screenshot(title="stacked architecture", simplify=True)
            ).replace("\xa0", " ")
            assert "STACKED LSTM ARCHITECTURE" in stacked
            assert "Layer 1" in stacked
            assert "Layer 2" in stacked
            assert "Layer 3" in stacked
            assert "Save Model" not in stacked
            assert "Auto-applied" in stacked

            model_kind.value = "bilstm"
            await pilot.pause(0.3)
            assert app.platform_state.model.kind == "bilstm"
            assert app.platform_state.model.bidirectional
            bidirectional = html.unescape(
                app.export_screenshot(title="bilstm architecture", simplify=True)
            ).replace("\xa0", " ")
            assert "BIDIRECTIONAL LSTM ARCHITECTURE" in bidirectional
            assert "Forward LSTM" in bidirectional
            assert "Backward LSTM" in bidirectional
            assert "Backward hidden" in bidirectional

            model_kind.value = "seq2seq_lstm"
            await pilot.pause(0.3)
            assert app.platform_state.model.kind == "seq2seq_lstm"
            seq2seq = html.unescape(
                app.export_screenshot(title="seq2seq architecture", simplify=True)
            ).replace("\xa0", " ")
            assert "ENCODER DECODER LSTM ARCHITECTURE" in seq2seq
            assert "Encoder" in seq2seq
            assert "Decoder" in seq2seq
            assert "decoder expands horizon" in seq2seq

    asyncio.run(run_flow())


def test_training_finished_event_sets_progress_to_complete():
    async def run_flow() -> None:
        app = LSTMTuiApp()
        async with app.run_test(size=(120, 34)) as pilot:
            await pilot.press("6")
            await pilot.pause(0.2)
            progress = app.screen.query_one("#train_progress", ProgressBar)
            assert progress.size.width >= 110
            app.screen.event_queue.put(
                TrainingEvent(
                    event_type="finished",
                    message="Training finished.",
                    metrics={"rmse": 1.0},
                )
            )
            await pilot.pause(0.3)
            assert progress.progress == 100
            assert progress.percentage == 1.0

    asyncio.run(run_flow())


def test_model_architecture_preview_scrolls_when_content_is_tall():
    async def run_flow() -> None:
        app = LSTMTuiApp()
        async with app.run_test(size=(120, 31)) as pilot:
            await pilot.press("5")
            await pilot.pause(0.3)
            app.screen.query_one("#model_kind", Select).value = "stacked_lstm"
            app.screen.query_one("#num_layers", Input).value = "12"
            await pilot.pause(0.3)
            scroll = app.screen.query_one(".architecture-scroll", ScrollableContainer)
            assert scroll.show_vertical_scrollbar
            assert scroll.max_scroll_y > 0

    asyncio.run(run_flow())


def test_optuna_tuning_runs_two_trials(synthetic_csv: Path, tmp_path: Path):
    schema = DataSchema(
        source_path=synthetic_csv,
        time_column="timestamp",
        feature_columns=["signal", "trend", "seasonal"],
        target_columns=["target"],
        input_window=5,
        forecast_horizon=1,
    )
    report = run_tuning(
        schema,
        PreprocessConfig(),
        SplitConfig(),
        ModelConfig(hidden_size=8, num_layers=1),
        TrainConfig(run_name="tune_pytest", epochs=1, batch_size=16, device="cpu"),
        TuningConfig(study_name="pytest_tuning", n_trials=2, pruner="none"),
        base_run_dir=tmp_path / "runs",
    )
    assert report["best_params"]
    assert "num_layers" not in report["best_params"]
    assert "dropout" not in report["best_params"]
    assert len(report["trials"]) == 2
