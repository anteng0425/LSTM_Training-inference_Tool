from __future__ import annotations

from textual.app import App

from lstm_tui.tui.screens import (
    DashboardScreen,
    DataLabScreen,
    EvaluationScreen,
    ExperimentLibraryScreen,
    InferenceScreen,
    ModelForgeScreen,
    PreprocessScreen,
    SchemaDesignerScreen,
    SettingsScreen,
    SplitScreen,
    TrainingMonitorScreen,
    TuningLabScreen,
)
from lstm_tui.tui.state import PlatformState


class LSTMTuiApp(App[None]):
    CSS = """
    Screen {
        background: #071013;
        color: #d8f3f5;
    }

    Header {
        background: #092327;
        color: #75f0ff;
    }

    Footer {
        background: #092327;
        color: #b9d8dc;
    }

    .workspace {
        width: 100%;
        height: 1fr;
        padding: 0 1;
    }

    .section {
        border: solid #1f4f56;
        padding: 0 1;
        margin: 0 0 1 0;
    }

    .logo {
        height: 13;
        padding: 0 1;
        margin: 0 0 1 0;
        content-align: center middle;
    }

    .dashboard-actions {
        height: 5;
        margin: 0 0 1 0;
        padding: 0 1;
        align: center middle;
    }

    .dashboard-actions Button {
        width: 1fr;
        min-width: 13;
        height: 3;
        margin: 0 1 0 0;
        content-align: center middle;
        text-align: center;
    }

    .training-actions {
        height: 5;
        margin: 0 0 1 0;
        align: center middle;
    }

    .training-actions Button {
        width: 1fr;
        min-width: 11;
        height: 3;
        content-align: center middle;
        text-align: center;
    }

    .title {
        text-style: bold;
        color: #75f0ff;
    }

    .muted {
        color: #8fafb4;
    }

    .data-lab-grid {
        width: 100%;
        height: 1fr;
        margin: 1 0 1 0;
    }

    .data-panel {
        height: 1fr;
    }

    .profile-panel {
        width: 52;
        margin: 0 1 0 0;
    }

    .preview-panel {
        width: 1fr;
    }

    .panel-title {
        color: #75f0ff;
        text-style: bold;
        height: 1;
    }

    .panel-help {
        color: #8fafb4;
        height: 1;
    }

    .model-forge-layout {
        width: 100%;
        height: 1fr;
    }

    .model-config-panel {
        width: 42;
        height: 1fr;
        margin: 0 1 0 0;
    }

    .architecture-panel {
        width: 1fr;
        height: 1fr;
    }

    .architecture-diagram {
        width: 156;
        height: 33;
        color: #d8f3f5;
        background: #050b0d;
        padding: 0;
    }

    .architecture-scroll {
        height: 1fr;
        overflow-x: scroll;
        overflow-y: scroll;
        scrollbar-size: 1 1;
        scrollbar-gutter: stable;
    }

    .model-status {
        height: 3;
        margin: 0 0 1 0;
    }

    .form-row {
        height: 3;
        margin: 0 0 1 0;
    }

    .form-workspace {
        align-horizontal: center;
    }

    .form-workspace .form-row {
        width: 180;
    }

    .form-workspace .form-copy {
        width: 58;
    }

    .form-workspace .action-row {
        width: 180;
        margin: 0 0 1 0;
        align: center middle;
    }

    .form-workspace .section {
        width: 180;
    }

    .form-workspace RichLog {
        width: 180;
        height: 1fr;
    }

    .form-copy {
        width: 20;
        height: 3;
        padding: 0 1 0 0;
    }

    .field-label {
        color: #75f0ff;
        text-style: bold;
        margin: 0;
        height: 1;
    }

    .field-help {
        color: #8fafb4;
        margin: 0;
        height: 2;
    }

    .action-row {
        height: 3;
        margin: 0 0 1 36;
    }

    .primary-action {
        width: 28;
        height: 3;
        content-align: center middle;
        text-align: center;
    }

    .path-control {
        width: 1fr;
        height: 3;
    }

    .path-control Input {
        width: 1fr;
    }

    .clear-button {
        width: 10;
        min-width: 8;
        height: 3;
        margin: 0 0 0 1;
        content-align: center middle;
        text-align: center;
    }

    Button {
        margin: 0 1 0 0;
        min-width: 12;
        content-align: center middle;
        text-align: center;
    }

    Input, Select {
        width: 1fr;
        height: 3;
        padding: 0 1;
        margin-bottom: 0;
    }

    DataTable {
        width: 100%;
        height: 1fr;
        border: solid #1f4f56;
        scrollbar-size: 1 1;
        scrollbar-gutter: stable;
    }

    RichLog {
        height: 12;
        border: solid #1f4f56;
        background: #050b0d;
    }

    ProgressBar {
        width: 100%;
        margin: 1 0;
    }

    #train_progress Bar {
        width: 1fr;
    }
    """
    BINDINGS = [
        ("d", "switch_mode('dashboard')", "Dashboard"),
        ("1", "switch_mode('data')", "Data"),
        ("2", "switch_mode('schema')", "Schema"),
        ("3", "switch_mode('preprocess')", "Prep"),
        ("4", "switch_mode('split')", "Split"),
        ("5", "switch_mode('model')", "Model"),
        ("6", "switch_mode('train')", "Train"),
        ("7", "switch_mode('eval')", "Eval"),
        ("8", "switch_mode('infer')", "Infer"),
        ("9", "switch_mode('tune')", "Tune"),
        ("e", "switch_mode('experiments')", "Runs"),
        ("s", "switch_mode('settings')", "Settings"),
        ("q", "quit", "Quit"),
    ]
    MODES = {
        "dashboard": DashboardScreen,
        "data": DataLabScreen,
        "schema": SchemaDesignerScreen,
        "preprocess": PreprocessScreen,
        "split": SplitScreen,
        "model": ModelForgeScreen,
        "train": TrainingMonitorScreen,
        "eval": EvaluationScreen,
        "infer": InferenceScreen,
        "tune": TuningLabScreen,
        "experiments": ExperimentLibraryScreen,
        "settings": SettingsScreen,
    }

    def __init__(self) -> None:
        super().__init__()
        self.platform_state = PlatformState()

    def switch_mode(self, mode: str):
        mount = super().switch_mode(mode)
        self.call_after_refresh(self.refresh_active_screen)
        return mount

    def refresh_active_screen(self) -> None:
        refresher = getattr(self.screen, "refresh_from_state", None)
        if callable(refresher):
            refresher()

    def on_mount(self) -> None:
        self.switch_mode("dashboard")


def main() -> None:
    LSTMTuiApp().run()
