from __future__ import annotations

from dataclasses import dataclass

from rich.console import Group, RenderableType
from rich.text import Text

from lstm_tui.types import DataSchema, ModelConfig, TrainConfig

WIDTH = 156
HEIGHT = 33

INK = "#d8f3f5"
MUTED = "#8fafb4"
CYAN = "#57d7ff"
GREEN = "#8be75b"
YELLOW = "#f7dc49"
PINK = "#ff69b4"
ORANGE = "#f6b44b"
BLUE = "#6ab7ff"
PURPLE = "#c678dd"
BG = "#050b0d"


@dataclass(slots=True)
class Cell:
    char: str = " "
    style: str = INK


class Canvas:
    def __init__(self, width: int = WIDTH, height: int = HEIGHT) -> None:
        self.width = width
        self.height = height
        self.cells = [[Cell() for _ in range(width)] for _ in range(height)]

    def text(self, x: int, y: int, value: str, style: str = INK) -> None:
        if not (0 <= y < self.height):
            return
        for offset, char in enumerate(value):
            xx = x + offset
            if 0 <= xx < self.width:
                self.cells[y][xx] = Cell(char, style)

    def hline(self, x1: int, x2: int, y: int, style: str = CYAN, char: str = "─") -> None:
        if not (0 <= y < self.height):
            return
        lo, hi = sorted((x1, x2))
        for x in range(max(0, lo), min(self.width - 1, hi) + 1):
            self.cells[y][x] = Cell(char, style)

    def vline(self, x: int, y1: int, y2: int, style: str = CYAN, char: str = "│") -> None:
        if not (0 <= x < self.width):
            return
        lo, hi = sorted((y1, y2))
        for y in range(max(0, lo), min(self.height - 1, hi) + 1):
            self.cells[y][x] = Cell(char, style)

    def box(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        label: str,
        border: str = CYAN,
        fill: str = BG,
    ) -> None:
        self.text(x, y, "┌", border)
        self.hline(x + 1, x + w - 2, y, border)
        self.text(x + w - 1, y, "┐", border)
        self.text(x, y + h - 1, "└", border)
        self.hline(x + 1, x + w - 2, y + h - 1, border)
        self.text(x + w - 1, y + h - 1, "┘", border)
        self.vline(x, y + 1, y + h - 2, border)
        self.vline(x + w - 1, y + 1, y + h - 2, border)
        for yy in range(y + 1, y + h - 1):
            for xx in range(x + 1, x + w - 1):
                if 0 <= xx < self.width and 0 <= yy < self.height:
                    self.cells[yy][xx] = Cell(" ", f"{INK} on {fill}")
        if label:
            self.text(
                x + max(1, (w - len(label)) // 2),
                y + h // 2,
                label[: w - 2],
                f"bold {border} on {fill}",
            )

    def panel(self, x: int, y: int, w: int, h: int, title: str, border: str = CYAN) -> None:
        self.box(x, y, w, h, "", border)
        self.text(x + 2, y, f" {title} ", f"bold {border} on {BG}")

    def arrow_right(self, x: int, y: int, style: str = GREEN) -> None:
        self.text(x, y, "→", f"bold {style}")

    def arrow_left(self, x: int, y: int, style: str = YELLOW) -> None:
        self.text(x, y, "←", f"bold {style}")

    def arrow_down(self, x: int, y: int, style: str = CYAN) -> None:
        self.text(x, y, "↓", f"bold {style}")

    def render(self) -> RenderableType:
        lines: list[Text] = []
        for row in self.cells:
            line = Text()
            for cell in row:
                line.append(cell.char, style=cell.style)
            lines.append(line)
        return Group(*lines)


def _node(c: Canvas, center: int, y: int, label: str, color: str, width: int = 9) -> None:
    c.box(center - width // 2, y, width, 3, label, border=color)


def _connect_right(c: Canvas, centers: list[int], y: int, color: str = GREEN) -> None:
    for left, right in zip(centers, centers[1:], strict=False):
        c.hline(left + 5, right - 5, y, color)
        c.arrow_right(right - 5, y, color)


def _connect_left(c: Canvas, centers: list[int], y: int, color: str = YELLOW) -> None:
    for left, right in zip(centers, centers[1:], strict=False):
        c.hline(left + 5, right - 5, y, color)
        c.arrow_left(left + 5, y, color)


def model_label(kind: str) -> str:
    labels = {
        "vanilla_lstm": "Vanilla LSTM",
        "stacked_lstm": "Stacked LSTM",
        "bilstm": "Bidirectional LSTM",
        "seq2seq_lstm": "Seq2Seq LSTM",
    }
    return labels.get(kind, kind)


def _summary(
    c: Canvas,
    title: str,
    input_window: int,
    feature_count: int,
    hidden_width: int,
    horizon: int,
    training: TrainConfig,
) -> None:
    c.text(56, 1, f"{title} Architecture Preview", f"bold {GREEN}")
    c.text(4, 3, f"input B x {input_window} x {feature_count}", CYAN)
    c.text(29, 3, f"hidden {hidden_width}", ORANGE)
    c.text(48, 3, f"horizon {horizon}", GREEN)
    c.text(64, 3, f"epochs {training.epochs}", MUTED)
    c.text(78, 3, f"batch {training.batch_size}", MUTED)
    c.text(93, 3, f"lr {training.learning_rate:g}", GREEN)


def _time_labels(count: int) -> list[str]:
    if count <= 1:
        return ["t"]
    return [f"t-{count - index - 1}" for index in range(count - 1)] + ["t"]


def _draw_bilstm(
    c: Canvas,
    model: ModelConfig,
    training: TrainConfig,
    input_window: int,
    feature_count: int,
    target_count: int,
    horizon: int,
) -> None:
    c.text(58, 1, "BiLSTM Architecture Preview", f"bold {GREEN}")
    c.panel(2, 3, 111, 28, "BIDIRECTIONAL LSTM ARCHITECTURE")
    c.panel(116, 3, 37, 9, "DIMENSIONS")
    c.panel(116, 14, 37, 9, "LEGEND")
    c.panel(116, 24, 37, 7, "CONFIG")

    rows = [
        (5, "Input sequence", CYAN),
        (9, "Forward LSTM", GREEN),
        (13, "Backward LSTM", YELLOW),
        (17, "Concatenation", CYAN),
        (21, "Hidden repr.", CYAN),
        (25, "Forecast", PINK),
    ]
    for y, label, color in rows:
        c.text(4, y, label, f"bold {color}")

    centers = [30, 40, 50, 60, 70, 80, 90, 100]
    visible_steps = len(centers)
    for center, label in zip(centers, [f"x{i}" for i in range(1, visible_steps + 1)], strict=True):
        _node(c, center, 5, label, CYAN)
        c.arrow_down(center, 8, GREEN)

    for index, center in enumerate(centers, start=1):
        _node(c, center, 9, f"F{index}", GREEN)
        _node(c, center, 13, f"B{index}", YELLOW)
        _node(c, center, 17, "cat", CYAN)
        _node(c, center, 21, f"z{index}", CYAN)
        c.vline(center - 3, 12, 16, GREEN)
        c.arrow_down(center - 3, 16, GREEN)
        c.vline(center + 3, 16, 16, YELLOW)
        c.arrow_down(center + 3, 16, YELLOW)
        c.arrow_down(center, 20, CYAN)

    _connect_right(c, centers, 10, GREEN)
    _connect_left(c, centers, 14, YELLOW)
    c.text(32, 11, f"forward reads x1 -> x{visible_steps}", GREEN)
    c.text(68, 15, f"backward reads x{visible_steps} -> x1", YELLOW)

    c.arrow_down(centers[-1], 24, PINK)
    _node(c, centers[-1], 25, "y+1", PINK)
    c.text(72, 29, f"forecast head reads z{visible_steps}", PINK)

    c.text(119, 5, "Input", CYAN)
    c.text(137, 5, f"B x {input_window} x {feature_count}", INK)
    c.text(119, 7, "Forward hidden", GREEN)
    c.text(141, 7, str(model.hidden_size), INK)
    c.text(119, 9, "Backward hidden", YELLOW)
    c.text(141, 9, str(model.hidden_size), INK)
    c.text(119, 11, "Concat size", CYAN)
    c.text(141, 11, str(model.hidden_size * 2), INK)

    c.text(119, 16, "→  forward direction", GREEN)
    c.text(119, 18, "←  backward direction", YELLOW)
    c.text(119, 20, "cat = [F_t | B_t]", CYAN)
    c.text(119, 22, f"z{visible_steps} -> forecast head", PINK)

    c.text(119, 25, f"window: {input_window}")
    c.text(119, 26, f"features: {feature_count}")
    c.text(119, 27, f"targets: {target_count}")
    c.text(119, 28, f"hidden: {model.hidden_size} x 2")
    c.text(119, 29, f"horizon: {horizon}")
    c.text(119, 30, f"epochs/batch: {training.epochs}/{training.batch_size}")


def _draw_vanilla(
    c: Canvas,
    model: ModelConfig,
    training: TrainConfig,
    input_window: int,
    feature_count: int,
    target_count: int,
    horizon: int,
) -> None:
    _summary(c, "Vanilla LSTM", input_window, feature_count, model.hidden_size, horizon, training)
    c.panel(2, 5, 111, 22, "UNIDIRECTIONAL LSTM ARCHITECTURE")
    c.panel(116, 5, 37, 8, "DIMENSIONS")
    c.panel(116, 15, 37, 8, "LEGEND")
    c.panel(116, 25, 37, 6, "CONFIG")
    c.text(5, 8, "Input window", f"bold {CYAN}")
    c.text(5, 13, "LSTM encoder", f"bold {GREEN}")
    c.text(5, 20, "Forecast", f"bold {PINK}")
    centers = [30, 40, 50, 60, 70, 80, 90, 100]
    for index, center in enumerate(centers, start=1):
        _node(c, center, 8, f"x{index}", CYAN)
        c.arrow_down(center, 11, GREEN)
        _node(c, center, 13, f"H{index}", GREEN)
    _connect_right(c, centers, 14, GREEN)
    c.text(36, 16, "single forward recurrent lane reads history left -> right", GREEN)
    c.arrow_down(centers[-1], 17, PINK)
    _node(c, centers[-1], 20, "y+1", PINK)
    c.text(72, 24, "forecast head reads last state", PINK)

    c.text(119, 7, "Input", CYAN)
    c.text(137, 7, f"B x {input_window} x {feature_count}", INK)
    c.text(119, 9, "Hidden", GREEN)
    c.text(141, 9, str(model.hidden_size), INK)
    c.text(119, 11, "Outputs", PINK)
    c.text(141, 11, str(horizon * target_count), INK)
    c.text(119, 17, "→  forward direction", GREEN)
    c.text(119, 19, "H8 -> forecast head", PINK)
    c.text(119, 26, f"layers: {model.num_layers}")
    c.text(119, 27, f"dropout: {model.dropout:.2f}")
    c.text(119, 28, f"horizon: {horizon}")
    c.text(119, 29, f"epochs/batch: {training.epochs}/{training.batch_size}")


def _draw_stacked(
    c: Canvas,
    model: ModelConfig,
    training: TrainConfig,
    input_window: int,
    feature_count: int,
    target_count: int,
    horizon: int,
) -> None:
    _summary(c, "Stacked LSTM", input_window, feature_count, model.hidden_size, horizon, training)
    c.panel(2, 5, 111, 25, "STACKED LSTM ARCHITECTURE")
    c.panel(116, 5, 37, 8, "DIMENSIONS")
    c.panel(116, 15, 37, 8, "LEGEND")
    c.panel(116, 25, 37, 6, "CONFIG")
    c.text(5, 8, "Input", f"bold {CYAN}")
    centers = [30, 40, 50, 60, 70, 80, 90, 100]
    for index, center in enumerate(centers, start=1):
        _node(c, center, 8, f"x{index}", CYAN)
        c.arrow_down(center, 11, GREEN)

    visible_layers = min(model.num_layers, 3)
    y_rows = [12, 16, 20]
    for layer_index in range(visible_layers):
        y = y_rows[layer_index]
        color = GREEN if layer_index == 0 else BLUE
        c.text(5, y, f"Layer {layer_index + 1}", f"bold {color}")
        for center in centers:
            _node(c, center, y, f"L{layer_index + 1}", color)
            if layer_index + 1 < visible_layers:
                c.arrow_down(center, y + 3, BLUE)
        _connect_right(c, centers, y + 1, color)
    if model.num_layers > 3:
        c.text(35, 24, f"+ {model.num_layers - 3} more recurrent layer(s)", MUTED)
    c.arrow_down(centers[-1], 23, PINK)
    _node(c, centers[-1], 26, "y+1", PINK)
    c.text(72, 28, "forecast head reads top-layer final state", PINK)

    c.text(119, 7, "Input", CYAN)
    c.text(137, 7, f"B x {input_window} x {feature_count}", INK)
    c.text(119, 9, "Hidden", GREEN)
    c.text(141, 9, str(model.hidden_size), INK)
    c.text(119, 11, "Layers", BLUE)
    c.text(141, 11, str(model.num_layers), INK)
    c.text(119, 17, "each row = one recurrent layer", BLUE)
    c.text(119, 19, "top row output feeds head", PINK)
    c.text(119, 26, f"dropout: {model.dropout:.2f}")
    c.text(119, 27, f"targets: {target_count}")
    c.text(119, 28, f"horizon: {horizon}")
    c.text(119, 29, f"epochs/batch: {training.epochs}/{training.batch_size}")


def _draw_seq2seq(
    c: Canvas,
    model: ModelConfig,
    training: TrainConfig,
    input_window: int,
    feature_count: int,
    target_count: int,
    horizon: int,
) -> None:
    _summary(c, "Seq2Seq LSTM", input_window, feature_count, model.hidden_size, horizon, training)
    c.panel(2, 5, 111, 25, "ENCODER DECODER LSTM ARCHITECTURE")
    c.panel(116, 5, 37, 8, "DIMENSIONS")
    c.panel(116, 15, 37, 8, "LEGEND")
    c.panel(116, 25, 37, 6, "CONFIG")
    c.text(5, 8, "Encoder input", f"bold {CYAN}")
    c.text(5, 13, "Encoder", f"bold {GREEN}")
    c.text(5, 18, "Decoder", f"bold {PURPLE}")
    c.text(5, 24, "Forecast", f"bold {PINK}")
    centers = [28, 38, 48, 58, 68, 78, 88, 98]
    for index, center in enumerate(centers, start=1):
        _node(c, center, 8, f"x{index}", CYAN)
        c.arrow_down(center, 11, GREEN)
        _node(c, center, 13, f"E{index}", GREEN)
    _connect_right(c, centers, 14, GREEN)
    c.hline(centers[-1] + 5, 108, 14, ORANGE)
    c.arrow_right(108, 14, ORANGE)
    _node(c, 108, 13, "ctx", ORANGE)
    decoder_centers = [48, 62, 76, 90]
    c.vline(108, 16, 17, PURPLE)
    c.hline(decoder_centers[0], 108, 17, PURPLE)
    c.arrow_down(decoder_centers[0], 17, PURPLE)
    for index, center in enumerate(decoder_centers, start=1):
        label = f"D{index}" if index < 4 else "D..."
        _node(c, center, 18, label, PURPLE)
    _connect_right(c, decoder_centers, 19, PURPLE)
    for index, center in enumerate(decoder_centers, start=1):
        output = f"y+{index}" if index < 4 else "y+H"
        c.arrow_down(center, 21, PINK)
        _node(c, center, 24, output, PINK)

    c.text(119, 7, "Input", CYAN)
    c.text(137, 7, f"B x {input_window} x {feature_count}", INK)
    c.text(119, 9, "Context", ORANGE)
    c.text(141, 9, str(model.hidden_size), INK)
    c.text(119, 11, "Decoder steps", PURPLE)
    c.text(141, 11, str(horizon), INK)
    c.text(119, 17, "encoder compresses history", GREEN)
    c.text(119, 19, "decoder expands horizon", PURPLE)
    c.text(119, 21, "head projects each step", PINK)
    c.text(119, 26, f"targets: {target_count}")
    c.text(119, 27, f"horizon: {horizon}")
    c.text(119, 28, f"layers: {model.num_layers}")
    c.text(119, 29, f"epochs/batch: {training.epochs}/{training.batch_size}")


def model_architecture_renderable(
    schema: DataSchema | None,
    model: ModelConfig,
    training: TrainConfig,
) -> RenderableType:
    input_window = schema.input_window if schema else 8
    feature_count = len(schema.feature_columns) if schema else 3
    target_count = len(schema.target_columns) if schema else 1
    horizon = schema.forecast_horizon if schema else 1

    c = Canvas()
    c.panel(0, 0, WIDTH, HEIGHT, " LIVE ARCHITECTURE PREVIEW ")
    if model.kind == "bilstm":
        _draw_bilstm(c, model, training, input_window, feature_count, target_count, horizon)
    elif model.kind == "stacked_lstm":
        _draw_stacked(c, model, training, input_window, feature_count, target_count, horizon)
    elif model.kind == "seq2seq_lstm":
        _draw_seq2seq(c, model, training, input_window, feature_count, target_count, horizon)
    else:
        _draw_vanilla(c, model, training, input_window, feature_count, target_count, horizon)
    c.text(3, HEIGHT - 2, f"Model: {model_label(model.kind)}", f"bold {ORANGE}")
    return c.render()
