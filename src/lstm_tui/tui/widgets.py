from __future__ import annotations

from rich.align import Align
from rich.text import Text
from textual.widgets import Static

LOGO = r"""
██╗     ███████╗████████╗███╗   ███╗    ████████╗██╗   ██╗██╗
██║     ██╔════╝╚══██╔══╝████╗ ████║    ╚══██╔══╝██║   ██║██║
██║     ███████╗   ██║   ██╔████╔██║       ██║   ██║   ██║██║
██║     ╚════██║   ██║   ██║╚██╔╝██║       ██║   ██║   ██║██║
███████╗███████║   ██║   ██║ ╚═╝ ██║       ██║   ╚██████╔╝██║
╚══════╝╚══════╝   ╚═╝   ╚═╝     ╚═╝       ╚═╝    ╚═════╝ ╚═╝
""".strip("\n")


class AsciiLogo(Static):
    def on_mount(self) -> None:
        self._frame = 0
        self.set_interval(0.4, self._tick_logo)
        self._tick_logo()

    def _tick_logo(self) -> None:
        scanner = ["BOOT", "DATA", "TRAIN", "INFER"][self._frame % 4]
        sweep = ["▁▂▃▄▅▆▇", "▂▃▄▅▆▇█", "▃▄▅▆▇█▇", "▄▅▆▇█▇▆"][self._frame % 4]
        pulse = "." * ((self._frame % 3) + 1)
        text = Text(LOGO, style="bold #75f0ff")
        text.append("\n\n")
        text.append(f"[{scanner}]  {sweep}  platform online{pulse}", style="bold #9ffcff")
        self.update(Align.center(text))
        self._frame += 1
