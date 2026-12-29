"""Small shared presentation helpers for Chipiron's native windows."""

from importlib.resources import files
from typing import override

from PySide6.QtCore import Signal
from PySide6.QtGui import QFont, QFontDatabase, QResizeEvent
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import QSizePolicy, QWidget

PAPER = "#F8F6EF"
SURFACE = "#FFFEFA"
INK = "#13352F"
SECONDARY = "#516961"
KELP = "#006756"
FOCUS = "#FF682D"
BOARD_LIGHT = "#F6EBCF"
BOARD_DARK = "#66A38F"
CHESS_COLORS = {
    "square light": BOARD_LIGHT,
    "square dark": BOARD_DARK,
    "square light lastmove": "#FFD795",
    "square dark lastmove": "#FFAC6A",
    "margin": PAPER,
    "coord": INK,
}


def apply_native_theme(widget: QWidget) -> None:
    """Use packaged fonts and the family palette without changing application state."""
    font_resources = files("chipiron").joinpath("data/visual_identity/fonts")
    for name in (
        "DMSans_400Regular.ttf",
        "Manrope_700Bold.ttf",
        "DMMono_400Regular.ttf",
    ):
        QFontDatabase.addApplicationFont(str(font_resources.joinpath(name)))
    widget.setFont(QFont("DM Sans", 12))
    widget.setStyleSheet(
        f"""
        QWidget {{ background: {PAPER}; color: {INK}; }}
        QLabel {{ background: transparent; }}
        QLabel[heading="true"] {{ font-family: Manrope; font-size: 24px; font-weight: bold; }}
        QLabel[secondary="true"] {{ color: {SECONDARY}; }}
        QPushButton, QToolButton {{ background: {SURFACE}; border: 1px solid #B9C9BE;
            border-radius: 9px; padding: 10px 14px; min-height: 22px; }}
        QPushButton:hover, QToolButton:hover {{ background: #E5F0E9; }}
        QPushButton:focus, QToolButton:focus {{ border: 2px solid {KELP}; }}
        QPushButton:disabled {{ color: #788880; background: #ECEFE7; }}
        QPushButton[primary="true"] {{ background: {KELP}; color: white; }}
        QPushButton[primary="true"]:disabled {{ background: #ECEFE7; color: #788880; }}
        QTableWidget {{ background: {SURFACE}; border: 1px solid #CBD6CC;
            border-radius: 10px; gridline-color: #E2E8DF; }}
        QHeaderView::section {{ background: #E5F0E9; color: {INK}; padding: 8px; border: 0; }}
        QProgressBar {{ border: 1px solid #CBD6CC; border-radius: 5px;
            text-align: center; min-height: 18px; background: {SURFACE}; }}
        QProgressBar::chunk {{ background: #A7D1BC; border-radius: 4px; }}
        QScrollArea {{ border: 0; }}
        """
    )


def mascot_widget(name: str, parent: QWidget) -> QSvgWidget:
    """Render one packaged mascot, outside the board and plot interiors."""
    mascot = QSvgWidget(parent)
    mascot.load(
        files("chipiron")
        .joinpath(f"data/visual_identity/brand/{name}.svg")
        .read_bytes()
    )
    mascot.setFixedSize(72, 72)
    mascot.setAccessibleName(name)
    return mascot


class BoardSurface(QWidget):
    """Keep the existing SVG renderer square as its native layout changes size."""

    resized = Signal(int)

    def __init__(self, parent: QWidget) -> None:
        """Own only the view; adapters continue to own game interaction."""
        super().__init__(parent)
        self.svg = QSvgWidget(self)
        self.setMinimumSize(260, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    @override
    def resizeEvent(self, event: QResizeEvent) -> None:
        """Center the square and notify the input mapper of its actual size."""
        super().resizeEvent(event)
        side = min(self.width(), self.height())
        self.svg.setGeometry(
            (self.width() - side) // 2, (self.height() - side) // 2, side, side
        )
        self.resized.emit(side)
