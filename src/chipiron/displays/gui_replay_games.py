"""Read-only native chess replay, using the recorded board and move stack."""

import typing
from html import escape

import chess
import chess.svg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from chipiron.displays.native_theme import (
    CHESS_COLORS,
    FOCUS,
    BoardSurface,
    apply_native_theme,
    mascot_widget,
)

if typing.TYPE_CHECKING:
    from atomheart.games.chess.board.board_chi import BoardChi
    from PySide6.QtGui import QKeyEvent


class MainWindow(QWidget):
    """Explore recorded positions without starting or changing a game."""

    def __init__(self, chess_board: BoardChi) -> None:
        """Start at the actual recording's root, including nonstandard positions."""
        super().__init__()
        self.chess_board_recorded = chess_board
        self.recorded_moves = tuple(chess_board.chess_board.move_stack)
        self.chess_board = chess_board.chess_board.root()
        self.count = 0
        self.setWindowTitle("Chipiron · Replay a game")
        self.resize(820, 850)
        self.setMinimumSize(520, 600)
        apply_native_theme(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 20)
        heading = QHBoxLayout()
        heading.addWidget(mascot_widget("Anemone", self))
        title = QLabel("Explore a recorded game")
        title.setProperty("heading", True)
        heading.addWidget(title)
        heading.addStretch()
        layout.addLayout(heading)
        self.status_label = QLabel()
        self.last_action_label = QLabel()
        self.last_action_label.setWordWrap(True)
        self.last_action_label.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.status_label)
        layout.addWidget(self.last_action_label)
        self.board_surface = BoardSurface(self)
        self.widget_svg = self.board_surface.svg
        layout.addWidget(self.board_surface, 1)
        self.board_surface.resized.connect(self.draw_board)
        controls = QHBoxLayout()
        self.back_button = QPushButton("Previous")
        self.back_button.clicked.connect(self.step_back)  # pylint: disable=no-member
        self.play_button = QPushButton("Play replay")
        self.play_button.setProperty("primary", True)
        self.play_button.clicked.connect(self.toggle_replay)  # pylint: disable=no-member
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(self.step_forward)  # pylint: disable=no-member
        self.close_button = QPushButton("Close")
        self.close_button.setShortcut("Ctrl+D")
        self.close_button.clicked.connect(self.close)  # pylint: disable=no-member
        for control in (
            self.back_button,
            self.play_button,
            self.next_button,
            self.close_button,
        ):
            controls.addWidget(control)
        layout.addLayout(controls)
        self.inspector_toggle = QToolButton()
        self.inspector_toggle.setText("Position details")
        self.inspector_toggle.setCheckable(True)
        self.inspector_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.inspector_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        layout.addWidget(self.inspector_toggle)
        self.position_label = QLabel()
        self.position_label.setWordWrap(True)
        self.position_label.setTextFormat(Qt.TextFormat.PlainText)
        self.position_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.position_label)
        self.position_label.hide()
        self.inspector_toggle.toggled.connect(self._toggle_inspector)  # pylint: disable=no-member
        self.replay_timer = QTimer(self)
        self.replay_timer.setInterval(1100)
        self.replay_timer.timeout.connect(self.step_forward)  # pylint: disable=no-member
        self.draw_board()

    def _toggle_inspector(self, expanded: bool) -> None:
        """Keep the exact FEN available on demand."""
        self.position_label.setVisible(expanded)
        self.inspector_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

    def step_back(self) -> None:
        """Pause playback and return to the preceding recorded position."""
        self.replay_timer.stop()
        if self.count > 0:
            self.chess_board.pop()
            self.count -= 1
        self.draw_board()

    def step_forward(self) -> None:
        """Play exactly the next recorded action, stopping at the end."""
        if self.count < len(self.recorded_moves):
            self.chess_board.push(self.recorded_moves[self.count])
            self.count += 1
        if self.count == len(self.recorded_moves):
            self.replay_timer.stop()
        self.draw_board()

    def toggle_replay(self) -> None:
        """Use a native timer; replay never blocks the event loop."""
        if self.replay_timer.isActive():
            self.replay_timer.stop()
        elif self.count < len(self.recorded_moves):
            self.replay_timer.start()
        self.draw_board()

    @typing.override
    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Retain 1/2 shortcuts and add arrows and Space for discoverable replay."""
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_1):
            self.step_back()
        elif event.key() in (Qt.Key.Key_Right, Qt.Key.Key_2):
            self.step_forward()
        elif event.key() == Qt.Key.Key_Space:
            self.toggle_replay()
        else:
            super().keyPressEvent(event)

    def draw_board(self) -> None:
        """Render the real current position and its last recorded move."""
        side = "White" if self.chess_board.turn else "Black"
        outcome = self.chess_board.outcome()
        position_status = (
            f"Game over · {outcome.result()}" if outcome else f"{side} to move"
        )
        self.status_label.setText(
            f"Move {self.count} of {len(self.recorded_moves)} · {position_status}"
        )
        last_move = self.chess_board.peek() if self.chess_board.move_stack else None
        last_label = self.chess_board.copy()
        if last_move is not None:
            last_label.pop()
        self.last_action_label.setText(
            f'<span style="color:{FOCUS}">●</span> Last move · {escape(last_label.san(last_move))}'
            if last_move is not None
            else "Starting position"
        )
        self.back_button.setEnabled(self.count > 0)
        self.next_button.setEnabled(self.count < len(self.recorded_moves))
        self.play_button.setEnabled(self.count < len(self.recorded_moves))
        self.play_button.setText(
            "Pause replay" if self.replay_timer.isActive() else "Play replay"
        )
        self.position_label.setText("FEN · " + self.chess_board.fen())
        self.widget_svg.load(
            chess.svg.board(
                board=self.chess_board,
                size=600,
                colors=CHESS_COLORS,
                lastmove=last_move,
                check=self.chess_board.king(self.chess_board.turn)
                if self.chess_board.is_check()
                else None,
            ).encode("utf-8")
        )
