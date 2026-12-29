"""Exercise native layout, replay boundaries and the unchanged mailbox contract."""

import queue
from typing import TYPE_CHECKING

import chess
import pytest
from atomheart.games.chess.board import create_board_chi
from atomheart.games.chess.board.utils import FenPlusHistory
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from chipiron.displays.gui import MainWindow
from chipiron.displays.gui_protocol import (
    CmdSetStatus,
    GuiCommand,
    GuiUpdate,
    HumanActionChosen,
    Scope,
    UpdStateGeneric,
)
from chipiron.displays.gui_replay_games import MainWindow as ReplayWindow
from chipiron.environments.types import GameKind
from chipiron.games.domain.game.game_playing_status import PlayingStatus

if TYPE_CHECKING:
    from collections.abc import Iterator

    from chipiron.utils.communication.mailbox import MainMailboxMessage


@pytest.fixture(scope="module")
def native_app() -> QApplication:
    """Use the existing offscreen Qt platform in CI, without a new dependency."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


@pytest.fixture
def game_window(native_app: QApplication) -> Iterator[MainWindow]:
    """Send the actual generic state update through the normal GUI consumer."""
    updates: queue.Queue[GuiUpdate] = queue.Queue()
    commands: queue.Queue[MainMailboxMessage] = queue.Queue()
    window = MainWindow(updates, commands, create_board_chi)
    updates.put(
        GuiUpdate(
            schema_version=1,
            game_kind=GameKind.CHESS,
            scope=Scope("native-ui-test", "match", "game"),
            payload=UpdStateGeneric(
                state_tag=chess.STARTING_FEN,
                action_name_history=[],
                adapter_payload=FenPlusHistory(chess.STARTING_FEN),
            ),
        )
    )
    window.process_message()
    window.show()
    native_app.processEvents()
    yield window
    window.close()
    window.check_thread_timer.stop()


def test_pause_resume_has_one_command_per_click(game_window: MainWindow) -> None:
    """Repeated status updates must never accumulate connected command handlers."""
    for _ in range(3):
        for status, expected in (
            (PlayingStatus.PLAY, PlayingStatus.PAUSE),
            (PlayingStatus.PAUSE, PlayingStatus.PLAY),
        ):
            game_window.update_game_play_status(status)
            game_window.play_button_clicked_last_time = None
            game_window.pause_button_clicked_last_time = None
            game_window.pause_button.click()
            command = game_window.main_thread_mailbox.get_nowait()
            assert isinstance(command, GuiCommand)
            assert isinstance(command.payload, CmdSetStatus)
            assert command.payload.status == expected
            assert game_window.main_thread_mailbox.empty()
    assert game_window.pause_button.text() == "Resume"
    assert game_window.turn_label.text() == "Paused · White to move"


def test_resized_board_clicks_and_inspector_preserve_position(
    game_window: MainWindow, native_app: QApplication
) -> None:
    """Nested responsive geometry must still submit the clicked legal move."""
    game_window.resize(920, 680)
    native_app.processEvents()
    assert not game_window.inspector.isVisible()
    game_window.inspector_toggle.click()
    native_app.processEvents()
    assert game_window.inspector.isVisible()
    assert game_window.current_state_tag == chess.STARTING_FEN
    size = game_window.board_size
    assert size == game_window.widget_svg.width() == game_window.widget_svg.height()
    square = (size - 2 * game_window.margin) / 8
    for col, row in ((4, 6), (4, 4)):
        QTest.mouseClick(
            game_window.widget_svg,
            Qt.MouseButton.LeftButton,
            pos=QPoint(
                round(game_window.margin + (col + 0.5) * square),
                round(game_window.margin + (row + 0.5) * square),
            ),
        )
    command = game_window.main_thread_mailbox.get_nowait()
    assert isinstance(command, GuiCommand)
    assert isinstance(command.payload, HumanActionChosen)
    assert command.payload.action_name == "e2e4"
    assert game_window.current_state_tag == chess.STARTING_FEN


def test_replay_preserves_nonstandard_root_and_stops_at_boundaries(
    native_app: QApplication,
) -> None:
    """Replay must honor the recorded root, end and backward navigation."""
    board = create_board_chi(FenPlusHistory("7k/8/8/8/8/8/4P3/7K w - - 0 1"))
    original_fen = board.chess_board.fen()
    board.chess_board.push_uci("e2e4")
    final_fen = board.chess_board.fen()
    window = ReplayWindow(board)
    window.show()
    native_app.processEvents()
    assert window.chess_board.fen() == original_fen
    assert not window.back_button.isEnabled()
    window.toggle_replay()
    assert window.replay_timer.isActive()
    window.step_forward()
    assert window.chess_board.fen() == final_fen
    assert not window.replay_timer.isActive()
    assert not window.next_button.isEnabled()
    assert window.last_action_label.text().endswith("Last move · e4")
    window.step_forward()
    assert window.count == 1
    window.step_back()
    assert window.chess_board.fen() == original_fen
    assert board.chess_board.fen() == final_fen
    QTest.keyClick(window, Qt.Key.Key_Right)
    assert window.count == 1
    QTest.keyClick(window, Qt.Key.Key_Left)
    assert window.count == 0
    window.close()


def test_empty_replay_is_a_valid_read_only_position(native_app: QApplication) -> None:
    """A recording with no moves opens safely and has no false next action."""
    window = ReplayWindow(create_board_chi())
    assert window.count == 0
    assert not window.next_button.isEnabled()
    assert not window.play_button.isEnabled()
    window.toggle_replay()
    assert not window.replay_timer.isActive()
    window.close()


def test_terminal_state_is_reported_without_claiming_an_estimate(
    game_window: MainWindow,
) -> None:
    """The board's actual terminal rules determine the visible outcome."""
    mate_fen = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"
    assert game_window.scope is not None
    game_window.gui_mailbox.put(
        GuiUpdate(
            schema_version=1,
            game_kind=GameKind.CHESS,
            scope=game_window.scope,
            payload=UpdStateGeneric(mate_fen, ["g6g7"], FenPlusHistory(mate_fen)),
        )
    )
    game_window.process_message()
    assert game_window.turn_label.text() == "Game over · 1-0"
    assert game_window.last_action_label.text().endswith("Last move · g6g7")
    assert game_window.eval_button_chi.text() == "Chipiron · —"
