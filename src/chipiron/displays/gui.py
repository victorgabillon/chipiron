#! /usr/bin/env python

"""Document the module is the execution point of the chess GUI application.

It provides the `MainWindow` class, which creates a surface for the chessboard and handles user interactions.
"""

import time
import typing
from dataclasses import dataclass
from html import escape
from importlib.resources import files

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from valanga import Color, StateTag

from chipiron.core.roles import GameRole
from chipiron.displays.action_history_table import build_action_history_table
from chipiron.displays.gui_protocol import (
    CmdBackOneMove,
    CmdSetStatus,
    GuiCommand,
    GuiUpdate,
    HumanActionChosen,
    ParticipantUiInfo,
    Scope,
    UpdEvaluation,
    UpdGameStatus,
    UpdMatchResults,
    UpdNeedHumanAction,
    UpdNoHumanActionPending,
    UpdParticipantProgress,
    UpdParticipantsInfo,
    UpdStateGeneric,
)
from chipiron.displays.native_theme import (
    FOCUS,
    BoardSurface,
    apply_native_theme,
    mascot_widget,
)
from chipiron.displays.svg_adapter_factory import make_svg_adapter
from chipiron.environments.types import GameKind
from chipiron.games.domain.game.game_playing_status import PlayingStatus
from chipiron.utils.logger import chipiron_logger

if typing.TYPE_CHECKING:
    import queue

    from atomheart.games.chess.board import BoardFactory
    from PySide6 import QtGui
    from valanga.evaluations import Value

    from chipiron.core.request_context import RequestContext
    from chipiron.displays.svg_adapter_protocol import SvgGameAdapter, SvgPosition
    from chipiron.utils.communication.mailbox import MainMailboxMessage


class _MorpionLegalActionsToggleAdapter(typing.Protocol):
    """Adapter protocol for Morpion legal-action view toggling."""

    def set_show_all_legal_actions(self, show_all: bool) -> None:
        """Choose whether to render all or unique Morpion legal actions."""


class GuiUpdateError(AssertionError):
    """Raised when a GUI update payload is not handled."""

    def __init__(self, payload: object) -> None:
        """Initialize the error with the unhandled payload."""
        super().__init__(f"Unhandled GuiUpdate payload: {payload!r}")


@dataclass(slots=True)
class ParticipantRowWidgets:
    """Widgets used to display one participant row in the side panel."""

    button: QPushButton
    progress: QProgressBar
    role: GameRole | None = None
    is_human: bool = False


def format_state_eval(ev: Value | None) -> str:
    """Format state eval."""
    if ev is None:
        return "—"

    score = getattr(ev, "score", None)
    certainty = getattr(ev, "certainty", None)
    over_event = getattr(ev, "over_event", None)

    base = f"{float(score):+.2f}" if isinstance(score, int | float) else str(ev)

    certainty_name = None
    if certainty is not None:
        certainty_name = getattr(certainty, "name", str(certainty))

    over_str = None
    if over_event is not None:
        how_over = getattr(over_event, "how_over", None)
        winner = getattr(over_event, "who_is_winner", None)
        how_over_name = getattr(how_over, "name", str(how_over))
        winner_name = getattr(winner, "name", str(winner))
        over_str = f"{how_over_name}:{winner_name}"

    suffix_parts = [part for part in (certainty_name, over_str) if part]
    if suffix_parts:
        return f"{base} ({' | '.join(suffix_parts)})"
    return base


def _parse_optional_nonnegative_int(
    info: dict[str, str],
    key: str,
) -> int | None:
    """Read one optional non-negative integer from render metadata."""
    raw_count = info.get(key, "").strip()
    if not raw_count:
        return None
    try:
        return max(0, int(raw_count))
    except ValueError:
        return None


class MainWindow(QWidget):
    """Create a surface for the chessboard and handle user interactions.

    This class provides the main window for the chess GUI application. It handles user interactions such as
    clicking on chess pieces, making moves, and controlling the game status.

    Attributes:
        playing_status (PlayingStatus): The current playing status of the game.
        gui_mailbox (queue.Queue[IsDataclass]): The mailbox for receiving messages from the GUI thread.
        main_thread_mailbox (queue.Queue[IsDataclass]): The mailbox for sending messages to the main thread.

    """

    def __init__(
        self,
        gui_mailbox: queue.Queue[GuiUpdate],
        main_thread_mailbox: queue.Queue[MainMailboxMessage],
        board_factory: BoardFactory,
    ) -> None:
        """Initialize the chessboard and the main window.

        Args:
            gui_mailbox (queue.Queue[IsDataclass]): The mailbox for receiving messages from the GUI thread.
            main_thread_mailbox (queue.Queue[IsDataclass]): The mailbox for sending messages to the main thread.

        """
        super().__init__()

        self.current_state_tag: StateTag | None = None
        self.pending_human_ctx: RequestContext | None = None
        self.pending_human_state_tag: StateTag | None = None

        self.play_button_clicked_last_time: float | None = None
        self.pause_button_clicked_last_time: float | None = None

        self.board_factory = board_factory
        self.playing_status = PlayingStatus.PLAY

        self.gui_mailbox = gui_mailbox
        self.main_thread_mailbox = main_thread_mailbox

        self.scope: Scope | None = None
        self.adapter: SvgGameAdapter | None = None
        self.current_pos: SvgPosition | None = None
        self.adapter_kind: GameKind | None = None
        self.show_all_morpion_legal_actions = False
        self.action_name_history: list[str] = []
        self.participant_history_labels: list[str] = []
        self.participant_rows: list[ParticipantRowWidgets] = []
        self.participant_rows_by_role: dict[GameRole, ParticipantRowWidgets] = {}
        self._position_status = "Waiting for the game…"
        self.setWindowIcon(
            QIcon(
                str(
                    files("chipiron").joinpath(
                        "data/visual_identity/brand/Chipiron.svg"
                    )
                )
            )
        )

        self.setWindowTitle("Chipiron · Play and explore")
        self.resize(1120, 800)
        self.setMinimumSize(820, 620)
        apply_native_theme(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 20)
        layout.setSpacing(14)
        heading = QHBoxLayout()
        heading.addWidget(mascot_widget("Chipiron", self))
        title = QLabel("Play. Observe. Understand.")
        title.setProperty("heading", True)
        heading.addWidget(title)
        heading.addStretch()
        layout.addLayout(heading)

        content = QHBoxLayout()
        content.setSpacing(24)
        layout.addLayout(content, 1)
        board_column = QVBoxLayout()
        self.turn_label = QLabel("Waiting for the game…")
        self.turn_label.setAccessibleName("Game status")
        self.last_action_label = QLabel("Starting position")
        self.last_action_label.setWordWrap(True)
        self.last_action_label.setTextFormat(Qt.TextFormat.RichText)
        self.last_action_label.setProperty("secondary", True)
        board_column.addWidget(self.turn_label)
        board_column.addWidget(self.last_action_label)
        self.board_surface = BoardSurface(self)
        self.widget_svg = self.board_surface.svg
        board_column.addWidget(self.board_surface, 1)
        self.board_size = 600
        self.coordinates = True
        self.margin = 0.05 * self.board_size
        self.square_size = (self.board_size - 2 * self.margin) / 8.0
        self.board_surface.resized.connect(self._resize_board)
        controls = QHBoxLayout()
        self.pause_button = QPushButton("Pause")
        self.pause_button.setProperty("primary", True)
        self.pause_button.setShortcut("Space")
        self.pause_button.clicked.connect(self.toggle_play_status)  # pylint: disable=no-member
        self.pause_button.setToolTip("Pause or resume the game (Space)")
        self.back_button = QPushButton("Back one move")
        self.back_button.clicked.connect(self.back_button_clicked)  # pylint: disable=no-member
        self.back_button.setToolTip("Return to the previous position")
        self.close_button = QPushButton("Close")
        self.close_button.setShortcut("Ctrl+D")
        self.close_button.clicked.connect(self.stopppy)  # pylint: disable=no-member
        for control in (self.pause_button, self.back_button, self.close_button):
            controls.addWidget(control)
        board_column.addLayout(controls)
        content.addLayout(board_column, 3)

        side = QWidget()
        side.setMinimumWidth(290)
        side.setMaximumWidth(420)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 8, 0)
        self.participants_layout = QVBoxLayout()
        side_layout.addLayout(self.participants_layout)
        history_label = QLabel("The game so far")
        history_label.setProperty("heading", True)
        side_layout.addWidget(history_label)
        self.tablewidget = QTableWidget(0, 2)
        self.tablewidget.setMinimumHeight(190)
        self.tablewidget.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.tablewidget.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tablewidget.setAccessibleName("Played moves")
        side_layout.addWidget(self.tablewidget, 1)
        self.score_button = QLabel("Match score · No result yet")
        self.score_button.setWordWrap(True)
        self.round_button = QLabel("Round · —")
        side_layout.addWidget(self.score_button)
        side_layout.addWidget(self.round_button)
        self.inspector_toggle = QToolButton()
        self.inspector_toggle.setText("Position and evaluation details")
        self.inspector_toggle.setCheckable(True)
        self.inspector_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.inspector_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        side_layout.addWidget(self.inspector_toggle)
        self.inspector = QWidget()
        inspector_layout = QVBoxLayout(self.inspector)
        inspector_layout.setContentsMargins(0, 8, 0, 0)
        explanation = QLabel(
            "Coral · Understanding evaluations\n"
            "Values are reported by each evaluator. Estimates are not proven outcomes; "
            "certainty is shown when supplied. Different evaluators may use different scales."
        )
        explanation.setWordWrap(True)
        inspector_layout.addWidget(explanation)
        self.fen_button = QLabel("Position · —")
        self.legal_moves_button = QLabel("Legal moves · —")
        self.eval_button = QLabel("Oracle · —")
        self.eval_button_chi = QLabel("Chipiron · —")
        self.eval_button_white = QLabel("White evaluator · —")
        self.eval_button_black = QLabel("Black evaluator · —")
        for label in (
            self.eval_button,
            self.eval_button_chi,
            self.eval_button_white,
            self.eval_button_black,
            self.fen_button,
            self.legal_moves_button,
        ):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            inspector_layout.addWidget(label)
        self.legal_actions_mode_button = QPushButton("Action view: unique")
        self.legal_actions_mode_button.setCheckable(True)
        self.legal_actions_mode_button.clicked.connect(  # pylint: disable=no-member
            self.toggle_morpion_legal_actions_view
        )
        inspector_layout.addWidget(self.legal_actions_mode_button)
        self.legal_actions_mode_button.hide()
        side_layout.addWidget(self.inspector)
        self.inspector.hide()
        self.inspector_toggle.toggled.connect(self._toggle_inspector)  # pylint: disable=no-member
        side_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(310)
        scroll.setWidget(side)
        content.addWidget(scroll, 2)

        self.check_thread_timer = QTimer(self)
        self.check_thread_timer.setInterval(5)  # .5 seconds
        self.check_thread_timer.timeout.connect(self.process_message)  # pylint: disable=no-member
        self.check_thread_timer.start()

    def _should_accept_scope(self, incoming: Scope) -> bool:
        """Routing policy.

        For now (single GUI view):
        - accept first scope
        - accept scope changes within the same session (and same match_id when both are set)
        - ignore updates from other sessions/matches to avoid mixing across runs
        """
        if self.scope is None:
            return True

        if incoming.session_id != self.scope.session_id:
            return False

        return not (
            self.scope.match_id is not None
            and incoming.match_id is not None
            and incoming.match_id != self.scope.match_id
        )

    def _resize_board(self, size: int) -> None:
        """Keep rendered geometry and click coordinates synchronized after resize."""
        self.board_size = size
        self.margin = 0.05 * size if self.coordinates else 0
        self.square_size = (size - 2 * self.margin) / 8.0
        self._refresh_current_render()

    def _toggle_inspector(self, expanded: bool) -> None:
        """Reveal exact source values without crowding the playing field."""
        self.inspector.setVisible(expanded)
        self.inspector_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

    def toggle_play_status(self) -> None:
        """Route one click to one runtime command, even after repeated pauses."""
        if self.playing_status == PlayingStatus.PAUSE:
            self.play_button_clicked()
        else:
            self.pause_button_clicked()

    def _ensure_participant_rows(self, count: int) -> None:
        """Create enough participant widgets for the current metadata payload."""
        while len(self.participant_rows) < count:
            button = QPushButton(self)
            button.setText("Participant")
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.participants_layout.addWidget(button)
            progress = QProgressBar(self)
            self.participants_layout.addWidget(progress)
            progress.setTextVisible(False)
            self.participant_rows.append(
                ParticipantRowWidgets(button=button, progress=progress)
            )

        for index, row in enumerate(self.participant_rows):
            visible = index < count
            row.button.setVisible(visible)
            row.progress.setVisible(visible)

    def _apply_participant_style(self, button: QPushButton, role: GameRole) -> None:
        """Apply lightweight styling for one participant role."""
        if role == Color.WHITE:
            button.setStyleSheet(
                "QPushButton {background-color: #FFFEFA; color: #13352F;}"
            )
        elif role == Color.BLACK:
            button.setStyleSheet(
                "QPushButton {background-color: #13352F; color: #FFFEFA;}"
            )
        else:
            button.setIcon(QIcon())
            button.setStyleSheet(
                "QPushButton {background-color: #E5F0E9; color: #13352F;}"
            )

    def _refresh_participant_progress_widgets(self) -> None:
        """Refresh participant progress bars after metadata or pending-role changes."""
        pending_role = (
            self.pending_human_ctx.role_to_play
            if self.pending_human_ctx is not None
            else None
        )
        for row in self.participant_rows:
            if row.role is None or not row.button.isVisible():
                continue
            if row.is_human:
                row.progress.setTextVisible(True)
                if row.role == pending_role:
                    row.progress.setValue(100)
                    row.progress.setFormat("Your move")
                else:
                    row.progress.setValue(0)
                    row.progress.setFormat("Human")

    def stopppy(self) -> None:
        """Stop the execution of the GUI.

        This method closes the GUI window and sends a kill message to the main thread.

        Returns:
            None

        """
        # should we send a kill message to the main thread?
        self.close()

    def play_button_clicked(self) -> None:
        """Handle the event when the play button is clicked.

        This method prints a message indicating that the play button has been clicked,
        and sends a GameStatusMessage with the status set to PlayingStatus.PLAY to the main thread mailbox.
        """
        if self.playing_status != PlayingStatus.PAUSE:
            return
        if self.scope is None:
            return
        if (
            self.play_button_clicked_last_time is None
            or abs(self.play_button_clicked_last_time - time.time()) > 0.01
        ):
            chipiron_logger.info("play_button_clicked")
            cmd = GuiCommand(
                schema_version=1,
                scope=self.scope,
                payload=CmdSetStatus(status=PlayingStatus.PLAY),
            )
            self.main_thread_mailbox.put(cmd)
            self.play_button_clicked_last_time = time.time()

    def back_button_clicked(self) -> None:
        """Handle the event when the back button is clicked.

        This method prints a message and puts a `BackMessage` object into the main thread mailbox.
        """
        chipiron_logger.info("back_button_clicked")
        if self.scope is None:
            return
        cmd = GuiCommand(
            schema_version=1,
            scope=self.scope,
            payload=CmdBackOneMove(),
        )
        self.main_thread_mailbox.put(cmd)

    def pause_button_clicked(self) -> None:
        """Handle the click event of the pause button.

        Prints 'pause_button_clicked' and sends a GameStatusMessage with the status set to PlayingStatus.PAUSE
        to the main thread mailbox.
        """
        if self.playing_status != PlayingStatus.PLAY:
            return
        if self.scope is None:
            return
        if (
            self.pause_button_clicked_last_time is None
            or abs(self.pause_button_clicked_last_time - time.time()) > 0.01
        ):
            chipiron_logger.info("pause_button_clicked")
            cmd = GuiCommand(
                schema_version=1,
                scope=self.scope,
                payload=CmdSetStatus(status=PlayingStatus.PAUSE),
            )
            self.main_thread_mailbox.put(cmd)
            self.pause_button_clicked_last_time = time.time()

    @typing.no_type_check
    @typing.override
    @Slot(QWidget)
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """Handle mouse press events on the board through game adapter."""
        if self.adapter is None or self.current_pos is None:
            return

        point = self.widget_svg.mapFrom(self, event.position().toPoint())
        local_x, local_y = point.x(), point.y()

        if not (
            0 <= local_x <= self.board_size
            and 0 <= local_y <= self.board_size
            and event.buttons() == Qt.LeftButton
            and self.margin < local_x < self.board_size - self.margin
            and self.margin < local_y < self.board_size - self.margin
        ):
            return

        res = self.adapter.handle_click(
            self.current_pos,
            x=int(local_x),
            y=int(local_y),
            board_size=int(self.board_size),
            margin=int(self.margin),
        )

        if res.action_name is not None:
            self.send_action_to_main_thread(action_name=res.action_name)

        if not res.interaction_continues:
            self.adapter.reset_interaction()

    def send_action_to_main_thread(self, *, action_name: str) -> None:
        """Send a human action name to the main thread for processing."""
        if self.scope is None:
            return
        cmd = GuiCommand(
            schema_version=1,
            scope=self.scope,
            payload=HumanActionChosen(
                action_name=action_name,
                ctx=self.pending_human_ctx,
                corresponding_state_tag=self.pending_human_state_tag,
            ),
        )
        self.main_thread_mailbox.put(cmd)

    def _set_morpion_legal_actions_view(self) -> None:
        """Apply the current Morpion legal-action view mode to the active adapter."""
        if self.adapter_kind != GameKind.MORPION or self.adapter is None:
            return
        if not hasattr(self.adapter, "set_show_all_legal_actions"):
            return
        adapter_with_toggle = typing.cast(
            "_MorpionLegalActionsToggleAdapter",
            self.adapter,
        )
        adapter_with_toggle.set_show_all_legal_actions(
            self.show_all_morpion_legal_actions
        )

    def _refresh_morpion_legal_actions_button(self) -> None:
        """Refresh visibility and label for the Morpion action-view toggle."""
        is_morpion = self.adapter_kind == GameKind.MORPION
        self.legal_actions_mode_button.setVisible(is_morpion)
        self.legal_actions_mode_button.setChecked(self.show_all_morpion_legal_actions)
        if not is_morpion:
            return
        self.legal_actions_mode_button.setText(
            "Action view: all"
            if self.show_all_morpion_legal_actions
            else "Action view: unique"
        )

    def _refresh_current_render(self) -> None:
        """Re-render the current adapter position into the board and side panel."""
        if self.adapter is None or self.current_pos is None:
            return
        render = self.adapter.render_svg(
            self.current_pos,
            size=int(self.board_size),
            margin=int(self.margin),
        )
        self.widget_svg.load(render.svg_bytes)
        self._apply_render_info(render.info)

    def toggle_morpion_legal_actions_view(self, checked: bool) -> None:
        """Switch the Morpion GUI between unique and raw legal-action views."""
        self.show_all_morpion_legal_actions = checked
        self._refresh_morpion_legal_actions_button()
        self._set_morpion_legal_actions_view()
        self._refresh_current_render()

    def reset_for_new_game(self) -> None:
        """Reset for new game."""
        self._position_status = "Waiting for the game…"
        self.turn_label.setText(self._position_status)
        self.last_action_label.setText("Starting position")
        self.tablewidget.clearContents()
        self.tablewidget.setRowCount(0)
        self.participant_rows_by_role.clear()
        self.participant_history_labels = []
        for row in self.participant_rows:
            row.role = None
            row.is_human = False
            row.button.setVisible(False)
            row.progress.setVisible(False)
            row.progress.reset()
            row.progress.setValue(0)
            row.progress.setTextVisible(False)
        self.eval_button.setText("Oracle · —")
        self.eval_button_chi.setText("Chipiron · —")
        self.eval_button_white.setText("White evaluator · —")
        self.eval_button_black.setText("Black evaluator · —")
        if self.adapter is not None:
            self.adapter.reset_interaction()
        self.adapter = None
        self.current_pos = None
        self.adapter_kind = None
        self.action_name_history = []
        self.pending_human_ctx = None
        self.pending_human_state_tag = None
        self.show_all_morpion_legal_actions = False
        self.legal_actions_mode_button.hide()
        self.legal_actions_mode_button.setChecked(False)
        self.legal_actions_mode_button.setText("Action view: unique")

    def process_message(self) -> None:
        """Process a message received by the GUI.

        Draw a chessboard with the starting position and then redraw
        it for every new move.

        This method is responsible for handling different types of messages
        received by the GUI and taking appropriate actions based on the message type.

        Supported message types:
        - BoardMessage: Updates the board and redraws it.
        - EvaluationMessage: Updates the evaluation values.
        - PlayersColorToPlayerMessage: Updates the mapping of player colors to player information.
        - MatchResultsMessage: Updates the match results.
        - GameStatusMessage: Updates the game play status.
        - Other: Raises a ValueError indicating an unknown message type.

        Returns:
        None

        """
        if self.gui_mailbox.empty():
            return

        msg: GuiUpdate = self.gui_mailbox.get()

        if not self._should_accept_scope(msg.scope):
            chipiron_logger.debug(
                "Ignoring GuiUpdate from other scope: %s (current=%s)",
                msg.scope,
                self.scope,
            )
            return

        if self.scope is None:
            self.scope = msg.scope
        elif msg.scope != self.scope:
            # sequential-games policy: accept new scope and reset UI
            self.reset_for_new_game()
            self.scope = msg.scope

        payload = msg.payload

        match payload:
            case UpdStateGeneric():
                self.current_state_tag = payload.state_tag
                self.action_name_history = list(payload.action_name_history)

                if self.adapter is None or self.adapter_kind != msg.game_kind:
                    self.adapter = make_svg_adapter(
                        game_kind=msg.game_kind,
                        board_factory=self.board_factory,
                    )
                    self.adapter.reset_interaction()
                    self.adapter_kind = msg.game_kind

                self.current_pos = self.adapter.position_from_update(
                    state_tag=payload.state_tag,
                    adapter_payload=payload.adapter_payload,
                )
                self._set_morpion_legal_actions_view()
                self._refresh_morpion_legal_actions_button()
                self._refresh_current_render()

                self.display_action_name_history()

            case UpdParticipantProgress():
                self.update_participant_progress(payload.role, payload.progress_percent)

            case UpdEvaluation():
                self.update_evaluation(
                    evaluation_oracle=payload.oracle,
                    evaluation_chipiron=payload.chipiron,
                    evaluation_white=payload.white,
                    evaluation_black=payload.black,
                )

            case UpdParticipantsInfo():
                self.update_participants_info(payload.participants)

            case UpdMatchResults():
                self.update_match_stats(payload)

            case UpdGameStatus():
                self.update_game_play_status(payload.status)

            case UpdNeedHumanAction():
                self.pending_human_ctx = payload.ctx
                self.pending_human_state_tag = payload.state_tag
                self._refresh_participant_progress_widgets()

            case UpdNoHumanActionPending():
                self.pending_human_ctx = None
                self.pending_human_state_tag = None
                self._refresh_participant_progress_widgets()

            case _:
                raise GuiUpdateError(payload)

    def display_action_name_history(self) -> None:
        """Display action history grouped by the current participant display order."""
        headers, rows = build_action_history_table(
            action_name_history=self.action_name_history,
            participant_labels=self.participant_history_labels,
        )
        self.tablewidget.setColumnCount(len(headers))
        self.tablewidget.setRowCount(len(rows))
        self.tablewidget.setHorizontalHeaderLabels(headers)
        for row_index, row_values in enumerate(rows):
            for column_index, value in enumerate(row_values):
                self.tablewidget.setItem(
                    row_index, column_index, QTableWidgetItem(str(value))
                )

    def _apply_render_info(self, info: dict[str, str]) -> None:
        """Update generic side panel labels using adapter render metadata."""
        self.round_button.setText("Round · " + info.get("round", "—"))
        self.fen_button.setText("Position · " + info.get("fen", "—"))
        self._position_status = info.get("status", "Game in progress")
        self.turn_label.setText(
            "Paused · " + self._position_status
            if self.playing_status == PlayingStatus.PAUSE
            else self._position_status
        )
        self.last_action_label.setText(
            f'<span style="color:{FOCUS}">●</span> Last move · {escape(self.action_name_history[-1])}'
            if self.action_name_history
            else "Starting position"
        )
        legal_moves_text = info.get("legal_moves", "")
        legal_move_count = _parse_optional_nonnegative_int(info, "legal_move_count")
        unique_legal_move_count = _parse_optional_nonnegative_int(
            info, "legal_move_count_unique"
        )
        total_legal_move_count = _parse_optional_nonnegative_int(
            info, "legal_move_count_total"
        )
        count_label = "0"
        if (
            unique_legal_move_count is not None
            and total_legal_move_count is not None
            and unique_legal_move_count != total_legal_move_count
        ):
            count_label = (
                f"{unique_legal_move_count} unique / {total_legal_move_count} total"
            )
        elif legal_move_count is not None:
            count_label = str(legal_move_count)
        self.legal_moves_button.setWordWrap(True)
        self.legal_moves_button.setMinimumHeight(100)
        self.legal_moves_button.setText(
            f"Legal moves ({count_label})\n{legal_moves_text}"
        )

    def update_participants_info(
        self, participants: typing.Sequence[ParticipantUiInfo]
    ) -> None:
        """Update the participant side panel from a role-driven payload."""
        self._ensure_participant_rows(len(participants))
        self.participant_rows_by_role.clear()
        self.participant_history_labels = [
            participant.role_label for participant in participants
        ]

        for index, participant in enumerate(participants):
            row = self.participant_rows[index]
            row.role = participant.role
            row.is_human = participant.is_human
            self.participant_rows_by_role[participant.role] = row
            self._apply_participant_style(row.button, participant.role)
            row.button.setText(f" {participant.role_label}: {participant.label}")
            row.progress.reset()
            row.progress.setValue(0)
            row.progress.setTextVisible(False)

        for row in self.participant_rows[len(participants) :]:
            row.role = None
            row.is_human = False
            row.button.setVisible(False)
            row.progress.setVisible(False)
            row.progress.reset()
            row.progress.setValue(0)
            row.progress.setTextVisible(False)

        self._refresh_participant_progress_widgets()
        self.display_action_name_history()

    def update_participant_progress(
        self, role: GameRole, progress_percent: int | None
    ) -> None:
        """Update the progress bar for one participant role."""
        row = self.participant_rows_by_role.get(role)
        if row is None or row.is_human:
            return
        row.progress.setTextVisible(True)
        if progress_percent is None:
            row.progress.reset()
            row.progress.setValue(0)
        else:
            row.progress.setValue(progress_percent)
            row.progress.setFormat("%p%")

    def update_evaluation(
        self,
        evaluation_oracle: Value | None,
        evaluation_chipiron: Value | None,
        evaluation_white: Value | None,
        evaluation_black: Value | None,
    ) -> None:
        """Update the evaluation values displayed on the GUI.

        Args:
            evaluation_oracle (Value | None): The evaluation value for the oracle.
            evaluation_chipiron (Value | None): The evaluation value for chipiron.
            evaluation_white (Value | None): The evaluation value for white.
            evaluation_black (Value | None): The evaluation value for black.

        Returns:
            None

        """
        self.eval_button.setText("Oracle · " + format_state_eval(evaluation_oracle))
        self.eval_button_chi.setText(
            "Chipiron · " + format_state_eval(evaluation_chipiron)
        )
        self.eval_button_white.setText(
            "White evaluator · " + format_state_eval(evaluation_white)
        )
        self.eval_button_black.setText(
            "Black evaluator · " + format_state_eval(evaluation_black)
        )

    def update_game_play_status(self, play_status: PlayingStatus) -> None:
        """Update the game play status.

        Args:
            play_status (PlayingStatus): The new playing status.

        """
        chipiron_logger.info("update_game_play_status %s", play_status)

        self.playing_status = play_status
        paused = play_status == PlayingStatus.PAUSE
        self.pause_button.setText("Resume" if paused else "Pause")
        status = getattr(self, "_position_status", "Waiting for the game…")
        self.turn_label.setText("Paused · " + status if paused else status)

    def update_match_stats(self, upd: UpdMatchResults) -> None:
        """Update match stats."""
        participant_summary = " | ".join(
            f"{participant.participant_id} {participant.wins}"
            for participant in upd.participant_stats
        )
        score_text = participant_summary or "No participants"
        if upd.draws:
            score_text = f"{score_text} | draws {upd.draws}"
        self.score_button.setText(f"Match score · {score_text}")

        chipiron_logger.info("update match_finished=%s", upd.match_finished)
        if upd.match_finished:
            chipiron_logger.info("finishing the widget")
            self.close()
