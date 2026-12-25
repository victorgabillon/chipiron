"""Saved record replay uses checkpoint order and never changes scientific artifacts."""

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from atomheart.games.morpion import MorpionDynamics, initial_state
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
from streamlit.testing.v1 import AppTest

from chipiron.environments.morpion.bootstrap.dashboard import history_view as history

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


def record_board(moves: int) -> history.MorpionBootstrapCertifiedRecordBoardView:
    """Use a real legal move sequence, without claiming it is a solved position."""
    dynamics = MorpionDynamics()
    state = initial_state()
    for _ in range(moves):
        state = dynamics.step(state, dynamics.all_legal_actions(state)[0]).next_state
    payload = MorpionStateCheckpointCodec().dump_state_ref(state)
    return history._certified_record_board_view_from_atom_state(
        atom_state=state,
        state_ref_payload=cast("Mapping[str, object]", payload),
        is_exact=True,
        is_terminal=True,
        source="fixture",
    )


@pytest.mark.parametrize("json_payload", [False, True])
def test_saved_prefixes_reach_initial_and_final_without_tree_reads(
    monkeypatch: pytest.MonkeyPatch, json_payload: bool
) -> None:
    """Both compact forms replay the exact saved prefixes, including move zero."""
    board = record_board(3)
    if json_payload:
        board = replace(
            board, state_ref_payload=json.loads(json.dumps(board.state_ref_payload))
        )
    before = json.dumps(board.state_ref_payload)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Replay must not reread or reconstruct the saved search tree")

    monkeypatch.setattr(history, "load_morpion_bootstrap_run_view", forbidden)
    monkeypatch.setattr(history, "build_morpion_display_payload", forbidden)
    for move in range(4):
        svg = history.build_certified_record_replay_svg(board, move)
        assert f"moves = {move} | points = {36 + move}" in svg
        assert svg.count('fill="#0f172a" opacity="1.00"') == 36 + move
        assert svg.count('stroke="#0f172a"') == 4 * move
        if move < 3:
            assert "#22c55e" not in svg  # Only the saved moves, no legal previews.
        for label in range(1, 4):
            assert (f">{label}</text>" in svg) == (label <= move)
    assert history.build_certified_record_replay_svg(board, 3) is board.board_svg
    assert json.dumps(board.state_ref_payload) == before
    for invalid in (-1, 4):
        with pytest.raises(ValueError, match="outside the saved record"):
            history.build_certified_record_replay_svg(board, invalid)


def replay_app(board: history.MorpionBootstrapCertifiedRecordBoardView) -> AppTest:
    """Exercise the native Streamlit callbacks, image and session persistence."""
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from chipiron.environments.morpion.bootstrap.dashboard.pages.record "
        "import render_record_replay\n"
        "render_record_replay(st, st.session_state['board'], st.session_state['work_dir'])\n"
    )
    app.session_state["board"] = board
    app.session_state["work_dir"] = "fixture-run"
    return app.run()


def test_replay_arrows_step_one_move_and_reset_on_record_changes() -> None:
    """One click means one move, boundaries disable arrows and refresh keeps place."""
    board = record_board(2)
    app = replay_app(board)
    assert not app.exception
    final_image = app.get("image")[0].value
    assert app.caption[0].value == "Move 2 / 2"
    assert app.button(key="record_replay_forward").disabled
    for move in (1, 0):
        app.button(key="record_replay_back").click().run()
        assert not app.exception
        assert app.caption[0].value == f"Move {move} / 2"
        assert app.get("image")[0].value != final_image
        assert app.button(key="record_replay_back").disabled == (move == 0)
        assert not app.button(key="record_replay_forward").disabled
    app.run()
    assert app.caption[0].value == "Move 0 / 2"
    for move in (1, 2):
        app.button(key="record_replay_forward").click().run()
        assert not app.exception
        assert app.caption[0].value == f"Move {move} / 2"
        assert app.button(key="record_replay_forward").disabled == (move == 2)
    assert app.get("image")[0].value == final_image
    app.button(key="record_replay_back").click().run()
    app.session_state["board"] = record_board(3)
    app.run()
    assert not app.exception and app.caption[0].value == "Move 3 / 3"
    app.button(key="record_replay_back").click().run()
    app.session_state["work_dir"] = "another-run"
    app.run()
    assert not app.exception and app.caption[0].value == "Move 3 / 3"


def test_zero_move_record_disables_both_arrows() -> None:
    """The initial board is already both endpoints of an empty saved sequence."""
    app = replay_app(record_board(0))
    assert not app.exception and app.caption[0].value == "Move 0 / 0"
    assert app.button(key="record_replay_back").disabled
    assert app.button(key="record_replay_forward").disabled


def test_record_page_keeps_final_metrics_while_replaying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit verification sends one local replay while metrics describe the end."""
    board = record_board(2)
    calls = []

    def load(*_: object) -> history.MorpionBootstrapCertifiedRecordBoardView:
        calls.append(True)
        return board

    monkeypatch.setattr(history, "build_current_certified_record_board_view", load)
    app = AppTest.from_string(
        "from pathlib import Path\n"
        "from chipiron.environments.morpion.bootstrap.dashboard.app import run_dashboard_app\n"
        f"run_dashboard_app(Path({str(tmp_path)!r}))\n"
    ).run()
    app.radio(key="bootstrap_operator_page").set_value("Record").run()
    assert not app.exception and not calls
    app.button(key="record_verify_source").click().run()
    assert not app.exception and calls == [True]
    args = json.loads(app.get("component_instance")[0].proto.json_args)
    assert args["total"] == 2
    assert 'data-move="1"' in args["svg"] and 'data-move="2"' in args["svg"]
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Certified · total points"] == "38"
    assert metrics["Moves since start"] == "2"
    # Browser arrow/slider/play behavior is exercised in the real-browser test.
    # The component never emits values, so navigation cannot rerun this page.
    assert not list(tmp_path.rglob("*"))
