"""Certified state presentation, kept explicitly separate from frontier estimates."""

from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap.dashboard.theme import (
    PALETTE,
    metric_row,
    page_header,
)
from chipiron.environments.morpion.bootstrap.dashboard.view_model import display

from .overview import history_rows, trend

if TYPE_CHECKING:
    from chipiron.environments.morpion.bootstrap.dashboard.history_view import (
        MorpionBootstrapCertifiedRecordBoardView,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        BootstrapDashboardSnapshot,
    )


def render_record_replay(
    st: Any, board: MorpionBootstrapCertifiedRecordBoardView, work_dir: str
) -> None:
    """Browse one saved record, starting at its final position on record changes."""
    from chipiron.environments.morpion.bootstrap.dashboard.history_view import (
        build_certified_record_replay_svg,
    )

    if board.state_ref_payload is None or board.display_payload is None:
        st.image(board.board_svg, width="stretch")
        return
    identity = (work_dir, board.board_svg)
    identity_key = "bootstrap_record_replay_identity"
    move_key = "bootstrap_record_replay_move"
    if st.session_state.get(identity_key) != identity:
        st.session_state[identity_key] = identity
        st.session_state[move_key] = board.moves_since_start

    def step(delta: int) -> None:
        st.session_state[move_key] = max(
            0, min(board.moves_since_start, st.session_state[move_key] + delta)
        )

    move_index = st.session_state[move_key]
    back, counter, forward = st.columns((1, 2, 1))
    back.button(
        "←",
        key="record_replay_back",
        help="Previous move",
        disabled=move_index == 0,
        on_click=step,
        args=(-1,),
    )
    counter.caption(f"Move {move_index} / {board.moves_since_start}")
    forward.button(
        "→",
        key="record_replay_forward",
        help="Next move",
        disabled=move_index == board.moves_since_start,
        on_click=step,
        args=(1,),
    )
    st.image(build_certified_record_replay_svg(board, move_index), width="stretch")


def render(st: Any, snapshot: BootstrapDashboardSnapshot) -> None:
    """Load the certified board only on its own page, retaining all source details."""
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.data_cache import (
        cached_build_current_certified_record_board_view,
        cached_certified_record_board_freshness_tokens,
    )

    page_header(
        st,
        snapshot,
        "Certified record",
        "The best terminal position in the saved tree, with numbered moves.",
    )
    paths = MorpionBootstrapPaths.from_work_dir(snapshot.work_dir)
    board = None
    try:
        with st.spinner("Reading the certified state…"):
            board = cached_build_current_certified_record_board_view(
                str(snapshot.work_dir),
                cached_certified_record_board_freshness_tokens(paths),
            )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        st.warning(f"Certified state temporarily unavailable: {exc}")
    left, right = st.columns((2, 1))
    with left, st.container(border=True):
        if board is None:
            st.markdown("**No certified state yet**")
            st.caption(
                "The board appears once an exact or terminal result is persisted. Frontier estimates remain separate."
            )
        else:
            render_record_replay(st, board, str(snapshot.work_dir))
    with right:
        record = snapshot.record
        st.metric(
            "Certified · total points",
            display(
                board.total_points if board else record.get("current_best_total_points")
            ),
        )
        st.metric(
            "Moves since start",
            display(
                board.moves_since_start
                if board
                else record.get("current_best_moves_since_start")
            ),
        )
        st.write(
            "Exact:",
            display(board.is_exact if board else record.get("current_best_is_exact")),
        )
        st.write(
            "Terminal:",
            display(
                board.is_terminal if board else record.get("current_best_is_terminal")
            ),
        )
        st.caption(
            "Source: "
            + display(board.source if board else record.get("current_best_source"))
        )
    metric_row(
        st,
        [
            (
                "Latest reported · points",
                snapshot.record.get("current_best_total_points"),
            ),
            (
                "Frontier estimate · points",
                snapshot.frontier.get("current_best_total_points"),
            ),
        ],
    )
    st.caption(
        "The picture comes from the saved tree. Reported scores come from pipeline summaries and may lag behind it."
    )
    trend(
        st,
        title="Certified record history",
        rows=history_rows(snapshot, "record", "current_best_total_points"),
        color=PALETTE["amber"],
        key="record-history",
    )
    with st.expander("Advanced record details"):
        st.write("Certified record metadata")
        st.json(snapshot.record)
        st.write("Frontier metadata (not a certified record)")
        st.json(snapshot.frontier)
        if board is not None and board.board_text:
            st.code(board.board_text)
        st.caption(
            "A complete move path is shown only if present in the stored source metadata."
        )
