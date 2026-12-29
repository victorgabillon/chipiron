"""Certified state presentation, kept explicitly separate from frontier estimates."""

from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap.dashboard.theme import (
    PALETTE,
    metric_row,
    page_header,
)
from chipiron.environments.morpion.bootstrap.dashboard.view_model import display

from .overview import history_rows, relative_rows, trend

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


def render_archive(st: Any, snapshot: BootstrapDashboardSnapshot) -> None:
    """Replay independently certified records without reading any saved graph."""
    import json

    from chipiron.environments.morpion.bootstrap.dashboard.record_replay import (
        prepare_replay,
        render_prepared_replay,
    )

    records = sorted(
        snapshot.scientific_history["records"], key=lambda row: row["moves"]
    )
    selected = st.selectbox(
        "Certified record · moves since start",
        [row["moves"] for row in records],
        index=len(records) - 1,
    )
    row = next(row for row in records if row["moves"] == selected)
    metric_row(
        st,
        [
            ("Moves since start", row["moves"]),
            ("Total points · 36 + moves", row["total_points"]),
        ],
    )
    st.success("Independently certified legal record")
    projected = relative_rows(snapshot, [row])
    st.caption(
        (
            "Origin classification unavailable"
            if row["inherited"] is None
            else "Inherited discovery"
            if row["inherited"]
            else "New discovery"
        )
        + " · "
        + (projected[0]["paris_time"] if projected else "Date unavailable")
    )
    st.caption(
        "Discovery generation: "
        + str(row["origin"].get("logical_generation"))
        + ". This record survives rollback; membership of the restored or current graph is not implied."
    )
    render_prepared_replay(
        prepare_replay(
            json.dumps(row["state_ref_payload"], sort_keys=True, separators=(",", ":"))
        ),
        str(snapshot.work_dir) + ":archive:" + row["sha256"],
    )
    trend(
        st,
        title="Independent record · moves",
        rows=relative_rows(
            snapshot, history_rows(snapshot, "record", "current_best_moves_since_start")
        ),
        color="#b78638",
        key="archive-record-history",
        snapshot=snapshot,
        staircase=True,
    )
    with st.expander("Certified discovery evidence"):
        st.dataframe(
            [
                {k: v for k, v in item.items() if k != "state_ref_payload"}
                for item in records
            ],
            hide_index=True,
        )


def render(st: Any, snapshot: BootstrapDashboardSnapshot) -> None:
    """Load the certified board only on its own page, retaining all source details."""
    from datetime import UTC, datetime

    from chipiron.environments.morpion.bootstrap.dashboard.record_replay import (
        SavedReplay,
        authority_identity,
        load_leaderboard_replay,
        load_replay_preview,
        prepare_replay,
        render_prepared_replay,
        require_unchanged_source,
        save_replay_preview,
        source_identity,
    )

    page_header(
        st, snapshot, "Record replay", "Explore a saved solution, one move at a time."
    )
    if snapshot.scientific_history.get("records"):
        render_archive(st, snapshot)
        return
    identity = source_identity(snapshot.work_dir, snapshot.run_state, snapshot.event)
    saved = None
    verified = False
    try:
        saved = load_leaderboard_replay(snapshot.work_dir, snapshot.generation)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        st.warning(f"Saved leaderboard replay unavailable: {exc}")
    if saved is None:
        saved = load_replay_preview(snapshot.work_dir, identity)

    session_key = "bootstrap_verified_replay"
    prior = st.session_state.get(session_key)
    if identity is not None and prior is not None and prior[0] == identity:
        saved, verified = prior[1], True
    else:
        st.session_state.pop(session_key, None)
    st.caption(
        "Saved replay previews open without reading the search tree. "
        "Verify current source checks the complete saved tree and selects its winner; "
        "this can take several minutes for a large historical run."
    )
    if st.button("Verify current source", key="record_verify_source"):
        # This is the only route importing scientific readers. Never infer the
        # snapshot winner from an equal leaderboard score or from cached geometry.
        import json

        from chipiron.environments.morpion.bootstrap.dashboard.history_view import (
            build_current_certified_record_board_view,
        )
        from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
            load_dashboard_snapshot,
        )

        try:
            with st.spinner(
                "Authenticating the saved source and selecting its record…"
            ):
                board = build_current_certified_record_board_view(snapshot.work_dir)
                fresh = load_dashboard_snapshot(snapshot.work_dir, record_only=True)
                current_identity = source_identity(
                    fresh.work_dir, fresh.run_state, fresh.event
                )
                require_unchanged_source(identity, current_identity)
                require_unchanged_source(
                    authority_identity(
                        snapshot.work_dir, snapshot.run_state, snapshot.event
                    ),
                    authority_identity(fresh.work_dir, fresh.run_state, fresh.event),
                )
                if board is None or board.state_ref_payload is None:
                    st.info(
                        "No strict terminal/exact record was found in the current source."
                    )
                    st.session_state.pop(session_key, None)
                    verified = False
                else:
                    saved = SavedReplay(
                        prepare_replay(
                            json.dumps(
                                board.state_ref_payload,
                                sort_keys=True,
                                separators=(",", ":"),
                            )
                        ),
                        getattr(board, "snapshot_generation", None),
                        None,
                        datetime.now(UTC).isoformat(),
                        getattr(board, "snapshot_path", None)
                        or "authenticated snapshot",
                    )
                    verified = True
                    if identity is not None:
                        st.session_state[session_key] = (identity, saved)
                    try:
                        save_replay_preview(snapshot.work_dir, identity, saved)
                    except (OSError, ValueError) as exc:
                        st.caption(
                            f"Replay is available for this session; restart cache unavailable: {exc}"
                        )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            st.session_state.pop(session_key, None)
            saved, verified = None, False
            st.warning(f"Current source verification failed: {exc}")

    left, right = st.columns((2, 1))
    with left, st.container(border=True):
        if saved is None:
            st.markdown("**No compact replay available**")
            st.caption(
                "Use Verify current source to load a historical record through the authenticated reader."
            )
        else:
            if verified:
                st.success("Verified saved-source winner")
                st.caption(
                    "Verification time: "
                    + saved.timestamp_utc
                    + ". Verify again to check source bytes anew."
                )
            else:
                st.info("Saved replay preview · legal sequence checked")
                st.caption(
                    "Current snapshot membership and its tie winner have not been verified. Equal scores can describe different games."
                )
            render_prepared_replay(
                saved.replay,
                str(snapshot.work_dir)
                + ":"
                + str(identity)
                + ":"
                + str(snapshot.generation)
                + ":"
                + saved.replay.fingerprint,
            )
            st.caption(
                "Move 0 is the 36-point Greek cross. Replay follows saved checkpoint order, which can differ from search chronology."
            )
    with right:
        replay = saved.replay if saved else None
        st.metric(
            "Certified · total points" if verified else "Replay · total points",
            display(replay.total_points if replay else None),
        )
        st.metric(
            "Moves since start", display(replay.moves_since_start if replay else None)
        )
        st.write("Exact source status:", display(True if verified else None))
        st.write("Terminal position:", display(replay.terminal if replay else None))
        if saved:
            st.caption(
                f"Source: {saved.source} · generation {display(saved.generation)} · cycle {display(saved.cycle_index)}"
            )
            if not verified:
                st.caption("Saved at: " + saved.timestamp_utc)
                if (
                    saved.generation is not None
                    and saved.generation != snapshot.generation
                ):
                    st.caption(
                        f"Historical record; the run is now at generation {snapshot.generation}."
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
        "Reported scores come from pipeline summaries. A saved replay and the current snapshot winner may differ."
    )
    if st.checkbox("Show record history", key="record_show_history"):
        trend(
            st,
            title="Certified record history",
            rows=relative_rows(
                snapshot,
                history_rows(snapshot, "record", "current_best_moves_since_start"),
            ),
            color=PALETTE["amber"],
            key="record-history",
            snapshot=snapshot,
        )
    with st.expander("Advanced record details"):
        st.write("Certified record metadata")
        st.json(snapshot.record)
        st.write("Frontier metadata (not a certified record)")
        st.json(snapshot.frontier)
        if saved is not None:
            st.code(saved.replay.board_text)
            st.code(saved.replay.fingerprint)
            st.caption(
                "Replay fingerprint identifies the exact saved sequence, including order."
            )
