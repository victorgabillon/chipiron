"""The first screen: truthful state, scale, and three useful trends."""

from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap.dashboard.theme import (
    PALETTE,
    metric_row,
    page_header,
    worker_strip,
)
from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
    mapping,
    number,
    timestamp,
)

if TYPE_CHECKING:
    from datetime import datetime

    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        BootstrapDashboardSnapshot,
    )


def trend(
    st: Any,
    *,
    title: str,
    rows: list[dict[str, Any]],
    color: str,
    key: str,
    log_scale: bool = False,
    staircase: bool = False,
    markers_only: bool = False,
    height: int = 260,
    x_title: str | None = None,
    snapshot: BootstrapDashboardSnapshot | None = None,
    selected_index: int | None = None,
    count_axis: bool = False,
) -> None:
    """Render bounded interactive time data without changing reusable plot APIs."""
    import plotly.graph_objects as go

    from chipiron.environments.morpion.bootstrap.dashboard.timeline_view import (
        budget_limit,
        restart_marks,
        timeline_axis,
    )

    with st.container(border=True):
        st.markdown(f"**{title}**")
        if not rows:
            st.caption(
                "No observations placeable on this axis. Retained evidence remains in the tables; try Observation order or Wall time for dated samples."
            )
            return
        rows = loss_plot_rows(st, rows, log_scale=log_scale)
        if all(row.get("position_kind") == "Learning round" for row in rows):
            x_title = "Learning round"
            st.caption(
                "Timing unavailable for part of this history · learning-round fallback."
            )
        figure = go.Figure()
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for row in rows:
            group = (
                str(row.get("series", title)),
                str(row.get("segment", "retained-history")),
                str(row.get("branch", "")),
            )
            groups.setdefault(group, []).append(row)
        names = sorted({group[0] for group in groups})
        seen_names: set[str] = set()
        for group, points in sorted(groups.items()):
            points = sorted(points, key=lambda point: point["time"])
            name = group[0]
            figure.add_trace(
                go.Scatter(
                    x=[p["time"] for p in points],
                    y=[p["value"] for p in points],
                    name=name,
                    legendgroup=name.removesuffix(" · rolled back"),
                    showlegend=name not in seen_names
                    and not name.endswith(" · rolled back"),
                    mode="markers+text" if markers_only else "lines+markers",
                    text=[f"{p['value']:,.0f}" for p in points]
                    if markers_only
                    else None,
                    textposition="bottom left",
                    cliponaxis=False,
                    connectgaps=False,
                    line={
                        "color": points[0].get("color")
                        or (
                            color
                            if len(names) == 1
                            else [
                                "#006757",
                                "#24617a",
                                "#ae632b",
                                "#755c99",
                                "#af4768",
                                "#526c29",
                                "#476481",
                                "#795648",
                                "#666666",
                            ][names.index(name) % 9]
                        ),
                        "width": 2,
                        "dash": points[0].get("line_dash")
                        or (
                            "dash"
                            if "rolled back" in name
                            else "dot"
                            if "Train" in name
                            else "solid"
                        ),
                        "shape": "hv" if staircase else "linear",
                    },
                    marker={
                        "size": points[0].get("marker_size", 11 if markers_only else 4),
                        "symbol": points[0].get("marker_symbol", "circle"),
                    },
                    customdata=[
                        [
                            p.get("origin", "Saved observation"),
                            p.get(
                                "paris_time", p.get("observed_at", "Date unavailable")
                            ),
                            p.get("elapsed_origin", "Artifact timestamp"),
                            p.get("segment", "Session unverified"),
                            p.get("source", p.get("origin", "Source unavailable")),
                        ]
                        for p in points
                    ],
                    hovertemplate="%{x}<br>%{y:,.4g}<br>%{customdata[0]}<br>%{customdata[1]}<br>%{customdata[2]}<br>%{customdata[3]}<br>%{customdata[4]}<extra>%{fullData.name}</extra>",
                )
            )
            seen_names.add(name)
        if selected_index is not None:
            selected = rows[selected_index]
            figure.add_trace(
                go.Scatter(
                    x=[selected["time"]],
                    y=[selected["value"]],
                    mode="markers",
                    name="Selected observation",
                    showlegend=False,
                    cliponaxis=False,
                    marker={
                        "size": 13,
                        "color": PALETTE["focus"],
                        "line": {"color": "#13352f", "width": 2},
                    },
                    hovertemplate="Selected observation<br>%{y:,} retained nodes<extra></extra>",
                )
            )
        figure.update_layout(
            height=height,
            margin={"l": 8, "r": 8, "t": 24, "b": 8},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"family": "DM Sans, sans-serif", "size": 13, "color": "#516961"},
            showlegend=len(seen_names) > 1,
            legend={
                "orientation": "h",
                "y": 1.05,
                "yanchor": "bottom",
                "font": {"size": 12},
            },
            xaxis={
                "showgrid": False,
                "title": x_title,
                "nticks": 5,
                "tickangle": 0,
                "automargin": True,
                "ticklabeloverflow": "allow",
            },
            yaxis={
                "gridcolor": "#edf0eb",
                "zeroline": False,
                "title": None,
                "type": "log" if log_scale else "linear",
                "dtick": 1 if log_scale else None,
                "exponentformat": "power",
                "tickformat": None if log_scale else ",.0f",
                "automargin": True,
            },
        )
        if count_axis:
            figure.update_yaxes(rangemode="tozero", tickformat=",d")
        if snapshot is not None and x_title != "Learning round":
            figure.update_xaxes(**timeline_axis(snapshot, mode=snapshot.time_mode))
            if snapshot.time_mode == "Experiment budget":
                for index, mark in enumerate(restart_marks(snapshot), 1):
                    figure.add_vline(
                        x=mark["hours"],
                        line_width=1,
                        line_dash="dot",
                        line_color="#9ba9a4",
                        annotation_text=f"R{index}",
                        annotation_position="top",
                    )
                if staircase:
                    last = max(rows, key=lambda row: row["time"])
                    figure.add_shape(
                        type="line",
                        x0=last["time"],
                        y0=last["value"],
                        x1=budget_limit(snapshot) / 3600,
                        y1=last["value"],
                        line={"color": color, "width": 2},
                    )
        st.plotly_chart(
            figure, width="stretch", config={"displayModeBar": False}, key=key
        )
        if any(row.get("observation_series") for row in rows):
            st.caption(
                "Lines connect saved observations. They do not measure the intervals between samples or imply uninterrupted execution."
            )
        if any("rolled back" in name for name in seen_names):
            st.caption(
                "Dashed curves: retained ancestor acceptances later rolled back. Solid curves: selected ancestry. Legend controls apply to both."
            )
        if (
            staircase
            and snapshot is not None
            and snapshot.time_mode == "Experiment budget"
        ):
            st.caption(
                "The staircase carries the retained best record to the budget endpoint; the hold adds no measurement."
            )
        if (
            snapshot is not None
            and snapshot.time_mode == "Experiment budget"
            and x_title != "Learning round"
        ):
            st.caption(
                "Paris restart references · "
                + " · ".join(
                    f"R{i}: {mark['hours']:.2f} h / {mark['paris']}"
                    for i, mark in enumerate(restart_marks(snapshot), 1)
                )
            )
        with st.expander("Inspect observations · keyboard accessible"):
            labels = [
                f"{i + 1} · {p.get('series', title)} · {p.get('paris_time', p.get('observed_at', 'Date unavailable'))} · {p['value']}"
                for i, p in enumerate(rows)
            ]
            chosen = st.selectbox(
                "Observation",
                range(len(rows)),
                format_func=lambda i: labels[i],
                key=key + "-observation",
            )
            st.write({
                k: v for k, v in rows[chosen].items() if k != "state_ref_payload"
            })
            st.dataframe(
                [
                    {k: v for k, v in p.items() if k != "state_ref_payload"}
                    for p in rows
                ],
                hide_index=True,
                width="stretch",
            )


def time_origin(snapshot: BootstrapDashboardSnapshot) -> datetime | None:
    """Use the shared evidence clock on every page, independent of filters."""
    from chipiron.environments.morpion.bootstrap.dashboard.timeline_view import (
        time_origin as shared_origin,
    )

    return shared_origin(snapshot)


def relative_rows(
    snapshot: BootstrapDashboardSnapshot, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Position only evidenced observations; incomplete clocks use wall time."""
    from chipiron.environments.morpion.bootstrap.dashboard.timeline_view import (
        project_rows,
    )

    return project_rows(snapshot, rows, mode=snapshot.time_mode)


def tree_rows(
    snapshot: BootstrapDashboardSnapshot, *, observed_at: datetime | None = None
) -> list[dict[str, Any]]:
    """Refresh is not a measurement: undated live counters remain in a table."""
    del observed_at  # Retained caller compatibility; never date science by refresh.
    rows = relative_rows(
        snapshot,
        [
            {
                **row,
                "axis_mode": snapshot.time_mode,
                "value": row["nodes"],
                "series": row["kind"]
                if row.get("history_segment")
                else "Retained graph measurements",
                "origin": row["source"],
            }
            for row in snapshot.scientific_history.get("graph", ())
        ],
    )
    for row in rows:
        if row.get("history_segment"):
            # Display grouping never supplies a scientific clock/credit mapping.
            row["segment"] = row["history_segment"]
    return rows


def observation_change(rows: list[dict[str, Any]], selected: int) -> dict[str, object]:
    """Compare saved counts on one ancestry; never infer work between samples."""
    current = rows[selected]
    previous = next(
        (
            row
            for row in reversed(rows[:selected])
            if row.get("branch", "") == current.get("branch", "")
            and row.get("history_segment") == current.get("history_segment")
            and row["time"] < current["time"]
        ),
        None,
    )
    result: dict[str, object] = {
        "difference": None,
        "interval_seconds": None,
        "interval_kind": "Unavailable",
        "previous": previous,
    }
    if previous is None:
        return result
    before, after = number(previous.get("value")), number(current.get("value"))
    if before is not None and after is not None:
        result["difference"] = after - before
    start, end = (
        timestamp(previous.get("observed_at")),
        timestamp(current.get("observed_at")),
    )
    if start is not None and end is not None and end >= start:
        result["interval_seconds"] = (end - start).total_seconds()
        result["interval_kind"] = "Recorded wall interval · includes any gaps"
    elif (
        current.get("axis_mode") == previous.get("axis_mode") == "Experiment budget"
        and current.get("position_kind") != "Observation order"
        and previous.get("position_kind") != "Observation order"
    ):
        result["interval_seconds"] = (current["time"] - previous["time"]) * 3600
        result["interval_kind"] = (
            "Estimated budget display interval · not measured work"
        )
    return result


def render_tree_growth(st: Any, snapshot: BootstrapDashboardSnapshot) -> None:
    """Link an accessible selector, chart and evidence card without new reads."""
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import display

    render_growth_status(st, snapshot)
    rows = sorted(tree_rows(snapshot), key=lambda row: row["time"])
    undated = [
        row
        for row in snapshot.scientific_history.get("graph", ())
        if timestamp(row.get("time")) is None
    ]
    if len(rows) == 1:
        st.info(
            "Only one dated tree-size observation is available. This chart shows saved history, not whether the experiment is advancing. "
            + ("Counts without measurement dates are listed below. " if undated else "")
            + "Compare the last observed count and recovery root above; a growth curve needs at least two measured dates."
        )
    selected = None
    if rows:
        identities = [
            repr(
                tuple(
                    row.get(field)
                    for field in (
                        "source",
                        "kind",
                        "generation",
                        "value",
                        "observed_at",
                        "branch",
                        "incarnation",
                    )
                )
            )
            for row in rows
        ]
        selection_key = f"graph-observation:{snapshot.work_dir}"
        if st.session_state.get(selection_key) not in identities:
            st.session_state.pop(selection_key, None)
        selected_identity = st.selectbox(
            "Selected graph observation",
            identities,
            index=len(rows) - 1,
            format_func=lambda value: (
                f"{identities.index(value) + 1} · {rows[identities.index(value)].get('kind', 'Saved observation')} · {display(rows[identities.index(value)]['value'])} nodes"
            ),
            key=selection_key,
            help="The orange dot marks this same observation. Selection only changes the display; it never loads a checkpoint or starts a search.",
        )
        selected = identities.index(selected_identity)
    chart, inspector = st.columns([2, 1])
    with chart:
        trend(
            st,
            title="Retained graph · observed counts",
            rows=rows,
            color=PALETTE["green"],
            key="overview-tree",
            markers_only=False,
            height=330,
            snapshot=snapshot,
            selected_index=selected,
            count_axis=True,
        )
    with inspector, st.container(border=True):
        st.html(
            '<div class="operator-selected"><strong>Selected observation</strong></div>'
        )
        if selected is None:
            st.info(
                "No count can be placed on this axis. Undated evidence stays below; no growth is inferred."
            )
        else:
            row = rows[selected]
            change = observation_change(rows, selected)
            st.metric("Retained nodes", display(row["value"]))
            st.metric("Change from prior observation", display(change["difference"]))
            st.metric("Interval · seconds", display(change["interval_seconds"]))
            st.caption(str(change["interval_kind"]))
            st.caption(str(row.get("paris_time", "Measurement date unavailable")))
            st.caption(
                "A count difference is not a count of search operations. Recovery can reduce the graph."
            )
            with st.expander("Selected evidence and source"):
                st.write({
                    key: value
                    for key, value in row.items()
                    if key != "state_ref_payload"
                })
                if change["previous"] is not None:
                    st.write({"Compared with": change["previous"]})
    st.caption(
        "Nodes are retained graph measurements; connecting lines are visual guides between saved samples. Branches, principal variations and search-operation counts are not inferred from these totals."
    )
    if undated:
        with st.expander(
            f"{len(undated)} counts without measurement dates", expanded=len(rows) <= 1
        ):
            st.dataframe(undated, hide_index=True, width="stretch")
            st.caption(
                "No chronological ordering is claimed for undated manifests. A live file is an observation, not a certified recovery point."
            )


def render_growth_status(st: Any, snapshot: BootstrapDashboardSnapshot) -> None:
    """Explain live versus recoverable size using existing identity-checked readers."""
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        display,
        recovery_summary,
    )

    live = getattr(snapshot, "live_progress", {})
    if not live:
        return
    recovery = recovery_summary(snapshot)
    phase = str(live.get("phase") or "Unknown")
    st.markdown(f"**Latest observed phase: {phase}**")
    if phase == "SAVING":
        st.info(
            "Saving a checkpoint. The observed graph can be ahead of the published recovery root. "
            "Serialization finishing does not make a candidate recoverable; publication must complete."
        )
    elif phase == "RUNNING":
        st.caption(
            "RUNNING is the last identity-checked phase observation. It is not a new measurement of graph size or proof of current worker activity."
        )
    metric_row(
        st,
        [
            ("Last observed graph · nodes", recovery["last_observed_nodes"]),
            ("Published recovery root · nodes", recovery["published_nodes"]),
            (
                "Observed difference · not yet durable",
                recovery["unpublished_observed_difference"],
            ),
        ],
    )
    st.caption(
        f"Observation identity: incarnation {live.get('incarnation', 'unknown')} · "
        f"revision {display(live.get('revision'))} · generation {display(live.get('generation'))}. "
        "Measurement date/freshness: unknown when the producer did not record it. Refresh never supplies a scientific timestamp. "
        "A count difference is not a count of search operations."
    )
    usage = next(
        (
            row
            for row in reversed(snapshot.scientific_history.get("timeline", ()))
            if row.get("event") == "Latest native credit observation · not finalized"
        ),
        None,
    )
    if usage is not None:
        st.caption(
            f"Native charge observed: {display(usage.get('consumed_seconds'))} seconds "
            f"of {display(usage.get('authorized_seconds'))}; "
            f"remaining observed: {display(usage.get('remaining_seconds'))} seconds. "
            "This running usage observation is not finalized accounting, active learning time or permission to restart."
        )


def loss_scale(st: Any, *, key: str) -> bool:
    """Keep the chosen loss axis stable across automatic dashboard refreshes."""
    return bool(
        st.radio(
            "Loss Y-axis",
            ("Linear", "Log"),
            index=1,
            horizontal=True,
            key=key,
            help="Log makes small recent losses visible alongside large early losses. Hover values stay in the original loss units.",
        )
        == "Log"
    )


def loss_plot_rows(
    st: Any, rows: list[dict[str, Any]], *, log_scale: bool
) -> list[dict[str, Any]]:
    """Leave nonpositive log observations as gaps, never invent a positive floor."""
    if not log_scale or all(row["value"] > 0 for row in rows):
        return rows
    st.caption(
        "Zero or negative losses cannot appear on a log axis. Switch to Linear to see them."
    )
    return [
        {**row, "value": row["value"] if row["value"] > 0 else None} for row in rows
    ]


def history_rows(
    snapshot: BootstrapDashboardSnapshot, section: str, field: str
) -> list[dict[str, Any]]:
    """Extract only present numeric observations; never interpolate missing values."""
    if section == "record" and snapshot.scientific_history.get("records"):
        best = 0
        rows = []
        for row in sorted(
            snapshot.scientific_history["records"], key=lambda r: r["time"]
        ):
            value = (
                row["moves"]
                if field == "current_best_moves_since_start"
                else row["total_points"]
            )
            best = max(best, value)
            incarnation = mapping(row.get("origin")).get("incarnation")
            run = row.get("run_id")
            rows.append({
                **row,
                "time": row["time"],
                "value": best,
                "incarnation": incarnation,
                "observation_series": repr(("certified-record", run, incarnation))
                if isinstance(run, str)
                and run
                and isinstance(incarnation, str)
                and incarnation
                else None,
                "origin": "Origin classification unavailable"
                if row["inherited"] is None
                else "Inherited certified record"
                if row["inherited"]
                else "New certified record",
            })
        return rows
    if section == "tree" and snapshot.scientific_history.get("graph"):
        return [
            {
                "time": row["generation"],
                "value": row["nodes"],
                "series": row["kind"],
                "origin": row["source"],
                "observed_at": row["time"] or "Timestamp not retained",
            }
            for row in snapshot.scientific_history["graph"]
            if row["generation"] is not None
        ]
    if section == "record" and snapshot.dataset_history:
        rows = []
        dataset_best = None
        for artifact in snapshot.dataset_history:
            record = mapping(artifact.get("record_status"))
            value = number(record.get(field))
            certified = (
                record.get("current_best_is_exact") is True
                or record.get("current_best_is_terminal") is True
            )
            if value is not None and certified:
                dataset_best = (
                    value if dataset_best is None else max(dataset_best, value)
                )
                rows.append({
                    "time": artifact.get("updated_at_utc"),
                    "value": dataset_best,
                })
        return rows
    return [
        {"time": row.get("timestamp_utc"), "value": value}
        for row in snapshot.history
        if (value := number(mapping(row.get(section)).get(field))) is not None
        and (
            section != "record"
            or mapping(row.get(section)).get("current_best_is_exact") is True
            or mapping(row.get(section)).get("current_best_is_terminal") is True
        )
    ]


def loss_rows(
    snapshot: BootstrapDashboardSnapshot,
    evaluator: str | None = None,
    *,
    axis: str = "Shared experiment axis",
) -> list[dict[str, Any]]:
    """Prefer completed pipeline training metrics, with generation-time provenance."""
    artifacts = snapshot.training_history + tuple(
        snapshot.scientific_history.get("historical_training", ())
    ) or tuple(
        {
            "updated_at_utc": row.get("timestamp_utc"),
            "evaluator_results": row.get("evaluators", {}),
        }
        for row in snapshot.history
    )
    starts = [
        number(mapping(row.get("_dashboard")).get("started_unix_s"))
        for row in artifacts
    ]
    first = min((value for value in starts if value is not None), default=None)
    rows = []
    for artifact in artifacts:
        provenance = mapping(artifact.get("_dashboard"))
        run = provenance.get("run")
        inherited = provenance.get("inherited")
        observation_series = (
            repr(("accepted-training", run, inherited))
            if provenance.get("evidence_status") == "accepted"
            and isinstance(run, str)
            and run
            and isinstance(inherited, bool)
            else None
        )
        time = artifact.get("updated_at_utc")
        if axis == "Learning round":
            time = provenance.get("learning_round")
        elif axis == "Elapsed since first retained training (s)":
            finish = number(provenance.get("finished_unix_s"))
            time = finish - first if finish is not None and first is not None else None
        if time is None and axis not in {"Elapsed time (h)", "Shared experiment axis"}:
            continue
        for name, result in mapping(artifact.get("evaluator_results")).items():
            if evaluator is not None and name != evaluator:
                continue
            for field, label in [
                ("train_loss", "Train"),
                ("validation_loss", "Validation"),
            ]:
                value = number(mapping(result).get(field))
                if value is not None:
                    rows.append({
                        "time": time,
                        "value": value,
                        "source": provenance.get("source", "history.jsonl"),
                        "observation_series": observation_series,
                        "branch": "unknown"
                        if provenance.get("inherited", False) is None
                        else provenance.get("branch", "selected"),
                        "evaluator": name,
                        "split": label,
                        "series": (label if evaluator else name + " · " + label)
                        + (
                            " · rolled back"
                            if provenance.get("branch") == "rolled-back"
                            else ""
                        ),
                        "origin": (
                            "Accepted training · ancestry unresolved"
                            if provenance.get("inherited") is None
                            else "Inherited accepted training"
                            if provenance.get("inherited")
                            else "Accepted training"
                        )
                        if provenance
                        else "Historical saved training",
                        "round": provenance.get("learning_round"),
                        "attempt": provenance.get("attempt_id"),
                        "observed_at": artifact.get("updated_at_utc"),
                    })
    if axis not in {"Elapsed time (h)", "Shared experiment axis"}:
        return rows
    projected = relative_rows(snapshot, rows)
    if snapshot.time_mode == "Experiment budget" and len(projected) < len(rows):
        return [
            {**row, "position_kind": "Learning round", "segment": "retained-history"}
            for row in loss_rows(snapshot, evaluator, axis="Learning round")
        ]
    return projected


def render(st: Any, snapshot: BootstrapDashboardSnapshot) -> None:
    """Lead with observed, recoverable and independent evidence, never refresh time."""
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import display

    page_header(
        st,
        snapshot,
        "Experiment overview",
        "Search, learning and records across pauses and restarts.",
    )
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        recovery_summary,
    )

    recovery = recovery_summary(snapshot)
    live = snapshot.live_progress
    terminal = (
        snapshot.status != "running"
        and live.get("phase") in {"FAILED", "PAUSED", "STOPPED"}
    ) or snapshot.status in {
        "failed",
        "stopped",
        "paused",
        "completed",
        "interrupted",
        "exhausted",
    }
    if snapshot.status == "clean-time-ended":
        st.success(
            "Completed within the original cumulative experiment budget. Native cleanup is confirmed; no experiment is running."
        )
    elif terminal:
        st.warning(
            "Stopped · last observed. Refresh only checks saved evidence; it does not advance the experiment."
        )
    elif snapshot.status != "running":
        st.info(
            "Liveness is not established. Saved observations are not proof that workers are running."
        )
    metric_row(
        st,
        [
            ("Last observed nodes", live.get("nodes", snapshot.tree_nodes)),
            ("Recovery root · nodes", snapshot.tree_nodes),
            (
                "Certified record · moves",
                snapshot.record.get("current_best_moves_since_start"),
            ),
            ("Accepted learning round", recovery["accepted_round"]),
            (
                "Accounted budget · seconds",
                snapshot.scientific_history.get("clock", {}).get("accounted_seconds"),
            ),
        ],
    )
    st.caption("Accepted round source: " + recovery["accepted_round_source"])
    if live:
        st.caption(
            "Live observation date: unavailable unless explicitly recorded. "
            f"Growth generation {display(live.get('generation'))} · completed cycle {display(live.get('cycle'))}. "
            "These are distinct from recovery and training generations."
        )
    with st.expander("Recovery and independent evidence"):
        parents = [
            row
            for row in snapshot.scientific_history.get("graph", ())
            if row.get("kind") == "Restored parent checkpoint"
        ]
        rows = [
            {
                "Evidence": "Restored parent checkpoint",
                "Nodes": row["nodes"],
                "Generation": row.get("generation"),
            }
            for row in parents
        ]
        rows.append({
            "Evidence": "Selected durable recovery root",
            "Nodes": snapshot.tree_nodes,
            "Generation": snapshot.generation,
        })
        if live:
            rows.append({
                "Evidence": "Last live observation · not a recovery promise",
                "Nodes": live.get("nodes"),
                "Generation": live.get("generation"),
            })
        st.dataframe(rows, hide_index=True, width="stretch")
        metric_row(
            st,
            [
                (
                    "Unpublished observed difference · nodes",
                    recovery["unpublished_observed_difference"],
                ),
                (
                    "Authenticated credit cap · seconds",
                    recovery["remaining_cap_seconds"],
                ),
            ],
        )
        st.caption(
            "The unpublished difference compares the same incarnation's last observed count with its published checkpoint; it is not a verified loss or a recovery promise."
        )
        st.caption("Complete cold restoration: " + recovery["cold_restoration"])
        st.caption(
            "Credit is a conservative whole-second upper bound from authenticated accounting, not active display time or permission to restart."
        )
        if snapshot.recovery_credit.get("reason"):
            st.caption(str(snapshot.recovery_credit["reason"]))
        moves = snapshot.record.get("current_best_moves_since_start")
        st.write(
            f"Independent record: {display(moves)} moves + 36 starting points = {display(snapshot.record.get('current_best_total_points'))} points."
        )
        st.caption(
            "A certified record survives rollback. Membership in the restored graph is not implied."
        )
    render_tree_growth(st, snapshot)
    trend(
        st,
        title="Independent certified records · moves",
        rows=relative_rows(
            snapshot, history_rows(snapshot, "record", "current_best_moves_since_start")
        ),
        color=PALETTE["amber"],
        key="overview-record",
        staircase=True,
        snapshot=snapshot,
    )
    logarithmic = loss_scale(st, key="overview-loss-scale")
    losses = [
        row
        for row in loss_rows(
            snapshot, str(snapshot.evaluator_name) if snapshot.evaluator_name else None
        )
        if row.get("split") == "Validation"
    ]
    trend(
        st,
        title="Selected evaluator · validation loss",
        rows=losses,
        color=PALETTE["green"],
        key="overview-loss",
        log_scale=logarithmic,
        snapshot=snapshot,
    )
    st.caption(
        "Loss describes the recorded cohort and objective; it is not gameplay strength. Missing metrics and raw worker diagnostics are available under Operations."
    )
    worker_strip(st, snapshot)
