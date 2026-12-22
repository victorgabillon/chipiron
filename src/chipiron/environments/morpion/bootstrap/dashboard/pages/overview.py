"""The first screen: truthful state, scale, and three useful trends."""

from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap.dashboard.theme import (
    PALETTE,
    metric_row,
    page_header,
    worker_strip,
)
from chipiron.environments.morpion.bootstrap.dashboard.view_model import mapping, number

if TYPE_CHECKING:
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
) -> None:
    """Render bounded interactive time data without changing reusable plot APIs."""
    import plotly.graph_objects as go

    with st.container(border=True):
        st.markdown(f"**{title}**")
        if not rows:
            st.caption("Waiting for the first saved observation.")
            return
        rows = loss_plot_rows(st, rows, log_scale=log_scale)
        figure = go.Figure()
        groups = sorted({str(row.get("series", title)) for row in rows})
        for index, group in enumerate(groups):
            points = [row for row in rows if str(row.get("series", title)) == group]
            figure.add_trace(
                go.Scatter(
                    x=[p["time"] for p in points],
                    y=[p["value"] for p in points],
                    name=group,
                    mode="lines+markers",
                    line={
                        "color": color if index == 0 else PALETTE["blue"],
                        "width": 2,
                    },
                    marker={"size": 4},
                    customdata=[
                        [
                            p.get("origin", "Saved observation"),
                            p.get("observed_at", p["time"]),
                            p.get("elapsed_origin", "Artifact timestamp"),
                        ]
                        for p in points
                    ],
                    hovertemplate="%{x}<br>%{y:,.4g}<br>%{customdata[0]}<br>%{customdata[1]}<br>%{customdata[2]}<extra>%{fullData.name}</extra>",
                )
            )
        figure.update_layout(
            height=210,
            margin={"l": 8, "r": 8, "t": 12, "b": 8},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"family": "Arial, sans-serif", "size": 11, "color": "#697873"},
            showlegend=len(groups) > 1,
            legend={"orientation": "h", "y": 1.25},
            xaxis={"showgrid": False, "title": None, "nticks": 3, "tickangle": 0},
            yaxis={
                "gridcolor": "#edf0eb",
                "zeroline": False,
                "title": None,
                "type": "log" if log_scale else "linear",
            },
        )
        st.plotly_chart(
            figure, width="stretch", config={"displayModeBar": False}, key=key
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
    if section == "record" and snapshot.dataset_history:
        rows = []
        best = None
        for artifact in snapshot.dataset_history:
            record = mapping(artifact.get("record_status"))
            value = number(record.get(field))
            certified = (
                record.get("current_best_is_exact") is True
                or record.get("current_best_is_terminal") is True
            )
            if value is not None and certified:
                best = value if best is None else max(best, value)
                rows.append({"time": artifact.get("updated_at_utc"), "value": best})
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
    snapshot: BootstrapDashboardSnapshot, evaluator: str | None = None
) -> list[dict[str, Any]]:
    """Prefer completed pipeline training metrics, with generation-time provenance."""
    source = [
        (row.get("updated_at_utc"), mapping(row.get("evaluator_results")))
        for row in snapshot.training_history
    ]
    if not source:
        source = [
            (row.get("timestamp_utc"), mapping(row.get("evaluators")))
            for row in snapshot.history
        ]
    rows = []
    for time, metrics in source:
        for name, result in metrics.items():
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
                        "series": label if evaluator else name + " · " + label,
                    })
    return rows


def render(st: Any, snapshot: BootstrapDashboardSnapshot) -> None:
    """Render the lightweight default page without checkpoint or weight loading."""
    page_header(
        st, snapshot, "Bootstrap", "A clear view of search, records and learning."
    )
    metric_row(
        st,
        [
            ("Generation", snapshot.generation),
            ("Tree nodes", snapshot.tree_nodes),
            ("Active evaluator", snapshot.evaluator_name),
            ("Dataset rows", snapshot.dataset_rows),
            ("Certified · points", snapshot.record.get("current_best_total_points")),
            ("Frontier · points", snapshot.frontier.get("current_best_total_points")),
        ],
    )
    if snapshot.event.get("generation") != snapshot.generation and snapshot.event:
        st.caption(
            "Current saved generation: "
            f"{snapshot.generation}. Latest completed cycle summary: generation "
            f"{snapshot.event.get('generation', 'unknown')}. "
            "History charts retain their recorded cycle boundaries."
        )
    st.caption(snapshot.status_detail)
    worker_strip(st, snapshot)
    from chipiron.environments.morpion.bootstrap.dashboard.pipeline_view import (
        resource_summary,
        schedule_summary,
        score_rows,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import display

    schedule = schedule_summary(snapshot)
    resources = resource_summary(snapshot)
    metric_row(
        st,
        [
            ("Lookahead · cycles", schedule["Lookahead L · ordinary cycles"]),
            (
                "Window cycles completed",
                schedule["Completed ordinary cycles in window"],
            ),
            (
                "Window cycles remaining",
                schedule["Remaining ordinary cycles in window"],
            ),
            (
                "Owner elapsed · seconds",
                resources["Owner elapsed seconds · startup/cleanup included"],
            ),
        ],
    )
    quality = score_rows(snapshot)
    if quality:
        trend(
            st,
            title="Best certified game score · total points versus elapsed seconds",
            rows=quality,
            color=PALETTE["amber"],
            key="overview-quality-elapsed",
        )
    else:
        st.caption(
            "Score versus elapsed time unavailable: associate a runtime with a recorded start and certified observations."
        )
    st.caption(
        "Greek cross starts with 36 points; total points = initial points + moves since start. These exact/terminal scores cover inspected saved observations, not an exhaustive final-tree record. Times are Dataset publication or Growth observation times, not proven discovery times. Elapsed seconds use the declared owner start (or saved owner process creation for a live run), including startup."
    )
    st.caption(
        f"Coverage: {len(snapshot.dataset_history)} recent Dataset artifacts and {len(snapshot.history)} Growth history observations; missing observations are not interpolated."
    )
    st.caption(
        "Certified moves since start: "
        + display(snapshot.record.get("current_best_moves_since_start"))
    )
    left, middle, right = st.columns(3)
    with left:
        trend(
            st,
            title="Certified record progression",
            rows=history_rows(snapshot, "record", "current_best_total_points"),
            color=PALETTE["amber"],
            key="overview-record",
        )
    with middle:
        trend(
            st,
            title="Tree growth",
            rows=history_rows(snapshot, "tree", "num_nodes"),
            color=PALETTE["green"],
            key="overview-tree",
        )
    losses = loss_rows(
        snapshot, str(snapshot.evaluator_name) if snapshot.evaluator_name else None
    )
    with right:
        logarithmic = loss_scale(st, key="overview-loss-scale")
        trend(
            st,
            title="Evaluator learning · saved loss",
            rows=losses,
            color=PALETTE["green"],
            key="overview-loss",
            log_scale=logarithmic,
        )
    st.caption(
        "Certified results and frontier estimates are distinct. Saved training loss does not establish gameplay strength."
    )
