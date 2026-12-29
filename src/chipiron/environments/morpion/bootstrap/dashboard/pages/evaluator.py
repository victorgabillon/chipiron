"""Active-model provenance and generation-specific learning diagnostics."""

from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap.dashboard.theme import (
    PALETTE,
    metric_row,
    page_header,
)
from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
    active_model_summary,
    display,
    mapping,
    number,
    timestamp,
)

from .overview import loss_rows, loss_scale, trend

if TYPE_CHECKING:
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        BootstrapDashboardSnapshot,
    )


def model_checkboxes(st: Any, names: list[str]) -> list[str]:
    """Keep every visibility control available, including after hiding all models."""
    st.caption("Models shown")
    show, hide, _space = st.columns([1, 1, 2])
    show_all = show.button("Show all", key="evaluator_models_show_all")
    hide_all = hide.button("Hide all", key="evaluator_models_hide_all")
    previous = st.session_state.get("evaluator_models", names)
    columns = st.columns(3)
    chosen = []
    for index, name in enumerate(names):
        key = "evaluator_model:" + name
        if show_all or hide_all:
            st.session_state[key] = show_all
        elif key not in st.session_state:
            st.session_state[key] = name in previous
        if columns[index % len(columns)].checkbox(name, key=key):
            chosen.append(name)
    return chosen


def render(st: Any, snapshot: BootstrapDashboardSnapshot) -> None:
    """Separate the active bundle's provenance from planned or subsequent training."""
    from chipiron.environments.morpion.bootstrap.dashboard.sections.evaluator_diagnostics import (
        render_evaluator_training_diagnostics_section,
    )

    page_header(
        st,
        snapshot,
        "Evaluator",
        "Model identity, learning evidence and the data behind it.",
    )
    summary = active_model_summary(snapshot)
    with st.container(border=True):
        st.caption("ACTIVE EVALUATOR")
        st.subheader(display(snapshot.evaluator_name))
        metric_row(
            st,
            [
                ("Model generation", summary["Generation"]),
                ("Source", summary["Model source"]),
                ("Parameters", summary["Parameter count"]),
            ],
        )
        st.caption("Architecture: " + display(summary["Architecture"]))
        st.caption(
            "Active bundle validation loss: "
            + display(summary["Validation loss"])
            + " · objective: "
            + display(summary["Loss name"])
            + " · model source generation: "
            + display(summary["Source generation"])
            + ". Latest accepted training generation: "
            + display(snapshot.training.get("generation"))
            + ". Acceptance and activation are distinct; metrics below identify their own source."
        )
        st.caption(
            "Representation: "
            + display(summary["Representation"])
            + " · relation_bias_scale: "
            + display(summary["relation_bias_scale"])
        )
        with st.expander("Active model provenance"):
            st.dataframe(
                [
                    {"Field": key, "Value": display(value)}
                    for key, value in summary.items()
                ],
                hide_index=True,
                width="stretch",
            )
            st.json(snapshot.active_model)
            st.json(snapshot.model_manifest)
            st.json(snapshot.model_args)
    configured = mapping(mapping(snapshot.config.get("evaluators")).get("evaluators"))
    results = mapping(snapshot.training.get("evaluator_results"))
    names = sorted(
        set(configured)
        | set(results)
        | ({str(snapshot.evaluator_name)} if snapshot.evaluator_name else set())
    )
    if not names:
        st.info("No configured or trained evaluator metadata is available yet.")
        return
    from chipiron.environments.morpion.bootstrap.dashboard.pipeline_view import (
        candidate_lineages,
        resource_summary,
    )

    with st.expander("Candidate continuation lineages"):
        st.dataframe(candidate_lineages(snapshot), hide_index=True, width="stretch")
    retained = tuple(
        row
        for row in snapshot.training_history
        + tuple(snapshot.scientific_history.get("historical_training", ()))
        if mapping(row.get("_dashboard")).get("attempt_id")
    )
    with st.expander(
        f"Retained candidate histories · {len(retained)} training observations"
    ):
        st.caption(
            "Selected ancestry and rolled-back ancestor acceptances are separate. A historical acceptance does not activate a descendant model."
        )
        st.dataframe(
            [
                {
                    "Candidate": name,
                    "Learning round": mapping(row.get("_dashboard")).get(
                        "learning_round"
                    ),
                    "Generation": row.get("generation"),
                    "History": mapping(row.get("_dashboard")).get(
                        "branch", "selected ancestry"
                    ),
                    "Validation loss": mapping(result).get("validation_loss"),
                    "Train loss": mapping(result).get("train_loss"),
                    "Source": mapping(row.get("_dashboard")).get("source"),
                }
                for row in retained
                for name, result in mapping(row.get("evaluator_results")).items()
            ],
            hide_index=True,
            width="stretch",
        )
    with st.expander("Configured versus reported execution"):
        st.dataframe(
            [
                {"Field": key, "Value": display(value)}
                for key, value in resource_summary(snapshot).items()
            ],
            hide_index=True,
            width="stretch",
        )
    st.caption(
        "Each candidate continues its own saved lineage. Selection does not establish activation. Loss curves span changing validation populations and are diagnostics, not a shared test-set ranking."
    )
    st.subheader("All evaluator loss curves")
    logarithmic = loss_scale(st, key="evaluator-loss-scale")
    axis = st.radio(
        "Learning X-axis",
        (
            "Shared experiment axis",
            "Learning round",
        ),
        horizontal=True,
        key="evaluator_learning_axis",
    )
    st.caption(
        "Connected curves follow each candidate's retained history. Rolled-back acceptances have separate curves. Datasets change across rounds; losses are not a common test-set ranking."
    )
    chosen_models = model_checkboxes(st, names)
    show_training = st.checkbox(
        "Include training loss", value=False, key="evaluator_show_train"
    )
    render_all_evaluator_losses(
        st,
        snapshot,
        log_scale=logarithmic,
        axis=axis,
        models=chosen_models,
        show_training=show_training,
    )
    if snapshot.time_mode == "Active elapsed":
        with st.expander(
            "All retained losses · including unplaced active-time observations"
        ):
            st.caption(
                "Original dates and rounds remain independent evidence. Missing active positions do not erase saved measurements."
            )
            st.dataframe(
                [
                    {
                        "Evaluator": name,
                        "Validation loss": mapping(result).get("validation_loss"),
                        "Train loss": mapping(result).get("train_loss"),
                        "Recorded date": row.get("updated_at_utc"),
                        "Round": mapping(row.get("_dashboard")).get("round"),
                        "Source": mapping(row.get("_dashboard")).get(
                            "source", "Legacy saved training"
                        ),
                    }
                    for row in snapshot.training_history
                    for name, result in mapping(row.get("evaluator_results")).items()
                ],
                hide_index=True,
                width="stretch",
            )
    undated = [
        row
        for row in snapshot.training_history
        if timestamp(row.get("updated_at_utc")) is None
    ]
    if undated:
        with st.expander(f"{len(undated)} training observations without dates"):
            st.caption(
                "These saved values have no trustworthy time position and are not plotted."
            )
            st.dataframe(
                [
                    {
                        "Evaluator": name,
                        "Validation loss": mapping(result).get("validation_loss"),
                        "Train loss": mapping(result).get("train_loss"),
                        "Generation": row.get("generation"),
                        "Source": mapping(row.get("_dashboard")).get(
                            "source", "Legacy saved training"
                        ),
                    }
                    for row in undated
                    for name, result in mapping(row.get("evaluator_results")).items()
                ],
                hide_index=True,
                width="stretch",
            )
    with st.expander("Accepted training identities and model activations"):
        st.dataframe(
            [mapping(row.get("_dashboard")) for row in snapshot.training_history],
            hide_index=True,
        )
        st.caption(
            "Activation epochs establish model binding, independently of training acceptance. Exact activation wall times are unavailable where not retained."
        )
        st.dataframe(
            snapshot.scientific_history.get("activations", ()), hide_index=True
        )
    comparison: list[dict[str, Any]] = [
        {
            "Evaluator": name,
            "Validation loss": number(mapping(result).get("validation_loss")),
            "Validation MAE": number(mapping(result).get("validation_mae")),
            "Objective": mapping(result).get("loss_name"),
            "Validation rows": mapping(result).get("num_validation_samples"),
        }
        for name, result in results.items()
        if number(mapping(result).get("validation_loss")) is not None
    ]
    if comparison:
        st.caption(
            "Latest saved training comparison · generation "
            + display(snapshot.training.get("generation"))
            + " · grouped by objective, then sorted by loss. Cross-cohort comparisons are not rankings."
        )
        st.dataframe(
            sorted(
                comparison,
                key=lambda row: (str(row["Objective"]), row["Validation loss"]),
            ),
            hide_index=True,
            width="stretch",
        )
    provenance = mapping(snapshot.training.get("_dashboard"))
    st.caption(
        "Accepted attempt: "
        + display(provenance.get("attempt_id"))
        + " · learning round "
        + display(provenance.get("learning_round"))
    )
    if provenance.get("dataset"):
        with st.expander("Exact comparison cohort"):
            st.json(provenance["dataset"])
    else:
        st.caption(
            "Shared comparison cohort is not established by this legacy observation."
        )
    selected = st.selectbox(
        "Inspect evaluator",
        names,
        index=names.index(str(snapshot.evaluator_name))
        if str(snapshot.evaluator_name) in names
        else 0,
    )
    result = mapping(results.get(selected))
    metrics = result
    if not metrics:
        metrics = mapping(mapping(snapshot.event.get("evaluators")).get(selected))
    st.caption(
        "Latest saved training · generation "
        + display(snapshot.training.get("generation", snapshot.event.get("generation")))
    )
    metric_row(
        st,
        [
            ("Train loss", metrics.get("train_loss", result.get("final_loss"))),
            ("Validation loss", metrics.get("validation_loss")),
            ("Objective", metrics.get("loss_name", result.get("loss_name"))),
            ("Train MAE", metrics.get("train_mae")),
            ("Validation MAE", metrics.get("validation_mae")),
        ],
    )
    st.caption(
        "Validation loss uses the configured objective on that generation's Dataset. Values across generations are descriptive."
    )
    losses = [
        row
        for row in loss_rows(snapshot, selected, axis=axis)
        if show_training or row.get("split") == "Validation"
    ]
    trend(
        st,
        title="Learning history · " + selected,
        rows=losses,
        color=PALETTE["green"],
        key="evaluator-loss",
        log_scale=logarithmic,
        x_title=axis,
        snapshot=snapshot,
    )
    metric_row(
        st,
        [
            ("Training rows", metrics.get("num_train_samples")),
            ("Validation rows", metrics.get("num_validation_samples")),
            ("Epochs", metrics.get("num_epochs")),
            ("Learning rate", metrics.get("learning_rate")),
        ],
    )
    st.caption(
        "Loss and MAE describe the recorded dataset; lower supervised loss does not establish stronger gameplay."
    )
    if st.checkbox("Load detailed evaluator diagnostics"):
        render_evaluator_training_diagnostics_section(
            st=st, work_dir=snapshot.work_dir, selected_evaluator_name=selected
        )
    with st.expander("Training artifact details"):
        st.write("Configured next training (not active-bundle provenance)")
        st.json(mapping(configured.get(selected)))
        st.write("Latest saved training result")
        st.json(result)
        st.write("Training status and dataset provenance")
        st.json(snapshot.training)
        st.json(snapshot.dataset)


def render_all_evaluator_losses(
    st: Any,
    snapshot: BootstrapDashboardSnapshot,
    *,
    log_scale: bool = False,
    axis: str = "Shared experiment axis",
    models: list[str] | None = None,
    show_training: bool = False,
) -> None:
    """Show validation first and preserve shared bounds and session breaks."""
    if models == []:
        st.info(
            "All evaluators are hidden. Tick a model or choose Show all to restore the curves."
        )
        return
    all_rows = loss_rows(snapshot, axis=axis)
    model_names = sorted({row["evaluator"] for row in all_rows})
    styles = (
        ("#0072B2", "circle", "solid"),
        ("#D55E00", "square", "dash"),
        ("#8B2F97", "diamond", "dot"),
        ("#007A3D", "triangle-up", "dashdot"),
        ("#D03A83", "triangle-down", "longdash"),
        ("#A07800", "pentagon", "longdashdot"),
        ("#008C95", "hexagon", "solid"),
        ("#332288", "cross", "dash"),
        ("#222222", "x", "dot"),
    )
    model_styles = {
        name: styles[index % len(styles)] for index, name in enumerate(model_names)
    }
    rows = [
        {
            **row,
            "series": row["series"]
            if show_training
            else row["evaluator"]
            + (" · rolled back" if row.get("branch") == "rolled-back" else ""),
            "color": model_styles[row["evaluator"]][0],
            "marker_symbol": model_styles[row["evaluator"]][1]
            + (
                "-open"
                if row.get("split") == "Train" or row.get("branch") == "rolled-back"
                else ""
            ),
            "marker_size": 7,
            "line_dash": "dash"
            if row.get("branch") == "rolled-back"
            else "2px,2px"
            if row.get("split") == "Train"
            else model_styles[row["evaluator"]][2],
        }
        for row in all_rows
        if (show_training or row.get("split") == "Validation")
        and (models is None or row.get("evaluator") in models)
    ]
    trend(
        st,
        title="Evaluator learning · "
        + ("training and validation" if show_training else "validation"),
        rows=rows,
        color=PALETTE["green"],
        key="evaluator-all-losses",
        log_scale=log_scale,
        height=520,
        x_title=axis,
        snapshot=snapshot,
    )
    st.caption(
        "Each evaluator keeps its color and marker when hidden or restored. Training uses open markers and fine dotted lines; rolled-back history remains separately labelled with open markers."
    )
