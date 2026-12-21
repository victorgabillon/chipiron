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
)

from .overview import loss_plot_rows, loss_rows, loss_scale, trend

if TYPE_CHECKING:
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        BootstrapDashboardSnapshot,
    )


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

    st.subheader("Candidate continuation lineages")
    st.dataframe(candidate_lineages(snapshot), hide_index=True, width="stretch")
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
    render_all_evaluator_losses(st, snapshot, log_scale=logarithmic)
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
            + " · lower validation loss is better within the same objective and dataset."
        )
        st.dataframe(
            sorted(comparison, key=lambda row: row["Validation loss"]),
            hide_index=True,
            width="stretch",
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
    losses = loss_rows(snapshot, selected)
    trend(
        st,
        title="Learning history · " + selected,
        rows=losses,
        color=PALETTE["green"],
        key="evaluator-loss",
        log_scale=logarithmic,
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
    st: Any, snapshot: BootstrapDashboardSnapshot, *, log_scale: bool = False
) -> None:
    """Keep each evaluator identifiable by color, with train/validation line styles."""
    import plotly.express as px

    rows = loss_rows(snapshot)
    if not rows:
        st.caption("Waiting for the first saved observation.")
        return
    rows = loss_plot_rows(st, rows, log_scale=log_scale)
    for row in rows:
        row["evaluator"], row["split"] = row["series"].rsplit(" · ", 1)
    figure = px.line(
        rows,
        x="time",
        y="value",
        color="evaluator",
        line_dash="split",
        color_discrete_sequence=px.colors.qualitative.Safe,
        markers=True,
        height=420,
        labels={
            "time": "Recorded training time",
            "value": "Loss",
            "evaluator": "Evaluator",
            "split": "Split",
        },
    )
    figure.update_layout(
        margin={"l": 8, "r": 8, "t": 12, "b": 8}, legend_title_text="Evaluator · split"
    )
    figure.update_yaxes(type="log" if log_scale else "linear")
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displayModeBar": False},
        key="evaluator-all-losses",
    )
