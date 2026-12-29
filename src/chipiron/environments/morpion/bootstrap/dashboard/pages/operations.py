"""Progressively disclosed operational state and existing experiment controls."""

from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap.dashboard.theme import (
    metric_row,
    page_header,
    worker_strip,
)

if TYPE_CHECKING:
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        BootstrapDashboardSnapshot,
    )


def render(st: Any, snapshot: BootstrapDashboardSnapshot) -> None:
    """Keep operational density here, outside the first-screen run summary."""
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.sections.controls import (
        render_controls,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.sections.observability import (
        observability_summary_from_metadata,
        render_observability_section,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.sections.run_control import (
        render_run_control_section,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        display,
        mapping,
        recovery_summary,
    )

    paths = MorpionBootstrapPaths.from_work_dir(snapshot.work_dir)
    page_header(
        st,
        snapshot,
        "Operations",
        "Persistence, scheduling and saved resource evidence.",
    )
    recovery = recovery_summary(snapshot)
    metric_row(
        st,
        [
            ("Durable recovery generation", snapshot.generation),
            ("Recovery root · nodes", snapshot.tree_nodes),
            ("Remaining credit cap · seconds", recovery["remaining_cap_seconds"]),
        ],
    )
    st.caption(
        "Remaining credit is an authenticated upper bound, not permission to restart. Exact accounting and recovery evidence follow."
    )
    st.subheader("Clock evidence and unavailable measurements")
    clock = snapshot.scientific_history.get("clock", {})
    st.write(
        "Measured session duration and scientific credit are separate. Credit rounding is never converted into running time."
    )
    st.dataframe(
        [
            {"Evidence": label, "Seconds": clock.get(field)}
            for label, field in (
                ("Measured native sessions", "active_seconds"),
                ("Accounted budget endpoint", "accounted_seconds"),
                ("Credit adjustments · not running time", "credit_adjustment_seconds"),
            )
        ],
        hide_index=True,
        width="stretch",
    )
    from chipiron.environments.morpion.bootstrap.dashboard.timeline_view import (
        ACTIVE,
        active_available,
        project_rows,
    )

    exact_events = (
        project_rows(snapshot, list(clock.get("events", ())), mode=ACTIVE)
        if active_available(snapshot)
        else []
    )
    if exact_events:
        st.subheader("Exact active-time operational events")
        st.caption(
            "Same-session monotonic evidence plus verified preceding durations. These clocks date operations only; they do not date nearby scientific measurements."
        )
        st.dataframe(
            [
                {
                    "Event": row["event"],
                    "Active elapsed (seconds)": row["time"] * 3600,
                    "Session offset (seconds)": row.get("offset_seconds"),
                    "Recorded wall time": row.get("observed_at"),
                    "Session": row.get("session"),
                    "Source": row.get("source"),
                }
                for row in exact_events
            ],
            hide_index=True,
            width="stretch",
        )
    with st.expander("Authenticated remaining credit"):
        st.caption(
            "Credit is an accounting bound, not active time, cold-restoration proof or restart permission."
        )
        st.json(snapshot.recovery_credit)
    with st.expander("Session identities and clock evidence"):
        st.dataframe(clock.get("segments", ()), hide_index=True, width="stretch")
        st.dataframe(clock.get("events", ()), hide_index=True, width="stretch")
    for reason in clock.get("reasons", ()):
        st.caption(reason)
    st.dataframe(
        [
            {
                "Metric": "Dataset rows",
                "Value": display(snapshot.dataset_rows),
                "Availability": "Recorded"
                if snapshot.dataset_rows is not None
                else "Not retained in the available Dataset status",
            },
            {
                "Metric": "Frontier points",
                "Value": display(snapshot.frontier.get("current_best_total_points")),
                "Availability": "Recorded"
                if snapshot.frontier.get("current_best_total_points") is not None
                else "No supported frontier observation; not zero",
            },
        ],
        hide_index=True,
        width="stretch",
    )
    st.subheader("Scientific timeline and recovery")
    st.dataframe(
        snapshot.scientific_history.get("timeline", ()),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Unknown event timestamps are left empty. Generations and learning rounds are logical progress; wall-clock gaps are not computational credit. Post-checkpoint ordinary progress of the failed parent is not imported."
    )
    st.write(snapshot.active_runtime_label)
    with st.expander("All retained graph-size observations", expanded=True):
        st.dataframe(
            snapshot.scientific_history.get("graph", ()),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Checkpoint manifests authenticate counts but may lack timestamps and generations. They are listed without inventing their positions on the time axis."
        )
    st.subheader("Pipeline")
    worker_strip(st, snapshot, details=True)
    st.caption(
        "Worker liveness remains unknown unless process evidence establishes it. A saved stage status is historical evidence."
    )
    from chipiron.environments.morpion.bootstrap.dashboard.pipeline_view import (
        resource_summary,
        schedule_summary,
    )

    st.caption(snapshot.status_detail)
    for title, values in [
        ("Learning window & model/data age", schedule_summary(snapshot)),
        ("Device, profile & resources", resource_summary(snapshot)),
    ]:
        with st.expander(title, expanded=True):
            st.dataframe(
                [{"Field": k, "Value": display(v)} for k, v in values.items()],
                hide_index=True,
                width="stretch",
            )
    st.caption(
        "Publication generations are not ordinary Growth cycles. Acceptance, candidate selection and activation are separate events. cuda:0 can be AMD/HIP. RSS sums can double-count shared pages; Torch peaks are allocator measurements, not total GPU use. Missing telemetry is unknown."
    )
    with st.expander("Lifecycle & launcher"):
        render_run_control_section(st=st, paths=paths)
    with st.expander("Storage · detailed disk usage"):
        st.caption(
            "Scans artifact sizes only when requested; large runs can take a moment."
        )
        if st.button("Measure storage"):
            from chipiron.environments.morpion.bootstrap.dashboard.history_view import (
                build_disk_usage_summary,
            )
            from chipiron.environments.morpion.bootstrap.dashboard.sections.disk_usage import (
                render_disk_usage_section,
            )

            with st.spinner("Measuring stored artifacts…"):
                render_disk_usage_section(
                    st=st, summary=build_disk_usage_summary(snapshot.work_dir)
                )
    with st.expander("Performance & scaling"):
        if st.checkbox("Load performance measurements"):
            from chipiron.environments.morpion.bootstrap.dashboard.performance_view import (
                render_performance,
            )

            render_performance(st, snapshot.work_dir)
    with st.expander("Memory & persistence · checkpoint/export diagnostics"):
        render_observability_section(
            st=st,
            summary=observability_summary_from_metadata(
                mapping(snapshot.run_state.get("metadata"))
            ),
        )
        st.write(
            "Latest checkpoint:",
            snapshot.run_state.get("latest_runtime_checkpoint_path", "unknown"),
        )
        st.json(snapshot.run_state)
    with st.expander("Full history · datasets, evaluator changes and all loss curves"):
        st.caption(
            "Overview keeps recent observations bounded. Full history is loaded only on request."
        )
        if st.checkbox("Load full historical analysis"):
            render_full_history(st, paths)
    if snapshot.pipeline_mode == "single_process":
        with st.expander("Modify running experiment"):
            try:
                render_controls(st, snapshot.work_dir, snapshot)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                st.error(f"Controls unavailable: {exc}")
    else:
        st.info(
            "Artifact-pipeline monitoring is read-only. Scheduling and settings belong to the canonical launcher."
        )
    with st.expander("Debug · effective configuration and raw artifact paths"):
        st.code(str(snapshot.work_dir))
        st.write("Configured baseline")
        st.json(snapshot.config)
        st.write("Prepared manifest")
        st.json(snapshot.manifest)
        st.write("Pipeline dataset / training status")
        st.json(snapshot.dataset)
        st.json(snapshot.training)
        st.write("Run metadata (effective runtime and applied controls)")
        st.json(mapping(snapshot.run_state.get("metadata")))
        from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
            read_artifact,
        )

        errors: list[str] = []
        st.write("Current requested control")
        st.json(read_artifact(snapshot.work_dir / "control.json", errors))
        st.write("Launcher and worker artifacts (recorded state; not live telemetry)")
        for relative in (
            "launcher_process_state.json",
            "launch_started.json",
            "launch_finished.json",
            "pipeline/reevaluation_cursor.json",
        ):
            st.caption(relative)
            st.json(read_artifact(snapshot.work_dir / relative, errors))
        st.write("stdout log:", str(paths.launcher_stdout_log_path))
        st.write("stderr log:", str(paths.launcher_stderr_log_path))
        for error in errors:
            st.warning(error)


def render_full_history(st: Any, paths: Any) -> None:
    """Retain the original reusable scientific history plots behind a lazy action."""
    from chipiron.environments.morpion.bootstrap.dashboard.data_cache import (
        cached_build_morpion_bootstrap_dashboard_data,
        cached_dashboard_data_freshness_tokens,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.formatting import (
        downsample_loss_series_by_name,
        downsample_series,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.plot import (
        plot_active_evaluator,
        plot_certified_record_score,
        plot_dataset_size,
        plot_evaluator_losses,
        plot_tree_size,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.sections.plot import (
        render_plot,
    )

    try:
        with st.spinner("Loading historical artifacts…"):
            data = cached_build_morpion_bootstrap_dashboard_data(
                str(paths.work_dir), cached_dashboard_data_freshness_tokens(paths)
            )
        for plot, series in (
            (plot_tree_size, data.tree_num_nodes),
            (plot_dataset_size, data.dataset_num_rows),
            (plot_active_evaluator, data.active_evaluator),
            (plot_certified_record_score, data.certified_record_score),
        ):
            render_plot(
                st, lambda plot=plot, series=series: plot(downsample_series(series))
            )
        logarithmic = st.checkbox("Log scale for loss")
        render_plot(
            st,
            lambda: plot_evaluator_losses(
                downsample_loss_series_by_name(data.evaluator_loss_by_name),
                log_scale=logarithmic,
            ),
        )
        st.caption(
            "All recorded generations; plots retain the existing display downsampling."
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        st.error(f"Historical artifacts unavailable: {exc}")
