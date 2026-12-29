"""Shared display bounds and fail-closed session placement, without workspace I/O."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from chipiron.environments.morpion.bootstrap.dashboard.experiment_clock import (
    ActiveSpan,
)
from chipiron.environments.morpion.bootstrap.dashboard.timeline_view import (
    active_available,
    project_rows,
    time_origin,
    timeline_axis,
    timeline_status,
)

START = datetime(2026, 12, 28, 8, tzinfo=UTC)
HOUR = timedelta(hours=1)


def snapshot(
    *, rows: tuple = (), spans: tuple = (), complete: bool = True
) -> SimpleNamespace:
    """Supply only retained observations and reader-authenticated clock evidence."""
    return SimpleNamespace(
        scientific_history={
            "records": rows,
            "clock": {
                "spans": spans,
                "complete": complete,
                "prefix_complete": complete,
                "reasons": () if complete else ("Missing parent intervals",),
                "segments": tuple(
                    {"key": span.key, "run": "run", "session": span.key}
                    for span in spans
                ),
            },
        },
        training_history=(),
        history=(),
        training={},
        record={},
    )


def test_active_pause_pairs_dates_and_keeps_shared_bounds() -> None:
    """Filtering records cannot move the origin or erase the compressed pause."""
    spans = (
        ActiveSpan("a", HOUR, START, START + HOUR),
        ActiveSpan("b", HOUR, START + 9 * HOUR, START + 10 * HOUR),
    )
    rows = (
        {"time": (START + HOUR).isoformat(), "segment": "a"},
        {"time": (START + 9 * HOUR).isoformat(), "segment": "b"},
    )
    data = snapshot(rows=rows, spans=spans)
    axis = timeline_axis(data)
    assert axis["range"] == [0, 2]
    assert "10:00:00 CET → 28 Dec 2026 18:00:00 CET" in axis["ticktext"][1]
    projected = project_rows(data, list(rows))
    assert [row["time"] for row in projected] == [1, 1]
    assert projected[0]["segment"] != projected[1]["segment"]
    assert project_rows(data, [rows[1]]) == [projected[1]]
    assert projected[1]["session"] == "b"


def test_scientific_training_sets_record_only_shared_wall_bounds() -> None:
    """A record-only page still includes earlier accepted training and later history."""
    record = {"time": (START + HOUR).isoformat()}
    data = snapshot(rows=(record,), complete=False)
    data.scientific_history["training"] = ({"updated_at_utc": START.isoformat()},)
    data.history = ({"timestamp_utc": (START + 3 * HOUR).isoformat()},)
    assert time_origin(data) == START
    assert timeline_axis(data, mode="Wall time")["range"] == [0, 3]
    assert project_rows(data, [record], mode="Wall time")[0]["time"] == 1
    assert "Missing parent intervals" in timeline_status(data)


def test_unplaceable_observation_keeps_other_exact_active_positions() -> None:
    """One missing or out-of-interval position cannot erase trustworthy samples."""
    span = ActiveSpan("a", HOUR, START, START + HOUR)
    rows = (
        {"time": START.isoformat()},
        {"time": (START + 3 * HOUR).isoformat()},
        {"value": 5},
    )
    data = snapshot(rows=rows, spans=(span,))
    assert active_available(data)
    assert timeline_axis(data)["range"] == [0, 1]
    placed = project_rows(data, list(rows))
    assert len(placed) == 1 and placed[0]["time"] == 0
    assert "1 of 2" in timeline_status(data)
    assert [
        row["time"] for row in project_rows(data, list(rows), mode="Observation order")
    ] == [1, 2]
    assert [
        row["time"] for row in project_rows(data, list(rows), mode="Wall time")
    ] == [0, 3]


def test_unknown_sessions_do_not_connect_and_branches_stay_separate() -> None:
    """Sparse unknown sessions and explicit distinct branches cannot form false lines."""
    rows = (
        {"time": START.isoformat(), "source": "same"},
        {"time": (START + HOUR).isoformat(), "source": "same"},
    )
    data = snapshot(rows=rows, complete=False)
    values = project_rows(data, list(rows))
    assert values[0]["segment"] != values[1]["segment"]
    branched = [
        {**rows[0], "segment": "session", "branch": branch}
        for branch in ("accepted", "rolled-back")
    ]
    values = project_rows(data, branched)
    assert values[0]["segment"] != values[1]["segment"]


def test_verified_record_and_training_histories_get_lines_without_fake_clocks() -> None:
    """Authenticated scientific history can connect while runtime time stays unknown."""
    from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import (
        history_rows,
        loss_rows,
    )

    records = tuple(
        {
            "time": (START + index * HOUR).isoformat(),
            "moves": index + 10,
            "run_id": "same-run",
            "origin": {"incarnation": "same-incarnation"},
            "inherited": False,
        }
        for index in range(2)
    )
    data = snapshot(rows=records, complete=False)
    data.time_mode = "Observation order"
    data.dataset_history = ()
    rows = history_rows(data, "record", "current_best_moves_since_start")
    projected = project_rows(data, rows)
    assert projected[0]["segment"] == projected[1]["segment"]
    assert [row["value"] for row in projected] == [10, 11]
    assert all(row["session"] is None for row in projected)
    assert not active_available(data)
    assert "not elapsed time" in projected[0]["elapsed_origin"]

    data.training_history = tuple(
        {
            "updated_at_utc": row["time"],
            "evaluator_results": {"linear": {"validation_loss": loss}},
            "_dashboard": {
                "run": "/verified/run",
                "source": f"training/{index}/proposal.json",
                "inherited": False,
                "evidence_status": "accepted",
            },
        }
        for index, (row, loss) in enumerate(zip(records, (3, 2), strict=True))
    )
    losses = loss_rows(data, "linear")
    assert losses[0]["segment"] == losses[1]["segment"]
    assert [row["value"] for row in losses] == [3, 2]
    data.training_history[1]["_dashboard"]["branch"] = "rolled-back"
    losses = loss_rows(data, "linear")
    assert losses[0]["segment"] != losses[1]["segment"]


def test_observation_series_never_erases_known_session_breaks() -> None:
    """Visual history grouping must preserve a verified restart boundary."""
    spans = (
        ActiveSpan("a", HOUR, START, START + HOUR),
        ActiveSpan("b", HOUR, START + 9 * HOUR, START + 10 * HOUR),
    )
    rows = (
        {"time": START.isoformat(), "observation_series": "same-history"},
        {"time": (START + 9 * HOUR).isoformat(), "observation_series": "same-history"},
    )
    data = snapshot(rows=rows, spans=spans, complete=False)
    values = project_rows(data, list(rows), mode="Observation order")
    assert values[0]["segment"] != values[1]["segment"]


def test_clock_drift_needs_measured_offset_and_preserves_independent_date() -> None:
    """No inferred wall anchor or discarded observed date across a clock change."""
    row = {"segment": "drift", "offset_seconds": 1800, "time": START.isoformat()}
    data = snapshot(rows=(row,), spans=(ActiveSpan("drift", HOUR),))
    assert active_available(data)
    value = project_rows(data, [row])[0]
    assert value["time"] == 0.5 and value["observed_at"] == START.isoformat()
    data.scientific_history["records"] = (
        {"time": START.isoformat(), "segment": "drift"},
    )
    assert active_available(data)
    assert project_rows(data, list(data.scientific_history["records"])) == []


def test_terminal_refresh_and_missing_times_never_create_observations() -> None:
    """Snapshot refresh time is not a scientific sample or a range endpoint."""
    row = {"time": START.isoformat()}
    data = snapshot(rows=(row,), complete=False)
    data.updated_at = (START + 10 * HOUR).isoformat()
    before = timeline_axis(data)
    data.updated_at = (START + 11 * HOUR).isoformat()
    assert timeline_axis(data) == before
    assert (
        project_rows(
            data, [{"time": None}, {"time": START.replace(tzinfo=None).isoformat()}]
        )
        == []
    )


def test_touching_sessions_require_identity_but_explicit_offsets_work() -> None:
    """A shared boundary timestamp cannot identify its session by proximity."""
    spans = (
        ActiveSpan("a", HOUR, START, START + HOUR),
        ActiveSpan("b", HOUR, START + HOUR, START + 2 * HOUR),
    )
    row = {"time": (START + HOUR).isoformat()}
    data = snapshot(rows=(row,), spans=spans)
    assert active_available(data)
    assert project_rows(data, [row]) == []
    row["segment"] = "b"
    assert active_available(data)
    assert project_rows(data, [row])[0]["time"] == 1


def test_wall_view_preserves_unique_anchored_session_breaks() -> None:
    """Wall mode can use known intervals without claiming cumulative completeness."""
    span = ActiveSpan("a", HOUR, START, START + HOUR)
    rows = ({"time": START.isoformat()}, {"time": (START + HOUR).isoformat()})
    data = snapshot(rows=rows, spans=(span,), complete=False)
    values = project_rows(data, list(rows), mode="Wall time")
    assert values[0]["segment"] == values[1]["segment"]
    assert values[0]["session"] == "a" and values[0]["run"] == "run"


def test_projection_preserves_inputs_and_rejects_conflicting_offset() -> None:
    """An explicit elapsed measurement must agree exactly with a trusted anchor."""
    span = ActiveSpan("a", HOUR, START, START + HOUR)
    row = {"time": START.isoformat(), "segment": "a", "offset_seconds": 1}
    data = snapshot(rows=(row,), spans=(span,))
    original = dict(row)
    assert active_available(data)
    assert project_rows(data, [row]) == []
    result = project_rows(data, [row], mode="Wall time")
    assert result[0]["time"] == 0
    assert row == original


def test_eight_hours_without_training_reports_remain_active() -> None:
    """Sparse observations within a verified running session are not an interruption."""
    span = ActiveSpan("silent", 8 * HOUR, START, START + 8 * HOUR)
    rows = ({"time": START.isoformat()}, {"time": (START + 8 * HOUR).isoformat()})
    data = snapshot(rows=rows, spans=(span,))
    assert active_available(data)
    assert timeline_axis(data)["range"] == [0, 8]
    placed = project_rows(data, list(rows))
    assert [row["time"] for row in placed] == [0, 8]
    assert placed[0]["segment"] == placed[1]["segment"]


def test_order_is_gap_free_shared_and_stable_under_filters() -> None:
    """Dates separated by days get ordinal ranks without claiming active time."""
    rows = tuple(
        {"time": (START + index * 100 * HOUR).isoformat()} for index in range(3)
    )
    data = snapshot(rows=rows, complete=False)
    data.time_mode = "Observation order"
    assert timeline_axis(data)["range"] == [1, 3]
    values = project_rows(data, list(rows))
    assert [row["time"] for row in values] == [1, 2, 3]
    assert project_rows(data, [rows[1]]) == [values[1]]
    assert "not elapsed time" in values[1]["elapsed_origin"]
    assert "does not establish downtime" in timeline_status(data)
    assert timeline_axis(data, mode="Wall time")["range"] == [0, 200]
    data.updated_at = (START + 1000 * HOUR).isoformat()
    assert project_rows(data, list(rows)) == values


def test_operational_offsets_work_without_any_wall_anchor() -> None:
    """A complete measured prefix is enough for exact offsets, not arbitrary dates."""
    data = snapshot(spans=(ActiveSpan("old", 2 * HOUR), ActiveSpan("current", HOUR)))
    data.scientific_history["clock"]["complete"] = False
    rows = [
        {"segment": "current", "offset_seconds": 1800, "event": "Cleanup", "time": None}
    ]
    values = project_rows(data, rows)
    assert values[0]["time"] == 2.5
    assert values[0]["observed_at"] is None
    assert values[0]["paris_time"] == "Wall time unavailable"
    assert project_rows(data, rows, mode="Wall time") == []
    assert project_rows(data, rows, mode="Observation order") == []
    data.scientific_history["clock"]["prefix_complete"] = False
    assert not active_available(data)
    assert project_rows(data, rows) == []
