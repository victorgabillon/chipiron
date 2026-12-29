"""Continuation views reuse ancestry and never reconstruct missing science."""

import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import (
    history_rows,
    loss_rows,
)
from chipiron.environments.morpion.bootstrap.dashboard.performance_evidence import (
    EvidenceReader,
)
from chipiron.environments.morpion.bootstrap.dashboard.scientific_history import (
    continuation_context,
    load_scientific_history,
)
from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
    load_dashboard_snapshot,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    object_digest,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write(root: Path, path: str, data: dict[str, Any]) -> dict[str, str]:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data).encode()
    target.write_bytes(raw)
    return {"path": path, "sha256": hashlib.sha256(raw).hexdigest()}


def _derived(root: Path) -> dict[str, Any]:
    prefix = "genesis/live-continuation/example"
    credit = {
        "authorized_seconds": 100,
        "charged_seconds": 30,
        "remaining_seconds": 70,
        "parent_consumed_seconds": 29.5,
    }
    parent = {
        "generation": 10,
        "tree_size_at_last_save": 120,
        "last_save_unix_s": 1700000000,
        "metadata": {
            "live_checkpoint_v1": {"mode": "live", "incarnation": "parent"},
            "managed_sessions_v1": {"active": {"id": "old"}, "authorized_seconds": 100},
        },
    }
    refs = [
        _write(root, prefix + "/parent/run_state.json", parent),
        _write(
            root,
            prefix + "/parent/bootstrap_config.json",
            {
                "metadata": {"managed_sessions_v1": {"old": True}},
                "runtime": {"live_checkpoint_reserve_seconds": 20},
            },
        ),
        _write(
            root,
            prefix + "/parent/resource_monitor/session_1.json",
            {"budget_elapsed_seconds": 29.5, "reason": "persistent_worker_failed"},
        ),
    ]
    request = {
        "parent": "/never/open/external/parent",
        "target": str(root),
        "target_producer": {"revision": "new"},
        "source_producer": {"revision": "old"},
        "credit": credit,
        "parent_root_sha256": refs[0]["sha256"],
        "launch": {"id": "old"},
        "endpoint": {
            "native_session": "1",
            "consumed_seconds": 29.5,
            "reason": "persistent_worker_failed",
        },
    }
    origin = {
        "contract": "failed-live-checkpoint-continuation-v1",
        "target": str(root),
        "enrollment": {"enrollment_id": "new", "work_dir": str(root)},
        "config_hash": "recipe",
        "request": request,
        "request_sha256": object_digest(request),
        "credit": credit,
        "target_producer": request["target_producer"],
        "source_producer": request["source_producer"],
        "evidence": refs,
        "parent_capability": {"old": True},
    }
    ref = _write(root, prefix + "/origin.json", origin)
    state = {
        "generation": 12,
        "tree_size_at_last_save": 130,
        "last_save_unix_s": 1700001000,
        "metadata": {
            "bootstrap_config_hash": "recipe",
            "live_checkpoint_v1": {"mode": "live", "incarnation": "new"},
            "managed_sessions_v1": {"enrollment_id": "new", "live_continuation": ref},
        },
    }
    _write(root, "run_state.json", state)
    return state


def test_derived_timeline_separates_recovery_credit_and_live(tmp_path: Path) -> None:
    """The restored cut, current live frame and consumed credit remain distinct."""
    state = _derived(tmp_path)
    live = {
        **state,
        "generation": 14,
        "metadata": {**state["metadata"], "tree": {"node_count": 155}},
    }
    reader = EvidenceReader(tmp_path, [])
    before = (tmp_path / "run_state.json").read_bytes()
    view = load_scientific_history(reader, live)
    assert [row["nodes"] for row in view["graph"]] == [120, 130, 155]
    assert view["graph"][-1]["time"] is None
    assert view["origin"]["credit"]["remaining_seconds"] == 70
    assert any("rolled back" in row["event"] for row in view["timeline"])
    assert not reader.warnings
    assert (tmp_path / "run_state.json").read_bytes() == before


@pytest.mark.parametrize("damage", ["missing", "corrupt", "escaped", "credit"])
def test_derived_history_refuses_untrusted_ancestry(
    tmp_path: Path, damage: str
) -> None:
    """Missing or altered ancestry never authorizes an inherited-history claim."""
    state = _derived(tmp_path)
    ref = state["metadata"]["managed_sessions_v1"]["live_continuation"]
    path = tmp_path / ref["path"]
    if damage == "missing":
        path.unlink()
    elif damage == "corrupt":
        path.write_text("{")
    elif damage == "escaped":
        ref["path"] = "../outside.json"
        _write(tmp_path, "run_state.json", state)
    else:
        origin = json.loads(path.read_text())
        origin["credit"]["remaining_seconds"] = 80
        origin["request"]["credit"]["remaining_seconds"] = 80
        origin["request_sha256"] = object_digest(origin["request"])
        state["metadata"]["managed_sessions_v1"]["live_continuation"] = _write(
            tmp_path, ref["path"], origin
        )
        _write(tmp_path, "run_state.json", state)
    reader = EvidenceReader(tmp_path, [])
    assert continuation_context(reader) == ({}, {})
    assert reader.warnings


def test_historical_observations_and_losses_remain_available(tmp_path: Path) -> None:
    """Older journals remain readable, with gaps rather than invented samples."""
    _write(tmp_path, "bootstrap_config.json", {})
    _write(tmp_path, "run_state.json", {"generation": 5, "tree_size_at_last_save": 30})
    events = [
        {
            "generation": 1,
            "timestamp_utc": "2026-01-01T00:00:00Z",
            "tree": {"num_nodes": 10},
            "evaluators": {"linear": {"train_loss": 2.0}},
        },
        {
            "generation": 3,
            "timestamp_utc": "2026-01-01T00:01:00Z",
            "tree": {"num_nodes": 20},
        },
    ]
    (tmp_path / "history.jsonl").write_text(
        "\n".join(json.dumps(row) for row in events)
    )
    snapshot = load_dashboard_snapshot(tmp_path)
    assert [row["value"] for row in history_rows(snapshot, "tree", "num_nodes")] == [
        10,
        20,
        30,
    ]
    assert len(loss_rows(snapshot)) == 1
    assert loss_rows(snapshot, axis="Learning round") == []


def test_checkpoint_counts_have_no_fabricated_date(tmp_path: Path) -> None:
    """Hash-bound manifests contribute counts but not filesystem timestamps."""
    ref = _write(
        tmp_path,
        "pipeline/live_checkpoint_v1/cuts/test/checkpoint/manifest.json",
        {"total_node_count": 99},
    )
    _write(
        tmp_path,
        "run_state.json",
        {"metadata": {"live_checkpoint_v1": {"mode": "live", "closure": [ref]}}},
    )
    view = load_scientific_history(EvidenceReader(tmp_path, []), {})
    assert view["graph"] == (
        {
            "kind": "Retained checkpoint manifest · time unknown",
            "nodes": 99,
            "generation": None,
            "time": None,
            "source": ref["path"],
        },
    )
    (tmp_path / ref["path"]).write_text('{"total_node_count":999}')
    assert not load_scientific_history(EvidenceReader(tmp_path, []), {})["graph"]


def test_live_model_binding_replaces_stale_genesis_projection(tmp_path: Path) -> None:
    """The active Transformer must not inherit the seed's linear architecture."""
    source = {
        "generation": 12,
        "cycle": 2,
        "incumbent_epoch": 3,
        "publication_id": "bound",
    }
    model = {
        "name": "transformer",
        "generation": 11,
        "source_generation": 11,
        "source": "local_training",
        "path": "models/transformer",
        "sha256": "a" * 64,
    }
    ref = _write(
        tmp_path, "proofs/source.json", {**source, "id": "bound", "model": model}
    )
    _write(
        tmp_path,
        "models/transformer/morpion_manifest.json",
        {"model_kind": "transformer"},
    )
    _write(
        tmp_path,
        "pipeline/active_model.json",
        {"evaluator_name": "seed", "model_bundle_path": "genesis/seed"},
    )
    _write(
        tmp_path,
        "run_state.json",
        {
            "active_evaluator_name": "transformer",
            "metadata": {
                "live_checkpoint_v1": {
                    "mode": "live",
                    "sources": [{"source": source, "descriptor": ref}],
                }
            },
        },
    )
    snapshot = load_dashboard_snapshot(tmp_path)
    assert snapshot.active_model["generation"] == 11
    assert snapshot.active_model["model_sha256"] == "a" * 64
    assert snapshot.model_manifest["model_kind"] == "transformer"
    assert snapshot.evaluator_name == "transformer"


def test_relative_axes_share_reference_and_preserve_absolute_hover(
    tmp_path: Path,
) -> None:
    """Record, learning and graph use one elapsed origin, including inherited data."""
    from dataclasses import replace

    from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import (
        relative_rows,
    )

    snapshot = replace(
        load_dashboard_snapshot(tmp_path),
        time_mode="Wall time",
        scientific_history={"records": [{"time": "2026-01-01T10:00:00Z"}]},
        training_history=(
            {
                "updated_at_utc": "2026-01-01T11:00:00Z",
                "evaluator_results": {"linear": {"train_loss": 2.0}},
            },
        ),
    )
    loss = loss_rows(snapshot)[0]
    assert loss["time"] == 1
    assert loss["observed_at"] == "2026-01-01T11:00:00Z"
    record = relative_rows(snapshot, [{"time": "2026-01-01T10:30:00Z", "value": 40}])[0]
    assert record["time"] == 0.5
    assert record["observed_at"] == "2026-01-01T10:30:00Z"


@pytest.mark.parametrize("mode, position", [("Wall time", 0), ("Observation order", 1)])
def test_tree_elapsed_plot_does_not_date_undated_live_sample(
    tmp_path: Path, mode: str, position: int
) -> None:
    """Undated live counters remain unplaced, even when a caller supplies refresh time."""
    from dataclasses import replace
    from datetime import UTC, datetime

    from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import (
        tree_rows,
    )

    snapshot = replace(
        load_dashboard_snapshot(tmp_path),
        time_mode=mode,
        scientific_history={
            "graph": [
                {
                    "kind": "Restored parent checkpoint",
                    "nodes": 100,
                    "time": "2026-01-01T10:00:00Z",
                    "source": "parent",
                },
                {
                    "kind": "Retained checkpoint manifest",
                    "nodes": 150,
                    "time": None,
                    "source": "manifest",
                },
                {
                    "kind": "Current live observation",
                    "nodes": 180,
                    "time": None,
                    "source": "live.json",
                },
            ]
        },
    )
    rows = tree_rows(snapshot, observed_at=datetime(2026, 1, 1, 13, tzinfo=UTC))
    assert [(row["time"], row["value"]) for row in rows] == [(position, 100)]
    assert rows == tree_rows(
        snapshot, observed_at=datetime(2026, 1, 2, 8, 49, tzinfo=UTC)
    )


def test_plot_breaks_restarts_and_supports_keyboard_inspection(tmp_path: Path) -> None:
    """Equal restart coordinates and repeated rounds cannot join scientific branches."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
import streamlit as st
from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import trend
rows = [
    {"time": 1, "value": 4, "series": "Validation", "segment": "parent/a", "branch": "parent", "source": "accepted/old", "paris_time": "28 Dec 2026 10:00 CET"},
    {"time": 1, "value": 2, "series": "Validation", "segment": "child/b", "branch": "child", "source": "accepted/new", "paris_time": "28 Dec 2026 18:00 CET"},
]
trend(st, title="Restart", rows=rows, color="#006757", key="restart")
""").run()
    assert not app.exception
    figure = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert len(figure["data"]) == 2
    assert all(
        trace["x"] == [1] and trace["connectgaps"] is False for trace in figure["data"]
    )
    app.selectbox(key="restart-observation").set_value(1).run()
    assert not app.exception
    assert any("accepted/new" in str(item.value) for item in app.json)


def test_failed_header_refresh_changes_only_last_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later browser visit must not advance saved observations or the time range."""
    from dataclasses import replace
    from datetime import UTC, datetime

    from chipiron.environments.morpion.bootstrap.dashboard import theme
    from chipiron.environments.morpion.bootstrap.dashboard.timeline_view import (
        timeline_axis,
    )

    _write(tmp_path, "bootstrap_config.json", {})
    _write(
        tmp_path,
        "run_state.json",
        {
            "generation": 5,
            "tree_size_at_last_save": 30,
            "last_save_unix_s": datetime(2026, 12, 28, 8, tzinfo=UTC).timestamp(),
        },
    )
    snapshot = replace(
        load_dashboard_snapshot(tmp_path),
        status="failed",
        updated_at="2026-12-28T09:00:00Z",
    )

    class Capture:
        captions: list[str]
        markup: list[str]
        sources: list[str]
        details: list[str]

        def __init__(self) -> None:
            self.captions = []
            self.markup = []
            self.sources = []
            self.details = []

        def caption(self, value: str, **kwargs: Any) -> None:
            self.captions.append(value)

        def html(self, value: str) -> None:
            self.markup.append(value)

        def expander(self, *args: Any) -> Any:
            from contextlib import nullcontext

            return nullcontext()

        def code(self, value: str) -> None:
            self.sources.append(value)

        def write(self, value: str) -> None:
            self.details.append(value)

        def warning(self, *args: Any) -> None:
            pass

    class Clock(datetime):
        hour = 10

        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return datetime(2026, 12, 28, cls.hour, tzinfo=UTC)

    monkeypatch.setattr(theme, "datetime", Clock)
    first, second = Capture(), Capture()
    axis = timeline_axis(snapshot)
    theme.page_header(first, snapshot, "Overview", "Saved evidence")
    Clock.hour = 11
    theme.page_header(second, snapshot, "Overview", "Saved evidence")
    first_metadata = next(
        value for value in first.markup if 'class="operator-meta"' in value
    )
    second_metadata = next(
        value for value in second.markup if 'class="operator-meta"' in value
    )
    assert "Durable save: 28 Dec 2026 09:00:00 CET" in first_metadata
    assert "Last dated artifact: 28 Dec 2026 10:00:00 CET" in first_metadata
    assert "Checked: 28 Dec 2026 11:00:00 CET" in first_metadata
    assert "Checked: 28 Dec 2026 12:00:00 CET" in second_metadata
    assert (
        first_metadata.replace(
            "Checked: 28 Dec 2026 11:00:00 CET", "Checked: 28 Dec 2026 12:00:00 CET"
        )
        == second_metadata
    )
    assert first_metadata != second_metadata
    assert [value for value in first.markup if value != first_metadata] == [
        value for value in second.markup if value != second_metadata
    ]
    assert first.captions == second.captions
    assert first.sources == second.sources == [str(tmp_path)]
    assert first.details == second.details == [snapshot.status_detail]
    assert snapshot.updated_at == "2026-12-28T09:00:00Z"
    assert timeline_axis(snapshot) == axis


@pytest.mark.parametrize("nodes", [0, 11, 171])
def test_recovery_summary_derives_only_comparable_counts(
    tmp_path: Path, nodes: int
) -> None:
    """Root/live provenance gates subtraction; values and credit never come from labels."""
    from dataclasses import replace

    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        recovery_summary,
    )

    data = replace(
        load_dashboard_snapshot(tmp_path),
        run_state={
            "metadata": {
                "live_checkpoint_v1": {"incarnation": "same"},
                "continuous_pipeline_v1": {"last_accepted_round": 7},
            },
            "tree_size_at_last_save": nodes,
            "generation": 4,
        },
        live_progress={
            "nodes": nodes + 5,
            "generation": 6,
            "incarnation": "same",
            "accepted_round": 8,
        },
        recovery_credit={"remaining_cap_seconds": 19},
    )
    result = recovery_summary(data)
    assert result["published_nodes"] == nodes
    assert result["unpublished_observed_difference"] == 5
    assert result["accepted_round"] == 7
    assert result["remaining_cap_seconds"] == 19
    for altered in (
        {"incarnation": "other"},
        {"generation": 3},
        {"nodes": -1},
        {"nodes": None},
    ):
        assert (
            recovery_summary(
                replace(data, live_progress={**data.live_progress, **altered})
            )["unpublished_observed_difference"]
            is None
        )
    assert (
        recovery_summary(replace(data, recovery_credit={}))["remaining_cap_seconds"]
        is None
    )
    assert "Not established" in result["cold_restoration"]
