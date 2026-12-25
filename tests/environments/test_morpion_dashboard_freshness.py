"""Saved publication progress remains distinct from older cycle observations."""

import json
from dataclasses import replace
from typing import TYPE_CHECKING

from chipiron.environments.morpion.bootstrap.dashboard import history_view as history
from chipiron.environments.morpion.bootstrap.dashboard import view_model as view
from chipiron.environments.morpion.bootstrap.history import (
    MorpionBootstrapArtifacts,
    MorpionBootstrapEvent,
    MorpionBootstrapLatestStatus,
    MorpionBootstrapTreeStatus,
)
from tests.environments.test_morpion_bootstrap_history_view import _make_run_state

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_overview_reads_current_save_without_rewriting_history(tmp_path: Path) -> None:
    """Activation can publish newer authority without a new ordinary-cycle event."""
    state = {
        "generation": 39,
        "cycle_index": 20,
        "tree_size_at_last_save": 116342,
        "last_save_unix_s": 1767225660,
    }
    event = {
        "generation": 37,
        "cycle_index": 20,
        "tree": {"num_nodes": 103177},
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
    }
    for name, value in [
        ("run_state.json", state),
        ("latest_status.json", {"latest_event": event}),
    ]:
        (tmp_path / name).write_text(json.dumps(value))
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    snapshot = view.load_dashboard_snapshot(tmp_path)
    assert snapshot.generation == 39
    assert snapshot.tree_nodes == 116342
    assert snapshot.updated_at == "2026-01-01T00:01:00+00:00"
    assert snapshot.event == event
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}
    legacy = replace(snapshot, run_state={})
    assert legacy.generation == 37 and legacy.tree_nodes == 103177


def test_current_export_wins_over_old_cycle_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve record/statistics inputs and counters to the newest saved publication."""
    old, current = tmp_path / "old.json", tmp_path / "current.json"
    old.write_text("{}")
    current.write_text("{}")
    state = replace(
        _make_run_state(),
        generation=39,
        cycle_index=20,
        tree_size_at_last_save=116342,
        latest_tree_snapshot_path=current.name,
    )
    event = MorpionBootstrapEvent(
        generation=37,
        cycle_index=19,
        timestamp_utc="2026-01-01T00:00:00Z",
        tree=MorpionBootstrapTreeStatus(num_nodes=103177),
        artifacts=MorpionBootstrapArtifacts(tree_snapshot_path=old.name),
    )
    run = history.MorpionBootstrapRunView(
        work_dir=tmp_path,
        run_state=state,
        latest_status=MorpionBootstrapLatestStatus(
            work_dir=str(tmp_path),
            latest_generation=37,
            latest_cycle_index=19,
            latest_event=event,
        ),
        history=(event,),
    )
    assert history._resolve_latest_tree_snapshot_reference(run).snapshot_path == current
    assert history._latest_generation(run) == 39
    assert history._latest_cycle_index(run) == 20
    assert history._latest_tree_num_nodes(run) == 116342
    assert history.tree_num_nodes_series(run.history)[0].value == 103177
    assert (
        history._resolve_latest_tree_snapshot_reference(
            replace(run, run_state=None)
        ).snapshot_path
        == old
    )
    monkeypatch.setattr(history, "_load_current_tree_run_view", lambda _: run)
    identity = history.saved_tree_statistics_identity(tmp_path)
    assert str(current) in {name for name, _ in identity}
    assert str(old) not in {name for name, _ in identity}
