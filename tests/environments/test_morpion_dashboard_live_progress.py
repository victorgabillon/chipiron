"""Live monitoring must not masquerade as durable checkpoint evidence."""

import json
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
    load_dashboard_snapshot,
)

if TYPE_CHECKING:
    from pathlib import Path


def workspace(root: Path) -> tuple[Path, dict[str, Any]]:
    """Prepare the missing-history layout of a continued live run."""
    (root / "bootstrap_config.json").write_text("{}")
    (root / "run_state.json").write_text(
        json.dumps({
            "generation": 180,
            "tree_size_at_last_save": 109847,
            "metadata": {
                "bootstrap_config_hash": "recipe",
                "live_checkpoint_v1": {"mode": "live", "incarnation": "previous"},
            },
        })
    )
    path = root / "pipeline/live_checkpoint_v1/live.json"
    path.parent.mkdir(parents=True)
    live = {
        "schema_version": 1,
        "work_dir": str(root),
        "incarnation": "current",
        "phase": "RUNNING",
        "revision": 82,
        "state": {
            "generation": 187,
            "cycle_index": 57,
            "active_evaluator_name": "transformer_v1",
            "metadata": {
                "bootstrap_config_hash": "recipe",
                "live_checkpoint_v1": {"mode": "live", "incarnation": "current"},
                "tree": {"node_count": 117874, "branch_count": 122643},
                "continuous_pipeline_v1": {"last_accepted_round": 24},
            },
        },
    }
    path.write_text(json.dumps(live))
    return path, live


def test_live_progress_preserves_checkpoint_authority(tmp_path: Path) -> None:
    """Read accepted progress without overwriting or inventing durable history."""
    path, _ = workspace(tmp_path)
    original = path.read_bytes()
    snapshot = load_dashboard_snapshot(tmp_path)
    assert snapshot.live_progress["nodes"] == 117874
    assert snapshot.live_progress["generation"] == 187
    assert snapshot.live_progress["accepted_round"] == 24
    assert snapshot.tree_nodes == 109847
    assert snapshot.generation == 180
    assert not snapshot.history
    assert not load_dashboard_snapshot(tmp_path, record_only=True).live_progress
    assert path.read_bytes() == original
    assert not (tmp_path / "history.jsonl").exists()


@pytest.mark.parametrize("field", ["work_dir", "incarnation", "recipe"])
def test_live_progress_rejects_foreign_identity(tmp_path: Path, field: str) -> None:
    """A different workspace, incarnation or scientific recipe is not progress."""
    path, live = workspace(tmp_path)
    if field == "recipe":
        live["state"]["metadata"]["bootstrap_config_hash"] = "foreign"
    else:
        live[field] = "foreign"
    path.write_text(json.dumps(live))
    snapshot = load_dashboard_snapshot(tmp_path)
    assert not snapshot.live_progress
    assert snapshot.tree_nodes == 109847
    assert any("identity mismatch" in error for error in snapshot.errors)


def test_overview_displays_live_and_durable_separately(tmp_path: Path) -> None:
    """The actual Streamlit overview shows live numbers without a legacy journal."""
    from streamlit.testing.v1 import AppTest

    workspace(tmp_path)
    app = AppTest.from_string(
        "from pathlib import Path\n"
        "from chipiron.environments.morpion.bootstrap.dashboard.app import run_dashboard_app\n"
        f"run_dashboard_app(Path({str(tmp_path)!r}))\n",
        default_timeout=20,
    ).run()
    assert not app.exception
    metrics = {element.label: element.value for element in app.metric}
    assert metrics["Last observed nodes"] == "117,874"
    assert metrics["Recovery root · nodes"] == "109,847"
    assert any("not a verified loss" in element.value for element in app.caption)
    assert any(
        "live file is an observation" in element.value for element in app.caption
    )
