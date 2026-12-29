"""Interrupted budget positions preserve values and distinguish historical science."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import loss_rows
from chipiron.environments.morpion.bootstrap.dashboard.performance_evidence import (
    EvidenceReader,
)
from chipiron.environments.morpion.bootstrap.dashboard.scientific_history import (
    _ancestor_observations,
)
from chipiron.environments.morpion.bootstrap.dashboard.timeline_view import (
    BUDGET,
    project_rows,
    restart_marks,
    timeline_axis,
)

if TYPE_CHECKING:
    from pathlib import Path


def _snapshot() -> SimpleNamespace:
    return SimpleNamespace(
        time_mode=BUDGET,
        scientific_history={
            "clock": {
                "prefix_complete": True,
                "segments": (
                    {
                        "key": "a",
                        "session": "1",
                        "run": "a",
                        "incarnation": "a",
                        "estimated_start_unix_s": 1798444800,
                        "elapsed_seconds": 14400,
                        "budget_start_seconds": 0,
                        "authorized_seconds": 36000,
                    },
                    {
                        "key": "b",
                        "session": "2",
                        "run": "b",
                        "incarnation": "b",
                        "estimated_start_unix_s": 1798531200,
                        "elapsed_seconds": 21600,
                        "budget_start_seconds": 14400,
                        "authorized_seconds": 36000,
                    },
                ),
            },
        },
        training_history=(),
        history=(),
        training={},
        record={},
    )


def test_budget_removes_interruption_and_never_changes_measurements() -> None:
    """One day between launches consumes no budget; filtering leaves bounds alone."""
    data = _snapshot()
    rows = [
        {"time": datetime.fromtimestamp(1798448400, UTC).isoformat(), "value": 10},
        {"time": datetime.fromtimestamp(1798534800, UTC).isoformat(), "value": 20},
    ]
    values = project_rows(data, rows)
    assert [row["time"] for row in values] == [1, 5]
    assert [row["value"] for row in values] == [10, 20]
    assert all("Estimated" in row["position_kind"] for row in values)
    assert values[0]["segment"] == values[1]["segment"]
    assert timeline_axis(data)["range"] == [0, 10]
    assert project_rows(data, [rows[1]]) == [values[1]]
    assert restart_marks(data)[0]["hours"] == 4
    assert "CET" in restart_marks(data)[0]["paris"]


def test_budget_undated_counts_have_only_explicit_estimated_positions() -> None:
    """A retained count can use a labelled upper bound without inventing its date."""
    data = _snapshot()
    assert project_rows(data, [{"value": 99}]) == []
    values = project_rows(
        data,
        [
            {
                "value": 99,
                "display_budget_seconds": 36002,
                "position_note": "Estimated session endpoint; sample date unknown",
            }
        ],
    )
    assert values[0]["value"] == 99 and values[0]["time"] == 10
    assert values[0]["observed_at"] is None
    assert "Estimated" in values[0]["position_kind"]


def test_budget_ambiguous_or_mismatched_incarnation_is_not_placed() -> None:
    """Clock proximity cannot overrule the scientific observation's incarnation."""
    data = _snapshot()
    stamp = datetime.fromtimestamp(1798448400, UTC).isoformat()
    assert project_rows(data, [{"time": stamp, "incarnation": "b", "value": 4}]) == []
    data.scientific_history["clock"]["segments"] *= 2
    assert project_rows(data, [{"time": stamp, "value": 4}]) == []


def test_missing_loss_date_falls_back_to_complete_learning_rounds() -> None:
    """One undated acceptance cannot silently disappear from the learning curve."""
    data = _snapshot()
    data.training_history = tuple(
        {
            "updated_at_utc": stamp,
            "_dashboard": {"learning_round": index},
            "evaluator_results": {"candidate": {"validation_loss": value}},
        }
        for index, stamp, value in (
            (1, datetime.fromtimestamp(1798448400, UTC).isoformat(), 3),
            (2, None, 2),
        )
    )
    rows = loss_rows(data)
    assert [row["time"] for row in rows] == [1, 2]
    assert [row["value"] for row in rows] == [3, 2]
    assert all(row["position_kind"] == "Learning round" for row in rows)


@pytest.mark.parametrize("damage", [False, True])
def test_retained_ancestor_requires_same_sealed_root(
    tmp_path: Path, damage: bool
) -> None:
    """Later live counts are historical only; changed roots refuse the read."""
    parent, child = tmp_path / "parent", tmp_path / "child"
    parent.mkdir()
    child.mkdir()
    state = {
        "metadata": {
            "managed_sessions_v1": {"work_dir": str(parent)},
            "bootstrap_config_hash": "config",
            "live_checkpoint_v1": {"incarnation": "old", "sources": []},
        }
    }
    (parent / "run_state.json").write_text(json.dumps(state))
    live = {**state, "metadata": {**state["metadata"], "tree": {"node_count": 99}}}
    target = parent / "pipeline/live_checkpoint_v1/live.json"
    target.parent.mkdir(parents=True)
    target.write_text(
        json.dumps({"work_dir": str(parent), "incarnation": "old", "state": live})
    )
    before = target.read_bytes()
    if damage:
        (parent / "run_state.json").write_text("{}")
    reader = EvidenceReader(child, [])
    training, graph = _ancestor_observations(
        reader,
        {
            "lineage": ({"state": state, "base": str(parent)},),
            "segments": (
                {"run": str(parent), "budget_start_seconds": 0, "elapsed_seconds": 10},
            ),
        },
        (),
    )
    assert not training
    assert target.read_bytes() == before
    if damage:
        assert not graph and reader.warnings
    else:
        assert graph[0]["nodes"] == 99 and graph[0]["time"] is None
        assert graph[0]["display_budget_seconds"] == 10
        assert "rolled back" in graph[0]["kind"]
