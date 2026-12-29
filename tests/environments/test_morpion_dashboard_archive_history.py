"""Independent records survive checkpoint rollback in dashboard views."""

import hashlib
import json
from typing import TYPE_CHECKING

import pytest
from atomheart.games.morpion import MorpionDynamics, initial_state

from chipiron.environments.morpion.bootstrap.dashboard import archive_history
from chipiron.environments.morpion.bootstrap.dashboard.performance_evidence import (
    EvidenceReader,
)
from chipiron.environments.morpion.bootstrap.record_archive import (
    RecordArchive,
    RecordOrigin,
)

if TYPE_CHECKING:
    from pathlib import Path


def _record(root: Path, incarnation: str, moves: int) -> Path:
    dynamics = MorpionDynamics()
    state = initial_state()
    for _ in range(moves):
        state = dynamics.step(state, dynamics.all_legal_actions(state)[0]).next_state
    saved = RecordArchive(root, run_id="same-scientific-run").observe(
        state,
        origin=RecordOrigin(
            incarnation, 197, "node", "source", "model", "code", "a" * 64
        ),
    )
    assert saved is not None
    return saved.path


def test_inherited_record_after_checkpoint_survives_without_graph(
    tmp_path: Path,
) -> None:
    """Same run identity does not confuse inherited and newly discovered records."""
    old = _record(tmp_path, "parent", 2)
    new = _record(tmp_path, "child", 3)
    (tmp_path / "run_state.json").write_text('{"generation":180}')
    before = {p.name: p.read_bytes() for p in (old, new)}
    reader = EvidenceReader(tmp_path, [])
    rows = archive_history.load_archive_history(reader, {"parent"})
    assert [r["moves"] for r in rows] == [2, 3]
    assert [r["total_points"] for r in rows] == [38, 39]
    assert [r["inherited"] for r in rows] == [True, False]
    assert rows[0]["origin"]["logical_generation"] == 197
    assert rows[0]["time"] == json.loads(old.read_text())["record"]["timestamp_utc"]
    assert all(r["graph_membership"] == "unverified" for r in rows)
    assert not reader.warnings
    assert before == {p.name: p.read_bytes() for p in (old, new)}


@pytest.mark.parametrize("damage", ["partial", "digest", "rehashed_score", "symlink"])
def test_invalid_witness_is_visible_and_excluded(tmp_path: Path, damage: str) -> None:
    """A freshly rehashed false score still fails the native legal verifier."""
    path = _record(tmp_path, "parent", 2)
    if damage == "partial":
        path.write_text('{"record":')
    elif damage == "symlink":
        outside = tmp_path / "elsewhere.json"
        path.rename(outside)
        path.symlink_to(outside)
    else:
        value = json.loads(path.read_text())
        value["record"]["total_points"] = 999
        if damage == "rehashed_score":
            raw = json.dumps(value["record"], sort_keys=True, separators=(",", ":"))
            value["sha256"] = hashlib.sha256(raw.encode()).hexdigest()
        path.write_text(json.dumps(value))
    reader = EvidenceReader(tmp_path, [])
    assert archive_history.load_archive_history(reader, set()) == ()
    assert reader.warnings


def test_missing_archive_is_normal(tmp_path: Path) -> None:
    """Historical and durable workspaces need not contain the live archive."""
    reader = EvidenceReader(tmp_path, [])
    assert archive_history.load_archive_history(reader, set()) == ()
    assert not reader.warnings


def test_cached_replay_is_invalidated_by_changed_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated refresh is cheap; changing immutable contents never reuses acceptance."""
    path = _record(tmp_path, "parent", 2)
    reader = EvidenceReader(tmp_path, [])
    assert archive_history.load_archive_history(reader, set())

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError((args, kwargs))

    monkeypatch.setattr(archive_history, "read_record_witness", forbidden)
    assert archive_history.load_archive_history(reader, set())
    value = json.loads(path.read_text())
    value["record"]["total_points"] = 999
    path.write_text(json.dumps(value))
    assert archive_history.load_archive_history(reader, set()) == ()
    assert any("hash mismatch" in warning for warning in reader.warnings)


def test_other_run_record_is_not_promoted(tmp_path: Path) -> None:
    """Legal geometry from another scientific run is not this run's record."""
    _record(tmp_path, "parent", 2)
    reader = EvidenceReader(tmp_path, [])
    reader.publications[1] = {"rollout_outcomes": {"run_id": "different-run"}}
    assert archive_history.load_archive_history(reader, set()) == ()
    assert any("another scientific run" in warning for warning in reader.warnings)
