"""Immediate records survive graph rollback without becoming scientific authority."""

import hashlib
import json
import multiprocessing
import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from atomheart.games.morpion import MorpionDynamics, initial_state

from chipiron.bootstrap import artifact_io
from chipiron.environments.morpion.bootstrap.record_archive import (
    NAMESPACE,
    RecordArchive,
    RecordOrigin,
    RecordPreservationError,
    read_record_witness,
)

if TYPE_CHECKING:
    from pathlib import Path

    from atomheart.games.morpion.state import MorpionState


@pytest.fixture
def states() -> list[MorpionState]:
    """Three cheap legal nonterminal discoveries, not a scientific search run."""
    dynamics = MorpionDynamics()
    result = [initial_state()]
    for _ in range(3):
        state = result[-1]
        result.append(
            dynamics.step(state, dynamics.all_legal_actions(state)[0]).next_state
        )
    return result


def origin(incarnation: str = "first") -> RecordOrigin:
    """Bind deterministic fixture identities to each observed native state."""
    return RecordOrigin(
        incarnation=incarnation,
        logical_generation=7,
        node_id="node-1",
        source_identity="live-source-7",
        model_identity="model-sha256-fixture",
        producer_identity="fixture-source-revision",
        configuration_sha256="a" * 64,
    )


def test_each_improvement_is_durable_before_the_next_discovery(
    tmp_path: Path, states: list[MorpionState]
) -> None:
    """Preserve every prefix immediately; no batch-end or terminal report exists."""
    archive = RecordArchive(tmp_path, run_id="run")
    for number, state in enumerate(states[1:], 1):
        saved = archive.observe(state, origin=replace(origin(), node_id=str(number)))
        assert saved is not None
        independent = read_record_witness(saved.path, run_id="run")
        assert independent.moves_since_start == number
        assert independent.total_points == 36 + number
        assert not independent.is_terminal
        assert independent.graph_membership == "unverified"
        assert len(list(archive.directory.glob("*.json"))) == number


def test_restart_duplicate_and_rollback_do_not_reinject_or_rewrite(
    tmp_path: Path, states: list[MorpionState]
) -> None:
    """An abandoned future remains historical, even when the new graph is empty."""
    archive = RecordArchive(tmp_path, run_id="run")
    saved = archive.observe(states[2], origin=origin())
    assert saved is not None
    before = saved.path.read_bytes(), saved.path.stat().st_mtime_ns
    root = tmp_path / "run_state.json"
    root.write_text('{"generation": 0, "graph": "empty"}\n')
    root_before = root.read_bytes()
    restored = RecordArchive(tmp_path, run_id="run")
    assert restored.observe(states[1], origin=origin("restarted")) is None
    assert restored.observe(states[2], origin=origin("restarted")) is None
    assert (saved.path.read_bytes(), saved.path.stat().st_mtime_ns) == before
    assert root.read_bytes() == root_before
    assert read_record_witness(saved.path, run_id="run").origin.incarnation == "first"
    new = restored.observe(states[3], origin=origin("restarted"))
    assert new is not None and new.origin.incarnation == "restarted"
    assert root.read_bytes() == root_before


@pytest.mark.parametrize("failed_sync", [1, 2])
def test_preservation_failure_poison_and_retry_requires_recovery(
    tmp_path: Path,
    states: list[MorpionState],
    monkeypatch: pytest.MonkeyPatch,
    failed_sync: int,
) -> None:
    """File or directory fsync failure is never acknowledged or silently retried."""
    archive = RecordArchive(tmp_path, run_id="run")
    previous = archive.observe(states[1], origin=origin())
    assert previous is not None
    before = previous.path.read_bytes()
    original = artifact_io.os.fsync
    count = 0

    def fail(descriptor: int) -> None:
        nonlocal count
        count += 1
        if count == failed_sync:
            message = "injected record sync failure"
            raise OSError(message)
        original(descriptor)

    monkeypatch.setattr(artifact_io.os, "fsync", fail)
    with pytest.raises(RecordPreservationError) as failure:
        archive.observe(states[2], origin=origin())
    assert isinstance(failure.value.__cause__, OSError)
    assert archive.best_moves == 1
    assert previous.path.read_bytes() == before
    with pytest.raises(RecordPreservationError, match="stop this owner"):
        archive.observe(states[3], origin=origin())
    monkeypatch.undo()
    recovered = RecordArchive(tmp_path, run_id="run")
    recovered.observe(states[2], origin=origin("restarted"))
    path = recovered.directory / "000002.json"
    assert read_record_witness(path, run_id="run").moves_since_start == 2
    assert previous.path.read_bytes() == before


def _crash_at_replace(work_dir: Path, state: MorpionState, after: bool) -> None:
    archive = RecordArchive(work_dir, run_id="run")
    original = artifact_io.os.replace

    def crash(source: Any, destination: Any) -> None:
        if after:
            original(source, destination)
        os._exit(73)

    artifact_io.os.replace = crash
    archive.observe(state, origin=origin())


@pytest.mark.parametrize("after", [False, True])
def test_process_death_at_atomic_publication(
    tmp_path: Path, states: list[MorpionState], after: bool
) -> None:
    """Death leaves no final witness or one complete replay, never partial JSON."""
    # Fork is deliberate: this tiny child imports/executes no Torch or threads.
    process = multiprocessing.get_context("fork").Process(
        target=_crash_at_replace, args=(tmp_path, states[1], after)
    )
    process.start()
    process.join(10)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Record crash fixture exceeded its bound")
    assert process.exitcode == 73
    recovered = RecordArchive(tmp_path, run_id="run")
    assert recovered.best_moves == int(after)
    recovered.observe(states[1], origin=origin("restarted"))
    assert len(list(recovered.directory.glob("*.json"))) == 1
    assert (
        read_record_witness(
            recovered.directory / "000001.json", run_id="run"
        ).moves_since_start
        == 1
    )


@pytest.mark.parametrize("field", ["moves_since_start", "total_points", "is_terminal"])
def test_rehashed_false_claims_are_refused(
    tmp_path: Path, states: list[MorpionState], field: str
) -> None:
    """A matching envelope hash never replaces strict score/legal validation."""
    saved = RecordArchive(tmp_path, run_id="run").observe(states[1], origin=origin())
    assert saved is not None
    value = json.loads(saved.path.read_bytes())
    value["record"][field] = True
    value["sha256"] = hashlib.sha256(
        json.dumps(
            value["record"], sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    saved.path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        read_record_witness(saved.path, run_id="run")
    with pytest.raises(ValueError):
        RecordArchive(tmp_path, run_id="run")


def test_invalid_origin_and_illegal_discovery_refused(
    tmp_path: Path, states: list[MorpionState]
) -> None:
    """No boolean generation or invalid geometry can become a legal certificate."""
    archive = RecordArchive(tmp_path, run_id="run")
    with pytest.raises(RecordPreservationError):
        archive.observe(states[1], origin=replace(origin(), logical_generation=True))
    archive = RecordArchive(tmp_path, run_id="run")
    malformed = replace(states[1], points=states[1].points | {(100, 100)})
    with pytest.raises(RecordPreservationError):
        archive.observe(malformed, origin=origin())
    assert not list((tmp_path / NAMESPACE).glob("*.json"))


def test_archive_identity_and_corruption_are_not_silently_ignored(
    tmp_path: Path, states: list[MorpionState]
) -> None:
    """Wrong run, edited provenance and incomplete final files fail visibly."""
    saved = RecordArchive(tmp_path, run_id="run").observe(states[1], origin=origin())
    assert saved is not None
    with pytest.raises(ValueError, match="identity"):
        read_record_witness(saved.path, run_id="other")
    value = json.loads(saved.path.read_bytes())
    value["record"]["origin"]["model_identity"] = "forged"
    saved.path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="hash"):
        RecordArchive(tmp_path, run_id="run")
    saved.path.write_text('{"partial":')
    with pytest.raises(ValueError):
        RecordArchive(tmp_path, run_id="run")
