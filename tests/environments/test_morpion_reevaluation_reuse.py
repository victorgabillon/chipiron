"""Retained readers preserve native finite traversal and fail closed on changes."""

import os
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from chipiron.environments.morpion.bootstrap import reevaluation_queue as queue
from chipiron.environments.morpion.bootstrap.reevaluation_reader_source import (
    active_reader_session,
    persistent_reevaluation_reader,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    validate_proposal,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.test_morpion_reevaluation_queue import enable, queued, setup
from tests.environments.test_morpion_rolling_reevaluation import propose

if TYPE_CHECKING:
    from pathlib import Path


def test_native_chunks_reuse_reader_and_consumer_remains_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Several real neural chunks reuse one view without advancing durable state."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths, capacity=4)
    before = paths.run_state_path.read_bytes()
    state = load_bootstrap_run_state(paths.run_state_path)
    with persistent_reevaluation_reader() as session:
        assert propose(args).patch_written and session.produced
        view = session.view
        assert view is not None
        assert propose(args).patch_written and session.view is view
        chunks = queued(paths).chunks
        assert len(chunks) == 2
        assert paths.run_state_path.read_bytes() == before
        # Consumer admission still performs its own cold authentication.
        validate_proposal(state, chunks[0].patch, work_dir=paths.work_dir)
        bad = replace(chunks[0].patch, rows=chunks[1].patch.rows)
        with pytest.raises(ValueError, match="exact nonempty inventory prefix"):
            validate_proposal(state, bad, work_dir=paths.work_dir, reader=view)
    assert session.view is None and active_reader_session() is None


@pytest.mark.parametrize("damage", ["index", "source"])
def test_retained_reader_rejects_changed_bytes_even_with_restored_mtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Neither a warm cache nor preserved size/mtime authenticates changed bytes."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths)
    before = paths.run_state_path.read_bytes()
    with persistent_reevaluation_reader() as session:
        assert propose(args).patch_written
        view = session.view
        assert view is not None
        path = view.index_path if damage == "index" else view.manifest_path
        stamp = path.stat()
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with pytest.raises((ValueError, RuntimeError)):
            view.validate_reuse()
        assert paths.run_state_path.read_bytes() == before
        assert len(list(queue.directory(paths).glob("*.json"))) == 1


def test_source_rotation_and_exception_release_retained_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A different admitted source never inherits the preceding open index."""
    args, paths, _ = setup(tmp_path / "first", monkeypatch)
    enable(paths)
    with persistent_reevaluation_reader() as session:
        assert propose(args).patch_written
        old = session.view
        assert old is not None
        with pytest.raises(FileNotFoundError):
            session.acquire(tmp_path / "absent.json", None, True, True)
        assert session.view is None
    assert active_reader_session() is None


def test_full_queue_reports_no_progress_to_persistent_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a published chunk skips idle polling; a full queue cannot busy-loop."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths, capacity=1)
    with persistent_reevaluation_reader() as session:
        assert propose(args).patch_written and session.produced
        assert propose(args).reason == "queue_full"
        assert not session.produced


def test_saved_chunk_policy_does_not_inherit_new_fresh_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recorded capacities remain authoritative across software defaults."""
    _args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths, capacity=4)
    state = load_bootstrap_run_state(paths.run_state_path)
    assert queue.DEFAULT_POLICY["chunk_rows"] == 2048
    assert queue.policy(state)["chunk_rows"] == 1  # type: ignore[index]
