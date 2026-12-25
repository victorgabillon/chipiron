"""Exercise the shared POSIX primitives without changing Morpion's public paths."""

import json
import os
import stat
from pathlib import Path

import pytest

from chipiron.bootstrap import artifact_io
from chipiron.environments.morpion.bootstrap.derived import provenance


def test_existing_morpion_imports_use_shared_primitives() -> None:
    """Existing publication/admission callers keep the same callable identity."""
    assert provenance.atomic_json is artifact_io.atomic_json
    assert provenance.sync_checkpoint is artifact_io.sync_checkpoint


def test_json_pointer_syncs_payload_before_replace_and_parent_after(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pointer is visible only after its complete file is flushed."""
    events: list[str] = []
    fsync, replace = os.fsync, os.replace

    def observe_sync(fd: int) -> None:
        events.append("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        fsync(fd)

    def observe_replace(source: str | Path, destination: str | Path) -> None:
        events.append("replace")
        assert json.loads(Path(source).read_text()) == {"accepted": "candidate"}
        replace(source, destination)

    monkeypatch.setattr(artifact_io.os, "fsync", observe_sync)
    monkeypatch.setattr(artifact_io.os, "replace", observe_replace)
    target = tmp_path / "accepted.json"
    artifact_io.atomic_json(target, {"accepted": "candidate"})
    assert events == ["file", "replace", "directory"]
    assert json.loads(target.read_text()) == {"accepted": "candidate"}


@pytest.mark.parametrize("directory", [False, True])
def test_sync_checkpoint_flushes_data_then_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    directory: bool,
) -> None:
    """The existing file and directory forms both flush payload before parents."""
    root = tmp_path / "attempt"
    nested = root / "nested"
    nested.mkdir(parents=True)
    state = nested / "state.pt"
    state.write_bytes(b"complete fixture")
    events: list[bool] = []
    fsync = os.fsync

    def observe(fd: int) -> None:
        events.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        fsync(fd)

    monkeypatch.setattr(artifact_io.os, "fsync", observe)
    artifact_io.sync_checkpoint(root if directory else state)
    assert events == ([False, True, True, True] if directory else [False, True])


def test_failed_pointer_replace_preserves_previous_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed publication cannot silently replace the last accepted identity."""
    target = tmp_path / "accepted.json"
    artifact_io.atomic_json(target, {"accepted": "previous"})
    original = target.read_bytes()

    def fail(_source: str | Path, _destination: str | Path) -> None:
        message = "injected replace failure"
        raise OSError(message)

    monkeypatch.setattr(artifact_io.os, "replace", fail)
    with pytest.raises(OSError, match="injected replace failure"):
        artifact_io.atomic_json(target, {"accepted": "new"})
    assert target.read_bytes() == original
