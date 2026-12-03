"""Cold CPU Training replay across exec'd processes, with no Growth restoration."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from learning.supervised import integer_reduction_durable as witness

from chipiron.bootstrap.artifact_io import atomic_json

ROOT = Path(__file__).resolve().parents[2]


def worker(
    phase: str, artifact: Path, report: Path, *extra: str
) -> subprocess.CompletedProcess[str]:
    """Exec the current tested source/installed package with no inherited model."""
    # Keep CI's installed-package mode; local source qualification is explicit.
    paths = [str(ROOT)]
    if os.environ.get("CHIPIRON_TEST_INSTALLED") != "1":
        paths.append(str(ROOT.parent / "src"))
    launch = (
        "import runpy, sys; sys.path[:0] = "
        + repr(paths)
        + "; runpy.run_module('learning.supervised.integer_reduction_durable_worker', run_name='__main__')"
    )
    env = dict(
        os.environ,
        PIP_NO_INDEX="1",
        UV_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    command = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        launch,
        phase,
        str(artifact),
        str(report),
        *extra,
    ]
    completed = subprocess.run(
        command,
        cwd=report.parent,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    report.with_suffix(".log").write_text(
        completed.stdout + completed.stderr, encoding="utf-8"
    )
    report.with_suffix(".command.json").write_text(
        json.dumps({"command": command, "exit_code": completed.returncode}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return completed


def assert_equal(actual: Any, expected: Any) -> None:
    """Compare values/dtypes exactly, not Torch archive serialization bytes."""
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert actual.dtype == expected.dtype
        assert actual.device.type == expected.device.type == "cpu"
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_equal(actual[key], value)
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            assert_equal(left, right)
    else:
        assert actual == expected


def file_hashes(root: Path) -> dict[str, str]:
    """Observe artifact immutability independently of the adapter."""
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.fixture(scope="module")
def published(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Publish once in A and compute its uninterrupted next-update control."""
    root = tmp_path_factory.mktemp("integer-training-A")
    artifact, report = root / "artifact", root / "control.pt"
    completed = worker("produce", artifact, report)
    assert completed.returncode == 0, completed.stderr
    return artifact, report


def test_cold_training_replay_matches_uninterrupted_cpu_and_search(
    published: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """B receives only the accepted artifact; its third Adam step equals A's."""
    artifact, control = published
    portable = tmp_path / "portable-artifact"
    shutil.copytree(artifact, portable)
    original = file_hashes(portable)
    restored_report = tmp_path / "restored.pt"
    completed = worker("resume", portable, restored_report)
    assert completed.returncode == 0, completed.stderr
    assert file_hashes(portable) == original
    expected = torch.load(control, weights_only=True, map_location="cpu")
    actual = torch.load(restored_report, weights_only=True, map_location="cpu")
    # Includes weights, Adam moments/step, explicit step, both RNGs and result metrics.
    assert_equal(actual, expected)
    assert actual["accepted"]["steps"] == 2
    assert actual["continued"]["steps"] == 3
    for state in actual["continued"]["adam"]["state"].values():
        assert state["step"].item() == 3
    # The continuation really consumes RNG, so omitting restoration cannot pass.
    assert not torch.equal(
        actual["accepted"]["torch_rng"], actual["continued"]["torch_rng"]
    )
    assert actual["accepted"]["python_rng"] != actual["continued"]["python_rng"]
    a = json.loads(control.with_suffix(".json").read_text())
    b = json.loads(restored_report.with_suffix(".json").read_text())
    assert a["pid"] != b["pid"]
    assert b["events"] == []
    assert b["anemone_search_checked"] is True
    assert b["morpion_bootstrap_imported"] is False


@pytest.mark.parametrize("boundary", ["before_sync", "before_accept"])
def test_interrupted_training_is_never_accepted_or_retrained(
    tmp_path: Path, boundary: str
) -> None:
    """A exits abruptly; B refuses even a fully written but unaccepted candidate."""
    artifact = tmp_path / "artifact"
    failed = worker(
        "produce", artifact, tmp_path / "interrupted.pt", "--interrupt", boundary
    )
    assert failed.returncode == 73
    assert not (artifact / "accepted.json").exists()
    assert (artifact / "attempt/state.pt").is_file()
    assert (artifact / "attempt/manifest.json").exists() == (
        boundary == "before_accept"
    )
    original = file_hashes(artifact)
    replay = worker("resume", artifact, tmp_path / "refused.pt")
    assert replay.returncode != 0
    assert "Partial, foreign or unsupported workspace" in replay.stderr
    assert not (tmp_path / "refused.pt").exists()
    assert file_hashes(artifact) == original


@pytest.mark.parametrize(
    "damaged", ["state", "recipe", "acceptance", "missing", "symlink"]
)
def test_corrupt_training_artifact_is_refused(
    published: tuple[Path, Path],
    tmp_path: Path,
    damaged: str,
) -> None:
    """No fallback training or report is permitted after integrity/identity failure."""
    artifact = tmp_path / "artifact"
    shutil.copytree(published[0], artifact)
    if damaged == "state":
        with (artifact / "attempt/state.pt").open("ab") as stream:
            stream.write(b"damaged")
    elif damaged == "recipe":
        manifest_path = artifact / "attempt/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["recipe"]["optimizer"]["lr"] = 0.1
        # Even mutually rehashed JSON must not substitute a different recipe.
        manifest["recipe_sha256"] = witness.json_digest(manifest["recipe"])
        atomic_json(manifest_path, manifest)
        atomic_json(
            artifact / "accepted.json",
            {
                "schema": witness.SCHEMA,
                "manifest_sha256": witness.digest(manifest_path),
            },
        )
    elif damaged == "acceptance":
        atomic_json(
            artifact / "accepted.json",
            {"schema": witness.SCHEMA, "manifest_sha256": "0" * 64},
        )
    elif damaged == "missing":
        (artifact / "attempt/state.pt").unlink()
    else:
        (artifact / "attempt/state.pt").unlink()
        (artifact / "attempt/state.pt").symlink_to(published[0] / "attempt/state.pt")
    original = file_hashes(artifact)
    completed = worker("resume", artifact, tmp_path / "refused.pt")
    assert completed.returncode != 0
    assert "ArtifactError" in completed.stderr
    assert not (tmp_path / "refused.pt").exists()
    assert file_hashes(artifact) == original


def test_sync_failure_cannot_publish_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The publication sync is mandatory; failed persistence cannot call accept."""
    original_sync = witness.sync_checkpoint

    def broken_sync(path: Path) -> None:
        if path.name == "state.pt":
            message = "injected sync failure"
            raise OSError(message)
        original_sync(path)

    def unused_training() -> Any:
        # This control-flow fault test need not run an optimizer.
        return object()

    monkeypatch.setattr(witness, "train", unused_training)
    monkeypatch.setattr(witness, "snapshot", lambda _product: {"fixture": True})
    monkeypatch.setattr(witness, "sync_checkpoint", broken_sync)
    events: list[str] = []
    with pytest.raises(OSError, match="injected sync failure"):
        witness.run_training(tmp_path / "artifact", mode="fresh", events=events)
    assert events == ["compute", "publish"]
    assert not (tmp_path / "artifact/accepted.json").exists()


def test_second_owner_cannot_enter_the_training_attempt(tmp_path: Path) -> None:
    """Admission must serialize before examining or accepting any candidate."""
    artifact = tmp_path / "artifact"
    with (
        witness.admission(artifact, "fresh"),
        pytest.raises(BlockingIOError),
        witness.admission(artifact, "resume"),
    ):
        pytest.fail("Second owner entered the active attempt")
    assert not (artifact / "accepted.json").exists()


def test_descriptor_mismatch_precedes_integer_codec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bad reference must fail before even consulting the integer recipe."""
    candidate = tmp_path / "attempt"
    candidate.mkdir()
    (candidate / "state.pt").write_bytes(b"not a tensor")
    (candidate / "manifest.json").write_bytes(b"not JSON")

    def unexpected_recipe() -> None:
        pytest.fail("Unauthenticated descriptor reached the integer codec")

    monkeypatch.setattr(witness, "recipe", unexpected_recipe)
    with pytest.raises(witness.ArtifactError, match="Acceptance integrity mismatch"):
        witness.verify_candidate(tmp_path, "0" * 64)


def test_acceptance_cannot_rebind_a_changed_published_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publication pins its digest; acceptance cannot bless a later replacement."""
    artifact = tmp_path / "artifact"
    monkeypatch.setattr(witness, "train", object)
    monkeypatch.setattr(witness, "snapshot", lambda _product: {"fixture": True})

    def change_published_manifest(boundary: str) -> None:
        if boundary == "before_accept":
            # Same JSON meaning, different published bytes. No implicit rehash.
            with (artifact / "attempt/manifest.json").open("ab") as stream:
                stream.write(b" ")

    events: list[str] = []
    with pytest.raises(witness.ArtifactError, match="Acceptance integrity mismatch"):
        witness.run_training(
            artifact, mode="fresh", events=events, boundary=change_published_manifest
        )
    assert events == ["compute", "publish", "accept"]
    assert not (artifact / "accepted.json").exists()
