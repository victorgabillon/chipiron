"""Reuse a closed validation only inside one unchanged publication operation."""

import os
import shutil
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    generation_publication as publication,
)
from chipiron.environments.morpion.bootstrap import generation_publication_io as io
from chipiron.environments.morpion.bootstrap import (
    prediction_origin_publication as origins,
)
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(name="closed_source", scope="module")
def fixture_closed_source(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Prepare one real, tiny tracked native capsule, never a historical input."""
    root = tmp_path_factory.mktemp("closed-source")
    with pytest.MonkeyPatch.context() as monkeypatch:
        local_leaderboard(monkeypatch, root)
        _, paths, _ = setup_activation(
            root / "work", model_only_activation=True, blend_alpha=0.1
        )
    return paths.work_dir


def operation(
    closed_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, Any, Any, list[int]]:
    """Copy the synthetic fixture and count actual complete validation calls."""
    root = tmp_path / "work"
    shutil.copytree(closed_source, root)
    paths = MorpionBootstrapPaths.from_work_dir(root)
    state = load_bootstrap_run_state(paths.run_state_path)
    head = io.publication_records(state.metadata)[-1]
    owner = publication.DurableGenerationPublication(
        paths,
        scientific_v2_producer=head["scientific_identity"]["producer"]["identity"],
        closed_scientific_snapshot=True,
    )
    calls: list[int] = []
    original = io.validate_capsule

    def counted(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(publication, "validate_capsule", counted)
    monkeypatch.setattr(io, "validate_capsule", counted)
    return paths, state, owner, calls


def test_one_complete_validation_and_independent_reader(
    closed_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One stack frame reuses work; a later reader always rehashes real bytes."""
    paths, state, owner, calls = operation(closed_source, tmp_path, monkeypatch)
    owner.validate_state(state)
    assert len(calls) == 1
    assert io.committed_evaluator(paths.work_dir, state)[0] == owner.active_evaluator
    assert len(calls) == 2
    head = io.publication_records(state.metadata)[-1]
    root = io.capsule_path(paths.work_dir, head["id"], 3)
    (root / "bootstrap_config.json").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="dependency changed"):
        io.committed_evaluator(paths.work_dir, state)
    assert len(calls) == 3


@pytest.mark.parametrize(
    "damage", ["replace", "rewrite", "membership", "symlink", "remove"]
)
def test_changed_inputs_cannot_reuse_validation(
    closed_source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    """Catch changed bytes even with original size/mtime, paths and source state."""
    paths, state, owner, calls = operation(closed_source, tmp_path, monkeypatch)
    authority = paths.run_state_path.read_bytes()
    head = io.publication_records(state.metadata)[-1]
    root = io.capsule_path(paths.work_dir, head["id"], 3)
    original = origins.read_prediction_evidence

    def changed(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        target = root / "bootstrap_config.json"
        if damage in {"replace", "rewrite"}:
            stamp = target.stat()
            content = target.read_bytes()
            replacement = tmp_path / "replacement" if damage == "replace" else target
            replacement.write_bytes(bytes([content[0] ^ 1]) + content[1:])
            os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            if damage == "replace":
                os.replace(replacement, target)
            assert target.stat().st_size == stamp.st_size
            assert target.stat().st_mtime_ns == stamp.st_mtime_ns
        elif damage == "membership":
            (root / "unexpected").write_bytes(b"extra")
        elif damage == "symlink":
            (root / "unexpected").symlink_to(target)
        else:
            target.unlink()
        return result

    monkeypatch.setattr(origins, "read_prediction_evidence", changed)
    with pytest.raises((ValueError, OSError)):
        owner.validate_state(state)
    assert len(calls) == (1 if damage == "symlink" else 2)
    assert paths.run_state_path.read_bytes() == authority


def test_hardlink_ctime_change_uses_full_validation_fallback(
    closed_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A harmless link invalidates reuse without rejecting unchanged bytes."""
    paths, state, owner, calls = operation(closed_source, tmp_path, monkeypatch)
    head = io.publication_records(state.metadata)[-1]
    root = io.capsule_path(paths.work_dir, head["id"], 3)
    original = origins.read_prediction_evidence

    def linked(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        os.link(root / "bootstrap_config.json", tmp_path / "external-link")
        return result

    monkeypatch.setattr(origins, "read_prediction_evidence", linked)
    owner.validate_state(state)
    assert len(calls) == 2
    assert io.committed_evaluator(paths.work_dir, state)[0] == owner.active_evaluator


def test_descriptor_mutation_reloads_authenticated_metadata(
    closed_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The passed descriptor is not a mutable trusted token for later callers."""
    paths, state, owner, calls = operation(closed_source, tmp_path, monkeypatch)
    original = origins.read_prediction_evidence

    def modified(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        args[2]["active_evaluator"]["name"] = "untrusted"
        return result

    monkeypatch.setattr(origins, "read_prediction_evidence", modified)
    descriptor = owner.validate_state(state)
    assert len(calls) == 2
    assert owner.active_evaluator["name"] != "untrusted"
    assert descriptor["active_evaluator"] == owner.active_evaluator
    assert io.committed_evaluator(paths.work_dir, state)[0] == owner.active_evaluator


def test_changed_record_cannot_reuse_validation(
    closed_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The proof binds the exact reference as well as unchanged capsule bytes."""
    paths, state, owner, calls = operation(closed_source, tmp_path, monkeypatch)
    authority = paths.run_state_path.read_bytes()
    head = io.publication_records(state.metadata)[-1]
    original = origins.read_prediction_evidence

    def changed(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        head["descriptor_sha256"] = "0" * 64
        return result

    monkeypatch.setattr(origins, "read_prediction_evidence", changed)
    with pytest.raises(ValueError, match="descriptor changed"):
        owner.validate_state(state)
    assert len(calls) == 2
    assert paths.run_state_path.read_bytes() == authority
