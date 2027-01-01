"""One frozen dependency inventory reuses evidence, never publication authority."""

import json
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    dataset_publication,
    live_source,
    training_publication,
)
from chipiron.environments.morpion.bootstrap import live_recovery as recovery
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    bootstrap_config_sha256,
    save_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import Ref, Source
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
)

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.run_state import (
        MorpionBootstrapRunState,
    )

pytestmark = pytest.mark.fast


@pytest.fixture
def inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[MorpionBootstrapPaths, MorpionBootstrapRunState, dict[str, Any]]:
    """Use actual file references with a small, explicit candidate dependency graph."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    config = bootstrap_config_from_args(MorpionBootstrapArgs(work_dir=tmp_path))
    save_bootstrap_config(config, paths.bootstrap_config_path)
    graph = tmp_path / "checkpoint" / "graph"
    graph.parent.mkdir()
    graph.write_bytes(b"initial graph")
    weights = tmp_path / "model" / "weights"
    weights.parent.mkdir()
    weights.write_bytes(b"initial weights")
    graph_ref = recovery.reference(paths, graph).to_metadata()
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({"first": graph_ref, "second": graph_ref}))
    parents = {
        "candidate": {
            "inputs": [
                graph_ref,
                recovery.reference(paths, proof).to_metadata(),
                graph_ref,
            ],
            "model": {
                "path": "model",
                "sha256": recovery.artifact_digest(weights.parent),
            },
        }
    }
    state = replace(
        initialize_bootstrap_run_state(),
        generation=1,
        latest_runtime_checkpoint_path="checkpoint",
        latest_rows_path="checkpoint/graph",
        latest_model_bundle_paths={"candidate": "model"},
        metadata={
            "bootstrap_config_hash": bootstrap_config_sha256(config),
            recovery.KEY: {
                "mode": "live",
                "sources": [],
                "closure": [graph_ref],
            },
        },
    )
    monkeypatch.setattr(
        training_publication, "latest_candidate_parents", lambda *_: parents
    )
    monkeypatch.setattr(recovery, "publication_records", lambda _: [])
    return paths, state, parents


def reference_counts(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    """Count only full reference reads at the boundary being optimized."""
    original = recovery.reference
    calls: Counter[str] = Counter()

    def counted(paths: MorpionBootstrapPaths, path: Path) -> Ref:
        calls[paths.relative_to_work_dir(path)] += 1
        return original(paths, path)

    monkeypatch.setattr(recovery, "reference", counted)
    return calls


def test_dependency_reference_counts_and_cold_parity(
    inventory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hot scopes hash four distinct files once; cold retains all seventeen reads."""
    paths, state, _parents = inventory
    calls = reference_counts(monkeypatch)
    cold = recovery._runtime_dependencies(paths, state, recovering=True)
    assert calls == {
        "bootstrap_config.json": 1,
        "checkpoint/graph": 12,
        "proof.json": 2,
        "model/weights": 2,
    }
    for _ in range(2):
        calls.clear()
        assert recovery._runtime_dependencies(paths, state) == cold
        assert calls == dict.fromkeys(cold[0], 1)
    assert cold[1] == {
        recovery.artifact_digest(paths.work_dir / "model"): paths.work_dir / "model"
    }


def test_dependency_reference_scope_does_not_survive_next_call(
    inventory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later preparation or precommit starts with full hashes and refuses changes."""
    paths, state, _parents = inventory
    recovery._runtime_dependencies(paths, state)
    calls = reference_counts(monkeypatch)
    (paths.work_dir / "checkpoint" / "graph").write_bytes(b"changed graph")
    with pytest.raises(ValueError, match="Recovery input Ref changed"):
        recovery._runtime_dependencies(paths, state)
    assert calls["checkpoint/graph"] == 1


def test_dependency_reuse_keeps_domain_readers(
    inventory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Source, accepted Dataset and accepted Training validation run in both modes."""
    paths, state, parents = inventory
    source = Source("fixture", 1, "a" * 64, 1, 0)
    state.metadata[recovery.KEY]["sources"] = [
        {
            "source": source.to_metadata(),
            "accepted_dataset": {},
            "accepted_training": {},
        }
    ]
    seen = []

    def read_source(*_: Any) -> dict[str, Any]:
        seen.append("source")
        return {"inputs": {"graph": parents["candidate"]["inputs"][0]}}

    monkeypatch.setattr(live_source, "read_source", read_source)
    monkeypatch.setattr(
        dataset_publication,
        "accepted_dataset_identity",
        lambda *_: seen.append("dataset"),
    )
    monkeypatch.setattr(
        training_publication,
        "accepted_selected_model",
        lambda *_: seen.append("training"),
    )
    monkeypatch.setattr(
        training_publication,
        "_accepted_selected_model",
        lambda *_, **_kwargs: seen.append("training"),
    )
    hot = recovery._runtime_dependencies(paths, state)
    assert recovery._runtime_dependencies(paths, state, recovering=True) == hot
    assert seen == ["source", "dataset", "training"] * 2


@pytest.mark.parametrize("location", ["candidate", "closure"])
@pytest.mark.parametrize("field", ["sha256", "bytes"])
def test_dependency_reuse_checks_every_expected_ref(
    inventory: Any, location: str, field: str
) -> None:
    """An already verified path cannot hide a contradictory expected identity."""
    paths, state, parents = inventory
    ref = dict(parents["candidate"]["inputs"][0])
    ref[field] = "0" * 64 if field == "sha256" else ref["bytes"] + 1
    if location == "candidate":
        parents["candidate"]["inputs"].append(ref)
    else:
        state.metadata[recovery.KEY]["closure"].append(ref)
    with pytest.raises(
        ValueError, match=r"Ref changed|Previous cut dependency changed"
    ):
        recovery._runtime_dependencies(paths, state)


@pytest.mark.parametrize("mutation", ["file", "directory"])
def test_dependency_reuse_preserves_initial_pre_hash_fence(
    inventory: Any, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    """Neither a post-hash file change nor a new member establishes a fresh fence."""
    paths, state, _parents = inventory
    original = recovery.reference

    def change_after_hash(owner: MorpionBootstrapPaths, path: Path) -> Ref:
        ref = original(owner, path)
        if ref.path == "checkpoint/graph":
            if mutation == "file":
                path.write_bytes(b"changed graph")
            else:
                (path.parent / "added").write_bytes(b"not inventoried")
        return ref

    monkeypatch.setattr(recovery, "reference", change_after_hash)
    with pytest.raises(ValueError, match="dependency changed during inventory"):
        recovery._runtime_dependencies(paths, state)


def test_dependency_reuse_refuses_change_before_duplicate(
    inventory: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later metadata read cannot reuse an earlier dependency after changing it."""
    paths, state, _parents = inventory
    original = recovery.reference

    def change_after_proof(owner: MorpionBootstrapPaths, path: Path) -> Ref:
        ref = original(owner, path)
        if ref.path == "proof.json":
            (paths.work_dir / "checkpoint" / "graph").write_bytes(b"changed graph")
        return ref

    monkeypatch.setattr(recovery, "reference", change_after_proof)
    with pytest.raises(ValueError, match="dependency changed during inventory"):
        recovery._runtime_dependencies(paths, state)


@pytest.mark.parametrize(
    "mutation", ["change", "replace", "add", "remove", "symlink", "parent_symlink"]
)
def test_dependency_reuse_checks_final_scope_fence(
    inventory: Any, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    """Changes after the last reference read still refuse the entire inventory."""
    paths, state, _parents = inventory
    state.metadata[recovery.KEY]["closure"] = []
    graph = paths.work_dir / "checkpoint" / "graph"

    def mutate(*_: Any) -> dict[str, Any]:
        if mutation == "change":
            graph.write_bytes(b"changed graph")
        elif mutation == "replace":
            replacement = paths.work_dir / "replacement"
            replacement.write_bytes(graph.read_bytes())
            replacement.replace(graph)
        elif mutation == "add":
            (graph.parent / "added").write_bytes(b"not inventoried")
        elif mutation == "remove":
            graph.unlink()
        elif mutation == "symlink":
            graph.unlink()
            graph.symlink_to(paths.work_dir / "model" / "weights")
        else:
            moved = paths.work_dir / "moved-checkpoint"
            graph.parent.rename(moved)
            graph.parent.symlink_to(moved, target_is_directory=True)
        return {}

    monkeypatch.setattr(training_publication, "latest_candidate_parents", mutate)
    with pytest.raises(ValueError):
        recovery._runtime_dependencies(paths, state)
