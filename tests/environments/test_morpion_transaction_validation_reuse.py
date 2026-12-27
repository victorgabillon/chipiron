"""Reuse a closed validation only inside one unchanged publication operation."""

import os
import shutil
from dataclasses import replace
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
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_model_activation_edges import propose
from tests.environments.test_morpion_prediction_origin_writes import grow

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


def count_evidence(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count complete semantic reads without replacing any validation."""
    calls: list[int] = []
    original = origins.read_prediction_evidence

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(origins, "read_prediction_evidence", counted)
    return calls


def test_prediction_reuse_ends_with_the_publication(
    closed_source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep byte checks; independent readers and a closed owner restart semantics."""
    paths, state, owner, capsule_calls = operation(closed_source, tmp_path, monkeypatch)
    calls = count_evidence(monkeypatch)
    owner.validate_state(state)
    owner.validate_state(state)
    assert len(calls) == 1
    assert len(capsule_calls) == 2
    head = io.publication_records(state.metadata)[-1]
    assert origins.read_committed_prediction_origins(paths.work_dir, head) is not None
    assert len(calls) == 2
    owner.close()
    owner.validate_state(state)
    assert len(calls) == 3


@pytest.mark.parametrize("change", ["authority", "files", "during_read", "import"])
def test_prediction_reuse_invalidated_or_refused(
    closed_source: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Changed dependencies and external ancestors cannot inherit a local proof."""
    paths, state, owner, _ = operation(closed_source, tmp_path, monkeypatch)
    head = io.publication_records(state.metadata)[-1]
    target = paths.work_dir / head["descriptor_path"]
    original = origins.read_prediction_evidence
    calls: list[int] = []

    def changed(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        tracker = original(*args, **kwargs)
        assert tracker is not None
        if change == "import":
            # The recursive reader has already been tested separately. Its result
            # here must never authorize reuse without its external dependencies.
            tracker.imported_source = {"test": "external-ancestor"}
        elif change == "during_read" and len(calls) == 1:
            os.link(target, tmp_path / "link")
        return tracker

    monkeypatch.setattr(origins, "read_prediction_evidence", changed)
    owner.validate_state(state)
    if change == "authority":
        value = io.read_object(paths.run_state_path)
        value["metadata"]["test_advisory_revision"] = 1
        atomic_json(paths.run_state_path, value)
    elif change == "files":
        os.link(target, tmp_path / "link")
    owner.validate_state(state)
    assert len(calls) == 2
    owner.validate_state(state)
    assert len(calls) == (3 if change == "import" else 2)


@pytest.fixture(name="receipt_source", scope="module")
def fixture_receipt_source(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Any, Path]:
    """Keep a real accepted EMA patch and historical model in a small capsule."""
    root = tmp_path_factory.mktemp("receipt-source")
    with pytest.MonkeyPatch.context() as monkeypatch:
        local_leaderboard(monkeypatch, root)
        args, paths, _ = setup_activation(
            root / "work", model_only_activation=True, blend_alpha=0.1
        )
        assert propose(args).patch_written
        grow(args, paths)
    return args, paths.work_dir


def test_prediction_receipt_authority_is_rechecked(
    receipt_source: tuple[Any, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unchanged capsule bytes do not override the actual accepted receipt ledger."""
    from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
        RECEIPTS_METADATA_KEY,
    )

    paths, state, owner, _ = operation(receipt_source[1], tmp_path, monkeypatch)
    calls = count_evidence(monkeypatch)
    owner.validate_state(state)
    value = io.read_object(paths.run_state_path)
    value["metadata"][RECEIPTS_METADATA_KEY]["receipts"][0]["evaluator_name"] += (
        "-changed"
    )
    atomic_json(paths.run_state_path, value)
    with pytest.raises(ValueError, match="accepted receipt ledger"):
        owner.validate_state(state)
    assert len(calls) == 2


@pytest.mark.parametrize("damage", ["descriptor", "model"])
def test_prediction_historical_dependencies_are_rechecked(
    receipt_source: tuple[Any, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    """A new-model head still depends on real old seals and model bytes."""
    from chipiron.environments.morpion.bootstrap.model_activation import (
        activate_model,
        prepare_model_activation_request,
    )

    local_leaderboard(monkeypatch, tmp_path)
    args, source = receipt_source
    paths, _, _, _ = operation(source, tmp_path, monkeypatch)
    request = prepare_model_activation_request(paths, training_generation=1)
    activate_model(paths, request)
    state = grow(replace(args, work_dir=paths.work_dir), paths)
    records = io.publication_records(state.metadata)
    head = records[-1]
    owner = publication.DurableGenerationPublication(
        paths,
        scientific_v2_producer=head["scientific_identity"]["producer"]["identity"],
        closed_scientific_snapshot=True,
    )
    owner.validate_state(state)
    old_descriptor = io.read_committed_descriptor(paths.work_dir, records[0])
    if damage == "descriptor":
        target = paths.work_dir / records[0]["descriptor_path"]
        message = "[Dd]escriptor|[Ss]eal"
    else:
        pin = old_descriptor["model_pins"][0]
        descriptor = io.read_committed_descriptor(paths.work_dir, head)
        assert pin["sha256"] not in {p["sha256"] for p in descriptor["model_pins"]}
        model = io.capsule_path(paths.work_dir, records[0]["id"], 3) / pin["path"]
        target = next(p for p in model.rglob("*") if p.is_file())
        message = "authentic retained model pin"
    target.write_bytes(b"corrupt")
    # The current capsule is untouched; only the semantic reader can reject this.
    io.validate_capsule(paths.work_dir, head)
    with pytest.raises(ValueError, match=message):
        owner.validate_state(state)


def test_native_growth_reuses_semantics_not_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Compare real Growth reads with reuse disabled, including next-step state."""
    from chipiron.environments.morpion.bootstrap.accepted_growth_runtime import (
        persistent_growth_runtime,
    )
    from chipiron.environments.morpion.bootstrap.config import (
        MorpionBootstrapRolloutConfig,
    )
    from chipiron.environments.morpion.bootstrap.model_activation import (
        activate_model,
        prepare_model_activation_request,
    )
    from tests.environments.test_morpion_accepted_runtime import cold, grow_cached
    from tests.environments.test_morpion_unique_node_budget import payload

    local_leaderboard(monkeypatch, tmp_path)
    args, seed, _ = setup_activation(
        tmp_path / "seed",
        model_only_activation=True,
        blend_alpha=0.1,
        queued_reevaluation=True,
        rollout=MorpionBootstrapRolloutConfig(
            enabled=True,
            max_extra_steps=2,
            allocation_count=1,
            random_seed=13,
            allocation_random_seed=17,
        ),
    )
    calls = count_evidence(monkeypatch)
    original = publication.DurableGenerationPublication._validate_prediction_evidence

    def uncached(self: Any, head: Any, descriptor: Any) -> None:
        self._validated_prediction = None
        original(self, head, descriptor)

    counts: dict[str, list[int]] = {}
    graphs: list[object] = []
    for mode in ("baseline", "reuse"):
        paths = MorpionBootstrapPaths.from_work_dir(tmp_path / mode)
        shutil.copytree(seed.work_dir, paths.work_dir)
        local_args = replace(args, work_dir=paths.work_dir)
        counts[mode] = []
        with monkeypatch.context() as patch, persistent_growth_runtime() as cache:
            if mode == "baseline":
                patch.setattr(
                    publication.DurableGenerationPublication,
                    "_validate_prediction_evidence",
                    uncached,
                )
            for step in ("growth1", "growth2", "activation", "growth3"):
                calls.clear()
                if step == "activation":
                    assert propose(local_args).patch_written
                    request = prepare_model_activation_request(
                        paths, training_generation=1
                    )
                    activate_model(paths, request)
                else:
                    grow_cached(local_args, paths, cache)
                counts[mode].append(len(calls))
            after = load_bootstrap_run_state(paths.run_state_path)
            before_restore = len(calls)
            recovered = cold(paths, after)
            try:
                assert len(calls) > before_restore
                assert cache.runner is not None
                assert payload(cache.runner) == payload(recovered)
                graphs.append(payload(cache.runner))
                cache.runner.grow(1)
                recovered.grow(1)
                assert payload(cache.runner) == payload(recovered)
                graphs.append(payload(cache.runner))
            finally:
                recovered.discard_uncommitted_runtime()
    assert graphs[:2] == graphs[2:]
    assert all(
        new < old for old, new in zip(counts["baseline"], counts["reuse"], strict=True)
    )
    with capsys.disabled():
        print(f"Complete evidence reads (Growth/Growth/activation/Growth): {counts}")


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
