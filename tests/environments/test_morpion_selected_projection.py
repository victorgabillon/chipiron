"""Owned selected responses reuse scientific exports without hidden inventories."""

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from anemone.checkpoints.state_handles import CheckpointBackedStateHandle
from anemone.nodes.tree_node import TreeNode
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
from valanga.evaluations import Certainty, Value

from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
    load_closed_scientific_snapshot,
)
from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    GrowthPredictionOrigins,
)
from chipiron.environments.morpion.bootstrap.runtime.checkpoint_codec import (
    ChipironMorpionStateCheckpointCodec,
)
from chipiron.environments.morpion.bootstrap.runtime.observations import (
    NativeObservations,
    PythonObservations,
)
from tests.environments.test_morpion_closed_scientific_snapshot import closed
from tests.environments.test_morpion_public_node_lookup import tracked_runner
from tests.environments.test_native_population_sampling import _Search

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.fast


def owned_population(minimum: int) -> Any:
    """Grow actual legal nodes, then bind the existing explicit fixture provenance."""
    owner, _ = tracked_runner(1.0)
    tracker = owner._prediction_origins
    owner._prediction_origins = None
    owner.apply_effective_runtime_config(
        replace(owner._last_applied_runtime_config, tree_branch_limit=4 * minimum)
    )
    for _ in range(128):
        if owner.current_tree_size() >= minimum:
            break
        owner.grow(1)
    assert owner.current_tree_size() >= minimum
    bind_origins(owner, tracker)
    owner.scientific_runtime().tree.descendants.enable_strict_public_ids()
    return owner


def bind_origins(owner: Any, tracker: Any) -> None:
    """Reuse fixture-only provenance after ordinary growth or independent restore."""
    nodes = tuple(owner.iter_scientific_nodes())
    origin = next(iter(tracker.current.values()))
    owner._prediction_origins = replace(
        tracker,
        expected_values={str(n.id): n.tree_evaluation.direct_value for n in nodes},
        current={
            str(n.id): origin
            for n in nodes
            if n.tree_evaluation.direct_value is not None
        },
    )


def assert_selected_work(
    rows: tuple[bytes, ...], expected: tuple[bytes, ...], work: dict[str, int]
) -> None:
    """Reject a full-inventory bypass with the same guard and identical output bytes."""
    assert rows == expected
    assert work["inventory"] == work["registry"] == 0
    assert work["snapshots"] == work["anchors"] == 100
    assert work["state_accesses"] == 200


@pytest.mark.parametrize("minimum", [128, 384])
def test_real_selected_export_work_and_full_inventory_negative_control(
    monkeypatch: pytest.MonkeyPatch, minimum: int
) -> None:
    """Cold origins stay global; warm 100-ID responses have no N inventory work."""
    owner = owned_population(minimum)
    try:
        keys = tuple(str(n.id) for n in owner.iter_scientific_nodes())[:100]
        expected = PythonObservations(owner).project(keys).rows
        work = dict.fromkeys(
            (
                "inventory",
                "registry",
                "snapshots",
                "anchors",
                "state_accesses",
                "audits",
            ),
            0,
        )
        inventory = owner.iter_scientific_nodes
        registry = owner.scientific_runtime().tree.descendants
        registry_iter = registry._iter_public_nodes
        snapshot = owner.training_node_snapshot
        dump = MorpionStateCheckpointCodec.dump_state_ref
        state = TreeNode.state.fget
        audit = GrowthPredictionOrigins.audit

        def counted_inventory() -> Iterator[Any]:
            for node in inventory():
                work["inventory"] += 1
                yield node

        def counted_registry() -> Iterator[Any]:
            for node in registry_iter():
                work["registry"] += 1
                yield node

        def counted_snapshot(node: Any, **kwargs: Any) -> Any:
            work["snapshots"] += 1
            return snapshot(node, **kwargs)

        def counted_dump(codec: Any, board: Any) -> Any:
            work["anchors"] += 1
            return dump(codec, board)

        def counted_state(node: Any) -> Any:
            work["state_accesses"] += 1
            assert state is not None
            return state(node)

        def counted_audit(tracker: Any, runtime: Any) -> None:
            work["audits"] += 1
            audit(tracker, runtime)

        monkeypatch.setattr(owner, "iter_scientific_nodes", counted_inventory)
        monkeypatch.setattr(registry, "_iter_public_nodes", counted_registry)
        monkeypatch.setattr(owner, "training_node_snapshot", counted_snapshot)
        monkeypatch.setattr(MorpionStateCheckpointCodec, "dump_state_ref", counted_dump)
        monkeypatch.setattr(TreeNode, "state", property(counted_state))
        monkeypatch.setattr(GrowthPredictionOrigins, "audit", counted_audit)
        source = owner.observations(selective=True)
        assert work["audits"] == 1 and work["inventory"] == 0
        assert source._ids is None and source._population_proofs is None
        for _ in range(2):
            work.update(dict.fromkeys(work, 0))
            response = source.project(keys)
            assert_selected_work(response.rows, expected, work)
            assert work["audits"] == 0
            assert response.source == source.projection_source
            assert json.loads(response.source)["nodes"] == owner.current_tree_size()
            assert source._ids is None and source._population_proofs is None
        work.update(dict.fromkeys(work, 0))
        old = PythonObservations(owner).project(keys)
        assert old.rows == expected
        assert work["inventory"] == owner.current_tree_size()
        with pytest.raises(AssertionError):
            assert_selected_work(old.rows, expected, work)
    finally:
        owner.discard_uncommitted_runtime()


@pytest.mark.parametrize("damage", ["id", "direct", "interrupted", "model", "revision"])
def test_selected_projection_preserves_owner_refusals(damage: str) -> None:
    """Unrequested corruption is refused at its write or full origin admission."""
    owner = owned_population(128)
    try:
        source = owner.observations(selective=True)
        nodes = owner.scientific_runtime()._nodes_by_public_id()
        keys = tuple(nodes)[:2]
        excluded = nodes[next(reversed(nodes))]
        if damage == "id":
            with pytest.raises(AttributeError):
                excluded.tree_node.id_ = int(keys[0])
        elif damage == "direct":
            excluded.tree_evaluation.direct_value = Value(71, Certainty.ESTIMATE)
            with pytest.raises(ValueError, match="outside observed"):
                owner.observations(selective=True)
        else:
            if damage == "interrupted":
                owner.scientific_runtime().tree.descendants.invalidate_public_node_lookup()
            elif damage == "model":
                owner.scientific_runtime().evaluator_version += 1
            else:
                owner._prediction_origins.revision += 1
            with pytest.raises(
                (ValueError, RuntimeError), match=r"changed|interrupted"
            ):
                source.project(keys)
    finally:
        owner.discard_uncommitted_runtime()


def test_selected_batch_is_detached_atomic_bounded_and_cold_fenced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No nested mutable values escape; errors or restore cannot return a partial batch."""
    owner = owned_population(128)
    try:
        source = owner.observations(selective=True)
        keys = tuple(owner.scientific_runtime()._nodes_by_public_id())[:3]
        response = source.project(keys)
        decoded = json.loads(response.rows[0])
        decoded["contract"]["values"].clear()
        assert source.project(keys) == response
        with pytest.raises(ValueError, match="byte limit"):
            source.project(keys, max_bytes=1)
        with pytest.raises(ValueError, match="count limit"):
            source.project(keys * 1366)
        with pytest.raises(KeyError):
            source.project((*keys, "absent"))
        snapshot = owner.training_node_snapshot
        calls = 0

        def interrupted(node: Any) -> Any:
            nonlocal calls
            result = snapshot(node)
            calls += 1
            if calls == 2:
                owner._prediction_origins.revision += 1
            return result

        with monkeypatch.context() as scoped:
            scoped.setattr(owner, "training_node_snapshot", interrupted)
            with pytest.raises(ValueError, match="changed"):
                source.project(keys)
        tracker = owner._prediction_origins
        owner._prediction_origins = None
        checkpoint = tmp_path / "selected.json.zst"
        owner.save_checkpoint(checkpoint)
        owner.load_or_create(checkpoint, None)
        bind_origins(owner, tracker)
        assert not owner.scientific_runtime().tree.descendants.strict_public_ids
        with pytest.raises(ValueError, match="changed"):
            source.project(keys)
        owner.scientific_runtime().tree.descendants.enable_strict_public_ids()
        cold = owner.observations(selective=True).project(keys)
        assert cold.rows == response.rows and cold.source != response.source
    finally:
        owner.discard_uncommitted_runtime()


def test_native_selected_transport_avoids_order_inventory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The existing indexed native transport feeds the exact same response consumer."""
    search = _Search(load_closed_scientific_snapshot(closed(tmp_path / "source")))
    keys = tuple(str(key) for key in search.rows)[:3]
    expected = NativeObservations(search).project(keys)

    def forbid(*_args: Any, **_kwargs: Any) -> Any:
        message = "Hidden complete order inventory"
        raise AssertionError(message)

    monkeypatch.setattr(search, "direct_page", forbid)
    source = NativeObservations(search, selective=True)
    assert source.project(keys) == expected
    assert source._ids is None
    with pytest.raises(AssertionError, match="Hidden complete"):
        NativeObservations(search).project(keys)
    search.revision += 1
    with pytest.raises(ValueError, match="changed"):
        source.project(keys)


@pytest.mark.parametrize(
    ("payload_mode", "capacity", "cold"),
    [("anchor", 0, False), ("delta_when_safe", 0, False), ("delta_when_safe", 2, True)],
)
def test_selected_evicted_reconstruction_is_explicit_and_output_identical(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    payload_mode: str,
    capacity: int,
    cold: bool,
) -> None:
    """No scope opening resolves states; requested delta ancestry can exceed K."""
    owner = owned_population(128)
    try:
        keys = tuple(owner.scientific_runtime()._nodes_by_public_id())[:100]
        expected = owner.observations(selective=True).project(keys).rows
        owner._args = replace(
            owner._args,
            growth_state_eviction_recent_window=0,
            growth_state_eviction_payload_mode=payload_mode,
        )
        owner._growth_eviction_recent_node_ids.clear()
        owner._growth_eviction_recent_node_id_set.clear()
        for node in owner.iter_scientific_nodes():
            owner._maybe_evict_one_cold_node(node, policy="frontier_cold")
        assert owner._state_eviction_metrics.eviction_success_count > 0
        if payload_mode == "delta_when_safe":
            assert owner._state_eviction_metrics.delta_payload_count > 0
        if cold:
            tracker = owner._prediction_origins
            owner._prediction_origins = None
            checkpoint = tmp_path / "evicted.json.zst"
            owner.save_checkpoint(checkpoint)
            owner.load_or_create(checkpoint, None)
            bind_origins(owner, tracker)
            owner.scientific_runtime().tree.descendants.enable_strict_public_ids()
        resolvers = {
            id(node.state_handle.resolver): node.state_handle.resolver
            for node in owner.iter_scientific_nodes()
            if isinstance(node.state_handle, CheckpointBackedStateHandle)
        }
        assert resolvers
        for resolver in resolvers.values():
            if cold:
                resolver.state_cache_capacity = capacity
                resolver._resolved_states.clear()
            else:
                resolver.cache_size = capacity
                resolver._decoded_state_cache.clear()
        codec = ChipironMorpionStateCheckpointCodec
        anchor, delta = codec.load_anchor_ref, codec.load_child_from_delta
        calls = {"anchor": 0, "delta": 0}

        def loaded_anchor(instance: Any, *args: Any, **kwargs: Any) -> Any:
            calls["anchor"] += 1
            return anchor(instance, *args, **kwargs)

        def loaded_delta(instance: Any, *args: Any, **kwargs: Any) -> Any:
            calls["delta"] += 1
            return delta(instance, *args, **kwargs)

        monkeypatch.setattr(codec, "load_anchor_ref", loaded_anchor)
        monkeypatch.setattr(codec, "load_child_from_delta", loaded_delta)
        source = owner.observations(selective=True)
        assert calls == {"anchor": 0, "delta": 0}
        assert source.project(keys).rows == expected
        assert calls["anchor"] + calls["delta"] > 0
        if payload_mode == "delta_when_safe":
            assert calls["delta"] > 0
        assert all(
            len(r._resolved_states if cold else r._decoded_state_cache) <= capacity
            for r in resolvers.values()
        )
    finally:
        owner.discard_uncommitted_runtime()
