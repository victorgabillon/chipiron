"""Scalar population export must not resolve the already validated state again."""

from collections import Counter
from typing import TYPE_CHECKING, Any

import pytest
from anemone.checkpoints.state_handles import CheckpointBackedStateHandle
from anemone.nodes.tree_node import TreeNode
from anemone.training_export import builders

from chipiron.environments.morpion.bootstrap.runtime import observations
from chipiron.environments.morpion.bootstrap.runtime.checkpoint_codec import (
    ChipironMorpionStateCheckpointCodec,
)
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
    AnemoneMorpionSearchRunnerArgs,
)
from tests.environments.test_morpion_checkpoint_format3 import graph
from tests.environments.test_python_population_proofs import observed_runner
from tests.environments.test_python_population_sampling import extract

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


@pytest.mark.parametrize(
    ("payload_mode", "capacity", "cold"),
    [(None, 0, False)]
    + [
        (mode, capacity, cold)
        for mode in ("anchor", "delta_when_safe")
        for capacity in (0, 2)
        for cold in (False, True)
    ],
)
def test_real_population_resolves_once_before_selected_anchors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload_mode: str | None,
    capacity: int,
    cold: bool,
) -> None:
    """Real handles, output bytes and a prior-behavior bypass protect the work bound."""
    owner = AnemoneMorpionSearchRunner(
        AnemoneMorpionSearchRunnerArgs(
            random_seed=4,
            growth_state_eviction_recent_window=0,
            growth_state_eviction_payload_mode=payload_mode or "anchor",
        )
    )
    owner.load_or_create(None, None)
    owner.grow(3)
    if payload_mode is not None:
        # A zero recent window admits parents too, exercising real delta chains.
        for node in owner.iter_scientific_nodes():
            owner._maybe_evict_one_cold_node(node, policy="frontier_cold")
        assert owner._state_eviction_metrics.eviction_success_count > 0
        if payload_mode == "delta_when_safe":
            assert owner._state_eviction_metrics.delta_payload_count > 0
    if cold:
        path = tmp_path / "checkpoint.json.zst"
        owner.save_checkpoint(path)
        owner.load_or_create(path, None)
        assert owner._population_proofs is None
    runner = observed_runner(owner)
    resolvers = {
        id(node.state_handle.resolver): node.state_handle.resolver
        for node in runner.items
        if isinstance(node.state_handle, CheckpointBackedStateHandle)
    }
    for resolver in resolvers.values():
        if cold:
            resolver.state_cache_capacity = capacity
        else:
            resolver.cache_size = capacity

    calls: Counter[str] = Counter()
    state_property = TreeNode.state
    guard = observations._python_physical_guard
    snapshot = builders.build_training_node_snapshot
    codec = ChipironMorpionStateCheckpointCodec
    dump, anchor, delta = (
        codec.dump_state_ref,
        codec.load_anchor_ref,
        codec.load_child_from_delta,
    )

    def state(node: Any) -> Any:
        calls["state"] += 1
        assert state_property.fget is not None
        return state_property.fget(node)

    def guarded(value: Any) -> Any:
        calls["guard"] += 1
        return guard(value)

    def dumped(instance: Any, value: Any) -> Any:
        calls["export_anchor"] += 1
        return dump(instance, value)

    def loaded_anchor(instance: Any, *args: Any, **kwargs: Any) -> Any:
        calls["decode"] += 1
        return anchor(instance, *args, **kwargs)

    def loaded_delta(instance: Any, *args: Any, **kwargs: Any) -> Any:
        calls["decode"] += 1
        return delta(instance, *args, **kwargs)

    def prior_snapshot(node: Any, **kwargs: Any) -> Any:
        if kwargs["state_ref_dumper"] is None:
            kwargs["state_ref_dumper"] = lambda state: None
        return snapshot(node, **kwargs)

    def assert_work_bound(counts: Counter[str], selected: int) -> None:
        assert counts["state"] == len(runner.items) + 2 * selected
        assert counts["guard"] == len(runner.items)
        assert counts["export_anchor"] == selected

    monkeypatch.setattr(TreeNode, "state", property(state))
    monkeypatch.setattr(observations, "_python_physical_guard", guarded)
    monkeypatch.setattr(codec, "dump_state_ref", dumped)
    monkeypatch.setattr(codec, "load_anchor_ref", loaded_anchor)
    monkeypatch.setattr(codec, "load_child_from_delta", loaded_delta)
    for generation in (1, 2):
        runner.tracker.generation = runner.tracker.revision = generation
        results = []
        counts = []
        for previous in (False, True):
            # Match decoded-cache starts; leave production proof ownership intact.
            for resolver in resolvers.values():
                cache = (
                    resolver._resolved_states if cold else resolver._decoded_state_cache
                )
                cache.clear()
            calls.clear()
            monkeypatch.setattr(
                builders,
                "build_training_node_snapshot",
                prior_snapshot if previous else snapshot,
            )
            results.append(
                extract(
                    runner,
                    tmp_path / f"g{generation}-prior{previous}.jsonl",
                    deferred=True,
                )
            )
            counts.append(calls.copy())
            assert all(
                len(r._resolved_states if cold else r._decoded_state_cache) <= capacity
                for r in resolvers.values()
            )
        assert results[0] == results[1]
        selected = len(results[0].splitlines()) - 1
        assert selected > 0
        assert_work_bound(counts[0], selected)
        # The same acceptance assertion must detect the realistic old caller.
        with pytest.raises(AssertionError):
            assert_work_bound(counts[1], selected)
        assert counts[1]["state"] - counts[0]["state"] == len(runner.items)
        assert counts[1]["guard"] == counts[0]["guard"]
        assert counts[1]["export_anchor"] == counts[0]["export_anchor"]
        if resolvers and capacity == 0:
            assert counts[1]["decode"] > counts[0]["decode"] > 0
        elif not resolvers:
            assert counts[1]["decode"] == counts[0]["decode"] == 0


def test_scalar_snapshot_never_touches_an_unrequested_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The no-reference seam omits state access, while full export still accesses it."""
    owner = graph()
    node = next(owner.iter_scientific_nodes())
    calls = []
    message = "unavailable state"

    def unavailable(item: Any) -> Any:
        calls.append(item.id)
        raise ValueError(message)

    monkeypatch.setattr(TreeNode, "state", property(unavailable))
    assert (
        owner.training_node_snapshot(node, include_state_ref=False).state_ref_payload
        is None
    )
    assert not calls
    with pytest.raises(ValueError, match="unavailable state"):
        owner.training_node_snapshot(node)
    assert calls == [node.id]
