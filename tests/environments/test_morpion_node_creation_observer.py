"""Immediate registered-state observations do not alter native search decisions."""

from typing import Any

import pytest

from chipiron.environments.morpion.bootstrap.config import MorpionBootstrapRolloutConfig
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
    AnemoneMorpionSearchRunnerArgs,
    default_search_args,
)
from tests.environments.test_morpion_unique_node_budget import payload


def search(maximum: int | None = None) -> AnemoneMorpionSearchRunner:
    """Use native selective expansion with three independent RNG streams."""
    result = AnemoneMorpionSearchRunner(
        AnemoneMorpionSearchRunnerArgs(
            max_tree_nodes=maximum,
            search_args=default_search_args(
                rollout=MorpionBootstrapRolloutConfig(
                    enabled=True,
                    max_extra_steps=3,
                    random_seed=13,
                    allocation_count=1,
                    allocation_random_seed=17,
                )
            ),
        )
    )
    result.load_or_create(None, None)
    return result


@pytest.mark.parametrize("maximum", [None, 5, 100])
def test_registration_observer_preserves_search_and_budget_rollback(
    maximum: int | None,
) -> None:
    """Observe initial/continuation births before further work, with exact RNG parity."""
    observed, reference = search(maximum), search(maximum)
    discoveries: list[str] = []
    try:
        native = observed._require_runtime()
        original = native.tree.descendants.register_descendant

        def observe(node: Any) -> None:
            assert (
                native.tree.descendants.node_at(
                    tree_depth=node.tree_depth, state_tag=node.tag
                )
                is node
            )
            assert str(node.id) not in discoveries
            discoveries.append(str(node.id))

        with observed.observe_node_creation(observe):
            observed.grow(2)
        reference.grow(2)
        assert discoveries
        assert payload(observed) == payload(reference)
        assert native.tree.descendants.register_descendant == original
        if maximum == 5:
            # Independently legal discoveries can survive native budget rollback;
            # their preservation does not promote them into recovered science.
            assert len(discoveries) > observed.current_tree_size()
    finally:
        observed.discard_uncommitted_runtime()
        reference.discard_uncommitted_runtime()


def test_preservation_failure_stops_before_another_discovery() -> None:
    """A post-registration failure escapes immediately and is never a skipped batch."""
    observed = search()
    discoveries: list[str] = []
    native = observed._require_runtime()
    original = native.tree.descendants.register_descendant
    try:

        def fail(node: Any) -> None:
            discoveries.append(str(node.id))
            message = "record sync failed"
            raise OSError(message)

        with (
            pytest.raises(OSError, match="record sync failed"),
            observed.observe_node_creation(fail),
        ):
            observed.grow(2)
        assert len(discoveries) == 1
        assert observed.current_tree_size() == 2
        assert native.tree.descendants.register_descendant == original
    finally:
        observed.discard_uncommitted_runtime()


def test_every_strict_legal_record_survives_abandoned_growth(tmp_path: Any) -> None:
    """Independent witnesses include continuation prefixes even after graph rollback."""
    from dataclasses import replace

    from chipiron.environments.morpion.bootstrap.record_archive import (
        RecordArchive,
        RecordOrigin,
        read_record_witness,
    )

    observed = search(5)
    initial = payload(observed)
    archive = RecordArchive(tmp_path, run_id="fixture")
    origin = RecordOrigin(
        "incarnation", 1, "root", "a" * 64, "b" * 64, "c" * 64, "d" * 64
    )
    discoveries: list[int] = []
    try:

        def preserve(node: Any) -> None:
            record = archive.observe(
                node.state.to_atomheart_state(),
                origin=replace(origin, node_id=str(node.id)),
            )
            if record is not None:
                discoveries.append(record.moves_since_start)
                # Durability acknowledgement precedes the next native discovery.
                assert read_record_witness(record.path, run_id="fixture") == record

        with observed.observe_node_creation(preserve):
            observed.grow(2)
        assert payload(observed) == initial
        assert discoveries == list(range(1, max(discoveries) + 1))
        restarted = RecordArchive(tmp_path, run_id="fixture")
        assert restarted.best_moves == max(discoveries)
        for path in restarted.directory.glob("*.json"):
            assert (
                read_record_witness(path, run_id="fixture").graph_membership
                == "unverified"
            )
    finally:
        observed.discard_uncommitted_runtime()
