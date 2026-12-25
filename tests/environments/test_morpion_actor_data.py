"""Cheap actor-consumer contracts using explicitly synthetic reader outputs.

Native authentication/ancestry traversal remains owned and qualified by P2/PR174.
These fixtures never claim synthetic endpoints are authenticated scientific data.
"""

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from atomheart.games.morpion.dynamics import transform_action_rooted

from chipiron.environments.morpion.bootstrap import action_comparison_publication
from chipiron.environments.morpion.bootstrap.action_comparisons import (
    CONTRACT,
    ActionComparisonChunk,
    ActionComparisonError,
    ActionObservation,
    ActionOutcome,
    InitialChildEvidence,
    ParentEvidence,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    PUBLICATION_KEY,
)
from chipiron.environments.morpion.bootstrap.run_state import MorpionBootstrapRunState
from chipiron.environments.morpion.learning.actor_data import (
    ActorDataSelection,
    load_actor_dataset,
)
from chipiron.environments.morpion.learning.state_identity import is_validation_identity

if TYPE_CHECKING:
    from collections.abc import Iterator

    from chipiron.environments.morpion.bootstrap.action_comparisons import ActionTuple

ACTIONS: tuple[ActionTuple, ...] = ((0, 0, 0, 0), (1, 0, 0, 0), (2, 1, 2, 4))


def _chunk(
    event: str,
    *,
    parent_id: str = "synthetic-parent",
    generation: int = 1,
    complete: bool = True,
    tied: bool = False,
    symmetry: int = 0,
) -> ActionComparisonChunk:
    """Construct labeled unit data; no search, graph reconstruction or training."""
    parent = ParentEvidence("anchor", (0, ()), parent_id, symmetry, ACTIONS)
    outcomes = tuple(
        ActionOutcome(
            initial_action=action,
            initial_child_id=f"child-{i}",
            continuation_edges=(),
            endpoint_node_id=f"child-{i}",
            endpoint_depth=1,
            endpoint_moves=52 if i == 0 or tied else 62,
            endpoint_legal_action_count=0 if complete else 1,
            endpoint_branch_count=0 if complete else 1,
            stop_reason="terminal" if complete else "max_extra_steps",
            reported_terminal=complete,
            completed=complete,
            continuation_executed=False,
        )
        for i, action in enumerate(ACTIONS[:2])
    )
    observation = ActionObservation(
        observation_id=event,
        generation=generation,
        step=0,
        allocation_index=0,
        execution_identity=(("fixture", "synthetic"),),
        policy_identity=(
            ("allocation", "uniform_v1"),
            ("continuation", "synthetic-continuation"),
            ("continuation_snapshot", "synthetic-snapshot"),
            ("model_artifact", "synthetic-actor-generation"),
            ("inference_policy", "synthetic-policy"),
        ),
        parent_node_id="parent",
        parent_depth=0,
        parent_anchor_id=parent.anchor_id,
        candidate_actions=ACTIONS,
        selected_actions=ACTIONS[:2],
        requested_initial_count=len(ACTIONS),
        initial_budget_exhausted=False,
        initial_children=tuple(
            InitialChildEvidence(a, f"child-{i}", 0) for i, a in enumerate(ACTIONS)
        ),
        outcomes=outcomes,
    )
    return ActionComparisonChunk(
        CONTRACT,
        f"synthetic-run-{generation}",
        (("fixture", "synthetic"),),
        (parent,),
        (observation,),
    )


def _state() -> MorpionBootstrapRunState:
    return MorpionBootstrapRunState(
        generation=1,
        cycle_index=0,
        latest_tree_snapshot_path=None,
        latest_rows_path=None,
        latest_model_bundle_paths=None,
        active_evaluator_name=None,
        tree_size_at_last_save=0,
        last_save_unix_s=None,
        metadata={
            PUBLICATION_KEY: {
                "schema_version": 3,
                "head_id": "a" * 32,
                "generations": [
                    {
                        "id": "a" * 32,
                        "generation": 1,
                        "descriptor_sha256": "b" * 64,
                        "publication_version": 3,
                    }
                ],
            }
        },
    )


def _reader(
    monkeypatch: pytest.MonkeyPatch,
    chunks: tuple[ActionComparisonChunk, ...],
) -> list[tuple[Path, MorpionBootstrapRunState]]:
    calls = []

    def history(
        root: Path, state: MorpionBootstrapRunState
    ) -> Iterator[ActionComparisonChunk]:
        calls.append((root, state))
        yield from chunks

    def local_only(*_args: object) -> None:
        pytest.fail("Actor bypassed authenticated ancestry and called the local reader")

    monkeypatch.setattr(action_comparison_publication, "iter_action_history", history)
    monkeypatch.setattr(
        action_comparison_publication, "iter_committed_action_chunks", local_only
    )
    return calls


@pytest.mark.parametrize("generations", [(1,), (2,), (1, 2, 3)])
def test_complete_history_is_the_only_admission_route(
    monkeypatch: pytest.MonkeyPatch,
    generations: tuple[int, ...],
) -> None:
    """Inherited-only, local-only and mixed streams retain every legitimate repeat."""
    chunks = tuple(_chunk(f"event-{g}", generation=g) for g in generations)
    calls = _reader(monkeypatch, chunks)
    state, root = _state(), Path("synthetic-work-dir")
    dataset = load_actor_dataset(
        root, state, selection=ActorDataSelection(validation_fraction=0)
    )
    assert calls == [(root, state)]
    assert len(dataset.train) == len(chunks)
    assert {e.pair.observation.observation_id for e in dataset.train} == {
        f"event-{g}" for g in generations
    }
    assert {(e.pair.return_a, e.pair.return_b) for e in dataset.train} == {(52, 62)}
    assert {e.chunk_sha256 for e in dataset.train} == {c.sha256 for c in chunks}
    assert dataset.diagnostics()["repeated_parent_observations"] == len(chunks) - 1
    assert all(
        dict(e.pair.observation.policy_identity)["model_artifact"]
        == "synthetic-actor-generation"
        for e in dataset.train
    )


@pytest.mark.parametrize("complete", [True, False])
def test_duplicate_ids_rejected_even_with_zero_sampling_limits(
    monkeypatch: pytest.MonkeyPatch,
    complete: bool,
) -> None:
    """Distinct source/generation/returns cannot excuse an identical observation ID."""
    first = _chunk("duplicate", complete=complete)
    second = _chunk("duplicate", generation=2, complete=complete, tied=True)
    _reader(monkeypatch, (first, second))
    with pytest.raises(ActionComparisonError, match="repeated across committed chunks"):
        load_actor_dataset(
            Path("synthetic"),
            _state(),
            selection=ActorDataSelection(train_limit=0, validation_limit=0),
        )


def test_reader_failure_propagates_without_partial_corpus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Late ancestry/authentication failures never silently yield a usable prefix."""

    def failing(
        _root: Path, _state: MorpionBootstrapRunState
    ) -> Iterator[ActionComparisonChunk]:
        yield _chunk("ancestor")
        message = "synthetic authenticated ancestry failure"
        raise ActionComparisonError(message)

    monkeypatch.setattr(action_comparison_publication, "iter_action_history", failing)
    with pytest.raises(ActionComparisonError, match="ancestry failure"):
        load_actor_dataset(Path("synthetic"), _state())


def test_global_split_precedes_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeats across ancestor/local generations and D4 frames share membership."""
    chunks = tuple(
        _chunk(f"event-{i}-{g}", parent_id=f"parent-{i}", generation=g, symmetry=g % 8)
        for i in range(16)
        for g in (1, 2)
    )
    _reader(monkeypatch, chunks)
    options = ActorDataSelection(split_seed=19, sample_seed=29, validation_fraction=0.5)
    full = load_actor_dataset(Path("synthetic"), _state(), selection=options)
    full.require_training_ready()
    for partition, expected in [(full.train, False), (full.validation, True)]:
        assert all(
            is_validation_identity(
                e.pair.parent.canonical_parent_id, fraction=0.5, seed=19
            )
            == expected
            for e in partition
        )
    train_parents = {e.pair.parent.canonical_parent_id for e in full.train}
    validation_parents = {e.pair.parent.canonical_parent_id for e in full.validation}
    assert train_parents.isdisjoint(validation_parents)
    sampled = load_actor_dataset(
        Path("synthetic"),
        _state(),
        selection=replace(options, train_limit=2, validation_limit=3),
    )
    assert sampled.train == full.train[:2]
    assert sampled.validation == full.validation[:3]
    assert sampled.diagnostics()["observations"] == 32
    assert sampled.diagnostics()["distinct_canonical_parents"] == 16
    again = load_actor_dataset(Path("synthetic"), _state(), selection=options)
    assert again.identity == full.identity


@pytest.mark.parametrize("symmetry", range(8))
def test_full_legal_action_identity_and_canonical_indices(
    monkeypatch: pytest.MonkeyPatch,
    symmetry: int,
) -> None:
    """Keep every full action, including unobserved actions and missing-slot indices."""
    chunk = _chunk("event", symmetry=symmetry)
    _reader(monkeypatch, (chunk,))
    dataset = load_actor_dataset(
        Path("synthetic"), _state(), selection=ActorDataSelection(validation_fraction=0)
    )
    (example,) = dataset.train
    assert example.legal_actions == tuple(
        sorted(transform_action_rooted(a, symmetry) for a in ACTIONS)
    )
    assert len(example.legal_actions) == 3
    a, b = example.selected_indices
    assert (
        example.legal_actions[a],
        example.legal_actions[b],
    ) == example.pair.canonical_actions
    assert a != b


def test_incomplete_and_tied_events_remain_in_raw_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ties remain completed pairs; incomplete outcomes never become labels."""
    chunks = (_chunk("tie", tied=True), _chunk("incomplete", complete=False))
    _reader(monkeypatch, chunks)
    dataset = load_actor_dataset(
        Path("synthetic"), _state(), selection=ActorDataSelection(validation_fraction=0)
    )
    assert len(dataset.train) == 1
    assert dataset.train[0].pair.return_a == dataset.train[0].pair.return_b
    diagnostics = dataset.diagnostics()
    assert diagnostics["observations"] == 2
    assert diagnostics["chunks"][1]["interruptions_by_reason"] == {"max_extra_steps": 2}
    with pytest.raises(ActionComparisonError, match="validation partition is empty"):
        dataset.require_training_ready()


def test_manifest_binds_ancestor_policy_and_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsampled ancestor changes and policy changes remain part of dataset identity."""
    original = _chunk("ancestor")
    _reader(monkeypatch, (original,))
    options = ActorDataSelection(train_limit=0, validation_limit=0)
    first = load_actor_dataset(Path("synthetic"), _state(), selection=options)
    altered = replace(
        original,
        observations=(
            replace(original.observations[0], policy_identity=(("changed", "policy"),)),
        ),
    )
    _reader(monkeypatch, (altered,))
    changed = load_actor_dataset(Path("synthetic"), _state(), selection=options)
    assert changed.identity != first.identity
    state = _state()
    state.metadata[PUBLICATION_KEY]["generations"][0]["descriptor_sha256"] = "c" * 64
    assert (
        load_actor_dataset(Path("synthetic"), state, selection=options).identity
        != changed.identity
    )


def test_empty_history_is_inspectable_but_not_training_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A collector-free ancestry must not be repaired by invented data or split leakage."""
    _reader(monkeypatch, ())
    dataset = load_actor_dataset(Path("synthetic"), _state())
    assert dataset.diagnostics()["observations"] == 0
    with pytest.raises(ActionComparisonError, match="training partition is empty"):
        dataset.require_training_ready()
