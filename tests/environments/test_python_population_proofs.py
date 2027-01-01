"""Runtime-owned physical proofs preserve the independent scientific exporter."""

import copy
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
from atomheart.games.morpion.state import Variant

from chipiron.environments.morpion.bootstrap.runtime import observations
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
)
from chipiron.environments.morpion.symmetry import transform_morpion_state
from tests.environments.test_morpion_checkpoint_format3 import graph
from tests.environments.test_python_population_sampling import (
    PopulationRunner,
    extract,
    population,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


class ProofRunner(PopulationRunner):
    """Use the production proof ownership with the existing scientific fixture."""

    _runtime = AnemoneMorpionSearchRunner._runtime
    _population_proofs_for = AnemoneMorpionSearchRunner._population_proofs_for

    def __init__(self, nodes: list[Any]) -> None:
        """Keep the fixture exporter and bind its actual runtime identity."""
        super().__init__(nodes)
        self._runtime = self.runtime

    def scientific_runtime(self) -> Any:
        """Expose the same replaceable authority as the production runner."""
        return self._runtime


@pytest.mark.parametrize("supervision", [None, "A", "D"])
@pytest.mark.parametrize("filters", [{}, {"min_depth": 8}, {"min_depth": 1000}])
def test_complete_bytes_across_mutable_generations(
    tmp_path: Path, supervision: str | None, filters: dict[str, Any]
) -> None:
    """Cold/warm/value/topology changes keep headers, targets, provenance and order."""
    from anemone.node_evaluation.common import canonical_value

    nodes = population()
    control, candidate = PopulationRunner(copy.deepcopy(nodes)), ProofRunner(nodes)
    for generation in range(1, 5):
        for runner in (control, candidate):
            runner.tracker.generation = runner.tracker.revision = generation
            if generation == 3:
                runner.items[
                    0
                ].tree_evaluation.direct_value = canonical_value.make_estimate_value(
                    score=39
                )
            elif generation == 4:
                parent = next(
                    node
                    for node in runner.items
                    if node.id == runner.items[-2].parent_ids[0]
                )
                parent.child_ids += (runner.items[-1].id,)
                runner.items[-1].parent_ids = (parent.id,)
                runner.items[-1].metadata = {"current": generation}
        assert extract(
            control,
            tmp_path / f"control-{generation}.jsonl",
            deferred=True,
            supervision=supervision,
            **filters,
        ) == extract(
            candidate,
            tmp_path / f"candidate-{generation}.jsonl",
            deferred=True,
            supervision=supervision,
            **filters,
        )


def test_one_guard_per_population_row_and_selected_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warm population skips only full replay; every selected anchor still validates."""
    runner = ProofRunner(population())
    calls = {"guard": 0, "validate": 0, "anchor": 0}
    guard, validate = (
        observations._python_physical_guard,
        observations._validate_python_history,
    )
    dump = MorpionStateCheckpointCodec.dump_state_ref

    def guarded(state: Any) -> Any:
        calls["guard"] += 1
        return guard(state)

    def validated(state: Any) -> None:
        calls["validate"] += 1
        validate(state)

    def encoded(codec: Any, state: Any) -> Any:
        calls["anchor"] += 1
        return dump(codec, state)

    monkeypatch.setattr(observations, "_python_physical_guard", guarded)
    monkeypatch.setattr(observations, "_validate_python_history", validated)
    monkeypatch.setattr(MorpionStateCheckpointCodec, "dump_state_ref", encoded)
    for generation in (1, 2):
        runner.tracker.generation = runner.tracker.revision = generation
        for key in calls:
            calls[key] = 0
        data = extract(runner, tmp_path / f"g{generation}.jsonl", deferred=True)
        assert calls == {
            "guard": len(runner.items),
            "validate": len(runner.items) if generation == 1 else 0,
            "anchor": len(data.splitlines()) - 1,
        }
    assert len(runner._population_proofs._entries) == len(runner.items)
    assert all(
        isinstance(guard, str) and isinstance(facts, observations.PopulationFacts)
        for guard, facts in runner._population_proofs._entries.values()
    )


@pytest.mark.parametrize("damage", ["moves", "usage", "segments", "points", "history"])
def test_warm_excluded_same_id_corruption_refused(tmp_path: Path, damage: str) -> None:
    """A warm node ID never certifies changed physical content, even when excluded."""
    runner = ProofRunner(population())
    list(observations.PythonObservations(runner).population_nodes())
    node, state = runner.items[-1], runner.items[-1].state
    if damage == "moves":
        state = replace(state, moves=state.moves + 1)
    elif damage == "usage":
        state = replace(state, dir_usage_entries=())
    elif damage == "segments":
        state = replace(state, used_unit_segments=frozenset())
    elif damage == "points":
        state = replace(state, points=state.points | {(999, 999)})
    else:
        state = replace(
            state, played_moves=(*state.played_moves[:-1], (900, 900, 904, 900))
        )
    runner.items[-1] = replace(node, state=state)
    errors = []
    for index, source in enumerate((PopulationRunner(runner.items), runner)):
        with pytest.raises(ValueError) as error:
            extract(
                source, tmp_path / f"bad-{index}.jsonl", deferred=True, min_depth=1000
            )
        errors.append((type(error.value), str(error.value)))
    assert errors[0] == errors[1]
    assert node.id not in runner._population_proofs._entries


@pytest.mark.parametrize(
    "field",
    [
        "float_points",
        "bool_points",
        "float_history",
        "bool_history",
        "float_moves",
        "bool_moves",
        "bool_usage",
        "mapping",
        "variant",
        "huge_integer",
    ],
)
def test_typed_representations_cannot_hit_a_warm_proof(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """Historical acceptance/refusal wins for unsupported representations, every time."""
    state = population()[1 if field == "bool_moves" else -1].state.to_atomheart_state()
    proofs = observations._PythonPopulationProofs()
    calls = []
    validate = observations._validate_python_history

    def counted(board: Any) -> None:
        calls.append(board)
        validate(board)

    monkeypatch.setattr(observations, "_validate_python_history", counted)
    proofs.validated_population_facts("same", state)
    if field == "float_points":
        changed = replace(
            state, points=frozenset((float(x), float(y)) for x, y in state.points)
        )
    elif field == "bool_points":
        changed = replace(
            state,
            points=frozenset(
                tuple(bool(x) if x in (0, 1) else x for x in point)
                for point in state.points
            ),
        )
    elif field == "float_history":
        changed = replace(
            state,
            played_moves=frozenset(
                tuple(float(x) for x in move) for move in state.played_moves
            ),
        )
    elif field == "bool_history":
        move = next(move for move in state.played_moves if 0 in move or 1 in move)
        altered = tuple(bool(x) if x in (0, 1) else x for x in move)
        changed = replace(state, played_moves=(state.played_moves - {move}) | {altered})
    elif field == "float_moves":
        changed = replace(state, moves=float(state.moves))
    elif field == "bool_moves":
        changed = replace(state, moves=True)
    elif field == "bool_usage":
        usage = dict(state.dir_usage)
        key = next(key for key, value in usage.items() if value == 1)
        usage[key] = True
        changed = replace(state, dir_usage=usage)
    elif field == "mapping":
        changed = replace(state, dir_usage=MappingProxyType(dict(state.dir_usage)))
    elif field == "variant":
        changed = replace(state, variant=state.variant.value)
    else:
        changed = replace(state, points=state.points | {(10**5000, 0)})
    assert observations._python_physical_guard(changed) is None

    def outcome(operation: Any) -> Any:
        try:
            return operation()
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            return type(error), str(error)

    def original() -> Any:
        validate(changed)
        return observations._reference_facts(changed)

    expected = outcome(original)
    for count in (2, 3):
        assert (
            outcome(lambda: proofs.validated_population_facts("same", changed))
            == expected
        )
        assert len(calls) == count
        assert not proofs._entries


def test_physical_replacement_pruning_and_validator_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frame changes replace proofs; removed IDs and a changed validator retire trust."""
    runner = ProofRunner(population())
    source = observations.PythonObservations(runner)
    list(source.population_nodes())
    proofs = runner._population_proofs
    before = len(proofs._entries)
    key = runner.items[-1].id
    original = proofs._entries[key]
    runner.items[-1] = replace(
        runner.items[-1], state=transform_morpion_state(runner.items[-1].state, 1)
    )
    list(observations.PythonObservations(runner).population_nodes())
    assert len(proofs._entries) == before
    assert proofs._entries[key][0] != original[0]
    assert proofs._entries[key][1].canonical_identity == original[1].canonical_identity
    runner.items.pop()
    observations.PythonObservations(runner)
    assert key not in proofs._entries and len(proofs._entries) == len(runner.items)
    validate = observations._validate_python_history
    calls = []

    def changed_validator(state: Any) -> None:
        calls.append(state.moves)
        validate(state)

    monkeypatch.setattr(observations, "_validate_python_history", changed_validator)
    list(observations.PythonObservations(runner).population_nodes())
    assert len(calls) == len(runner.items)


def test_runtime_swap_and_disposal_clear_borrowed_proofs() -> None:
    """Old observations cannot retain usable trust across runtime replacement."""
    runner = ProofRunner(population())
    old = observations.PythonObservations(runner)
    list(old.population_nodes())
    borrowed = runner._population_proofs
    runner._runtime = SimpleNamespace(tree=runner.runtime.tree, evaluator_version=0)
    assert not borrowed._entries and runner._population_proofs is None
    with pytest.raises(ValueError, match="source changed"):
        next(old.population_nodes())
    list(observations.PythonObservations(runner).population_nodes())
    assert runner._population_proofs is not borrowed
    owner = AnemoneMorpionSearchRunner()
    owner._runtime = object()
    store = owner._population_proofs_for(("0",))
    store.validated_population_facts("0", runner.items[0].state.to_atomheart_state())
    owner.discard_uncommitted_runtime()
    assert owner._population_proofs is None and not store._entries


def test_variant_and_compact_validator_changes_do_not_reuse_proofs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Variant membership and the complete compact-coordinate check remain binding."""
    proofs = observations._PythonPopulationProofs()
    root = population()[0].state.to_atomheart_state()
    first = proofs.validated_population_facts("root", root)
    second = proofs.validated_population_facts(
        "root", replace(root, variant=Variant.DISJOINT_5D)
    )
    assert first.canonical_identity != second.canonical_identity
    assert len(proofs._entries) == 1
    before = proofs._entries["root"][1]
    monkeypatch.setitem(observations._VARIANT_TO_COMPACT_CODE, Variant.DISJOINT_5D, 9)
    after = proofs.validated_population_facts(
        "root", replace(root, variant=Variant.DISJOINT_5D)
    )
    assert before == after and before is not after
    state = population()[-1].state.to_atomheart_state()
    proofs.validated_population_facts("child", state)
    message = "changed compact-coordinate contract"

    def reject_coordinate(move: Any) -> int:
        raise ValueError(message)

    monkeypatch.setattr(observations, "_encode_move_code", reject_coordinate)
    with pytest.raises(ValueError, match="changed compact-coordinate contract"):
        proofs.validated_population_facts("child", state)
    assert not proofs._entries


def observed_runner(owner: AnemoneMorpionSearchRunner) -> PopulationRunner:
    """Use real handles/restore with the existing explicit fixture provenance."""
    runner = PopulationRunner(list(owner.iter_scientific_nodes()))
    runner.runtime = owner.scientific_runtime()
    runner._state_codec = owner._state_codec
    runner.tracker.current = {
        str(key): value for key, value in runner.tracker.current.items()
    }
    runner.tracker.creation = {
        str(key): value for key, value in runner.tracker.creation.items()
    }
    runner._population_proofs_for = owner._population_proofs_for
    return runner


def test_real_checkpoint_restore_starts_cold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checkpoint serialization persists no proof; actual restore revalidates all nodes."""
    owner = graph()
    runner = observed_runner(owner)
    first = extract(runner, tmp_path / "before.jsonl", deferred=True)
    borrowed = owner._population_proofs
    checkpoint = tmp_path / "checkpoint.json.zst"
    owner.save_checkpoint(checkpoint)
    owner.load_or_create(checkpoint, None)
    assert owner._population_proofs is None and not borrowed._entries
    calls = []
    validate = observations._validate_python_history

    def counted(state: Any) -> None:
        calls.append(state.moves)
        validate(state)

    monkeypatch.setattr(observations, "_validate_python_history", counted)
    restored = observed_runner(owner)
    assert extract(restored, tmp_path / "restored.jsonl", deferred=True) == first
    assert len(calls) == restored.current_tree_size()


def test_real_eviction_still_resolves_states(tmp_path: Path) -> None:
    """Proof hits do not keep decoded states alive or bypass checkpoint handles."""
    owner = graph()
    runner = observed_runner(owner)
    control = extract(runner, tmp_path / "materialized.jsonl", deferred=True)
    owner._live_compact_state_resolver.cache_size = 0
    expected_evictions = len(runner.items) - len(
        owner._growth_eviction_recent_node_id_set
    )
    for node in runner.items:
        owner._maybe_evict_one_cold_node(node, policy="frontier_cold")
    assert expected_evictions > 0
    assert owner._state_eviction_metrics.eviction_success_count == expected_evictions
    assert not owner._live_compact_state_resolver._decoded_state_cache
    assert extract(runner, tmp_path / "evicted.jsonl", deferred=True) == control
    assert (
        owner._state_eviction_metrics.rematerialization_cache_miss >= expected_evictions
    )
    assert not owner._live_compact_state_resolver._decoded_state_cache
