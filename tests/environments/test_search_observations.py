"""Both graph owners supply fenced Dataset and topology-free inference rows."""

import json
import struct
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from anemone.node_evaluation.common.value_candidate import ValueCandidate
from anemone.node_evaluation.common.value_snapshot import NodeTargetSource
from anemone.training_export.builders import build_training_node_snapshot
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
from atomheart.games.morpion.dynamics import MorpionDynamics
from atomheart.games.morpion.state import Variant, initial_state
from valanga.evaluations import Certainty, Value

from chipiron.environments.morpion.bootstrap.runtime.observations import (
    NativeObservations,
    PythonObservations,
    state_from_geometry,
)
from chipiron.environments.morpion.bootstrap.sharded_training_v2 import (
    _value_contract,
    value_score,
)
from chipiron.environments.morpion.types import MorpionState

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from anemone.training_export import TrainingNodeSnapshot

_CODEC = MorpionStateCheckpointCodec()


class _Node:
    """Small existing-export-compatible node, with observable topology access."""

    def __init__(self, key: int, depth: int) -> None:
        """Create a controlled value-bearing node with an ordinary game state."""
        self.id, self.tree_depth = key, depth
        self.state = MorpionState.from_atomheart_state(initial_state())
        direct, tree = Value(8, Certainty.ESTIMATE), Value(4, Certainty.ESTIMATE)
        self.tree_evaluation = SimpleNamespace(
            direct_value=direct,
            tree_value=tree,
            all_branches_generated=False,
            get_effective_value_candidate=lambda: ValueCandidate.tree(tree),
        )
        self.forbid_edges = False

    @property
    def parent_ids(self) -> tuple[str, ...]:
        """Expose the ordinary parent representation only to full export."""
        assert not self.forbid_edges
        return () if self.id == 0 else ("0",)

    @property
    def child_ids(self) -> tuple[str, ...]:
        """Preserve parallel child multiplicity in the existing export contract."""
        assert not self.forbid_edges
        return ("2", "2", "10") if self.id == 0 else ()

    def is_over(self) -> bool:
        """Return no terminal states for this fixture."""
        return False


class _Runner:
    """Keep the ordinary runner projection and application-owned origin fence."""

    def __init__(self) -> None:
        """Create a tiny depth-ordered population and its current source fence."""
        self.items = (_Node(0, 0), _Node(2, 1), _Node(10, 1))
        self.runtime = SimpleNamespace(
            tree=SimpleNamespace(root_node=self.items[0]), evaluator_version=0
        )
        self.tracker = SimpleNamespace(valid=True, revision=0, generation=0)
        self.inventory_reads = self.snapshot_reads = 0

    def scientific_runtime(self) -> Any:
        """Return the one graph owner."""
        return self.runtime

    def prediction_origins(self) -> Any:
        """Return the captured audited application fence."""
        return self.tracker

    def current_tree_size(self) -> int:
        """Report the actual inventory size."""
        return len(self.items)

    def iter_scientific_nodes(self) -> Iterator[_Node]:
        """Count inventory traversals while retaining original export order."""
        self.inventory_reads += 1
        return iter(self.items)

    def training_node_snapshot(self, node: _Node) -> TrainingNodeSnapshot:
        """Use exactly the existing runner's exporter and value extractors."""
        self.snapshot_reads += 1
        return build_training_node_snapshot(
            node,
            state_ref_dumper=lambda state: _CODEC.dump_state_ref(
                state.to_atomheart_state()
            ),
            direct_value_extractor=value_score,
            tree_value_extractor=value_score,
            effective_value_extractor=value_score,
            target_value_extractor=value_score,
            target_source=NodeTargetSource.TREE_VALUE,
        )


@pytest.mark.fast
def test_python_projection_matches_existing_export_and_reuses_inventory() -> None:
    """Full DTOs, contracts and caller order remain the existing Python behavior."""
    runner = _Runner()
    expected = tuple(runner.training_node_snapshot(node) for node in runner.items)
    source = PythonObservations(runner)
    assert source.ids == ("0", "2", "10")
    assert source.root_node_id == "0" and source.nodes is source
    assert source.observe(limit=3) == expected
    assert tuple(source.selected(("10", "2"))) == (expected[2], expected[1])
    snapshot_reads = runner.snapshot_reads
    assert source.contract("2") == _value_contract(
        runner.items[1], expected[1], NodeTargetSource.TREE_VALUE
    )
    assert runner.snapshot_reads == snapshot_reads
    assert runner.inventory_reads == 1
    with pytest.raises(ValueError, match="exceeds"):
        source.observe(limit=2)


@pytest.mark.fast
@pytest.mark.parametrize(
    "mutation", ["write", "generation", "invalid", "model", "restore", "grow"]
)
def test_python_projection_rejects_changed_source(mutation: str) -> None:
    """Even equal direct writes and model-only replacement fence captured rows."""
    runner = _Runner()
    source = PythonObservations(runner)
    source.contract("0")
    if mutation == "write":
        runner.tracker.revision += 1
    elif mutation == "generation":
        runner.tracker.generation += 1
    elif mutation == "invalid":
        runner.tracker.valid = False
    elif mutation == "model":
        runner.runtime.evaluator_version += 1
    elif mutation == "restore":
        runner.runtime = SimpleNamespace(**vars(runner.runtime))
    else:
        runner.items += (_Node(11, 2),)
    with pytest.raises(ValueError, match="source changed"):
        source.contract("0")
    with pytest.raises(ValueError, match="source changed"):
        tuple(source.reevaluation(source.ids))


@pytest.mark.fast
def test_python_reevaluation_avoids_topology_and_full_export() -> None:
    """The existing inference reader needs only lexical IDs, states and terminality."""
    runner = _Runner()
    source = PythonObservations(runner)
    for node in runner.items:
        node.forbid_edges = True
    rows = tuple(source.reevaluation(tuple(sorted(source.ids))))
    assert tuple(row.node_id for row in rows) == ("0", "10", "2")
    assert runner.snapshot_reads == 0
    for row in rows:
        assert row.parent_ids == row.child_ids == ()
        assert row.state_ref_payload == _CODEC.dump_state_ref(initial_state())
        assert row.direct_value_scalar is row.backed_up_value_scalar is None
        assert row.effective_value_source == "live_reevaluation_input"


class _Native:
    """Transport fake that refuses any adjacency or complete-graph export request."""

    def __init__(self) -> None:
        """Capture one engine epoch and a record of bounded metadata requests."""
        self.revision = 1
        self.requests: list[list[int]] = []

    def source(self) -> str:
        """Return the immutable engine-issued source identity."""
        return json.dumps({
            "epoch": 7,
            "revision": self.revision,
            "root": 0,
            "nodes": 11,
        })

    def observation_page(
        self, epoch: int, revision: int, start: int, limit: int, *, include_edges: bool
    ) -> str:
        """Permit only bounded scalar inventory reads."""
        assert (epoch, revision) == (7, self.revision)
        assert not include_edges and limit <= 2
        rows = [{"id": key, "depth": int(key != 0)} for key in (0, 2, 10)]
        return json.dumps({"nodes": rows[start : start + limit]})

    def direct_page(self, epoch: int, revision: int, start: int, limit: int) -> bytes:
        """Creation IDs are contiguous; only depth is needed for export ordering."""
        assert (epoch, revision) == (7, self.revision) and limit <= 4096
        return b"".join(
            struct.pack("<IIdBBQ", key, int(key != 0), 0.0, 0, 0, 0)
            for key in range(start, min(start + limit, 11))
        )

    def observation_nodes(
        self,
        epoch: int,
        revision: int,
        ids: list[int],
        include_state: bool,
        physical_frame: bool,
        *,
        include_edges: bool,
    ) -> str:
        """Require physical-frame state rows and no topology, in requested order."""
        assert (epoch, revision) == (7, self.revision)
        assert include_state and physical_frame and not include_edges
        assert len(ids) <= 2
        self.requests.append(ids)
        board = initial_state()
        return json.dumps({
            "nodes": [
                {
                    "id": key,
                    "depth": int(key != 0),
                    "terminal": False,
                    "physical_state": {
                        "variant": board.variant.value,
                        "points": list(board.points),
                        "lines": [],
                    },
                }
                for key in ids
            ]
        })


@pytest.mark.fast
def test_native_reevaluation_is_bounded_topology_free_and_source_fenced() -> None:
    """No Rust extension or second graph is needed to verify the transport contract."""
    search = _Native()
    source = NativeObservations(search, window=2)
    rows = tuple(source.reevaluation(tuple(sorted(source.ids))))
    expected = sorted(range(11), key=str)
    assert tuple(row.node_id for row in rows) == tuple(map(str, expected))
    assert search.requests == [expected[start : start + 2] for start in range(0, 11, 2)]
    for row in rows:
        assert row.parent_ids == row.child_ids == ()
        assert row.state_ref_payload == _CODEC.dump_state_ref(initial_state())
    search.revision += 1
    with pytest.raises(ValueError, match="source changed"):
        tuple(source.reevaluation(source.ids))


@pytest.mark.fast
@pytest.mark.parametrize("variant", [Variant.TOUCHING_5T, Variant.DISJOINT_5D])
def test_geometry_reconstruction_preserves_complete_atomheart_state(
    variant: Variant,
) -> None:
    """A played line reconstructs all usage fields in either physical-frame variant."""
    dynamics, board = MorpionDynamics(), initial_state(variant)
    board = dynamics.next_state(board, next(iter(dynamics.legal_actions(board))))
    restored = state_from_geometry(
        variant.value, list(board.points), list(board.played_moves)
    )
    assert restored == board
    assert _CODEC.dump_state_ref(restored) == _CODEC.dump_state_ref(board)


@pytest.mark.fast
def test_dataset_and_reevaluation_share_one_python_population(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two consumers reuse one captured index and the same value contract."""
    from chipiron.environments.morpion.bootstrap import live_inputs

    runner = _Runner()
    runner.tracker.current = {}
    runner.tracker.creation = {}
    population = PythonObservations(runner)
    mixed, prepared = object(), object()
    monkeypatch.setattr(live_inputs, "live_dataset_source", lambda *a, **k: mixed)

    def consume(
        _paths: Any,
        _args: Any,
        source: Any,
        provenance: Any,
        _target: Any,
        **callbacks: Any,
    ) -> Any:
        """Exercise the existing consumer's scalar contract and selected-row hooks."""
        assert source is population and provenance is mixed
        assert callbacks["load_contract"].__self__ is population
        assert callbacks["load_selected"].__self__ is population
        assert callbacks["validate_source"].__self__ is population
        for row in callbacks["load_selected"](("10", "2")):
            assert (
                callbacks["load_contract"](row.node_id)["target_source"] == "tree_value"
            )
        callbacks["validate_source"]()
        return prepared

    monkeypatch.setattr(live_inputs, "prepare_dataset_input", consume)
    unused: Any = None
    result = live_inputs.prepare_native_dataset_input(
        unused, unused, runner, {}, tmp_path / "rows.jsonl", population=population
    )
    assert result is prepared
    assert runner.snapshot_reads == 2
    for node in runner.items:
        node.forbid_edges = True
    rows = tuple(population.reevaluation(tuple(sorted(population.ids))))
    assert tuple(row.node_id for row in rows) == ("0", "10", "2")
    assert runner.snapshot_reads == 2 and runner.inventory_reads == 1


@pytest.mark.fast
@pytest.mark.parametrize("mutate", [False, True])
def test_dataset_selects_native_observations_and_revalidates_after_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mutate: bool
) -> None:
    """Native consumers require neither Python nodes nor a second inventory export."""
    from chipiron.environments.morpion.bootstrap import live_inputs

    native = _Native()
    population = NativeObservations(native, window=2)
    captures = []

    def observations() -> NativeObservations:
        """Expose the native runner's one small capability."""
        captures.append(population)
        return population

    runner = SimpleNamespace(
        observations=observations,
        prediction_origins=lambda: SimpleNamespace(valid=True, current={}, creation={}),
    )
    mixed, prepared = object(), object()
    monkeypatch.setattr(live_inputs, "live_dataset_source", lambda *a, **k: mixed)

    def consume(
        _paths: Any,
        _args: Any,
        source: Any,
        provenance: Any,
        _target: Any,
        **callbacks: Any,
    ) -> Any:
        """Simulate a consumer completion, optionally invalidating its source."""
        assert source is population and provenance is mixed
        assert callbacks["validate_source"].__self__ is population
        if mutate:
            native.revision += 1
        return prepared

    monkeypatch.setattr(live_inputs, "prepare_dataset_input", consume)
    unused: Any = None
    if mutate:
        with pytest.raises(ValueError, match="source changed"):
            live_inputs.prepare_native_dataset_input(
                unused, unused, runner, {}, tmp_path / "rows.jsonl"
            )
    else:
        assert (
            live_inputs.prepare_native_dataset_input(
                unused, unused, runner, {}, tmp_path / "rows.jsonl"
            )
            is prepared
        )
    assert captures == [population]
