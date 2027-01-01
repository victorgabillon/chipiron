"""Python deferred references retain complete codec and Dataset contracts."""

import copy
import hashlib
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec

from chipiron.environments.morpion.bootstrap import compact_dataset, live_inputs
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.prediction_lineage import PredictionOrigin
from chipiron.environments.morpion.bootstrap.runtime import observations
from chipiron.environments.morpion.bootstrap.runtime.checkpoint_codec import (
    ChipironMorpionStateCheckpointCodec,
)
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
)
from chipiron.environments.morpion.types import MorpionDynamics, MorpionState
from tests.environments.test_morpion_representative_sampling import graph, policy

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


class PopulationRunner:
    """Real exporter and codec over controlled legal states, without search."""

    training_node_snapshot = AnemoneMorpionSearchRunner.training_node_snapshot

    def __init__(self, nodes: list[Any]) -> None:
        """Supply only the runner inventory and audited-context fixture interface."""
        self.items = nodes
        self._state_codec = ChipironMorpionStateCheckpointCodec(
            inner=MorpionStateCheckpointCodec(), dynamics=MorpionDynamics()
        )
        self.runtime = SimpleNamespace(
            tree=SimpleNamespace(root_node=nodes[0]), evaluator_version=0
        )
        digest = hashlib.sha256(b"controlled-population-fixture").hexdigest()
        origin = PredictionOrigin("genesis", digest, digest, digest, digest, digest)
        self.tracker = SimpleNamespace(
            valid=True,
            revision=0,
            generation=1,
            current={
                n.id: origin
                for n in nodes
                if n.tree_evaluation.direct_value.certainty.name == "ESTIMATE"
            },
            creation={n.id: 1 for n in nodes},
        )

    def scientific_runtime(self) -> Any:
        """Return the one captured runtime identity."""
        return self.runtime

    def prediction_origins(self) -> Any:
        """Fixture origins: production audits remain with their existing owner."""
        return self.tracker

    def current_tree_size(self) -> int:
        """Return the actual inventory size."""
        return len(self.items)

    def iter_scientific_nodes(self) -> Iterator[Any]:
        """Preserve declared export order."""
        return iter(self.items)


def population() -> list[Any]:
    """Use existing depth-32 geometry, duplicates and controlled value evidence."""
    return [
        replace(node, state=MorpionState.from_atomheart_state(node.state))
        for node in graph(2)
    ]


def extract(
    runner: PopulationRunner,
    path: Path,
    *,
    deferred: bool,
    supervision: str | None = "D",
    **filters: Any,
) -> bytes:
    """Exercise the real input writer and exact source/provenance association."""
    args = MorpionBootstrapArgs(
        path.parent,
        dataset_confidence_policy="selected_value_v2",
        dataset_target_source="effective",
        use_backed_up_value=None,
        value_supervision_policy=supervision,
        max_rows=12,
        dataset_sampling_policy=policy(),
        **filters,
    )
    source = observations.PythonObservations(runner)
    # The legacy adapter deliberately hides only the deferred capability.
    supplied = (
        source
        if deferred
        else SimpleNamespace(
            root_node_id=source.root_node_id,
            metadata=source.metadata,
            nodes=source,
            contract=source.contract,
            selected=source.selected,
            validate=source.validate,
        )
    )
    digest = hashlib.sha256(b"controlled-population-fixture").hexdigest()
    context = dict(
        contract="live_scientific_v1",
        incarnation="population-parity-fixture",
        generation=runner.tracker.generation,
        cycle=0,
        incumbent_epoch=0,
        producer={"config_sha256": digest, "evaluator": digest},
        bootstrap_config_hash=digest,
        model={"sha256": digest},
    )
    live_inputs.prepare_native_dataset_input(
        MorpionBootstrapPaths.from_work_dir(path.parent),
        args,
        runner,
        context,
        path,
        population=supplied,
    )
    return path.read_bytes()


@pytest.mark.fast
@pytest.mark.parametrize("supervision", [None, "A", "D"])
@pytest.mark.parametrize(
    "filters", [{}, {"min_depth": 8}, {"require_exact_or_terminal": True}]
)
def test_python_deferred_complete_bytes_and_anchor_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    supervision: str | None,
    filters: dict[str, Any],
) -> None:
    """Header, ordered rows, contracts, provenance and sampled bytes stay exact."""
    runner = PopulationRunner(population())
    calls: list[int] = []
    dump = MorpionStateCheckpointCodec.dump_state_ref

    def counted(codec: MorpionStateCheckpointCodec, state: Any) -> object:
        calls.append(state.moves)
        return dump(codec, state)

    monkeypatch.setattr(MorpionStateCheckpointCodec, "dump_state_ref", counted)
    baseline = extract(
        runner,
        tmp_path / "old.jsonl",
        deferred=False,
        supervision=supervision,
        **filters,
    )
    selected = len(baseline.splitlines()) - 1
    assert len(calls) == len(runner.items) + selected
    calls.clear()
    candidate = extract(
        runner,
        tmp_path / "new.jsonl",
        deferred=True,
        supervision=supervision,
        **filters,
    )
    assert candidate == baseline
    assert len(calls) == selected
    # Reuse is deliberately not a cross-generation cache.
    runner.tracker.generation += 1
    runner.tracker.revision += 1
    assert extract(
        runner,
        tmp_path / "next-old.jsonl",
        deferred=False,
        supervision=supervision,
        **filters,
    ) == extract(
        runner,
        tmp_path / "next-new.jsonl",
        deferred=True,
        supervision=supervision,
        **filters,
    )


@pytest.mark.fast
@pytest.mark.parametrize("damage", ["moves", "usage", "segments", "points", "history"])
def test_python_excluded_illegal_history_preserves_codec_failure(
    tmp_path: Path, damage: str
) -> None:
    """Even excluded states must fail the exact historical replay validation."""
    nodes = population()
    node = nodes[-1]
    state = node.state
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
    nodes[-1] = replace(node, state=state)
    failures = []
    for deferred in (False, True):
        path = tmp_path / f"bad-{deferred}.jsonl"
        with pytest.raises(ValueError) as error:
            extract(PopulationRunner(nodes), path, deferred=deferred, min_depth=1000)
        failures.append((type(error.value), str(error.value)))
        assert not path.exists()
    assert failures[0] == failures[1]


@pytest.mark.fast
@pytest.mark.parametrize(
    "damage", ["state", "values", "topology", "metadata", "source"]
)
def test_python_selected_substitution_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Mutation after population capture cannot escape through a selected row."""
    runner = PopulationRunner(population())
    original = observations.PythonObservations.selected

    def substitute(source: Any, ids: tuple[str, ...]) -> Any:
        node = source._by_id[ids[0]]
        if damage == "state":
            node.state = source._by_id["0"].state
        elif damage == "values":
            node.tree_evaluation = copy.deepcopy(source._by_id["0"].tree_evaluation)
            node.tree_evaluation.direct_value = None
        elif damage == "topology":
            node.parent_ids = () if node.parent_ids else ("0",)
        elif damage == "metadata":
            node.metadata = {"substitution": True}
        else:
            runner.tracker.revision += 1
        yield from original(source, ids)

    monkeypatch.setattr(observations.PythonObservations, "selected", substitute)
    with pytest.raises(ValueError):
        extract(runner, tmp_path / "refused.jsonl", deferred=True)
    assert not (tmp_path / "refused.jsonl").exists()


@pytest.mark.fast
def test_python_current_facts_and_source_guard() -> None:
    """Facts cannot be requested for another row or after the captured epoch."""
    runner = PopulationRunner(population())
    source = observations.PythonObservations(runner)
    assert isinstance(source, compact_dataset.DeferredPopulation)
    iterator = source.population_nodes()
    first = next(iterator)
    assert first.state_ref_payload is None
    assert source.reference_facts(first.node_id).anchor_sha256 is None
    with pytest.raises(ValueError, match="current observed row"):
        source.reference_facts("not-current")
    runner.tracker.revision += 1
    with pytest.raises(ValueError, match="source changed"):
        next(iterator)


@pytest.mark.fast
@pytest.mark.parametrize("damage", ["topology", "certified_bound"])
def test_python_excluded_scientific_failure_parity(tmp_path: Path, damage: str) -> None:
    """Deferred references cannot hide invalid topology or impossible certificates."""
    from anemone.node_evaluation.common import canonical_value

    nodes = population()
    if damage == "topology":
        nodes[-1].child_ids = ("missing",)
    else:
        nodes[-1].tree_evaluation.tree_value = canonical_value.make_forced_value(
            score=10000
        )
    failures = []
    for deferred in (False, True):
        with pytest.raises(ValueError) as error:
            extract(
                PopulationRunner(nodes),
                tmp_path / f"invalid-{deferred}.jsonl",
                deferred=deferred,
                min_depth=1000,
            )
        failures.append((type(error.value), str(error.value)))
    assert failures[0] == failures[1]


@pytest.mark.fast
def test_python_5d_complete_bytes(tmp_path: Path) -> None:
    """The Python adapter also retains exact output in the disjoint variant."""
    from anemone.node_evaluation.common import canonical_value
    from atomheart.games.morpion.dynamics import MorpionDynamics as AtomDynamics
    from atomheart.games.morpion.state import Variant, initial_state

    from tests.environments.morpion_scientific_reader_helpers import (
        ScientificFixtureNode,
    )
    from tests.environments.test_morpion_sharded_training_v2 import Evaluation

    dynamics = AtomDynamics()
    state = initial_state(Variant.DISJOINT_5D)
    nodes = []
    for index in range(3):
        value = canonical_value.make_estimate_value(score=40)
        nodes.append(
            ScientificFixtureNode(
                str(index),
                index,
                MorpionState.from_atomheart_state(state),
                Evaluation(value, value),
                (str(index - 1),) if index else (),
                (str(index + 1),) if index < 2 else (),
                3,
            )
        )
        state = dynamics.step(state, dynamics.all_legal_actions(state)[0]).next_state
    runner = PopulationRunner(nodes)
    assert extract(runner, tmp_path / "5d-old.jsonl", deferred=False) == extract(
        runner, tmp_path / "5d-new.jsonl", deferred=True
    )
