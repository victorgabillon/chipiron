"""On-demand observations of authenticated Morpion snapshots, not search targets."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from anemone.evidence import ObservationOrder, ReachableObservation, reduce_reachable

if TYPE_CHECKING:
    from anemone.training_export import TrainingNodeSnapshot

    from .sharded_training_v2 import ScientificGeneration


@dataclass(frozen=True, slots=True)
class MorpionReachableEvidence:
    """Best terminal T and justified lower bound L, indexed by snapshot node ID."""

    terminals: Mapping[str, ReachableObservation | None]
    lower_bounds: Mapping[str, ReachableObservation]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def reachable_training_evidence(
    generation: ScientificGeneration, *, played_moves: Mapping[str, int]
) -> MorpionReachableEvidence:
    """Reduce both facts in one children-before-parents pass with Anemone.

    Call after the existing scientific reader authenticates the snapshot and
    its provenance. ``played_moves`` contains absolute move counts certified
    from the same state references, not relative search depths. This function
    never materializes states, mutates search values, or changes training labels.
    Only terminals witness T; exact nonterminals and physical floors can witness
    L. An exact value contradicting a descendant's bound is rejected.
    """
    nodes = {node.node_id: node for node in generation.snapshot.nodes}
    _require(len(nodes) == len(generation.snapshot.nodes), "Duplicate snapshot node")
    _require(
        nodes.keys() == played_moves.keys() == generation.value_contracts.keys(),
        "Evidence input inventories differ",
    )
    terminals: dict[str, ReachableObservation | None] = {}
    bounds: dict[str, ReachableObservation] = {}
    for node in sorted(nodes.values(), key=lambda item: (-item.depth, item.node_id)):
        key = node.node_id
        moves = played_moves[key]
        _require(
            isinstance(moves, int) and not isinstance(moves, bool) and moves >= 0,
            "Invalid absolute move count",
        )
        for parent in node.parent_ids:
            _require(
                parent in nodes and key in nodes[parent].child_ids,
                "Nonreciprocal parent edge",
            )
        for child in node.child_ids:
            _require(
                child in bounds
                and nodes[child].depth == node.depth + 1
                and played_moves[child] == moves + 1
                and key in nodes[child].parent_ids,
                "Invalid bottom-up edge",
            )
        floor = _local_bound(node, moves, generation, nodes, bounds)
        terminals[key] = reduce_reachable(
            key,
            node.effective_value_scalar if node.is_terminal else None,
            (terminals[child] for child in node.child_ids),
            order=ObservationOrder.MAX,
        )
        bound = reduce_reachable(
            key,
            floor,
            (bounds[child] for child in node.child_ids),
            order=ObservationOrder.MAX,
        )
        _require(bound is not None, "Missing physical bound")
        if bound is not None:
            bounds[key] = bound
    return MorpionReachableEvidence(
        MappingProxyType(terminals), MappingProxyType(bounds)
    )


def _local_bound(
    node: TrainingNodeSnapshot,
    moves: int,
    generation: ScientificGeneration,
    child_nodes: Mapping[str, TrainingNodeSnapshot],
    child_bounds: Mapping[str, ReachableObservation],
) -> float:
    """Keep Morpion certificate checks separate from the shared extremum reducer."""
    contracts = generation.value_contracts
    contract = contracts[node.node_id]
    effective = contract["values"]["effective"]
    _require(effective is not None, "Missing effective scientific value")
    certainty, value = effective["certainty"], float(effective["score"])
    _require(
        certainty in {"TERMINAL", "FORCED", "ESTIMATE"}
        and math.isfinite(value)
        and value == node.effective_value_scalar
        and node.is_exact == (certainty in {"TERMINAL", "FORCED"}),
        "Inconsistent effective scientific value",
    )
    if node.is_terminal:
        direct = contract["values"]["direct"]
        _require(
            not node.child_ids
            and certainty == "TERMINAL"
            and direct is not None
            and direct["certainty"] == "TERMINAL"
            and direct["score"] == moves == value,
            "Inconsistent terminal certificate",
        )
    else:
        _require(certainty != "TERMINAL", "Nonterminal terminal certificate")
    floor = float(moves + (not node.is_terminal))
    if node.is_exact:
        _require(
            value.is_integer()
            and value >= floor
            and all(child_bounds[child].score <= value for child in node.child_ids),
            "Exact certificate contradicts a physical or descendant bound",
        )
        if certainty == "FORCED" and node.effective_value_source == "tree_child":
            _require(
                bool(contract["all_branches_generated"])
                and bool(node.child_ids)
                and all(child_nodes[child].is_exact for child in node.child_ids)
                and value
                == max(
                    float(contracts[child]["values"]["effective"]["score"])
                    for child in node.child_ids
                ),
                "Unsupported exact nonterminal certificate",
            )
        floor = value
    return floor
