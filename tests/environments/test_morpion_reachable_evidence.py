"""Installed Anemone reductions, real reader handoff and independent T/L facts."""

import copy
import importlib.metadata
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from anemone.evidence import (
    ReachableObservation,
    StatisticalInput,
    StatisticalSource,
    recursive_estimates,
)
from anemone.training_export import TrainingNodeSnapshot, TrainingTreeSnapshot

from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
    load_closed_scientific_snapshot,
)
from chipiron.environments.morpion.bootstrap.reachable_evidence import (
    reachable_training_evidence,
)
from chipiron.environments.morpion.bootstrap.sharded_training_v2 import (
    ScientificGeneration,
)
from tests.environments.test_morpion_closed_scientific_snapshot import closed

if TYPE_CHECKING:
    from pathlib import Path


def _generation() -> ScientificGeneration:
    """Diamond, terminal ties, an exact nonterminal and an unobserved frontier."""
    specs = [
        ("root", 0, (), ("a", "b"), "ESTIMATE", 999.0),
        ("a", 1, ("root",), ("t1", "t2"), "ESTIMATE", 0.0),
        ("b", 1, ("root",), ("t1", "forced"), "ESTIMATE", -20.0),
        ("t1", 2, ("a", "b"), (), "TERMINAL", 2.0),
        ("t2", 2, ("a",), (), "TERMINAL", 2.0),
        ("forced", 2, ("b",), (), "FORCED", 8.0),
        ("frontier", 5, (), (), "ESTIMATE", 1000.0),
    ]
    nodes = []
    contracts = {}
    for key, depth, parents, children, certainty, score in specs:
        nodes.append(
            TrainingNodeSnapshot(
                node_id=key,
                parent_ids=parents,
                child_ids=children,
                depth=depth,
                state_ref_payload=None,
                direct_value_scalar=score,
                tree_value_scalar=None,
                effective_value_scalar=score,
                effective_value_source="direct_self",
                target_value_scalar=score,
                is_terminal=certainty == "TERMINAL",
                is_exact=certainty != "ESTIMATE",
            )
        )
        value = {"certainty": certainty, "score": score}
        contracts[key] = {
            "values": {"effective": value, "direct": value},
            "all_branches_generated": certainty == "TERMINAL",
        }
    return ScientificGeneration(
        TrainingTreeSnapshot("root", tuple(nodes)), contracts, {}
    )


def test_installed_reducer_terminal_and_exact_nonterminal_are_distinct() -> None:
    """Exact nonterminals bound L but never invent terminal witnesses for T."""
    assert importlib.metadata.version("algorhino-anemone") == "0.9.0"
    generation = _generation()
    before = copy.deepcopy(generation)
    result = reachable_training_evidence(
        generation, played_moves={n.node_id: n.depth for n in generation.snapshot.nodes}
    )
    assert result.terminals["root"] == ReachableObservation(2, "t1")
    assert result.lower_bounds["root"] == ReachableObservation(8, "forced")
    assert result.terminals["forced"] is None
    assert result.terminals["frontier"] is None
    assert result.lower_bounds["frontier"] == ReachableObservation(6, "frontier")
    assert result.lower_bounds["a"].score == 2
    assert generation == before


def test_public_recursive_estimates_available_without_changing_training_evidence() -> (
    None
):
    """The released L/U API is available, independent of the existing D inputs."""
    assert importlib.metadata.version("algorhino-anemone") == "0.9.0"
    facts = {
        "seed": StatisticalInput(direct=3),
        "exact": StatisticalInput(exact=5, terminal=True),
        "root": StatisticalInput(direct=10, fully_expanded=False),
    }
    before = dict(facts)
    estimates = recursive_estimates(
        ("seed", "exact", "root"),
        node_id=lambda key: key,
        child_ids=lambda key: ("seed", "exact") if key == "root" else (),
        local_input=facts.__getitem__,
    )
    assert estimates["root"].pessimistic == 4
    assert estimates["root"].optimistic == 10
    assert estimates["root"].source == StatisticalSource.RECURSIVE
    assert estimates["exact"].source == StatisticalSource.EXACT_INPUT
    assert facts == before


def test_existing_closed_reader_supplies_on_demand_evidence(tmp_path: Path) -> None:
    """Read an actual small current export; keep all targets and provenance intact."""
    path = closed(tmp_path / "snapshot")
    generation = load_closed_scientific_snapshot(path)
    before = copy.deepcopy(generation)
    assert generation.provenance["producer"]["packages"]["algorhino-anemone"] == "0.9.0"
    result = reachable_training_evidence(
        generation, played_moves={n.node_id: n.depth for n in generation.snapshot.nodes}
    )
    assert all(value is None for value in result.terminals.values())
    assert result.lower_bounds["0"] == ReachableObservation(4, "3")
    assert result.lower_bounds["3"] == ReachableObservation(4, "3")
    assert generation == before


@pytest.mark.parametrize(
    "corruption", ["duplicate", "missing", "boolean-moves", "edge", "terminal", "exact"]
)
def test_inconsistent_graph_facts_fail_closed(corruption: str) -> None:
    """Reject incomplete inputs and contradictory scientific certificates."""
    generation = _generation()
    nodes = list(generation.snapshot.nodes)
    moves = {n.node_id: n.depth for n in nodes}
    if corruption == "duplicate":
        nodes.append(nodes[0])
    elif corruption == "missing":
        del moves["frontier"]
    elif corruption == "boolean-moves":
        moves["root"] = True
    elif corruption == "edge":
        nodes[0] = replace(nodes[0], child_ids=("absent",))
    elif corruption == "terminal":
        generation.value_contracts["t1"]["values"]["effective"]["score"] = 1.0
        nodes[3] = replace(nodes[3], effective_value_scalar=1.0)
    else:
        generation.value_contracts["root"]["values"]["effective"] = {
            "certainty": "FORCED",
            "score": 4.0,
        }
        nodes[0] = replace(nodes[0], is_exact=True, effective_value_scalar=4.0)
    generation = replace(
        generation, snapshot=replace(generation.snapshot, nodes=tuple(nodes))
    )
    with pytest.raises(ValueError):
        reachable_training_evidence(generation, played_moves=moves)
