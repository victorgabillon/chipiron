"""Construct Morpion evidence on the complete authenticated graph before filtering."""

from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from anemone.training_export import TrainingNodeSnapshot

from anemone.training_export import TrainingTreeSnapshot

from chipiron.environments.morpion.learning.tree_to_dataset import (
    MorpionSupervisedRow,
    TrainingTreeSource,
    decode_morpion_state_ref_payload,
)
from chipiron.environments.morpion.learning.value_supervision import (
    SUPERVISION_KEY,
    state_reference_digest,
    supervision_metadata,
)

from .reachable_evidence import reachable_training_evidence
from .sharded_training_v2 import ScientificGeneration


def build_supervision_evidence(
    source: TrainingTreeSource,
    contract: Callable[[str], Mapping[str, Any]],
    *,
    authenticated_references: bool = False,
    _captured_references: Mapping[str, tuple[int, str | None]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Keep compact graph scalars, never all decoded states or reference payloads.

    The indexed reader already authenticates compact canonical anchors. Other
    callers use the ordinary codec one state at a time. Search depth is never
    substituted for the absolute played-move count. The internal captured-reference
    seam accepts those same facts from one authenticated population pass and
    requires scalar-only nodes with an identical inventory. A native population
    may defer anchor digests (None); its consumer must bind actual selected
    references before emitting rows. Population summaries never use these digests.
    """
    nodes: list[TrainingNodeSnapshot] = []
    contracts = {}
    moves = {}
    references = {}
    for node in source.nodes:
        payload = node.state_ref_payload
        if _captured_references is not None:
            if payload is not None:
                raise ValueError("Captured references require scalar-only nodes.")  # noqa: TRY003
            moves[node.node_id], references[node.node_id] = _captured_references[
                node.node_id
            ]
        elif authenticated_references:
            if (
                not isinstance(payload, (tuple, list))
                or len(payload) != 2
                or not isinstance(payload[1], (tuple, list))
            ):
                raise ValueError("Expected an authenticated compact Morpion anchor.")  # noqa: TRY003
            moves[node.node_id] = len(payload[1])
        else:
            moves[node.node_id] = decode_morpion_state_ref_payload(payload).moves
        if _captured_references is None:
            references[node.node_id] = state_reference_digest(payload)
        nodes.append(replace(node, state_ref_payload=None, metadata={}))
        raw = contract(node.node_id)
        contracts[node.node_id] = {
            "values": raw["values"],
            "all_branches_generated": raw["all_branches_generated"],
        }
    if _captured_references is not None and _captured_references.keys() != moves.keys():
        raise ValueError("Captured reference inventory differs from population.")  # noqa: TRY003
    evidence = reachable_training_evidence(
        ScientificGeneration(
            TrainingTreeSnapshot(source.root_node_id, tuple(nodes)), contracts, {}
        ),
        played_moves=moves,
    )
    terminals = {
        key: None if value is None else value.score
        for key, value in evidence.terminals.items()
    }
    return {
        node.node_id: {
            "node_id": node.node_id,
            "state_reference_sha256": references[node.node_id],
            "played_moves": moves[node.node_id],
            "certified_lower": evidence.lower_bounds[node.node_id].score,
            "bound_source": evidence.lower_bounds[node.node_id].source_id,
            "effective_certainty": contracts[node.node_id]["values"]["effective"][
                "certainty"
            ],
            "effective": node.effective_value_scalar,
            "exact": node.effective_value_scalar if node.is_exact else None,
            "terminal": node.is_terminal,
            "direct": node.direct_value_scalar,
            "backup": node.tree_value_scalar,
            "effective_source": node.effective_value_source,
            "reachable_terminal": terminals[node.node_id],
        }
        for node in nodes
    }


def supervised_row(
    row: MorpionSupervisedRow, evidence: Mapping[str, Mapping[str, Any]], policy: str
) -> MorpionSupervisedRow:
    """Attach untouched evidence after existing row/family processing."""
    item = evidence[row.node_id]
    if item["state_reference_sha256"] != state_reference_digest(row.state_ref_payload):
        raise ValueError("Supervision canonical-state association changed.")  # noqa: TRY003
    return replace(
        row,
        metadata={
            **row.metadata,
            **supervision_metadata(policy),
            f"{SUPERVISION_KEY}_evidence": dict(item),
        },
    )


def supervision_evidence_summary(
    evidence: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate the complete graph, separately from the sampled training cohort."""
    import statistics

    rows = list(evidence.values())

    def summary(
        key: str, *, terminal_only: bool = False
    ) -> dict[str, float | int | None]:
        values = sorted(
            float(row[key])
            for row in rows
            if row[key] is not None and (not terminal_only or row["terminal"])
        )
        return {
            "count": len(values),
            "mean": statistics.fmean(values) if values else None,
            "sd": statistics.pstdev(values) if values else None,
            "min": min(values, default=None),
            "max": max(values, default=None),
            "median": statistics.median(values) if values else None,
            "p90": values[int(0.9 * (len(values) - 1))] if values else None,
        }

    return {
        "population": "complete_authenticated_graph_before_dataset_filters",
        "terminal_quality": summary("effective", terminal_only=True),
        "count": len(rows),
        "exact": sum(row["exact"] is not None for row in rows),
        "terminal": sum(row["terminal"] for row in rows),
        "estimated": sum(row["exact"] is None for row in rows),
        "effective_below_bound": sum(
            row["effective"] < row["certified_lower"] for row in rows
        ),
        "effective_at_bound": sum(
            row["effective"] == row["certified_lower"] for row in rows
        ),
        "effective_above_bound": sum(
            row["effective"] > row["certified_lower"] for row in rows
        ),
        "effective_direct": sum(
            row["effective_source"] == "direct_self" for row in rows
        ),
        "effective_child": sum(row["effective_source"] == "tree_child" for row in rows),
        "values": {
            key: summary(key)
            for key in (
                "direct",
                "backup",
                "effective",
                "certified_lower",
                "reachable_terminal",
            )
        },
    }
