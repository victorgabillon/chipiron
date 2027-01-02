"""Live-tree reevaluation patch application for Morpion runtime."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

from anemone.value_updates import NodeValueUpdate, NodeValueUpdateResult
from valanga.evaluations import Certainty

if TYPE_CHECKING:
    from collections.abc import Mapping

    from valanga.evaluations import Value

    from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
        MorpionReevaluationPatch,
        MorpionReevaluationPatchRow,
    )

__all__ = [
    "ReevaluationBlendMetrics",
    "apply_blended_reevaluation_patch",
]


@dataclass(slots=True)
class ReevaluationBlendMetrics:
    """Aggregate diagnostics for smoothed reevaluation patch updates."""

    count: int = 0
    old_sum: float = 0.0
    new_sum: float = 0.0
    blended_sum: float = 0.0

    def record(
        self,
        *,
        old_value: float,
        new_value: float,
        blended_value: float,
    ) -> None:
        """Record one actually blended node update."""
        self.count += 1
        self.old_sum += old_value
        self.new_sum += new_value
        self.blended_sum += blended_value


def _uninitialized_reevaluation_patch_runtime_error() -> RuntimeError:
    """Build the stable missing-runtime error for live patch application."""
    return RuntimeError(
        "Cannot apply Morpion reevaluation patch before the Anemone search runtime is initialized."
    )


def protect_exact_values_from_model_predictions(
    *,
    runtime: Any,
    patch: MorpionReevaluationPatch,
    nodes_by_id: Mapping[str, Any] | None = None,
) -> tuple[MorpionReevaluationPatch, tuple[str, ...]]:
    """Skip unproved model writes that would replace an existing exact value.

    A fully opened node with an estimated direct value can still receive model
    updates: its exact tree value remains effective. External authoritative
    updates and the legacy snapshot-value fallback keep their existing contract.
    """
    model_rows = tuple(
        row
        for row in patch.rows
        if row.metadata.get("source") == "active_model_reevaluation"
        and row.is_exact is False
        and row.is_terminal is not True
    )
    if not model_rows:
        return patch, ()
    if nodes_by_id is None:
        nodes_by_id = cast(
            "Mapping[str, Any]",
            runtime._nodes_by_public_id(),  # pylint: disable=protected-access
        )
    skipped: set[int] = set()
    for row in model_rows:
        node = nodes_by_id.get(row.node_id)
        if node is None:
            continue
        evaluation = node.tree_evaluation
        direct = evaluation.direct_value
        tree = evaluation.tree_value
        if protects_model_prediction(direct, tree, node.all_branches_generated):
            skipped.add(id(row))
    if not skipped:
        return patch, ()
    return (
        replace(patch, rows=tuple(row for row in patch.rows if id(row) not in skipped)),
        tuple(row.node_id for row in patch.rows if id(row) in skipped),
    )


def protects_model_prediction(
    direct: Value | None, tree: Value | None, opening_complete: bool
) -> bool:
    """Share the application proof rule with detached backend observations."""
    exact = {Certainty.FORCED, Certainty.TERMINAL}
    return (direct is not None and direct.certainty in exact) or (
        tree is not None and tree.certainty in exact and not opening_complete
    )


def apply_blended_reevaluation_patch(
    *,
    runtime: Any,
    patch: MorpionReevaluationPatch,
    blend_alpha: float,
    blend_metrics: ReevaluationBlendMetrics,
    nodes_by_id: Mapping[str, Any] | None = None,
) -> tuple[NodeValueUpdateResult, bool]:
    """Blend operands using the shared lookup, then delegate the mutation to Anemone."""
    if nodes_by_id is None:
        nodes_by_id = cast(
            "Mapping[str, Any]",
            runtime._nodes_by_public_id(),  # pylint: disable=protected-access
        )
    # Compute operands locally, then share ALL native update/backup/cache semantics
    # with replacement. Do not maintain a second value-propagation implementation.
    updates = tuple(
        NodeValueUpdate(
            node_id=row.node_id,
            direct_value=_reevaluation_patch_direct_value(
                row=row,
                live_node=nodes_by_id.get(row.node_id),
                blend_alpha=blend_alpha,
                blend_metrics=blend_metrics,
            ),
            backed_up_value=row.backed_up_value,
            is_exact=row.is_exact,
            is_terminal=row.is_terminal,
            metadata=row.metadata,
        )
        for row in patch.rows
    )
    changed = any(
        update.node_id in nodes_by_id
        and _live_node_direct_value_score(nodes_by_id[update.node_id])
        != update.direct_value
        for update in updates
    )
    result = runtime.apply_node_value_updates(
        updates, recompute_backups=True, allow_missing=True
    )
    # Diagnostic only: the native method owns the actual invalidation.
    return result, changed and callable(
        getattr(getattr(runtime, "node_selector", None), "invalidate", None)
    )


def _reevaluation_patch_direct_value(
    *,
    row: MorpionReevaluationPatchRow,
    live_node: object | None,
    blend_alpha: float,
    blend_metrics: ReevaluationBlendMetrics,
) -> float:
    """Return the direct value to write for one reevaluation patch row."""
    from chipiron.environments.morpion.bootstrap.prediction_ema import blend_value

    new_value = blend_value(None, row.direct_value, blend_alpha)
    if blend_alpha >= 1.0 or live_node is None:
        return new_value
    if _patch_row_is_authoritative(row) or _live_node_is_authoritative(live_node):
        return new_value

    old_value = _live_node_direct_value_score(live_node)
    if old_value is None:
        return new_value

    blended_value = blend_value(old_value, new_value, blend_alpha)
    blend_metrics.record(
        old_value=old_value,
        new_value=new_value,
        blended_value=blended_value,
    )
    return blended_value


def _patch_row_is_authoritative(row: object) -> bool:
    """Return whether one patch row should bypass smoothing."""
    return (
        getattr(row, "is_exact", None) is True
        or getattr(row, "is_terminal", None) is True
    )


def _live_node_is_authoritative(node: object) -> bool:
    """Return whether one live node has terminal or exact authoritative value state."""
    tree_evaluation = getattr(node, "tree_evaluation", None)
    direct = getattr(tree_evaluation, "direct_value", None)
    # A proven tree value is NOT the direct slot. No state materialization is
    # needed: direct certificates alone bypass blending; neural protection runs
    # separately before this function.
    return getattr(direct, "certainty", None) in {Certainty.FORCED, Certainty.TERMINAL}


def _live_node_direct_value_score(node: object) -> float | None:
    """Return one live node's direct-value score when present."""
    tree_evaluation = getattr(node, "tree_evaluation", None)
    direct_value = getattr(tree_evaluation, "direct_value", None)
    if direct_value is None:
        return None
    score = getattr(direct_value, "score", direct_value)
    if isinstance(score, bool) or not isinstance(score, int | float):
        return None
    return float(score)


def _blend_average(
    value_sum: float,
    metrics: ReevaluationBlendMetrics,
) -> float | None:
    """Return one blend aggregate average, or None when no rows were blended."""
    if metrics.count == 0:
        return None
    return value_sum / metrics.count
