"""Python Anemone operations shared by Integer Reduction and fixed-White Nim.

Graph internals are confined to this adapter. Observations retain Anemone's
direct-score transform, exactness and source tags without relabeling estimates.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

from anemone.checkpoints import (
    build_search_checkpoint_payload,
    checkpoint_payload_to_jsonable,
    write_sharded_search_checkpoint_from_search,
)
from anemone.factory import SearchArgs
from anemone.node_selector.composed.args import ComposedNodeSelectorArgs
from anemone.node_selector.node_selector_types import NodeSelectorType
from anemone.node_selector.opening_instructions import OpeningType
from anemone.node_selector.priority_check.noop_args import NoPriorityCheckArgs
from anemone.node_selector.uniform.uniform import UniformArgs
from anemone.progress_monitor.progress_monitor import (
    StoppingCriterionTypes,
    TreeBranchLimitArgs,
)
from anemone.recommender_rule.recommender_rule import AlmostEqualLogistic
from anemone.training_export import build_training_node_snapshot
from valanga import Color
from valanga.evaluations import Value

from chipiron.bootstrap.bounded_contract import require
from chipiron.bootstrap.identity import object_digest
from chipiron.bootstrap.search_backend import PredictionInput, Predictor

if TYPE_CHECKING:
    from pathlib import Path
    from random import Random

    from anemone.training_export import TrainingNodeSnapshot
    from anemone.value_updates import NodeValueUpdate


def search_args() -> SearchArgs:
    """Use explicit bounded, deterministic native search settings."""
    return SearchArgs(
        node_selector=ComposedNodeSelectorArgs(
            type=NodeSelectorType.COMPOSED,
            priority=NoPriorityCheckArgs(type=NodeSelectorType.PRIORITY_NOOP),
            base=UniformArgs(type=NodeSelectorType.UNIFORM),
        ),
        opening_type=OpeningType.ALL_CHILDREN,
        stopping_criterion=TreeBranchLimitArgs(
            type=StoppingCriterionTypes.TREE_BRANCH_LIMIT, tree_branch_limit=256
        ),
        recommender_rule=AlmostEqualLogistic(
            type="almost_equal_logistic", temperature=1.0
        ),
    )


def observations(
    search: Any,
    dynamics: Any,
    state_ref: Callable[[object], object],
    *,
    structured_proofs: bool = False,
) -> tuple[TrainingNodeSnapshot, ...]:
    """Detach native learning observations in stable native traversal order."""
    result = []
    for depth in search.tree.descendants:
        for node in search.tree.descendants[depth].values():
            row = build_training_node_snapshot(
                node,
                state_ref_dumper=lambda state: state_ref(state),  # pylint: disable=unnecessary-lambda
                direct_value_extractor=scalar,
                tree_value_extractor=scalar,
                effective_value_extractor=scalar,
            )
            evaluation = node.tree_evaluation
            metadata: dict[str, Any] = {
                "edges": tuple(
                    (dynamics.action_name(node.state, action), str(child.id))
                    for action, child in node.iter_child_links()
                    if child is not None
                ),
                "complete": node.all_branches_generated or node.state.is_game_over(),
                "direct_certainty": certainty(evaluation.direct_value),
                "tree_certainty": certainty(evaluation.tree_value),
                "effective_certainty": certainty(evaluation.get_value()),
                "direct_generation": evaluation.direct_evaluation_version,
            }
            if structured_proofs:
                metadata["proofs"] = {
                    slot: None
                    if value is None or value.over_event is None
                    else {
                        "outcome": value.over_event.outcome.name.lower(),
                        "winner": None
                        if value.over_event.winner is None
                        else Color(value.over_event.winner).name.lower(),
                        "termination": value.over_event.termination,
                    }
                    for slot, value in (
                        ("direct", evaluation.direct_value),
                        ("tree", evaluation.tree_value),
                        ("effective", evaluation.get_value()),
                    )
                }
            if structured_proofs:
                proof = metadata["proofs"]["effective"]
                row = replace(
                    row, over_event_label=None if proof is None else str(proof)
                )
            result.append(
                replace(
                    row, metadata={**row.metadata, "search_observation_v1": metadata}
                )
            )
    return tuple(result)


def certainty(value: Value | None) -> str | None:
    """Export each slot's certainty without conflating proof and terminal state."""
    return None if value is None else value.certainty.name.lower()


def scalar(value: object | None) -> float | None:
    """Export the native scalar without unscaling nonterminal predictions."""
    if value is None:
        return None
    if not isinstance(value, Value):
        raise TypeError(type(value))
    return value.score


@dataclass
class PythonSearch:
    """The sole mutable graph owner; Bootstrap exchanges observations and IDs."""

    _search: Any
    dynamics: Any
    codec: Any
    state_ref: Callable[[object], object]
    evaluator_factory: Callable[[Predictor], Any]
    deterministic_recommendation: bool = False
    structured_proofs: bool = False

    @property
    def generation(self) -> int:
        """Expose evaluator identity without leaking a native checkpoint schema."""
        return cast("int", self._search.evaluator_version)

    def grow(self, steps: int = 1) -> None:
        """Perform bounded native expansion, evaluation and all-parent propagation."""
        require(
            isinstance(steps, int) and not isinstance(steps, bool) and steps >= 0,
            "Invalid Growth step count.",
        )
        for _ in range(steps):
            if self._search.tree.root_node.tree_evaluation.has_exact_value():
                break
            self._search.step()
            self._settle_alias_order()

    def _settle_alias_order(self) -> None:
        """Keep cached alias ties in the native comparator's lexical branch order.

        At value two, both actions share one child and every cached ordering-key
        field. Anemone 0.9.0 sorts these keys stably after iterating a set, while
        its actual decision comparator already breaks ties by branch string.
        Canonicalize that cache after mutation so cold checkpoints preserve its
        bytes across hash seeds without changing values, PVs or decisions.
        """
        for depth in self._search.tree.descendants:
            for node in self._search.tree.descendants[depth].values():
                evaluation = node.tree_evaluation
                ordering = evaluation.decision_ordering_state_or_none()
                if ordering is None:
                    continue
                keys = ordering.branch_ordering_keys
                if len(set(keys.values())) < len(keys):
                    ordering.branch_ordering_keys = dict(
                        sorted(keys.items(), key=lambda item: (item[1], str(item[0])))
                    )

    def observe(self, *, limit: int = 512) -> tuple[TrainingNodeSnapshot, ...]:
        """Return detached observations; callers receive no native nodes."""
        require(0 < limit <= 512, "Invalid observation bound.")
        require(
            sum(
                len(self._search.tree.descendants[d])
                for d in self._search.tree.descendants
            )
            <= limit,
            "Observation population exceeds bound.",
        )
        return observations(
            self._search,
            self.dynamics,
            self.state_ref,
            structured_proofs=self.structured_proofs,
        )

    def switch(self, predict: Predictor) -> None:
        """Replace only future evaluation; historical values stay unchanged."""
        self._search.set_evaluator(self.evaluator_factory(predict))

    def prediction_inputs(self, *, limit: int) -> tuple[PredictionInput, ...]:
        """Detach bounded unresolved frontier inputs, without running a model."""
        require(0 < limit <= 512, "Invalid prediction bound.")
        inputs = []
        for row in self.observe():
            if row.is_exact or row.child_ids:
                continue
            assert row.state_ref_payload is not None
            inputs.append(
                PredictionInput(row.node_id, row.state_ref_payload, row.depth)
            )
            if len(inputs) == limit:
                break
        return tuple(inputs)

    def apply(self, updates: tuple[NodeValueUpdate, ...]) -> dict[str, int | None]:
        """Apply accepted direct predictions through native all-parent propagation."""
        if not updates:
            return {"applied": 0, "ancestors": 0}
        eligible = {row.node_id for row in self.observe() if not row.is_exact}
        require(
            bool(updates)
            and len({u.node_id for u in updates}) == len(updates)
            and all(
                u.node_id in eligible and u.is_exact is False and u.is_terminal is False
                for u in updates
            ),
            "Invalid or exact-node reevaluation.",
        )
        result = self._search.apply_node_value_updates(updates, allow_missing=False)
        changed = {update.node_id for update in updates}
        for depth in self._search.tree.descendants:
            for node in self._search.tree.descendants[depth].values():
                if str(node.id) in changed:
                    node.tree_evaluation.direct_evaluation_version = (
                        self._search.evaluator_version
                    )
        require(result.applied_count == len(updates), "Incomplete native value update.")
        self._settle_alias_order()
        return {"applied": result.applied_count, "ancestors": result.recomputed_count}

    def recommendation(self, rng: Random) -> str:
        """Sample the actual native recommendation using an explicitly owned RNG."""
        root = self._search.tree.root_node
        if self.deterministic_recommendation:
            action = root.tree_evaluation.best_branch()
            require(action is not None, "No child-backed recommendation.")
            assert action is not None
            return cast("str", self.dynamics.action_name(root.state, action))
        rule = self._search.recommend_branch_after_exploration
        action = rule.sample(rule.policy(root), rng)
        return cast("str", self.dynamics.action_name(root.state, action))

    def snapshot(self) -> dict[str, Any]:
        """Expose the complete native checkpoint payload for exact continuation checks."""
        payload = checkpoint_payload_to_jsonable(
            build_search_checkpoint_payload(self._search, state_codec=self.codec)
        )
        require(isinstance(payload, dict), "Malformed native checkpoint payload.")
        return cast("dict[str, Any]", payload)

    def fingerprint(self) -> str:
        """Hash the complete native payload; callers need no knowledge of its schema."""
        return object_digest({
            "native": self.snapshot(),
            "deterministic_recommendation": self.deterministic_recommendation,
        })

    def save(self, directory: Path) -> None:
        """Write native graph/order/selector/RNG state; the caller commits authority."""
        write_sharded_search_checkpoint_from_search(
            self._search, directory, state_codec=self.codec, node_count_per_shard=16
        )
