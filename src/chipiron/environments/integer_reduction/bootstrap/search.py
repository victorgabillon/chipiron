"""Python Anemone access for the negative-total-step Integer recipe.

Graph internals are confined to this adapter. Observations retain Anemone's
direct-score transform, exactness and source tags without relabeling estimates.
"""

from dataclasses import dataclass
from random import Random
from typing import TYPE_CHECKING, cast

from anemone.checkpoints import (
    build_search_checkpoint_payload,
    checkpoint_payload_to_jsonable,
    load_search_from_sharded_checkpoint,
    write_sharded_search_checkpoint_from_search,
)
from anemone.factory import SearchArgs, create_search_with_tree_eval_factory
from anemone.node_evaluation.direct.score import scale_nonterminal_score
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from anemone.node_evaluation.tree.single_agent.node_max_evaluation import (
    NodeMaxEvaluation,
)
from anemone.node_selector.composed.args import ComposedNodeSelectorArgs
from anemone.node_selector.node_selector_types import NodeSelectorType
from anemone.node_selector.opening_instructions import OpeningType
from anemone.node_selector.priority_check.noop_args import NoPriorityCheckArgs
from anemone.node_selector.uniform.uniform import UniformArgs
from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode
from anemone.progress_monitor.progress_monitor import (
    StoppingCriterionTypes,
    TreeBranchLimitArgs,
)
from anemone.recommender_rule.recommender_rule import AlmostEqualLogistic
from anemone.training_export import build_training_node_snapshot
from anemone.tree_exploration import TreeExploration
from anemone.value_updates import NodeValueUpdate
from valanga.evaluations import Value

from chipiron.bootstrap.bounded_contract import require
from chipiron.environments.integer_reduction.players.evaluators.integer_reduction_state_evaluator import (
    IntegerReductionMasterEvaluator,
    IntegerReductionOverEventDetector,
    IntegerReductionStateEvaluator,
)
from chipiron.environments.integer_reduction.types import (
    IntegerReductionDynamics,
    IntegerReductionState,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from anemone.node_evaluation.direct.protocols import MasterStateValueEvaluator
    from anemone.training_export import TrainingNodeSnapshot
    from valanga import BranchKey

CODEC = "chipiron_integer_value_steps_v1"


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


def create_search(
    *,
    root: int = 12,
    evaluator: MasterStateValueEvaluator | None = None,
) -> TreeExploration[AlgorithmNode[IntegerReductionState]]:
    """Construct the real max search with state identity ``(value, steps)``."""
    return create_search_with_tree_eval_factory(
        state_type=IntegerReductionState,
        dynamics=IntegerReductionDynamics(),
        starting_state=IntegerReductionState(root),
        args=search_args(),
        random_generator=Random(5),
        master_state_evaluator=evaluator
        or IntegerReductionMasterEvaluator(
            evaluator=IntegerReductionStateEvaluator(),
            over=IntegerReductionOverEventDetector(),
            over_detector=IntegerReductionOverEventDetector(),
        ),
        state_representation_factory=None,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory[IntegerReductionState](),
    )


def state_ref(state: object) -> tuple[int, int]:
    """Export both components of the game's scientific identity."""
    if not isinstance(state, IntegerReductionState):
        raise TypeError(type(state))
    return state.value, state.steps


def observations(
    search: TreeExploration[AlgorithmNode[IntegerReductionState]],
) -> tuple[TrainingNodeSnapshot, ...]:
    """Detach native learning observations in stable native traversal order."""
    return tuple(
        build_training_node_snapshot(
            node,
            state_ref_dumper=state_ref,
            direct_value_extractor=scalar,
            tree_value_extractor=scalar,
            effective_value_extractor=scalar,
        )
        for depth in search.tree.descendants
        for node in search.tree.descendants[depth].values()
    )


def scalar(value: object | None) -> float | None:
    """Export the native scalar without unscaling nonterminal predictions."""
    if value is None:
        return None
    if not isinstance(value, Value):
        raise TypeError(type(value))
    return value.score


class IntegerCodec:
    """Explicit versioned state/edge codec for this small native checkpoint."""

    def dump_anchor_ref(self, state: IntegerReductionState) -> object:
        """Store both reward-relevant state components."""
        return {"codec": CODEC, "value": state.value, "steps": state.steps}

    def load_anchor_ref(self, anchor_ref: object) -> IntegerReductionState:
        """Refuse another game/codec before interpreting its state."""
        require(isinstance(anchor_ref, dict), "Incorrect Integer codec payload.")
        assert isinstance(anchor_ref, dict)
        require(
            set(anchor_ref) == {"codec", "value", "steps"}
            and anchor_ref["codec"] == CODEC,
            "Incorrect Integer game or codec.",
        )
        return IntegerReductionState(anchor_ref["value"], anchor_ref["steps"])

    def dump_delta_from_parent(
        self,
        *,
        parent_state: IntegerReductionState,
        child_state: IntegerReductionState,
        branch_from_parent: BranchKey | None = None,
    ) -> object:
        """Tiny states use a complete child reference with verified edge semantics."""
        payload = self.dump_anchor_ref(child_state)
        require(
            self.load_child_from_delta(
                parent_state=parent_state,
                delta_ref=payload,
                branch_from_parent=branch_from_parent,
            )
            == child_state,
            "Invalid child state.",
        )
        return payload

    def load_child_from_delta(
        self,
        *,
        parent_state: IntegerReductionState,
        delta_ref: object,
        branch_from_parent: BranchKey | None = None,
    ) -> IntegerReductionState:
        """Verify native edge legality and the total-step identity on recovery."""
        child = self.load_anchor_ref(delta_ref)
        dynamics = IntegerReductionDynamics()
        actions = dynamics.legal_actions(parent_state).get_all()
        require(
            any(
                dynamics.step(parent_state, action).next_state == child
                for action in actions
                if branch_from_parent is None or action == branch_from_parent
            ),
            "Checkpoint edge disagrees with Integer rules.",
        )
        return child


@dataclass
class IntegerSearch:
    """The sole mutable graph owner; Bootstrap exchanges observations and IDs."""

    _search: TreeExploration[AlgorithmNode[IntegerReductionState]]

    @classmethod
    def fresh(cls, evaluator: MasterStateValueEvaluator) -> IntegerSearch:
        """Start the fixed demonstration graph through the existing constructor."""
        return cls(create_search(evaluator=evaluator))

    def grow(self, steps: int = 1) -> None:
        """Perform bounded native expansion, evaluation and all-parent propagation."""
        for _ in range(steps):
            require(
                not self._search.tree.root_node.tree_evaluation.has_exact_value(),
                "Demonstration graph is already solved.",
            )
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
                assert isinstance(evaluation, NodeMaxEvaluation)
                ordering = evaluation.decision_ordering_state_or_none()
                if ordering is None:
                    continue
                keys = ordering.branch_ordering_keys
                if len(set(keys.values())) < len(keys):
                    ordering.branch_ordering_keys = dict(
                        sorted(keys.items(), key=lambda item: (item[1], str(item[0])))
                    )

    def observe(self) -> tuple[TrainingNodeSnapshot, ...]:
        """Return detached observations; callers receive no native nodes."""
        return observations(self._search)

    def switch(self, evaluator: MasterStateValueEvaluator) -> None:
        """Replace only future evaluation; historical values stay unchanged."""
        self._search.set_evaluator(evaluator)

    def predict_unresolved(
        self, evaluator: MasterStateValueEvaluator
    ) -> tuple[NodeValueUpdate, ...]:
        """Produce an ordered immutable frontier batch without mutating search."""
        updates = []
        for row in self.observe():
            if row.is_exact or row.child_ids:
                continue
            assert row.state_ref_payload is not None and row.depth is not None
            state = IntegerReductionState(*row.state_ref_payload)
            value = evaluator.evaluate(state)
            assert value.score is not None
            updates.append(
                NodeValueUpdate(
                    row.node_id,
                    scale_nonterminal_score(value.score, row.depth),
                    is_exact=False,
                    is_terminal=False,
                )
            )
        require(bool(updates), "No unresolved positions for reevaluation.")
        return tuple(updates)

    def apply(self, updates: tuple[NodeValueUpdate, ...]) -> dict[str, int | None]:
        """Apply accepted direct predictions through native all-parent propagation."""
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
        rule = self._search.recommend_branch_after_exploration
        root = self._search.tree.root_node
        action = rule.sample(rule.policy(root), rng)
        return IntegerReductionDynamics().action_name(root.state, action)

    def snapshot(self) -> dict[str, Any]:
        """Expose the complete native checkpoint payload for exact continuation checks."""
        payload = checkpoint_payload_to_jsonable(
            build_search_checkpoint_payload(self._search, state_codec=IntegerCodec())
        )
        require(isinstance(payload, dict), "Malformed native checkpoint payload.")
        return cast("dict[str, Any]", payload)

    def save(self, directory: Path) -> None:
        """Write native graph/order/selector/RNG state; the caller commits authority."""
        write_sharded_search_checkpoint_from_search(
            self._search, directory, state_codec=IntegerCodec(), node_count_per_shard=16
        )

    @classmethod
    def restore(
        cls, directory: Path, evaluator: MasterStateValueEvaluator
    ) -> IntegerSearch:
        """Cold-restore the existing graph using Anemone's native codec."""
        return cls(
            load_search_from_sharded_checkpoint(
                directory,
                state_codec=IntegerCodec(),
                dynamics=IntegerReductionDynamics(),
                args=search_args(),
                state_type=IntegerReductionState,
                master_state_value_evaluator=evaluator,
                node_tree_evaluation_factory=NodeMaxEvaluationFactory[
                    IntegerReductionState
                ](),
            )
        )
