"""Python Anemone access for the negative-total-step Integer recipe.

Graph internals are confined to this adapter. Observations retain Anemone's
direct-score transform, exactness and source tags without relabeling estimates.
"""

from dataclasses import dataclass, replace
from random import Random
from typing import TYPE_CHECKING, ClassVar, cast

from anemone.checkpoints import (
    build_search_checkpoint_payload,
    checkpoint_payload_to_jsonable,
    load_search_from_sharded_checkpoint,
    write_sharded_search_checkpoint_from_search,
)
from anemone.factory import SearchArgs, create_search_with_tree_eval_factory
from anemone.node_evaluation.direct.protocols import MasterStateValueEvaluator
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
from valanga.evaluations import Certainty, Value

from chipiron.bootstrap.bounded_contract import require
from chipiron.bootstrap.identity import object_digest
from chipiron.bootstrap.search_backend import PredictionInput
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

    from anemone.training_export import TrainingNodeSnapshot
    from anemone.value_updates import NodeValueUpdate
    from valanga import BranchKey, State

    from chipiron.bootstrap.search_backend import Predictor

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
    steps: int = 0,
    evaluator: MasterStateValueEvaluator | None = None,
) -> TreeExploration[AlgorithmNode[IntegerReductionState]]:
    """Construct the real max search with state identity ``(value, steps)``."""
    return create_search_with_tree_eval_factory(
        state_type=IntegerReductionState,
        dynamics=IntegerReductionDynamics(),
        starting_state=IntegerReductionState(root, steps),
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
    result = []
    dynamics = IntegerReductionDynamics()
    for depth in search.tree.descendants:
        for node in search.tree.descendants[depth].values():
            row = build_training_node_snapshot(
                node,
                state_ref_dumper=state_ref,
                direct_value_extractor=scalar,
                tree_value_extractor=scalar,
                effective_value_extractor=scalar,
            )
            evaluation = node.tree_evaluation
            metadata = {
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


class _PythonEvaluator(MasterStateValueEvaluator):
    """Translate the game-owned scalar callable at the Python backend boundary."""

    def __init__(self, predict: Predictor) -> None:
        self.predict = predict
        self.over = IntegerReductionOverEventDetector()

    def evaluate(self, state: State) -> Value:
        require(isinstance(state, IntegerReductionState), "Incorrect game state.")
        integer = cast("IntegerReductionState", state)
        if integer.is_game_over():
            return IntegerReductionStateEvaluator().evaluate(integer)
        return Value(self.predict(state_ref(integer)), Certainty.ESTIMATE, None)


@dataclass
class IntegerSearch:
    """The sole mutable graph owner; Bootstrap exchanges observations and IDs."""

    identity: ClassVar[str] = "anemone_python"
    _search: TreeExploration[AlgorithmNode[IntegerReductionState]]
    deterministic_recommendation: bool = False

    @property
    def generation(self) -> int:
        """Expose evaluator identity without leaking a native checkpoint schema."""
        return self._search.evaluator_version

    @classmethod
    def fresh(cls, predict: Predictor) -> IntegerSearch:
        """Start the fixed demonstration graph through the existing constructor."""
        return cls(create_search(evaluator=_PythonEvaluator(predict)))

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
        return observations(self._search)

    def switch(self, predict: Predictor) -> None:
        """Replace only future evaluation; historical values stay unchanged."""
        self._search.set_evaluator(_PythonEvaluator(predict))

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
        require(bool(inputs), "No unresolved positions for reevaluation.")
        return tuple(inputs)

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
        root = self._search.tree.root_node
        if self.deterministic_recommendation:
            action = root.tree_evaluation.best_branch()
            require(action is not None, "No child-backed recommendation.")
            assert action is not None
            return IntegerReductionDynamics().action_name(root.state, action)
        rule = self._search.recommend_branch_after_exploration
        action = rule.sample(rule.policy(root), rng)
        return IntegerReductionDynamics().action_name(root.state, action)

    def snapshot(self) -> dict[str, Any]:
        """Expose the complete native checkpoint payload for exact continuation checks."""
        payload = checkpoint_payload_to_jsonable(
            build_search_checkpoint_payload(self._search, state_codec=IntegerCodec())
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
            self._search, directory, state_codec=IntegerCodec(), node_count_per_shard=16
        )

    @classmethod
    def restore(cls, directory: Path, predict: Predictor) -> IntegerSearch:
        """Cold-restore the existing graph using Anemone's native codec."""
        return cls(
            load_search_from_sharded_checkpoint(
                directory,
                state_codec=IntegerCodec(),
                dynamics=IntegerReductionDynamics(),
                args=search_args(),
                state_type=IntegerReductionState,
                master_state_value_evaluator=_PythonEvaluator(predict),
                node_tree_evaluation_factory=NodeMaxEvaluationFactory[
                    IntegerReductionState
                ](),
            )
        )
