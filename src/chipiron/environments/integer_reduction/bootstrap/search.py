"""Python Anemone access for the negative-total-step Integer recipe.

Graph internals are confined to this adapter. Observations retain Anemone's
direct-score transform, exactness and source tags without relabeling estimates.
"""

from random import Random
from typing import TYPE_CHECKING

from anemone.factory import SearchArgs, create_search_with_tree_eval_factory
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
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
from valanga.evaluations import Value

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
    from anemone.node_evaluation.direct.protocols import MasterStateValueEvaluator
    from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode
    from anemone.training_export import TrainingNodeSnapshot
    from anemone.tree_exploration import TreeExploration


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
