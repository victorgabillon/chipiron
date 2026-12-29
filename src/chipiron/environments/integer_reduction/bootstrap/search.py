"""Python Anemone access for the negative-total-step Integer recipe.

Graph internals are confined to this adapter. Observations retain Anemone's
direct-score transform, exactness and source tags without relabeling estimates.
"""

# These public aliases retain the existing Integer tests and contributor imports.
# pylint: disable=useless-import-alias,unused-import

from random import Random
from typing import TYPE_CHECKING, ClassVar, cast

from anemone.checkpoints import (
    load_search_from_sharded_checkpoint,
)
from anemone.factory import create_search_with_tree_eval_factory
from anemone.node_evaluation.direct.protocols import MasterStateValueEvaluator
from anemone.node_evaluation.tree.single_agent.factory import NodeMaxEvaluationFactory
from valanga.evaluations import Certainty, Value

from chipiron.bootstrap.bounded_contract import require
from chipiron.bootstrap.python_search import PythonSearch
from chipiron.bootstrap.python_search import observations as python_observations
from chipiron.bootstrap.python_search import search_args as search_args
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

    from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode
    from anemone.training_export import TrainingNodeSnapshot
    from anemone.tree_exploration import TreeExploration
    from valanga import BranchKey, State

    from chipiron.bootstrap.search_backend import Predictor

CODEC = "chipiron_integer_value_steps_v1"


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
    """Project Integer state through the shared detached observation builder."""
    return python_observations(search, IntegerReductionDynamics(), state_ref)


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


class IntegerSearch(PythonSearch):
    """Integer composition of the shared Python graph adapter."""

    identity: ClassVar[str] = "anemone_python"

    def __init__(
        self,
        search: TreeExploration[AlgorithmNode[IntegerReductionState]],
        deterministic_recommendation: bool = False,
    ) -> None:
        """Bind only Integer rules, codec and evaluation to the shared adapter."""
        super().__init__(
            search,
            IntegerReductionDynamics(),
            IntegerCodec(),
            state_ref,
            _PythonEvaluator,
            deterministic_recommendation,
        )

    @classmethod
    def fresh(cls, predict: Predictor) -> IntegerSearch:
        """Construct the unchanged default Integer search."""
        return cls(create_search(evaluator=_PythonEvaluator(predict)))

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
