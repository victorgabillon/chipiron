"""Shared real integer-reduction model and bounded Anemone search fixtures."""

import math
import random
from typing import TYPE_CHECKING, cast

import torch
from anemone import TreeAndValuePlayerArgs
from anemone.node_evaluation.direct.protocols import MasterStateValueEvaluator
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
from anemone.tree_and_value_branch_selector import TreeAndValueBranchSelector
from coral.neural_networks.models.multi_layer_perceptron import (
    MultiLayerPerceptron,
    MultiLayerPerceptronArgs,
)
from coral.neural_networks.nn_model_type import ActivationFunctionType, NNModelType
from valanga.evaluations import Certainty, Value

from chipiron.environments.integer_reduction.players.evaluators.integer_reduction_state_evaluator import (
    IntegerReductionOverEventDetector,
    IntegerReductionStateEvaluator,
)
from chipiron.environments.integer_reduction.types import (
    IntegerReductionDynamics,
    IntegerReductionState,
)
from chipiron.players.move_selector.factory import create_tree_and_value_move_selector

if TYPE_CHECKING:
    from valanga import State


class _LearnedEvaluator(MasterStateValueEvaluator):
    """Test-local feature adapter; terminals retain the game's exact evaluator."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model
        self.over = IntegerReductionOverEventDetector()
        self.nonterminal_scores: list[float] = []

    def evaluate(self, state: State) -> Value:
        integer = cast("IntegerReductionState", state)
        if integer.is_game_over():
            return IntegerReductionStateEvaluator().evaluate(integer)
        with torch.no_grad():
            inputs = torch.tensor([[integer.value, integer.steps]], dtype=torch.float32)
            score = float(self.model(inputs).item())
        self.nonterminal_scores.append(score)
        return Value(score=score, certainty=Certainty.ESTIMATE, over_event=None)


def make_model() -> torch.nn.Module:
    """Use the original Coral 2→4→1 model with a linear output for step scores."""
    model = MultiLayerPerceptron(
        MultiLayerPerceptronArgs(
            type=NNModelType.MULTI_LAYER_PERCEPTRON,
            number_neurons_per_layer=[2, 4, 1],
            list_of_activation_functions=[
                ActivationFunctionType.RELU,
                ActivationFunctionType.RELU,
            ],
        )
    )
    # Coral constructs all layers; omit its final activation for negative step scores.
    assert isinstance(model.model, torch.nn.Sequential)
    model.model = model.model[:-1]
    return model


def check_search(model: torch.nn.Module) -> None:
    """Keep exact terminal values and legal recommendations in real Anemone search."""
    dynamics = IntegerReductionDynamics()
    states = [IntegerReductionState(1, 3)]
    values = [IntegerReductionStateEvaluator().evaluate(states[-1])]
    evaluator = _LearnedEvaluator(model)
    selector = create_tree_and_value_move_selector(
        args=TreeAndValuePlayerArgs(
            node_selector=ComposedNodeSelectorArgs(
                type=NodeSelectorType.COMPOSED,
                priority=NoPriorityCheckArgs(type=NodeSelectorType.PRIORITY_NOOP),
                base=UniformArgs(type=NodeSelectorType.UNIFORM),
            ),
            opening_type=OpeningType.ALL_CHILDREN,
            stopping_criterion=TreeBranchLimitArgs(
                type=StoppingCriterionTypes.TREE_BRANCH_LIMIT, tree_branch_limit=16
            ),
            recommender_rule=AlmostEqualLogistic(
                type="almost_equal_logistic", temperature=1.0
            ),
        ),
        state_type=IntegerReductionState,
        master_state_value_evaluator=evaluator,
        state_representation_factory=None,
        random_generator=random.Random(5),
        dynamics=dynamics,
        node_tree_evaluation_factory=NodeMaxEvaluationFactory[IntegerReductionState](),
    )
    root = IntegerReductionState(6)
    assert isinstance(selector, TreeAndValueBranchSelector)
    exploration = selector.create_tree_exploration(state=root)
    search_result = exploration.explore(random_generator=random.Random(5))
    recommendation = search_result.branch_recommendation
    assert recommendation.recommended_name in {
        dynamics.action_name(root, a) for a in dynamics.legal_actions(root).get_all()
    }
    assert evaluator.nonterminal_scores and all(
        map(math.isfinite, evaluator.nonterminal_scores)
    )
    terminal_nodes = [
        node
        for depth in search_result.tree.descendants
        for node in search_result.tree.descendants[depth].values()
        if node.state.is_game_over()
    ]
    assert terminal_nodes
    for node in terminal_nodes:
        assert isinstance(node.state, IntegerReductionState)
        value = node.tree_evaluation.get_value()
        assert value.certainty is Certainty.TERMINAL
        assert value.score == -node.state.steps
    count = len(evaluator.nonterminal_scores)
    assert evaluator.evaluate(states[-1]) == values[-1]
    assert len(evaluator.nonterminal_scores) == count
