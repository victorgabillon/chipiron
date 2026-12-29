"""Compose Atomheart Nim with Anemone's existing fixed-White minimax search."""

from dataclasses import dataclass
from random import Random
from typing import TYPE_CHECKING

from anemone.checkpoints import load_search_from_sharded_checkpoint
from anemone.factory import create_search_with_tree_eval_factory
from anemone.node_evaluation.direct.protocols import (
    MasterStateValueEvaluator,
    OverEventDetector,
)
from anemone.node_evaluation.tree.factory import NodeTreeMinmaxEvaluationFactory
from anemone.objectives import AdversarialZeroSumObjective
from atomheart.games.nim import NimDynamics, NimState
from valanga import Color, Outcome, OverEvent
from valanga.evaluations import Certainty, Value

from chipiron.bootstrap.bounded_contract import require
from chipiron.bootstrap.python_search import PythonSearch, search_args

if TYPE_CHECKING:
    from pathlib import Path

    from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode
    from anemone.tree_exploration import TreeExploration
    from valanga import BranchKey, Role, State

    from chipiron.bootstrap.search_backend import Predictor

CODEC = "chipiron_nim_fixed_white_v1"
PROFILES = ("almost_equal_logistic", "deterministic-best-v1")


def state_ref(state: object) -> tuple[int, int]:
    """Export game identity without adding physical search depth to the state."""
    require(isinstance(state, NimState), "Incorrect Nim state.")
    assert isinstance(state, NimState)
    return state.stones, 1 if state.turn == Color.WHITE else -1


class NimOverDetector(OverEventDetector):
    """Recover the winner and explicitly project terminal scores to fixed White."""

    def check_obvious_over_events(
        self, state: State
    ) -> tuple[OverEvent[Role] | None, float | None]:
        """Return structured last-stone proof with its fixed-White scalar."""
        require(isinstance(state, NimState), "Incorrect Nim state.")
        assert isinstance(state, NimState)
        if not state.is_game_over():
            return None, None
        winner = Color.BLACK if state.turn == Color.WHITE else Color.WHITE
        return (
            OverEvent(
                outcome=Outcome.WIN,
                winner=winner,
                # Match Atomheart's existing Nim termination identifier.
                termination="last_stone",  # type: ignore[arg-type]
            ),
            1.0 if winner == Color.WHITE else -1.0,
        )


class NimEvaluator(MasterStateValueEvaluator):
    """Keep raw learned estimates separate from exact terminal outcomes."""

    def __init__(self, predict: Predictor) -> None:
        """Bind the application predictor and fixed-White terminal detector."""
        self.predict = predict
        self.over = NimOverDetector()

    def evaluate(self, state: State) -> Value:
        """Return a fixed-White estimate, never a proof inferred from its number."""
        over_event, score = self.over.check_obvious_over_events(state)
        if over_event is not None:
            assert score is not None
            return Value(score, Certainty.TERMINAL, over_event)
        return Value(self.predict(state_ref(state)), Certainty.ESTIMATE, None)


class NimCodec:
    """Persist game identity and validate recovered edges against Atomheart rules."""

    def dump_anchor_ref(self, state: NimState) -> object:
        """Encode a complete tiny state with an explicit game/profile marker."""
        return {
            "codec": CODEC,
            "stones": state.stones,
            "turn": "white" if state.turn == Color.WHITE else "black",
        }

    def load_anchor_ref(self, anchor_ref: object) -> NimState:
        """Refuse another game, unknown fields or malformed identity."""
        require(isinstance(anchor_ref, dict), "Incorrect Nim codec payload.")
        assert isinstance(anchor_ref, dict)
        require(
            set(anchor_ref) == {"codec", "stones", "turn"}
            and anchor_ref["codec"] == CODEC
            and anchor_ref["turn"] in {"white", "black"},
            "Incorrect Nim game, codec or turn.",
        )
        return NimState(
            anchor_ref["stones"],
            Color.WHITE if anchor_ref["turn"] == "white" else Color.BLACK,
        )

    def dump_delta_from_parent(
        self,
        *,
        parent_state: NimState,
        child_state: NimState,
        branch_from_parent: BranchKey | None = None,
    ) -> object:
        """Store a complete child state after verifying its incoming transition."""
        payload = self.dump_anchor_ref(child_state)
        require(
            self.load_child_from_delta(
                parent_state=parent_state,
                delta_ref=payload,
                branch_from_parent=branch_from_parent,
            )
            == child_state,
            "Invalid Nim child state.",
        )
        return payload

    def load_child_from_delta(
        self,
        *,
        parent_state: NimState,
        delta_ref: object,
        branch_from_parent: BranchKey | None = None,
    ) -> NimState:
        """Verify action, stone count and alternating turn before accepting an edge."""
        child = self.load_anchor_ref(delta_ref)
        dynamics = NimDynamics()
        require(
            branch_from_parent is None
            or (
                isinstance(branch_from_parent, int)
                and not isinstance(branch_from_parent, bool)
                and branch_from_parent in (1, 2, 3)
            ),
            "Checkpoint edge has an invalid Nim action.",
        )
        require(
            any(
                dynamics.step(parent_state, action).next_state == child
                for action in dynamics.legal_actions(parent_state).get_all()
                if branch_from_parent is None or action == branch_from_parent
            ),
            "Checkpoint edge disagrees with Nim rules.",
        )
        return child


@dataclass(frozen=True)
class NimBackend:
    """Bind fixed-White game semantics, root and recommendation to construction."""

    root_stones: int = 12
    turn: str = "white"
    profile: str = "deterministic-best-v1"

    def __post_init__(self) -> None:
        """Validate the bounded demonstration recipe before creating its graph."""
        require(
            isinstance(self.root_stones, int)
            and not isinstance(self.root_stones, bool)
            and 0 <= self.root_stones <= 12,
            "Nim demonstration root must be between zero and twelve.",
        )
        require(self.turn in {"white", "black"}, "Unknown Nim starting turn.")
        require(self.profile in PROFILES, "Unknown Nim recommendation profile.")

    @property
    def identity(self) -> str:
        """Identify the objective, initial position and recommendation algorithm."""
        return (
            f"anemone_python:nim-fixed-white-v1:{self.root_stones}:"
            f"{self.turn}:{self.profile}"
        )

    def _bind(self, search: TreeExploration[AlgorithmNode[NimState]]) -> PythonSearch:
        return PythonSearch(
            search,
            NimDynamics(),
            NimCodec(),
            state_ref,
            NimEvaluator,
            self.profile == "deterministic-best-v1",
            structured_proofs=True,
        )

    def fresh(self, predict: Predictor) -> PythonSearch:
        """Construct the existing native minimax implementation with fixed scores."""
        search = create_search_with_tree_eval_factory(
            state_type=NimState,
            dynamics=NimDynamics(),
            starting_state=NimState(
                self.root_stones,
                Color.WHITE if self.turn == "white" else Color.BLACK,
            ),
            args=search_args(),
            random_generator=Random(5),
            master_state_evaluator=NimEvaluator(predict),
            state_representation_factory=None,
            node_tree_evaluation_factory=NodeTreeMinmaxEvaluationFactory[NimState](
                objective=AdversarialZeroSumObjective()
            ),
        )
        return self._bind(search)

    def restore(self, directory: Path, predict: Predictor) -> PythonSearch:
        """Restore graph, proofs and search RNG after application identity checks."""
        search = load_search_from_sharded_checkpoint(
            directory,
            state_codec=NimCodec(),
            dynamics=NimDynamics(),
            args=search_args(),
            state_type=NimState,
            master_state_value_evaluator=NimEvaluator(predict),
            node_tree_evaluation_factory=NodeTreeMinmaxEvaluationFactory[NimState](
                objective=AdversarialZeroSumObjective()
            ),
        )
        root = search.tree.root_node.state
        require(
            state_ref(root) == (self.root_stones, 1 if self.turn == "white" else -1),
            "Restored Nim root disagrees with the selected recipe.",
        )
        return self._bind(search)
