"""Exact search rows and two tiny Coral candidates for negative total steps.

No oracle enters this module. The frozen held-out population is chosen from the
first genuine search export and excluded by state identity in every later round.
"""

import copy
import io
import math
import random
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
from anemone.node_evaluation.direct.score import scale_nonterminal_score
from anemone.value_updates import NodeValueUpdate
from coral.neural_networks.models.multi_layer_perceptron import (
    MultiLayerPerceptron,
    MultiLayerPerceptronArgs,
)
from coral.neural_networks.nn_model_type import ActivationFunctionType, NNModelType

from chipiron.bootstrap.bounded_contract import Ref, require
from chipiron.bootstrap.identity import object_digest
from chipiron.environments.integer_reduction.types import IntegerReductionState
from chipiron.learning.continuation import (
    optimizer_step_count,
    restore_adam,
    weights_digest,
)
from chipiron.learning.supervised import (
    TensorSupervisedBatch,
    evaluate_regression_batch,
    train_regression_batch,
)
from chipiron.learning.targets import select_exported_target
from chipiron.learning.torch_runtime import state_dict_on_cpu

from .artifacts import put_bytes, put_json, read_bytes, read_json

if TYPE_CHECKING:
    from pathlib import Path

    from anemone.training_export import TrainingNodeSnapshot

    from chipiron.bootstrap.search_backend import PredictionInput

CPU = torch.device("cpu")


@dataclass(frozen=True)
class Candidate:
    """Explicit architecture, optimizer and initialization identity."""

    name: str
    width: int
    learning_rate: float
    seed: int


CANDIDATES = (Candidate("small", 4, 0.03, 72), Candidate("wide", 6, 0.01, 93))


@dataclass(frozen=True)
class Row:
    """A proved search target; certainty and terminal outcome remain separate."""

    node_id: str
    value: int
    steps: int
    target: float
    terminal: bool
    source: str

    def __post_init__(self) -> None:
        """Validate state identity, terminal reward and the explicit selected slot."""
        IntegerReductionState(self.value, self.steps)
        require(
            isinstance(self.node_id, str) and bool(self.node_id),
            "Missing row identity.",
        )
        require(
            isinstance(self.target, (int, float))
            and not isinstance(self.target, bool)
            and math.isfinite(self.target)
            and self.target <= -self.steps,
            "Invalid negative-step target.",
        )
        require(
            isinstance(self.terminal, bool)
            and self.terminal == (self.value == 1)
            and (not self.terminal or self.target == -self.steps),
            "Invalid terminal target.",
        )
        require(self.source == "effective_value", "Incorrect target source.")


def exact_rows(observations: tuple[TrainingNodeSnapshot, ...]) -> tuple[Row, ...]:
    """Admit only actual terminal/solved effective values from the search."""
    rows = []
    for observation in observations:
        selected = select_exported_target(observation, "effective")
        if not observation.is_exact or selected is None:
            continue
        require(
            observation.state_ref_payload is not None, "Missing game state identity."
        )
        value, steps = cast("tuple[int, int]", observation.state_ref_payload)
        rows.append(
            Row(
                observation.node_id,
                value,
                steps,
                selected[0],
                observation.is_terminal is True,
                selected[1],
            )
        )
    require(bool(rows), "Search has no proved training targets.")
    return tuple(rows)


def batch(rows: tuple[Row, ...]) -> TensorSupervisedBatch:
    """Encode game features without changing the exported target."""
    require(bool(rows), "Empty learning population.")
    return TensorSupervisedBatch(
        input_tensor=torch.tensor(
            [[r.value, r.steps] for r in rows], dtype=torch.float32
        ),
        target_tensor=torch.tensor([[r.target] for r in rows], dtype=torch.float32),
        is_batch=True,
    )


def make_model(width: int) -> torch.nn.Module:
    """Build Coral's MLP with a linear output for negative total returns."""
    model = MultiLayerPerceptron(
        MultiLayerPerceptronArgs(
            type=NNModelType.MULTI_LAYER_PERCEPTRON,
            number_neurons_per_layer=[2, width, 1],
            list_of_activation_functions=[
                ActivationFunctionType.RELU,
                ActivationFunctionType.RELU,
            ],
        )
    )
    assert isinstance(model.model, torch.nn.Sequential)
    model.model = model.model[:-1]
    return model.cpu()


class Evaluator:
    """Game-owned raw scalar prediction, independent of the search implementation."""

    def __init__(self, model: torch.nn.Module) -> None:
        """Bind the actual learned model in evaluation mode."""
        self.model = model.eval()

    def predict(self, state_ref: object) -> float:
        """Interpret (value, accumulated steps); leave depth scaling to the adapter."""
        require(
            isinstance(state_ref, tuple) and len(state_ref) == 2,
            "Incorrect game input.",
        )
        integer = IntegerReductionState(*cast("tuple[int, int]", state_ref))
        if integer.is_game_over():
            return -float(integer.steps)
        with torch.no_grad():
            return float(
                self.model(
                    torch.tensor([[integer.value, integer.steps]], dtype=torch.float32)
                ).item()
            )


def predict_updates(
    evaluator: Evaluator, inputs: tuple[PredictionInput, ...]
) -> tuple[NodeValueUpdate, ...]:
    """Apply this game's existing score convention once, retaining input order."""
    return tuple(
        NodeValueUpdate(
            row.node_id,
            scale_nonterminal_score(evaluator.predict(row.state_ref), row.depth),
            is_exact=False,
            is_terminal=False,
        )
        for row in inputs
    )


def validation_loss(model: torch.nn.Module, rows: tuple[Row, ...]) -> float:
    """Evaluate every candidate and incumbent on the identical frozen rows."""
    model.eval()
    with torch.no_grad():
        return evaluate_regression_batch(
            model=model, batch=batch(rows), device=CPU
        ).loss


def adam_identity(optimizer: torch.optim.Adam) -> str:
    """Identify all tiny Adam slots and parameter groups, independent of ZIP bytes."""
    state = copy.deepcopy(optimizer.state_dict())
    for slots in state["state"].values():
        for key, value in slots.items():
            if isinstance(value, torch.Tensor):
                slots[key] = [str(value.dtype), list(value.shape), value.tolist()]
    return object_digest(state)


def rng_identity() -> str:
    """Identify the two candidate-owned streams without advancing either one."""
    return object_digest({
        "python": random.getstate(),
        "torch": torch.get_rng_state().tolist(),
    })


@dataclass
class Trained:
    """Unaccepted computation; publication and acceptance remain distinct."""

    model: torch.nn.Module
    checkpoint: dict[str, Any]
    evidence: dict[str, Any]


def load_candidate(
    root: Path, ref: Ref, candidate: Candidate
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Refuse changed, foreign or optimizer-less parents before starting work."""
    manifest = read_json(root, ref)
    require(manifest["candidate"] == asdict(candidate), "Stale candidate identity.")
    state = torch.load(
        io.BytesIO(read_bytes(root, Ref.from_metadata(manifest["state"]))),
        map_location=CPU,
        weights_only=True,
    )
    require(
        isinstance(state, dict) and "adam" in state and "rng" in state,
        "Missing optimizer state or candidate RNG.",
    )
    model = make_model(candidate.width)
    model.load_state_dict(state["weights"], strict=True)
    require(weights_digest(model) == manifest["weights"], "Candidate weights changed.")
    optimizer = torch.optim.Adam(model.parameters(), lr=candidate.learning_rate)
    restore_adam(optimizer, state["adam"], learning_rate=candidate.learning_rate)
    require(
        adam_identity(optimizer) == manifest["adam"]
        and optimizer_step_count(optimizer) == manifest["steps"],
        "Candidate Adam changed.",
    )
    return model, cast("dict[str, Any]", state)


def train_candidate(
    root: Path,
    candidate: Candidate,
    parent: Ref | None,
    training: tuple[Row, ...],
    validation: tuple[Row, ...],
    *,
    updates: int = 32,
) -> Trained:
    """Continue this candidate's weights, Adam and two RNG streams in isolation."""
    require(
        not (
            {(r.value, r.steps) for r in training}
            & {(r.value, r.steps) for r in validation}
        ),
        "Training/validation overlap.",
    )
    previous_python = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            if parent is None:
                random.seed(candidate.seed)
                torch.default_generator.manual_seed(candidate.seed)
                model = make_model(candidate.width)
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=candidate.learning_rate
                )
            else:
                model, state = load_candidate(root, parent, candidate)
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=candidate.learning_rate
                )
                restore_adam(
                    optimizer, state["adam"], learning_rate=candidate.learning_rate
                )
                random.setstate(state["rng"]["python"])
                torch.set_rng_state(state["rng"]["torch"])
            starting_steps = optimizer_step_count(optimizer)
            rng_before = rng_identity()
            before = {
                "weights": weights_digest(model),
                "adam": adam_identity(optimizer),
                "steps": optimizer_step_count(optimizer),
            }
            before_loss = validation_loss(model, validation)
            model.train()
            for _ in range(updates):
                selected = random.sample(list(training), min(2, len(training)))
                order = torch.randperm(len(selected)).tolist()
                train_regression_batch(
                    model=model,
                    optimizer=optimizer,
                    criterion=torch.nn.MSELoss(),
                    device=CPU,
                    batch=batch(tuple(selected[i] for i in order)),
                )
            after = {
                "weights": weights_digest(model),
                "adam": adam_identity(optimizer),
                "steps": optimizer_step_count(optimizer),
            }
            require(
                optimizer_step_count(optimizer) - starting_steps == updates,
                "Adam step accounting differs.",
            )
            checkpoint = copy.deepcopy({
                "weights": state_dict_on_cpu(model),
                "adam": optimizer.state_dict(),
                "rng": {"python": random.getstate(), "torch": torch.get_rng_state()},
            })
            return Trained(
                model,
                checkpoint,
                {
                    "candidate": asdict(candidate),
                    "training_population": object_digest([asdict(r) for r in training]),
                    "validation_population": object_digest([
                        asdict(r) for r in validation
                    ]),
                    "training_count": len(training),
                    "validation_count": len(validation),
                    "parent": None if parent is None else parent.to_metadata(),
                    "before": before,
                    "rng_before": rng_before,
                    "rng_after": rng_identity(),
                    **after,
                    "before_validation_loss": before_loss,
                    "validation_loss": validation_loss(model, validation),
                    "updates": updates,
                },
            )
    finally:
        random.setstate(previous_python)


def publish_candidate(root: Path, trained: Trained) -> Ref:
    """Publish a whole candidate including the losing candidate's Adam history."""
    buffer = io.BytesIO()
    torch.save(trained.checkpoint, buffer)
    state = put_bytes(root, buffer.getvalue(), "pt")
    return put_json(root, {**trained.evidence, "state": state.to_metadata()})
