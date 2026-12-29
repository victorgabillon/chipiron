"""Shared Coral regression, independent candidate Adam/RNG continuation and evidence.

Game rows supply features and exported targets. The frozen holdout is excluded by
complete game identity in every later round; no oracle enters training.
"""

import copy
import io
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
from chipiron.learning.torch_runtime import state_dict_on_cpu

from .artifacts import put_bytes, put_json, read_bytes, read_json

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.bootstrap.search_backend import PredictionInput

    from .problem import Candidate, Problem, Row

CPU = torch.device("cpu")


def batch(rows: tuple[Row, ...]) -> TensorSupervisedBatch:
    """Encode game features without changing the exported target."""
    require(bool(rows), "Empty learning population.")
    return TensorSupervisedBatch(
        input_tensor=torch.tensor([r.inputs for r in rows], dtype=torch.float32),
        target_tensor=torch.tensor([[r.target] for r in rows], dtype=torch.float32),
        is_batch=True,
    )


def make_model(
    width: int, *, input_size: int = 2, activation: str = "relu"
) -> torch.nn.Module:
    """Build a configured Coral MLP with an explicit unbounded linear output."""
    model = MultiLayerPerceptron(
        MultiLayerPerceptronArgs(
            type=NNModelType.MULTI_LAYER_PERCEPTRON,
            number_neurons_per_layer=[input_size, width, 1],
            list_of_activation_functions=[
                ActivationFunctionType.RELU
                if activation == "relu"
                else ActivationFunctionType.TANGENT_HYPERBOLIC,
                ActivationFunctionType.RELU,
            ],
        )
    )
    assert isinstance(model.model, torch.nn.Sequential)
    model.model = model.model[:-1]
    return model.cpu()


class Evaluator:
    """Game-owned raw scalar prediction, independent of the search implementation."""

    def __init__(self, model: torch.nn.Module, problem: Problem) -> None:
        """Bind the actual learned model in evaluation mode."""
        self.model = model.eval()
        self.problem = problem

    def predict(self, state_ref: object) -> float:
        """Interpret game features; leave depth scaling to the search/update boundary."""
        terminal = self.problem.terminal(state_ref)
        if terminal is not None:
            return terminal
        with torch.no_grad():
            return float(
                self.model(
                    torch.tensor(
                        [self.problem.features(state_ref)], dtype=torch.float32
                    )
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


def rng_identity(state: dict[str, Any] | None = None) -> str:
    """Identify current or saved candidate streams without advancing either one."""
    if state is None:
        state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    return object_digest({
        "python": state["python"],
        "torch": state["torch"].tolist(),
    })


@dataclass
class Trained:
    """Unaccepted computation; publication and acceptance remain distinct."""

    model: torch.nn.Module
    checkpoint: dict[str, Any]
    evidence: dict[str, Any]


def load_candidate(
    root: Path, ref: Ref, candidate: Candidate, *, input_size: int = 2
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
    require(
        rng_identity(state["rng"]) == manifest["rng_after"],
        "Candidate RNG changed.",
    )
    model = make_model(
        candidate.width, input_size=input_size, activation=candidate.activation
    )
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
    input_size: int = 2,
) -> Trained:
    """Continue this candidate's weights, Adam and two RNG streams in isolation."""
    require(
        not ({r.key for r in training} & {r.key for r in validation}),
        "Training/validation overlap.",
    )
    previous_python = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            if parent is None:
                random.seed(candidate.seed)
                torch.default_generator.manual_seed(candidate.seed)
                model = make_model(
                    candidate.width,
                    input_size=input_size,
                    activation=candidate.activation,
                )
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=candidate.learning_rate
                )
            else:
                model, state = load_candidate(
                    root, parent, candidate, input_size=input_size
                )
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
                    "training_population": object_digest([
                        r.payload() for r in training
                    ]),
                    "validation_population": object_digest([
                        r.payload() for r in validation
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
