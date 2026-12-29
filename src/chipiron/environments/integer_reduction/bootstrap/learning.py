"""Integer objective/row codec over the shared compact learning implementation."""

# These public aliases retain the existing Integer tests and contributor imports.
# pylint: disable=useless-import-alias,unused-import

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from chipiron.bootstrap.bounded_contract import require
from chipiron.bootstrap.compact import learning as shared
from chipiron.bootstrap.compact.learning import Trained as Trained
from chipiron.bootstrap.compact.learning import adam_identity as adam_identity
from chipiron.bootstrap.compact.learning import batch as batch
from chipiron.bootstrap.compact.learning import load_candidate as load_candidate
from chipiron.bootstrap.compact.learning import make_model as make_model
from chipiron.bootstrap.compact.learning import predict_updates as predict_updates
from chipiron.bootstrap.compact.learning import publish_candidate as publish_candidate
from chipiron.bootstrap.compact.learning import rng_identity as rng_identity
from chipiron.bootstrap.compact.learning import train_candidate as train_candidate
from chipiron.bootstrap.compact.learning import validation_loss as validation_loss
from chipiron.bootstrap.compact.problem import CANDIDATES as CANDIDATES
from chipiron.bootstrap.compact.problem import Candidate as Candidate
from chipiron.bootstrap.compact.problem import Problem, Settings
from chipiron.environments.integer_reduction.types import IntegerReductionState
from chipiron.learning.targets import select_exported_target

if TYPE_CHECKING:
    import torch
    from anemone.training_export import TrainingNodeSnapshot


@dataclass(frozen=True)
class Row:
    """A proved search target; certainty and terminal outcome remain separate."""

    node_id: str
    value: int
    steps: int
    target: float
    terminal: bool
    source: str

    @property
    def key(self) -> tuple[int, int]:
        """Full reward-relevant game identity."""
        return self.value, self.steps

    @property
    def inputs(self) -> tuple[float, ...]:
        """Preserve the original unscaled Integer inputs."""
        return float(self.value), float(self.steps)

    def payload(self) -> dict[str, Any]:
        """Keep the established Integer row format."""
        return asdict(self)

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


def features(state: object) -> tuple[float, ...]:
    """Interpret the complete Integer state; search owns depth scaling."""
    require(isinstance(state, tuple) and len(state) == 2, "Incorrect game input.")
    value = IntegerReductionState(*cast("tuple[int, int]", state))
    return float(value.value), float(value.steps)


def terminal(state: object) -> float | None:
    """Terminal total return is a rule, never an oracle label."""
    value, steps = features(state)
    return -steps if value == 1 else None


def problem(root: int = 12, steps: int = 0) -> Problem:
    """Compose declared Integer science and its source files."""
    package = Path(__file__).parents[3]
    return Problem(
        "integer_reduction",
        "chipiron_integer_value_steps_v1",
        "maximize_negative_total_steps",
        (root, steps),
        ("value", "steps"),
        exact_rows,
        lambda payload: Row(**payload),
        features,
        terminal,
        (
            *Path(__file__).parent.glob("*.py"),
            package / "environments/integer_reduction/types.py",
            package
            / "environments/integer_reduction/players/evaluators/integer_reduction_state_evaluator.py",
        ),
    )


class Evaluator(shared.Evaluator):
    """Compatibility constructor for the existing Integer example and regressions."""

    def __init__(self, model: torch.nn.Module) -> None:
        """Bind the explicit Integer feature and terminal functions."""
        super().__init__(model, problem())


DEFAULT_SETTINGS = Settings(validation_keys=((2, 3),))
