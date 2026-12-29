"""Fixed-White targets and features; all labels come from actual search proofs."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from chipiron.bootstrap.bounded_contract import require
from chipiron.bootstrap.compact.problem import Problem, Settings
from chipiron.learning.targets import select_exported_target

if TYPE_CHECKING:
    from anemone.training_export import TrainingNodeSnapshot


@dataclass(frozen=True)
class Row:
    """One physical observation with a complete game identity and exact target."""

    node_id: str
    stones: int
    turn: int
    target: float
    terminal: bool
    source: str

    def __post_init__(self) -> None:
        """Keep role, certainty and terminal utility scientifically explicit."""
        require(
            isinstance(self.stones, int)
            and not isinstance(self.stones, bool)
            and self.stones >= 0
            and self.turn in (-1, 1),
            "Invalid Nim state.",
        )
        require(
            self.target in (-1.0, 1.0) and self.terminal == (self.stones == 0),
            "Invalid Nim proved target.",
        )
        require(
            not self.terminal or self.target == -self.turn,
            "Incorrect fixed-White terminal sign.",
        )
        require(
            self.source == "effective_value" and bool(self.node_id),
            "Incorrect Nim target source.",
        )

    @property
    def key(self) -> tuple[int, int]:
        """Group all physical occurrences of the same stones and player."""
        return self.stones, self.turn

    @property
    def inputs(self) -> tuple[float, ...]:
        """Scale stones; keep the player as a signed feature."""
        return self.stones / 12.0, float(self.turn)

    def payload(self) -> dict[str, Any]:
        """Encode a transparent game row without native node objects."""
        return asdict(self)


def exact_rows(observations: tuple[TrainingNodeSnapshot, ...]) -> tuple[Row, ...]:
    """Retain exported effective proof values in their actual observation order."""
    result = []
    for observation in observations:
        selected = select_exported_target(observation, "effective")
        if not observation.is_exact or selected is None:
            continue
        require(observation.state_ref_payload is not None, "Missing Nim identity.")
        stones, turn = cast("tuple[int, int]", observation.state_ref_payload)
        details = observation.metadata["search_observation_v1"]
        proof = details["proofs"]["effective"]
        require(
            proof is not None
            and proof["outcome"] == "win"
            and proof["winner"] in ("white", "black"),
            "Exact Nim value lacks a structured winner.",
        )
        proof = cast("dict[str, Any]", proof)
        require(
            selected[0] == (1.0 if proof["winner"] == "white" else -1.0),
            "Nim proof and fixed-White scalar disagree.",
        )
        result.append(
            Row(
                observation.node_id,
                stones,
                turn,
                selected[0],
                observation.is_terminal is True,
                selected[1],
            )
        )
    require(bool(result), "Search has no proved training targets.")
    return tuple(result)


def features(state: object) -> tuple[float, ...]:
    """Interpret the complete physical state's game identity."""
    require(isinstance(state, tuple) and len(state) == 2, "Incorrect Nim input.")
    stones, turn = cast("tuple[int, int]", state)
    require(
        isinstance(stones, int)
        and not isinstance(stones, bool)
        and stones >= 0
        and turn in (-1, 1),
        "Incorrect Nim state.",
    )
    return stones / 12.0, float(turn)


def terminal(state: object) -> float | None:
    """Return the last-mover winner in the fixed White perspective."""
    stones, turn = features(state)
    return -turn if stones == 0 else None


def problem(root: int = 12, turn: str = "white") -> Problem:
    """Compose explicit science without importing the independent oracle."""
    return Problem(
        "nim",
        "chipiron_nim_fixed_white_v1",
        "nim-fixed-white-v1",
        (root, 1 if turn == "white" else -1),
        ("stones/12", "turn_sign"),
        exact_rows,
        lambda payload: Row(**payload),
        features,
        terminal,
        tuple(Path(__file__).parent.glob("*.py")),
    )


DEFAULT_SETTINGS = Settings(rounds=3, initial_growth_steps=4, validation_keys=())
