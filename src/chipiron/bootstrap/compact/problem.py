"""Explicit game science and bounded execution values for two concrete consumers."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from anemone.training_export import TrainingNodeSnapshot

from chipiron.bootstrap.bounded_contract import require

type GameIdentity = tuple[int | str, ...]


class Row(Protocol):
    """The two games expose features and complete game identity on their own row codecs."""

    @property
    def node_id(self) -> str:
        """Physical search identity."""
        ...

    @property
    def target(self) -> float:
        """Selected exported scalar, never an oracle label."""
        ...

    @property
    def terminal(self) -> bool:
        """Whether the state is terminal, independently of exactness."""
        ...

    @property
    def source(self) -> str:
        """Selected value slot."""
        ...

    @property
    def key(self) -> GameIdentity:
        """Complete game identity, independent of physical search node/depth."""
        ...

    @property
    def inputs(self) -> tuple[float, ...]:
        """Game-owned model features; exported targets stay unchanged."""
        ...

    def payload(self) -> dict[str, Any]:
        """Return the game's JSON row schema."""
        ...


@dataclass(frozen=True)
class Candidate:
    """One independent Coral model and Adam/RNG continuation lineage."""

    name: str
    width: int
    learning_rate: float
    seed: int
    activation: str = "relu"

    def __post_init__(self) -> None:
        """Refuse unusable model specifications before artifact publication."""
        require(
            bool(self.name)
            and isinstance(self.width, int)
            and not isinstance(self.width, bool)
            and 1 <= self.width <= 256
            and math.isfinite(self.learning_rate)
            and self.learning_rate > 0
            and isinstance(self.seed, int)
            and not isinstance(self.seed, bool),
            "Invalid candidate specification.",
        )
        require(self.activation in ("relu", "tanh"), "Unknown candidate activation.")


CANDIDATES = (Candidate("small", 4, 0.03, 72), Candidate("wide", 6, 0.01, 93))


@dataclass(frozen=True)
class Settings:
    """Immutable recipe choices; resume requires the exact same values."""

    candidates: tuple[Candidate, ...] = CANDIDATES
    rounds: int = 2
    initial_growth_steps: int = 4
    growth_steps_per_round: int = 1
    updates_per_candidate: int = 32
    observation_limit: int = 512
    validation_keys: tuple[GameIdentity, ...] = ()
    validation_count: int = 1

    def __post_init__(self) -> None:
        """Bound the contributor application before work starts."""
        require(
            all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in (
                    self.rounds,
                    self.initial_growth_steps,
                    self.growth_steps_per_round,
                    self.updates_per_candidate,
                    self.observation_limit,
                    self.validation_count,
                )
            ),
            "Execution bounds must be integers.",
        )
        require(
            1 <= len(self.candidates) <= 16
            and len({c.name for c in self.candidates}) == len(self.candidates),
            "Invalid or repeated candidate names.",
        )
        require(
            1 <= self.rounds <= 32 and 1 <= self.updates_per_candidate <= 256,
            "Invalid round/update bounds.",
        )
        require(
            1 <= self.initial_growth_steps <= 256
            and 0 <= self.growth_steps_per_round <= 64,
            "Invalid growth bounds.",
        )
        require(
            1 <= self.observation_limit <= 512 and 1 <= self.validation_count <= 64,
            "Invalid population bounds.",
        )
        require(
            len(set(self.validation_keys)) == len(self.validation_keys),
            "Repeated validation identity.",
        )


@dataclass(frozen=True)
class Problem:
    """Game functions and scientific identity, composed explicitly without a registry."""

    name: str
    codec: str
    objective: str
    root_identity: GameIdentity
    feature_names: tuple[str, ...]
    rows: Callable[[tuple[TrainingNodeSnapshot, ...]], tuple[Row, ...]]
    decode_row: Callable[[dict[str, Any]], Row]
    features: Callable[[object], tuple[float, ...]]
    terminal: Callable[[object], float | None]
    sources: tuple[Path, ...]
    initial_value: float = 20.0


def partition(rows: tuple[Row, ...], validation: tuple[Row, ...]) -> tuple[Row, ...]:
    """Exclude every physical occurrence of a held-out game identity, preserving order."""
    keys = {r.key for r in validation}
    training = tuple(r for r in rows if r.key not in keys)
    require(bool(training), "No disjoint training population.")
    return training


def holdout(rows: tuple[Row, ...], settings: Settings) -> tuple[Row, ...]:
    """Freeze actual exported rows; never manufacture targets or consult an oracle."""
    by_key: dict[GameIdentity, Row] = {}
    for row in rows:
        by_key.setdefault(row.key, row)
    if settings.validation_keys:
        require(
            all(k in by_key for k in settings.validation_keys),
            "Requested holdout is not proved in search evidence.",
        )
        selected = tuple(by_key[k] for k in settings.validation_keys)
    else:
        selected = tuple(r for r in by_key.values() if not r.terminal)[
            : settings.validation_count
        ]
        require(
            len(selected) == settings.validation_count,
            "Insufficient proved nonterminal holdout rows.",
        )
    partition(rows, selected)
    return selected


DEFAULT_SETTINGS = Settings()
