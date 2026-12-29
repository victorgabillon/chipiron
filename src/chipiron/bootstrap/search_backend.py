"""Search operations consumed by the ordinary learning loop, without a second graph.

Anemone's existing detached observation/update records are transport values, not
Python node objects. A backend owns their translation and all search mutation.
Construction is separate from use; the application owns models and acceptance.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pathlib import Path
    from random import Random

    from anemone.training_export import TrainingNodeSnapshot
    from anemone.value_updates import NodeValueUpdate

type Predictor = Callable[[object], float]


@dataclass(frozen=True)
class PredictionInput:
    """One detached ordered input; payload interpretation belongs to the game."""

    node_id: str
    state_ref: object
    depth: int


class SearchBackend(Protocol):
    """One mutable graph owner, used only inside the application's ownership lease."""

    @property
    def generation(self) -> int:
        """Return the active evaluator generation, independently of checkpoint format."""
        raise NotImplementedError

    def grow(self, steps: int = 1) -> None:
        """Complete bounded search/evaluation; a certified root makes growth a no-op."""
        raise NotImplementedError

    def observe(self, *, limit: int) -> tuple[TrainingNodeSnapshot, ...]:
        """Detach a complete small population, refusing overflow instead of truncating."""
        raise NotImplementedError

    def prediction_inputs(self, *, limit: int) -> tuple[PredictionInput, ...]:
        """Detach up to limit eligible inputs in declared order; an empty frontier is valid."""
        raise NotImplementedError

    def switch(self, predict: Predictor) -> None:
        """Replace future evaluation without rewriting existing values or evidence."""
        raise NotImplementedError

    def apply(self, updates: tuple[NodeValueUpdate, ...]) -> dict[str, int | None]:
        """Validate then propagate all ancestors; an empty batch is an inert no-op."""
        raise NotImplementedError

    def recommendation(self, rng: Random) -> str:
        """Produce an actual game action using the application's recommendation RNG."""
        raise NotImplementedError

    def fingerprint(self) -> str:
        """Identify complete native continuation state, including ordering and RNG."""
        raise NotImplementedError

    def save(self, directory: Path) -> None:
        """Write native recovery files; only the application commits their authority."""
        raise NotImplementedError


class SearchFactory(Protocol):
    """Explicit construction choice; no registry, discovery or fallback backend."""

    @property
    def identity(self) -> str:
        """Identify the selected backend in the application's immutable recipe."""
        raise NotImplementedError

    def fresh(self, predict: Predictor) -> SearchBackend:
        """Construct the declared game/search recipe with an application predictor."""
        raise NotImplementedError

    def restore(self, directory: Path, predict: Predictor) -> SearchBackend:
        """Restore the same backend after application closure/identity validation."""
        raise NotImplementedError
