"""Explicit example profiles; optional native support must never fall back silently."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from chipiron.bootstrap.bounded_contract import require

from .search import IntegerSearch

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.bootstrap.search_backend import Predictor, SearchFactory

PROFILES = ("almost_equal_logistic", "deterministic-best-v1")


@dataclass(frozen=True)
class PythonBackend:
    """Bind recommendation behavior into the accepted factory identity."""

    profile: str

    def __post_init__(self) -> None:
        """Refuse unrecognized policies before constructing a graph or workspace."""
        require(self.profile in PROFILES, "Unknown Integer recommendation profile.")

    @property
    def identity(self) -> str:
        """Identify the implementation and explicit recommendation algorithm."""
        return f"anemone_python:integer-total-steps-v1:{self.profile}"

    def _bind(self, search: IntegerSearch) -> IntegerSearch:
        search.deterministic_recommendation = self.profile == "deterministic-best-v1"
        return search

    def fresh(self, predict: Predictor) -> IntegerSearch:
        """Construct the unchanged Python growth and evaluation recipe."""
        return self._bind(IntegerSearch.fresh(predict))

    def restore(self, directory: Path, predict: Predictor) -> IntegerSearch:
        """Restore native state under the application-validated policy identity."""
        return self._bind(IntegerSearch.restore(directory, predict))


def select_backend(name: str, profile: str) -> SearchFactory:
    """Select only an implemented owner; no emulated or implicit Rust backend."""
    require(name in {"python", "rust"}, "Unknown Integer search backend.")
    require(profile in PROFILES, "Unknown Integer recommendation profile.")
    if name == "rust":
        # Ordinary Python use neither imports nor requires the optional bridge.
        from .native_search import NativeBackend

        return NativeBackend.selected(profile)
    return PythonBackend(profile)
