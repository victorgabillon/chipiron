"""Run persistent fixed-White Nim with the same Bootstrap engine as Integer."""

from typing import TYPE_CHECKING

from chipiron.bootstrap.bounded_contract import require
from chipiron.bootstrap.compact.runner import Application, main

if TYPE_CHECKING:
    from chipiron.bootstrap.search_backend import SearchFactory

from .evaluation import report
from .learning import DEFAULT_SETTINGS, problem
from .search import NimBackend


def select_backend(name: str, profile: str) -> SearchFactory:
    """Refuse unavailable native Nim before creating any workspace."""
    require(
        name == "python",
        "Rust Nim has no Python binding; select Python. R owns native bindings.",
    )
    return NimBackend(profile=profile)


APPLICATION = Application(
    "chipiron.environments.nim.bootstrap",
    problem(),
    select_backend,
    report,
    DEFAULT_SETTINGS,
    "deterministic-best-v1",
)

if __name__ == "__main__":
    main(APPLICATION)
