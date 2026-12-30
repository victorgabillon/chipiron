"""Run persistent Integer learning through the shared compact application."""

from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.compact import runner

from .backends import select_backend
from .evaluation import report
from .learning import DEFAULT_SETTINGS, problem

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.bootstrap.compact.problem import Settings

    from .cycle import IntegerBootstrap

MODULE = "chipiron.environments.integer_reduction.bootstrap"
APPLICATION = runner.Application(
    MODULE, problem(), select_backend, report, DEFAULT_SETTINGS, "almost_equal_logistic"
)


def demonstrate(
    directory: Path,
    *,
    backend_name: str = "python",
    profile: str = "almost_equal_logistic",
    settings: Settings = DEFAULT_SETTINGS,
) -> dict[str, Any]:
    """Retain the historical two-round interface; execution choices are configurable."""
    return runner.demonstrate(
        directory,
        APPLICATION,
        backend_name=backend_name,
        profile=profile,
        settings=settings,
    )


def second_round(run: IntegerBootstrap) -> dict[str, Any]:
    """Continue the selected remaining rounds and persist a prediction queue."""
    return runner.remaining_rounds(run, report)


def next_operation(run: IntegerBootstrap) -> dict[str, Any]:
    """Consume the persisted queue and continue the actual search."""
    return runner.next_operation(run, report)


def main() -> None:
    """Use the common contributor CLI and recovery paths."""
    runner.main(APPLICATION)


if __name__ == "__main__":
    main()
