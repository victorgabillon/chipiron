"""Integer compatibility entry points for the shared sequential Bootstrap engine."""

# These public aliases retain the existing Integer tests and contributor imports.
# pylint: disable=useless-import-alias,unused-import

from typing import TYPE_CHECKING

from chipiron.bootstrap.compact import cycle as shared
from chipiron.bootstrap.compact.cycle import Admission as Admission

from .learning import DEFAULT_SETTINGS, problem

IntegerBootstrap = shared.Bootstrap

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.bootstrap.bounded_contract import Ref
    from chipiron.bootstrap.compact.learning import Evaluator
    from chipiron.bootstrap.compact.problem import Row, Settings


def load_evaluator(
    root: Path, ref: Ref, settings: Settings = DEFAULT_SETTINGS
) -> Evaluator:
    """Load a default Integer evaluator for existing diagnostics."""
    return shared.load_evaluator(root, ref, problem(), settings)


def initial_evaluator(root: Path) -> Ref:
    """Build the historical weak Integer incumbent."""
    return shared.initial_evaluator(root, problem())


def rows_from_bytes(payload: bytes) -> tuple[Row, ...]:
    """Decode the established Integer row format."""
    return shared.rows_from_bytes(payload, problem())
