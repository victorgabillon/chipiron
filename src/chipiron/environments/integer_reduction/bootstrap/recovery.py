"""Integer construction over the shared compact recovery/closure implementation."""

# These public aliases retain the existing Integer tests and contributor imports.
# pylint: disable=useless-import-alias,unused-import

from typing import TYPE_CHECKING

from chipiron.bootstrap.artifact_io import atomic_json
from chipiron.bootstrap.compact import recovery as shared
from chipiron.bootstrap.compact.artifacts import ownership as ownership
from chipiron.bootstrap.compact.recovery import scientific_state as scientific_state
from chipiron.bootstrap.compact.recovery import semantic_closure as semantic_closure

from .learning import DEFAULT_SETTINGS, problem
from .search import IntegerSearch

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from chipiron.bootstrap.compact.cycle import Bootstrap
    from chipiron.bootstrap.compact.problem import Settings
    from chipiron.bootstrap.search_backend import SearchFactory


def recipe(
    backend: SearchFactory = IntegerSearch, settings: Settings = DEFAULT_SETTINGS
) -> dict[str, Any]:
    """Expose the immutable default Integer recipe."""
    return shared.recipe(problem(), settings, backend)


def fresh(
    root: Path,
    *,
    backend: SearchFactory = IntegerSearch,
    settings: Settings = DEFAULT_SETTINGS,
) -> Bootstrap:
    """Create the explicit Integer consumer with configurable learning choices."""
    return shared.fresh(root, problem=problem(), settings=settings, backend=backend)


def restore(
    root: Path,
    *,
    backend: SearchFactory = IntegerSearch,
    settings: Settings = DEFAULT_SETTINGS,
) -> Bootstrap:
    """Restore only the matching accepted Integer recipe."""
    return shared.restore(root, problem=problem(), settings=settings, backend=backend)


def save(run: Bootstrap) -> None:
    """Keep the existing fault-injection seam at the actual durable publication."""
    shared.save(run, publish_root=atomic_json)
