"""Load the explicitly selected sibling's existing comparison helpers."""

import importlib
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def reference_source(source: Path) -> None:
    """Expose development examples/tests without installing or changing packages."""
    source = source.resolve(strict=True)
    if not (source / "tests/controlled_search/trace.py").is_file():
        message = "Expected the reviewed Anemone source comparison helpers"
        raise ValueError(message)
    sys.path.append(str(source))
    # Chipiron and Anemone both have a development-only tests package. Preserve
    # Chipiron's path and add the explicit donor for uniquely named helpers.
    package = importlib.import_module("tests")
    package.__path__.append(str(source / "tests"))
