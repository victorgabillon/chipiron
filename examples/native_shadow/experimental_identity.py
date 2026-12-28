"""Truthful source fencing for isolated native learning demonstrations only.

These identities deliberately fail the production installed-producer contract.
They never authorize a live source, capsule, scientific launch or migration.
"""

import importlib
import platform
from pathlib import Path
from typing import Any

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
    object_digest,
    require,
)


def producer(extension: Path, config: dict, model: str) -> dict:
    """Bind actual imported source bytes, bridge bytes and the explicit recipe."""
    packages: dict[str, Any] = {}
    for name in ("chipiron", "anemone", "atomheart", "valanga", "coral"):
        module = importlib.import_module(name)
        root = Path(module.__file__).resolve().parent
        packages[name] = object_digest({
            str(path.relative_to(root)): file_digest(path)
            for path in sorted(root.rglob("*.py"))
        })
    examples = Path(__file__).parent
    # The explicit sibling supplies development-only comparison/feature helpers.
    # They are source inputs too, even though they are not installed package code.
    import torch
    from examples.native_neural import models

    from chipiron.learning.torch_runtime import torch_execution_profile_metadata

    donor = Path(models.__file__).resolve().parents[1]
    source = object_digest({
        "packages": packages,
        "example": {p.name: file_digest(p) for p in sorted(examples.glob("*.py"))},
        "donor": {
            str(p.relative_to(donor)): file_digest(p)
            for p in sorted(donor.rglob("*.py"))
        },
        "bridge": file_digest(extension),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numerics": torch_execution_profile_metadata(),
        "threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
    })
    return {
        "contract": "experimental-native-bootstrap-source-1",
        "production_qualified": False,
        "identity": {
            "revision": source,
            "config_sha256": object_digest(config),
            "evaluator": model,
        },
        "source_sha256": packages,
        "bridge_sha256": file_digest(extension),
    }


def verify(recorded: dict, extension: Path, config: dict, model: str) -> None:
    """Refuse changed code/binary/recipe at cold recovery instead of rebasing it."""
    require(
        recorded == producer(extension, config, model),
        "Experimental source, binary or recipe changed",
    )
