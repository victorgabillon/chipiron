"""Deterministic held-out candidate ranking; population authentication is external."""

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


def best_validation_candidate(losses: Mapping[str, float]) -> str:
    """Use finite validation loss then candidate name, as in continual training."""
    if not losses or not all(math.isfinite(loss) for loss in losses.values()):
        message = "Every candidate needs finite held-out loss."
        raise ValueError(message)
    return min(losses, key=lambda name: (losses[name], name))
