"""Exact scalar selection from immutable Anemone learning observations.

Selection never changes scientific certainty and never substitutes another slot.
The game adapter still owns eligibility, evidence and interpretation of the scalar.
"""

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from anemone.training_export import TrainingNodeSnapshot

TargetSource = Literal["effective", "tree", "direct"]


def select_exported_target(
    node: TrainingNodeSnapshot, source: TargetSource
) -> tuple[float, str] | None:
    """Select one exported slot without fallback or recomputing effective value."""
    if source == "effective":
        if node.effective_value_source not in ("direct_self", "tree_child", "none"):
            raise ValueError(  # noqa: TRY003
                "Canonical effective-value provenance is unavailable; use a scientific export."
            )
        value = node.effective_value_scalar
        if (value is None) != (node.effective_value_source == "none"):
            raise ValueError("Inconsistent exported effective value/source.")  # noqa: TRY003
    elif source == "tree":
        value = node.tree_value_scalar
    elif source == "direct":
        value = node.direct_value_scalar
    else:
        raise ValueError(f"Unsupported Dataset target source: {source!r}")  # noqa: TRY003
    return None if value is None else (float(value), f"{source}_value")
