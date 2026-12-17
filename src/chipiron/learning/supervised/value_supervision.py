"""Numerical interval supervision, independent of games and evidence sources."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, slots=True)
class ValueSupervision:
    """Certified H and statistical S endpoints in the prediction coordinates.

    The last tensor axis is (certified lower, certified upper, statistical
    lower, statistical upper). NaN means a missing side. Missing certified
    sides are unbounded; missing statistical sides inherit H. Estimates are
    projected into H, without changing the certified evidence.
    """

    bounds: torch.Tensor
    statistical_weight: float = 0.25
    point_objective: bool = False

    def to(self, device: torch.device) -> ValueSupervision:
        """Transfer supervision alongside its batch."""
        return ValueSupervision(
            self.bounds.to(device), self.statistical_weight, self.point_objective
        )

    def select(self, indices: torch.Tensor) -> ValueSupervision:
        """Use exactly the same row indices as inputs and point targets."""
        return ValueSupervision(
            self.bounds.index_select(0, indices),
            self.statistical_weight,
            self.point_objective,
        )


def stack_value_supervision(
    items: Sequence[ValueSupervision | None],
) -> ValueSupervision | None:
    """Collate supervision without silently mixing policies within a batch."""
    if not items or all(item is None for item in items):
        return None
    present = [item for item in items if item is not None]
    if len(present) != len(items) or any(
        (item.statistical_weight, item.point_objective)
        != (present[0].statistical_weight, present[0].point_objective)
        for item in present
    ):
        raise ValueError("Inconsistent value supervision within batch.")  # noqa: TRY003
    return ValueSupervision(
        torch.stack([item.bounds for item in present]),
        present[0].statistical_weight,
        present[0].point_objective,
    )


def interval_squared_loss(
    predictions: torch.Tensor, supervision: ValueSupervision
) -> torch.Tensor:
    """Return mean [(1-w) distance(v,H)^2 + w distance(v,S projected into H)^2].

    Every prediction contributes to the denominator, even when its loss is zero.
    A certified singleton always gives ordinary MSE, for every w.
    """
    lower, upper = interval_squared_penalties(predictions, supervision)
    return (lower + upper).mean()


def interval_squared_penalties(
    predictions: torch.Tensor, supervision: ValueSupervision
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-target lower/upper contributions using the shared interval algebra."""
    bounds = supervision.bounds.detach()
    weight = supervision.statistical_weight
    if bounds.shape != (*predictions.shape, 4) or not 0 <= weight <= 1:
        raise ValueError("Invalid value-supervision shape or statistical weight.")  # noqa: TRY003
    lower, upper, soft_lower, soft_upper = bounds.unbind(-1)
    lower = torch.where(torch.isnan(lower), -torch.inf, lower)
    upper = torch.where(torch.isnan(upper), torch.inf, upper)
    soft_lower = torch.where(torch.isnan(soft_lower), lower, soft_lower)
    soft_upper = torch.where(torch.isnan(soft_upper), upper, soft_upper)
    if bool(torch.any(lower > upper)):
        raise ValueError("Inverted certified interval.")  # noqa: TRY003
    soft_lower = torch.minimum(torch.maximum(soft_lower, lower), upper)
    soft_upper = torch.minimum(torch.maximum(soft_upper, lower), upper)
    if bool(torch.any(soft_lower > soft_upper)):
        raise ValueError("Inverted projected statistical interval.")  # noqa: TRY003
    hard_lower = torch.relu(lower - predictions).square()
    hard_upper = torch.relu(predictions - upper).square()
    return (
        torch.where(
            lower == upper,
            hard_lower,
            (1 - weight) * hard_lower
            + weight * torch.relu(soft_lower - predictions).square(),
        ),
        torch.where(
            lower == upper,
            hard_upper,
            (1 - weight) * hard_upper
            + weight * torch.relu(predictions - soft_upper).square(),
        ),
    )


def supervised_objective(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    supervision: ValueSupervision | None,
    criterion: torch.nn.Module,
) -> torch.Tensor:
    """Use the identical configured numerical objective for optimization and selection."""
    if supervision is None or supervision.point_objective:
        point_loss: torch.Tensor = criterion(predictions, targets)
        return point_loss
    return interval_squared_loss(predictions, supervision)
