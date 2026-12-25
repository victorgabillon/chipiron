"""Generic supervised regression batch mechanics."""

from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch import nn

from chipiron.learning.optimization import backward_and_step, forward_tensors
from chipiron.learning.supervised.batches import (
    SupervisedBatch,
    move_supervised_batch_to_device,
)
from chipiron.learning.supervised.value_supervision import (
    interval_squared_penalties,
    supervised_objective,
)

# Explicit re-export preserves the legacy typed import path.
from chipiron.learning.torch_runtime import (  # pylint: disable=useless-import-alias
    synchronize_torch_device_if_needed as synchronize_torch_device_if_needed,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from chipiron.learning.timing import PhaseDurations


@dataclass(frozen=True, slots=True)
class RegressionBatchTrainStats:
    """Stats returned by one supervised regression train batch."""

    loss: float
    squared_error_sum: float
    absolute_error_sum: float
    sample_count: int
    target_count: int


@dataclass(frozen=True, slots=True)
class RegressionBatchMetricSums:
    """Accumulated regression metric sums for one evaluated batch."""

    squared_error_sum: float
    absolute_error_sum: float
    target_count: int
    objective_sum: float | None = None
    diagnostic_sums: dict[str, float] = field(default_factory=dict)

    @property
    def loss(self) -> float:
        """Return the configured objective over all targets, or 0.0 for empty batches."""
        if self.target_count == 0:
            return 0.0
        return (
            self.squared_error_sum if self.objective_sum is None else self.objective_sum
        ) / self.target_count

    @property
    def mae(self) -> float:
        """Return MAE over all targets, or 0.0 for empty batches."""
        if self.target_count == 0:
            return 0.0
        return self.absolute_error_sum / self.target_count


@dataclass(frozen=True, slots=True)
class RegressionEvaluationStats:
    """Final regression evaluation statistics."""

    loss: float
    mae: float
    sample_count: int
    target_count: int
    phase_durations: dict[str, float]
    elapsed_seconds: float
    diagnostics: dict[str, float | None] = field(default_factory=dict)


@contextmanager
def timed_torch_phase(
    timings: PhaseDurations,
    phase: str,
    device: torch.device,
    *,
    synchronize_cuda: bool = True,
) -> Iterator[None]:
    """Measure a phase, optionally synchronizing the selected accelerator.

    ``synchronize_cuda`` retains its legacy name for API compatibility and now
    controls synchronization for CUDA/ROCm, MPS and XPU alike.
    """
    if synchronize_cuda:
        synchronize_torch_device_if_needed(device)
    started_at = perf_counter()
    try:
        yield
    finally:
        if synchronize_cuda:
            synchronize_torch_device_if_needed(device)
        timings.add_duration(phase, perf_counter() - started_at)


def infer_batch_sample_count(batch: SupervisedBatch) -> int:
    """Infer number of samples represented by a supervised batch."""
    input_tensor = batch.get_input_layer()
    if batch.is_batch and input_tensor.ndim > 0:
        return int(input_tensor.shape[0])
    return 1


def train_regression_batch(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    batch: SupervisedBatch,
    device: torch.device,
    timings: PhaseDurations | None = None,
    synchronize_cuda: bool = True,
) -> RegressionBatchTrainStats:
    """Run one supervised regression optimization step."""
    phase = _phase_timer(timings, device, synchronize_cuda=synchronize_cuda)
    sample_count = infer_batch_sample_count(batch)

    with phase("batch_transfer"):
        device_batch = move_supervised_batch_to_device(batch, device)
    with phase("zero_grad"):
        optimizer.zero_grad()
    with phase("forward"):
        predictions = forward_tensors(model, device_batch.get_model_input_tensors())
    targets = device_batch.get_target_value()
    with phase("loss"):
        loss = supervised_objective(
            predictions, targets, device_batch.value_supervision, criterion
        )
    backward_and_step(
        loss,
        optimizer,
        backward_phase=phase("backward"),
        optimizer_phase=phase("optimizer_step"),
    )
    with phase("metric_accumulation"):
        errors = predictions.detach() - targets
        squared_error_sum = float(torch.sum(errors * errors).item())
        absolute_error_sum = float(torch.sum(torch.abs(errors)).item())
        target_count = int(targets.numel())
        loss_value = float(loss.detach().cpu().item())

    return RegressionBatchTrainStats(
        loss=loss_value,
        squared_error_sum=squared_error_sum,
        absolute_error_sum=absolute_error_sum,
        sample_count=sample_count,
        target_count=target_count,
    )


def evaluate_regression_batch(
    *,
    model: nn.Module,
    batch: SupervisedBatch,
    device: torch.device,
    timings: PhaseDurations | None = None,
    synchronize_cuda: bool = True,
) -> RegressionBatchMetricSums:
    """Evaluate one supervised regression batch and return metric sums."""
    phase = _phase_timer(timings, device, synchronize_cuda=synchronize_cuda)

    with phase("batch_transfer"):
        device_batch = move_supervised_batch_to_device(batch, device)
    with phase("forward"):
        predictions = forward_tensors(model, device_batch.get_model_input_tensors())
    targets = device_batch.get_target_value()
    with phase("metric_accumulation"):
        errors = predictions - targets
        squared_error_sum = float(torch.sum(errors * errors).item())
        absolute_error_sum = float(torch.sum(torch.abs(errors)).item())
        target_count = int(targets.numel())

    supervision = device_batch.value_supervision
    objective_sum = squared_error_sum
    diagnostics: dict[str, float] = {}
    if supervision is not None:
        if not supervision.point_objective:
            objective_sum = (
                float(
                    supervised_objective(
                        predictions, targets, supervision, nn.MSELoss()
                    ).item()
                )
                * target_count
            )
        lower, upper = interval_squared_penalties(predictions, supervision)
        bound = supervision.bounds[..., 0]
        exact = bound == supervision.bounds[..., 1]
        deficit = torch.where(torch.isnan(bound), 0.0, torch.relu(bound - predictions))
        diagnostics = {
            "exact_count": float(exact.sum().item()),
            "exact_absolute_error": float(errors[exact].abs().sum().item()),
            "exact_signed_error": float(errors[exact].sum().item()),
            "bound_violation_count": float((deficit > 0).sum().item()),
            "bound_deficit": float(deficit.sum().item()),
            "estimated_count": float((~exact).sum().item()),
            "estimated_lower_penalty": float(lower[~exact].sum().item()),
            "estimated_upper_penalty": float(upper[~exact].sum().item()),
        }
    return RegressionBatchMetricSums(
        objective_sum=objective_sum,
        diagnostic_sums=diagnostics,
        squared_error_sum=squared_error_sum,
        absolute_error_sum=absolute_error_sum,
        target_count=target_count,
    )


def _phase_timer(
    timings: PhaseDurations | None,
    device: torch.device,
    *,
    synchronize_cuda: bool,
) -> _PhaseTimer:
    """Return a phase timing callable for optional instrumentation."""

    def phase(name: str) -> AbstractContextManager[None]:
        if timings is None:
            return nullcontext()
        return timed_torch_phase(
            timings,
            name if synchronize_cuda else f"host_enqueue_{name}",
            device,
            synchronize_cuda=synchronize_cuda,
        )

    return phase


type _PhaseTimer = Callable[[str], AbstractContextManager[None]]


def scalar_loss_from_regression_metrics(
    *,
    criterion: torch.nn.Module,
    metrics: RegressionBatchMetricSums,
) -> float:
    """Convert regression sums back to the configured scalar criterion."""
    if metrics.target_count == 0:
        return 0.0
    if isinstance(criterion, torch.nn.MSELoss):
        if criterion.reduction == "sum":
            return metrics.squared_error_sum
        if criterion.reduction == "mean":
            return metrics.squared_error_sum / metrics.target_count
        if criterion.reduction == "none":
            raise _unreduced_loss_reconstruction_error("MSELoss")
    if isinstance(criterion, torch.nn.L1Loss):
        if criterion.reduction == "sum":
            return metrics.absolute_error_sum
        if criterion.reduction == "mean":
            return metrics.absolute_error_sum / metrics.target_count
        if criterion.reduction == "none":
            raise _unreduced_loss_reconstruction_error("L1Loss")
    raise _unsupported_loss_reconstruction_error()


def _unreduced_loss_reconstruction_error(loss_name: str) -> TypeError:
    """Return a clear error for unreduced criterion reconstruction."""
    return TypeError(
        f"Cannot reconstruct unreduced {loss_name} from aggregate regression metrics."
    )


def _unsupported_loss_reconstruction_error() -> TypeError:
    """Return a clear error for unsupported criterion reconstruction."""
    return TypeError(
        "Can only reconstruct scalar losses for MSELoss "
        "or L1Loss from common regression metric sums."
    )


@dataclass
class RegressionMetricAccumulator:
    """Row-weighted objective and explicit point/bound diagnostics for every backend."""

    objective_sum: float = 0.0
    squared_sum: float = 0.0
    absolute_sum: float = 0.0
    count: int = 0
    sums: dict[str, float] = field(default_factory=dict)

    def add(self, batch: RegressionBatchMetricSums) -> None:
        """Accumulate sums, never means of uneven batch means."""
        self.objective_sum += (
            batch.squared_error_sum
            if batch.objective_sum is None
            else batch.objective_sum
        )
        self.squared_sum += batch.squared_error_sum
        self.absolute_sum += batch.absolute_error_sum
        self.count += batch.target_count
        for key, value in batch.diagnostic_sums.items():
            self.sums[key] = self.sums.get(key, 0.0) + value

    @property
    def loss(self) -> float:
        """Average over every target, including inactive penalties."""
        return self.objective_sum / self.count if self.count else 0.0

    def diagnostics(self) -> dict[str, float | None]:
        """Expose diagnostics without changing the historical metric schema."""
        if not self.sums:
            return {}
        exact = self.sums["exact_count"]
        return {
            "mse_against_e": self.squared_sum / self.count,
            "mae_against_e": self.absolute_sum / self.count,
            "exact_count": exact,
            "exact_mae": self.sums["exact_absolute_error"] / exact if exact else None,
            "exact_signed_bias": self.sums["exact_signed_error"] / exact
            if exact
            else None,
            "certified_lower_violation_count": self.sums["bound_violation_count"],
            "certified_lower_violation_fraction": self.sums["bound_violation_count"]
            / self.count,
            "certified_lower_deficit_mean": self.sums["bound_deficit"] / self.count,
            "estimated_count": self.sums["estimated_count"],
            "estimated_lower_penalty_mean_all": self.sums["estimated_lower_penalty"]
            / self.count,
            "estimated_upper_penalty_mean_all": self.sums["estimated_upper_penalty"]
            / self.count,
        }
