"""Independent numerical and optimizer oracles for interval supervision."""

import pytest
import torch

from chipiron.learning.supervised.batches import TensorSupervisedBatch
from chipiron.learning.supervised.regression import train_regression_batch
from chipiron.learning.supervised.value_supervision import (
    ValueSupervision,
    interval_squared_loss,
)


def test_morpion_d_exact_conflict_and_inactive_denominator() -> None:
    """D has unit upward and quarter downward weight, including when E<B."""
    prediction = torch.tensor(
        [[2.0], [8.0], [5.0], [3.0], [7.0], [4.0]], requires_grad=True
    )
    nan = float("nan")
    bounds = torch.tensor([
        [[4, nan, nan, 6]],
        [[4, nan, nan, 6]],
        [[4, nan, nan, 6]],
        [[5, nan, nan, 2]],
        [[5, nan, nan, 2]],
        [[7, 7, nan, 99]],
    ])
    actual = interval_squared_loss(prediction, ValueSupervision(bounds))
    # Independent scalar contributions: 4, 1, 0, 4, 1, 9. All six count.
    assert actual.item() == pytest.approx(19 / 6)
    actual.backward()
    torch.testing.assert_close(
        prediction.grad, torch.tensor([[-4], [1], [0], [-4], [1], [-6]]) / 6
    )


@pytest.mark.parametrize("weight", [0.0, 0.25, 1.0])
def test_generic_missing_sides_projection_and_singleton(weight: float) -> None:
    """Unbounded H, two-sided S, upper-only H and certified singleton all work."""
    nan = float("nan")
    predictions = torch.tensor(
        [[3.0], [5.0], [0.0], [6.0]], dtype=torch.float64, requires_grad=True
    )
    bounds = torch.tensor(
        [[[nan, nan, 1, 2]], [[nan, 4, nan, nan]], [[1, 5, -2, 8]], [[2, 2, -10, 10]]],
        dtype=torch.float64,
    )
    loss = interval_squared_loss(predictions, ValueSupervision(bounds, weight))
    assert loss.item() == pytest.approx((weight + 1 + 1 + 16) / 4)
    assert torch.autograd.gradcheck(
        lambda v: interval_squared_loss(v, ValueSupervision(bounds, weight)),
        predictions,
    )


def test_common_optimizer_consumes_supervision() -> None:
    """A packed bound must change the actual shared-kernel gradient and update."""
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(8)
    optimizer = torch.optim.SGD(model.parameters(), lr=1)
    batch = TensorSupervisedBatch(
        torch.ones(1, 1),
        torch.tensor([[2.0]]),
        value_supervision=ValueSupervision(
            torch.tensor([[[5.0, float("nan"), float("nan"), 2.0]]])
        ),
    )
    stats = train_regression_batch(
        model=model,
        optimizer=optimizer,
        criterion=torch.nn.MSELoss(),
        batch=batch,
        device=torch.device("cpu"),
    )
    assert stats.loss == pytest.approx(2.25)
    assert model.weight.item() == pytest.approx(6.5)
    # Conventional point error remains a separately named diagnostic.
    assert stats.squared_error_sum == 36


def test_shape_and_invalid_interval_fail_closed() -> None:
    """Reject accidental broadcasting and contradictory certified intervals."""
    for bounds in (torch.zeros(2, 4), torch.tensor([[[4.0, 2.0, 0.0, 0.0]]])):
        with pytest.raises(ValueError):
            interval_squared_loss(torch.zeros(1, 1), ValueSupervision(bounds))


@pytest.mark.parametrize("point", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_training_evaluation_and_uneven_cached_aggregation(
    point: bool, batch_size: int
) -> None:
    """The last inactive row still counts; all batch partitions yield the same objective."""
    from chipiron.learning.supervised.cached import evaluate_cached_metrics
    from chipiron.learning.supervised.regression import evaluate_regression_batch

    inputs = torch.tensor([[40.0], [60.0], [70.0], [10.0], [60.0]])
    targets = torch.tensor([[40.0], [40.0], [40.0], [10.0], [40.0]])
    nan = float("nan")
    bounds = torch.tensor([
        [[60, nan, nan, 40]],
        [[60, nan, nan, 40]],
        [[60, nan, nan, 40]],
        [[10, 10, nan, 10]],
        [[60, nan, nan, 40]],
    ])
    supervision = ValueSupervision(bounds, point_objective=point)

    def batch(indices: tuple[int, ...]) -> TensorSupervisedBatch:
        index = torch.tensor(indices)
        return TensorSupervisedBatch(
            inputs[index], targets[index], value_supervision=supervision.select(index)
        )

    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    before = evaluate_regression_batch(
        model=model, batch=batch(tuple(range(5))), device=torch.device("cpu")
    )
    trained = train_regression_batch(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0),
        criterion=torch.nn.MSELoss(),
        batch=batch(tuple(range(5))),
        device=torch.device("cpu"),
    )
    assert trained.loss == before.loss
    cached = evaluate_cached_metrics(
        model=model,
        batch_size=batch_size,
        validation_fraction=0.2,
        validation_indices=frozenset(range(5)),
        row_count=5,
        batch_builder=batch,
        max_rows=None,
        split="validation",
        device=torch.device("cpu"),
    )
    expected = 1700 / 5 if point else 425 / 5
    assert cached.loss == pytest.approx(expected)
    assert cached.diagnostics["mse_against_e"] == 1700 / 5
    assert cached.diagnostics["estimated_upper_penalty_mean_all"] == 25 / 5
    assert cached.diagnostics["estimated_lower_penalty_mean_all"] == 400 / 5
    assert cached.diagnostics["exact_mae"] == 0
