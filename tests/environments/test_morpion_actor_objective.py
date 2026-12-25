"""Synthetic pairwise objectives and independent Adam mechanics, without search."""

import copy
import io
import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
import torch

from chipiron.environments.morpion.learning.actor_model import (
    ActorBatch,
    MorpionTransformerActor,
)
from chipiron.environments.morpion.learning.actor_objective import (
    actor_pairwise_loss,
    make_actor_optimizer,
    train_actor_pair_batch,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
    build_morpion_regressor,
    morpion_evaluator_v1_model_args,
)

if TYPE_CHECKING:
    from chipiron.environments.morpion.learning.actor_objective import (
        GapWeighting,
        LossReduction,
    )


def _fixture() -> tuple[MorpionTransformerActor, ActorBatch]:
    torch.manual_seed(29)
    actor = MorpionTransformerActor(
        replace(
            morpion_evaluator_v1_model_args(),
            entity_d_model=8,
            entity_n_head=2,
            entity_n_layer=1,
            entity_dim_feedforward=16,
        )
    )
    tokens = torch.randn(1, 4, 25)
    tokens[:, :, :4] = 0
    tokens[:, 0, 0] = 1
    tokens[:, 1:, 3] = 1
    tokens[:, :, 24] = 1
    return actor, ActorBatch(
        tokens,
        torch.tensor([[[1, 0, 1], [2, 0, 1], [3, 0, 1]]]),
        torch.tensor([[1, 2, 3]]),
        (((0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0)),),
    )


def _assert_nested_equal(first: object, second: object) -> None:
    if isinstance(first, torch.Tensor):
        assert isinstance(second, torch.Tensor)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    elif isinstance(first, dict):
        assert isinstance(second, dict) and first.keys() == second.keys()
        for key in first:
            _assert_nested_equal(first[key], second[key])
    elif isinstance(first, tuple | list):
        assert isinstance(second, type(first)) and len(first) == len(second)
        for a, b in zip(first, second, strict=True):
            _assert_nested_equal(a, b)
    else:
        assert first == second


def test_native_objective_reductions_and_analytic_gradient() -> None:
    """Positive, negative and tied returns match the equation with ties in mean."""
    scores = torch.zeros((3, 2), requires_grad=True)
    returns = torch.tensor([[62, 52], [60, 63], [59, 59]])
    expected = torch.tensor(
        [10 * math.log(2), 3 * math.log(2), 0.0], dtype=torch.float64
    )
    torch.testing.assert_close(
        actor_pairwise_loss(scores, returns, reduction="none"), expected
    )
    torch.testing.assert_close(
        actor_pairwise_loss(scores, returns, reduction="sum"), expected.sum()
    )
    loss = actor_pairwise_loss(scores, returns)
    torch.testing.assert_close(loss, expected.mean())
    loss.backward()
    torch.testing.assert_close(
        scores.grad, torch.tensor([[-5 / 3, 5 / 3], [0.5, -0.5], [0.0, 0.0]])
    )
    torch.testing.assert_close(
        actor_pairwise_loss(scores, returns, weighting="unit"),
        torch.tensor(2 * math.log(2) / 3, dtype=torch.float64),
    )
    torch.testing.assert_close(
        actor_pairwise_loss(scores.flip(-1), returns.flip(-1)), loss
    )


@pytest.mark.parametrize("weighting", ["gap", "unit"])
def test_exact_tie_zero_loss_and_gradient(weighting: GapWeighting) -> None:
    """A tie cannot move a logit, even when the predicted preference is extreme."""
    logits = torch.tensor([[1e30, -1e30]], requires_grad=True)
    loss = actor_pairwise_loss(logits, torch.tensor([[89, 89]]), weighting=weighting)
    assert loss.item() == 0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_int64_extremes_preserve_small_gaps_and_do_not_overflow() -> None:
    """Subtract integers before floating conversion, including neighboring int64s."""
    returns = torch.tensor([[2**63 - 1, 2**63 - 2], [2**63 - 1, -(2**63)]])
    loss = actor_pairwise_loss(torch.zeros((2, 2)), returns, reduction="none")
    torch.testing.assert_close(
        loss,
        torch.tensor([math.log(2), (2**64 - 1) * math.log(2)], dtype=torch.float64),
    )


def test_extreme_float32_margin_remains_finite_and_unobserved_logit_has_no_target() -> (
    None
):
    """Double precision avoids float32 overflow; only the selected outputs get labels."""
    all_logits = torch.tensor([[3e38, -3e38, 17.0]], requires_grad=True)
    loss = actor_pairwise_loss(all_logits[:, :2], torch.tensor([[0, 1000000]]))
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert torch.isfinite(all_logits.grad).all()
    assert all_logits.grad[0, 2] == 0
    assert all_logits.grad[0, 0] > 0 and all_logits.grad[0, 1] < 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_labels_and_logits_are_rejected(bad: float) -> None:
    """Malformed observations cannot silently create zero or nonfinite losses."""
    for logits, returns in (
        (torch.tensor([[bad, 0.0]]), torch.tensor([[1.0, 0.0]])),
        (torch.zeros((1, 2)), torch.tensor([[bad, 0.0]])),
    ):
        with pytest.raises(ValueError, match="finite"):
            actor_pairwise_loss(logits, returns)


def test_empty_loss_has_no_mean_and_unknown_options_fail() -> None:
    """Empty batches cannot supply a validation mean or invented training signal."""
    empty = torch.empty((0, 2))
    assert actor_pairwise_loss(empty, empty, reduction="sum") == 0
    assert actor_pairwise_loss(empty, empty, reduction="none").shape == (0,)
    with pytest.raises(ValueError, match="empty"):
        actor_pairwise_loss(empty, empty)
    with pytest.raises(ValueError, match="Unknown"):
        actor_pairwise_loss(
            torch.zeros((1, 2)),
            torch.ones((1, 2)),
            weighting=cast("GapWeighting", "unknown"),
        )
    with pytest.raises(ValueError, match="Unknown"):
        actor_pairwise_loss(
            torch.zeros((1, 2)),
            torch.ones((1, 2)),
            reduction=cast("LossReduction", "unknown"),
        )


def test_adam_excludes_value_head_and_ties_preserve_nonzero_moments() -> None:
    """Skip the whole optimizer step, even with momentum and weight decay present."""
    actor, batch = _fixture()
    evaluator = build_morpion_regressor(actor.args)
    evaluator_before = copy.deepcopy(evaluator.state_dict())
    scalar_before = copy.deepcopy(actor.encoder.value_head.state_dict())
    optimizer = make_actor_optimizer(actor)
    optimizer.param_groups[0]["weight_decay"] = 0.1
    pair = torch.tensor([[0, 1]])
    first = train_actor_pair_batch(
        actor, optimizer, batch, pair, torch.tensor([[62, 52]])
    )
    assert first.optimizer_stepped and optimizer.state
    assert all(p not in optimizer.state for p in actor.encoder.value_head.parameters())
    actor_before = copy.deepcopy(actor.state_dict())
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    tied = train_actor_pair_batch(
        actor, optimizer, batch, pair, torch.tensor([[59, 59]])
    )
    assert tied.loss == 0 and not tied.optimizer_stepped
    _assert_nested_equal(actor.state_dict(), actor_before)
    _assert_nested_equal(optimizer.state_dict(), optimizer_before)
    _assert_nested_equal(actor.encoder.value_head.state_dict(), scalar_before)
    _assert_nested_equal(evaluator.state_dict(), evaluator_before)
    evaluator_storage = {p.data_ptr() for p in evaluator.parameters()}
    assert not evaluator_storage & {p.data_ptr() for p in actor.parameters()}


def test_serialized_weights_and_adam_resume_independently() -> None:
    """Strict CPU round-trip retains moments and produces the same next update."""
    actor, batch = _fixture()
    optimizer = make_actor_optimizer(actor)
    pair, returns = torch.tensor([[0, 1]]), torch.tensor([[62, 52]])
    train_actor_pair_batch(actor, optimizer, batch, pair, returns)
    buffer = io.BytesIO()
    torch.save({"actor": actor.state_dict(), "adam": optimizer.state_dict()}, buffer)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)
    restored = MorpionTransformerActor(actor.args)
    restored.load_state_dict(saved["actor"], strict=True)
    restored_optimizer = make_actor_optimizer(restored)
    restored_optimizer.load_state_dict(saved["adam"])
    for first, second in zip(actor.parameters(), restored.parameters(), strict=True):
        assert first.data_ptr() != second.data_ptr()
    for first, second in zip(
        optimizer.state.values(), restored_optimizer.state.values(), strict=True
    ):
        assert first["exp_avg"].data_ptr() != second["exp_avg"].data_ptr()
    first_step = train_actor_pair_batch(actor, optimizer, batch, pair, returns)
    next_step = train_actor_pair_batch(
        restored, restored_optimizer, batch, pair, returns
    )
    assert first_step == next_step
    _assert_nested_equal(actor.state_dict(), restored.state_dict())
    _assert_nested_equal(optimizer.state_dict(), restored_optimizer.state_dict())


@pytest.mark.parametrize("pair", [[[0, 0]], [[0, 3]], [[-1, 1]]])
def test_invalid_pair_indices_do_not_step(pair: list[list[int]]) -> None:
    """Repeated or out-of-range selected actions fail before optimizer mutation."""
    actor, batch = _fixture()
    optimizer = make_actor_optimizer(actor)
    with pytest.raises(ValueError, match="Actor pair"):
        train_actor_pair_batch(
            actor, optimizer, batch, torch.tensor(pair), torch.tensor([[62, 52]])
        )
    assert not optimizer.state


def test_foreign_optimizer_and_unfrozen_scalar_head_are_rejected() -> None:
    """An evaluator/another actor's optimizer cannot be used accidentally."""
    actor, batch = _fixture()
    other, _ = _fixture()
    with pytest.raises(ValueError, match="optimizer"):
        train_actor_pair_batch(
            actor,
            make_actor_optimizer(other),
            batch,
            torch.tensor([[0, 1]]),
            torch.tensor([[62, 52]]),
        )
    actor.encoder.value_head.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        make_actor_optimizer(actor)


def test_padded_action_cannot_supply_a_pair_label() -> None:
    """An in-range padded slot must be rejected before the optimizer is touched."""
    actor, batch = _fixture()
    batch = replace(batch, move_indices=torch.tensor([[1, 2, -1]]))
    optimizer = make_actor_optimizer(actor)
    with pytest.raises(ValueError, match="distinct valid actions"):
        train_actor_pair_batch(
            actor, optimizer, batch, torch.tensor([[0, 2]]), torch.tensor([[62, 52]])
        )
    assert not optimizer.state
