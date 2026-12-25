"""Synthetic ranking reversal and independent evaluator-to-actor tensor copying."""

import copy
import json
import math
from typing import TYPE_CHECKING

import pytest
import torch

from chipiron.environments.morpion.learning.actor_objective import (
    actor_pairwise_loss,
    make_actor_optimizer,
    train_actor_pair_batch,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
    build_morpion_regressor,
)
from tests.environments.test_morpion_actor_checkpoint import (
    preserve_rng as preserve_rng,
)
from tests.environments.test_morpion_actor_objective import (
    _assert_nested_equal,
    _fixture,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("winner", [0, 1])
def test_learning_reverses_an_initially_incorrect_ranking(
    winner: int, tmp_path: Path
) -> None:
    """Force the wrong margin before Adam, then learn both preference directions."""
    actor, batch = _fixture()
    actor.train()  # The tiny fixture has zero dropout.
    sign = 1 if winner == 0 else -1
    pair = torch.tensor([[0, 1]])
    returns = torch.tensor([[53, 52] if winner == 0 else [52, 53]])
    with torch.no_grad():
        entities = actor.encoder.encode_entities(batch.tokens, batch.relations)
        difference = entities[0, 1] - entities[0, 2]
        norm_squared = difference.square().sum()
        assert norm_squared > 1e-6
        # z0-z1 = -sign: accuracy is necessarily zero, independent of random luck.
        actor.move_head.weight.copy_((-sign * difference / norm_squared)[None, :])
        before = actor(batch.tokens, batch.relations, batch.move_indices)[:, :2]
    initial_margin = sign * float(before[0, 0] - before[0, 1])
    assert initial_margin == pytest.approx(-1, abs=1e-5)
    initial_loss = float(actor_pairwise_loss(before, returns))
    scalar_before = copy.deepcopy(actor.encoder.value_head.state_dict())
    head_before = actor.move_head.weight.detach().clone()
    optimizer = make_actor_optimizer(actor, learning_rate=0.01)
    assert not optimizer.state
    for _ in range(32):
        step = train_actor_pair_batch(actor, optimizer, batch, pair, returns)
        assert step.optimizer_stepped and math.isfinite(step.loss)
    with torch.no_grad():
        after = actor(batch.tokens, batch.relations, batch.move_indices)[:, :2]
    final_margin = sign * float(after[0, 0] - after[0, 1])
    final_loss = float(actor_pairwise_loss(after, returns))
    assert math.isfinite(final_margin) and final_margin > 0
    assert final_loss < initial_loss / 4
    assert not torch.equal(actor.move_head.weight, head_before)
    assert all(p not in optimizer.state for p in actor.encoder.value_head.parameters())
    _assert_nested_equal(actor.encoder.value_head.state_dict(), scalar_before)
    (tmp_path / "reversal.json").write_text(
        json.dumps({
            "winner": winner,
            "initial_signed_margin": initial_margin,
            "final_signed_margin": final_margin,
            "initial_accuracy": 0,
            "final_accuracy": 1,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "synthetic_adam_steps": 32,
        })
        + "\n"
    )


def test_evaluator_tensor_copy_keeps_actor_head_and_optimizer_independent() -> None:
    """Exercise the existing copy API, without a new training initialization mode."""
    actor, batch = _fixture()
    evaluator = build_morpion_regressor(actor.args)
    evaluator_before = copy.deepcopy(evaluator.state_dict())
    head_before = copy.deepcopy(actor.move_head.state_dict())
    actor.encoder.load_state_dict(evaluator.net.state_dict(), strict=True, assign=False)
    _assert_nested_equal(actor.encoder.state_dict(), evaluator.net.state_dict())
    _assert_nested_equal(actor.move_head.state_dict(), head_before)
    assert not {p.data_ptr() for p in actor.parameters()} & {
        p.data_ptr() for p in evaluator.parameters()
    }
    assert all(not p.requires_grad for p in actor.encoder.value_head.parameters())
    optimizer = make_actor_optimizer(actor)
    assert not optimizer.state
    result = train_actor_pair_batch(
        actor, optimizer, batch, torch.tensor([[0, 1]]), torch.tensor([[53, 52]])
    )
    assert result.optimizer_stepped and optimizer.state
    assert all(p not in optimizer.state for p in actor.encoder.value_head.parameters())
    _assert_nested_equal(evaluator.state_dict(), evaluator_before)
