"""Achieved-return pairwise loss and an actor-only Adam update boundary."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from torch.nn import functional

from chipiron.learning.optimization import backward_and_step

if TYPE_CHECKING:
    from torch import Tensor

    from chipiron.environments.morpion.learning.actor_model import (
        ActorBatch,
        MorpionTransformerActor,
    )

type GapWeighting = Literal["gap", "unit"]
type LossReduction = Literal["none", "sum", "mean"]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def actor_pairwise_loss(
    pair_logits: Tensor,
    returns: Tensor,
    *,
    weighting: GapWeighting = "gap",
    reduction: LossReduction = "mean",
) -> Tensor:
    """Compute |Ra-Rb| * softplus(-sign(Ra-Rb)*(za-zb)) in float64.

    Mean divides by all completed pairs, including ties. Ties have exact zero
    loss and gradient in both weighting modes. Integer returns are subtracted
    as Python integers before conversion, avoiding int64 overflow and loss of
    a small gap between large integers. Return tensors are labels, not targets
    learned through autograd. No logits for unobserved actions enter this loss.
    """
    _require(
        pair_logits.ndim >= 1
        and pair_logits.shape[-1] == 2
        and returns.shape == pair_logits.shape
        and pair_logits.is_floating_point()
        and returns.dtype != torch.bool
        and not returns.is_complex()
        and not returns.requires_grad,
        "Actor loss requires floating logit pairs and matching achieved-return labels",
    )
    _require(
        bool(torch.isfinite(pair_logits).all()) and bool(torch.isfinite(returns).all()),
        "Actor pair logits and returns must be finite",
    )
    _require(weighting in ("gap", "unit"), "Unknown actor gap weighting")
    _require(reduction in ("none", "sum", "mean"), "Unknown actor loss reduction")
    deltas = [a - b for a, b in returns.detach().cpu().reshape(-1, 2).tolist()]
    delta = torch.tensor(
        deltas, dtype=torch.float64, device=pair_logits.device
    ).reshape(returns.shape[:-1])
    scores = pair_logits.to(torch.float64)
    margin = scores[..., 0] - scores[..., 1]
    _require(
        bool(torch.isfinite(delta).all()) and bool(torch.isfinite(margin).all()),
        "Actor return gap or logit margin exceeds float64 range",
    )
    weights = delta.abs() if weighting == "gap" else (delta != 0).to(torch.float64)
    losses = weights * functional.softplus(-delta.sign() * margin)
    _require(bool(torch.isfinite(losses).all()), "Actor weighted loss is nonfinite")
    if reduction == "none":
        return losses
    if reduction == "sum":
        reduced = losses.sum()
    else:
        _require(losses.numel() > 0, "Cannot average an empty actor pair batch")
        reduced = (losses / losses.numel()).sum()
    _require(bool(torch.isfinite(reduced)), "Actor reduced loss is nonfinite")
    return reduced


def make_actor_optimizer(
    actor: MorpionTransformerActor, *, learning_rate: float = 0.001
) -> torch.optim.Adam:
    """Create fresh Adam state for independent actor parameters, never value_head."""
    _require(
        math.isfinite(learning_rate) and learning_rate > 0,
        "Actor learning rate must be positive and finite",
    )
    _require(
        not any(p.requires_grad for p in actor.encoder.value_head.parameters()),
        "Unused actor scalar value head must remain frozen",
    )
    return torch.optim.Adam(
        [p for p in actor.parameters() if p.requires_grad], lr=learning_rate
    )


@dataclass(frozen=True, slots=True)
class ActorStep:
    """One batch result; skipped ties are not counted as optimizer updates."""

    loss: float
    optimizer_stepped: bool


def train_actor_pair_batch(
    actor: MorpionTransformerActor,
    optimizer: torch.optim.Adam,
    batch: ActorBatch,
    pair_indices: Tensor,
    returns: Tensor,
    *,
    weighting: GapWeighting = "gap",
) -> ActorStep:
    """Update only on non-ties; caller owns mode, ordering, RNG and persistence."""
    expected = {id(p) for p in actor.parameters() if p.requires_grad}
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    _require(
        set(actual) == expected
        and len(actual) == len(expected)
        and not any(p.requires_grad for p in actor.encoder.value_head.parameters()),
        "Actor optimizer must own exactly its trainable parameters",
    )
    _require(
        pair_indices.shape == (batch.tokens.shape[0], 2)
        and pair_indices.dtype == torch.long
        and pair_indices.device == batch.tokens.device
        and bool((pair_indices >= 0).all())
        and bool((pair_indices < batch.move_indices.shape[-1]).all()),
        "Actor pair indices are outside the legal-action batch",
    )
    _require(
        bool(batch.action_mask.gather(1, pair_indices).all())
        and bool((pair_indices[:, 0] != pair_indices[:, 1]).all()),
        "Actor pair must select two distinct valid actions",
    )
    logits = actor(batch.tokens, batch.relations, batch.move_indices)
    loss = actor_pairwise_loss(
        logits.gather(1, pair_indices), returns, weighting=weighting
    )
    optimizer.zero_grad(set_to_none=True)
    stepped = bool((returns[..., 0] != returns[..., 1]).any())
    if stepped:
        backward_and_step(loss, optimizer)
    return ActorStep(float(loss.detach()), stepped)
