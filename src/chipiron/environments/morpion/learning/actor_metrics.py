"""Complete-action batches and achieved-return validation for the offline actor."""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from chipiron.environments.morpion.bootstrap.generation_publication_io import require
from chipiron.environments.morpion.learning.actor_model import (
    actor_probabilities,
    collate_actor_positions,
    prepare_actor_position,
)
from chipiron.environments.morpion.learning.actor_objective import actor_pairwise_loss
from chipiron.learning.supervised.index_schedule import index_batches

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from chipiron.environments.morpion.learning.actor_data import ActorExample
    from chipiron.environments.morpion.learning.actor_model import (
        ActorBatch,
        MorpionTransformerActor,
    )
    from chipiron.environments.morpion.learning.actor_objective import GapWeighting
    from chipiron.environments.morpion.types import MorpionAction


class ActorEvaluationInterruptedError(RuntimeError):
    """An incomplete validation must never select or certify a checkpoint."""


def prepare_actor_examples(
    examples: Sequence[ActorExample],
    *,
    max_tokens: int = 1536,
) -> tuple[ActorBatch, torch.Tensor, torch.Tensor]:
    """Reuse compact canonical replay and full legal mapping; labels stay native."""
    batch = collate_actor_positions([
        prepare_actor_position(
            example.parent_state(),
            expected_actions=example.legal_actions,
            max_tokens=max_tokens,
        )
        for example in examples
    ])
    pairs = torch.tensor([e.selected_indices for e in examples], dtype=torch.long)
    returns = torch.tensor(
        [(e.pair.return_a, e.pair.return_b) for e in examples], dtype=torch.int64
    )
    return batch, pairs, returns


@dataclass
class _PairTotals:
    """Accumulate pair means without dropping tied returns."""

    count: int = 0
    ties: int = 0
    correct: float = 0.0
    gap_correct: float = 0.0
    gaps: int = 0
    mean_loss: float = 0.0
    mean_regret: float = 0.0

    def add(self, loss: float, delta: int, margin: float) -> None:
        """Accumulate native pair outcomes without weighting the mean denominator."""
        self.count += 1
        gap = abs(delta)
        credit = 0.5 if margin == 0 else float((margin > 0) == (delta > 0))
        self.ties += delta == 0
        self.correct += credit if delta else 0
        self.gap_correct += gap * credit
        self.gaps += gap
        self.mean_loss += (loss - self.mean_loss) / self.count
        self.mean_regret += (gap * (1 - credit) - self.mean_regret) / self.count

    def report(self) -> dict[str, int | float | None]:
        """Expose undefined accuracies explicitly when every return is tied."""
        non_ties = self.count - self.ties
        return {
            "pairs": self.count,
            "ties": self.ties,
            "non_ties": non_ties,
            "loss": self.mean_loss if self.count else None,
            "pair_accuracy": self.correct / non_ties if non_ties else None,
            "gap_weighted_accuracy": self.gap_correct / self.gaps
            if self.gaps
            else None,
            "observed_pair_regret": self.mean_regret if self.count else None,
        }


def actor_metrics(
    predictions: Iterable[tuple[ActorExample, torch.Tensor]],
    *,
    weighting: GapWeighting = "gap",
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Stream full legal logits; report fair prediction ties and observed-pair regret.

    Return ties contribute zero loss/regret and stay in their means, but not in
    accuracy denominators. Unobserved actions have no invented return labels.
    Repeated measurements survive; a duplicated pair identity is an error.
    Coverage is over selected completed pairs; raw incomplete counts belong to
    ActorDataset.diagnostics(), before splitting or sampling.
    """
    require(weighting in ("gap", "unit"), "Unknown actor metric weighting")
    require(
        math.isfinite(temperature) and temperature > 0,
        "Invalid actor metric temperature",
    )
    totals = _PairTotals()
    by_gap: dict[int, _PairTotals] = defaultdict(_PairTotals)
    by_depth: dict[int, _PairTotals] = defaultdict(_PairTotals)
    parents: dict[
        str, tuple[tuple[MorpionAction, ...], set[MorpionAction], set[str]]
    ] = {}
    pair_ids: set[str] = set()
    entropy, spread = 0.0, 0.0
    for example, logits in predictions:
        pair = example.pair
        require(pair.pair_id not in pair_ids, "Duplicate actor metric pair identity")
        pair_ids.add(pair.pair_id)
        actions = example.legal_actions
        require(
            logits.ndim == 1
            and logits.shape[0] == len(actions)
            and logits.is_floating_point()
            and bool(torch.isfinite(logits).all()),
            "Actor metrics require finite logits for every legal action",
        )
        scores = logits.detach().to(device="cpu", dtype=torch.float64)
        selected = scores[list(example.selected_indices)]
        returns = torch.tensor([pair.return_a, pair.return_b], dtype=torch.int64)
        loss = float(actor_pairwise_loss(selected, returns, weighting=weighting))
        delta, margin = pair.return_a - pair.return_b, float(selected[0] - selected[1])
        for group in (
            totals,
            by_gap[abs(delta)],
            by_depth[pair.observation.parent_depth],
        ):
            group.add(loss, delta, margin)
        probabilities = actor_probabilities(
            scores, torch.ones_like(scores, dtype=torch.bool), temperature=temperature
        )
        positive = probabilities[probabilities > 0]
        row_entropy = float(-(positive * positive.log()).sum())
        row_spread = float(scores.max() - scores.min())
        require(
            math.isfinite(row_spread), "Actor legal-logit spread exceeds float64 range"
        )
        entropy += (row_entropy - entropy) / totals.count
        spread += (row_spread - spread) / totals.count
        identity = pair.parent.canonical_parent_id
        legal, compared, observations = parents.setdefault(
            identity, (actions, set(), set())
        )
        require(
            legal == actions, "Canonical actor parent has conflicting legal inventories"
        )
        compared.update(pair.canonical_actions)
        observations.add(pair.observation.observation_id)
    require(totals.count > 0, "Cannot report empty actor validation")
    coverage = {
        key: {
            "legal_actions": len(legal),
            "compared_actions": len(compared),
            "observations": len(observations),
        }
        for key, (legal, compared, observations) in sorted(parents.items())
    }
    return {
        "contract": "morpion_actor_metrics_v1",
        "weighting": weighting,
        "reduction": "mean_including_ties",
        "prediction_tie_credit": 0.5,
        "temperature": temperature,
        **totals.report(),
        "by_absolute_return_gap": {
            str(k): v.report() for k, v in sorted(by_gap.items())
        },
        "by_parent_depth": {str(k): v.report() for k, v in sorted(by_depth.items())},
        "mean_legal_entropy": entropy,
        "mean_legal_logit_spread": spread,
        "distinct_canonical_parents": len(parents),
        "parent_coverage": coverage,
        "distinct_observations": sum(len(v[2]) for v in parents.values()),
        "repeated_parent_observations": sum(len(v[2]) - 1 for v in parents.values()),
    }


def uniform_actor_baseline(
    examples: Sequence[ActorExample],
    *,
    weighting: GapWeighting = "gap",
) -> dict[str, Any]:
    """Report expected uniform ranking with fair ties and achieved return labels."""
    return actor_metrics(
        ((e, torch.zeros(len(e.legal_actions))) for e in examples), weighting=weighting
    )


def evaluate_actor(
    actor: MorpionTransformerActor,
    examples: Sequence[ActorExample],
    *,
    batch_size: int,
    weighting: GapWeighting = "gap",
    temperature: float = 1.0,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Evaluate complete legal sets in bounded batches, restoring the caller's mode."""
    require(
        # Evaluation batch sizes must exclude bool and integer subclasses.
        # pylint: disable-next=unidiomatic-typecheck
        type(batch_size) is int and batch_size > 0,
        "Invalid actor evaluation batch size",
    )
    require(
        all(p.device.type == "cpu" for p in actor.parameters()),
        "Actor evaluation v1 is CPU-only",
    )
    require(
        all(m.training == actor.training for m in actor.modules()),
        "Mixed actor evaluation modes",
    )

    def predictions() -> Iterator[tuple[ActorExample, torch.Tensor]]:
        for indices in index_batches(
            tuple(range(len(examples))), batch_size=batch_size
        ):
            if stop_requested is not None and stop_requested():
                raise ActorEvaluationInterruptedError
            selected = [examples[i] for i in indices]
            batch, _, _ = prepare_actor_examples(
                selected, max_tokens=actor.args.entity_max_tokens
            )
            logits = actor(batch.tokens, batch.relations, batch.move_indices)
            for example, row, actions in zip(
                selected, logits, batch.actions, strict=True
            ):
                yield example, row[: len(actions)]

    training = actor.training
    actor.eval()
    try:
        with torch.inference_mode():
            return actor_metrics(
                predictions(), weighting=weighting, temperature=temperature
            )
    finally:
        actor.train(training)
