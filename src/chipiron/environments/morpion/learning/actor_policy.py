"""Offline actor scoring and explicit provenance for a future rollout adapter."""

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from atomheart.games.morpion.dynamics import transform_action_rooted

from chipiron.environments.morpion.bootstrap import action_comparisons
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
    object_digest,
    require,
)
from chipiron.environments.morpion.learning.actor_checkpoint import (
    actor_execution_identity,
    load_actor_checkpoint,
)
from chipiron.environments.morpion.learning.actor_model import (
    ACTION_ORDER,
    REPRESENTATION,
    actor_probabilities,
    prepare_actor_position,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    weights_digest,
)
from chipiron.environments.morpion.symmetry import transform_morpion_state
from chipiron.environments.morpion.types import MorpionAction, MorpionDynamics

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chipiron.environments.morpion.learning.actor_checkpoint import (
        ActorCheckpointRef,
        ActorTrainingPlan,
    )
    from chipiron.environments.morpion.learning.actor_data import ActorDataset
    from chipiron.environments.morpion.learning.actor_model import (
        MorpionTransformerActor,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
        MorpionRegressorArgs,
    )
    from chipiron.environments.morpion.types import MorpionState


@dataclass(frozen=True, slots=True)
class ActorInferenceConfig:
    """Normalize candidate logits, then mix an explicit uniform exploration mass."""

    temperature: float = 1.0
    uniform_mix: float = 0.0

    def __post_init__(self) -> None:
        """Reject nonfinite temperature and exploration outside the probability range."""
        require(
            math.isfinite(self.temperature) and self.temperature > 0,
            "Invalid actor policy temperature",
        )
        require(
            math.isfinite(self.uniform_mix) and 0 <= self.uniform_mix <= 1,
            "Invalid actor uniform exploration mass",
        )


@dataclass(frozen=True, slots=True)
class ActorDecision:
    """Aligned exact action keys, logits and probabilities; no action is sampled."""

    actions: tuple[MorpionAction, ...]
    logits: tuple[float, ...]
    probabilities: tuple[float, ...]
    model_identity: str
    inference_policy_identity: str
    checkpoint_sha256: str | None


class ActorPolicy:
    """Own a frozen independent CPU copy; never attach to a live selector here.

    Full legal MOVE context is encoded even when scoring a candidate subset.
    Probabilities normalize over that subset in sorted full-tuple order. Sampling,
    sampling RNG recovery and live publication remain the future adapter's job.
    """

    def __init__(
        self,
        actor: MorpionTransformerActor,
        config: ActorInferenceConfig | None = None,
    ) -> None:
        """Copy actor storage without consuming RNGs or changing the source model."""
        require(
            all(
                t.device.type == "cpu"
                and t.dtype == torch.float32
                and bool(torch.isfinite(t).all())
                for t in actor.state_dict().values()
            ),
            "Actor policy requires finite CPU float32 weights",
        )
        self._actor = copy.deepcopy(actor).eval().requires_grad_(False)
        self._config = config or ActorInferenceConfig()
        self._checkpoint_sha256: str | None = None
        self._model = {
            "contract": "morpion_actor_model_identity_v1",
            "weights_sha256": weights_digest(self._actor),
            "model_args": asdict(self._actor.args),
            "representation": REPRESENTATION,
            "action_order": ACTION_ORDER,
            "input_frame": "p2_canonical_parent_v1",
        }
        self._execution = actor_execution_identity()
        self._model_id = object_digest(self._model)
        self._policy = {
            "contract": "morpion_actor_inference_policy_v1",
            "model_identity": self._model_id,
            "config": asdict(self._config),
            "normalization": "requested_legal_subset_v1",
            "context": "complete_legal_inventory_v1",
            "action_order": ACTION_ORDER,
            "sampling": "external_rng_no_sampling_here",
            "execution": self._execution,
            "implementation_sha256": file_digest(Path(__file__)),
            "canonical_source_sha256": file_digest(Path(action_comparisons.__file__)),
        }
        self._policy_id = object_digest(self._policy)

    @classmethod
    def from_checkpoint(
        cls,
        reference: ActorCheckpointRef,
        dataset: ActorDataset,
        plan: ActorTrainingPlan,
        model_args: MorpionRegressorArgs,
        config: ActorInferenceConfig | None = None,
    ) -> ActorPolicy:
        """Reuse complete authenticated recovery without replacing process RNGs.

        The initial interface requires the checkpoint's corpus and recipe. It
        deliberately uses the existing recovery validator, including matching Adam,
        rather than introducing a second, weaker weights-only loader.
        """
        restored = load_actor_checkpoint(
            reference, dataset, plan, model_args, restore_rng=False
        )
        policy = cls(restored.actor, config)
        policy._checkpoint_sha256 = reference.sha256
        return policy

    def provenance(self) -> dict[str, Any]:
        """Return detached model, policy and optional authenticated artifact identities."""
        return copy.deepcopy({
            "model_identity": self._model_id,
            "inference_policy_identity": self._policy_id,
            "checkpoint_sha256": self._checkpoint_sha256,
            "model": self._model,
            "policy": self._policy,
        })

    def _require_unchanged(self) -> None:
        require(
            weights_digest(self._actor) == self._model["weights_sha256"]
            and asdict(self._actor.args) == self._model["model_args"]
            and asdict(self._config) == self._policy["config"]
            and actor_execution_identity() == self._execution
            and all(not module.training for module in self._actor.modules()),
            "Actor policy weights, architecture, mode or execution changed",
        )

    def __call__(
        self,
        state: MorpionState,
        candidate_actions: Sequence[MorpionAction] | None = None,
    ) -> ActorDecision:
        """Score exact legal keys without gradients, dropout, RNG use or live activation."""
        self._require_unchanged()
        # Match the evidence writer's orientation without duplicating its rule.
        symmetry = action_comparisons._canonical_transform(state)
        position = prepare_actor_position(
            transform_morpion_state(state, symmetry),
            max_tokens=self._actor.args.entity_max_tokens,
        )
        legal = tuple(sorted(MorpionDynamics().all_legal_actions(state)))
        canonical = {
            action: transform_action_rooted(action, symmetry) for action in legal
        }
        require(
            len(set(canonical.values())) == len(legal)
            and set(canonical.values()) == set(position.actions),
            "Actor canonical action mapping is not a complete bijection",
        )
        actions = (
            legal if candidate_actions is None else tuple(sorted(candidate_actions))
        )
        require(
            len(actions) == len(set(actions)) and set(actions) <= set(legal),
            "Actor candidates must be unique legal full action keys",
        )
        logits: tuple[float, ...] = ()
        probabilities: tuple[float, ...] = ()
        if actions:
            indices = [position.actions.index(canonical[action]) for action in actions]
            with torch.inference_mode():
                scores = self._actor(
                    position.tokens, position.relations, position.move_indices
                )[indices]
                distribution = actor_probabilities(
                    scores,
                    torch.ones_like(scores, dtype=torch.bool),
                    temperature=self._config.temperature,
                )
                distribution = (1 - self._config.uniform_mix) * distribution
                distribution += self._config.uniform_mix / len(actions)
                logits = tuple(scores.tolist())
                probabilities = tuple(distribution.tolist())
        self._require_unchanged()
        return ActorDecision(
            actions,
            logits,
            probabilities,
            self._model_id,
            self._policy_id,
            self._checkpoint_sha256,
        )
