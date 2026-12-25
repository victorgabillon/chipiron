"""Independent Morpion MOVE scoring through Coral's public entity encoder."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from coral.neural_networks.models.relation_biased_entity_token_transformer_value_net import (
    RelationBiasedEntityTokenTransformerValueNet,
)
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from chipiron.environments.morpion.players.evaluators.neural_networks.entity_relations import (
    MORPION_RELATION_BIASED_ENTITY_TOKEN_MODEL_KIND,
    MorpionRelationalEntityTokenConverter,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.entity_tokens import (
    MORPION_ENTITY_TOKEN_FEATURE_NAMES,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
    build_morpion_regressor,
    morpion_evaluator_v1_model_args,
)
from chipiron.environments.morpion.types import MorpionAction, MorpionDynamics

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
        MorpionRegressorArgs,
    )
    from chipiron.environments.morpion.types import MorpionState

REPRESENTATION = "morpion_actor_relational_v1"
ACTION_ORDER = "sorted_full_action_tuple_v1"
VALIDITY_INDEX = MORPION_ENTITY_TOKEN_FEATURE_NAMES.index("validity")
MOVE_FEATURE_INDEX = MORPION_ENTITY_TOKEN_FEATURE_NAMES.index("type_move")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class ActorPosition:
    """One complete legal inventory, aligned with original entity indices."""

    tokens: Tensor
    relations: Tensor
    actions: tuple[MorpionAction, ...]
    move_indices: Tensor


def prepare_actor_position(
    state: MorpionState,
    *,
    expected_actions: tuple[MorpionAction, ...] | None = None,
    max_tokens: int = 1536,
) -> ActorPosition:
    """Reuse v1 conversion, refusing capacity loss or an incomplete evidence set.

    For training, pass an authenticated ActorExample's canonical parent state
    and complete legal_actions. No return labels are manufactured here.
    """
    dynamics = MorpionDynamics()
    actions = tuple(sorted(dynamics.all_legal_actions(state)))
    if expected_actions is not None:
        _require(
            len(expected_actions) == len(set(expected_actions))
            and tuple(sorted(expected_actions)) == actions,
            "Actor evidence does not match the complete legal-action set",
        )
    layout, relational = MorpionRelationalEntityTokenConverter(
        dynamics=dynamics, max_tokens=max_tokens
    ).state_to_layout_and_tensors(state)
    _require(
        set(layout.move_index_by_action) == set(actions),
        "Actor token capacity lost legal actions; increase max_tokens explicitly",
    )
    indices = torch.tensor(
        [layout.move_index_by_action[action] for action in actions], dtype=torch.long
    )
    _require(
        len(set(indices.tolist())) == len(actions), "Actor MOVE indices are not unique"
    )
    _require(
        bool((layout.tensor[indices, VALIDITY_INDEX] > 0.5).all())
        and bool((layout.tensor[indices, MOVE_FEATURE_INDEX] > 0.5).all()),
        "Actor legal action does not reference a valid MOVE entity",
    )
    return ActorPosition(
        relational.token_tensor, relational.relation_triples, actions, indices
    )


@dataclass(frozen=True, slots=True)
class ActorBatch:
    """Tokens, zero-type relation padding and -1 action-index padding."""

    tokens: Tensor
    relations: Tensor
    move_indices: Tensor
    actions: tuple[tuple[MorpionAction, ...], ...]

    @property
    def action_mask(self) -> Tensor:
        """True denotes a real legal action; terminal rows are entirely false."""
        return self.move_indices >= 0

    def to(self, device: torch.device) -> ActorBatch:
        """Move tensor inputs together, retaining exact host-side action identities."""
        return ActorBatch(
            self.tokens.to(device),
            self.relations.to(device),
            self.move_indices.to(device),
            self.actions,
        )


def collate_actor_positions(positions: Sequence[ActorPosition]) -> ActorBatch:
    """Pad the three variable axes independently without regression targets."""
    _require(bool(positions), "Cannot collate an empty actor batch")
    return ActorBatch(
        pad_sequence([p.tokens for p in positions], batch_first=True),
        pad_sequence([p.relations for p in positions], batch_first=True),
        pad_sequence(
            [p.move_indices for p in positions], batch_first=True, padding_value=-1
        ),
        tuple(p.actions for p in positions),
    )


class MorpionTransformerActor(nn.Module):
    """A fresh v1 encoder plus one shared bias-free unconstrained MOVE projection.

    Architecture dimensions/capacity may be explicit; representation extensions
    and value-target transforms are outside the initial actor contract. The
    unused scalar value_head is retained for strict encoder state compatibility
    but frozen and excluded from actor optimization.
    """

    def __init__(self, args: MorpionRegressorArgs | None = None) -> None:
        """Use the existing model factory; never attach an evaluator instance."""
        super().__init__()
        self.args = args or morpion_evaluator_v1_model_args()
        _require(
            self.args.model_kind == MORPION_RELATION_BIASED_ENTITY_TOKEN_MODEL_KIND
            and self.args.legacy_graph_tokens is None
            and self.args.global_geometry_features == "none"
            and self.args.edge_token_mode == "drawn_only"
            and self.args.latent_window_move_features == "none"
            and not self.args.target_transform_enabled
            and not self.args.entity_output_tanh,
            "Actor requires the relational v1 representation without value transforms",
        )
        encoder = build_morpion_regressor(self.args).net
        _require(
            isinstance(encoder, RelationBiasedEntityTokenTransformerValueNet),
            "Actor model factory returned an incompatible encoder",
        )
        assert isinstance(encoder, RelationBiasedEntityTokenTransformerValueNet)
        self.encoder = encoder
        self.encoder.value_head.requires_grad_(False)
        self.move_head = nn.Linear(self.args.entity_d_model, 1, bias=False)

    def forward(
        self, tokens: Tensor, relations: Tensor, move_indices: Tensor
    ) -> Tensor:
        """Return [A] or [B,A] logits; padding is -inf and never a legal choice.

        MOVE indices use the original token frame, with no learned-value-token
        offset. Both unbatched and batched Coral conventions are preserved.
        """
        _require(
            tokens.ndim in (2, 3)
            and tokens.shape[-1] == self.args.entity_input_feature_dim
            and 0 < tokens.shape[-2] <= self.args.entity_max_tokens
            and move_indices.ndim == tokens.ndim - 1
            and move_indices.shape[:-1] == tokens.shape[:-2]
            and move_indices.dtype == torch.long
            and move_indices.device == tokens.device,
            "Actor MOVE indices must match token batch, device and integer shape",
        )
        _require(
            bool((move_indices >= -1).all())
            and bool((move_indices < tokens.shape[-2]).all()),
            "Actor MOVE index is outside the token sequence",
        )
        valid = move_indices >= 0
        safe = move_indices.clamp_min(0)
        valid_moves = (tokens[..., VALIDITY_INDEX] > 0.5) & (
            tokens[..., MOVE_FEATURE_INDEX] > 0.5
        )
        _require(
            bool((~valid | valid_moves.gather(-1, safe)).all()),
            "Actor action index references padding or a non-MOVE entity",
        )
        ordered = move_indices.sort(dim=-1).values
        _require(
            bool(
                ((ordered[..., 1:] < 0) | (ordered[..., 1:] != ordered[..., :-1])).all()
            ),
            "Actor MOVE indices are duplicated",
        )
        entities = self.encoder.encode_entities(tokens, relations)
        moves = entities.gather(
            -2, safe.unsqueeze(-1).expand(*safe.shape, entities.shape[-1])
        )
        logits: Tensor = self.move_head(moves).squeeze(-1)
        _require(bool(torch.isfinite(logits[valid]).all()), "Nonfinite actor logits")
        return logits.masked_fill(~valid, -torch.inf)


def actor_probabilities(
    logits: Tensor, action_mask: Tensor, *, temperature: float = 1.0
) -> Tensor:
    """Normalize legal logits only; zero-action rows return zeros, never NaNs."""
    _require(
        math.isfinite(temperature) and temperature > 0,
        "Actor temperature must be positive and finite",
    )
    _require(
        logits.ndim in (1, 2)
        and logits.is_floating_point()
        and action_mask.shape == logits.shape
        and action_mask.dtype == torch.bool
        and action_mask.device == logits.device,
        "Actor probability mask must match floating logits",
    )
    _require(
        bool(torch.isfinite(logits[action_mask]).all()), "Nonfinite legal actor logit"
    )
    scores = logits.to(torch.float64)
    if scores.shape[-1] == 0:
        return scores
    scores = scores.masked_fill(~action_mask, -torch.inf)
    scores = torch.where(action_mask.any(dim=-1, keepdim=True), scores, 0.0)
    # Subtract before dividing: tiny positive temperatures cannot create +inf.
    scores = (scores - scores.max(dim=-1, keepdim=True).values) / temperature
    return scores.softmax(dim=-1).masked_fill(~action_mask, 0.0)
