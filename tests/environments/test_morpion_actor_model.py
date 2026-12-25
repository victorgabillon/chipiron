"""Small representation and public-encoder contracts; no scientific inference."""

from dataclasses import replace

import pytest
import torch
from atomheart.games.morpion import initial_state
from atomheart.games.morpion.dynamics import transform_action_rooted

from chipiron.environments.morpion.learning.actor_model import (
    ActorPosition,
    MorpionTransformerActor,
    actor_probabilities,
    collate_actor_positions,
    prepare_actor_position,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
    morpion_evaluator_v1_model_args,
)
from chipiron.environments.morpion.symmetry import transform_morpion_state
from chipiron.environments.morpion.types import MorpionDynamics, MorpionState


def _actor() -> MorpionTransformerActor:
    torch.manual_seed(19)
    return MorpionTransformerActor(
        replace(
            morpion_evaluator_v1_model_args(),
            entity_d_model=8,
            entity_n_head=2,
            entity_n_layer=1,
            entity_dim_feedforward=16,
        )
    )


def _position(action_count: int) -> ActorPosition:
    """Explicitly synthetic tokens for cheap shape and gradient tests."""
    tokens = torch.randn(action_count + 2, 25)
    tokens[:, :4] = 0
    tokens[0, 0] = tokens[1, 1] = 1
    tokens[2:, 3] = 1
    tokens[:, 24] = 1
    indices = torch.arange(2, action_count + 2)
    relations = torch.tensor(
        [(i, 0, 1) for i in indices.tolist()], dtype=torch.long
    ).reshape(-1, 3)
    return ActorPosition(
        tokens, relations, tuple((0, i, 0, 4) for i in range(action_count)), indices
    )


@pytest.mark.parametrize("symmetry", range(8))
def test_real_legal_inventory_survives_all_rooted_symmetries(symmetry: int) -> None:
    """Full action tuples map bijectively after an actual legal move and D4 change."""
    dynamics = MorpionDynamics()
    state = dynamics.wrap_atomheart_state(initial_state())
    state = dynamics.step(state, dynamics.all_legal_actions(state)[0]).next_state
    actions = dynamics.all_legal_actions(state)
    transformed = transform_morpion_state(state, symmetry)
    expected = tuple(sorted(transform_action_rooted(a, symmetry) for a in actions))
    prepared = prepare_actor_position(transformed, expected_actions=expected)
    assert prepared.actions == expected
    assert len(set(prepared.move_indices.tolist())) == len(expected)
    assert torch.all(prepared.tokens[prepared.move_indices, 3] == 1)
    assert torch.all(prepared.tokens[prepared.move_indices, 24] == 1)
    assert int(prepared.relations[:, :2].max()) < len(prepared.tokens)


def test_capacity_and_partial_or_duplicate_evidence_fail_closed() -> None:
    """Legacy evaluator truncation must never silently remove actor actions."""
    state = MorpionDynamics().wrap_atomheart_state(initial_state())
    complete = prepare_actor_position(state)
    with pytest.raises(ValueError, match="capacity lost"):
        prepare_actor_position(state, max_tokens=1)
    for wrong in (complete.actions[:-1], (*complete.actions, complete.actions[0])):
        with pytest.raises(ValueError, match="complete legal-action set"):
            prepare_actor_position(state, expected_actions=wrong)


def test_distinct_legal_actions_sharing_a_new_dot_keep_distinct_indices() -> None:
    """A coordinate-only action key would collapse these two legal windows."""
    state = MorpionState(
        points=frozenset({
            (-2, 0),
            (-1, 0),
            (1, 0),
            (2, 0),
            (0, -2),
            (0, -1),
            (0, 1),
            (0, 2),
        }),
        used_unit_segments=frozenset(),
        dir_usage_entries=(),
    )
    position = prepare_actor_position(state)
    actions = ((0, -2, 0, 2), (1, 0, -2, 2))
    a, b = [position.actions.index(action) for action in actions]
    assert position.move_indices[a] != position.move_indices[b]


@pytest.mark.parametrize("training", [True, False])
def test_original_entity_alignment_and_nonzero_relation_bias(training: bool) -> None:
    """The learned value token never offsets first/last MOVE representations."""
    actor = _actor().train(training)
    position = _position(3)
    with torch.no_grad():
        actor.encoder.relation_bias.weight[1].copy_(torch.tensor([0.8, -0.5]))
    with torch.set_grad_enabled(training):
        logits = actor(position.tokens, position.relations, position.move_indices)
        entities = actor.encoder.encode_entities(position.tokens, position.relations)
        expected = actor.move_head(entities[position.move_indices]).squeeze(-1)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        if training:
            logits.square().sum().backward()
            assert actor.move_head.weight.grad is not None
            assert actor.encoder.input_projection.weight.grad is not None
            bias_grad = actor.encoder.relation_bias.weight.grad
            assert bias_grad is not None and bool((bias_grad[1] != 0).any())
            assert all(p.grad is None for p in actor.encoder.value_head.parameters())


def test_variable_actions_padding_and_entity_permutation() -> None:
    """Batch padding and consistent relation/index permutation preserve logits."""
    actor = _actor().eval()
    positions = [_position(n) for n in (0, 1, 4)]
    batch = collate_actor_positions(positions)
    assert batch.actions == tuple(p.actions for p in positions)
    assert batch.action_mask.sum(dim=1).tolist() == [0, 1, 4]
    with torch.no_grad():
        logits = actor(batch.tokens, batch.relations, batch.move_indices)
        for i, position in enumerate(positions):
            alone = actor(position.tokens, position.relations, position.move_indices)
            torch.testing.assert_close(logits[i, : len(position.actions)], alone)
        assert torch.isneginf(logits[~batch.action_mask]).all()
        probabilities = actor_probabilities(logits, batch.action_mask)
        torch.testing.assert_close(
            probabilities.sum(dim=1), torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
        )
        assert torch.isfinite(probabilities).all()
        position = positions[-1]
        permutation = torch.tensor([5, 0, 3, 1, 4, 2])
        inverse = permutation.argsort()
        relations = position.relations.clone()
        relations[:, :2] = inverse[relations[:, :2]]
        permuted = actor(
            position.tokens[permutation], relations, inverse[position.move_indices]
        )
        torch.testing.assert_close(permuted, logits[-1])


def test_all_terminal_batch_has_empty_policy() -> None:
    """No legal action means zero-width logits/probabilities, not a fake action."""
    actor = _actor().eval()
    batch = collate_actor_positions([_position(0), _position(0)])
    with torch.no_grad():
        logits = actor(batch.tokens, batch.relations, batch.move_indices)
    assert logits.shape == (2, 0)
    assert actor_probabilities(logits, batch.action_mask).shape == (2, 0)


@pytest.mark.parametrize("indices", [[0, 2], [2, 2], [-2, 2], [2, 99]])
def test_invalid_move_indices_are_rejected(indices: list[int]) -> None:
    """Non-MOVE, duplicate, malformed padding and out-of-range indices fail."""
    actor, position = _actor(), _position(2)
    with pytest.raises(ValueError, match="Actor"):
        actor(position.tokens, position.relations, torch.tensor(indices))


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan"), float("inf")])
def test_probability_temperature_must_be_finite_positive(temperature: float) -> None:
    """Invalid inference policy temperatures cannot create a distribution."""
    with pytest.raises(ValueError, match="temperature"):
        actor_probabilities(
            torch.zeros(2), torch.ones(2, dtype=torch.bool), temperature=temperature
        )


def test_extreme_temperature_and_padded_logits_are_safe() -> None:
    """Tiny temperatures keep the best action and ignore nonfinite padded slots."""
    probabilities = actor_probabilities(
        torch.tensor([1e30, -1e30, float("nan")]),
        torch.tensor([True, True, False]),
        temperature=1e-300,
    )
    torch.testing.assert_close(
        probabilities, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    )


def test_actor_owns_fresh_encoder_and_frozen_value_head() -> None:
    """Strict state loading copies values without sharing parameters or storage."""
    actor, restored = _actor(), _actor()
    restored.load_state_dict(actor.state_dict(), strict=True)
    assert actor.move_head.bias is None
    assert all(not p.requires_grad for p in actor.encoder.value_head.parameters())
    for first, second in zip(actor.parameters(), restored.parameters(), strict=True):
        assert first is not second and first.data_ptr() != second.data_ptr()
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_empty_collation_and_wrong_representation_are_rejected() -> None:
    """No implicit input or representation fallback is allowed."""
    with pytest.raises(ValueError, match="empty actor batch"):
        collate_actor_positions([])
    with pytest.raises(ValueError, match="representation"):
        MorpionTransformerActor(
            replace(morpion_evaluator_v1_model_args(), entity_output_tanh=True)
        )
