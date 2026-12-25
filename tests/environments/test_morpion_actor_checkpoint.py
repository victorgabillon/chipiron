"""Bounded synthetic recovery fixtures; no scientific corpus or search is used."""

import copy
import json
import random
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch

from chipiron.environments.morpion.bootstrap.action_comparisons import (
    CONTRACT,
    ActionComparisonChunk,
    ActionObservation,
    ActionOutcome,
    ParentEvidence,
    iter_action_pairs,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    file_digest,
)
from chipiron.environments.morpion.learning import actor_checkpoint
from chipiron.environments.morpion.learning.actor_checkpoint import (
    ActorCheckpointRef,
    ActorCursor,
    ActorTrainingPlan,
    load_actor_checkpoint,
    save_actor_checkpoint,
)
from chipiron.environments.morpion.learning.actor_data import (
    ActorDataSelection,
    ActorDataset,
    ActorExample,
)
from chipiron.environments.morpion.learning.actor_model import (
    ActorBatch,
    MorpionTransformerActor,
)
from chipiron.environments.morpion.learning.actor_objective import (
    make_actor_optimizer,
    train_actor_pair_batch,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
    load_morpion_model_bundle,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
    morpion_evaluator_v1_model_args,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    rng_state,
)
from chipiron.learning.torch_runtime import torch_execution_profile

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def preserve_rng() -> Iterator[None]:
    """Keep synthetic fixture initialization from changing other tests' RNGs."""
    python, numpy, torch_cpu = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    with torch_execution_profile("strict_math"):
        yield
    random.setstate(python)
    np.random.set_state(numpy)
    torch.set_rng_state(torch_cpu)


@pytest.fixture
def dataset() -> ActorDataset:
    """Use explicitly synthetic pair identities; no native state is reconstructed."""
    actions = ((0, 0, 0, 0), (1, 0, 0, 0))
    parents, observations = [], []
    for i in range(6):
        parent = ParentEvidence(
            f"anchor-{i}", (0, ()), f"synthetic-parent-{i}", 0, actions
        )
        parents.append(parent)
        outcomes = tuple(
            ActionOutcome(
                initial_action=action,
                initial_child_id=f"child-{j}",
                continuation_edges=(),
                endpoint_node_id=f"child-{j}",
                endpoint_depth=1,
                endpoint_moves=52 + j,
                endpoint_legal_action_count=0,
                endpoint_branch_count=0,
                stop_reason="terminal",
                reported_terminal=True,
                completed=True,
                continuation_executed=False,
            )
            for j, action in enumerate(actions)
        )
        observations.append(
            ActionObservation(
                observation_id=f"synthetic-{i}",
                generation=1,
                step=i,
                allocation_index=0,
                execution_identity=(("fixture", "synthetic"),),
                policy_identity=(),
                parent_node_id=f"parent-{i}",
                parent_depth=0,
                parent_anchor_id=parent.anchor_id,
                candidate_actions=actions,
                selected_actions=actions,
                requested_initial_count=2,
                initial_budget_exhausted=False,
                initial_children=(),
                outcomes=outcomes,
            )
        )
    chunk = ActionComparisonChunk(
        CONTRACT, "synthetic", (), tuple(parents), tuple(observations)
    )
    examples = tuple(
        ActorExample(pair, chunk.sha256, chunk.run_id, chunk.source_identity)
        for pair in iter_action_pairs((chunk,))
    )
    return ActorDataset(
        "synthetic-head",
        "b" * 64,
        (chunk,),
        ActorDataSelection(),
        examples[:4],
        examples[4:],
    )


@pytest.fixture
def actor() -> MorpionTransformerActor:
    """Small real Coral encoder with dropout to exercise exact RNG restoration."""
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    return MorpionTransformerActor(
        replace(
            morpion_evaluator_v1_model_args(),
            entity_d_model=8,
            entity_n_head=2,
            entity_n_layer=1,
            entity_dim_feedforward=16,
            entity_dropout_ratio=0.25,
        )
    )


def _batch() -> ActorBatch:
    tokens = torch.arange(100, dtype=torch.float32).reshape(1, 4, 25) / 100
    tokens[:, :, :4] = 0
    tokens[:, 0, 0] = 1
    tokens[:, 1:, 3] = 1
    tokens[:, :, 24] = 1
    tokens[:, :, 4:24] += random.random() + float(np.random.random())
    return ActorBatch(
        tokens,
        torch.tensor([[[1, 0, 1], [2, 0, 1], [3, 0, 1]]]),
        torch.tensor([[1, 2, 3]]),
        (((0, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0)),),
    )


def _equal(left: object, right: object) -> None:
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert isinstance(right, dict) and left.keys() == right.keys()
        for key in left:
            _equal(left[key], right[key])
    elif isinstance(left, list | tuple):
        assert type(right) is type(left) and len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _equal(a, b)
    else:
        assert left == right


def _save_initial(
    root: Path, actor: MorpionTransformerActor, dataset: ActorDataset
) -> ActorCheckpointRef:
    return save_actor_checkpoint(
        root / "checkpoint",
        actor,
        make_actor_optimizer(actor),
        dataset,
        ActorTrainingPlan(),
        ActorCursor(),
    )


def _rewrite(
    reference: ActorCheckpointRef,
    metadata: dict[str, Any],
    payload: dict[str, Any] | None = None,
) -> ActorCheckpointRef:
    """Resign deliberate fixture corruption to exercise semantic checks, not SHA only."""
    if payload is not None:
        torch.save(payload, reference.path / "state.pt")
        metadata["payload_sha256"] = file_digest(reference.path / "state.pt")
    (reference.path / "actor_checkpoint.json").write_text(json.dumps(metadata) + "\n")
    return replace(reference, sha256=artifact_digest(reference.path))


def test_dropout_resume_keeps_best_and_latest_adam_matched(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
) -> None:
    """A mid-epoch interruption reproduces subsequent losses, weights, moments and RNGs."""
    plan = ActorTrainingPlan(seed=7, batch_size=1)
    optimizer = make_actor_optimizer(actor)
    pair = torch.tensor([[0, 1]])
    train_actor_pair_batch(actor, optimizer, _batch(), pair, torch.tensor([[62, 52]]))
    assert not train_actor_pair_batch(
        actor, optimizer, _batch(), pair, torch.tensor([[59, 59]])
    ).optimizer_stepped
    cursor = ActorCursor(next_index=2, optimizer_steps=1, skipped_batches=1)
    best = save_actor_checkpoint(
        tmp_path / "best", actor, optimizer, dataset, plan, cursor, validation_loss=1.5
    )
    best_weights, best_adam = (
        copy.deepcopy(actor.state_dict()),
        copy.deepcopy(optimizer.state_dict()),
    )
    best_rng = rng_state(cuda=False)
    order = plan.epoch_indices(len(dataset.train), cursor.epoch)[cursor.next_index :]
    losses = [
        train_actor_pair_batch(
            actor, optimizer, _batch(), pair, torch.tensor([[52 + i, 62]])
        ).loss
        for i in order
    ]
    latest = save_actor_checkpoint(
        tmp_path / "latest",
        actor,
        optimizer,
        dataset,
        plan,
        ActorCursor(epoch=1, optimizer_steps=3, skipped_batches=1),
        validation_loss=2.0,
    )
    latest_rng = rng_state(cuda=False)
    restored = load_actor_checkpoint(best, dataset, plan, actor.args)
    assert (
        restored.cursor == cursor
        and restored.validation_loss == 1.5
        and restored.actor.training
    )
    assert rng_state(cuda=False) == best_rng
    _equal(restored.actor.state_dict(), best_weights)
    _equal(restored.optimizer.state_dict(), best_adam)
    assert not {p.data_ptr() for p in actor.parameters()} & {
        p.data_ptr() for p in restored.actor.parameters()
    }
    for first, second in zip(
        optimizer.state.values(), restored.optimizer.state.values(), strict=True
    ):
        assert first["exp_avg"].data_ptr() != second["exp_avg"].data_ptr()
    resumed_losses = [
        train_actor_pair_batch(
            restored.actor,
            restored.optimizer,
            _batch(),
            pair,
            torch.tensor([[52 + i, 62]]),
        ).loss
        for i in order
    ]
    assert resumed_losses == losses
    assert rng_state(cuda=False) == latest_rng
    _equal(restored.actor.state_dict(), actor.state_dict())
    _equal(restored.optimizer.state_dict(), optimizer.state_dict())
    retained = load_actor_checkpoint(
        latest, dataset, plan, actor.args, restore_rng=False
    )
    assert retained.cursor == ActorCursor(epoch=1, optimizer_steps=3, skipped_batches=1)
    assert retained.validation_loss == 2.0 and rng_state(cuda=False) == latest_rng
    _equal(retained.actor.state_dict(), actor.state_dict())
    _equal(retained.optimizer.state_dict(), optimizer.state_dict())


def test_inspection_is_rng_neutral_and_keeps_model_mode(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
) -> None:
    """Loading for inspection and deterministic scheduling do not reseed the process."""
    actor.eval()
    reference = _save_initial(tmp_path, actor, dataset)
    random.random()
    np.random.random()
    torch.rand(3)
    before = rng_state(cuda=False)
    restored = load_actor_checkpoint(
        reference, dataset, ActorTrainingPlan(), actor.args, restore_rng=False
    )
    assert not restored.actor.training and not restored.optimizer.state
    plan = ActorTrainingPlan(seed=29, batch_size=2)
    assert sorted(plan.epoch_indices(4, 7)) == list(range(4))
    assert plan.epoch_indices(4, 7) == plan.epoch_indices(4, 7)
    assert rng_state(cuda=False) == before
    with pytest.raises(FileNotFoundError):
        load_morpion_model_bundle(reference.path)


@pytest.mark.parametrize(
    "cursor",
    [
        ActorCursor(epoch=-1),
        ActorCursor(next_index=True),
        ActorCursor(next_index=5),
        ActorCursor(next_index=1),
        ActorCursor(next_index=2),
        ActorCursor(optimizer_steps=1),
    ],
)
def test_cursor_rejects_nonboundaries_and_wrong_counts(cursor: ActorCursor) -> None:
    """The resume offset must account for both performed and skipped batches."""
    with pytest.raises(ValueError, match="cursor"):
        cursor.validate(4, ActorTrainingPlan(batch_size=2))


@pytest.mark.parametrize(
    "changes",
    [
        {"seed": True},
        {"seed": -1},
        {"batch_size": 0},
        {"batch_size": 1.5},
        {"learning_rate": float("nan")},
        {"learning_rate": 0},
        {"weighting": "unknown"},
    ],
)
def test_invalid_training_recipe(changes: dict[str, Any]) -> None:
    """Reject recipes that would make ordering or optimization ambiguous."""
    with pytest.raises(ValueError):
        ActorTrainingPlan(**changes)


@pytest.mark.parametrize(
    "field", ["dataset", "plan", "model", "execution", "role", "rng", "binding"]
)
def test_restore_rejects_wrong_contract_without_changing_rng(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    field: str,
) -> None:
    """Valid bytes cannot authorize a different corpus, model, policy or RNG state."""
    reference = _save_initial(tmp_path, actor, dataset)
    metadata = json.loads((reference.path / "actor_checkpoint.json").read_text())
    plan, args = ActorTrainingPlan(), actor.args
    if field == "dataset":
        dataset = replace(dataset, train=dataset.train[::-1])
    elif field == "plan":
        plan = replace(plan, seed=3)
    elif field == "model":
        args = replace(args, entity_dropout_ratio=0)
    else:
        if field == "execution":
            metadata["execution"]["actor_source"]["actor_model"] = "0" * 64
        elif field == "role":
            metadata["role"] = "evaluator"
        elif field == "rng":
            metadata["rng"]["torch_cpu_hex"] = "01"
        elif field == "binding":
            metadata["optimizer_parameters"].reverse()
        reference = _rewrite(reference, metadata)
    before = rng_state(cuda=False)
    with pytest.raises((ValueError, RuntimeError)):
        load_actor_checkpoint(reference, dataset, plan, args)
    assert rng_state(cuda=False) == before


@pytest.mark.parametrize("damage", ["bytes", "missing", "extra", "symlink"])
def test_artifact_integrity_fails_closed(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    damage: str,
) -> None:
    """Pinned contents, file inventory and symlink rejection guard incomplete writes."""
    reference = _save_initial(tmp_path, actor, dataset)
    payload = reference.path / "state.pt"
    if damage == "bytes":
        with payload.open("ab") as stream:
            stream.write(b"corrupt")
    elif damage == "missing":
        payload.unlink()
    elif damage == "extra":
        (reference.path / "extra").write_text("unexpected")
        reference = replace(reference, sha256=artifact_digest(reference.path))
    else:
        payload.rename(tmp_path / "external.pt")
        payload.symlink_to(tmp_path / "external.pt")
    with pytest.raises(ValueError):
        load_actor_checkpoint(reference, dataset, ActorTrainingPlan(), actor.args)


@pytest.mark.parametrize(
    "damage", ["dtype", "negative", "ids", "head", "step", "foreign"]
)
def test_raw_adam_corruption_is_rejected_before_torch_normalizes_it(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    damage: str,
) -> None:
    """Incorrect moment types, bindings and counts cannot become apparently valid Adam."""
    # Explicit synthetic moments avoid extra optimizer updates in corruption tests.
    optimizer = make_actor_optimizer(actor)
    optimizer.state[actor.move_head.weight] = {
        "step": torch.tensor(1.0),
        "exp_avg": torch.zeros_like(actor.move_head.weight),
        "exp_avg_sq": torch.ones_like(actor.move_head.weight),
    }
    reference = save_actor_checkpoint(
        tmp_path / "checkpoint",
        actor,
        optimizer,
        dataset,
        ActorTrainingPlan(),
        ActorCursor(next_index=4, optimizer_steps=1),
    )
    metadata = json.loads((reference.path / "actor_checkpoint.json").read_text())
    payload = torch.load(reference.path / "state.pt", weights_only=True)
    state = next(iter(payload["adam"]["state"].values()))
    if damage == "dtype":
        state["exp_avg"] = state["exp_avg"].double()
    elif damage == "negative":
        state["exp_avg_sq"].fill_(-1)
    elif damage == "ids":
        payload["adam"]["param_groups"][0]["params"].reverse()
    elif damage == "head":
        payload["adam"]["state"].clear()
    elif damage == "step":
        state["step"].fill_(2)
    else:
        payload["adam"]["state"][99999] = copy.deepcopy(state)
    reference = _rewrite(reference, metadata, payload)
    before = rng_state(cuda=False)
    with pytest.raises(ValueError, match="Adam"):
        load_actor_checkpoint(reference, dataset, ActorTrainingPlan(), actor.args)
    assert rng_state(cuda=False) == before


@pytest.mark.parametrize("phase", ["before_rename", "after_rename"])
def test_uncertain_publication_is_never_retried_or_discovered(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Retain incomplete/orphan evidence and preserve the previously accepted reference."""
    accepted = _save_initial(tmp_path, actor, dataset)
    publish = actor_checkpoint.publish_directory_if_absent
    calls = []

    def interrupted(staging: Path, final: Path, root: Path) -> None:
        calls.append(final)
        if phase == "after_rename":
            publish(staging, final, root)
        raise OSError

    monkeypatch.setattr(actor_checkpoint, "publish_directory_if_absent", interrupted)
    with pytest.raises(OSError):
        save_actor_checkpoint(
            tmp_path / "unaccepted",
            actor,
            make_actor_optimizer(actor),
            dataset,
            ActorTrainingPlan(),
            ActorCursor(),
        )
    assert calls == [tmp_path / "unaccepted"]
    assert artifact_digest(accepted.path) == accepted.sha256
    assert (tmp_path / "unaccepted").exists() == (phase == "after_rename")
    assert bool(list(tmp_path.glob(".unaccepted.pending-*"))) == (
        phase == "before_rename"
    )
    restored = load_actor_checkpoint(accepted, dataset, ActorTrainingPlan(), actor.args)
    assert restored.reference == accepted
    with pytest.raises(ValueError, match="destination"):
        save_actor_checkpoint(
            accepted.path,
            actor,
            make_actor_optimizer(actor),
            dataset,
            ActorTrainingPlan(),
            ActorCursor(),
        )
    assert len(calls) == 1


@pytest.mark.parametrize(
    "change", ["ownership", "trainable", "nonfinite", "mode", "empty"]
)
def test_invalid_save_leaves_no_staging_or_final_artifact(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    change: str,
) -> None:
    """Fail cheap admission before any checkpoint directory or bytes are written."""
    optimizer = make_actor_optimizer(actor)
    if change == "ownership":
        optimizer = make_actor_optimizer(MorpionTransformerActor(actor.args))
    elif change == "trainable":
        actor.encoder.value_head.requires_grad_(True)
    elif change == "nonfinite":
        with torch.no_grad():
            actor.move_head.weight.fill_(float("nan"))
    elif change == "mode":
        actor.encoder.eval()
    else:
        dataset = replace(dataset, validation=())
    with pytest.raises(ValueError):
        save_actor_checkpoint(
            tmp_path / "rejected",
            actor,
            optimizer,
            dataset,
            ActorTrainingPlan(),
            ActorCursor(),
        )
    assert not list(tmp_path.iterdir())


def test_artifact_change_during_load_cannot_restore_rng(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second digest fences changes after the initial artifact authentication."""
    reference = _save_initial(tmp_path, actor, dataset)
    before = rng_state(cuda=False)
    original_load = torch.load

    def changed(*args: Any, **kwargs: Any) -> Any:
        payload = original_load(*args, **kwargs)
        (reference.path / "extra").write_text("changed during load")
        return payload

    monkeypatch.setattr(torch, "load", changed)
    with pytest.raises(ValueError, match="changed during restoration"):
        load_actor_checkpoint(reference, dataset, ActorTrainingPlan(), actor.args)
    assert rng_state(cuda=False) == before
