"""Opt-in immutable replay and synthetic learnability gates; owner execution only."""

import json
import math
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.learning import actor_metrics as metrics_module
from chipiron.environments.morpion.learning import actor_training as training_module
from chipiron.environments.morpion.learning.actor_checkpoint import (
    ActorCursor,
    ActorTrainingPlan,
    load_actor_checkpoint,
)
from chipiron.environments.morpion.learning.actor_data import (
    ActorDataSelection,
    load_actor_dataset,
)
from chipiron.environments.morpion.learning.actor_metrics import (
    evaluate_actor,
    prepare_actor_examples,
    uniform_actor_baseline,
)
from chipiron.environments.morpion.learning.actor_model import (
    ActorPosition,
    MorpionTransformerActor,
    collate_actor_positions,
)
from chipiron.environments.morpion.learning.actor_training import train_actor_offline
from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
    morpion_evaluator_v1_model_args,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    weights_digest,
)
from tests.environments.test_morpion_actor_checkpoint import _equal
from tests.environments.test_morpion_actor_checkpoint import dataset as dataset
from tests.environments.test_morpion_actor_checkpoint import (
    preserve_rng as preserve_rng,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from chipiron.environments.morpion.learning.actor_data import (
        ActorDataset,
        ActorExample,
    )
    from chipiron.environments.morpion.learning.actor_model import ActorBatch


def _report(value: dict[str, Any]) -> None:
    Path(os.environ["P3_ACTOR_REPORT"]).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )


@pytest.mark.skipif(
    "P3_ACTOR_HISTORICAL_MANIFEST" not in os.environ,
    reason="Owner-run gate requires pinned immutable diagnostic evidence",
)
def test_authenticated_historical_comparisons() -> None:
    """Recover original pairs and all legal MOVE indices without model inference."""
    manifest = json.loads(Path(os.environ["P3_ACTOR_HISTORICAL_MANIFEST"]).read_text())
    root = Path(manifest["workspace"])
    state_file = root / "run_state.json"
    assert file_digest(state_file) == manifest["state_sha256"]
    corpus = load_actor_dataset(
        root,
        load_bootstrap_run_state(state_file),
        selection=ActorDataSelection(validation_fraction=0.5, split_seed=0),
    )
    corpus.require_training_ready()
    assert corpus.head_id == manifest["head_id"]
    assert corpus.head_sha256 == manifest["head_sha256"]
    assert [c.sha256 for c in corpus.chunks] == manifest["chunk_sha256"]
    assert len(corpus.train) == 1 and len(corpus.validation) == 2
    train_parents = {e.pair.parent.canonical_parent_id for e in corpus.train}
    validation_parents = {e.pair.parent.canonical_parent_id for e in corpus.validation}
    assert train_parents.isdisjoint(validation_parents)
    assert train_parents == {manifest["expected_rows"][1]["canonical_parent_id"]}
    examples = sorted(
        (*corpus.train, *corpus.validation), key=lambda e: e.pair.observation.generation
    )
    batch, pairs, returns = prepare_actor_examples(examples)
    rows = []
    for row, example in enumerate(examples):
        pair, observation = example.pair, example.pair.observation
        count = len(example.legal_actions)
        assert batch.actions[row] == example.legal_actions
        assert batch.action_mask[row].sum().item() == count
        indices = batch.move_indices[row, :count]
        assert indices.unique().numel() == count
        assert bool((batch.tokens[row, indices, 3] == 1).all())
        assert bool((batch.tokens[row, indices, 24] == 1).all())
        assert pairs[row].tolist() == list(example.selected_indices)
        assert (
            tuple(batch.actions[row][i] for i in pairs[row]) == pair.canonical_actions
        )
        assert returns[row].tolist() == [pair.return_a, pair.return_b]
        assert observation.status == "complete"
        assert all(
            o.completed and o.stop_reason == "terminal" for o in observation.outcomes
        )
        rows.append({
            "observation_id": observation.observation_id,
            "generation": observation.generation,
            "parent_depth": observation.parent_depth,
            "canonical_parent_id": pair.parent.canonical_parent_id,
            "legal_actions": count,
            "selected_actions": observation.selected_actions,
            "returns": [pair.return_a, pair.return_b],
            "run_id": example.run_id,
            "source_identity": example.source_identity,
            "policy_identity": observation.policy_identity,
            "execution_identity": observation.execution_identity,
        })
    assert json.loads(json.dumps(rows)) == manifest["expected_rows"]
    baseline = uniform_actor_baseline(examples)
    assert baseline["pairs"] == 3 and baseline["distinct_canonical_parents"] == 3
    assert baseline["pair_accuracy"] == 0.5
    assert baseline["loss"] == pytest.approx(19 * math.log(2) / 3)
    assert baseline["observed_pair_regret"] == pytest.approx(19 / 6)
    assert file_digest(state_file) == manifest["state_sha256"]
    _report({
        "historical_optimizer_steps": 0,
        "learned_model_inference": False,
        "manifest": corpus.manifest(),
        "dataset_identity": corpus.identity,
        "raw": corpus.diagnostics(),
        "recovered": rows,
        "uniform_baseline": baseline,
    })


@pytest.mark.skipif(
    os.environ.get("P3_ACTOR_SYNTHETIC_OVERFIT") != "1",
    reason="Bounded synthetic optimization requires the owner-run readiness gate",
)
def test_synthetic_overfit_and_resume(
    dataset: ActorDataset, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Learn explicit synthetic preferences through the native trainer and recovery."""
    assert "P3_ACTOR_HISTORICAL_MANIFEST" not in os.environ

    def prepare(
        examples: Sequence[ActorExample], *, max_tokens: int = 1536
    ) -> tuple[ActorBatch, torch.Tensor, torch.Tensor]:
        assert max_tokens >= 3
        positions = []
        for example in examples:
            assert example.run_id == "synthetic" and len(example.legal_actions) == 2
            tokens = torch.zeros(3, 25)
            tokens[0, 0], tokens[1:, 3], tokens[:, 24] = 1, 1, 1
            tokens[1:, 4] = torch.tensor([-1.0, 1.0])
            tokens[:, 5] = (
                int(example.pair.parent.canonical_parent_id.rsplit("-", 1)[1]) / 10
            )
            positions.append(
                ActorPosition(
                    tokens,
                    torch.tensor([[1, 0, 1], [2, 0, 1]]),
                    example.legal_actions,
                    torch.tensor([1, 2]),
                )
            )
        return (
            collate_actor_positions(positions),
            torch.tensor([e.selected_indices for e in examples]),
            torch.tensor([(e.pair.return_a, e.pair.return_b) for e in examples]),
        )

    monkeypatch.setattr(metrics_module, "prepare_actor_examples", prepare)
    monkeypatch.setattr(training_module, "prepare_actor_examples", prepare)
    args = replace(
        morpion_evaluator_v1_model_args(),
        entity_d_model=8,
        entity_n_head=2,
        entity_n_layer=1,
        entity_dim_feedforward=16,
        entity_dropout_ratio=0,
    )
    plan = ActorTrainingPlan(seed=7, batch_size=1, learning_rate=0.01)
    torch.manual_seed(plan.seed)
    initial = MorpionTransformerActor(args)
    initial_train = evaluate_actor(initial, dataset.train, batch_size=1)
    initial_validation = evaluate_actor(initial, dataset.validation, batch_size=1)
    root = tmp_path / "synthetic-only"
    first = train_actor_offline(
        root, dataset, plan, args, epochs=40, max_batches=80, max_seconds=360
    )
    assert not first.complete and first.invocation_batches == 80
    assert first.cursor == ActorCursor(epoch=20, optimizer_steps=80)
    middle = load_actor_checkpoint(first.latest, dataset, plan, args, restore_rng=False)
    middle_digest = weights_digest(middle.actor)
    final = train_actor_offline(
        root,
        dataset,
        plan,
        args,
        epochs=40,
        max_batches=80,
        max_seconds=360,
        resume=True,
    )
    assert final.complete and final.invocation_batches == 80
    assert final.cursor == ActorCursor(epoch=40, optimizer_steps=160)
    restored = load_actor_checkpoint(
        final.latest, dataset, plan, args, restore_rng=False
    )
    again = load_actor_checkpoint(final.latest, dataset, plan, args, restore_rng=False)
    assert weights_digest(restored.actor) == weights_digest(again.actor)
    _equal(restored.optimizer.state_dict(), again.optimizer.state_dict())
    old = load_actor_checkpoint(first.latest, dataset, plan, args, restore_rng=False)
    assert weights_digest(old.actor) == middle_digest
    _equal(old.optimizer.state_dict(), middle.optimizer.state_dict())
    train = evaluate_actor(restored.actor, dataset.train, batch_size=1)
    validation = evaluate_actor(restored.actor, dataset.validation, batch_size=1)
    assert evaluate_actor(again.actor, dataset.validation, batch_size=1) == validation
    assert 0 < train["loss"] < 0.05 * initial_train["loss"]
    assert 0 < validation["loss"] < 0.05 * initial_validation["loss"]
    assert train["pair_accuracy"] == validation["pair_accuracy"] == 1
    _equal(
        initial.encoder.value_head.state_dict(),
        restored.actor.encoder.value_head.state_dict(),
    )
    assert not torch.equal(initial.move_head.weight, restored.actor.move_head.weight)
    assert any(
        not torch.equal(
            parameter, dict(restored.actor.encoder.named_parameters())[name]
        )
        for name, parameter in initial.encoder.named_parameters()
        if not name.startswith("value_head.")
    )
    excluded = {id(p) for p in restored.actor.encoder.value_head.parameters()}
    assert all(
        id(p) not in excluded
        for group in restored.optimizer.param_groups
        for p in group["params"]
    )
    assert final.best is not None
    best = load_actor_checkpoint(final.best, dataset, plan, args, restore_rng=False)
    assert (
        best.validation_loss is not None and best.validation_loss <= validation["loss"]
    )
    _report({
        "synthetic_optimizer_steps": final.cursor.optimizer_steps,
        "scientific_training_steps": 0,
        "dataset_identity": dataset.identity,
        "plan": asdict(plan),
        "initial_train": initial_train,
        "initial_validation": initial_validation,
        "final_train": train,
        "final_validation": validation,
        "uniform_baseline": uniform_actor_baseline(dataset.validation),
        "middle_checkpoint_sha256": first.latest.sha256,
        "final_checkpoint_sha256": final.latest.sha256,
        "best_checkpoint_sha256": final.best.sha256,
        "value_head_unchanged_and_excluded": True,
        "restoration_exact": True,
        "interpretation": "Synthetic learnability only; no scientific performance claim",
    })
