"""Synthetic metrics and offline trainer acceptance; no scientific data is trained."""

# Reuse qualified synthetic fixtures; the focused runner selects this file only.

import fcntl
import json
import math
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
from atomheart.games.morpion import MorpionStateCheckpointCodec, initial_state

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
)
from chipiron.environments.morpion.learning import actor_metrics as metrics_module
from chipiron.environments.morpion.learning import actor_training as training_module
from chipiron.environments.morpion.learning.actor_checkpoint import (
    ActorCheckpointRef,
    ActorCursor,
    ActorTrainingPlan,
    load_actor_checkpoint,
)
from chipiron.environments.morpion.learning.actor_metrics import (
    ActorEvaluationInterruptedError,
    actor_metrics,
    evaluate_actor,
    prepare_actor_examples,
    uniform_actor_baseline,
)
from chipiron.environments.morpion.learning.actor_model import (
    ActorPosition,
    collate_actor_positions,
)
from chipiron.environments.morpion.learning.actor_training import train_actor_offline
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    rng_state,
)
from chipiron.environments.morpion.types import MorpionDynamics
from tests.environments.test_morpion_actor_checkpoint import _equal
from tests.environments.test_morpion_actor_checkpoint import actor as actor
from tests.environments.test_morpion_actor_checkpoint import dataset as dataset
from tests.environments.test_morpion_actor_checkpoint import (
    preserve_rng as preserve_rng,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.action_comparisons import StateRef
    from chipiron.environments.morpion.learning.actor_data import (
        ActorDataset,
        ActorExample,
    )
    from chipiron.environments.morpion.learning.actor_model import (
        ActorBatch,
        MorpionTransformerActor,
    )


def _example(example: ActorExample, a: int, b: int, event: str) -> ActorExample:
    pair = example.pair
    return replace(
        example,
        pair=replace(
            pair,
            return_a=a,
            return_b=b,
            observation=replace(pair.observation, observation_id=event),
        ),
    )


@pytest.fixture
def synthetic_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use small deterministic synthetic tokens in trainer control/recovery fixtures."""

    def prepare(
        examples: Sequence[ActorExample], *, max_tokens: int = 1536
    ) -> tuple[ActorBatch, torch.Tensor, torch.Tensor]:
        assert max_tokens >= 3
        positions = []
        for example in examples:
            count = len(example.legal_actions)
            tokens = (
                torch.arange((count + 1) * 25, dtype=torch.float32).reshape(
                    count + 1, 25
                )
                / 100
            )
            tokens[:, :4] = 0
            tokens[0, 0] = 1
            tokens[1:, 3] = 1
            tokens[:, 24] = 1
            tokens[:, 4:24] += (
                int(example.pair.parent.canonical_parent_id.rsplit("-", 1)[1]) / 10
            )
            indices = torch.arange(1, count + 1)
            relations = torch.tensor([(i, 0, 1) for i in indices.tolist()])
            positions.append(
                ActorPosition(tokens, relations, example.legal_actions, indices)
            )
        return (
            collate_actor_positions(positions),
            torch.tensor([e.selected_indices for e in examples]),
            torch.tensor([(e.pair.return_a, e.pair.return_b) for e in examples]),
        )

    monkeypatch.setattr(metrics_module, "prepare_actor_examples", prepare)
    monkeypatch.setattr(training_module, "prepare_actor_examples", prepare)


def test_native_replay_batch_preserves_full_actions_and_return_order(
    dataset: ActorDataset,
) -> None:
    """Actual initial-board conversion wires first/last legal actions to native labels."""
    native = initial_state()
    state = MorpionDynamics().wrap_atomheart_state(native)
    legal = tuple(sorted(MorpionDynamics().all_legal_actions(state)))
    example = dataset.train[0]
    parent = replace(
        example.pair.parent,
        state_ref=cast(
            "StateRef", MorpionStateCheckpointCodec().dump_anchor_ref(native)
        ),
        legal_actions=legal,
    )
    example = replace(
        example,
        pair=replace(
            example.pair,
            parent=parent,
            action_a=legal[-1],
            action_b=legal[0],
            return_a=62,
            return_b=52,
        ),
    )
    batch, pairs, returns = prepare_actor_examples([example])
    assert batch.actions == (legal,) and pairs.tolist() == [[len(legal) - 1, 0]]
    assert returns.tolist() == [[62, 52]] and batch.action_mask.all()
    with pytest.raises(ValueError, match="capacity"):
        prepare_actor_examples([example], max_tokens=1)


def test_metrics_ties_gap_depth_and_repeated_parent_coverage(
    dataset: ActorDataset,
) -> None:
    """Accuracy excludes return ties while loss/regret means retain all three pairs."""
    a = _example(dataset.train[0], 62, 52, "a")
    b = _example(dataset.train[0], 60, 63, "b")
    c = _example(dataset.train[1], 59, 59, "c")
    b = replace(
        b, pair=replace(b.pair, observation=replace(b.pair.observation, parent_depth=4))
    )
    report = actor_metrics([
        (a, torch.tensor([2.0, 0.0])),
        (b, torch.ones(2)),
        (c, torch.tensor([20.0, -20.0])),
    ])
    assert report["loss"] == pytest.approx(
        (10 * math.log1p(math.exp(-2)) + 3 * math.log(2)) / 3
    )
    assert report["pair_accuracy"] == 0.75
    assert report["gap_weighted_accuracy"] == pytest.approx(11.5 / 13)
    assert report["observed_pair_regret"] == 0.5
    assert report["ties"] == 1 and report["non_ties"] == 2
    assert (
        report["distinct_canonical_parents"] == 2
        and report["distinct_observations"] == 3
    )
    assert report["repeated_parent_observations"] == 1
    assert report["by_absolute_return_gap"]["0"]["pair_accuracy"] is None
    assert report["by_parent_depth"]["4"]["pair_accuracy"] == 0.5
    assert report["parent_coverage"]["synthetic-parent-0"] == {
        "legal_actions": 2,
        "compared_actions": 2,
        "observations": 2,
    }


def test_uniform_all_ties_and_unobserved_actions(dataset: ActorDataset) -> None:
    """A legal but unobserved action changes entropy/coverage, never pair targets."""
    example = _example(dataset.train[0], 52, 62, "pair")
    parent = replace(
        example.pair.parent, legal_actions=(*example.legal_actions, (2, 0, 0, 0))
    )
    example = replace(example, pair=replace(example.pair, parent=parent))
    baseline = uniform_actor_baseline([example])
    assert baseline["loss"] == pytest.approx(10 * math.log(2))
    assert baseline["pair_accuracy"] == baseline["gap_weighted_accuracy"] == 0.5
    assert baseline["observed_pair_regret"] == 5
    assert baseline["mean_legal_entropy"] == pytest.approx(math.log(3))
    assert baseline["parent_coverage"]["synthetic-parent-0"]["compared_actions"] == 2
    shifted = actor_metrics([(example, torch.tensor([0.0, 0.0, 1000.0]))])
    assert shifted["loss"] == baseline["loss"] and shifted["observed_pair_regret"] == 5
    assert (
        shifted["mean_legal_entropy"] == 0
        and shifted["mean_legal_logit_spread"] == 1000
    )
    tied = uniform_actor_baseline([_example(example, 59, 59, "tie")])
    assert tied["loss"] == tied["observed_pair_regret"] == 0
    assert tied["pair_accuracy"] is tied["gap_weighted_accuracy"] is None


def test_metric_integer_gaps_and_unit_baseline(dataset: ActorDataset) -> None:
    """Adjacent large integer returns retain their one-point gap."""
    example = _example(dataset.train[0], 2**63 - 1, 2**63 - 2, "large")
    report = uniform_actor_baseline([example])
    assert report["observed_pair_regret"] == 0.5
    assert set(report["by_absolute_return_gap"]) == {"1"}
    example = _example(example, 62, 52, "unit")
    assert uniform_actor_baseline([example], weighting="unit")["loss"] == pytest.approx(
        math.log(2)
    )


@pytest.mark.parametrize(
    "bad", ["empty", "duplicate", "missing", "nan", "legal", "temperature"]
)
def test_invalid_metric_inputs_are_not_silently_counted(
    dataset: ActorDataset, bad: str
) -> None:
    """Reject omitted legal actions, duplicate pair IDs and conflicting parent evidence."""
    example = dataset.train[0]
    predictions = [(example, torch.zeros(2))]
    temperature = 1.0
    if bad == "empty":
        predictions = []
    elif bad == "duplicate":
        predictions *= 2
    elif bad == "missing":
        predictions = [(example, torch.zeros(1))]
    elif bad == "nan":
        predictions = [(example, torch.tensor([float("nan"), 0.0]))]
    elif bad == "legal":
        extra = _example(example, 52, 53, "new")
        extra = replace(
            extra,
            pair=replace(
                extra.pair,
                parent=replace(
                    extra.pair.parent,
                    legal_actions=(*extra.legal_actions, (2, 0, 0, 0)),
                ),
            ),
        )
        predictions.append((extra, torch.zeros(3)))
    else:
        temperature = 0
    with pytest.raises(ValueError):
        actor_metrics(predictions, temperature=temperature)


def test_evaluation_is_rng_neutral_and_restores_mode_on_cancel(
    actor: MorpionTransformerActor,
    dataset: ActorDataset,
    synthetic_batches: None,
) -> None:
    """Validation disables dropout, uses pair-weighted means and restores training mode."""
    before = rng_state(cuda=False)
    one = evaluate_actor(actor, dataset.validation, batch_size=1)
    two = evaluate_actor(actor, dataset.validation, batch_size=2)
    assert one["loss"] == pytest.approx(two["loss"], rel=1e-6)
    assert actor.training and rng_state(cuda=False) == before
    with pytest.raises(ActorEvaluationInterruptedError):
        evaluate_actor(
            actor, dataset.validation, batch_size=1, stop_requested=lambda: True
        )
    assert actor.training and rng_state(cuda=False) == before


def _fit(
    root: Path, dataset: ActorDataset, actor: MorpionTransformerActor, **options: Any
) -> Any:
    defaults = {"epochs": 2, "max_batches": 10, "max_seconds": 60, **options}
    return train_actor_offline(
        root, dataset, ActorTrainingPlan(seed=7, batch_size=2), actor.args, **defaults
    )


def _load(
    reference: ActorCheckpointRef, dataset: ActorDataset, actor: MorpionTransformerActor
) -> Any:
    return load_actor_checkpoint(
        reference,
        dataset,
        ActorTrainingPlan(seed=7, batch_size=2),
        actor.args,
        restore_rng=False,
    )


def test_trainer_interrupted_and_uninterrupted_cuts_match_exactly(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    synthetic_batches: None,
) -> None:
    """Two epochs across a mid-epoch restart retain identical dropout, schedule and Adam."""
    full = _fit(tmp_path / "full", dataset, actor)
    full_rng = rng_state(cuda=False)
    partial = _fit(tmp_path / "resumed", dataset, actor, max_batches=1)
    assert not partial.complete and partial.cursor == ActorCursor(
        next_index=2, optimizer_steps=1
    )
    resumed = _fit(partial.output, dataset, actor, resume=True)
    assert full.complete and resumed.complete and full.cursor == resumed.cursor
    assert full.cursor == ActorCursor(epoch=2, optimizer_steps=4)
    assert rng_state(cuda=False) == full_rng
    a, b = _load(full.latest, dataset, actor), _load(resumed.latest, dataset, actor)
    _equal(a.actor.state_dict(), b.actor.state_dict())
    _equal(a.optimizer.state_dict(), b.optimizer.state_dict())
    assert len(list((full.output / "checkpoints").iterdir())) == 3
    assert len(list((resumed.output / "checkpoints").iterdir())) == 4
    assert full.best is not None and resumed.best is not None
    _equal(
        _load(full.best, dataset, actor).optimizer.state_dict(),
        _load(resumed.best, dataset, actor).optimizer.state_dict(),
    )


def test_best_keeps_earlier_adam_and_rejects_modified_report(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    synthetic_batches: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Controlled validation regression keeps epoch one's complete state as best."""
    losses = iter((1.0, 2.0))
    monkeypatch.setattr(
        training_module,
        "evaluate_actor",
        lambda *_a, **_kw: {"loss": next(losses), "fixture": "synthetic"},
    )
    result = _fit(tmp_path / "run", dataset, actor)
    assert result.best is not None and result.best != result.latest
    best, latest = (
        _load(result.best, dataset, actor),
        _load(result.latest, dataset, actor),
    )
    assert best.cursor.optimizer_steps == 2 and latest.cursor.optimizer_steps == 4
    assert best.validation_loss == 1 and latest.validation_loss == 2
    assert float(best.optimizer.state[best.actor.move_head.weight]["step"]) == 2
    head = json.loads((result.output / "HEAD.json").read_text())
    (result.output / "reports" / head["best_validation"]["name"]).write_text("{}")
    with pytest.raises(ValueError, match="report changed"):
        _fit(result.output, dataset, actor, resume=True)


def test_all_ties_skip_updates_and_keep_empty_adam(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    synthetic_batches: None,
) -> None:
    """Completed tie batches advance the cursor without Adam steps or weight changes."""
    dataset = replace(
        dataset,
        train=tuple(
            _example(e, 59, 59, e.pair.observation.observation_id)
            for e in dataset.train
        ),
    )
    result = _fit(tmp_path / "run", dataset, actor, epochs=1)
    assert result.cursor == ActorCursor(epoch=1, skipped_batches=2)
    restored = _load(result.latest, dataset, actor)
    assert not restored.optimizer.state and result.complete
    cuts = list((result.output / "checkpoints").iterdir())
    initial = next(p for p in cuts if p != result.latest.path)
    _equal(
        torch.load(initial / "state.pt", weights_only=True)["actor"],
        restored.actor.state_dict(),
    )


def test_preexisting_stop_creates_only_initial_recovery_cut(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    synthetic_batches: None,
) -> None:
    """A stop before training consumes no batch and preserves an explicit resumable cut."""
    result = _fit(tmp_path / "run", dataset, actor, stop_requested=lambda: True)
    assert (
        result.cursor == ActorCursor() and not result.complete and result.best is None
    )
    assert result.invocation_batches == 0


def test_deadline_saves_the_completed_batch_without_starting_another(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    synthetic_batches: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One in-flight batch may finish; no subsequent batch gets a refreshed deadline."""
    now = [0.0]
    monkeypatch.setattr(
        training_module, "time", SimpleNamespace(monotonic=lambda: now[0])
    )
    original = training_module.train_actor_pair_batch

    def step(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        now[0] = 60.0
        return result

    monkeypatch.setattr(training_module, "train_actor_pair_batch", step)
    result = _fit(tmp_path / "run", dataset, actor)
    assert (
        result.invocation_batches == 1
        and result.cursor.next_index == 2
        and not result.complete
    )
    assert _load(result.latest, dataset, actor).cursor == result.cursor


def test_interrupted_validation_never_selects_partial_metrics(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    synthetic_batches: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation after a validation batch retains the pending epoch boundary."""
    cancelled = [False]
    original = metrics_module.prepare_actor_examples

    def prepare(examples: Sequence[ActorExample], **kwargs: Any) -> Any:
        batch = original(examples, **kwargs)
        if examples[0] in dataset.validation:
            cancelled[0] = True
        return batch

    monkeypatch.setattr(metrics_module, "prepare_actor_examples", prepare)
    # Three validation rows force a second evaluation batch at batch_size=2.
    extra = _example(dataset.validation[0], 52, 53, "extra-validation")
    dataset = replace(dataset, validation=(*dataset.validation, extra))
    result = _fit(
        tmp_path / "run", dataset, actor, epochs=1, stop_requested=lambda: cancelled[0]
    )
    assert result.cursor == ActorCursor(next_index=4, optimizer_steps=2)
    assert (
        result.best is None
        and not result.complete
        and not list((result.output / "reports").iterdir())
    )
    monkeypatch.setattr(metrics_module, "prepare_actor_examples", original)
    resumed = _fit(result.output, dataset, actor, epochs=1, resume=True)
    assert (
        resumed.complete
        and resumed.invocation_batches == 0
        and resumed.best is not None
    )


@pytest.mark.parametrize("phase", ["before", "after"])
def test_uncertain_head_publication_is_not_retried(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    synthetic_batches: None,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Only the on-disk HEAD is authority after a failed acceptance, never orphan order."""
    original = training_module.atomic_json
    calls = []

    def publish(path: Path, value: dict[str, Any]) -> None:
        if path.name == "HEAD.json":
            calls.append(value)
            if len(calls) == 2:
                if phase == "after":
                    original(path, value)
                raise OSError
        original(path, value)

    monkeypatch.setattr(training_module, "atomic_json", publish)
    root = tmp_path / "run"
    with pytest.raises(OSError):
        _fit(root, dataset, actor, max_batches=1)
    assert len(calls) == 2 and len(list((root / "checkpoints").iterdir())) == 2
    head = json.loads((root / "HEAD.json").read_text())
    ref = ActorCheckpointRef(
        root / "checkpoints" / head["latest"]["name"], head["latest"]["sha256"]
    )
    assert _load(ref, dataset, actor).cursor.optimizer_steps == (
        1 if phase == "after" else 0
    )


def test_report_failure_cannot_accept_epoch_or_best(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    synthetic_batches: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checkpoint without a completed report cannot acquire validation authority."""
    original = training_module.atomic_json

    def publish(path: Path, value: dict[str, Any]) -> None:
        if path.parent.name == "reports":
            raise OSError
        original(path, value)

    monkeypatch.setattr(training_module, "atomic_json", publish)
    root = tmp_path / "run"
    with pytest.raises(OSError):
        _fit(root, dataset, actor, epochs=1)
    head = json.loads((root / "HEAD.json").read_text())
    assert head["best"] is head["validation"] is None
    ref = ActorCheckpointRef(
        root / "checkpoints" / head["latest"]["name"], head["latest"]["sha256"]
    )
    assert _load(ref, dataset, actor).cursor == ActorCursor()


@pytest.mark.parametrize(
    "change", ["recipe", "corpus", "source", "corpus_report", "lock"]
)
def test_resume_rejects_changed_inputs_or_another_owner(
    tmp_path: Path,
    dataset: ActorDataset,
    actor: MorpionTransformerActor,
    synthetic_batches: None,
    change: str,
) -> None:
    """Resume does not overwrite accepted evidence or bypass ownership and identity gates."""
    result = _fit(tmp_path / "run", dataset, actor, stop_requested=lambda: True)
    before = file_digest(result.output / "HEAD.json")
    options = {"resume": True}
    if change == "recipe":
        options["checkpoint_batches"] = 1
    elif change == "corpus":
        dataset = replace(dataset, train=dataset.train[::-1])
    elif change == "source":
        path = result.output / "run.json"
        manifest = json.loads(path.read_text())
        manifest["trainer_sources"]["actor_training"] = "0" * 64
        path.write_text(json.dumps(manifest))
    elif change == "corpus_report":
        (result.output / "corpus_report.json").write_text("{}")
    if change == "lock":
        with (result.output / ".actor.lock").open("r+") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with pytest.raises(BlockingIOError):
                _fit(result.output, dataset, actor, **options)
    else:
        with pytest.raises(ValueError):
            _fit(result.output, dataset, actor, **options)
    assert file_digest(result.output / "HEAD.json") == before
