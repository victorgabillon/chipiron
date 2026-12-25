"""Single-owner offline actor training with durable latest/best acceptance."""

import fcntl
import json
import math
import random
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from chipiron.bootstrap.artifact_io import atomic_json
from chipiron.environments.morpion.bootstrap.derived.provenance import inside
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
    read_object,
    require,
    sync_directory,
)
from chipiron.environments.morpion.learning.actor_checkpoint import (
    ActorCheckpointRef,
    ActorCursor,
    actor_execution_identity,
    load_actor_checkpoint,
    save_actor_checkpoint,
)
from chipiron.environments.morpion.learning.actor_metrics import (
    ActorEvaluationInterruptedError,
    evaluate_actor,
    prepare_actor_examples,
    uniform_actor_baseline,
)
from chipiron.environments.morpion.learning.actor_model import MorpionTransformerActor
from chipiron.environments.morpion.learning.actor_objective import (
    make_actor_optimizer,
    train_actor_pair_batch,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from chipiron.environments.morpion.learning.actor_checkpoint import (
        ActorTrainingPlan,
    )
    from chipiron.environments.morpion.learning.actor_data import ActorDataset
    from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
        MorpionRegressorArgs,
    )

CONTRACT = "morpion_offline_actor_run_v1"


@dataclass(frozen=True, slots=True)
class ActorTrainingResult:
    """The accepted checkpoint cut, including actual steps and completed epochs."""

    output: Path
    latest: ActorCheckpointRef
    best: ActorCheckpointRef | None
    cursor: ActorCursor
    complete: bool
    invocation_batches: int


def _reference(root: Path, value: dict[str, Any]) -> ActorCheckpointRef:
    require(
        value["name"] == uuid.UUID(hex=value["name"]).hex,
        "Invalid actor checkpoint name",
    )
    return ActorCheckpointRef(
        inside(root, "checkpoints/" + value["name"]), value["sha256"]
    )


def _reference_dict(reference: ActorCheckpointRef) -> dict[str, str]:
    return {"name": reference.path.name, "sha256": reference.sha256}


def _run_manifest(
    dataset: ActorDataset,
    plan: ActorTrainingPlan,
    model_args: MorpionRegressorArgs,
    epochs: int,
    checkpoint_batches: int,
) -> dict[str, Any]:
    value = {
        "contract": CONTRACT,
        "dataset": dataset.manifest(),
        "dataset_identity": dataset.identity,
        "plan": asdict(plan),
        "model_args": asdict(model_args),
        "epochs": epochs,
        "checkpoint_batches": checkpoint_batches,
        "execution": actor_execution_identity(),
        "trainer_sources": {
            name: file_digest(Path(__file__).with_name(name + ".py"))
            for name in ("actor_metrics", "actor_training")
        },
        "selection": "minimum_completed_validation_loss_strict_improvement_v1",
    }
    normalized: dict[str, Any] = json.loads(
        json.dumps(value, sort_keys=True, allow_nan=False)
    )
    return normalized


def _accept(
    root: Path,
    head: dict[str, Any],
    actor: MorpionTransformerActor,
    optimizer: torch.optim.Adam,
    dataset: ActorDataset,
    plan: ActorTrainingPlan,
    cursor: ActorCursor,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    require(
        file_digest(inside(root, "run.json")) == head["run_sha256"],
        "Actor run manifest changed during training",
    )
    loss = None if report is None else float(report["loss"])
    if report is not None:
        json.dumps(report, allow_nan=False)
    reference = save_actor_checkpoint(
        root / "checkpoints" / uuid.uuid4().hex,
        actor,
        optimizer,
        dataset,
        plan,
        cursor,
        validation_loss=loss,
    )
    updated = {**head, "latest": _reference_dict(reference)}
    if report is not None:
        assert loss is not None
        report_path = root / "reports" / (reference.path.name + ".json")
        atomic_json(
            report_path,
            {
                "checkpoint": _reference_dict(reference),
                "epoch": cursor.epoch,
                "dataset_identity": dataset.identity,
                "metrics": report,
            },
        )
        updated["validation"] = {
            "name": report_path.name,
            "sha256": file_digest(report_path),
        }
        if head["best_loss"] is None or loss < head["best_loss"]:
            updated.update(
                best=_reference_dict(reference),
                best_loss=loss,
                best_validation=updated["validation"],
            )
    # This is the sole acceptance point. Propagate every write/fsync exception:
    # never retry an uncertain commit or adopt an orphan by scanning directories.
    atomic_json(root / "HEAD.json", updated)
    return updated


def _read_head(
    root: Path,
    dataset: ActorDataset,
    plan: ActorTrainingPlan,
    model_args: MorpionRegressorArgs,
) -> dict[str, Any]:
    head = read_object(inside(root, "HEAD.json"))
    require(
        head["contract"] == CONTRACT
        and head["run_sha256"] == file_digest(inside(root, "run.json")),
        "Actor acceptance does not match the run manifest",
    )
    require(
        file_digest(inside(root, "corpus_report.json")) == head["corpus_report_sha256"],
        "Actor corpus report changed",
    )
    for key in ("validation", "best_validation"):
        if head[key] is not None:
            record = head[key]
            path = inside(root, "reports/" + record["name"])
            require(
                file_digest(path) == record["sha256"], "Actor validation report changed"
            )
            report = read_object(path)
            require(
                report["dataset_identity"] == dataset.identity,
                "Actor report corpus changed",
            )
            if key == "best_validation":
                require(
                    report["checkpoint"] == head["best"]
                    and report["metrics"]["loss"] == head["best_loss"],
                    "Actor best report and checkpoint disagree",
                )
    if head["best"] is None:
        require(
            head["best_loss"] is None and head["best_validation"] is None,
            "Missing actor best checkpoint",
        )
    else:
        require(head["best_validation"] is not None, "Missing actor best validation")
        best = load_actor_checkpoint(
            _reference(root, head["best"]), dataset, plan, model_args, restore_rng=False
        )
        require(
            best.validation_loss == head["best_loss"],
            "Actor best weights/Adam/loss mismatch",
        )
    return head


def train_actor_offline(
    output: Path,
    dataset: ActorDataset,
    plan: ActorTrainingPlan,
    model_args: MorpionRegressorArgs,
    *,
    epochs: int,
    max_batches: int,
    max_seconds: float,
    checkpoint_batches: int = 32,
    resume: bool = False,
    stop_requested: Callable[[], bool] | None = None,
) -> ActorTrainingResult:
    """Train only on the supplied authenticated corpus in a separate caller-owned root.

    CPU strict_math must already be active. A new run requires a new directory;
    resume authenticates its manifest and explicit HEAD, never orphan directories.
    Caps apply to this invocation, including tie batches. Stop/deadline checks occur
    between training and validation batches; one in-flight batch may finish. An
    external owner wrapper supplies any hard process/time/disk cap. The fixed epoch
    target and checkpoint cadence cannot change on resume. No scientific reader,
    experiment, environment or live policy is modified by this function.
    """
    dataset.require_training_ready()
    require(
        all(
            # Training bounds must exclude bool and integer subclasses.
            # pylint: disable-next=unidiomatic-typecheck
            type(n) is int and n > 0
            for n in (epochs, max_batches, checkpoint_batches)
        ),
        "Invalid actor training bounds",
    )
    require(math.isfinite(max_seconds) and max_seconds > 0, "Invalid actor time bound")
    deadline = time.monotonic() + max_seconds
    expected = _run_manifest(dataset, plan, model_args, epochs, checkpoint_batches)
    root = output.absolute()
    require(
        root.resolve() == root and not (root / ".actor.lock").is_symlink(),
        "Symlinked actor run path",
    )
    if not resume:
        root.mkdir(exist_ok=False)
        sync_directory(root.parent)
    # A stable inode protects this actor output only. Never unlink the lease.
    with (root / ".actor.lock").open("r+" if resume else "x+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            require(
                read_object(inside(root, "run.json")) == expected,
                "Actor run recipe/source/corpus changed",
            )
            head = _read_head(root, dataset, plan, model_args)
            restored = load_actor_checkpoint(
                _reference(root, head["latest"]), dataset, plan, model_args
            )
            actor, optimizer, cursor = (
                restored.actor,
                restored.optimizer,
                restored.cursor,
            )
            require(
                cursor.epoch < epochs
                or (cursor.epoch == epochs and cursor.next_index == 0),
                "Actor cursor exceeds epoch target",
            )
        else:
            (root / "checkpoints").mkdir()
            (root / "reports").mkdir()
            atomic_json(root / "run.json", expected)
            atomic_json(
                root / "corpus_report.json",
                {
                    "dataset_identity": dataset.identity,
                    "raw": dataset.diagnostics(),
                    "validation_uniform_baseline": uniform_actor_baseline(
                        dataset.validation, weighting=plan.weighting
                    ),
                    "heuristic_baseline": "unavailable: no identified scorer supplied",
                    "evaluator_baseline": "unavailable: no identified scorer supplied",
                },
            )
            random.seed(plan.seed)
            np.random.seed(plan.seed)
            torch.manual_seed(plan.seed)
            actor = MorpionTransformerActor(model_args)
            optimizer = make_actor_optimizer(actor, learning_rate=plan.learning_rate)
            cursor = ActorCursor()
            head = _accept(
                root,
                {
                    "contract": CONTRACT,
                    "run_sha256": file_digest(root / "run.json"),
                    "corpus_report_sha256": file_digest(root / "corpus_report.json"),
                    "latest": None,
                    "best": None,
                    "best_loss": None,
                    "validation": None,
                    "best_validation": None,
                },
                actor,
                optimizer,
                dataset,
                plan,
                cursor,
            )
        actor.train()
        accepted_cursor = cursor
        batches = 0
        ordered_epoch = -1
        order: tuple[int, ...] = ()

        def stopped() -> bool:
            return time.monotonic() >= deadline or (
                stop_requested is not None and stop_requested()
            )

        while cursor.epoch < epochs and not stopped():
            if cursor.next_index == len(dataset.train):
                try:
                    report = evaluate_actor(
                        actor,
                        dataset.validation,
                        batch_size=plan.batch_size,
                        weighting=plan.weighting,
                        stop_requested=stopped,
                    )
                except ActorEvaluationInterruptedError:
                    break
                cursor = replace(cursor, epoch=cursor.epoch + 1, next_index=0)
                head = _accept(
                    root, head, actor, optimizer, dataset, plan, cursor, report
                )
                accepted_cursor = cursor
                continue
            if batches >= max_batches:
                break
            if ordered_epoch != cursor.epoch:
                order = plan.epoch_indices(len(dataset.train), cursor.epoch)
                ordered_epoch = cursor.epoch
            indices = order[cursor.next_index : cursor.next_index + plan.batch_size]
            selected = [dataset.train[i] for i in indices]
            batch, pairs, returns = prepare_actor_examples(
                selected, max_tokens=model_args.entity_max_tokens
            )
            step = train_actor_pair_batch(
                actor, optimizer, batch, pairs, returns, weighting=plan.weighting
            )
            batches += 1
            cursor = replace(
                cursor,
                next_index=cursor.next_index + len(indices),
                optimizer_steps=cursor.optimizer_steps + int(step.optimizer_stepped),
                skipped_batches=cursor.skipped_batches
                + int(not step.optimizer_stepped),
            )
            total_batches = cursor.optimizer_steps + cursor.skipped_batches
            if total_batches % checkpoint_batches == 0 and cursor.next_index < len(
                dataset.train
            ):
                head = _accept(root, head, actor, optimizer, dataset, plan, cursor)
                accepted_cursor = cursor
        if cursor != accepted_cursor:
            head = _accept(root, head, actor, optimizer, dataset, plan, cursor)
        return ActorTrainingResult(
            root,
            _reference(root, head["latest"]),
            None if head["best"] is None else _reference(root, head["best"]),
            cursor,
            cursor.epoch == epochs,
            batches,
        )
