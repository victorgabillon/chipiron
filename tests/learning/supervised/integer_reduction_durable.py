"""One CPU Training result, owned by a test adapter, not a bootstrap framework.

Only accepted.json authorizes reuse. An abandoned attempt is never silently
accepted, overwritten or retrained. The artifact has no absolute source paths.
This witness uses a single local POSIX owner and the existing durability helpers.
"""

import copy
import fcntl
import hashlib
import inspect
import json
import logging
import random
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from learning.supervised.integer_reduction_support import make_model

from chipiron.bootstrap import result_reference
from chipiron.bootstrap.artifact_io import atomic_json, sync_checkpoint
from chipiron.bootstrap.attempts import Pending, Resolved, run_attempt
from chipiron.bootstrap.lifecycle import select_action
from chipiron.environments.integer_reduction.players.evaluators.integer_reduction_state_evaluator import (
    IntegerReductionStateEvaluator,
)
from chipiron.environments.integer_reduction.types import (
    IntegerReductionDynamics,
    IntegerReductionState,
)
from chipiron.learning.optimization import backward_and_step
from chipiron.learning.supervised import TensorSupervisedBatch, train_regression_batch
from chipiron.learning.supervised.cached import train_cached_epoch
from chipiron.learning.supervised.index_schedule import cached_index_schedule
from chipiron.learning.torch_runtime import (
    state_dict_on_cpu,
    torch_execution_profile_metadata,
    validate_torch_execution_profile,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from chipiron.bootstrap.lifecycle import RunMode

SCHEMA = "integer-reduction-training-witness-1"


class ArtifactError(ValueError):
    """An incomplete, foreign or damaged result cannot be reused."""


def require(condition: bool, message: str) -> None:
    """Keep persisted-state checks active under optimized Python as well."""
    if not condition:
        raise ArtifactError(message)


def digest(path: Path) -> str:
    """Hash the actual artifact bytes before deserialization."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_digest(value: dict[str, Any]) -> str:
    """Identify a complete canonical recipe without relying on a filename."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def recipe() -> dict[str, Any]:
    """Bind game, model, targets, split, kernels, dependencies and CPU execution."""
    sources = (
        run_attempt,
        train_cached_epoch,
        train_regression_batch,
        backward_and_step,
        cached_index_schedule,
        TensorSupervisedBatch,
        torch_execution_profile_metadata,
        atomic_json,
        result_reference.read_verified_result,
        make_model,
        IntegerReductionState,
        IntegerReductionStateEvaluator,
    )
    return {
        "schema": SCHEMA,
        "game": "integer_reduction",
        "states": [[8, 0], [4, 1], [2, 2], [1, 3]],
        "features": ["value", "steps"],
        "targets": "IntegerReductionStateEvaluator: negative steps",
        "model": "Coral MLP 2-4-1, ReLU hidden, linear output, float32",
        "optimizer": {"name": "Adam", "lr": 0.003},
        "loss": "MSELoss",
        "split": {"train": [0, 1, 2], "validation": [3]},
        "batch_size": 2,
        "epochs": 1,
        "torch_seed": 72,
        "shuffle_seed": 17,
        "continuation": "one batch: Python sample of train rows, Torch permutation",
        "device": "cpu",
        "python": list(sys.version_info[:3]),
        "dependencies": {
            name: version(name)
            for name in (
                "torch",
                "algorhino-coral",
                "algorhino-anemone",
                "atomheart",
                "valanga",
            )
        },
        "source_sha256": {
            obj.__module__: digest(Path(inspect.getfile(obj))) for obj in sources
        },
        "adapter_sha256": digest(Path(__file__)),
        "execution": torch_execution_profile_metadata(),
    }


def batch(indices: tuple[int, ...]) -> TensorSupervisedBatch:
    """Derive tiny real game states/targets; the artifact needs no Dataset path."""
    dynamics = IntegerReductionDynamics()
    states = [IntegerReductionState(8)]
    for _ in range(3):
        state = states[-1]
        states.append(
            dynamics.step(state, dynamics.action_from_name(state, "half")).next_state
        )
    chosen = [states[i] for i in indices]
    return TensorSupervisedBatch(
        input_tensor=torch.tensor(
            [[s.value, s.steps] for s in chosen], dtype=torch.float32
        ),
        target_tensor=torch.tensor(
            [[IntegerReductionStateEvaluator().evaluate(s).score] for s in chosen],
            dtype=torch.float32,
        ),
        is_batch=True,
    )


@dataclass
class TrainingResult:
    """Live CPU state associated with this candidate's weights and Adam slots."""

    model: torch.nn.Module
    optimizer: torch.optim.Adam
    steps: int
    metrics: dict[str, float | int]


@dataclass(frozen=True)
class PublishedTraining:
    """Pin the published descriptor while A keeps its live continuation control."""

    product: TrainingResult
    descriptor_sha256: str


def train() -> TrainingResult:
    """Perform the existing witness's one partial-batch epoch with shared kernels."""
    torch.manual_seed(72)
    random.seed(17)
    model = make_model().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    stats = train_cached_epoch(
        model=model,
        optimizer=optimizer,
        criterion=torch.nn.MSELoss(),
        batch_size=2,
        validation_fraction=0.0,
        validation_indices=frozenset({3}),
        shuffle=True,
        validation_seed=17,
        num_epochs=1,
        logger=logging.getLogger(__name__),
        explicit_split_policy="integer_fixture_holdout",
        row_count=4,
        batch_builder=batch,
        cache_mode="integer_tensor_cache",
        row_chunk_size=2,
        max_rows=None,
        epoch_index=0,
        progress_callback=None,
        device=torch.device("cpu"),
    )
    return TrainingResult(
        model,
        optimizer,
        stats.batch_count,
        {
            "loss": stats.loss,
            "train_count": stats.train_count,
            "validation_count": stats.validation_count,
            "batch_count": stats.batch_count,
        },
    )


def snapshot(result: TrainingResult) -> dict[str, Any]:
    """Copy all continuation state before the control mutates any Adam tensor."""
    return copy.deepcopy({
        "weights": state_dict_on_cpu(result.model),
        "adam": result.optimizer.state_dict(),
        "steps": result.steps,
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
        "metrics": result.metrics,
    })


def update_once(result: TrainingResult) -> None:
    """Use both restored RNG streams and the original shared batch update kernel."""
    indices = random.sample([0, 1, 2], 2)
    order = torch.randperm(2).tolist()
    result.model.train()
    train_regression_batch(
        model=result.model,
        optimizer=result.optimizer,
        criterion=torch.nn.MSELoss(),
        batch=batch(tuple(indices[i] for i in order)),
        device=torch.device("cpu"),
    )
    result.steps += 1


def read_mapping(path: Path) -> dict[str, Any]:
    """Require a real JSON mapping; absent or foreign evidence is not a cache miss."""
    require(
        path.is_file() and not path.is_symlink(),
        f"Missing or symlinked artifact: {path.name}",
    )
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"Invalid mapping: {path.name}")
    return value


def verify_candidate(root: Path, descriptor_sha256: str) -> dict[str, Any]:
    """Validate complete recipe and bytes before loading any serialized tensors."""
    candidate = root / "attempt"
    require(candidate.is_dir() and not candidate.is_symlink(), "Missing/unsafe attempt")
    require(
        {p.name for p in candidate.iterdir()} == {"state.pt", "manifest.json"},
        "Incomplete/foreign attempt",
    )
    path = candidate / "manifest.json"
    require(path.is_file() and not path.is_symlink(), "Missing/unsafe manifest")

    def decode(payload: bytes) -> dict[str, Any]:
        manifest = json.loads(payload)
        require(isinstance(manifest, dict), "Invalid mapping: manifest.json")
        return validate_manifest(candidate, manifest)

    try:
        return result_reference.read_verified_result(
            path, descriptor_sha256, decode=decode
        )
    except result_reference.ResultIntegrityError as error:
        message = "Acceptance integrity mismatch"
        raise ArtifactError(message) from error


def validate_manifest(candidate: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Keep the integer recipe and tensor-payload contract in its own codec."""
    expected = recipe()
    require(manifest.get("schema") == SCHEMA, "Unsupported artifact schema")
    require(
        manifest.get("recipe") == expected,
        "Training recipe or source identity mismatch",
    )
    require(
        manifest.get("recipe_sha256") == json_digest(expected), "Recipe digest mismatch"
    )
    state = candidate / "state.pt"
    require(state.is_file() and not state.is_symlink(), "Missing/unsafe state")
    require(
        manifest.get("state_sha256") == digest(state),
        "Training state integrity mismatch",
    )
    return manifest


def restore(root: Path) -> TrainingResult:
    """Only the durable acceptance pointer may authorize a cold result."""
    accepted = read_mapping(root / "accepted.json")
    require(set(accepted) == {"schema", "manifest_sha256"}, "Invalid acceptance record")
    require(accepted["schema"] == SCHEMA, "Unsupported acceptance schema")
    manifest = verify_candidate(root, accepted["manifest_sha256"])
    validate_torch_execution_profile(manifest["recipe"]["execution"])
    saved = torch.load(root / "attempt/state.pt", map_location="cpu", weights_only=True)
    require(
        isinstance(saved, dict)
        and set(saved)
        == {
            "weights",
            "adam",
            "steps",
            "torch_rng",
            "python_rng",
            "metrics",
        },
        "Invalid Training payload",
    )
    require(type(saved["steps"]) is int and saved["steps"] == 2, "Invalid step counter")
    model = make_model().cpu()
    model.load_state_dict(saved["weights"], strict=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    optimizer.load_state_dict(saved["adam"])
    require(len(optimizer.state) == len(list(model.parameters())), "Missing Adam slots")
    require(
        all(float(s["step"]) == saved["steps"] for s in optimizer.state.values()),
        "Adam step mismatch",
    )
    # Construction can consume RNG; restore only after reconstructing the model.
    torch.set_rng_state(saved["torch_rng"])
    random.setstate(saved["python_rng"])
    return TrainingResult(model, optimizer, saved["steps"], saved["metrics"])


@contextmanager
def admission(
    root: Path, mode: RunMode
) -> Iterator[Pending[Path] | Resolved[TrainingResult]]:
    """Own this test artifact exclusively; reject incomplete attempts on restart."""
    require(not root.is_symlink(), "Symlinked workspace")
    if not root.exists():
        root.mkdir()
        # Also persist the new artifact's directory entry in its parent.
        sync_checkpoint(root)
    lock = root / "owner.lock"
    require(not lock.is_symlink(), "Symlinked owner lock")
    with lock.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            entries = {p.name for p in root.iterdir()} - {"owner.lock"}
            action = select_action(
                mode, empty=not entries, committed="accepted.json" in entries
            )
            if action == "create":
                candidate = root / "attempt"
                candidate.mkdir()
                yield Pending(candidate)
            else:
                require(
                    entries == {"attempt", "accepted.json"}, "Foreign workspace entries"
                )
                yield Resolved(restore(root))
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run_training(
    root: Path,
    *,
    mode: RunMode,
    events: list[str],
    boundary: Callable[[str], None] = lambda _name: None,
) -> TrainingResult:
    """Use the production coordination protocol; keep persistence in the adapter."""

    def compute(_attempt: Path) -> TrainingResult:
        events.append("compute")
        require(mode != "resume", "Resolved replay attempted to retrain")
        return train()

    def publish(attempt: Path, product: TrainingResult) -> PublishedTraining:
        events.append("publish")
        with (attempt / "state.pt").open("xb") as stream:
            torch.save(snapshot(product), stream)
        boundary("before_sync")
        sync_checkpoint(attempt / "state.pt")
        identity = recipe()
        atomic_json(
            attempt / "manifest.json",
            {
                "schema": SCHEMA,
                "recipe": identity,
                "recipe_sha256": json_digest(identity),
                "state_sha256": digest(attempt / "state.pt"),
            },
        )
        sync_checkpoint(attempt)
        reference = PublishedTraining(product, digest(attempt / "manifest.json"))
        boundary("before_accept")
        return reference

    def accept(reference: PublishedTraining) -> TrainingResult:
        events.append("accept")
        verify_candidate(root, reference.descriptor_sha256)
        atomic_json(
            root / "accepted.json",
            {
                "schema": SCHEMA,
                "manifest_sha256": reference.descriptor_sha256,
            },
        )
        # A continues from its live state, never from a restored control.
        return reference.product

    return run_attempt(
        admission=admission(root, mode), compute=compute, publish=publish, accept=accept
    )
