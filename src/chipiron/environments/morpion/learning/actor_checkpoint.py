"""Immutable actor-only checkpoints binding weights, Adam, corpus, cursor and RNG."""

import importlib.metadata
import json
import math
import platform
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    file_digest,
    publish_directory_if_absent,
    read_object,
    require,
    sync_artifact,
)
from chipiron.environments.morpion.learning.actor_model import (
    ACTION_ORDER,
    REPRESENTATION,
    MorpionTransformerActor,
)
from chipiron.environments.morpion.learning.actor_objective import (
    GapWeighting,
    make_actor_optimizer,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    rng_state,
    weights_digest,
)
from chipiron.learning.supervised.index_schedule import shuffled_epoch_train_indices
from chipiron.learning.torch_runtime import (
    state_dict_on_cpu,
    torch_execution_profile_info,
)

if TYPE_CHECKING:
    from chipiron.environments.morpion.learning.actor_data import ActorDataset
    from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
        MorpionRegressorArgs,
    )

CONTRACT = "morpion_actor_checkpoint_v1"


def _json_value(value: object) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


@dataclass(frozen=True, slots=True)
class ActorTrainingPlan:
    """Fixed CPU training recipe; corpus split/sampling live in the dataset manifest."""

    seed: int = 0
    batch_size: int = 8
    learning_rate: float = 0.001
    weighting: GapWeighting = "gap"

    def __post_init__(self) -> None:
        """Reject ambiguous schedules and unsupported objectives before persistence."""
        # Seeds must exclude bool and integer subclasses.
        # pylint: disable-next=unidiomatic-typecheck
        require(type(self.seed) is int and 0 <= self.seed < 2**32, "Invalid actor seed")
        require(
            # Batch sizes must exclude bool and integer subclasses.
            # pylint: disable-next=unidiomatic-typecheck
            type(self.batch_size) is int and self.batch_size > 0,
            "Invalid actor batch size",
        )
        require(
            math.isfinite(self.learning_rate) and self.learning_rate > 0,
            "Invalid actor learning rate",
        )
        require(self.weighting in ("gap", "unit"), "Unknown actor weighting")

    def epoch_indices(self, count: int, epoch: int) -> tuple[int, ...]:
        """Reuse the shared private-RNG shuffle without consuming training RNG state."""
        require(count > 0 and epoch >= 0, "Invalid actor epoch schedule")
        return shuffled_epoch_train_indices(
            train_indices=tuple(range(count)),
            shuffle=True,
            validation_seed=self.seed,
            epoch_index=epoch,
        )


@dataclass(frozen=True, slots=True)
class ActorCursor:
    """Exact next example offset in the shuffled epoch, plus real/skip update counts.

    next_index == len(train) is a valid pre-validation boundary. After validation
    the caller advances epoch and resets the index to zero without another step.
    """

    epoch: int = 0
    next_index: int = 0
    optimizer_steps: int = 0
    skipped_batches: int = 0

    def validate(self, count: int, plan: ActorTrainingPlan) -> None:
        """Require a real batch boundary and account for every completed batch."""
        require(
            # Persisted counters require exact integers, excluding bool/subclasses.
            # pylint: disable-next=unidiomatic-typecheck
            all(type(n) is int and n >= 0 for n in asdict(self).values()),
            "Invalid actor cursor",
        )
        require(count > 0 and self.next_index <= count, "Actor cursor exceeds corpus")
        require(
            self.next_index == count or self.next_index % plan.batch_size == 0,
            "Actor cursor is not a batch boundary",
        )
        batches = self.epoch * ((count + plan.batch_size - 1) // plan.batch_size)
        batches += (self.next_index + plan.batch_size - 1) // plan.batch_size
        require(
            self.optimizer_steps + self.skipped_batches == batches,
            "Actor cursor/update counts disagree",
        )


@dataclass(frozen=True, slots=True)
class ActorCheckpointRef:
    """Caller-pinned complete artifact identity; a path alone is insufficient."""

    path: Path
    sha256: str


@dataclass(frozen=True, slots=True)
class RestoredActor:
    """One coherent recovered state, never best weights with later Adam moments."""

    actor: MorpionTransformerActor
    optimizer: torch.optim.Adam
    cursor: ActorCursor
    reference: ActorCheckpointRef
    validation_loss: float | None


def actor_execution_identity() -> dict[str, Any]:
    """Bind exact CPU math, dependencies and the actor implementation used here."""
    profile = torch_execution_profile_info().to_metadata()
    require(
        profile["effective"] == "strict_math", "Actor recovery requires strict_math"
    )
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch_profile": profile,
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "algorhino-coral",
                "algorhino-anemone",
                "atomheart",
                "valanga",
                "numpy",
            )
        },
        "actor_source": {
            name: file_digest(Path(__file__).with_name(name + ".py"))
            for name in (
                "actor_data",
                "actor_model",
                "actor_objective",
                "actor_checkpoint",
            )
        },
    }


def _optimizer_names(
    actor: MorpionTransformerActor, optimizer: torch.optim.Adam
) -> list[str]:
    # Subclasses may change the optimizer semantics required by recovery.
    # pylint: disable-next=unidiomatic-typecheck
    require(type(optimizer) is torch.optim.Adam, "Actor optimizer must be Adam")
    scalar = {id(p) for p in actor.encoder.value_head.parameters()}
    require(
        all(p.requires_grad == (id(p) not in scalar) for p in actor.parameters()),
        "Actor trainable parameter contract changed",
    )
    parameters = [(name, p) for name, p in actor.named_parameters() if p.requires_grad]
    actual = [p for group in optimizer.param_groups for p in group["params"]]
    require(
        [id(p) for _, p in parameters] == [id(p) for p in actual],
        "Actor optimizer parameter order/ownership changed",
    )
    return [name for name, _ in parameters]


def _validate_adam_state(
    actor: MorpionTransformerActor,
    optimizer: torch.optim.Adam,
    state: dict[str, Any],
    plan: ActorTrainingPlan,
    cursor: ActorCursor,
) -> list[str]:
    # Adam.load_state_dict casts moments and remaps integer parameter IDs. Check
    # their original identities/dtypes before that normalization can hide damage.
    names = _optimizer_names(actor, optimizer)
    expected = make_actor_optimizer(actor, learning_rate=plan.learning_rate)
    require(set(state) == {"state", "param_groups"}, "Invalid actor Adam payload")
    require(
        state["param_groups"] == expected.state_dict()["param_groups"],
        "Actor Adam configuration/parameter IDs changed",
    )
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    require(
        set(state["state"]) <= set(range(len(parameters))),
        "Foreign actor Adam parameter ID",
    )
    for index, values in state["state"].items():
        # Parameter IDs must exclude bool and integer subclasses.
        # pylint: disable-next=unidiomatic-typecheck
        require(type(index) is int, "Invalid actor Adam parameter ID")
        require(
            set(values) == {"step", "exp_avg", "exp_avg_sq"},
            "Unexpected actor Adam fields",
        )
        step = values["step"]
        step_dtype = (
            torch.float64
            if torch.get_default_dtype() == torch.float64
            else torch.float32
        )
        require(
            isinstance(step, torch.Tensor)
            and step.ndim == 0
            and step.dtype == step_dtype
            and step.device.type == "cpu",
            "Invalid actor Adam step tensor",
        )
        count = float(step)
        require(
            math.isfinite(count)
            and count.is_integer()
            and 0 < count <= cursor.optimizer_steps,
            "Actor Adam step disagrees with cursor",
        )
        for key in ("exp_avg", "exp_avg_sq"):
            value = values[key]
            require(
                isinstance(value, torch.Tensor)
                and value.shape == parameters[index].shape
                and value.dtype == parameters[index].dtype
                and value.device.type == "cpu"
                and bool(torch.isfinite(value).all()),
                "Invalid actor Adam moment",
            )
        require(
            bool((values["exp_avg_sq"] >= 0).all()), "Negative actor Adam second moment"
        )
    head_index = names.index("move_head.weight")
    head_state = state["state"].get(head_index)
    require(
        (head_state is None and cursor.optimizer_steps == 0)
        or (
            head_state is not None
            and float(head_state["step"]) == cursor.optimizer_steps
        ),
        "Actor scoring-head Adam count disagrees with cursor",
    )
    return names


def _rng_payload(
    value: dict[str, Any],
) -> tuple[tuple[Any, ...], tuple[Any, Any, Any, Any, Any], torch.Tensor]:
    require(
        set(value) == {"python", "numpy", "torch_cpu_hex", "torch_cuda_hex"}
        and value["torch_cuda_hex"] == [],
        "Invalid CPU actor RNG contract",
    )
    py = value["python"]
    python_state = (py[0], tuple(py[1]), py[2])
    numpy = value["numpy"]
    numpy_state = (
        numpy[0],
        np.array(numpy[1], dtype=np.uint32),
        numpy[2],
        numpy[3],
        numpy[4],
    )
    torch_state = torch.tensor(
        list(bytes.fromhex(value["torch_cpu_hex"])), dtype=torch.uint8
    )
    # Validate on private generators before touching process RNG state.
    random.Random().setstate(python_state)
    # NumPy dynamically exports RandomState; validate on a private legacy RNG.
    # pylint: disable-next=no-member
    np.random.RandomState().set_state(numpy_state)
    torch.Generator(device="cpu").set_state(torch_state)
    return python_state, numpy_state, torch_state


def save_actor_checkpoint(
    path: Path,
    actor: MorpionTransformerActor,
    optimizer: torch.optim.Adam,
    dataset: ActorDataset,
    plan: ActorTrainingPlan,
    cursor: ActorCursor,
    *,
    validation_loss: float | None = None,
) -> ActorCheckpointRef:
    """Sync and publish once without replacement; retain partial staging on failure.

    Caller must serialize training and checkpoint writes. This function neither
    advances a latest/best pointer nor retries an uncertain publication. A caller
    recovers using the pinned reference it durably accepted, never a directory scan.
    """
    dataset.require_training_ready()
    cursor.validate(len(dataset.train), plan)
    require(
        all(p.device.type == "cpu" for p in actor.parameters()),
        "Actor checkpoint v1 is CPU-only",
    )
    require(
        all(bool(torch.isfinite(p).all()) for p in actor.parameters()),
        "Nonfinite actor weights",
    )
    require(
        all(module.training == actor.training for module in actor.modules()),
        "Mixed actor module modes are not resumable",
    )
    require(
        validation_loss is None
        or (math.isfinite(validation_loss) and validation_loss >= 0),
        "Invalid actor validation loss",
    )
    names = _validate_adam_state(actor, optimizer, optimizer.state_dict(), plan, cursor)
    execution = actor_execution_identity()
    path = path.absolute()
    require(
        path.parent.is_dir() and not path.exists() and not path.is_symlink(),
        "Actor checkpoint destination must be new",
    )
    staging = Path(tempfile.mkdtemp(prefix=f".{path.name}.pending-", dir=path.parent))
    payload = staging / "state.pt"
    torch.save(
        {"actor": state_dict_on_cpu(actor), "adam": optimizer.state_dict()}, payload
    )
    metadata = {
        "contract": CONTRACT,
        "role": "actor",
        "representation": REPRESENTATION,
        "action_order": ACTION_ORDER,
        "objective": "achieved_return_pairwise_softplus_v1",
        "reduction": "mean_including_ties",
        "model_args": _json_value(asdict(actor.args)),
        "dataset": dataset.manifest(),
        "dataset_identity": dataset.identity,
        "plan": asdict(plan),
        "cursor": asdict(cursor),
        "training": actor.training,
        "execution": execution,
        "rng": rng_state(cuda=False),
        "optimizer_parameters": names,
        "weights_sha256": weights_digest(actor),
        "payload_sha256": file_digest(payload),
        "validation_loss": validation_loss,
    }
    (staging / "actor_checkpoint.json").write_text(
        json.dumps(metadata, sort_keys=True, allow_nan=False) + "\n"
    )
    sync_artifact(staging, path.parent)
    identity = artifact_digest(staging)
    publish_directory_if_absent(staging, path, path.parent)
    return ActorCheckpointRef(path, identity)


def load_actor_checkpoint(
    reference: ActorCheckpointRef,
    dataset: ActorDataset,
    plan: ActorTrainingPlan,
    model_args: MorpionRegressorArgs,
    *,
    restore_rng: bool = True,
) -> RestoredActor:
    """Authenticate the entire expected cut before restoring independent CPU state."""
    dataset.require_training_ready()
    path = reference.path
    require(
        artifact_digest(path) == reference.sha256, "Actor checkpoint artifact changed"
    )
    require(
        {p.name for p in path.iterdir()} == {"state.pt", "actor_checkpoint.json"},
        "Unexpected actor checkpoint entries",
    )
    metadata = read_object(path / "actor_checkpoint.json")
    for key, expected in (
        ("contract", CONTRACT),
        ("role", "actor"),
        ("representation", REPRESENTATION),
        ("action_order", ACTION_ORDER),
        ("objective", "achieved_return_pairwise_softplus_v1"),
        ("reduction", "mean_including_ties"),
        ("dataset_identity", dataset.identity),
        ("dataset", dataset.manifest()),
        ("model_args", asdict(model_args)),
        ("plan", asdict(plan)),
        ("execution", actor_execution_identity()),
    ):
        require(
            metadata.get(key) == _json_value(expected),
            f"Actor checkpoint {key} mismatch",
        )
    # The persisted mode must be an actual boolean, not another truthy value.
    # pylint: disable-next=unidiomatic-typecheck
    require(type(metadata["training"]) is bool, "Invalid actor model mode")
    loss = metadata["validation_loss"]
    require(
        loss is None
        or (isinstance(loss, int | float) and math.isfinite(loss) and loss >= 0),
        "Invalid actor validation loss",
    )
    cursor = ActorCursor(**metadata["cursor"])
    cursor.validate(len(dataset.train), plan)
    require(
        file_digest(path / "state.pt") == metadata["payload_sha256"],
        "Actor tensor payload changed",
    )
    payload = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
    require(set(payload) == {"actor", "adam"}, "Invalid actor tensor payload fields")
    python_rng, numpy_rng, torch_rng = _rng_payload(metadata["rng"])
    # Constructing/loading for inspection must not consume the caller's RNG.
    with torch.random.fork_rng(devices=[]):
        actor = MorpionTransformerActor(model_args)
        expected_state = actor.state_dict()
        require(
            payload["actor"].keys() == expected_state.keys(),
            "Actor weight names mismatch",
        )
        for name, value in payload["actor"].items():
            require(
                value.shape == expected_state[name].shape
                and value.dtype == expected_state[name].dtype
                and bool(torch.isfinite(value).all()),
                "Actor weight tensor mismatch",
            )
        actor.load_state_dict(payload["actor"], strict=True)
        require(
            weights_digest(actor) == metadata["weights_sha256"],
            "Actor named weights mismatch",
        )
        optimizer = make_actor_optimizer(actor, learning_rate=plan.learning_rate)
        require(
            _optimizer_names(actor, optimizer) == metadata["optimizer_parameters"],
            "Actor Adam parameter binding mismatch",
        )
        _validate_adam_state(actor, optimizer, payload["adam"], plan, cursor)
        optimizer.load_state_dict(payload["adam"])
        actor.train(metadata["training"])
    require(
        artifact_digest(path) == reference.sha256,
        "Actor checkpoint changed during restoration",
    )
    if restore_rng:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
    return RestoredActor(actor, optimizer, cursor, reference, loss)
