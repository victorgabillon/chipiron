"""Settled development checkpoints: one native graph and existing app evidence.

The immutable manifest is explicit input to recovery. No run discovery, live
admission, production checkpoint format or historical compatibility is claimed.
"""

import json
import uuid
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from anemone.checkpoints.payloads import (
    SerializedOverEventPayload,
    SerializedValuePayload,
)
from anemone.checkpoints.value_serialization import deserialize_value, serialize_value
from examples.native_consumer.native_search import Extension

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    object_digest,
    require,
)
from chipiron.environments.morpion.bootstrap.prediction_lineage import PredictionOrigin
from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    GrowthPredictionOrigins,
)
from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
    load_morpion_evaluator_from_model_bundle,
)
from chipiron.learning.continuation import rng_state
from examples.native_shadow.adapter import NativePeer, NativeRecipe
from examples.native_shadow.experimental_identity import verify
from examples.native_shadow.learning_search import LearningSearch


def save(
    search: LearningSearch, directory: Path, artifacts: dict[str, str], state: dict
) -> Path:
    """Authenticate a settled cut, including all candidate bundles and Adam files."""
    tracker = search.tracker
    search.source.validate()
    tracker.audit_direct(
        search.directs(search.source), epoch=search.source.fence["epoch"]
    )
    require(
        not any((
            tracker.patch,
            tracker.prepared_direct_patch,
            tracker.writes,
            tracker.scope_nodes,
            tracker.live_source,
        )),
        "Unsettled learning cut",
    )
    directory.mkdir()
    graph = directory / "graph.native"
    graph.write_bytes(search.peer.transport.call("snapshot"))
    observer = {
        f.name: getattr(tracker, f.name)
        for f in fields(tracker)
        if f.init and f.name not in {"allowed_evaluator", "saved"}
    }
    observer["current"] = {key: asdict(value) for key, value in tracker.current.items()}
    observer["expected_values"] = {
        key: None if value is None else asdict(serialize_value(value))
        for key, value in tracker.expected_values.items()
    }
    observer["patch_bytes"] = {
        key: value.decode() for key, value in tracker.patch_bytes.items()
    }
    for key in ("scope_nodes", "imported_origins"):
        observer[key] = sorted(observer[key])
    pins = {
        **search.model_pins,
        **{
            str(Path(path).resolve()): artifact_digest(Path(path))
            for path in artifacts.values()
        },
    }
    data = {
        "contract": "experimental-native-learning-cut-1",
        "production_qualified": False,
        "producer": search.producer,
        "config": search.config,
        "recipe": asdict(search.recipe),
        "bundle": str(search.peer.bundle.resolve()),
        "pins": pins,
        "graph_sha256": artifact_digest(graph),
        "observer": observer,
        "artifacts": artifacts,
        "state": state,
        "rng": rng_state(cuda=False),
    }
    manifest = directory / "learning.json"
    manifest.write_text(
        json.dumps(
            {"data": data, "sha256": object_digest(data)},
            sort_keys=True,
            allow_nan=False,
        )
    )
    return manifest


def restore(manifest: Path, extension: Path) -> tuple[LearningSearch, dict, dict]:
    """Verify code and all retained artifacts before restoring a fresh graph epoch."""
    envelope = json.loads(manifest.read_text())
    data = envelope["data"]
    require(envelope["sha256"] == object_digest(data), "Learning manifest changed")
    require(
        data["contract"] == "experimental-native-learning-cut-1"
        and data["production_qualified"] is False,
        "Unsupported learning checkpoint",
    )
    for path, digest in data["pins"].items():
        require(artifact_digest(Path(path)) == digest, "Learning artifact changed")
    graph, bundle = manifest.parent / "graph.native", Path(data["bundle"])
    require(artifact_digest(graph) == data["graph_sha256"], "Native checkpoint changed")
    verify(data["producer"], extension, data["config"], artifact_digest(bundle))
    result = LearningSearch.__new__(LearningSearch)
    result.extension, result.recipe, result.config = (
        extension,
        NativeRecipe(**data["recipe"]),
        data["config"],
    )
    result.producer, result.model_pins = data["producer"], data["pins"]
    peer = result.peer = NativePeer.__new__(NativePeer)
    peer.transport, peer.bundle = Extension(extension), bundle
    peer.evaluator = load_morpion_evaluator_from_model_bundle(bundle)
    peer.native_features, peer.frames = True, {}
    peer.subset = peer.feature_subset(peer.evaluator)
    peer.python_conversion_s = peer.python_inference_s = peer.python_evaluate_s = 0.0
    peer.transport.search = peer.transport.module.MorpionSearch.from_snapshot(
        graph.read_bytes(),
        artifact_digest(bundle),
        uuid.uuid4().hex,
    )
    observer = data["observer"]
    observer["current"] = {
        key: PredictionOrigin(**value) for key, value in observer["current"].items()
    }
    observer["patch_bytes"] = {
        key: value.encode() for key, value in observer["patch_bytes"].items()
    }
    for key, value in observer["expected_values"].items():
        if value is not None:
            value = dict(value)
            if value["over_event"] is not None:
                value["over_event"] = SerializedOverEventPayload(**value["over_event"])
            observer["expected_values"][key] = deserialize_value(
                SerializedValuePayload(**value)
            )
    observer["scope_nodes"] = set(observer["scope_nodes"])
    observer["imported_origins"] = frozenset(observer["imported_origins"])
    observer["repeated"] = tuple(observer["repeated"])
    tracker = result.tracker = GrowthPredictionOrigins(**observer)
    recorded = (tracker.model_sha256, tracker.inference_sha256)
    tracker.bind_model(bundle, peer.evaluator)
    require(
        recorded == (tracker.model_sha256, tracker.inference_sha256),
        "Restored evaluator differs",
    )
    result.source = result.population()
    tracker.bind_direct_observations(
        result.directs(result.source), epoch=result.source.fence["epoch"], restored=True
    )
    tracker.audit_direct(
        result.directs(result.source), epoch=result.source.fence["epoch"]
    )
    restore_rng(data["rng"])
    return result, data["artifacts"], data["state"]


def restore_rng(state: dict) -> None:
    """Preserve process RNG state; Morpion still reseeds each candidate/round."""
    import random

    import numpy as np
    import torch

    def tuples(value: Any) -> Any:
        return tuple(map(tuples, value)) if isinstance(value, list) else value

    require(not state["torch_cuda_hex"], "CPU witness cannot restore CUDA")
    random.setstate(tuples(state["python"]))
    np.random.set_state((
        state["numpy"][0],
        np.asarray(state["numpy"][1], dtype=np.uint32),
        *state["numpy"][2:],
    ))
    torch.set_rng_state(
        torch.tensor(list(bytes.fromhex(state["torch_cpu_hex"])), dtype=torch.uint8)
    )
