"""Experimental Python learning cuts around the existing Shadow recovery codec.

One Python graph, its actual origin observer and recorded search streams are
restored by Shadow. This envelope authenticates the same application artifacts
as the native demonstration; it grants no production scientific authority.
"""

import json
from dataclasses import asdict
from pathlib import Path

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    object_digest,
    require,
)
from chipiron.learning.continuation import rng_state
from examples.native_shadow.adapter import NativeRecipe, Shadow
from examples.native_shadow.experimental_identity import verify
from examples.native_shadow.learning_recovery import restore_rng
from examples.native_shadow.python_learning import PythonLearningSearch


def save(
    search: PythonLearningSearch,
    directory: Path,
    artifacts: dict[str, str],
    state: dict,
) -> Path:
    """Retain the actual Python checkpoint and pin every candidate and Adam bundle."""
    tracker = search.tracker
    require(
        not any((
            tracker.patch,
            tracker.prepared_direct_patch,
            tracker.writes,
            tracker.scope_nodes,
            tracker.live_source,
        )),
        "Unsettled Python learning cut",
    )
    directory.mkdir()
    shadow_directory = directory / "python"
    # Shadow.save only consumes the owner's runner/recipe properties. Its codec
    # preserves actual Python objects on restore, rather than fabricating nodes.
    Shadow.save(search, shadow_directory)  # type: ignore[arg-type]
    models = {
        str(Path(path).resolve()): digest for path, digest in search.model_pins.items()
    }
    retained = {name: str(Path(path).resolve()) for name, path in artifacts.items()}
    pins = {
        **models,
        **{path: artifact_digest(Path(path)) for path in retained.values()},
    }
    bundle = str(search.bundle.resolve())
    require(bundle in models, "Current Python model has no retained pin")
    for path, digest in models.items():
        require(artifact_digest(Path(path)) == digest, "Python model artifact changed")
    data = {
        "contract": "experimental-python-learning-cut-1",
        "production_qualified": False,
        "producer": search.producer,
        "config": search.config,
        "recipe": asdict(search.recipe),
        "generation": search.generation,
        "bundle": bundle,
        "model_pins": models,
        "pins": pins,
        "shadow_sha256": artifact_digest(shadow_directory),
        "artifacts": retained,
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


def restore(manifest: Path, extension: Path) -> tuple[PythonLearningSearch, dict, dict]:
    """Verify sources and complete retained content before restoring one owner."""
    envelope = json.loads(manifest.read_text())
    data = envelope["data"]
    require(
        envelope["sha256"] == object_digest(data), "Python learning manifest changed"
    )
    require(
        data["contract"] == "experimental-python-learning-cut-1"
        and data["production_qualified"] is False,
        "Unsupported Python learning checkpoint",
    )
    require(
        type(data["generation"]) is int and data["generation"] >= 0,
        "Invalid Python comparison generation",
    )
    require(
        data["bundle"] in data["model_pins"]
        and all(
            data["pins"].get(path) == digest
            for path, digest in data["model_pins"].items()
        )
        and all(path in data["pins"] for path in data["artifacts"].values()),
        "Incomplete Python artifact closure",
    )
    for path, digest in data["pins"].items():
        require(
            artifact_digest(Path(path)) == digest, "Python learning artifact changed"
        )
    bundle = Path(data["bundle"])
    verify(data["producer"], extension, data["config"], artifact_digest(bundle))
    shadow_directory = manifest.parent / "python"
    require(
        artifact_digest(shadow_directory) == data["shadow_sha256"],
        "Python checkpoint or observer changed",
    )
    shadow = Shadow.restore(shadow_directory / "shadow.json")
    recipe = NativeRecipe(**data["recipe"])
    require(
        (shadow.variant, shadow.opening, shadow.root, shadow.max_nodes)
        == (recipe.variant, recipe.opening, recipe.root, recipe.max_nodes)
        and shadow.bundle.resolve() == bundle,
        "Python checkpoint recipe or bound model differs",
    )
    tracker = shadow.tracker
    require(
        not any((
            tracker.patch,
            tracker.prepared_direct_patch,
            tracker.writes,
            tracker.scope_nodes,
            tracker.live_source,
        )),
        "Unsettled restored Python observations",
    )
    recorded = tracker.model_sha256, tracker.inference_sha256
    tracker.bind_model(bundle, tracker.allowed_evaluator)
    require(
        recorded == (tracker.model_sha256, tracker.inference_sha256),
        "Restored Python evaluator differs",
    )
    result = PythonLearningSearch.__new__(PythonLearningSearch)
    result.extension, result.recipe, result.config = extension, recipe, data["config"]
    result.variant, result.opening, result.root, result.max_nodes = (
        shadow.variant,
        shadow.opening,
        shadow.root,
        shadow.max_nodes,
    )
    result.runner, result._bundle = shadow.runner, bundle
    result.generation = data["generation"]
    result.producer, result.model_pins = data["producer"], data["model_pins"]
    restore_rng(data["rng"])
    return result, data["artifacts"], data["state"]
