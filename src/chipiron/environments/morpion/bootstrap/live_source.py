"""Immutable consumer inputs admitted by the single live scientific authority.

These are logical source descriptors, not checkpoints. Existing continuous Source
and Ref wires retain their meaning; only an accepted live root or complete recovery
cut can select a descriptor. A directory listing or orphan proof grants no authority.
"""

import json
import os
import stat
import uuid
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.observation import observed

from .continuous_contract import Ref, Source
from .continuous_contract import require as contract_require
from .derived.provenance import inside
from .publication_integrity import (
    file_digest,
    object_digest,
    read_object,
    require,
    sync_directory,
)

if TYPE_CHECKING:
    from pathlib import Path

    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState

KEY = "live_checkpoint_v1"
CONTRACT = "live_scientific_v1"
MAX_RECORD_BYTES = 2**20


@observed("io.reference", detail=False)
def file_reference(paths: MorpionBootstrapPaths, path: Path) -> Ref:
    """Bind an existing contained regular file, without creating new authority."""
    relative = paths.relative_to_work_dir(path)
    checked = inside(paths.work_dir, relative)
    contract_require(
        stat.S_ISREG(checked.lstat().st_mode), "Expected regular evidence file."
    )
    return Ref(relative, file_digest(checked), checked.stat().st_size)


def read_ref(paths: MorpionBootstrapPaths, ref: Ref) -> dict[str, Any]:
    """Authenticate bounded descriptor bytes and reject symlinks."""
    contract_require(
        ref.bytes <= MAX_RECORD_BYTES, "Continuous descriptor exceeds bound."
    )
    path = inside(paths.work_dir, ref.path)
    contract_require(
        file_reference(paths, path) == ref, "Continuous evidence bytes changed."
    )
    return read_object(path)


def put_proof(paths: MorpionBootstrapPaths, value: dict[str, Any]) -> Ref:
    """Freeze existing native proof shapes without giving them selection authority."""
    body = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    contract_require(len(body) <= MAX_RECORD_BYTES, "Continuous proof exceeds bound.")
    digest = object_digest(value)
    ref = Ref(f"pipeline/continuous_v1/proofs/{digest}.json", digest, len(body))
    path = paths.work_dir / ref.path
    contract_require(
        not any(p.is_symlink() for p in (path, *path.parents)), "Symlinked proof path."
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.parent / (".pending-" + uuid.uuid4().hex)
        try:
            with temporary.open("xb") as stream:
                stream.write(body)
                stream.flush()
                os.fsync(stream.fileno())
            with suppress(FileExistsError):
                os.link(temporary, path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)
    contract_require(
        file_reference(paths, path) == ref, "Conflicting continuous proof."
    )
    return ref


def prepare_source(
    paths: MorpionBootstrapPaths,
    previous: MorpionBootstrapRunState,
    *,
    incarnation: str,
    producer: dict[str, str],
    model: dict[str, Any],
    inputs: dict[str, Ref],
    cycle: int,
    incumbent_epoch: int,
) -> dict[str, Any]:
    """Freeze owner-created input references; the returned record is still unaccepted.

    Growth supplies facts from its actual owned graph and observed origins. Domain
    input preparation validates scalar/topology/value/reference associations before
    calling. No consumer may self-admit its own projection as scientific authority.
    """
    require(
        previous.metadata.get(KEY, {}).get("mode") == "live"
        and isinstance(incarnation, str)
        and bool(incarnation)
        and producer.get("config_sha256") == previous.metadata["bootstrap_config_hash"]
        and producer.get("evaluator") == model.get("sha256")
        and bool(inputs),
        "Logical inputs require the actual live scientific configuration and model.",
    )
    value: dict[str, Any] = {
        "contract": CONTRACT,
        "id": uuid.uuid4().hex,
        "incarnation": incarnation,
        "generation": previous.generation + 1,
        "cycle": cycle,
        "incumbent_epoch": incumbent_epoch,
        "producer": producer,
        "bootstrap_config_hash": previous.metadata["bootstrap_config_hash"],
        "model": model,
        "inputs": {name: ref.to_metadata() for name, ref in inputs.items()},
    }
    ref = put_proof(paths, value)
    source = Source(
        value["id"], value["generation"], ref.sha256, cycle, incumbent_epoch
    )
    return {"source": source.to_metadata(), "descriptor": ref.to_metadata()}


def record_at(state: MorpionBootstrapRunState, generation: int) -> dict[str, Any]:
    """Resolve exactly one accepted source, with no latest-file discovery."""
    marker = state.metadata.get(KEY)
    require(
        isinstance(marker, dict) and marker.get("mode") == "live", "Not live authority."
    )
    assert isinstance(marker, dict)
    matches = [
        record
        for record in marker.get("sources", [])
        if record["source"]["generation"] == generation
    ]
    require(len(matches) == 1, "Missing or ambiguous accepted live source.")
    record: dict[str, Any] = matches[0]
    return record


def read_source(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    source: Source,
) -> dict[str, Any]:
    """Read exact owner-admitted bytes; payload readers still verify their own Ref."""
    record = record_at(state, source.generation)
    ref = Ref.from_metadata(record["descriptor"])
    require(
        Source.from_metadata(record["source"]) == source
        and ref.sha256 == source.descriptor_sha256,
        "Live source identity differs from accepted authority.",
    )
    value = read_ref(paths, ref)
    require(
        value.get("contract") == CONTRACT
        and value.get("id") == source.publication_id
        and value.get("generation") == source.generation <= state.generation
        and value.get("cycle") == source.cycle <= state.cycle_index + 1
        and value.get("incumbent_epoch") == source.incumbent_epoch
        and value.get("bootstrap_config_hash")
        == state.metadata["bootstrap_config_hash"]
        and value["producer"]["config_sha256"] == value["bootstrap_config_hash"]
        and value["producer"]["evaluator"] == value["model"]["sha256"]
        and isinstance(value.get("incarnation"), str)
        and bool(value["incarnation"]),
        "Live input source, scientific clocks or producer changed.",
    )
    for input_ref in value["inputs"].values():
        Ref.from_metadata(input_ref)
    return value


def input_reference(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    source: Source,
    name: str,
) -> Ref | None:
    """Resolve immutable input bytes attached to the exact accepted Source.

    Historical descriptors may contain the input themselves. Deferred inputs are
    single-write annotations on that same accepted record; neither route changes
    the original descriptor or its scientific identity.
    """
    require(name in {"dataset_rows", "reevaluation_nodes"}, "Unknown live input name.")
    descriptor = read_source(paths, state, source)
    record = record_at(state, source.generation)
    references = []
    for container in (descriptor["inputs"], record):
        if name in container:
            value = container[name]
            require(isinstance(value, dict), "Invalid accepted live input reference.")
            references.append(Ref.from_metadata(value))
    if not references:
        return None
    ref = references[0]
    require(
        all(candidate == ref for candidate in references),
        "Conflicting descriptor and accepted live input references.",
    )
    require(
        file_reference(paths, inside(paths.work_dir, ref.path)) == ref,
        "Accepted live input bytes changed.",
    )
    return ref
