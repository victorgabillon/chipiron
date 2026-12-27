"""Immutable consumer inputs admitted by the single live scientific authority.

These are logical source descriptors, not checkpoints. Existing continuous Source
and Ref wires retain their meaning; only an accepted live root or complete recovery
cut can select a descriptor. A directory listing or orphan proof grants no authority.
"""

import uuid
from typing import TYPE_CHECKING, Any

from .continuous_contract import Ref, Source
from .continuous_publication import put_proof, read_ref
from .generation_publication_io import require
from .live_state import KEY

if TYPE_CHECKING:
    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState

CONTRACT = "live_scientific_v1"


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
    value = {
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
