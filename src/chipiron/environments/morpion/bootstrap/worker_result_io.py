"""Small immutable-result I/O shared by Dataset and Training.

No stage dispatch, journal or authority: callers validate their own contracts and
hold existing Growth ownership before attaching a reference to run_state.
"""

import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, cast

from chipiron.bootstrap import result_reference

from . import live_source
from .continuous_contract import Ref
from .derived.provenance import inside
from .generation_publication_io import (
    PUBLICATION_KEY,
    GenerationPublicationError,
    artifact_stat_identity,
    object_digest,
    publication_records,
    require,
)
from .live_source import KEY as LIVE_KEY
from .reevaluation_transaction import transaction_state

MAX_RECORD_BYTES = live_source.MAX_RECORD_BYTES
file_reference = live_source.file_reference
put_proof = live_source.put_proof
read_ref = live_source.read_ref

DATASET_NAMESPACE = "dataset_publications_v1"
TRAINING_NAMESPACE = "training_publications_v1"
CUT = "native_live_cut_v1"
ORIGINS = "prediction_origins.json"

if TYPE_CHECKING:
    from pathlib import Path

    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState


def check_declared_closure(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> dict[Path, dict[str, tuple[int, ...]]]:
    """Check every declared byte and coverage of the root's explicit payloads."""
    mode = state.metadata.get(LIVE_KEY)
    require(
        isinstance(mode, dict) and mode.get("mode") == "live",
        "Not a live recovery cut.",
    )
    assert isinstance(mode, dict)
    raw = mode.get("closure")
    require(isinstance(raw, list) and bool(raw), "Missing complete recovery closure.")
    assert isinstance(raw, list)
    refs = [Ref.from_metadata(item) for item in raw]
    names = [ref.path for ref in refs]
    require(names == sorted(set(names)), "Recovery closure must be sorted and unique.")
    require("run_state.json" not in names, "Recovery root cannot include itself.")
    fences = {}
    for ref in refs:
        target = inside(paths.work_dir, ref.path)
        fences[target] = artifact_stat_identity(target)
        require(
            file_reference(paths, inside(paths.work_dir, ref.path)) == ref,
            "Recovery dependency bytes changed.",
        )
    require(
        state.latest_runtime_checkpoint_path is not None,
        "Recovery cut has no native checkpoint.",
    )
    artifacts = [
        state.latest_runtime_checkpoint_path,
        state.latest_tree_snapshot_path,
        state.latest_rows_path,
        *(state.latest_model_bundle_paths or {}).values(),
    ]
    declared = set(names)
    for relative in artifacts:
        if relative is None:
            continue
        path = inside(paths.work_dir, relative)
        fences.setdefault(path, artifact_stat_identity(path))
        candidates = sorted(path.rglob("*")) if path.is_dir() else [path]
        found = False
        for candidate in candidates:
            checked = inside(paths.work_dir, paths.relative_to_work_dir(candidate))
            if checked.is_file():
                found = True
                require(
                    paths.relative_to_work_dir(checked) in declared,
                    "Recovery closure omits a root payload.",
                )
        require(found, "Empty recovery payload.")
    return fences


def scientific_identity(state: MorpionBootstrapRunState) -> str:
    """Physical save observations cannot alter the accepted scientific frame."""
    value = asdict(state)
    for key in (
        "latest_runtime_checkpoint_path",
        "latest_tree_snapshot_path",
        "tree_size_at_last_save",
        "last_save_unix_s",
    ):
        value.pop(key)
    value["metadata"][LIVE_KEY].pop("closure", None)
    # Admission and close update their independently authenticated credit chain.
    value["metadata"].pop("managed_sessions_v1", None)
    return object_digest(value)


def publication_record(
    state: MorpionBootstrapRunState, generation: int
) -> dict[str, Any]:
    """Require a unique committed scientific generation."""
    live = state.metadata.get(LIVE_KEY, {}).get("mode") == "live"
    records = [
        r
        for r in scientific_records(state)
        if (r["source"]["generation"] if live else r["generation"]) == generation
    ]
    require(len(records) == 1, "Worker result source is not a committed generation.")
    return records[0]


def scientific_records(state: MorpionBootstrapRunState) -> list[dict[str, Any]]:
    """Select the explicit authority's existing records, never combine histories."""
    marker = state.metadata.get(LIVE_KEY, {})
    if marker.get("mode") == "live":
        records: list[dict[str, Any]] = marker.get("sources", [])
        require(isinstance(records, list), "Malformed live source records.")
        return records
    return publication_records(state.metadata)


def _annotate_record(
    state: MorpionBootstrapRunState, generation: int, key: str, value: Any
) -> MorpionBootstrapRunState:
    """Update annotations in the selected existing history; source identities stay fixed."""
    selected = publication_record(state, generation)
    live = state.metadata.get(LIVE_KEY, {}).get("mode") == "live"
    marker, field = (LIVE_KEY, "sources") if live else (PUBLICATION_KEY, "generations")
    data = state.metadata[marker]
    return replace(
        state,
        metadata={
            **state.metadata,
            marker: {
                **data,
                field: [
                    {**record, key: value} if record is selected else record
                    for record in scientific_records(state)
                ],
            },
        },
    )


def with_source_reference(
    state: MorpionBootstrapRunState,
    generation: int,
    key: str,
    reference: dict[str, Any],
) -> MorpionBootstrapRunState:
    """Append an exact worker observation once to its original source."""
    require(
        key
        in {"continuous_admissions", "continuous_dispositions", "continuous_consumed"},
        "Not an append-only source annotation.",
    )
    references = publication_record(state, generation).get(key, [])
    if reference in references:
        return state
    return _annotate_record(state, generation, key, [*references, reference])


def workspace_epoch(state: MorpionBootstrapRunState) -> dict[str, str]:
    """Read the existing authoritative workspace and epoch."""
    data = transaction_state(state)
    require(
        data is not None, "Worker result requires an authoritative workspace/epoch."
    )
    assert data is not None
    return {key: data[key] for key in ("workspace_id", "epoch_id")}


def attempt_directory(
    paths: MorpionBootstrapPaths,
    attempt_id: str,
    *,
    namespace: str,
    private: bool = False,
) -> Path:
    """Derive a private or immutable path from a strict attempt identity."""
    require(
        isinstance(attempt_id, str)
        and len(attempt_id) == 32
        and all(c in "0123456789abcdef" for c in attempt_id),
        "Malformed Worker result attempt identity.",
    )
    return (
        paths.work_dir / namespace / ("staging" if private else "objects") / attempt_id
    )


def read_proposal(
    paths: MorpionBootstrapPaths, reference: dict[str, Any], *, namespace: str
) -> dict[str, Any]:
    """Read a proposal only after checking its exact descriptor digest."""
    require(
        set(reference) == {"attempt_id", "descriptor_sha256"},
        "Malformed accepted Worker result reference.",
    )
    directory = attempt_directory(paths, reference["attempt_id"], namespace=namespace)
    path = inside(
        paths.work_dir, paths.relative_to_work_dir(directory / "proposal.json")
    )

    def decode(payload: bytes) -> dict[str, Any]:
        proposal = json.loads(payload)
        require(isinstance(proposal, dict), f"Expected transaction object: {path}")
        require(
            proposal["admission"]["attempt_id"] == reference["attempt_id"],
            "Worker result attempt identity mismatch.",
        )
        return cast("dict[str, Any]", proposal)

    try:
        return result_reference.read_verified_result(
            path, reference["descriptor_sha256"], decode=decode
        )
    except result_reference.ResultIntegrityError as error:
        message = "Worker result descriptor changed."
        raise GenerationPublicationError(message) from error


def with_accepted_result(
    state: MorpionBootstrapRunState,
    generation: int,
    key: str,
    reference: dict[str, Any],
) -> MorpionBootstrapRunState:
    """Attach one reference to an existing entry; never create another history."""
    require(
        key
        in {
            "accepted_dataset",
            "accepted_training",
            "continuous_ready",
            "continuous_retirement",
        },
        "Not a worker acceptance annotation.",
    )
    record = publication_record(state, generation)
    require(record.get(key) in (None, reference), "Conflicting accepted worker result.")
    return _annotate_record(state, generation, key, reference)


def result_protocol_enabled(
    state: MorpionBootstrapRunState, key: str, accepted: str
) -> bool:
    """Validate an explicit v1 result marker and prevent silent protocol downgrade."""
    if key not in state.metadata:
        records = (
            scientific_records(state)
            if state.metadata.get(LIVE_KEY, {}).get("mode") == "live"
            else state.metadata.get(PUBLICATION_KEY, {}).get("generations", [])
        )
        require(
            not any(accepted in r for r in records),
            "Accepted worker references require their versioned protocol.",
        )
        return False
    marker = state.metadata[key]
    require(
        marker == {"schema_version": 1}
        and isinstance(marker.get("schema_version"), int)
        and not isinstance(marker["schema_version"], bool)
        and transaction_state(state) is not None,
        "Unsupported worker result protocol or missing workspace/epoch.",
    )
    return True
