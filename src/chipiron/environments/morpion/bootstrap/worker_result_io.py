"""Small immutable-result I/O shared by Dataset and Training.

No stage dispatch, journal or authority: callers validate their own contracts and
hold existing Growth ownership before attaching a reference to run_state.
"""

import json
import os
import stat
import uuid
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from chipiron.bootstrap import result_reference

from .continuous_contract import Ref
from .continuous_contract import require as contract_require
from .derived.provenance import inside
from .generation_publication_io import (
    PUBLICATION_KEY,
    GenerationPublicationError,
    file_digest,
    object_digest,
    publication_records,
    read_object,
    require,
    sync_directory,
)
from .reevaluation_transaction import transaction_state

DATASET_NAMESPACE = "dataset_publications_v1"
TRAINING_NAMESPACE = "training_publications_v1"

if TYPE_CHECKING:
    from pathlib import Path

    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState


MAX_RECORD_BYTES = 2**20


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


def publication_record(
    state: MorpionBootstrapRunState, generation: int
) -> dict[str, Any]:
    """Require a unique committed scientific generation."""
    records = [
        r for r in publication_records(state.metadata) if r["generation"] == generation
    ]
    require(len(records) == 1, "Worker result source is not a committed generation.")
    return records[0]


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
    record = publication_record(state, generation)
    require(record.get(key) in (None, reference), "Conflicting accepted worker result.")
    publication = state.metadata[PUBLICATION_KEY]
    return replace(
        state,
        metadata={
            **state.metadata,
            PUBLICATION_KEY: {
                **publication,
                "generations": [
                    {**r, key: reference} if r["generation"] == generation else r
                    for r in publication["generations"]
                ],
            },
        },
    )


def result_protocol_enabled(
    state: MorpionBootstrapRunState, key: str, accepted: str
) -> bool:
    """Validate an explicit v1 result marker and prevent silent protocol downgrade."""
    if key not in state.metadata:
        require(
            not any(
                accepted in r
                for r in state.metadata.get(PUBLICATION_KEY, {}).get("generations", [])
            ),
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
