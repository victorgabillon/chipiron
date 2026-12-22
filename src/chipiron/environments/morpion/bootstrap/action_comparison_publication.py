"""Bind incremental action evidence to the existing Growth capsule authority."""

import hashlib
from typing import TYPE_CHECKING, Any

from .action_comparisons import (
    CONTRACT,
    ActionComparisonChunk,
    read_action_comparison_chunk,
)
from .generation_publication_io import (
    capsule_path,
    publication_records,
    read_committed_descriptor,
    require,
)
from .runtime.selective_rollouts import policy_identity
from .runtime_capabilities import ActionComparisonRuntime, supports_runtime_capability

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

KEY = "action_comparisons"
CHUNK_PATH = "action_comparisons/observations.json"


def configure_growth_collection(runner: object, publication: Any, source: Any) -> None:
    """Use the committed head as context; no historical tree or dataset scan."""
    if not supports_runtime_capability(runner, ActionComparisonRuntime):
        return
    policy = runner.action_comparison_policy()
    if policy is None:
        return
    require(
        publication is not None and publication.version == 3,
        "Selective Growth requires closed durable publication.",
    )
    head = publication_records(source.metadata)[-1]
    descriptor = read_committed_descriptor(publication.paths.work_dir, head)
    reference = descriptor.get(KEY)
    require(
        isinstance(reference, dict) and reference["policy"] == policy,
        "Selective policy must be admitted at fresh genesis; migration is refused.",
    )
    runner.configure_action_comparisons(
        run_id=reference["run_id"],
        source_identity={
            **publication.producer,
            "parent_descriptor_sha256": head["descriptor_sha256"],
            "checkpoint_sha256": source.metadata["checkpoint_bound_reevaluation_v1"][
                "checkpoint_sha256"
            ],
        },
        generation=source.generation + 1,
    )


def stage_action_chunk(
    staging: Path,
    data: bytes,
    *,
    generation: int,
    policy: Mapping[str, Any],
    parent_descriptor_sha256: str | None,
    validated_chunk: ActionComparisonChunk | None = None,
) -> dict[str, Any]:
    """Authenticate and stage one delta before publication acceptance ownership."""
    digest = hashlib.sha256(data).hexdigest()
    chunk = validated_chunk or read_action_comparison_chunk(
        data, expected_sha256=digest
    )
    require(
        chunk.to_bytes() == data, "Validated action evidence differs from staged bytes."
    )
    require(
        all(row.generation == generation for row in chunk.observations),
        "Action evidence belongs to another generation.",
    )
    source = dict(chunk.source_identity)
    require(
        source.get("parent_descriptor_sha256") == parent_descriptor_sha256,
        "Action evidence belongs to another source boundary.",
    )
    require(
        all(
            dict(row.policy_identity) == policy_identity(policy)
            for row in chunk.observations
        ),
        "Action evidence policy differs from its admitted configuration.",
    )
    path = staging / CHUNK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists(), "Action evidence was already staged.")
    path.write_bytes(data)
    return {
        "contract": CONTRACT,
        "path": CHUNK_PATH,
        "sha256": digest,
        "size": len(data),
        "observations": len(chunk.observations),
        "generation": generation,
        "run_id": chunk.run_id,
        "policy": dict(policy),
        "parent_descriptor_sha256": parent_descriptor_sha256,
    }


def validate_action_reference(
    descriptor: Mapping[str, Any], record: Mapping[str, Any]
) -> None:
    """Bind the tiny reference to the seal inventory, including empty generations."""
    reference = descriptor.get(KEY)
    require(
        reference == record.get(KEY),
        "Action evidence reference differs from the committed record.",
    )
    if reference is None:
        return
    require(
        isinstance(reference, dict)
        and reference.get("contract") == CONTRACT
        and reference.get("path") == CHUNK_PATH,
        "Unsupported action evidence reference.",
    )
    entries = [entry for entry in descriptor["files"] if entry["path"] == CHUNK_PATH]
    require(
        len(entries) == 1
        and entries[0]["sha256"] == reference.get("sha256")
        and entries[0]["size"] == reference.get("size")
        and reference.get("generation") == record["generation"],
        "Action evidence is not bound to the committed file inventory.",
    )


def iter_committed_action_chunks(
    work_dir: Path, state: Any
) -> Iterator[ActionComparisonChunk]:
    """Read only committed deltas; retired checkpoint/science payloads are unused."""
    previous_digest = None
    run_id = None
    observation_ids: set[str] = set()
    for record in publication_records(state.metadata):
        descriptor = read_committed_descriptor(work_dir, record)
        validate_action_reference(descriptor, record)
        reference = descriptor.get(KEY)
        if reference is None:
            require(run_id is None, "A committed generation dropped action evidence.")
            previous_digest = record["descriptor_sha256"]
            continue
        require(
            reference["parent_descriptor_sha256"] == previous_digest,
            "Action evidence lineage changed.",
        )
        require(
            run_id in (None, reference["run_id"]),
            "Action evidence run identity changed.",
        )
        run_id = reference["run_id"]
        path = (
            capsule_path(work_dir, record["id"], record.get("publication_version", 1))
            / CHUNK_PATH
        )
        require(
            path.is_file()
            and not path.is_symlink()
            and path.stat().st_size == reference["size"],
            "Committed action evidence is missing or changed.",
        )
        chunk = read_action_comparison_chunk(
            path.read_bytes(), expected_sha256=reference["sha256"]
        )
        require(
            chunk.run_id == run_id
            and len(chunk.observations) == reference["observations"]
            and all(
                row.generation == record["generation"] for row in chunk.observations
            ),
            "Action evidence count, run or generation changed.",
        )
        require(
            dict(chunk.source_identity).get("parent_descriptor_sha256")
            == previous_digest,
            "Action evidence source differs from its publication lineage.",
        )
        require(
            all(
                dict(row.policy_identity) == policy_identity(reference["policy"])
                for row in chunk.observations
            ),
            "Action evidence policy differs from the publication contract.",
        )
        for observation in chunk.observations:
            require(
                observation.observation_id not in observation_ids,
                "Duplicate committed action observation.",
            )
            observation_ids.add(observation.observation_id)
        previous_digest = record["descriptor_sha256"]
        yield chunk
