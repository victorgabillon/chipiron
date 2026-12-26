"""Bind incremental action evidence to the existing Growth capsule authority."""

import hashlib
from typing import TYPE_CHECKING, Any

from .action_comparisons import (
    CHUNK_PATH,
    CONTRACT,
    KEY,
    ActionComparisonChunk,
    read_action_comparison_chunk,
)
from .generation_publication_io import (
    capsule_path,
    publication_records,
    read_committed_descriptor,
    require,
    validate_action_reference,
)
from .runtime.selective_rollouts import policy_identity
from .runtime_capabilities import ActionComparisonRuntime, supports_runtime_capability

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path


def configure_growth_collection(
    runner: object, publication: Any, source: Any, *, for_growth: bool = True
) -> None:
    """Use the committed head as context; no historical tree or dataset scan."""
    from .runtime_capabilities import RolloutOutcomeRuntime

    if supports_runtime_capability(runner, RolloutOutcomeRuntime):
        policy = runner.rollout_outcome_policy()
        if policy is not None:
            from .rollout_outcomes import KEY as OUTCOMES
            from .runtime.rollout_resources import managed_rollout_resources

            require(
                publication is not None and publication.version == 3,
                "Value-only Growth requires closed publication.",
            )
            assert publication is not None
            head = publication_records(source.metadata)[-1]
            reference = read_committed_descriptor(publication.paths.work_dir, head).get(
                OUTCOMES
            )
            require(
                isinstance(reference, dict) and reference["policy"] == policy,
                "Value-only policy must be admitted at fresh genesis.",
            )
            assert isinstance(reference, dict)
            runner.configure_rollout_outcomes(
                run_id=reference["run_id"],
                source_identity={
                    **publication.producer,
                    "parent_descriptor_sha256": head["descriptor_sha256"],
                    "checkpoint_sha256": source.metadata[
                        "checkpoint_bound_reevaluation_v1"
                    ]["checkpoint_sha256"],
                },
                generation=source.generation + 1,
            )
            if for_growth:
                runner.bind_rollout_resources(managed_rollout_resources())
            return
    if not supports_runtime_capability(runner, ActionComparisonRuntime):
        return
    policy = runner.action_comparison_policy()
    if policy is None:
        return
    require(
        publication is not None and publication.version == 3,
        "Selective Growth requires closed durable publication.",
    )
    assert publication is not None
    head = publication_records(source.metadata)[-1]
    descriptor = read_committed_descriptor(publication.paths.work_dir, head)
    reference = descriptor.get(KEY)
    require(
        isinstance(reference, dict) and reference["policy"] == policy,
        "Selective policy must be admitted at fresh genesis; migration is refused.",
    )
    assert isinstance(reference, dict)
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


def iter_action_history(work_dir: Path, state: Any) -> Iterator[ActionComparisonChunk]:
    """Compose sealed ancestors and local commits without relabelling observations.

    An ancestor is visited once by its immutable head identity. Observation IDs,
    not canonical parent/actions, detect duplicates: a new policy or measurement
    under a distinct native event remains legitimate evidence.
    """
    from .derived.provenance import inside
    from .fork_origin import KEY as ORIGIN
    from .fork_upgrade import MAX_IMPORT_DEPTH, imported_source
    from .generation_publication_io import file_digest, read_object
    from .recipe_transition import CONTRACT as RECIPE_CONTRACT
    from .run_state import load_bootstrap_run_state

    visited: set[tuple[str, str]] = set()
    observations: set[str] = set()

    def visit(root: Path, current: Any, depth: int) -> Iterator[ActionComparisonChunk]:
        require(depth < MAX_IMPORT_DEPTH, "Action import ancestry bound exceeded.")
        records = publication_records(current.metadata)
        head = records[-1]
        identity = (head["id"], head["descriptor_sha256"])
        if identity in visited:
            return
        visited.add(identity)
        reference = current.metadata.get(ORIGIN)
        if reference is not None:
            require(
                isinstance(reference, dict)
                and set(reference) == {"path", "sha256"}
                and reference["path"] == "genesis/fork/origin.json",
                "Invalid action history import reference.",
            )
            path = inside(root, reference["path"])
            require(
                file_digest(path) == reference["sha256"]
                and read_object(root / "bootstrap_config.json")["metadata"].get(ORIGIN)
                == reference,
                "Action history origin changed.",
            )
            origin = read_object(path)
            if origin.get("upgrade", {}).get("contract") == RECIPE_CONTRACT:
                source, _, _ = imported_source(root, reference, depth=depth)
                yield from visit(
                    source,
                    load_bootstrap_run_state(source / "run_state.json"),
                    depth + 1,
                )
        for chunk in iter_committed_action_chunks(root, current):
            for observation in chunk.observations:
                require(
                    observation.observation_id not in observations,
                    "Duplicate action observation across fork ancestry.",
                )
                observations.add(observation.observation_id)
            yield chunk

    yield from visit(work_dir, state, 0)
