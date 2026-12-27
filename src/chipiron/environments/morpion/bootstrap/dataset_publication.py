"""Fenced Dataset proposals; only the existing run-state replacement accepts one.

One reference is attached to the existing scientific publication entry. TTL claims
schedule attempts; they neither certify completion nor protect a reader's lifetime.
"""

import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.learning.target_policy import validate_target_policy
from chipiron.environments.morpion.learning.tree_to_dataset import (
    iter_morpion_supervised_rows_from_path,
    load_morpion_supervised_rows_metadata,
)

from .derived.provenance import atomic_json, inside
from .generation_publication_io import (
    PUBLICATION_KEY,
    GrowthOwnershipBlockingIOError,
    file_digest,
    generation_read_pin,
    publish_directory_if_absent,
    require,
    sync_artifact,
    validate_capsule,
    validate_manifest_publication,
)
from .pipeline_artifacts import (
    MorpionPipelineGenerationManifest,
    load_pipeline_manifest,
    load_pipeline_stage_claim,
    pipeline_dataset_status_from_dict,
    pipeline_dataset_status_to_dict,
    pipeline_manifest_from_dict,
    pipeline_manifest_to_dict,
)
from .pipeline_claims import claim_pipeline_stage, release_owned_pipeline_stage_claim
from .reevaluation_transaction import source_identity
from .run_state import load_bootstrap_run_state, save_bootstrap_run_state
from .worker_result_io import DATASET_NAMESPACE as NAMESPACE
from .worker_result_io import (
    attempt_directory,
    read_proposal,
    result_protocol_enabled,
    with_accepted_result,
)
from .worker_result_io import publication_record as _record
from .worker_result_io import workspace_epoch as _identity

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .bootstrap_args import MorpionBootstrapArgs
    from .bootstrap_paths import MorpionBootstrapPaths
    from .pipeline_artifacts import MorpionPipelineDatasetStatusArtifact
    from .run_state import MorpionBootstrapRunState

KEY = "fenced_dataset"
ACCEPTED = "accepted_dataset"
CONTRACT = {"schema_version": 1}
OPTIONS = (
    "min_depth",
    "min_visit_count",
    "max_rows",
    "use_backed_up_value",
    "require_exact_or_terminal",
    "dataset_family_target_policy",
    "dataset_family_prediction_blend",
    "dataset_confidence_policy",
)


def dataset_options(args: MorpionBootstrapArgs) -> dict[str, Any]:
    """One exact extraction recipe for admission and source-owned live inputs."""
    options = {key: getattr(args, key) for key in OPTIONS}
    if args.dataset_target_source is not None:
        options["dataset_target_source"] = args.dataset_target_source
    if args.value_supervision_policy is not None:
        options["value_supervision_policy"] = args.value_supervision_policy
    if args.dataset_sampling_policy is not None:
        options.update(
            dataset_sampling_policy=args.dataset_sampling_policy,
            validation_fraction=args.validation_fraction,
            validation_seed=args.validation_seed,
        )
    return options


def enabled(state: MorpionBootstrapRunState) -> bool:
    """Require explicit fresh genesis; unsupported markers never become legacy mode."""
    return result_protocol_enabled(state, KEY, ACCEPTED)


def _directory(
    paths: MorpionBootstrapPaths, attempt_id: str, *, private: bool = False
) -> Path:
    return attempt_directory(paths, attempt_id, namespace=NAMESPACE, private=private)


def _proposal(
    paths: MorpionBootstrapPaths, reference: dict[str, Any]
) -> dict[str, Any]:
    return read_proposal(paths, reference, namespace=NAMESPACE)


def _validate_binding(
    state: MorpionBootstrapRunState, admission: dict[str, Any], record: dict[str, Any]
) -> None:
    require(enabled(state), "Fenced Dataset authority is required.")
    from .continuous_publication import enabled as continuous_enabled

    continuous = continuous_enabled(state)
    require(
        set(admission)
        == {
            "schema_version",
            "attempt_id",
            "identity",
            "source",
            "generation",
            "options",
            "claim_id",
            "source_model_pins",
            "source_config_sha256",
        }
        | ({"continuous_admission"} if continuous else set())
        and isinstance(admission["options"], dict)
        and set(admission["options"])
        == (
            set(OPTIONS)
            | (
                {"dataset_sampling_policy", "validation_fraction", "validation_seed"}
                if admission["options"].get("dataset_sampling_policy") is not None
                else set()
            )
            | (
                {"value_supervision_policy"}
                if admission["options"].get("value_supervision_policy") is not None
                else set()
            )
            | (
                {"dataset_target_source"}
                if admission["options"].get("dataset_target_source") is not None
                else set()
            )
        ),
        "Incomplete Dataset admission.",
    )
    validate_target_policy(
        admission["options"].get("dataset_target_source"),
        admission["options"]["use_backed_up_value"],
    )
    require(
        admission["schema_version"] == (2 if continuous else 1)
        and isinstance(admission["schema_version"], int)
        and not isinstance(admission["schema_version"], bool),
        "Unsupported Dataset proposal.",
    )
    require(
        admission["identity"] == _identity(state), "Dataset workspace/epoch mismatch."
    )
    require(
        admission["generation"] == record["generation"]
        and admission["source"]
        == {
            key: record[key]
            for key in ("id", "descriptor_sha256", "scientific_identity")
        },
        "Dataset scientific source identity mismatch.",
    )


def _validate_rows(paths: MorpionBootstrapPaths, proposal: dict[str, Any]) -> Path:
    admission = proposal["admission"]
    directory = _directory(paths, admission["attempt_id"])
    rows = inside(paths.work_dir, paths.relative_to_work_dir(directory / "rows.jsonl"))
    require(
        rows.is_file()
        and rows.stat().st_size == proposal["rows_bytes"]
        and file_digest(rows) == proposal["rows_sha256"],
        "Accepted Dataset rows missing, incomplete or changed.",
    )
    _validate_mixed_rows(paths, rows, admission)
    return rows


def _validate_mixed_rows(
    paths: MorpionBootstrapPaths, rows: Path, admission: dict[str, Any]
) -> None:
    """Bind mixed rows to the same authenticated immutable source on recovery too."""
    from chipiron.environments.morpion.learning.mixed_source import (
        validate_source_policy,
    )

    from .sharded_training_v2_contract import MIXED_SOURCE_CONTRACT

    metadata = load_morpion_supervised_rows_metadata(rows)
    from chipiron.environments.morpion.learning.value_supervision import (
        validate_sampling_policy,
        validate_supervision_metadata,
    )

    require(
        validate_supervision_metadata(metadata)
        == admission["options"].get("value_supervision_policy"),
        "Dataset supervision differs from admitted policy.",
    )
    sampling = metadata.get("dataset_sampling_policy")
    validate_sampling_policy(sampling)
    require(
        sampling == admission["options"].get("dataset_sampling_policy"),
        "Dataset sampling differs from admitted policy.",
    )
    if sampling is not None:
        receipt = metadata["canonical_sampling"]
        require(
            receipt["validation_fraction"]
            == admission["options"]["validation_fraction"]
            and receipt["split_seed"] == admission["options"]["validation_seed"],
            "Dataset sampling split differs from admission.",
        )
    mixed = validate_source_policy(metadata)
    expected = admission["source"]["scientific_identity"]
    require(
        mixed == (expected.get("scientific_contract") == MIXED_SOURCE_CONTRACT),
        "Dataset source policy differs from its admitted source.",
    )
    if not mixed:
        return
    from .pipeline_memory import reader_cache_directory
    from .sharded_training_reader import ShardedTrainingGenerationView

    state = load_bootstrap_run_state(paths.run_state_path)
    record = _record(state, admission["generation"])
    require(
        admission["source"]
        == {
            key: record[key]
            for key in ("id", "descriptor_sha256", "scientific_identity")
        },
        "Mixed Dataset admission no longer matches its source.",
    )
    with ShardedTrainingGenerationView(
        inside(paths.work_dir, record["tree_snapshot_path"]),
        cache_dir=reader_cache_directory(work_dir=paths.work_dir),
        allow_closed_snapshot=True,
    ) as view:
        require(
            view.mixed_source is not None
            and metadata["scientific_source_provenance"] == view.provenance,
            "Dataset mixed provenance differs from authenticated Growth evidence.",
        )
        assert view.mixed_source is not None
        for row in iter_morpion_supervised_rows_from_path(rows):
            contract = view.load_value_contracts((row.node_id,))[0]
            confidence = row.metadata["target_confidence"]
            require(
                confidence["source_value_contract"] == contract
                and confidence["direct_prediction_origin"]
                == view.mixed_source.direct_origin(
                    row.node_id, contract["certainties"]["direct"]
                ),
                "Dataset row contradicts its authenticated source values/origins.",
            )


def _completion(
    paths: MorpionBootstrapPaths, proposal: dict[str, Any]
) -> MorpionPipelineGenerationManifest:
    """Validate repair evidence before it can enter the authoritative commit."""
    require(
        set(proposal)
        == {"admission", "rows_sha256", "rows_bytes", "manifest", "status"},
        "Incomplete Dataset proposal.",
    )
    admission = proposal["admission"]
    completed = pipeline_manifest_from_dict(proposal["manifest"])
    status = pipeline_dataset_status_from_dict(proposal["status"])
    expected = paths.relative_to_work_dir(
        _directory(paths, admission["attempt_id"]) / "rows.jsonl"
    )
    require(
        completed.generation == status.generation == admission["generation"]
        and completed.rows_path == expected
        and completed.dataset_status == status.status == "done"
        and completed.metadata == status.metadata
        and completed.metadata["dataset_rows_bytes"] == proposal["rows_bytes"],
        "Dataset completion projection mismatch.",
    )
    return completed


def project_dataset(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    generation: int,
    manifest: MorpionPipelineGenerationManifest | None,
    *,
    verify_rows: bool = False,
    record: dict[str, Any] | None = None,
) -> MorpionPipelineGenerationManifest:
    """Resolve advisory status from accepted evidence; selected consumers hash rows.

    Discovery reads only the small descriptor. It is not an archive integrity scan.
    Existing Training status remains advisory and is not made authoritative here.
    """
    record = _record(state, generation) if record is None else record
    reference = record.get(ACCEPTED)
    if reference is None:
        require(manifest is not None, "Missing unaccepted Dataset discovery manifest.")
        assert manifest is not None
        return replace(manifest, rows_path=None, dataset_status="not_started")
    proposal = _proposal(paths, reference)
    _validate_binding(state, proposal["admission"], record)
    require(
        proposal["admission"]["generation"] == generation,
        "Dataset generation mismatch.",
    )
    completed = _completion(paths, proposal)
    if verify_rows:
        _validate_rows(paths, proposal)
        sync_artifact(paths.run_state_path, paths.work_dir)
    return (
        completed
        if manifest is None
        else replace(
            manifest,
            rows_path=completed.rows_path,
            dataset_status="done",
            metadata={**manifest.metadata, **completed.metadata},
        )
    )


@dataclass(frozen=True)
class DatasetAttempt:
    """Admission captured before reading rows; staging is private to this identity."""

    admission: dict[str, Any]
    rows_path: Path


class DatasetAdmissionContendedError(GrowthOwnershipBlockingIOError):
    """Initial Dataset ownership was not acquired; no work was admitted."""


@contextmanager
def admit_dataset(
    paths: MorpionBootstrapPaths,
    args: MorpionBootstrapArgs,
    manifest: MorpionPipelineGenerationManifest,
    *,
    ttl_seconds: float,
    owner: str | None,
) -> Iterator[DatasetAttempt | MorpionPipelineGenerationManifest]:
    """Use Growth ownership only for admission/release, never during extraction.

    Caller must retain the existing scientific source pin through this context.
    A completed generation is immutable: retry returns it only for identical options.
    """
    from .execution_profile import require_args_profile

    require_args_profile(args, stage="dataset_admission")
    from .generation_publication_io import growth_receipt_ownership

    generation = manifest.generation
    options = dataset_options(args)
    claim_path = paths.pipeline_dataset_claim_path_for_generation(generation)
    result: DatasetAttempt | MorpionPipelineGenerationManifest
    with ExitStack() as admission_stack:
        try:
            admission_stack.enter_context(growth_receipt_ownership(paths))
        except GrowthOwnershipBlockingIOError as exc:
            # Only acquisition is deferred. Transaction, extraction and
            # publication failures retain their existing fatal behavior.
            raise DatasetAdmissionContendedError(*exc.args) from exc
        state = load_bootstrap_run_state(paths.run_state_path)
        require(enabled(state), "Dataset publication is not enabled.")
        if state.metadata.get(PUBLICATION_KEY, {}).get("evaluator_contract"):
            require(
                options["dataset_confidence_policy"] == "selected_value_v2",
                "Activation workspaces require selected-value-v2 Dataset confidence.",
            )
        from .continuous_publication import enabled as continuous_enabled
        from .learning_policy import validate_continual_context
        from .learning_schedule import window

        if not continuous_enabled(state) and (
            window(state) is not None or args.learning_schedule is not None
        ):
            validate_continual_context(
                paths, state, args.continual_learning, args.learning_schedule
            )
        record = _record(state, generation)
        if ACCEPTED in record:
            proposal = _proposal(paths, record[ACCEPTED])
            require(
                proposal["admission"]["options"] == options,
                "Conflicting Dataset configuration for accepted generation.",
            )
            result = project_dataset(
                paths, state, generation, manifest, verify_rows=True
            )
            _repair(paths, result, proposal)
            release_owned_pipeline_stage_claim(
                claim_path=claim_path, claim_id=proposal["admission"]["claim_id"]
            )
            attempt = None
        else:
            descriptor = validate_capsule(paths.work_dir, record)
            validate_manifest_publication(paths.work_dir, manifest)
            # Deferred runtime import: both modules are initialized before this call.
            from .learning_worker import claim_metadata  # pylint: disable=cyclic-import

            worker_metadata = claim_metadata(paths, state, generation, claim_path)
            claim = claim_pipeline_stage(
                generation=generation,
                stage="dataset",
                claim_path=claim_path,
                ttl_seconds=ttl_seconds,
                owner=owner,
                metadata=worker_metadata,
            )
            identifier = uuid.uuid4().hex
            admission = {
                "schema_version": 1,
                "attempt_id": identifier,
                "identity": _identity(state),
                "source": source_identity(state, generation),
                "generation": generation,
                "options": options,
                "claim_id": claim.claim_id,
                "source_model_pins": descriptor["model_pins"],
                "source_config_sha256": descriptor["bootstrap_config_hash"],
            }
            if continuous_enabled(state):
                # Deferred runtime import: both modules are initialized before this call.
                from .continuous_dataset import (  # pylint: disable=cyclic-import
                    admit_owned,
                )

                # Deferred until runtime: resource accounting reads Dataset admissions.
                from .continuous_resources import (
                    AdmissionDeferredError,  # pylint: disable=cyclic-import
                )

                try:
                    state, admission = admit_owned(paths, state, args, admission, claim)
                except AdmissionDeferredError:
                    # No admitted job exists. Release only this advisory claim;
                    # pending Source, debt and existing consumers remain unchanged.
                    release_owned_pipeline_stage_claim(
                        claim_path=claim_path, claim_id=claim.claim_id
                    )
                    raise
                # Deferred runtime import: both modules are initialized before this call.
                from .continuous_lifecycle import (  # pylint: disable=cyclic-import
                    remember_admission,
                )

                state = remember_admission(paths, state, admission)
                save_bootstrap_run_state(state, paths.run_state_path, durable=True)
            staging = _directory(paths, identifier, private=True)
            staging.mkdir(parents=True, exist_ok=False)
            attempt = DatasetAttempt(admission, staging / "rows.jsonl")
            result = attempt
    try:
        yield result
    finally:
        if attempt is not None:
            # A replacement's claim must survive the old worker's late cleanup.
            try:
                with growth_receipt_ownership(paths, wait=True):
                    release_owned_pipeline_stage_claim(
                        claim_path=claim_path, claim_id=attempt.admission["claim_id"]
                    )
            except BlockingIOError:
                pass  # Advisory claim may expire; never obscure accepted state.


def publish_dataset(
    paths: MorpionBootstrapPaths,
    attempt: DatasetAttempt,
    manifest: MorpionPipelineGenerationManifest,
    status: MorpionPipelineDatasetStatusArtifact,
) -> dict[str, Any]:
    """Validate streaming rows, fsync, and publish one immutable create-only proposal."""
    rows = attempt.rows_path
    expected = manifest.metadata["dataset_rows"]
    require(
        sum(1 for _ in iter_morpion_supervised_rows_from_path(rows)) == expected,
        "Dataset output row count mismatch.",
    )
    metadata = load_morpion_supervised_rows_metadata(rows)
    require(
        metadata.get("num_rows") == expected
        and rows.stat().st_size == manifest.metadata["dataset_rows_bytes"],
        "Incomplete Dataset output.",
    )
    _validate_mixed_rows(paths, rows, attempt.admission)
    directory = _directory(paths, attempt.admission["attempt_id"])
    completed = replace(
        manifest, rows_path=paths.relative_to_work_dir(directory / "rows.jsonl")
    )
    proposal = {
        "admission": attempt.admission,
        "rows_sha256": file_digest(rows),
        "rows_bytes": rows.stat().st_size,
        "manifest": pipeline_manifest_to_dict(completed),
        "status": pipeline_dataset_status_to_dict(status),
    }
    atomic_json(rows.parent / "proposal.json", proposal)
    sync_artifact(rows.parent, paths.work_dir)
    directory.parent.mkdir(parents=True, exist_ok=True)
    publish_directory_if_absent(rows.parent, directory, paths.work_dir)
    return {
        "attempt_id": attempt.admission["attempt_id"],
        "descriptor_sha256": file_digest(directory / "proposal.json"),
    }


def _repair(
    paths: MorpionBootstrapPaths,
    manifest: MorpionPipelineGenerationManifest,
    proposal: dict[str, Any],
) -> None:
    """Rebuild projections only from a verified accepted reference, under ownership."""
    atomic_json(
        paths.pipeline_manifest_path_for_generation(manifest.generation),
        pipeline_manifest_to_dict(manifest),
    )
    atomic_json(
        paths.pipeline_dataset_status_path_for_generation(manifest.generation),
        proposal["status"],
    )


def _acceptance_deadline(
    paths: MorpionBootstrapPaths, reference: dict[str, Any]
) -> float | None:
    """Wait only on an admitted job's original allowance, never renew its claim.

    This read authorizes waiting, not acceptance. The owned body reloads and
    verifies all source, claim, session, budget and proposal evidence again.
    Legacy and already accepted projection repairs retain their existing wait.
    """
    from .continuous_publication import authenticate_job, read_ref
    from .continuous_publication import enabled as continuous_enabled

    state = load_bootstrap_run_state(paths.run_state_path)
    if not continuous_enabled(state):
        return None
    admission = _proposal(paths, reference)["admission"]
    if _record(state, admission["generation"]).get(ACCEPTED) == reference:
        return None
    from .continuous_dataset import admitted
    from .continuous_lifecycle import remaining

    job = admitted(paths, state, admission)
    authenticate_job(paths, state, job)
    budget = remaining(paths, job)
    # authenticate_job and remaining validate the immutable original clock.
    # Read its deadline without importing preparation back into publication.
    return float(read_ref(paths, budget.clock_evidence)["deadline"])


def accept_dataset(
    paths: MorpionBootstrapPaths,
    reference: dict[str, Any],
    *,
    preparation_args: MorpionBootstrapArgs | None = None,
) -> MorpionPipelineGenerationManifest:
    """Recheck exact evidence then accept once in the sole authoritative run state."""
    from .checkpoint_patch_receipts import receipt_ledger
    from .generation_publication_io import growth_receipt_ownership

    with (
        growth_receipt_ownership(
            paths, wait=True, wait_until=_acceptance_deadline(paths, reference)
        ),
        ExitStack() as pins,
    ):
        state = load_bootstrap_run_state(paths.run_state_path)
        from .managed_sessions import require_managed_execution

        require_managed_execution(paths, state)
        receipt_ledger(state)
        proposal = _proposal(paths, reference)
        admission = proposal["admission"]
        generation = admission["generation"]
        record = _record(state, generation)
        _validate_binding(state, admission, record)
        completed = _completion(paths, proposal)
        require(
            (completed.tree_snapshot_path, completed.runtime_checkpoint_path)
            == (record["tree_snapshot_path"], record["checkpoint_path"]),
            "Dataset completion source mismatch.",
        )
        pins.enter_context(
            generation_read_pin(paths.work_dir / record["tree_snapshot_path"])
        )
        descriptor = validate_capsule(paths.work_dir, record)
        require(
            (admission["source_model_pins"], admission["source_config_sha256"])
            == (descriptor["model_pins"], descriptor["bootstrap_config_hash"]),
            "Dataset source model/configuration mismatch.",
        )
        rows = _validate_rows(paths, proposal)
        sync_artifact(rows.parent, paths.work_dir)
        previous = record.get(ACCEPTED)
        require(
            previous is None or previous == reference,
            "Conflicting accepted Dataset attempt.",
        )
        manifest_path = paths.pipeline_manifest_path_for_generation(generation)
        manifest = (
            load_pipeline_manifest(manifest_path) if manifest_path.exists() else None
        )
        if previous is None:
            from .continuous_publication import enabled as continuous_enabled
            from .learning_schedule import validate_source

            if continuous_enabled(state):
                # Deferred runtime import: both modules are initialized before this call.
                from .continuous_dataset import (  # pylint: disable=cyclic-import
                    admitted,
                )
                from .continuous_publication import authenticate_job

                authenticate_job(paths, state, admitted(paths, state, admission))
            else:
                validate_source(paths, state, generation)
            claim = load_pipeline_stage_claim(
                paths.pipeline_dataset_claim_path_for_generation(generation)
            )
            require(
                claim.claim_id == admission["claim_id"]
                and claim.generation == generation
                and claim.stage == "dataset",
                "Stale Dataset claim was replaced.",
            )
            # Pending/extracting/failed projections cannot certify another result.
            # An older committed source remains eligible after Growth advances.
            require(
                manifest is not None
                and manifest.tree_snapshot_path == record["tree_snapshot_path"]
                and manifest.training_status in {"not_started", "failed"},
                "Dataset stage is not eligible.",
            )
            state = with_accepted_result(state, generation, ACCEPTED, reference)
            if preparation_args is not None:
                from .prepared_dataset_intent import intent_owned

                state = intent_owned(
                    paths, state, preparation_args, proposal, reference, claim
                )
            if continuous_enabled(state):
                # Deferred runtime import: both modules are initialized before this call.
                from .continuous_dataset import (  # pylint: disable=cyclic-import
                    accept_owned,
                )

                state = accept_owned(paths, state, admission, reference)
            # Accepted result and advisory preparation intent share this durable save.
            save_bootstrap_run_state(state, paths.run_state_path, durable=True)
        else:
            sync_artifact(paths.run_state_path, paths.work_dir)
        result = project_dataset(paths, state, generation, manifest)
        _repair(paths, result, proposal)
        return result


def accepted_dataset_identity(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState, generation: int
) -> dict[str, Any]:
    """Expose verified accepted Dataset input identity to downstream Training."""
    record = _record(state, generation)
    reference = record.get(ACCEPTED)
    require(reference is not None, "Training requires an accepted Dataset.")
    assert reference is not None
    proposal = _proposal(paths, reference)
    _validate_binding(state, proposal["admission"], record)
    _completion(paths, proposal)
    _validate_rows(paths, proposal)
    return {
        "reference": reference,
        "source": proposal["admission"]["source"],
        "rows_sha256": proposal["rows_sha256"],
        "rows_bytes": proposal["rows_bytes"],
    }
