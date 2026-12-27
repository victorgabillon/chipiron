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
    from .pipeline_artifacts import (
        MorpionPipelineDatasetStatusArtifact,
        MorpionPipelineStageClaim,
    )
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


def source_identity(
    state: MorpionBootstrapRunState,
    generation: int,
    *,
    record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Use actual source wires; projection callers may reuse their verified record."""
    if is_live(state):
        selected = _record(state, generation) if record is None else record
        return dict(selected["source"])
    if record is not None:
        return {
            key: record[key]
            for key in ("id", "descriptor_sha256", "scientific_identity")
        }
    from .reevaluation_transaction import source_identity as durable_source_identity

    return durable_source_identity(state, generation)


def is_live(state: MorpionBootstrapRunState) -> bool:
    """Explicit fresh live mode never follows the durable capsule path."""
    from .live_state import KEY as LIVE

    return bool(state.metadata.get(LIVE, {}).get("mode") == "live")


def source_binding(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState, generation: int
) -> dict[str, Any]:
    """Authenticate the admitted descriptor before capturing its model/configuration."""
    record = _record(state, generation)
    if is_live(state):
        from .continuous_publication import source
        from .live_source import read_source

        descriptor = read_source(paths, state, source(paths, state, generation))
        return {
            "source_model": descriptor["model"],
            "source_config_sha256": descriptor["bootstrap_config_hash"],
        }
    descriptor = validate_capsule(paths.work_dir, record)
    return {
        "source_model_pins": descriptor["model_pins"],
        "source_config_sha256": descriptor["bootstrap_config_hash"],
    }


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
            "source_config_sha256",
        }
        | ({"source_model"} if is_live(state) else {"source_model_pins"})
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
        admission["schema_version"] == (3 if is_live(state) else 2 if continuous else 1)
        and isinstance(admission["schema_version"], int)
        and not isinstance(admission["schema_version"], bool),
        "Unsupported Dataset proposal.",
    )
    require(
        admission["identity"] == _identity(state), "Dataset workspace/epoch mismatch."
    )
    require(
        admission["generation"]
        == (record["source"]["generation"] if is_live(state) else record["generation"])
        and admission["source"]
        == source_identity(state, admission["generation"], record=record),
        "Dataset scientific source identity mismatch.",
    )


def _validate_rows(
    paths: MorpionBootstrapPaths,
    proposal: dict[str, Any],
    state: MorpionBootstrapRunState | None = None,
) -> Path:
    admission = proposal["admission"]
    directory = _directory(paths, admission["attempt_id"])
    rows = inside(paths.work_dir, paths.relative_to_work_dir(directory / "rows.jsonl"))
    require(
        rows.is_file()
        and rows.stat().st_size == proposal["rows_bytes"]
        and file_digest(rows) == proposal["rows_sha256"],
        "Accepted Dataset rows missing, incomplete or changed.",
    )
    _validate_mixed_rows(paths, rows, admission, state)
    return rows


def _validate_mixed_rows(
    paths: MorpionBootstrapPaths,
    rows: Path,
    admission: dict[str, Any],
    state: MorpionBootstrapRunState | None = None,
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
    if admission["schema_version"] == 3:
        require(
            state is not None and is_live(state),
            "Live Dataset requires explicit current state.",
        )
        assert state is not None
        binding = source_binding(paths, state, admission["generation"])
        require(
            all(admission.get(key) == value for key, value in binding.items()),
            "Dataset source model/configuration mismatch.",
        )
        from .continuous_contract import Source
        from .live_inputs import authenticate_dataset_rows

        authenticate_dataset_rows(
            paths,
            state,
            Source.from_metadata(admission["source"]),
            rows,
            admission["options"],
        )
        return
    expected = admission["source"]["scientific_identity"]
    require(
        mixed == (expected.get("scientific_contract") == MIXED_SOURCE_CONTRACT),
        "Dataset source policy differs from its admitted source.",
    )
    if not mixed:
        return
    from .pipeline_memory import reader_cache_directory
    from .sharded_training_reader import ShardedTrainingGenerationView

    state = load_bootstrap_run_state(paths.run_state_path) if state is None else state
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
        _validate_rows(paths, proposal, state)
        if not is_live(state):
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


def admit_dataset_owned(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    args: MorpionBootstrapArgs,
    manifest: MorpionPipelineGenerationManifest,
    claim: MorpionPipelineStageClaim,
) -> tuple[MorpionBootstrapRunState, DatasetAttempt]:
    """Prepare admission under caller ownership; caller commits returned state.

    Claim creation/release, current authority selection and scientific save belong
    to the caller. An accepted generation is projected instead of readmitted.
    """
    from .continuous_publication import enabled as continuous_enabled
    from .execution_profile import require_args_profile

    require_args_profile(args, stage="dataset_admission", state=state)
    generation = manifest.generation
    require(enabled(state), "Dataset publication is not enabled.")
    require(
        claim.generation == generation and claim.stage == "dataset",
        "Dataset claim source differs.",
    )
    require(ACCEPTED not in _record(state, generation), "Dataset is already accepted.")
    options = dataset_options(args)
    if state.metadata.get(PUBLICATION_KEY, {}).get("evaluator_contract") or is_live(
        state
    ):
        require(
            options["dataset_confidence_policy"] == "selected_value_v2",
            "Activation workspaces require selected-value-v2 Dataset confidence.",
        )
    if is_live(state):
        require(
            manifest.tree_snapshot_path is None
            and manifest.runtime_checkpoint_path is None,
            "Live Dataset cannot claim a closed checkpoint source.",
        )
    else:
        validate_manifest_publication(paths.work_dir, manifest)
    binding = source_binding(paths, state, generation)
    identifier = uuid.uuid4().hex
    admission = {
        "schema_version": 1,
        "attempt_id": identifier,
        "identity": _identity(state),
        "source": source_identity(state, generation),
        "generation": generation,
        "options": options,
        "claim_id": claim.claim_id,
        **binding,
    }
    if continuous_enabled(state):
        from .continuous_dataset import admit_owned
        from .continuous_lifecycle import remember_admission

        state, admission = admit_owned(paths, state, args, admission, claim)
        if is_live(state):
            admission = {**admission, "schema_version": 3}
        state = remember_admission(paths, state, admission)
    else:
        require(not is_live(state), "Live Dataset requires continuous admission.")
        from .learning_policy import validate_continual_context
        from .learning_schedule import window

        if window(state) is not None or args.learning_schedule is not None:
            validate_continual_context(
                paths, state, args.continual_learning, args.learning_schedule
            )
    _validate_binding(state, admission, _record(state, generation))
    staging = _directory(paths, identifier, private=True)
    staging.mkdir(parents=True, exist_ok=False)
    return state, DatasetAttempt(admission, staging / "rows.jsonl")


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
            try:
                state, attempt = admit_dataset_owned(
                    paths, state, args, manifest, claim
                )
            except BaseException:
                # No scientific acceptance occurred; release only this claim.
                release_owned_pipeline_stage_claim(
                    claim_path=claim_path, claim_id=claim.claim_id
                )
                raise
            if continuous_enabled(state):
                save_bootstrap_run_state(state, paths.run_state_path, durable=True)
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
    *,
    state: MorpionBootstrapRunState | None = None,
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
    _validate_mixed_rows(paths, rows, attempt.admission, state)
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


def accept_dataset_owned(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    reference: dict[str, Any],
    *,
    preparation_args: MorpionBootstrapArgs | None = None,
) -> MorpionBootstrapRunState:
    """Validate supplied state; caller retains source pins, lease and scientific save."""
    from .checkpoint_patch_receipts import receipt_ledger
    from .managed_sessions import require_managed_execution

    require_managed_execution(paths, state)
    # Live cursor progress precedes the next recovery cut. Source/transaction
    # validation below uses that current authority, not the old checkpoint ledger.
    if not is_live(state):
        receipt_ledger(state)
    proposal = _proposal(paths, reference)
    admission = proposal["admission"]
    generation = admission["generation"]
    record = _record(state, generation)
    _validate_binding(state, admission, record)
    completed = _completion(paths, proposal)
    if is_live(state):
        require(
            completed.tree_snapshot_path is None
            and completed.runtime_checkpoint_path is None,
            "Live Dataset cannot claim a closed checkpoint source.",
        )
    else:
        require(
            (completed.tree_snapshot_path, completed.runtime_checkpoint_path)
            == (record["tree_snapshot_path"], record["checkpoint_path"]),
            "Dataset completion source mismatch.",
        )
    binding = source_binding(paths, state, generation)
    require(
        all(admission.get(key) == value for key, value in binding.items()),
        "Dataset source model/configuration mismatch.",
    )
    rows = _validate_rows(paths, proposal, state)
    sync_artifact(rows.parent, paths.work_dir)
    previous = record.get(ACCEPTED)
    require(
        previous is None or previous == reference,
        "Conflicting accepted Dataset attempt.",
    )
    manifest_path = paths.pipeline_manifest_path_for_generation(generation)
    manifest = load_pipeline_manifest(manifest_path) if manifest_path.exists() else None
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
            is_live(state)
            or (
                manifest is not None
                and manifest.tree_snapshot_path == record["tree_snapshot_path"]
                and manifest.training_status in {"not_started", "failed"}
            ),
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
    return state


def accept_dataset(
    paths: MorpionBootstrapPaths,
    reference: dict[str, Any],
    *,
    preparation_args: MorpionBootstrapArgs | None = None,
) -> MorpionPipelineGenerationManifest:
    """Retain ordinary durable ownership, acceptance save and projection repair."""
    from .generation_publication_io import growth_receipt_ownership

    with (
        growth_receipt_ownership(
            paths, wait=True, wait_until=_acceptance_deadline(paths, reference)
        ),
        ExitStack() as pins,
    ):
        state = load_bootstrap_run_state(paths.run_state_path)
        proposal = _proposal(paths, reference)
        generation = proposal["admission"]["generation"]
        record = _record(state, generation)
        pins.enter_context(
            generation_read_pin(paths.work_dir / record["tree_snapshot_path"])
        )
        proposed = accept_dataset_owned(
            paths, state, reference, preparation_args=preparation_args
        )
        if proposed is not state:
            save_bootstrap_run_state(proposed, paths.run_state_path, durable=True)
        else:
            sync_artifact(paths.run_state_path, paths.work_dir)
        path = paths.pipeline_manifest_path_for_generation(generation)
        result = project_dataset(
            paths,
            proposed,
            generation,
            load_pipeline_manifest(path) if path.exists() else None,
        )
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
    _validate_rows(paths, proposal, state)
    return {
        "reference": reference,
        "source": proposal["admission"]["source"],
        "rows_sha256": proposal["rows_sha256"],
        "rows_bytes": proposal["rows_bytes"],
    }
