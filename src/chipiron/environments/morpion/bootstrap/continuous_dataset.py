"""Join Dataset admission and native preparation to continuous authority.

These owned operations return a proposed run state. Their callers retain the
existing Growth lease and perform the one durable scientific acceptance save.
"""

from typing import TYPE_CHECKING, Any

from . import continuous_publication as publication
from . import continuous_transitions as transitions
from . import prepared_dataset_storage as storage
from .continuous_contract import (
    Accepted,
    Budget,
    ControlRecord,
    Job,
    JobRecord,
    Ready,
    ReadyRecord,
    Ref,
    record_ref,
)
from .generation_publication_io import object_digest, read_object, require

if TYPE_CHECKING:
    from .bootstrap_args import MorpionBootstrapArgs
    from .bootstrap_paths import MorpionBootstrapPaths
    from .pipeline_artifacts import MorpionPipelineStageClaim
    from .run_state import MorpionBootstrapRunState


def boundary(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> transitions.Boundary:
    """Use the current owned revision and committed ordinary-cycle clock."""
    frame = publication.load_frame(paths, state)
    return transitions.Boundary(
        frame.context, frame.state.revision, publication.cycle(state)
    )


def job_owned(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    args: MorpionBootstrapArgs,
    claim: MorpionPipelineStageClaim,
    identifier: str,
) -> JobRecord:
    """Capture the original monitored Dataset dispatch clock and immutable claim."""
    from .managed_sessions import KEY as MANAGED
    from .persistent_worker_state import monitored_identity
    from .prepared_dataset_intent import _deadline

    frame = publication.load_frame(paths, state)
    require(args.continual_learning is not None, "Missing finite continuous budgets.")
    assert args.continual_learning is not None
    policy = args.continual_learning
    # Deferred runtime import: both modules are initialized before this call.
    from .continuous_resources import reserve  # pylint: disable=cyclic-import

    output_bytes, scratch_bytes = reserve(paths, state, policy, dataset=True)
    owner = monitored_identity()
    end, wall_end = _deadline(paths, args, claim, owner)
    clock = publication.put_proof(
        paths, {"owner": owner, "deadline": end, "utc_deadline": wall_end}
    )
    launch = publication.put_proof(paths, state.metadata[MANAGED]["active"])
    budget = publication.put_record(
        paths,
        ControlRecord(
            frame.context,
            Budget(
                launch,
                policy.job_budget_seconds,
                0.0,
                clock,
                output_bytes,
                scratch_bytes,
                object_digest(policy.to_metadata()),
            ),
        ),
    )
    return JobRecord(
        frame.context,
        Job(
            identifier,
            "EXTRACT",
            publication.source(paths, state, claim.generation),
            publication.put_proof(
                paths,
                read_object(
                    paths.pipeline_dataset_claim_path_for_generation(claim.generation)
                ),
            ),
            launch,
            budget,
            "ADMITTED",
            None,
            None,
            None,
            None,
            None,
            None,
        ),
    )


def admit_owned(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    args: MorpionBootstrapArgs,
    admission: dict[str, Any],
    claim: MorpionPipelineStageClaim,
) -> tuple[MorpionBootstrapRunState, dict[str, Any]]:
    """Select only the offered source; claims alone never grant extraction authority."""
    require(
        len(storage.entries(state)) < 2, "Continuous Dataset resource_backpressure."
    )
    frame = publication.load_frame(paths, state)
    if frame.state.dataset_job is not None:
        # Deferred runtime import: both modules are initialized before this call.
        from .continuous_lifecycle import retry_owned  # pylint: disable=cyclic-import

        old = publication.read_record(paths, frame.state.dataset_job, frame.context)
        assert isinstance(old, JobRecord) and old.payload.stage == "EXTRACT"
        original = publication.previous_admission(paths, state, old)
        state, job = retry_owned(paths, state, old, claim)
        return state, {
            **original,
            "attempt_id": admission["attempt_id"],
            "claim_id": claim.claim_id,
            "continuous_admission": record_ref(job).to_metadata(),
        }
    job = job_owned(paths, state, args, claim, admission["attempt_id"])
    proposed = publication.apply_owned(
        paths, state, boundary(paths, state), transitions.AdmitDataset(job)
    )
    require(
        not isinstance(proposed, transitions.NoWork),
        "Continuous Dataset admission refused.",
    )
    assert not isinstance(proposed, transitions.NoWork)
    return proposed, {
        **admission,
        "schema_version": 2,
        "continuous_admission": record_ref(job).to_metadata(),
    }


def admitted(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    admission: dict[str, Any],
) -> JobRecord:
    """Resolve the original EXTRACT evidence, including on accepted projection retry."""
    frame = publication.load_frame(paths, state)
    job = publication.read_record(
        paths, Ref.from_metadata(admission["continuous_admission"]), frame.context
    )
    require(isinstance(job, JobRecord), "Missing Dataset admission job.")
    assert isinstance(job, JobRecord)
    require(
        job.payload.stage == "EXTRACT"
        and publication.read_ref(paths, job.payload.claim)["claim_id"]
        == admission["claim_id"]
        and job.payload.source.generation == admission["generation"],
        "Dataset admission binding changed.",
    )
    publication.authenticate_source(paths, state, job.payload.source)
    return job


def accept_owned(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    admission: dict[str, Any],
    accepted: dict[str, Any],
) -> MorpionBootstrapRunState:
    """Bind PREPARE and accepted rows in the same scientific save."""
    job = admitted(paths, state, admission)
    operational = storage.entries(state).get(accepted["descriptor_sha256"])
    require(operational is not None, "Continuous preparation reservation is required.")
    assert operational is not None
    budget_record = publication.read_record(paths, job.payload.budget, job.context)
    assert isinstance(budget_record, ControlRecord) and isinstance(
        budget_record.payload, Budget
    )
    clock = publication.read_ref(paths, budget_record.payload.clock_evidence)
    # Acceptance may never recapture or extend the original dispatch deadline.
    operational = {
        **operational,
        "deadline": clock["deadline"],
        "utc_deadline": clock["utc_deadline"],
    }
    state = storage.updated(
        state, {**storage.entries(state), accepted["descriptor_sha256"]: operational}
    )
    result = publication.apply_owned(
        paths,
        state,
        boundary(paths, state),
        transitions.BindDataset(job, Accepted.from_metadata(accepted)),
    )
    require(
        not isinstance(result, transitions.NoWork),
        "Continuous Dataset completion suspended.",
    )
    assert not isinstance(result, transitions.NoWork)
    return result


def ready_record(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    operational: dict[str, Any],
    job: JobRecord,
) -> ReadyRecord:
    """Map verified native evidence; no legacy annotation is inferred."""
    from .dataset_publication import accepted_dataset_identity

    identity = accepted_dataset_identity(paths, state, job.payload.source.generation)
    value = storage.ready_descriptor(paths, operational)
    require(
        identity["reference"]
        == operational["accepted"]
        == job.payload.accepted_dataset.to_metadata()
        if job.payload.accepted_dataset is not None
        else False,
        "Ready Dataset identity differs.",
    )
    require(value["context"] == job.context.to_metadata(), "Ready context differs.")
    return ReadyRecord(
        job.context,
        Ready(
            Accepted.from_metadata(operational["accepted"]),
            job.payload.source,
            Ref.from_metadata(operational["rows"]),
            Ref.from_metadata(value["rows"]),
            object_digest(value["recipe"]),
            Ref.from_metadata(value["native"]),
            Ref.from_metadata(value["files"]["split.json"]),
            tuple(
                (name, Ref.from_metadata(value["files"][name]))
                for name in sorted(storage.FILES)
            ),
            job.payload.id,
        ),
    )


def ready_owned(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    operational: dict[str, Any],
    ready: ReadyRecord,
) -> MorpionBootstrapRunState:
    """Clear the producer and publish Ready only after native ownership has closed."""
    frame = publication.load_frame(paths, state)
    require(
        frame.state.dataset_job is not None, "Missing authoritative preparation job."
    )
    assert frame.state.dataset_job is not None
    job = publication.read_record(paths, frame.state.dataset_job, frame.context)
    require(
        isinstance(job, JobRecord) and job.payload.stage == "PREPARE",
        "Invalid preparation slot.",
    )
    assert isinstance(job, JobRecord)
    require(
        ready.context == frame.context
        and ready.payload.producer_job_id == job.payload.id
        and ready.payload.accepted_dataset == job.payload.accepted_dataset,
        "Ready producer binding changed.",
    )
    require(
        operational["phase"] == "COMPLETE" and operational["ready"] is not None,
        "Producer completion missing.",
    )
    publication.read_ref(paths, Ref.from_metadata(operational["ready"]))
    result = publication.apply_owned(
        paths, state, boundary(paths, state), transitions.PublishReady(job, ready)
    )
    require(
        not isinstance(result, transitions.NoWork),
        "Continuous Ready publication suspended.",
    )
    assert not isinstance(result, transitions.NoWork)
    return result


def run_live_dataset(
    args: MorpionBootstrapArgs,
    paths: MorpionBootstrapPaths,
    incarnation: str,
    identity: dict[str, Any],
) -> bool:
    """Extract and prepare one live Source without reading the recovery head.

    The native worker owns its original dispatch clock. Short publication sections
    own every live-root read/write; row copying and native lease waits do not.
    An exception retains the admitted job for incarnation failure, never retry.
    """
    from dataclasses import replace
    from datetime import UTC, datetime
    from shutil import copyfileobj

    from chipiron.environments.morpion.learning import (
        load_morpion_supervised_rows_metadata,
    )
    from chipiron.utils.bounded_output import output_allowance, output_file

    from . import dataset_publication as dataset
    from . import live_state
    from .continuous_resources import output_remaining
    from .generation_publication_io import growth_receipt_ownership
    from .live_inputs import accepted_dataset_input, authenticate_dataset_rows
    from .pipeline_artifacts import (
        MorpionPipelineDatasetStatusArtifact,
        MorpionPipelineGenerationManifest,
    )
    from .pipeline_claims import (
        claim_pipeline_stage,
        release_owned_pipeline_stage_claim,
    )
    from .prepared_dataset import _continuous_reader_deadline, prepare_continuous

    claim = None
    claim_path = None
    deadline = None
    try:
        with growth_receipt_ownership(paths, admission=True):
            current = live_state.read_owned(paths, incarnation)
            worker = current["workers"]["dataset_worker"]
            require(worker["identity"] == identity, "Dataset worker identity changed.")
            require(worker["job"] is None, "Dataset worker already has a live job.")
            if current["phase"] != "RUNNING":
                return False
            state = live_state.scientific_state(current)
            generation = publication.dispatch_generation(paths, state, training=False)
            if generation is None:
                return False
            frame = publication.load_frame(paths, state)
            require(frame.state.dataset_job is None, "Unfinished live Dataset job.")
            require(args.continual_learning is not None, "Missing continuous budgets.")
            assert args.continual_learning is not None
            deadline = live_state.acceptance_deadline(current)
            claim_path = paths.pipeline_dataset_claim_path_for_generation(generation)
            require(not claim_path.exists(), "Unreconciled live Dataset claim.")
            claim = claim_pipeline_stage(
                generation=generation,
                stage="dataset",
                claim_path=claim_path,
                ttl_seconds=args.continual_learning.job_budget_seconds,
                metadata={"learning_worker": identity},
            )
            manifest = MorpionPipelineGenerationManifest(
                generation=generation, created_at_utc=datetime.now(UTC).isoformat()
            )
            proposed, attempt = dataset.admit_dataset_owned(
                paths, state, args, manifest, claim
            )
            current = live_state.admit_owned(
                paths,
                incarnation,
                "dataset_worker",
                identity,
                attempt.admission["attempt_id"],
                proposed=proposed,
                expected_revision=current["revision"],
            )
            state = live_state.scientific_state(current)
            job = admitted(paths, state, attempt.admission)
            deadline = min(deadline, _continuous_reader_deadline(paths, job))
            output_bytes = output_remaining(paths, attempt.admission, state=state)

        def read_current() -> MorpionBootstrapRunState:
            return live_state.scientific_state(
                live_state.read_owned(paths, incarnation)
            )

        def publish_owned(proposed: MorpionBootstrapRunState) -> None:
            latest = live_state.read_owned(paths, incarnation)
            live_state.accept_owned(
                paths,
                incarnation,
                "dataset_worker",
                identity,
                attempt.admission["attempt_id"],
                latest["revision"],
                proposed,
                finish=False,
            )

        # The admitted immutable Source is retained by the active continuous job.
        source = job.payload.source
        with output_allowance(attempt.rows_path.parent, output_bytes):
            source_rows = accepted_dataset_input(
                paths, state, source, attempt.admission["options"]
            )
            with (
                source_rows.open("rb") as source_file,
                output_file(attempt.rows_path, "wb") as destination,
            ):
                copyfileobj(source_file, destination)
            authenticate_dataset_rows(
                paths, state, source, attempt.rows_path, attempt.admission["options"]
            )
            metadata = {
                "dataset_rows": load_morpion_supervised_rows_metadata(
                    attempt.rows_path
                )["num_rows"],
                "dataset_rows_bytes": attempt.rows_path.stat().st_size,
            }
            completed = replace(manifest, dataset_status="done", metadata=metadata)
            status = MorpionPipelineDatasetStatusArtifact(
                generation=generation,
                status="done",
                updated_at_utc=datetime.now(UTC).isoformat(),
                metadata=metadata,
            )
            reference = dataset.publish_dataset(
                paths, attempt, completed, status, state=state
            )
        with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
            latest = live_state.read_owned(paths, incarnation)
            proposed = dataset.accept_dataset_owned(
                paths,
                live_state.scientific_state(latest),
                reference,
                preparation_args=args,
            )
            publish_owned(proposed)
            state = read_current()
            frame = publication.load_frame(paths, state)
            require(frame.state.dataset_job is not None, "Missing live PREPARE job.")
            assert frame.state.dataset_job is not None
            prepared = publication.read_record(
                paths, frame.state.dataset_job, frame.context
            )
            require(isinstance(prepared, JobRecord), "Invalid live PREPARE job.")
            assert isinstance(prepared, JobRecord)
        ready = prepare_continuous(
            paths,
            args,
            prepared,
            read_current=read_current,
            publish_owned=publish_owned,
        )
        with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
            latest = live_state.read_owned(paths, incarnation)
            state = live_state.scientific_state(latest)
            frame = publication.load_frame(paths, state)
            require(
                frame.state.dataset_job is None
                and frame.state.ready == record_ref(ready),
                "Live Dataset preparation was not accepted.",
            )
            live_state.finish_job_owned(
                paths,
                incarnation,
                "dataset_worker",
                identity,
                attempt.admission["attempt_id"],
            )
        return True
    finally:
        if claim is not None and claim_path is not None:
            with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
                release_owned_pipeline_stage_claim(
                    claim_path=claim_path, claim_id=claim.claim_id
                )
