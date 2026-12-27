"""Owned lifecycle reconciliation for the six continuous slots.

No process is killed here. Native managed shutdown proves quiescence; immutable
claim evidence then fences retries without replacing source, parents or clocks.
"""

import math
import time
from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from . import continuous_publication as publication
from . import continuous_transitions as transitions
from .continuous_contract import (
    Budget,
    ControlRecord,
    Disposition,
    JobRecord,
    Reservation,
    record_ref,
    require,
)
from .generation_publication_io import (
    GrowthOwnershipBlockingIOError,
    growth_receipt_ownership,
    read_object,
)
from .run_state import load_bootstrap_run_state, save_bootstrap_run_state

if TYPE_CHECKING:
    from .bootstrap_paths import MorpionBootstrapPaths
    from .pipeline_artifacts import MorpionPipelineStageClaim
    from .run_state import MorpionBootstrapRunState


def remaining(paths: MorpionBootstrapPaths, job: JobRecord) -> Budget:
    """Validate both original clocks in the monitor as well as worker processes."""
    from .managed_sessions import _local_identity

    record = publication.read_record(paths, job.payload.budget, job.context)
    require(
        isinstance(record, ControlRecord) and isinstance(record.payload, Budget),
        "Missing original job allowance.",
    )
    assert isinstance(record, ControlRecord) and isinstance(record.payload, Budget)
    budget = record.payload
    clock = publication.read_ref(paths, budget.clock_evidence)
    local = _local_identity()
    require(
        all(clock["owner"][k] == local[k] for k in ("host", "boot", "pid_namespace")),
        "Original job clock belongs to another host/boot/namespace.",
    )
    end, wall = clock["deadline"], clock["utc_deadline"]
    require(
        all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in (end, wall)
        ),
        "Invalid original job clocks.",
    )
    left = end - time.monotonic()
    require(
        0 < left <= budget.max_job_seconds and abs(left - (wall - time.time())) < 5,
        "Original job allowance exhausted or clocks disagree.",
    )
    return budget


def preparation_deadline(record: dict[str, Any]) -> float:
    """Reject expired/rebooted or inconsistent clocks rather than extending a job."""
    from .persistent_worker_state import monitored_identity

    current = monitored_identity()
    require(
        record["owner"]["boot"] == current["boot"],
        "Preparation clock predates this boot",
    )
    end, wall = record["deadline"], record["utc_deadline"]
    require(
        all(
            isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v)
            for v in (end, wall)
        ),
        "Invalid preparation deadline",
    )
    left = end - time.monotonic()
    require(
        abs(left - (wall - time.time())) < 5 and left > 0,
        "Preparation allowance exhausted or clock changed",
    )
    return float(end)


def reader_deadline(paths: MorpionBootstrapPaths, job: JobRecord) -> float:
    """Cap the immutable admission clock by the original managed launch allowance."""
    from .continuous_publication import read_ref
    from .managed_sessions import _number, _read, _reader

    budget = remaining(paths, job)
    end = preparation_deadline(read_ref(paths, budget.clock_evidence))
    launch = _read(paths, read_ref(paths, job.payload.managed_launch), _reader())
    allowance = min(
        _number(launch["authorized_seconds"]) - _number(launch["consumed_seconds"]),
        _number(launch["supervisor_limit_seconds"]),
    )
    deadline = min(end, _number(launch["started_monotonic_s"]) + allowance)
    require(time.monotonic() < deadline, "Continuous reader allowance exhausted.")
    return deadline


def dead(paths: MorpionBootstrapPaths, job: JobRecord) -> None:
    """TTL and a missing claim file never establish worker death."""
    # Deferred runtime import: both modules are initialized before this call.
    from .learning_worker import require_quiescent  # pylint: disable=cyclic-import
    from .managed_sessions import _local_identity

    claim = publication.read_ref(paths, job.payload.claim)
    previous = claim.get("metadata", {}).get("learning_worker")
    require(isinstance(previous, dict), "Missing immutable worker proof.")
    assert isinstance(previous, dict)
    require_quiescent(previous, {**previous, **_local_identity()})


def authenticate(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    action: transitions.Transition,
) -> None:
    """Authenticate lifecycle commands before the sole publication facade applies."""
    frame = publication.load_frame(paths, state)
    records = publication.slot_records(paths, frame)
    active_refs = {frame.state.dataset_job, frame.state.cohort}
    if frame.state.reserved_promotion is not None:
        reserved = records[frame.state.reserved_promotion]
        assert isinstance(reserved.payload, Reservation)
        if reserved.payload.phase == "COMPARING":
            active_refs.add(reserved.payload.comparison_job)
    jobs = [
        r
        for ref, r in records.items()
        if ref in active_refs and isinstance(r, JobRecord)
    ]
    if isinstance(action, transitions.Admission) and action.opened:
        for job in jobs:
            dead(paths, job)
            remaining(paths, job)
            publication.authenticate_source(paths, state, job.payload.source)
    if isinstance(action, (transitions.Suspend, transitions.Discard)):
        for job in jobs:
            dead(paths, job)
    if isinstance(action, transitions.Retry):
        dead(paths, action.previous)
        old = remaining(paths, action.previous)
        new = remaining(paths, action.job)
        require(
            replace(
                new, launch=old.launch, consumed_job_seconds=old.consumed_job_seconds
            )
            == old
            and new.consumed_job_seconds >= old.consumed_job_seconds,
            "Retry renewed the original allowance.",
        )
        publication.authenticate_job(paths, state, action.job)


def apply(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    action: transitions.Transition,
) -> MorpionBootstrapRunState:
    """Propose one lifecycle transition for the caller's existing durable save."""
    frame = publication.load_frame(paths, state)
    current = transitions.Boundary(
        frame.context, frame.state.revision, publication.cycle(state)
    )
    updated = publication.apply_owned(paths, state, current, action)
    require(
        not isinstance(updated, transitions.NoWork), "Lifecycle transition refused."
    )
    assert not isinstance(updated, transitions.NoWork)
    return updated


def close_admission(
    paths: MorpionBootstrapPaths, *, deadline: float | None = None
) -> bool:
    """Try once before ACK; bounded retries are permitted only after native reap.

    Never block on Growth while a supervisor may need our acknowledgement to
    release it. A missed deadline leaves closure explicitly unproven.
    """
    if not publication.enabled(load_bootstrap_run_state(paths.run_state_path)):
        return True
    while deadline is None or time.monotonic() < deadline:
        try:
            with growth_receipt_ownership(paths, create=False):
                state = load_bootstrap_run_state(paths.run_state_path)
                if publication.load_frame(paths, state).state.admission_open:
                    state = apply(paths, state, transitions.Admission(False))
                    save_bootstrap_run_state(state, paths.run_state_path, durable=True)
                return True
        except GrowthOwnershipBlockingIOError:
            if deadline is None:
                return False
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    return False


def suspend_owned(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> MorpionBootstrapRunState:
    """After positive native reap, keep unresolved pins in the managed close save."""
    if not publication.enabled(state):
        return state
    # Closing and suspension are one transition here if shutdown was interrupted.
    # The native monitor normally commits the close before it acknowledges TERM.
    frame = publication.load_frame(paths, state)
    require(
        not frame.state.admission_open,
        "Continuous admission was not closed before suspension.",
    )
    return apply(paths, state, transitions.Suspend())


def resume_owned(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> MorpionBootstrapRunState:
    """Reconcile every original job before a new managed launch can spawn workers."""
    if (
        not publication.enabled(state)
        or publication.load_frame(paths, state).state.admission_open
    ):
        return state
    return apply(paths, state, transitions.Admission(True))


def retry_owned(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    previous: JobRecord,
    claim: MorpionPipelineStageClaim,
) -> tuple[MorpionBootstrapRunState, JobRecord]:
    """Rebind a proven-dead job to the new claim, retaining its original clock."""
    from .managed_sessions import KEY as MANAGED

    old = remaining(paths, previous)
    clock = publication.read_ref(paths, old.clock_evidence)
    launch = publication.put_proof(paths, state.metadata[MANAGED]["active"])
    budget = publication.put_record(
        paths,
        ControlRecord(
            previous.context,
            replace(
                old,
                launch=launch,
                consumed_job_seconds=max(
                    old.consumed_job_seconds,
                    old.max_job_seconds - (clock["deadline"] - time.monotonic()),
                ),
            ),
        ),
    )
    claim_path = (
        paths.pipeline_dataset_claim_path_for_generation(claim.generation)
        if claim.stage == "dataset"
        else paths.pipeline_training_claim_path_for_generation(claim.generation)
    )
    job = JobRecord(
        previous.context,
        replace(
            previous.payload,
            claim=publication.put_proof(paths, read_object(claim_path)),
            managed_launch=launch,
            budget=budget,
            status="ADMITTED",
        ),
    )
    return apply(paths, state, transitions.Retry(previous, job)), job


def require_settled(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> None:
    """Refuse to import pending work, debt, cache authority or cutover."""
    if not publication.enabled(state):
        return
    frame = publication.load_frame(paths, state)
    publication.slot_records(paths, frame)
    require(
        all(
            getattr(frame.state, k) is None
            for k in (
                "pending_source",
                "dataset_job",
                "ready",
                "cohort",
                "reserved_promotion",
                "pending_promotion",
                "learning_debt",
                "promotion_debt",
            )
        ),
        "Unsettled continuous slots/debts prevent fork.",
    )


def settled_discard(paths: MorpionBootstrapPaths) -> None:
    """Explicit operator action; never invoked automatically by stop or fork."""
    with growth_receipt_ownership(paths, create=False):
        state = load_bootstrap_run_state(paths.run_state_path)
        from .managed_sessions import KEY as MANAGED

        require(
            state.metadata[MANAGED]["active"] is None,
            "Settled discard requires a closed managed session.",
        )
        frame = publication.load_frame(paths, state)
        records = publication.slot_records(paths, frame)
        subjects = [
            r
            for r in (
                frame.state.pending_source,
                frame.state.dataset_job,
                frame.state.ready,
                frame.state.cohort,
                frame.state.pending_promotion,
            )
            if r is not None
        ]
        if frame.state.reserved_promotion is not None:
            reservation = records[frame.state.reserved_promotion]
            assert isinstance(reservation.payload, Reservation)
            subjects.append(reservation.payload.opportunity)
        state = apply(paths, state, transitions.Discard())
        _release_published_claims(paths, state)
        for subject in subjects:
            state = publication.attach_disposition(
                paths,
                state,
                Disposition(
                    subject, "settled_discard", None, frame.state.learning_debt
                ),
            )
        save_bootstrap_run_state(state, paths.run_state_path, durable=True)
        # The durable discard precedes deletion. Only the exact proven-dead
        # attempts are moved out of publication namespaces; scientific accepts
        # and compact failure evidence remain untouched.
        import os

        from .continuous_contract import Ref
        from .generation_publication_io import sync_artifact
        from .worker_result_io import publication_record

        for job in records.values():
            if not isinstance(job, JobRecord):
                continue
            if job.payload.stage == "COMPARE":
                if job.payload.status == "SUSPENDED":
                    release_dead_claim(paths, job)
                continue
            release_dead_claim(paths, job)
            source = publication_record(state, job.payload.source.generation)
            accepted = source.get(
                "accepted_training"
                if job.payload.stage == "TRAIN"
                else "accepted_dataset"
            )
            namespace = (
                "training_publications_v1"
                if job.payload.stage == "TRAIN"
                else "dataset_publications_v1"
            )
            for raw in source.get("continuous_admissions", []):
                attempt = publication.read_ref(paths, Ref.from_metadata(raw))
                original = publication.read_record(
                    paths,
                    Ref.from_metadata(attempt["continuous_admission"]),
                    frame.context,
                )
                assert isinstance(original, JobRecord)
                if original.payload.id != job.payload.id or (
                    accepted is not None
                    and accepted["attempt_id"] == attempt["attempt_id"]
                ):
                    continue
                for area in ("staging", "objects"):
                    directory = (
                        paths.work_dir / namespace / area / attempt["attempt_id"]
                    )
                    if directory.exists():
                        destination = (
                            paths.pipeline_dir
                            / "continuous_v1/discarded"
                            / namespace
                            / area
                            / attempt["attempt_id"]
                        )
                        require(
                            not directory.is_symlink() and not destination.exists(),
                            "Conflicting discard destination.",
                        )
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        os.rename(directory, destination)
                        sync_artifact(destination, paths.work_dir)

    # Artifact leases precede Growth ownership; never invert that lock order.
    # Deferred runtime import: both modules are initialized before this call.
    from . import prepared_dataset, prepared_dataset_storage  # pylint: disable=cyclic-import

    state = load_bootstrap_run_state(paths.run_state_path)
    for key in tuple(prepared_dataset_storage.entries(state)):
        require(
            prepared_dataset.retire(paths, key), "Discarded Dataset is still leased."
        )


def _release_published_claims(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> None:
    """Settle publication-before-release deaths even after their slots were cleared.

    Only an exact immutable admission can authorize releasing its surviving
    claim. The worker must positively be dead; publication and TTL are not proof.
    Repeating discard after its durable save uses these same retained receipts.
    """
    from .continuous_contract import Ref
    from .generation_publication_io import publication_records

    for source in publication_records(state.metadata):
        for raw in source.get("continuous_admissions", []):
            admission = publication.read_ref(paths, Ref.from_metadata(raw))
            job = publication.read_record(
                paths,
                Ref.from_metadata(admission["continuous_admission"]),
                publication.context(paths, state),
            )
            assert isinstance(job, JobRecord)
            path = (
                paths.pipeline_dataset_claim_path_for_generation(
                    job.payload.source.generation
                )
                if job.payload.stage in {"EXTRACT", "PREPARE"}
                else paths.pipeline_training_claim_path_for_generation(
                    job.payload.source.generation
                )
            )
            if path.exists() and read_object(path) == publication.read_ref(
                paths, job.payload.claim
            ):
                release_dead_claim(paths, job)


def remember_admission(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    admission: dict[str, Any],
) -> MorpionBootstrapRunState:
    """Keep the exact retry recipe in its source receipt, before the single save."""
    from .worker_result_io import with_source_reference

    proof = publication.put_proof(paths, admission).to_metadata()
    return with_source_reference(
        state, admission["generation"], "continuous_admissions", proof
    )


def release_dead_claim(paths: MorpionBootstrapPaths, job: JobRecord) -> None:
    """Release only the exact proven-dead claim, even if its TTL has not expired."""
    from .pipeline_claims import release_owned_pipeline_stage_claim

    dead(paths, job)
    claim = publication.read_ref(paths, job.payload.claim)
    path = (
        paths.pipeline_dataset_claim_path_for_generation(job.payload.source.generation)
        if job.payload.stage in {"EXTRACT", "PREPARE"}
        else paths.pipeline_training_claim_path_for_generation(
            job.payload.source.generation
        )
    )
    if path.exists():
        require(read_object(path) == claim, "A different claim owns this job.")
        release_owned_pipeline_stage_claim(claim_path=path, claim_id=claim["claim_id"])


def recover_preparation(paths: MorpionBootstrapPaths) -> None:
    """Fence a dead producer before restarting its already accepted Dataset."""
    from . import prepared_dataset_storage as storage
    from .persistent_worker_state import monitored_identity
    from .pipeline_claims import claim_pipeline_stage

    with growth_receipt_ownership(paths, wait=True):
        state = load_bootstrap_run_state(paths.run_state_path)
        if not publication.enabled(state):
            return
        frame = publication.load_frame(paths, state)
        if frame.state.dataset_job is None or not frame.state.admission_open:
            return
        job = publication.read_record(paths, frame.state.dataset_job, frame.context)
        assert isinstance(job, JobRecord)
        if job.payload.stage != "PREPARE":
            return
        previous = publication.read_ref(paths, job.payload.claim)
        if previous["metadata"]["learning_worker"] == monitored_identity():
            publication.authenticate_job(paths, state, job)
            return
        budget = remaining(paths, job)
        release_dead_claim(paths, job)
        clock = publication.read_ref(paths, budget.clock_evidence)
        claim = claim_pipeline_stage(
            generation=job.payload.source.generation,
            stage="dataset",
            claim_path=paths.pipeline_dataset_claim_path_for_generation(
                job.payload.source.generation
            ),
            ttl_seconds=clock["deadline"] - time.monotonic(),
            owner=None,
            metadata={"learning_worker": monitored_identity()},
        )
        state, retried = retry_owned(paths, state, job, claim)
        from .worker_result_io import DATASET_NAMESPACE, read_proposal

        assert retried.payload.accepted_dataset is not None
        original = read_proposal(
            paths,
            retried.payload.accepted_dataset.to_metadata(),
            namespace=DATASET_NAMESPACE,
        )["admission"]
        state = remember_admission(
            paths,
            state,
            {
                **original,
                "claim_id": claim.claim_id,
                "continuous_admission": record_ref(retried).to_metadata(),
            },
        )
        data = storage.entries(state)
        key = retried.payload.accepted_dataset.descriptor_sha256
        record = data[key]
        data[key] = {
            **record,
            "dataset_claim_id": claim.claim_id,
            "owner": monitored_identity(),
            "phase": "PREPARING",
        }
        save_bootstrap_run_state(
            storage.updated(state, data), paths.run_state_path, durable=True
        )


def prepare_dispatch(paths: MorpionBootstrapPaths, *, training: bool) -> bool:
    """Reconcile dead ownership, or defer dispatch without admitting any work."""
    with ExitStack() as ownership:
        try:
            ownership.enter_context(growth_receipt_ownership(paths))
        except GrowthOwnershipBlockingIOError:
            # Only acquisition is recoverable. The existing persistent poll will
            # reload authority; errors in the owned transaction remain fatal.
            return False
        state = load_bootstrap_run_state(paths.run_state_path)
        frame = publication.load_frame(paths, state)
        ref = frame.state.cohort if training else frame.state.dataset_job
        if ref is not None and frame.state.admission_open:
            job = publication.read_record(paths, ref, frame.context)
            assert isinstance(job, JobRecord)
            remaining(paths, job)
            release_dead_claim(paths, job)
    return True
