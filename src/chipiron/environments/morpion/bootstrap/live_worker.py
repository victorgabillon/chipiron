"""Live-mode boundaries in the existing supervised persistent worker loop.

No launcher or supervisor lives here. The native monitor owns time/stop decisions;
workers use its existing sessions and the one explicit live scientific authority.
"""

import hashlib
import os
import time
from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.observation import count, observed
from chipiron.environments.morpion.bootstrap.performance_trace import observed_job

from . import live_prediction_origins, live_state
from .derived.provenance import atomic_json
from .generation_publication_io import (
    growth_receipt_ownership,
    growth_tree_ownership,
    read_object,
    require,
    sync_artifact,
    sync_directory,
)
from .persistent_worker_state import monitored_identity, read_process_identity
from .run_state import load_bootstrap_run_state

if TYPE_CHECKING:
    from .accepted_growth_runtime import AcceptedGrowthRuntime
    from .bootstrap_args import MorpionBootstrapArgs
    from .bootstrap_paths import MorpionBootstrapPaths
    from .launcher import MorpionBootstrapLauncherArgs
    from .run_state import MorpionBootstrapRunState


class LiveWorker:
    """One actual participant; all waiting remains in the existing worker loop."""

    def __init__(
        self,
        launcher: MorpionBootstrapLauncherArgs,
        paths: MorpionBootstrapPaths,
        owner: AcceptedGrowthRuntime | None,
    ) -> None:
        """Register this native role under its original monitor and deadline."""
        self.launcher, self.paths, self.owner = launcher, paths, owner
        self.role = launcher.pipeline_stage
        require(self.role in live_state.ROLES, "Unknown live participant role.")
        self.identity = monitored_identity()
        self.incarnation: str | None = None
        self.paused = False
        self.waiting_for_handoff = False
        self.deadline = float(os.environ["MORPION_LIVE_DEADLINE"])
        self.started = float(os.environ["MORPION_LIVE_STARTED"])
        require(
            self.started <= time.monotonic() < self.deadline,
            "Original live allowance expired.",
        )
        session = os.environ["MORPION_RESOURCE_MONITOR_SESSION"]
        require(session.isdecimal(), "Invalid native monitor session.")
        self.registry = paths.pipeline_dir / live_state.KEY / "participants" / session
        require(
            not any(
                path.is_symlink() for path in (self.registry, *self.registry.parents)
            ),
            "Symlinked participant registry.",
        )
        self.registry.mkdir(parents=True, exist_ok=True)
        with growth_receipt_ownership(paths, wait=True, wait_until=self.deadline):
            target = self.registry / f"{self.role}.json"
            if target.exists():
                require(
                    read_object(target) == self.identity,
                    "Live role already registered to another process.",
                )
            else:
                atomic_json(target, self.identity)

    def _preserve_previous_root_owned(self, previous: bytes) -> None:
        """Retain exact old authority after all its participants have been fenced."""
        path = live_state.root_path(self.paths)
        value = read_object(path)
        for worker in value["workers"].values():
            identity = worker["identity"]
            actual = read_process_identity(identity["pid"])
            require(
                actual is None or actual[2] != identity["start_ticks"],
                "A previous live participant is still present; recovery requires whole-session fencing.",
            )
        require(
            path.read_bytes() == previous,
            "Previous live authority changed during recovery.",
        )
        digest = hashlib.sha256(previous).hexdigest()
        target = path.parent / "retained-recovery" / "authorities" / f"{digest}.json"
        require(
            not any(part.is_symlink() for part in (target, *target.parents)),
            "Symlinked retained authority path.",
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            require(target.read_bytes() == previous, "Uncertain retained authority.")
        else:
            os.link(path, target, follow_symlinks=False)
            sync_artifact(target, self.paths.work_dir)
        require(
            path.read_bytes() == previous,
            "Previous live authority changed before replacement.",
        )
        path.unlink()
        sync_directory(path.parent)

    @observed("worker.initialize")
    def _initialize(self) -> bool:
        """Growth restores once; other roles remain idle until that same root exists."""
        from .live_growth import initialize_live_growth

        path = live_state.root_path(self.paths)
        with growth_receipt_ownership(self.paths, wait=True, wait_until=self.deadline):
            if path.exists():
                value = read_object(path)
                growth = value["workers"]["growth"]["identity"]
                if (
                    growth["monitor_pid"] == self.identity["monitor_pid"]
                    and growth["monitor_start_ticks"]
                    == self.identity["monitor_start_ticks"]
                ):
                    require(
                        value["workers"][self.role]["identity"] == self.identity,
                        "Live registration differs from root.",
                    )
                    self.incarnation = value["incarnation"]
                    assert isinstance(self.incarnation, str)
                    live_state.read_owned(self.paths, self.incarnation)
                    return True
            if self.role != "growth":
                return False
            registered = {
                role: self.registry / f"{role}.json" for role in live_state.ROLES
            }
            if not all(item.is_file() for item in registered.values()):
                return False
            workers = {role: read_object(item) for role, item in registered.items()}
            require(
                all(
                    identity["monitor_pid"] == self.identity["monitor_pid"]
                    and identity["monitor_start_ticks"]
                    == self.identity["monitor_start_ticks"]
                    for identity in workers.values()
                ),
                "Participants selected different native monitors.",
            )
            live_state.require_live_participants(workers)
            previous = path.read_bytes() if path.exists() else None
            if previous is not None:
                for worker in read_object(path)["workers"].values():
                    old = worker["identity"]
                    actual = read_process_identity(old["pid"])
                    require(
                        actual is None or actual[2] != old["start_ticks"],
                        "All previous participants must be fenced before cold recovery.",
                    )
            durable = self.paths.run_state_path.read_bytes()
            state = load_bootstrap_run_state(self.paths.run_state_path)
        assert self.owner is not None
        # No worker can admit work before this root exists. Native restoration
        # stays outside publication ownership, under the existing tree lease.
        with growth_tree_ownership(self.paths):
            runner, state, sources, models = initialize_live_growth(
                self.launcher, self.paths, state
            )
            try:
                tracker = runner.prediction_origins()
                require(
                    tracker is not None,
                    "Live initialization has no authenticated origins.",
                )
                assert tracker is not None
                with growth_receipt_ownership(
                    self.paths, wait=True, wait_until=self.deadline
                ):
                    require(
                        self.paths.run_state_path.read_bytes() == durable,
                        "Recovery root changed during initialization.",
                    )
                    if previous is not None:
                        self._preserve_previous_root_owned(previous)
                    else:
                        require(not path.exists(), "Another live authority appeared.")
                    args = self.launcher.bootstrap_args
                    assert args.live_checkpoint_seconds is not None
                    from .live_continuation_origin import checkpoint_reserve

                    value = live_state.create_owned(
                        self.paths,
                        state,
                        workers,
                        deadline=self.deadline,
                        last_cut_started=self.started,
                        max_loss_seconds=args.live_checkpoint_seconds,
                        reserve_seconds=checkpoint_reserve(
                            self.paths, state, args.live_checkpoint_reserve_seconds
                        ),
                    )
                    self.incarnation = value["incarnation"]
                    assert isinstance(self.incarnation, str)
                    self.owner.adopt_live_owned(
                        self.paths,
                        runner,
                        live_state.scientific_state(value),
                        incarnation=self.incarnation,
                        worker_identity=self.identity,
                        revision=value["revision"],
                        source_pins=sources,
                        model_pins=models,
                    )
            except BaseException:
                runner.discard_uncommitted_runtime()
                sources.close()
                models.close()
                raise
        return True

    @observed("worker.boundary")
    def boundary(self, *, jobs_exhausted: bool = False) -> bool:
        """Return true only when this role may dispatch its next original bounded job."""
        if self.paused:
            count("boundary.refused.paused")
            return False
        if self.incarnation is None and not self._initialize():
            count("boundary.refused.initializing")
            return False
        assert self.incarnation is not None
        if self.role == "growth" and not jobs_exhausted:
            from .live_growth import prepare_requested_inputs

            assert self.owner is not None
            prepare_requested_inputs(
                self.launcher, self.paths, self.incarnation, self.identity, self.owner
            )
        frozen = False
        with growth_receipt_ownership(self.paths, wait=True, wait_until=self.deadline):
            root = live_state.read_owned(self.paths, self.incarnation)
            state = live_state.scientific_state(root)
            worker = root["workers"][self.role]
            require(
                worker["job"] is None,
                "A live worker returned with an unfinished admitted job.",
            )
            if root["phase"] == "RUNNING":
                if (
                    jobs_exhausted
                    or state.metadata.get("experiment_termination") is not None
                    or time.monotonic() >= root["deadline"] - root["reserve_seconds"]
                ):
                    root = live_state.request_barrier_owned(
                        self.paths, self.incarnation, reason="termination"
                    )
                elif live_state.checkpoint_due(root):
                    root = live_state.request_barrier_owned(
                        self.paths, self.incarnation, reason="periodic"
                    )
            if root["phase"] == "DRAINING" and worker["parked"] is None:
                root = live_state.park_owned(
                    self.paths,
                    self.incarnation,
                    self.role,
                    self.identity,
                    root["barrier"]["id"],
                )
            frozen = root["phase"] == "FROZEN" and self.role == "growth"
            if root["phase"] == "PAUSED":
                self.paused = True
                count("boundary.refused.paused")
                return False
            if root["phase"] == "RUNNING":
                self.waiting_for_handoff = worker.get("input_request") is not None
                if self.role == "training_worker":
                    from . import continuous_publication as publication
                    from . import continuous_transitions as transitions
                    from .promotion import current_model_reevaluated

                    frame = publication.load_frame(self.paths, state)
                    # Preserve this owned hint if nonblocking comparison admission
                    # loses the lock. Every retry still rechecks live authority,
                    # the original deadline, cadence and Reevaluation fairness.
                    self.waiting_for_handoff |= (
                        frame.state.admission_open
                        and frame.state.cohort is None
                        and transitions.comparison_owed(
                            frame, publication.slot_records(self.paths, frame)
                        )
                        and (
                            frame.state.incumbent_epoch == 0
                            or current_model_reevaluated(self.paths, state)
                        )
                    )
                return True
        if frozen:
            self._cut()
        count("boundary.refused.barrier")
        return False

    @observed_job("checkpoint")
    def _cut(self) -> None:
        """Materialize the parked complete cut through the existing Growth owner."""
        from .live_recovery import ORIGINS, prepare_runtime_cut, validate_runtime_cut

        assert self.owner is not None and self.owner.runner is not None
        assert self.incarnation is not None
        runner = self.owner.runner
        tracker = runner.prediction_origins()
        require(tracker is not None, "Parked Growth has no authenticated origins.")
        assert tracker is not None
        with (
            growth_tree_ownership(self.paths),
            growth_receipt_ownership(self.paths, wait=True, wait_until=self.deadline),
        ):
            state = live_state.commit_cut_owned(
                self.paths,
                self.incarnation,
                self.identity,
                prepare=lambda frozen: prepare_runtime_cut(
                    self.paths, frozen, runner, tracker
                ),
                verify=lambda prepared: validate_runtime_cut(
                    self.paths, prepared, runner, tracker
                ),
            )
            assert state.latest_runtime_checkpoint_path is not None
            checkpoint = self.paths.work_dir / state.latest_runtime_checkpoint_path
            binding = read_object(checkpoint.parent / ORIGINS)["origins"]
            live_prediction_origins.accept_checkpoint_binding(
                tracker, checkpoint, binding
            )
            root = live_state.read_owned(self.paths, self.incarnation)
            if root["phase"] == "PAUSED":
                self.owner.release_live_owned(
                    self.paths, runner, state, revision=root["revision"]
                )
                self.paused = True
            else:
                self.owner.accept_live_cut_owned(
                    self.paths, runner, state, revision=root["revision"]
                )

    def dispatch(self, launcher: MorpionBootstrapLauncherArgs) -> bool:
        """Call the existing role service; it owns actual domain admission/acceptance."""
        from .live_growth import run_live_growth
        from .promotion import run_live_service
        from .reevaluation_worker import run_live_reevaluation

        assert self.incarnation is not None
        args = launcher.bootstrap_args
        if self.role == "growth":
            assert self.owner is not None
            progressed = run_live_growth(
                launcher, self.paths, self.incarnation, self.identity, self.owner
            )
        elif self.role == "dataset_worker":
            progressed = run_live_dataset(
                args, self.paths, self.incarnation, self.identity
            )
        elif self.role == "training_worker":
            compared = run_live_service(
                args, self.paths, self.incarnation, self.identity
            )
            progressed = (
                run_live_training(args, self.paths, self.incarnation, self.identity)
                or compared
            )
        else:
            progressed = run_live_reevaluation(
                args,
                self.paths,
                self.incarnation,
                self.identity,
                max_nodes_per_patch=launcher.reevaluation_max_nodes_per_patch,
            )
        with growth_receipt_ownership(self.paths, wait=True, wait_until=self.deadline):
            root = live_state.read_owned(self.paths, self.incarnation)
            require(
                root["workers"][self.role]["job"] is None,
                "Live service left an unfinished admitted job.",
            )
            self.waiting_for_handoff = (
                root["workers"][self.role].get("input_request") is not None
            )
        return progressed

    def dataset_idle(self) -> bool:
        """Prove this Dataset attempt has neither retirement nor selected input.

        This is a fresh owned observation, never a cached False dispatch result.
        Any source/root change is examined again at the next ordinary poll.
        """
        from . import continuous_publication as publication
        from .prepared_dataset_storage import entries

        assert self.role == "dataset_worker" and self.incarnation is not None
        with growth_receipt_ownership(self.paths, admission=True):
            root = live_state.read_owned(self.paths, self.incarnation)
            worker = root["workers"][self.role]
            require(
                worker["identity"] == self.identity, "Dataset worker identity changed."
            )
            require(worker["job"] is None, "Dataset worker already has a live job.")
            if root["phase"] != "RUNNING" or worker["parked"] is not None:
                return False
            state = live_state.scientific_state(root)
            data = entries(state)
            if any(record["phase"] != "COMPLETE" for record in data.values()):
                return False
            if _retirement_keys(self.paths, state, data):
                return False
            if (
                publication.dispatch_generation(self.paths, state, training=False)
                is not None
            ):
                return False
            self.waiting_for_handoff = worker.get("input_request") is not None
            return True

    def fail(self, reason: str) -> None:
        """Fence matching live authority before the native supervisor stops all roles."""
        if self.incarnation is None:
            return
        # Bounded failure fencing only; the independent monitor still stops the
        # complete session if the publisher cannot release ownership in time.
        with growth_receipt_ownership(
            self.paths, wait=True, wait_until=time.monotonic() + 1, closing=True
        ):
            path = live_state.root_path(self.paths)
            if path.exists():
                current = read_object(path)
                if current["incarnation"] == self.incarnation and current[
                    "phase"
                ] not in {"FAILED", "PAUSED"}:
                    live_state.fail_owned(self.paths, self.incarnation, reason)


def _retirement_keys(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    data: dict[str, dict[str, Any]],
) -> tuple[str, ...]:
    """Select the same eligible keys for live retirement and owned idle admission."""
    from .continuous_publication import prepared_roots

    if not data:
        return ()
    unrooted = set(data) - prepared_roots(paths, state)
    return tuple(
        key
        for key, record in data.items()
        if key in unrooted and record["phase"] in {"COMPLETE", "RETIRED"}
    )


@observed("dataset.retirement")
def _retire_live_inputs(
    paths: MorpionBootstrapPaths, incarnation: str, identity: dict[str, Any]
) -> None:
    """Release consumed slots before Dataset admission, outside scientific work."""
    import uuid

    from .prepared_dataset import retire
    from .prepared_dataset_storage import entries

    with growth_receipt_ownership(paths, admission=True):
        root = live_state.read_owned(paths, incarnation)
        if root["phase"] != "RUNNING":
            return
        state = live_state.scientific_state(root)
        data = entries(state)
        if not data:
            return
        keys = _retirement_keys(paths, state, data)
        if not keys:
            return
        job = uuid.uuid4().hex
        live_state.admit_owned(paths, incarnation, "dataset_worker", identity, job)
        count("dataset.retirement.admitted")

    def read_current() -> MorpionBootstrapRunState:
        return live_state.scientific_state(live_state.read_owned(paths, incarnation))

    def publish_owned(proposed: MorpionBootstrapRunState) -> None:
        latest = live_state.read_owned(paths, incarnation)
        live_state.accept_owned(
            paths,
            incarnation,
            "dataset_worker",
            identity,
            job,
            latest["revision"],
            proposed,
            finish=False,
        )

    for key in keys:
        count("dataset.retirement.keys_attempted")
        completed = retire(
            paths, key, read_current=read_current, publish_owned=publish_owned
        )
        count(
            "dataset.retirement.keys_completed"
            if completed
            else "dataset.retirement.keys_deferred"
        )
    with growth_receipt_ownership(paths, wait=True):
        live_state.finish_job_owned(paths, incarnation, "dataset_worker", identity, job)
        count("dataset.retirement.finished")


@observed_job("dataset")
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

    from . import continuous_publication as publication
    from . import dataset_publication as dataset
    from .continuous_contract import JobRecord, record_ref
    from .continuous_dataset import admitted
    from .continuous_lifecycle import reader_deadline
    from .continuous_resources import output_remaining
    from .live_inputs import accepted_dataset_input, authenticate_dataset_rows
    from .pipeline_artifacts import (
        MorpionPipelineDatasetStatusArtifact,
        MorpionPipelineGenerationManifest,
    )
    from .pipeline_claims import (
        claim_pipeline_stage,
        release_owned_pipeline_stage_claim,
    )
    from .prepared_dataset import prepare_continuous
    from .worker_result_io import publication_record

    _retire_live_inputs(paths, incarnation, identity)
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
                count("dataset.returned_false.phase_not_running")
                return False
            state = live_state.scientific_state(current)
            generation = publication.dispatch_generation(paths, state, training=False)
            if generation is None:
                count("dataset.returned_false.no_generation")
                return False
            source = publication.source(paths, state, generation)
            from .live_source import input_reference

            if input_reference(paths, state, source, "dataset_rows") is None:
                live_state.request_input_owned(
                    paths,
                    incarnation,
                    "dataset_worker",
                    identity,
                    source,
                    "dataset_rows",
                )
                count("dataset.returned_false.input_requested")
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
            count("dataset.admitted")
            state = live_state.scientific_state(current)
            job = admitted(paths, state, attempt.admission)
            deadline = min(deadline, reader_deadline(paths, job))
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
            metadata: dict[str, object] = {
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
            require(
                publication_record(state, generation).get("continuous_ready")
                == record_ref(ready).to_metadata(),
                "Live Dataset preparation was not accepted.",
            )
            live_state.finish_job_owned(
                paths,
                incarnation,
                "dataset_worker",
                identity,
                attempt.admission["attempt_id"],
            )
            count("dataset.finished")
        return True
    finally:
        if claim is not None and claim_path is not None:
            with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
                release_owned_pipeline_stage_claim(
                    claim_path=claim_path, claim_id=claim.claim_id
                )


@observed_job("training")
def run_live_training(
    args: MorpionBootstrapArgs,
    paths: MorpionBootstrapPaths,
    incarnation: str,
    identity: dict[str, Any],
) -> bool:
    """Train and accept one complete live cohort using its original owned inputs.

    Numerical work and native/artifact lease waits stay outside publication
    ownership. Acceptance revalidates the current live root, exact own-candidate
    parents, consumed Ready and original deadline; no durable wrapper is called.
    """
    from chipiron.utils.bounded_output import output_allowance

    from . import continuous_publication as publication
    from . import dataset_publication as dataset
    from . import training_publication as training
    from .continuous_lifecycle import reader_deadline
    from .continuous_resources import output_remaining
    from .continuous_training import admitted
    from .control import load_bootstrap_control
    from .cycle_training import restrict_evaluators_config
    from .pipeline_claims import (
        claim_pipeline_stage,
        release_owned_pipeline_stage_claim,
    )
    from .prepared_dataset import borrow

    evaluators = restrict_evaluators_config(
        args.resolved_evaluators_config(), args.training_evaluator_names
    )
    control = load_bootstrap_control(paths.control_path)
    config = training.configuration(args, evaluators, control)
    claim = None
    claim_path = None
    deadline = None
    try:
        with growth_receipt_ownership(paths, admission=True):
            current = live_state.read_owned(paths, incarnation)
            worker = current["workers"]["training_worker"]
            require(worker["identity"] == identity, "Training worker identity changed.")
            require(worker["job"] is None, "Training worker already has a live job.")
            if current["phase"] != "RUNNING":
                return False
            state = live_state.scientific_state(current)
            generation = publication.dispatch_generation(paths, state, training=True)
            if generation is None:
                return False
            frame = publication.load_frame(paths, state)
            require(frame.state.cohort is None, "Unfinished live Training cohort.")
            require(args.continual_learning is not None, "Missing continuous budgets.")
            assert args.continual_learning is not None
            deadline = live_state.acceptance_deadline(current)
            manifest = dataset.project_dataset(
                paths, state, generation, None, verify_rows=True
            )
            claim_path = paths.pipeline_training_claim_path_for_generation(generation)
            require(not claim_path.exists(), "Unreconciled live Training claim.")
            claim = claim_pipeline_stage(
                generation=generation,
                stage="training",
                claim_path=claim_path,
                ttl_seconds=args.continual_learning.job_budget_seconds,
                metadata={"learning_worker": identity},
            )
            proposed, attempt = training.admit_training_owned(
                paths, state, manifest, config, claim
            )
            current = live_state.admit_owned(
                paths,
                incarnation,
                "training_worker",
                identity,
                attempt.admission["attempt_id"],
                proposed=proposed,
                expected_revision=current["revision"],
            )
            state = live_state.scientific_state(current)
            job = admitted(paths, state, attempt.admission)
            deadline = min(deadline, reader_deadline(paths, job))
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
                "training_worker",
                identity,
                attempt.admission["attempt_id"],
                latest["revision"],
                proposed,
                finish=False,
            )

        with (
            output_allowance(attempt.directory, output_bytes),
            borrow(
                paths,
                args,
                attempt.admission,
                read_current=read_current,
                publish_owned=publish_owned,
            ) as borrowed,
        ):
            require(
                borrowed is not None,
                "Live Training requires authoritative Ready inputs.",
            )
            status = training.compute_training_status(
                args,
                paths,
                manifest,
                attempt,
                admitted_state=state,
                borrowed_inputs=borrowed,
                evaluators=evaluators,
                control=control,
            )
            reference = training.publish_training(paths, attempt, status, state=state)
        # borrow's exit fence still requires this admitted cohort. It must run
        # before the domain transition consumes it; its Ready remains rooted.
        with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
            latest = live_state.read_owned(paths, incarnation)
            proposed = training.accept_training_owned(
                paths, live_state.scientific_state(latest), reference
            )
            live_state.accept_owned(
                paths,
                incarnation,
                "training_worker",
                identity,
                attempt.admission["attempt_id"],
                latest["revision"],
                proposed,
            )
        return True
    finally:
        if claim is not None and claim_path is not None:
            with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
                release_owned_pipeline_stage_claim(
                    claim_path=claim_path, claim_id=claim.claim_id
                )
