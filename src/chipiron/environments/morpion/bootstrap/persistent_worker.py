"""Dispatch bounded jobs; retain only positively accepted Growth and reader state."""

import gc
import logging
import os
import shutil
import signal
import time
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from tempfile import mkdtemp
from typing import TYPE_CHECKING

from chipiron.bootstrap.observation import count, observed, phase

from .bootstrap_paths import MorpionBootstrapPaths
from .execution_profile import launcher_execution
from .generation_publication_io import (
    GrowthAdmissionContendedError,
    file_digest,
    require,
)
from .learning_worker import monitored_identity
from .performance_trace import trace_scope
from .persistent_worker_state import STAGES, WorkerJobState
from .pipeline_memory import reader_cache_directory
from .process_control import (
    load_morpion_bootstrap_process_state,
    mark_current_launcher_process_stopped,
    register_current_launcher_process,
)
from .run_state import load_bootstrap_run_state
from .runtime_performance import WorkerObservation, measured_worker_boundary

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import FrameType
    from typing import Any

    from .launcher import MorpionBootstrapLauncherArgs

LOGGER = logging.getLogger(__name__)


def _validate(launcher: MorpionBootstrapLauncherArgs) -> None:
    """Keep initial qualification narrow and require the actual monitor ancestry."""
    args = launcher.bootstrap_args
    require(
        launcher.scientific
        and launcher.scientific_operation is None
        and launcher.pipeline_stage in STAGES
        and launcher.pipeline_generation is None,
        "Persistent jobs require a monitored scientific worker stage",
    )
    require(
        launcher.pipeline_stage != "growth" or launcher.max_cycles in {None, 1},
        "Persistent Growth jobs must remain one cycle",
    )
    require(
        args.execution_profile == "strict_math"
        and args.torch_intra_op_threads == args.torch_inter_op_threads == 1
        and args.training_device in {"cpu", "cuda:0"}
        and args.continual_learning is not None
        and os.environ.get("CHIPIRON_CANDIDATE_WORKERS", "1") == "1",
        "Persistent jobs require strict_math 1/1, explicit CPU/cuda:0 and serial continual candidates",
    )
    require(launcher.worker_poll_seconds > 0, "Invalid persistent poll interval")
    require(
        launcher.worker_max_jobs is None or launcher.worker_max_jobs > 0,
        "Invalid persistent job bound",
    )
    identity = monitored_identity()
    require(
        identity["session"] == identity["pid"],
        "Persistent worker must lead its supervised session",
    )


@observed("worker.cleanup")
def _cleanup() -> None:
    """Discard per-invocation split memory and allocator slack, never disk artifacts."""
    import torch

    from chipiron.environments.morpion.players.evaluators.neural_networks.training.state_split import (
        _split,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.state_split_cache import (
        _cached,
    )

    with phase("worker.cleanup.split_caches"):
        _split.cache_clear()
        count("cleanup.split_cache_clears")
        _cached.cache_clear()
        count("cleanup.split_cache_clears")
    with phase("worker.cleanup.gc"):
        collected = gc.collect()
        count("cleanup.gc_collected", collected)
    is_initialized: Callable[[], bool] = torch.cuda.is_initialized
    with phase("worker.cleanup.cuda_check"):
        initialized = is_initialized()
    count("cleanup.cuda_initialized" if initialized else "cleanup.cuda_uninitialized")
    if initialized:
        with phase("worker.cleanup.cuda_synchronize"):
            torch.cuda.synchronize()
        with phase("worker.cleanup.cuda_empty_cache"):
            torch.cuda.empty_cache()
    _check_processes()


def _check_processes() -> None:
    """Keep the same session and child refusal on full cleanup and proven idle polls."""
    import psutil

    survivors = []
    scanned = 0
    with phase("worker.cleanup.session_scan"):
        for process in psutil.process_iter():
            scanned += 1
            try:
                if process.pid != os.getpid() and os.getsid(process.pid) == os.getsid(
                    0
                ):
                    survivors.append(process.pid)
            except ProcessLookupError:
                continue
        count("cleanup.session_processes_scanned", scanned)
        count("cleanup.session_survivors", len(survivors))
    # Preserve the original short circuit: a known session survivor refuses before
    # querying descendants. An unexecuted check is not a measured zero-cost check.
    children = []
    if not survivors:
        with phase("worker.cleanup.children_scan"):
            children = psutil.Process().children(recursive=True)
            count("cleanup.children_seen", len(children))
    else:
        count("cleanup.children_scan_skipped")
    require(
        not survivors and not children,
        "Persistent job left child processes; session must stop before retry",
    )


def _idle_cleanup_available(device: str, cleaned_dataset: bool) -> bool:
    """Require completed Dataset disposal and automatic CPU collection this process."""
    if (
        not cleaned_dataset
        or device != "cpu"
        or not gc.isenabled()
        or gc.get_threshold()[0] == 0
    ):
        return False
    import torch

    is_initialized: Callable[[], bool] = torch.cuda.is_initialized
    return not is_initialized()


def _interrupt(number: int, _frame: FrameType | None) -> None:
    """Unwind normal ownership; the supervisor retains bounded group kill fallback."""
    raise SystemExit(128 + number)


class _ReaderScope:
    """Keep only the supervisor's existing same-source on-disk reader scope."""

    def __init__(self, launcher: MorpionBootstrapLauncherArgs) -> None:
        self.launcher = launcher
        self.scope: Path | None = None
        self.source: str | None = None

    def next(self) -> Path | None:
        """Dataset rotates every job; Reevaluation rotates when its source changes."""
        if self.launcher.pipeline_stage not in {"dataset_worker", "reevaluation"}:
            return None
        paths = MorpionBootstrapPaths.from_work_dir(self.launcher.work_dir)
        state = load_bootstrap_run_state(paths.run_state_path)
        from .reevaluation_reader_source import reader_source

        source = (
            reader_source(paths.work_dir)
            if self.launcher.pipeline_stage == "reevaluation"
            else str(state.latest_tree_snapshot_path)
        )
        if self.launcher.pipeline_stage == "dataset_worker" or source != self.source:
            self.close()
        if self.scope is None:
            parent = reader_cache_directory(self.launcher.reader_cache_dir)
            if parent is not None:
                parent.mkdir(parents=True, exist_ok=True)
            self.scope = Path(mkdtemp(prefix="persistent-reader-", dir=parent))
            self.source = source
        return self.scope

    def close(self) -> None:
        """Remove only this process's private scope after synchronous consumers return."""
        from .reevaluation_reader_source import active_reader_session

        session = active_reader_session()
        if session is not None:
            session.close()
        if self.scope is not None:
            shutil.rmtree(self.scope)
            self.scope = None


class _ObservedResources(ExitStack):
    """Observe actual deferred exits, retaining ExitStack's exception protocol."""

    def __init__(self, work_dir: Path, state: WorkerJobState) -> None:
        super().__init__()
        self.work_dir = work_dir
        self.state = state

    def __exit__(self, *exc_details: Any) -> bool | None:
        with (
            trace_scope(
                self.state.record["worker"],
                experiment_id=str(self.work_dir),
                job_id=self.state.record["job_id"],
            ),
            phase("worker.resource_release"),
        ):
            return super().__exit__(*exc_details)


def _await_terminal_shutdown(state: WorkerJobState, deadline: float) -> None:
    """Keep the authenticated idle heartbeat until the native supervisor stops us."""
    while time.monotonic() < deadline:
        state.update("idle")
        time.sleep(1.0)
    message = "Scientific terminal wait exceeded supervised lifetime"
    raise TimeoutError(message)


@contextmanager
def _process_result(
    paths: MorpionBootstrapPaths, state: WorkerJobState, observation: WorkerObservation
) -> Iterator[None]:
    """Publish the final process result only after retained resources are disposed."""
    exit_code = 1
    try:
        yield
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            exit_code = exc.code if isinstance(exc.code, int) else 1
        if not isinstance(exc, SystemExit) or exit_code not in (
            0,
            128 + signal.SIGINT,
            128 + signal.SIGTERM,
        ):
            state.retain_failure(exc)
        # A deferred close failure must not replace the first fatal exception
        # already retained before live fencing/teardown.
        if state.failure is not None:
            exit_code = 1
            if state.failure is not exc:
                raise state.failure from exc
        raise
    else:
        exit_code = 0
    finally:
        try:
            with (
                trace_scope(
                    state.record["worker"],
                    experiment_id=str(paths.work_dir),
                    job_id=state.record["job_id"],
                ),
                phase("worker.final_status"),
            ):
                try:
                    observation.finish(exit_code)
                    if load_morpion_bootstrap_process_state(paths).pid == os.getpid():
                        mark_current_launcher_process_stopped(
                            paths, exit_code=exit_code
                        )
                    state.update("stopped", exit_code=exit_code)
                finally:
                    state.close()
        except BaseException as exc:
            state.retain_failure(exc)
            if state.failure is not exc:
                assert state.failure is not None
                raise state.failure from exc
            raise


def run_persistent_worker(launcher: MorpionBootstrapLauncherArgs) -> int:
    """Run bounded existing jobs; any failure exits, preserving conservative claims."""
    from .config import load_bootstrap_config
    from .launcher import _run_launcher_cli, _scientific_args

    paths = MorpionBootstrapPaths.from_work_dir(launcher.work_dir)
    if (
        launcher.bootstrap_args.live_checkpoint_seconds is not None
        or launcher.live_checkpoint_explicit
    ):
        saved_config = load_bootstrap_config(paths.bootstrap_config_path)
        require(
            launcher.bootstrap_args.live_checkpoint_seconds
            == saved_config.runtime.live_checkpoint_seconds
            and launcher.bootstrap_args.live_checkpoint_reserve_seconds
            == saved_config.runtime.live_checkpoint_reserve_seconds,
            "Ordinary resume cannot change live checkpoint mode or its reserve.",
        )
        if saved_config.runtime.live_checkpoint_seconds is not None:
            launcher = replace(
                launcher,
                bootstrap_args=_scientific_args(launcher.bootstrap_args, saved_config),
            )
    from .managed_sessions import (
        ManagedScientificTerminationError,
        require_managed_execution,
    )

    terminal = False
    try:
        require_managed_execution(paths)
    except ManagedScientificTerminationError:
        terminal = True
    _validate(launcher)
    paths.ensure_directories()
    process_device = launcher.bootstrap_args.training_device
    state = WorkerJobState(paths.work_dir, launcher.pipeline_stage)
    register_current_launcher_process(paths)
    observation = WorkerObservation(paths.work_dir, launcher.pipeline_stage)
    reader = _ReaderScope(launcher)
    exit_code = 1
    with (
        _process_result(paths, state, observation),
        _ObservedResources(paths.work_dir, state) as resources,
    ):
        from .accepted_growth_runtime import persistent_growth_runtime
        from .reevaluation_reader_source import persistent_reevaluation_reader

        growth_session = (
            resources.enter_context(persistent_growth_runtime())
            if launcher.pipeline_stage == "growth"
            else None
        )
        reader_session = (
            resources.enter_context(persistent_reevaluation_reader())
            if launcher.pipeline_stage == "reevaluation"
            else None
        )
        live = None
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, _interrupt)
            resources.callback(signal.signal, sig, previous)
        try:
            if launcher.bootstrap_args.live_checkpoint_seconds is not None:
                from .live_worker import LiveWorker

                with (
                    trace_scope(
                        launcher.pipeline_stage, experiment_id=str(paths.work_dir)
                    ),
                    phase("worker.registration"),
                ):
                    live = LiveWorker(launcher, paths, growth_session)
            job_id = 0
            cleaned_dataset = False
            policy = launcher.bootstrap_args.continual_learning
            assert policy is not None
            memory_floor = max(
                launcher.bootstrap_args.min_available_ram_mb or 0,
                policy.min_available_ram_mb,
            )
            wait_deadline = (
                time.monotonic()
                + policy.max_elapsed_seconds
                + policy.shutdown_grace_seconds
            )
            while (
                live is not None
                or terminal
                or launcher.worker_max_jobs is None
                or job_id < launcher.worker_max_jobs
            ):
                # Publish active work BEFORE boundary preparation or ownership
                # waits. Never leave an old idle heartbeat during those operations
                # or renew this clock between preparation, dispatch and cleanup.
                if (
                    live is not None
                    and live.incarnation is None
                    and launcher.pipeline_stage == "growth"
                ):
                    # Preserve the original process/start clock during cold
                    # initialization; it is not an idle interval or a fresh job.
                    state.update("starting", operation="live_initialization")
                else:
                    state.update(
                        "boundary",
                        job_started_monotonic_s=time.monotonic(),
                        operation="live_boundary"
                        if live is not None
                        else "job_boundary",
                    )
                job_started = float(state.record["job_started_monotonic_s"])
                if live is not None:
                    with trace_scope(
                        launcher.pipeline_stage, experiment_id=str(paths.work_dir)
                    ):
                        count("boundary.calls")
                        allowed = live.boundary(
                            jobs_exhausted=launcher.worker_max_jobs is not None
                            and job_id >= launcher.worker_max_jobs
                        )
                        count("boundary.allowed" if allowed else "boundary.refused")
                    if not allowed:
                        state.update("idle", completed_jobs=job_id)
                        with (
                            trace_scope(
                                launcher.pipeline_stage,
                                experiment_id=str(paths.work_dir),
                                job_id=job_id,
                            ),
                            phase("worker.boundary_refusal_wait"),
                        ):
                            time.sleep(min(1.0, launcher.worker_poll_seconds))
                        continue
                try:
                    require_managed_execution(paths)
                except ManagedScientificTerminationError:
                    terminal = True
                if terminal:
                    if growth_session is not None:
                        growth_session.close()
                    # A zero exit is also premature to the supervisor. Keep the
                    # existing idle heartbeat until its authenticated stop signal.
                    with (
                        trace_scope(
                            launcher.pipeline_stage,
                            experiment_id=str(paths.work_dir),
                            job_id=job_id,
                        ),
                        phase("worker.terminal_wait"),
                    ):
                        _await_terminal_shutdown(state, wait_deadline)
                if growth_session is not None:
                    state.update("boundary", operation="pre_dispatch_owner_validation")
                    with (
                        trace_scope(
                            launcher.pipeline_stage,
                            experiment_id=str(paths.work_dir),
                            job_id=job_id,
                        ),
                        phase("worker.pre_dispatch_owner_validation"),
                    ):
                        growth_session.evict_if_needed(memory_floor)
                job_id += 1
                if reader_session is not None:
                    reader_session.produced = False
                state.update("running", job_id=job_id, operation="dispatch")
                # This job's native watchdog can be earlier than the aggregate
                # deadline. It is not a new allowance for a resumed trajectory.
                if (
                    launcher.pipeline_stage == "growth"
                    and launcher.bootstrap_args.search.rollout.evidence_mode
                    == "value_only"
                    and policy.limit_growth_job_runtime
                    and os.environ.get("MORPION_GROWTH_JOB_MAX_SECONDS")
                ):
                    os.environ["MORPION_GROWTH_JOB_DEADLINE"] = str(
                        job_started + int(os.environ["MORPION_GROWTH_JOB_MAX_SECONDS"])
                    )
                else:
                    os.environ.pop("MORPION_GROWTH_JOB_DEADLINE", None)
                # Re-read configuration and state through the ordinary launcher;
                # neither admission nor permitted-source selection is duplicated.
                dataset_idle = False
                try:
                    with (
                        trace_scope(
                            launcher.pipeline_stage,
                            experiment_id=str(paths.work_dir),
                            job_id=job_id,
                        ),
                        launcher_execution(launcher) as configured,
                    ):
                        _validate(configured)
                        require(
                            configured.bootstrap_args.training_device == process_device,
                            "Persistent process device changed; restart required",
                        )
                        dispatched = False
                        try:
                            if (
                                live is not None
                                and launcher.pipeline_stage == "dataset_worker"
                                and _idle_cleanup_available(
                                    process_device, cleaned_dataset
                                )
                            ):
                                with phase("worker.dataset_idle_admission"):
                                    dataset_idle = live.dataset_idle()
                            if dataset_idle:
                                count("dispatch.skipped.dataset_idle")
                            else:
                                cleaned_dataset = False
                                with phase("worker.dispatch_identity"):
                                    state.update(
                                        "running",
                                        dispatch_config_sha256=file_digest(
                                            paths.bootstrap_config_path
                                        ),
                                        dispatch_state_sha256=file_digest(
                                            paths.run_state_path
                                        ),
                                        dispatch_identity_scope="observed at dispatch; existing admission records select permitted source/model",
                                    )
                                configured = replace(
                                    configured,
                                    reader_cache_dir=reader.next()
                                    if live is None
                                    else None,
                                )
                                dispatched = True
                                count("dispatch.calls")
                                with phase("worker.dispatch"):
                                    if live is None:
                                        _run_launcher_cli(configured, _job_id=job_id)
                                        count("dispatch.returned_outcome_unknown")
                                    else:
                                        progressed = live.dispatch(configured)
                                        if progressed:
                                            count("dispatch.progress_reported")
                                        else:
                                            count("dispatch.no_work_reported")
                                            # Dataset can retire inputs before False.
                                            count("dispatch.false_return_work_unknown")
                        except GrowthAdmissionContendedError:
                            cleaned_dataset = False
                            if live is None and launcher.pipeline_stage != "growth":
                                raise
                            count("dispatch.refused.ownership_contended")
                            LOGGER.info(
                                "[persistent-worker] initial ownership contended"
                            )
                        except BaseException:
                            if dispatched:
                                count("dispatch.failed")
                            raise
                except ManagedScientificTerminationError:
                    # The terminal commit may race the boundary read. This typed
                    # refusal is emitted only after native and seal authentication.
                    terminal = True
                    if live is not None:
                        terminal = False
                    elif growth_session is not None:
                        growth_session.close()
                state.update("cleanup", operation="post_dispatch_owner_validation")
                with (
                    trace_scope(
                        launcher.pipeline_stage,
                        experiment_id=str(paths.work_dir),
                        job_id=job_id,
                    ),
                    measured_worker_boundary(
                        paths.work_dir,
                        launcher.pipeline_stage,
                        job_id,
                        "worker_cleanup",
                    ) as cleanup_record,
                ):
                    if growth_session is not None:
                        with phase("worker.post_dispatch_owner_validation"):
                            growth_session.evict_if_needed(memory_floor)
                    state.update("cleanup", operation="cleanup")
                    if dataset_idle:
                        with phase("worker.idle_process_checks"):
                            _check_processes()
                    else:
                        _cleanup()
                        if launcher.pipeline_stage == "dataset_worker":
                            with phase("worker.reader_job_disposal"):
                                reader.close()
                            cleaned_dataset = True
                state.update("idle", cleanup=cleanup_record, completed_jobs=job_id)
                LOGGER.info(
                    "[persistent-worker] job=%s stage=%s idle; all job ownership released",
                    job_id,
                    launcher.pipeline_stage,
                )
                if terminal:
                    continue
                if (
                    live is None
                    and launcher.worker_max_jobs is not None
                    and job_id >= launcher.worker_max_jobs
                ):
                    try:
                        require_managed_execution(paths)
                    except ManagedScientificTerminationError:
                        terminal = True
                        continue
                    break
                # A successful queued producer has another bounded job ready.
                # Queue-full, ownership and missing-input outcomes retain idle polls.
                if reader_session is not None and reader_session.produced:
                    continue
                with (
                    trace_scope(
                        launcher.pipeline_stage,
                        experiment_id=str(paths.work_dir),
                        job_id=job_id,
                    ),
                    measured_worker_boundary(
                        paths.work_dir, launcher.pipeline_stage, job_id, "worker_poll"
                    ),
                ):
                    # Immutable inputs and an owed comparison whose admission
                    # was contended are in-flight handoffs. Reuse the same
                    # interruptible wait; the next boundary rechecks authority.
                    poll_seconds = (
                        min(0.1, launcher.worker_poll_seconds)
                        if live is not None and live.waiting_for_handoff
                        else launcher.worker_poll_seconds
                    )
                    deadline = time.monotonic() + poll_seconds
                    while time.monotonic() < deadline:
                        state.update("idle")
                        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
        except SystemExit as exc:
            # Preserve orderly signal exits in operational status as well as the
            # actual process code; consumers must not label normal cleanup failed.
            exit_code = exc.code if isinstance(exc.code, int) else 1
            if exit_code not in (0, 128 + signal.SIGINT, 128 + signal.SIGTERM):
                state.retain_failure(exc)
            if live is not None:
                try:
                    live.fail(
                        "supervised participant interrupted before a complete cut"
                    )
                except Exception:  # pylint: disable=broad-exception-caught
                    with suppress(Exception):
                        LOGGER.exception("Unable to fence interrupted live participant")
            raise
        except BaseException as exc:
            state.retain_failure(exc)
            if live is not None:
                try:
                    live.fail("supervised participant failed")
                except Exception:  # pylint: disable=broad-exception-caught
                    with suppress(Exception):
                        LOGGER.exception("Unable to fence failed live participant")
            raise
        else:
            exit_code = 0
            return 0
        finally:
            # Keep disposal active and charged. Final status belongs outside the
            # ExitStack: its retained graph/reader callbacks can still fail.
            # A real idle interval is not part of this new disposal operation.
            # Active boundary/dispatch/cleanup clocks must never be renewed.
            details = (
                {"job_started_monotonic_s": time.monotonic()}
                if state.record["phase"] == "idle"
                else {}
            )
            state.update("cleanup", operation="process_disposal", **details)
            if exit_code == 0:
                with (
                    trace_scope(
                        launcher.pipeline_stage,
                        experiment_id=str(paths.work_dir),
                        job_id=state.record["job_id"],
                    ),
                    phase("worker.reader_disposal"),
                ):
                    reader.close()
