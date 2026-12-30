"""Persistent Python jobs keep bounded admission, lifetime and failure semantics."""

import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import persistent_worker as worker
from chipiron.environments.morpion.bootstrap import persistent_worker_state as status
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    save_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    GrowthOwnershipBlockingIOError,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    MorpionBootstrapLauncherArgs,
    launcher_args_from_cli,
)
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.runtime_performance import (
    WorkerObservation,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


def _identity() -> dict[str, Any]:
    """Use current process birth/session; actual ancestry has separate subprocess tests."""
    fields = Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()
    return {
        "pid": os.getpid(),
        "start_ticks": fields[19],
        "session": int(fields[3]),
        "monitor_pid": os.getpid(),
        "monitor_start_ticks": fields[19],
        "pid_namespace": os.readlink("/proc/self/ns/pid"),
        "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }


def _launcher(tmp_path: Path, **changes: Any) -> MorpionBootstrapLauncherArgs:
    """Construct an explicitly supported bounded operational recipe."""
    return replace(
        MorpionBootstrapLauncherArgs(
            MorpionBootstrapArgs(
                tmp_path,
                execution_profile="strict_math",
                torch_intra_op_threads=1,
                torch_inter_op_threads=1,
                training_device="cpu",
                continual_learning=MorpionContinualLearningPolicy(),
            ),
            scientific=True,
            pipeline_stage="training_worker",
            persistent_worker=True,
            worker_max_jobs=2,
            worker_poll_seconds=1,
        ),
        **changes,
    )


def _unmanaged_configuration(tmp_path: Path) -> None:
    """Keep dispatcher stubs valid at the real managed-enrollment guard."""
    save_bootstrap_config(
        bootstrap_config_from_args(_launcher(tmp_path).bootstrap_args),
        tmp_path / "bootstrap_config.json",
    )


def _live_launcher(tmp_path: Path, **changes: Any) -> MorpionBootstrapLauncherArgs:
    """Reuse the supported live recipe for operational loop regressions."""
    from chipiron.environments.morpion.bootstrap.continuous_contract import Policy
    from chipiron.environments.morpion.learning.value_supervision import (
        SAMPLING_CONTRACT,
    )

    args = _launcher(tmp_path, **changes)
    return replace(
        args,
        bootstrap_args=replace(
            args.bootstrap_args,
            live_checkpoint_seconds=30,
            live_checkpoint_reserve_seconds=5,
            learning_schedule=Policy(),
            continual_learning=MorpionContinualLearningPolicy(
                automatic_activation=True
            ),
            queued_reevaluation=True,
            pipeline_mode="artifact_pipeline",
            training_export_mode="sharded",
            save_after_seconds=0,
            max_growth_steps_per_cycle=1,
            dataset_confidence_policy="selected_value_v2",
            dataset_family_target_policy="none",
            dataset_target_source="effective",
            use_backed_up_value=None,
            value_supervision_policy="D",
            validation_fraction=0.25,
            runtime_checkpoint_format="sharded",
            max_rows=4,
            training_max_rows=None,
            dataset_sampling_policy={
                "contract": SAMPLING_CONTRACT,
                "seed": 1729,
                "nonterminal_sampling": "uniform_over_depths",
                "terminal_sampling": "uniform_over_distinct_terminals",
                "terminal_fraction": 0.2,
            },
            search=replace(
                args.bootstrap_args.search,
                rollout=replace(
                    args.bootstrap_args.search.rollout,
                    enabled=True,
                    allocation_count=1,
                    allocation_random_seed=17,
                    evidence_mode="value_only",
                ),
            ),
        ),
    )


@pytest.mark.fast
def test_default_cli_stays_fresh_and_optin_is_launcher_only() -> None:
    """Operational persistence does not add a scientific hyperparameter."""
    args = [
        "--work-dir",
        "/unused/private",
        "--scientific",
        "--pipeline-stage",
        "growth",
    ]
    before = launcher_args_from_cli(args)
    after = launcher_args_from_cli([
        *args,
        "--persistent-worker",
        "--worker-poll-seconds",
        "2",
        "--worker-max-jobs",
        "3",
    ])
    assert not before.persistent_worker and after.persistent_worker
    assert before.bootstrap_args == after.bootstrap_args
    assert after.worker_poll_seconds == 2 and after.worker_max_jobs == 3


@pytest.mark.fast
@pytest.mark.parametrize(
    "change",
    [
        {"scientific": False},
        {"pipeline_stage": "loop"},
        {"pipeline_stage": "dataset"},
        {"scientific_operation": "inspect"},
        {"pipeline_generation": 2},
        {"pipeline_stage": "growth", "max_cycles": 20},
        {"worker_poll_seconds": 0},
        {"worker_max_jobs": 0},
    ],
)
def test_unsupported_lifetime_refuses_before_dispatch(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    """A persistent loop is never an alternate unbounded/manual stage scheduler."""
    with pytest.raises(ValueError):
        worker.run_persistent_worker(_launcher(tmp_path, **change))
    assert not list(tmp_path.iterdir())


@pytest.mark.fast
@pytest.mark.parametrize(
    "phase,age",
    [("boundary", 20.0), ("running", 20.0), ("cleanup", 20.0), ("idle", 0.0)],
)
def test_monitor_separates_job_age_from_process_lifetime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    age: float,
) -> None:
    """Old idle Python is not an overlong job; cleanup remains part of its bound."""
    monkeypatch.setattr(status, "monitored_identity", _identity)
    with pytest.MonkeyPatch.context() as clock:
        clock.setattr(status.time, "monotonic", lambda: 100.0)
        state = status.WorkerJobState(tmp_path, "training_worker")
        try:
            state.update(phase, job_started_monotonic_s=80.0)
            assert status.active_job_age(tmp_path, os.getpid(), 1000.0) == age
        finally:
            state.close()


@pytest.mark.fast
@pytest.mark.parametrize(
    "damage",
    [
        "pid",
        "ticks",
        "session",
        "monitor",
        "namespace",
        "clock",
        "stale_idle",
        "missing",
        "corrupt",
    ],
)
def test_monitor_never_trusts_stale_or_foreign_idle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    """Invalid status cannot hide a surviving old computation from the job limit."""
    monkeypatch.setattr(status, "monitored_identity", _identity)
    state = status.WorkerJobState(tmp_path, "training_worker")
    try:
        state.update("idle")
        d = json.loads(state.path.read_text())
        if damage == "pid":
            d["identity"]["pid"] += 1000000
        elif damage == "ticks":
            d["identity"]["start_ticks"] = "0"
        elif damage == "session":
            d["identity"]["session"] += 1
        elif damage == "monitor":
            d["identity"]["monitor_pid"] += 1
        elif damage == "namespace":
            d["identity"]["pid_namespace"] = "pid:[0]"
        elif damage == "clock":
            d["job_started_monotonic_s"] = float("nan")
        elif damage == "stale_idle":
            d["heartbeat_monotonic_s"] -= 6
        state.path.write_text(json.dumps(d))
        if damage == "missing":
            state.path.unlink()
        elif damage == "corrupt":
            state.path.write_text("{")
        assert status.active_job_age(tmp_path, os.getpid(), 1000.0) == 1000.0
    finally:
        state.close()


@pytest.mark.fast
def test_process_registration_excludes_second_live_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The status of a live process cannot be overwritten by a second same-stage owner."""
    monkeypatch.setattr(status, "monitored_identity", _identity)
    first = status.WorkerJobState(tmp_path, "growth")
    try:
        before = first.path.read_bytes()
        with pytest.raises(BlockingIOError):
            status.WorkerJobState(tmp_path, "growth")
        assert first.path.read_bytes() == before
    finally:
        first.close()
    resumed = status.WorkerJobState(tmp_path, "growth")
    resumed.close()


@pytest.mark.fast
def test_job_observations_do_not_count_process_startup_repeatedly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Distinct jobs retain separate bounded records and one actual process startup."""
    from chipiron.environments.morpion.bootstrap import runtime_performance

    # The process lifetime shares the worker slot namespace with both jobs.
    # Fix only the storage identity: these hash to slots 248, 100 and 50.
    # Keep actual process-startup measurement and bounded writes unchanged.
    monkeypatch.setattr(
        runtime_performance, "process_identity", lambda: "worker-observation-test"
    )
    process = WorkerObservation(tmp_path, "training_worker")
    first = WorkerObservation(tmp_path, "training_worker", job_id=1)
    second = WorkerObservation(tmp_path, "training_worker", job_id=2)
    assert len({process.name, first.name, second.name}) == 3
    first.finish(0)
    second.finish(0)
    process.finish(0)
    values = [
        json.loads(p.read_text())
        for p in (tmp_path / "pipeline/performance/runtime").glob("*.json")
    ]
    assert len([v for v in values if v["stage"] == "startup"]) == 1
    assert len([v for v in values if v["stage"] == "worker_lifetime"]) == 1
    assert {v["job_id"] for v in values if v["stage"] == "worker_job"} == {
        1,
        2,
    }


@pytest.mark.parametrize("fail_at", [None, "job", "cleanup"])
def test_success_waits_only_after_cleanup_and_failure_never_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_at: str | None,
) -> None:
    """Drive the real dispatcher with controlled work; no failed job becomes idle."""
    from chipiron.environments.morpion.bootstrap import launcher

    events: list[str] = []
    waits: list[float] = []
    sleep = time.sleep

    def paced(seconds: float) -> None:
        assert events[-1] == "cleanup"
        waits.append(seconds)
        sleep(seconds)

    monkeypatch.setattr(worker.time, "sleep", paced)
    monkeypatch.setattr(
        worker, "monitored_identity", lambda: {**_identity(), "session": os.getpid()}
    )
    monkeypatch.setattr(status, "monitored_identity", _identity)
    _unmanaged_configuration(tmp_path)
    (tmp_path / "run_state.json").write_text("{}")

    @contextmanager
    def execution(
        args: MorpionBootstrapLauncherArgs,
    ) -> Iterator[MorpionBootstrapLauncherArgs]:
        events.append("resolve")
        yield args

    monkeypatch.setattr(worker, "launcher_execution", execution)

    def job(args: MorpionBootstrapLauncherArgs, *, _job_id: int | None = None) -> int:
        assert args.persistent_worker and _job_id == events.count("job") + 1
        events.append("job")
        if fail_at == "job":
            message = "injected job failure"
            raise ValueError(message)
        return 0

    monkeypatch.setattr(launcher, "_run_launcher_cli", job)

    def cleanup() -> None:
        events.append("cleanup")
        if fail_at == "cleanup":
            message = "injected cleanup failure"
            raise ValueError(message)

    monkeypatch.setattr(worker, "_cleanup", cleanup)
    if fail_at:
        with pytest.raises(ValueError, match="injected"):
            worker.run_persistent_worker(_launcher(tmp_path))
        assert events.count("job") == 1
        assert not waits
    else:
        assert worker.run_persistent_worker(_launcher(tmp_path)) == 0
        assert events == ["resolve", "job", "cleanup", "resolve", "job", "cleanup"]
        assert (
            waits and sum(waits) > 0
        )  # Deferred jobs use this same finite paced path.
    record = json.loads(
        (tmp_path / "pipeline/worker_processes/training_worker.json").read_text()
    )
    assert record["phase"] == "stopped" and record["exit_code"] == int(
        fail_at is not None
    )
    assert record.get("completed_jobs", 0) == (2 if fail_at is None else 0)
    failures = list((tmp_path / "pipeline/worker_processes").glob("failure-*.json"))
    if fail_at:
        [retained] = failures
        evidence = json.loads(retained.read_text())
        assert evidence["exception_type"] == "ValueError"
        assert f"injected {fail_at} failure" in evidence["traceback"]
        assert evidence["job_id"] == 1
        assert evidence["phase"] == ("running" if fail_at == "job" else "cleanup")
    else:
        assert not failures


def test_pre_and_post_dispatch_waits_remain_active_under_one_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Old persistent Python never appears idle while its boundary work is blocked."""
    from chipiron.environments.morpion.bootstrap import (
        accepted_growth_runtime,
        launcher,
    )

    clock = [100.0]
    ages: list[float] = []
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        worker, "monitored_identity", lambda: {**_identity(), "session": os.getpid()}
    )
    monkeypatch.setattr(status, "monitored_identity", _identity)
    _unmanaged_configuration(tmp_path)
    (tmp_path / "run_state.json").write_text("{}")

    class Owner:
        def evict_if_needed(self, _floor: int) -> None:
            clock[0] += 6.0
            reading = status.read_job_status(tmp_path, os.getpid(), 10000)
            assert reading.record is not None
            assert reading.record["phase"] in {"boundary", "cleanup"}
            ages.append(reading.active_age(None, clock[0]))

    @contextmanager
    def owner_scope() -> Iterator[Owner]:
        yield Owner()

    @contextmanager
    def execution(
        args: MorpionBootstrapLauncherArgs,
    ) -> Iterator[MorpionBootstrapLauncherArgs]:
        yield args

    def dispatch(*_: Any, **__: Any) -> int:
        assert status.active_job_age(tmp_path, os.getpid(), 10000) == 6.0
        return 0

    monkeypatch.setattr(
        accepted_growth_runtime, "persistent_growth_runtime", owner_scope
    )
    monkeypatch.setattr(worker, "launcher_execution", execution)
    monkeypatch.setattr(launcher, "_run_launcher_cli", dispatch)
    monkeypatch.setattr(worker, "_cleanup", lambda: None)
    assert (
        worker.run_persistent_worker(
            _launcher(tmp_path, pipeline_stage="growth", worker_max_jobs=1)
        )
        == 0
    )
    assert ages == [6.0, 12.0]


@pytest.mark.parametrize("unwritable", [False, True])
def test_original_failure_receipt_is_bounded_and_capture_failure_is_secondary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unwritable: bool
) -> None:
    """The primary cause is captured independently of rolling observations and teardown."""
    monkeypatch.setattr(status, "monitored_identity", _identity)
    state = status.WorkerJobState(tmp_path, "growth")
    state.update("cleanup", job_id=661, operation="post_dispatch_owner_validation")
    original = ValueError("original fatal " + "é" * 20000)
    if unwritable:

        def unavailable(*_: Any, **__: Any) -> None:
            message = "disk exhausted"
            raise OSError(message)

        monkeypatch.setattr(status, "atomic_json", unavailable)
        monkeypatch.setattr(status.LOGGER, "error", unavailable)
        monkeypatch.setattr(status.LOGGER, "exception", unavailable)
    try:
        try:
            raise original
        except ValueError as exc:
            state.retain_failure(exc)
            assert exc is original
        files = list(state.path.parent.glob("failure-*.json"))
        if unwritable:
            assert not files
        else:
            [path] = files
            assert path.stat().st_size <= status.MAX_STATUS_BYTES
            value = json.loads(path.read_text())
            assert value["phase"] == "cleanup" and value["job_id"] == 661
            assert value["identity"] == _identity()
            assert "original fatal" in value["message"]
            state.update("stopped", exit_code=1)
            assert path.exists()
    finally:
        state.close()


def test_queued_dispatch_skips_idle_only_when_chunk_was_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Progress runs another bounded job; no progress sleeps after cleanup."""
    from chipiron.environments.morpion.bootstrap import launcher
    from chipiron.environments.morpion.bootstrap.reevaluation_reader_source import (
        active_reader_session,
    )

    _unmanaged_configuration(tmp_path)
    (tmp_path / "run_state.json").write_text(
        '{"metadata":{},"latest_tree_snapshot_path":null}'
    )
    monkeypatch.setattr(
        worker, "monitored_identity", lambda: {**_identity(), "session": os.getpid()}
    )
    monkeypatch.setattr(status, "monitored_identity", _identity)
    events: list[str] = []

    @contextmanager
    def execution(
        args: MorpionBootstrapLauncherArgs,
    ) -> Iterator[MorpionBootstrapLauncherArgs]:
        yield args

    def job(_args: MorpionBootstrapLauncherArgs, *, _job_id: int | None = None) -> int:
        session = active_reader_session()
        assert session is not None and not session.produced
        session.produced = _job_id != 2
        events.append(f"job-{_job_id}")
        return 0

    sleep = time.sleep

    def paced(seconds: float) -> None:
        assert events[-2:] == ["job-2", "cleanup"]
        sleep(seconds)

    monkeypatch.setattr(worker, "launcher_execution", execution)
    monkeypatch.setattr(launcher, "_run_launcher_cli", job)
    monkeypatch.setattr(worker, "_cleanup", lambda: events.append("cleanup"))
    monkeypatch.setattr(worker.time, "sleep", paced)
    assert (
        worker.run_persistent_worker(
            _launcher(tmp_path, pipeline_stage="reevaluation", worker_max_jobs=3)
        )
        == 0
    )
    assert events == ["job-1", "cleanup", "job-2", "cleanup", "job-3", "cleanup"]
    assert active_reader_session() is None


def test_actual_monitor_ancestry_and_process_death_release_registration(
    tmp_path: Path,
) -> None:
    """A real child owns the record/lock until death; parent sees no orphan writer."""
    env = dict(
        os.environ,
        MORPION_RESOURCE_MONITOR_PID=str(os.getpid()),
        MORPION_RESOURCE_MONITOR_START_TICKS=_identity()["start_ticks"],
    )
    code = """import sys,time
from pathlib import Path
from chipiron.environments.morpion.bootstrap.persistent_worker_state import WorkerJobState
s=WorkerJobState(Path(sys.argv[1]),'training_worker');s.update('idle')
print('ready',flush=True);time.sleep(30)
"""
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path)],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == "ready"
        assert status.active_job_age(tmp_path, child.pid, 1000.0) == 0.0
        child.kill()
        child.wait(timeout=5)
        assert status.active_job_age(tmp_path, child.pid, 1000.0) == 1000.0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        if child.stdout is not None:
            child.stdout.close()


@pytest.mark.fast
@pytest.mark.parametrize("stage", ["dataset_worker", "reevaluation"])
def test_private_reader_scope_rotation_preserves_foreign_files(
    tmp_path: Path, stage: str
) -> None:
    """Only existing same-source Reevaluation disk reuse survives a job boundary."""
    source = {"latest_tree_snapshot_path": "generation-1", "metadata": {}}
    state_path = tmp_path / "run_state.json"
    state_path.write_text(json.dumps(source))
    parent = tmp_path / "supervisor-cache"
    parent.mkdir()
    sentinel = parent / "foreign"
    sentinel.write_bytes(b"preserve")
    scope = worker._ReaderScope(
        _launcher(tmp_path, pipeline_stage=stage, reader_cache_dir=parent)
    )
    first = scope.next()
    assert first is not None
    marker = first / "index"
    marker.write_bytes(b"immutable private index")
    second = scope.next()
    assert second is not None
    if stage == "dataset_worker":
        assert second != first and not first.exists()
    else:
        assert second == first and marker.read_bytes() == b"immutable private index"
    source["latest_tree_snapshot_path"] = "generation-2"
    state_path.write_text(json.dumps(source))
    third = scope.next()
    assert third is not None and third != second and not second.exists()
    scope.close()
    assert not third.exists() and sentinel.read_bytes() == b"preserve"


def test_cleanup_refuses_orphan_in_owned_session(tmp_path: Path) -> None:
    """A reparented grandchild is still work in the session, never safe idle."""
    import signal

    pid_file = tmp_path / "orphan.pid"
    code = """import subprocess,sys,time
from pathlib import Path
from chipiron.environments.morpion.bootstrap.persistent_worker import _cleanup
child=subprocess.Popen([sys.executable,'-c',"import os,time; from pathlib import Path; pid=os.fork(); (Path(__import__('sys').argv[1]).write_text(str(os.getpid())),time.sleep(40)) if pid==0 else None",sys.argv[1]],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
child.wait(timeout=5)
for _ in range(100):
    if Path(sys.argv[1]).is_file():break
    time.sleep(.02)
try:_cleanup()
except ValueError as e:
    assert 'left child processes' in str(e); print('refused',flush=True)
else:raise AssertionError('orphan hidden by reparenting')
"""
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(pid_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=25)
        assert process.returncode == 0 and "refused" in output, output
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
    assert pid_file.is_file()
    orphan = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            phase = Path(f"/proc/{orphan}/stat").read_text().rsplit(") ", 1)[1][0]
        except FileNotFoundError:
            break
        if phase in {"Z", "X"}:
            break
        time.sleep(0.02)
    else:
        pytest.fail("orphan still executing after owned group kill")


@pytest.mark.parametrize("number", [2, 15])
def test_orderly_signal_status_preserves_actual_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, number: int
) -> None:
    """A normal interrupted worker is stopped in K1, never a recorded exit1 failure."""
    from chipiron.environments.morpion.bootstrap import launcher

    monkeypatch.setattr(
        worker, "monitored_identity", lambda: {**_identity(), "session": os.getpid()}
    )
    monkeypatch.setattr(status, "monitored_identity", _identity)
    _unmanaged_configuration(tmp_path)
    (tmp_path / "run_state.json").write_text("{}")

    @contextmanager
    def execution(
        args: MorpionBootstrapLauncherArgs,
    ) -> Iterator[MorpionBootstrapLauncherArgs]:
        yield args

    monkeypatch.setattr(worker, "launcher_execution", execution)

    def interrupt(*_args: Any, **_kwargs: Any) -> int:
        worker._interrupt(number, None)
        message = "Signal must exit"
        raise AssertionError(message)

    monkeypatch.setattr(launcher, "_run_launcher_cli", interrupt)
    with pytest.raises(SystemExit) as caught:
        worker.run_persistent_worker(_launcher(tmp_path))
    assert caught.value.code == 128 + number
    record = json.loads(
        (tmp_path / "pipeline/worker_processes/training_worker.json").read_text()
    )
    assert record["phase"] == "stopped" and record["exit_code"] == caught.value.code
    assert record.get("completed_jobs", 0) == 0


@pytest.mark.parametrize(
    "failure", [None, BlockingIOError, GrowthOwnershipBlockingIOError]
)
def test_growth_lease_contention_polls_but_computation_errors_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[OSError] | None
) -> None:
    """Retry only an actual unavailable lease; never hide arbitrary BlockingIOError."""
    import fcntl

    from chipiron.environments.morpion.bootstrap import launcher
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        GrowthAdmissionContendedError,
        growth_receipt_ownership,
    )

    monkeypatch.setattr(
        worker, "monitored_identity", lambda: {**_identity(), "session": os.getpid()}
    )
    monkeypatch.setattr(status, "monitored_identity", _identity)
    _unmanaged_configuration(tmp_path)
    (tmp_path / "run_state.json").write_text("{}")
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    paths.pipeline_dir.mkdir()
    lease = (paths.pipeline_dir / ".growth_patch_consumer.lock").open("a+")
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    calls: list[int | None] = []

    @contextmanager
    def execution(
        args: MorpionBootstrapLauncherArgs,
    ) -> Iterator[MorpionBootstrapLauncherArgs]:
        yield args

    def job(_args: MorpionBootstrapLauncherArgs, *, _job_id: int | None = None) -> int:
        calls.append(_job_id)
        if failure is not None:
            message = "unrelated computation failed"
            # A typed lease failure after admission is also a real failure.
            raise failure(message)
        with ExitStack() as admission:
            try:
                admission.enter_context(growth_receipt_ownership(paths))
            except GrowthOwnershipBlockingIOError as exc:
                raise GrowthAdmissionContendedError(*exc.args) from exc
            assert _job_id == 2
        return 0

    monkeypatch.setattr(worker, "launcher_execution", execution)
    monkeypatch.setattr(launcher, "_run_launcher_cli", job)
    monkeypatch.setattr(worker, "_cleanup", lambda: fcntl.flock(lease, fcntl.LOCK_UN))
    try:
        if failure is None:
            assert (
                worker.run_persistent_worker(
                    _launcher(tmp_path, pipeline_stage="growth")
                )
                == 0
            )
            assert calls == [1, 2]
        else:
            with pytest.raises(BlockingIOError, match="unrelated computation failed"):
                worker.run_persistent_worker(
                    _launcher(tmp_path, pipeline_stage="growth")
                )
            assert calls == [1]
    finally:
        lease.close()


def test_live_boundary_and_dispatch_observations_preserve_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real loop observes pre-dispatch work and keeps cleanup on no-work/refusal."""
    from chipiron.bootstrap.observation import CURRENT, phase
    from chipiron.environments.morpion.bootstrap import launcher, live_worker
    from chipiron.environments.morpion.bootstrap.phase_report import load_traces

    monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
    args = _live_launcher(tmp_path, worker_max_jobs=None, worker_poll_seconds=0.001)
    save_bootstrap_config(
        bootstrap_config_from_args(args.bootstrap_args),
        tmp_path / "bootstrap_config.json",
    )
    (tmp_path / "run_state.json").write_text("{}")
    monkeypatch.setattr(
        worker, "monitored_identity", lambda: {**_identity(), "session": os.getpid()}
    )
    monkeypatch.setattr(status, "monitored_identity", _identity)
    monkeypatch.setattr(
        launcher, "_scientific_args", lambda supplied, _config: supplied
    )
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_DIR", str(tmp_path))
    events: list[str] = []

    @contextmanager
    def execution(
        configured: MorpionBootstrapLauncherArgs,
    ) -> Iterator[MorpionBootstrapLauncherArgs]:
        yield configured

    class Live:
        incarnation: str | None = None
        waiting_for_handoff = False
        calls = 0
        dispatched = 0

        def __init__(self, *_: Any) -> None:
            assert CURRENT.get() is not None

        def boundary(self, **_: Any) -> bool:
            assert CURRENT.get() is not None
            self.calls += 1
            if self.calls == 1:
                # Drive the actual early refusal through its existing decorated seam.
                participant = live_type.__new__(live_type)
                participant.paused = True
                with phase("worker.initialize"), phase("growth.initialize_restore"):
                    return participant.boundary()
            if self.calls == 5:
                raise SystemExit(0)
            self.incarnation = "synthetic-incarnation"
            return True

        def dispatch(self, _: Any) -> bool:
            self.dispatched += 1
            events.append("dispatch")
            if self.dispatched == 3:
                raise worker.GrowthAdmissionContendedError("busy")
            return self.dispatched == 2

        def fail(self, _: str) -> None:
            pass

    live_type = live_worker.LiveWorker
    monkeypatch.setattr(live_worker, "LiveWorker", Live)
    monkeypatch.setattr(worker, "launcher_execution", execution)
    monkeypatch.setattr(worker, "_cleanup", lambda: events.append("cleanup"))
    with pytest.raises(SystemExit) as caught:
        worker.run_persistent_worker(args)
    assert caught.value.code == 0
    assert events == ["dispatch", "cleanup"] * 3
    [total] = load_traces(tmp_path)["cumulative"]
    assert total["counters"]["dispatch.calls"] == 3
    assert total["counters"]["dispatch.no_work_reported"] == 1
    assert total["counters"]["dispatch.progress_reported"] == 1
    assert total["counters"]["dispatch.refused.ownership_contended"] == 1
    assert total["counters"]["boundary.refused.paused"] == 1
    assert total["aggregates"]["worker.initialize"]["calls"] == 1
    assert total["aggregates"]["growth.initialize_restore"]["calls"] == 1
    assert total["boundaries"]["worker_cleanup"]["completed"] == 3
    assert total["boundaries"]["worker_poll"]["completed"] == 3
    for name in (
        "worker.reader_disposal",
        "worker.resource_release",
        "worker.final_status",
    ):
        assert total["aggregates"][name]["calls"] == 1
        assert total["aggregates"][name]["failures"] == 0
    assert total["boundaries"]["worker_cleanup"]["elapsed_s"] > 0
    assert total["boundaries"]["worker_poll"]["elapsed_s"] > 0
    assert total["aggregates"]["worker.boundary_refusal_wait"]["calls"] == 1
    assert "worker_cleanup" not in total["aggregates"]
    assert "worker_poll" not in total["aggregates"]


@pytest.mark.parametrize("registration", [False, True])
def test_original_failure_is_retained_before_live_fencing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registration: bool
) -> None:
    """The real outer loop records a failure before secondary fencing can fail."""
    from chipiron.environments.morpion.bootstrap import launcher, live_worker
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        growth_receipt_ownership,
    )

    monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
    args = _live_launcher(tmp_path)
    save_bootstrap_config(
        bootstrap_config_from_args(args.bootstrap_args),
        tmp_path / "bootstrap_config.json",
    )
    (tmp_path / "run_state.json").write_text("{}")
    monkeypatch.setattr(
        worker, "monitored_identity", lambda: {**_identity(), "session": os.getpid()}
    )
    monkeypatch.setattr(status, "monitored_identity", _identity)
    monkeypatch.setattr(
        launcher, "_scientific_args", lambda supplied, _config: supplied
    )
    fenced: list[bool] = []

    class Live:
        incarnation = "original"

        def __init__(self, _args: Any, paths: Any, _owner: Any) -> None:
            self.paths = paths
            if registration:
                self.fail_original()

        def fail_original(self) -> None:
            with growth_receipt_ownership(
                self.paths, wait=True, wait_until=time.monotonic() - 1
            ):
                pytest.fail("Entered expired ownership")

        def boundary(self, **_: Any) -> bool:
            self.fail_original()
            return False

        def fail(self, _: str) -> None:
            [receipt] = list(
                (tmp_path / "pipeline/worker_processes").glob("failure-*.json")
            )
            value = json.loads(receipt.read_text())
            assert value["exception_type"] == "GrowthOwnershipBlockingIOError"
            assert value["ownership_wait"]["outcome"] == "contention_timeout"
            assert value["ownership_wait"]["acquired_monotonic_s"] is None
            fenced.append(True)
            message = "secondary fencing error"
            raise RuntimeError(message)

    monkeypatch.setattr(live_worker, "LiveWorker", Live)
    with pytest.raises(GrowthOwnershipBlockingIOError, match="deadline exhausted"):
        worker.run_persistent_worker(args)
    [receipt] = list((tmp_path / "pipeline/worker_processes").glob("failure-*.json"))
    value = json.loads(receipt.read_text())
    assert value["phase"] == ("starting" if registration else "boundary")
    assert (
        value["ownership_wait"]["deadline_monotonic_s"] < value["observed_monotonic_s"]
    )
    assert fenced == ([] if registration else [True])
    state = json.loads((receipt.parent / "training_worker.json").read_text())
    assert state["phase"] == "stopped" and state["exit_code"] == 1


@pytest.mark.parametrize("stage", ["growth", "reevaluation"])
@pytest.mark.parametrize("primary_failure", [False, True])
def test_deferred_disposal_failure_precedes_stopped_status_and_preserves_primary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, primary_failure: bool
) -> None:
    """ExitStack failures cannot follow a successful stopped receipt unnoticed."""
    from chipiron.environments.morpion.bootstrap import (
        accepted_growth_runtime,
        launcher,
        reevaluation_reader_source,
    )
    from chipiron.environments.morpion.bootstrap.phase_report import load_traces

    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_DIR", str(tmp_path / "diag"))
    _unmanaged_configuration(tmp_path)
    (tmp_path / "run_state.json").write_text("{}")
    monkeypatch.setattr(
        worker, "monitored_identity", lambda: {**_identity(), "session": os.getpid()}
    )
    monkeypatch.setattr(status, "monitored_identity", _identity)
    monkeypatch.setattr(worker._ReaderScope, "next", lambda _: None)
    monkeypatch.setattr(worker, "_cleanup", lambda: None)
    primary = ValueError("original dispatch failure")
    secondary = RuntimeError("deferred disposal failure")
    path = tmp_path / f"pipeline/worker_processes/{stage}.json"

    class Owner:
        produced = False

        def evict_if_needed(self, _floor: int) -> None:
            pass

    @contextmanager
    def lifetime() -> Iterator[Owner]:
        try:
            yield Owner()
        finally:
            value = json.loads(path.read_text())
            assert value["phase"] == "cleanup"
            assert value["operation"] == "process_disposal"
            assert "exit_code" not in value
            raise secondary

    @contextmanager
    def execution(
        args: MorpionBootstrapLauncherArgs,
    ) -> Iterator[MorpionBootstrapLauncherArgs]:
        yield args

    def dispatch(*_: Any, **__: Any) -> int:
        if primary_failure:
            raise primary
        return 0

    monkeypatch.setattr(accepted_growth_runtime, "persistent_growth_runtime", lifetime)
    monkeypatch.setattr(
        reevaluation_reader_source, "persistent_reevaluation_reader", lifetime
    )
    monkeypatch.setattr(worker, "launcher_execution", execution)
    monkeypatch.setattr(launcher, "_run_launcher_cli", dispatch)
    with pytest.raises(ValueError if primary_failure else RuntimeError) as caught:
        worker.run_persistent_worker(
            _launcher(tmp_path, pipeline_stage=stage, worker_max_jobs=1)
        )
    assert caught.value is (primary if primary_failure else secondary)
    value = json.loads(path.read_text())
    assert value["phase"] == "stopped" and value["exit_code"] == 1
    [receipt] = list(path.parent.glob("failure-*.json"))
    retained = json.loads(receipt.read_text())
    assert retained["message"] == str(caught.value)
    assert retained["operation"] == (
        "dispatch" if primary_failure else "process_disposal"
    )
    [total] = load_traces(tmp_path / "diag")["cumulative"]
    release = total["aggregates"]["worker.resource_release"]
    assert release["calls"] == release["failures"] == 1
    assert total["aggregates"]["worker.final_status"]["failures"] == 0
    assert total["pending_invocation"] is None


@pytest.mark.parametrize("terminal", [False, True])
def test_idle_shutdown_charges_only_disposal_not_prior_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, terminal: bool
) -> None:
    """Ordinary polling and terminal idle retain their exemption during shutdown."""
    from chipiron.environments.morpion.bootstrap import (
        accepted_growth_runtime,
        launcher,
        managed_sessions,
    )
    from chipiron.environments.morpion.bootstrap.phase_report import load_traces

    trace_dir = Path(os.environ.get("CHIPIRON_BOOTSTRAP_TRACE_DIR", tmp_path / "diag"))
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_DIR", str(trace_dir))
    _unmanaged_configuration(tmp_path)
    (tmp_path / "run_state.json").write_text("{}")
    monkeypatch.setattr(
        worker, "monitored_identity", lambda: {**_identity(), "session": os.getpid()}
    )
    monkeypatch.setattr(status, "monitored_identity", _identity)
    monkeypatch.setattr(worker, "_cleanup", lambda: None)
    clock = [100.0]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    charged: list[float] = []

    def interrupted_idle(_seconds: float) -> None:
        reading = status.read_job_status(tmp_path, os.getpid(), 10000)
        assert reading.record is not None and reading.record["phase"] == "idle"
        clock[0] += 2000
        raise SystemExit(143)

    monkeypatch.setattr(worker.time, "sleep", interrupted_idle)
    if terminal:

        def terminated(_paths: Any) -> None:
            raise managed_sessions.ManagedScientificTerminationError

        monkeypatch.setattr(managed_sessions, "require_managed_execution", terminated)

    class Owner:
        def evict_if_needed(self, _floor: int) -> None:
            pass

        def close(self) -> None:
            pass

    @contextmanager
    def lifetime() -> Iterator[Owner]:
        try:
            yield Owner()
        finally:
            reading = status.read_job_status(tmp_path, os.getpid(), 12000)
            assert reading.record is not None and reading.record["phase"] == "cleanup"
            clock[0] += 3
            charged.append(reading.active_age(None, clock[0]))

    @contextmanager
    def execution(
        args: MorpionBootstrapLauncherArgs,
    ) -> Iterator[MorpionBootstrapLauncherArgs]:
        yield args

    monkeypatch.setattr(accepted_growth_runtime, "persistent_growth_runtime", lifetime)
    monkeypatch.setattr(worker, "launcher_execution", execution)
    monkeypatch.setattr(launcher, "_run_launcher_cli", lambda *_args, **_kw: 0)
    with pytest.raises(SystemExit) as caught:
        worker.run_persistent_worker(_launcher(tmp_path, pipeline_stage="growth"))
    assert caught.value.code == 143 and charged == [3.0]
    value = json.loads((tmp_path / "pipeline/worker_processes/growth.json").read_text())
    assert value["phase"] == "stopped" and value["exit_code"] == 143
    assert not list((tmp_path / "pipeline/worker_processes").glob("failure-*.json"))
    [total] = load_traces(trace_dir)["cumulative"]
    release = total["aggregates"]["worker.resource_release"]
    assert release["calls"] == 1 and release["failures"] == 0
    assert release["inclusive_s"] == release["self_s"] == 3.0
    assert total["aggregates"]["worker.final_status"]["failures"] == 0


@pytest.mark.parametrize(
    "outcome", ["completed", "failed_wait", "secondary_wait", "observer_failure"]
)
def test_final_growth_release_observes_wait_and_preserves_unwind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """Use the real close path; observation never changes its existing suppression."""
    import random

    from chipiron.environments.morpion.bootstrap import (
        accepted_growth_runtime as runtime,
    )
    from chipiron.environments.morpion.bootstrap import performance_trace as trace
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.phase_report import load_traces

    monkeypatch.setenv(trace.ENV, str(tmp_path))
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_SESSION", "release-session")
    clock = [100.0]
    monkeypatch.setattr(runtime.time, "monotonic", lambda: clock[0])
    owner = runtime.AcceptedGrowthRuntime()
    owner.paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    owner._live = runtime._LiveOwnership("retained-incarnation", {}, 0)
    released: list[str] = []
    owner._model.callback(released.append, "model")
    owner._source.callback(released.append, "source")
    original = ValueError("original worker failure")
    secondary = RuntimeError("final ownership wait failed")
    waits: list[float] = []

    @contextmanager
    def ownership(
        _paths: Any, *, wait: bool, wait_until: float, closing: bool
    ) -> Iterator[None]:
        assert wait and closing and wait_until == clock[0] + 1.0
        waits.append(wait_until)
        clock[0] += 0.25
        if outcome in {"failed_wait", "secondary_wait"}:
            raise secondary
        yield

    monkeypatch.setattr(runtime, "growth_receipt_ownership", ownership)
    monkeypatch.setattr(
        runtime,
        "read_object",
        lambda _: {"incarnation": "retained-incarnation", "phase": "FAILED"},
    )
    if outcome == "observer_failure":

        def unavailable(*_: Any, **__: Any) -> None:
            message = "diagnostic storage unavailable"
            raise OSError(message)

        monkeypatch.setattr(trace, "PhaseTrace", unavailable)
    rng = random.getstate()
    if outcome in {"failed_wait", "secondary_wait"}:
        expected = ValueError if outcome == "secondary_wait" else RuntimeError
        with (
            pytest.raises(expected) as caught,
            trace.trace_scope("growth", experiment_id=str(tmp_path), job_id=0),
        ):
            if outcome == "secondary_wait":
                try:
                    raise original
                finally:
                    owner.close()
            else:
                owner.close()
        assert caught.value is (original if outcome == "secondary_wait" else secondary)
    else:
        with trace.trace_scope("growth", experiment_id=str(tmp_path), job_id=0):
            owner.close()
    assert waits == [101.0] and released == ["model", "source"]
    assert random.getstate() == rng and owner._live is None
    if outcome == "observer_failure":
        assert not list(tmp_path.iterdir())
        return
    [total] = load_traces(tmp_path)["cumulative"]
    aggregate = total["aggregates"]
    failed = int(outcome in {"failed_wait", "secondary_wait"})
    assert aggregate["runtime.close_owner_wait"]["failures"] == failed
    assert aggregate["runtime.close_owner_wait"]["inclusive_s"] == 0.25
    assert aggregate["runtime.close_live"]["inclusive_s"] == 0.25
    assert aggregate["runtime.close_live"]["self_s"] == 0.0
    assert aggregate["runtime.close_live"]["failures"] == failed
    assert aggregate["runtime.disposal"]["calls"] == (1 if failed else 2)
    assert total["last_anchor"]["session_id"] == "release-session"
    assert total["pending_invocation"] is None


def test_final_status_close_failure_observed_without_replacing_primary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real final-status boundary retains a secondary close failure separately."""
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.phase_report import load_traces

    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_DIR", str(tmp_path / "diag"))
    monkeypatch.setattr(status, "monitored_identity", _identity)
    state = status.WorkerJobState(tmp_path, "growth")
    original_close = state.close
    primary = ValueError("original worker failure")
    secondary = OSError("final operational lock close failure")

    def close() -> None:
        original_close()
        raise secondary

    monkeypatch.setattr(state, "close", close)
    with (
        pytest.raises(ValueError) as caught,
        worker._process_result(
            MorpionBootstrapPaths.from_work_dir(tmp_path),
            state,
            WorkerObservation(tmp_path, "growth"),
        ),
    ):
        state.retain_failure(primary)
        raise primary
    assert caught.value is primary and state.failure is primary
    assert state.lock.closed
    [total] = load_traces(tmp_path / "diag")["cumulative"]
    assert total["aggregates"]["worker.final_status"]["failures"] == 1
    assert total["pending_invocation"] is None


@pytest.mark.parametrize("boundary", ["refused", "poll", "terminal", "cleanup"])
def test_boundary_wait_observations_preserve_c_native_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Exercise the original C assertions with observation enabled at each seam."""
    from chipiron.environments.morpion.bootstrap.phase_report import load_traces

    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_DIR", str(tmp_path))
    if boundary == "refused":
        test_live_boundary_and_dispatch_observations_preserve_cleanup(
            tmp_path, monkeypatch
        )
    elif boundary == "cleanup":
        test_success_waits_only_after_cleanup_and_failure_never_retries(
            tmp_path, monkeypatch, "cleanup"
        )
    else:
        test_idle_shutdown_charges_only_disposal_not_prior_idle(
            tmp_path, monkeypatch, boundary == "terminal"
        )
    summary = load_traces(tmp_path)
    [total] = summary["cumulative"]
    assert total["pending_invocation"] is None
    if boundary == "terminal":
        assert total["aggregates"]["worker.terminal_wait"]["calls"] == 1
    elif boundary == "poll":
        assert total["boundaries"]["worker_poll"]["incomplete"] == 1
    elif boundary == "cleanup":
        assert total["boundaries"]["worker_cleanup"]["failed"] == 1
        assert any("failed boundary" in warning for warning in summary["warnings"])


def _boundary_observer_cost_arm(root: Path, enabled: bool) -> dict[str, Any]:
    """Run fixed metadata work through real control flow, never a scientific stage."""
    setup_wall, setup_cpu = time.perf_counter(), time.process_time()
    import gc
    import random
    import resource

    import psutil

    from chipiron.environments.morpion.bootstrap import (
        accepted_growth_runtime,
        launcher,
        live_worker,
        managed_sessions,
        performance_trace,
    )
    from chipiron.environments.morpion.bootstrap.phase_report import load_traces

    root.mkdir()
    args = _live_launcher(
        root, pipeline_stage="growth", worker_max_jobs=None, worker_poll_seconds=0.001
    )
    counts = dict.fromkeys(
        ("dispatch", "cleanup", "validation", "refused", "terminal"), 0
    )
    payload = json.dumps({str(index): list(range(8)) for index in range(16)})

    class Owner:
        def evict_if_needed(self, _floor: int) -> None:
            counts["validation"] += 1

        def close(self) -> None:
            pass

    @contextmanager
    def lifetime() -> Iterator[Owner]:
        yield Owner()

    @contextmanager
    def execution(
        configured: MorpionBootstrapLauncherArgs,
    ) -> Iterator[MorpionBootstrapLauncherArgs]:
        yield configured

    class Live:
        incarnation: str | None = None
        waiting_for_handoff = False

        def __init__(self, *_: Any) -> None:
            pass

        def boundary(self, **_: Any) -> bool:
            if counts["refused"] < 2:
                counts["refused"] += 1
                return False
            self.incarnation = "synthetic-control-plane"
            return True

        def dispatch(self, _: Any) -> bool:
            counts["dispatch"] += 1
            for _index in range(16):
                assert json.dumps(json.loads(payload)) == payload
            if counts["dispatch"] % 4 == 0:
                message = "synthetic admission refusal"
                raise worker.GrowthAdmissionContendedError(message)
            return counts["dispatch"] % 2 == 0

        def fail(self, _: str) -> None:
            pass

    def admission(_: Any) -> None:
        if counts["dispatch"] == 64:
            raise managed_sessions.ManagedScientificTerminationError

    def cleanup() -> None:
        counts["cleanup"] += 1
        gc.collect(0)

    sleep = time.sleep

    def paced(seconds: float) -> None:
        if seconds == 1.0:
            counts["terminal"] += 1
            raise SystemExit(143)
        if seconds == 0.0:
            # The idle heartbeat may consume the remaining poll interval.
            assert counts["dispatch"] == counts["cleanup"] > 0
        else:
            assert 0 < seconds <= 0.001
        sleep(seconds)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
        save_bootstrap_config(
            bootstrap_config_from_args(args.bootstrap_args),
            root / "bootstrap_config.json",
        )
        (root / "run_state.json").write_text("{}")
        patch.setenv("CHIPIRON_BOOTSTRAP_TRACE_EXPERIMENT", "synthetic-control-plane")
        patch.setenv("CHIPIRON_BOOTSTRAP_TRACE_SOURCE", "synthetic-control-plane")
        if enabled:
            patch.setenv(performance_trace.ENV, str(root / "diag"))
        else:
            patch.delenv(performance_trace.ENV, raising=False)
        patch.setattr(
            worker,
            "monitored_identity",
            lambda: {**_identity(), "session": os.getpid()},
        )
        patch.setattr(status, "monitored_identity", _identity)
        patch.setattr(launcher, "_scientific_args", lambda supplied, _config: supplied)
        patch.setattr(accepted_growth_runtime, "persistent_growth_runtime", lifetime)
        patch.setattr(worker, "launcher_execution", execution)
        patch.setattr(live_worker, "LiveWorker", Live)
        patch.setattr(managed_sessions, "require_managed_execution", admission)
        patch.setattr(worker, "_cleanup", cleanup)
        patch.setattr(worker.time, "sleep", paced)
        rng = random.getstate()
        io_before = performance_trace._io()
        rss_before = psutil.Process().memory_info().rss
        setup_wall = time.perf_counter() - setup_wall
        setup_cpu = time.process_time() - setup_cpu
        wall, cpu = time.perf_counter(), time.process_time()
        with pytest.raises(SystemExit) as caught:
            worker.run_persistent_worker(args)
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        io_after = performance_trace._io()
        assert caught.value.code == 143 and random.getstate() == rng
        assert counts == {
            "dispatch": 64,
            "cleanup": 64,
            "validation": 128,
            "refused": 2,
            "terminal": 1,
        }
        if enabled:
            [total] = load_traces(root / "diag")["cumulative"]
            assert total["counters"]["dispatch.calls"] == 64
            assert total["counters"]["dispatch.no_work_reported"] == 32
            assert total["counters"]["dispatch.progress_reported"] == 16
            assert total["counters"]["dispatch.refused.ownership_contended"] == 16
            assert total["aggregates"]["worker.boundary_refusal_wait"]["calls"] == 2
            assert total["aggregates"]["worker.terminal_wait"]["calls"] == 1
            assert (
                total["aggregates"]["worker.pre_dispatch_owner_validation"]["calls"]
                == 64
            )
            for name in ("worker_cleanup", "worker_poll"):
                assert total["boundaries"][name]["completed"] == 64
                assert name not in total["aggregates"]
        else:
            assert not (root / "diag").exists()
    stopped = json.loads((root / "pipeline/worker_processes/growth.json").read_text())
    assert stopped["phase"] == "stopped" and stopped["exit_code"] == 143
    assert not list((root / "pipeline/worker_processes").glob("failure-*.json"))
    files = [path for path in root.rglob("*") if path.is_file()]
    return {
        "enabled": enabled,
        "iterations": 64,
        "semantic_counts": counts,
        "source_import": worker.__file__,
        "fixture_setup_wall_s": setup_wall,
        "fixture_setup_cpu_s": setup_cpu,
        "wall_s": wall,
        "cpu_s": cpu,
        "rss_before_bytes": rss_before,
        "process_lifetime_peak_rss_bytes": resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        * 1024,
        "io_delta": None
        if io_before is None or io_after is None
        else {key: io_after[key] - io_before[key] for key in io_before},
        "retained_bytes": sum(path.stat().st_size for path in files),
        "file_count": len(files),
    }


def test_boundary_observer_off_on_cost_witness(tmp_path: Path) -> None:
    """Counterbalanced control-plane witness; no performance threshold or science."""
    import resource

    import psutil

    code = """
import json,runpy,sys,time
from pathlib import Path
wall,cpu=time.perf_counter(),time.process_time()
namespace=runpy.run_path(sys.argv[1])
loading={'module_loading_wall_s':time.perf_counter()-wall,
         'module_loading_cpu_s':time.process_time()-cpu}
result=namespace['_boundary_observer_cost_arm'](Path(sys.argv[2]),sys.argv[3]=='1')
print(json.dumps({**loading,**result}),flush=True)
"""
    arms = []
    for index, enabled in enumerate((
        False,
        True,
        True,
        False,
        True,
        False,
        False,
        True,
    )):
        usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        process_start = time.monotonic()
        deadline = process_start + 20.0
        child = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-c",
                code,
                str(Path(__file__).resolve()),
                str(tmp_path / f"arm-{index}"),
                str(int(enabled)),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            while child.poll() is None:
                # Reserve half a second for termination within the synthetic cap.
                assert time.monotonic() < deadline - 0.5, (
                    "Control-plane arm exhausted its 20s startup/work/teardown budget"
                )
                with suppress(psutil.NoSuchProcess):
                    process = psutil.Process(child.pid)
                    rss = psutil.Process().memory_info().rss + sum(
                        member.memory_info().rss
                        for member in [process, *process.children(recursive=True)]
                    )
                    assert rss <= 2 * 1024**3, "Sampled process-group RSS exceeded2GiB"
                time.sleep(0.1)
            output, error = child.communicate(timeout=0.5)
            process_wall = time.monotonic() - process_start
            usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
            assert process_wall <= 20.0, "Control-plane process exceeded its 20s cap"
            assert child.returncode == 0, (output, error)
            assert (
                len(output.encode()) <= 32 * 1024 and len(error.encode()) <= 32 * 1024
            )
            arm = json.loads(output.splitlines()[-1])
            assert arm["source_import"] == worker.__file__
            arm["startup_inclusive_wall_s"] = process_wall
            arm["startup_inclusive_cpu_s"] = (
                usage_after.ru_utime
                + usage_after.ru_stime
                - usage_before.ru_utime
                - usage_before.ru_stime
            )
            # Child entry excludes interpreter startup; process totals include it.
            arm["pre_work_wall_s"] = (
                arm["module_loading_wall_s"] + arm["fixture_setup_wall_s"]
            )
            arm["pre_work_cpu_s"] = (
                arm["module_loading_cpu_s"] + arm["fixture_setup_cpu_s"]
            )
            assert 0 <= arm["wall_s"] <= process_wall
            assert 0 <= arm["cpu_s"] <= arm["startup_inclusive_cpu_s"]
            arms.append(arm)
            print(json.dumps({"arm": index, **arm}), flush=True)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=0.5)
        assert (
            sum(path.stat().st_size for path in tmp_path.rglob("*") if path.is_file())
            <= 4 * 1024**2
        )
    assert all(arm["semantic_counts"] == arms[0]["semantic_counts"] for arm in arms)
    pairs = []
    for index in range(0, len(arms), 2):
        pair = arms[index : index + 2]
        off, on = sorted(pair, key=lambda arm: arm["enabled"])
        pairs.append({
            "order": [arm["enabled"] for arm in pair],
            "on_minus_off": {
                key: on[key] - off[key]
                for key in (
                    "wall_s",
                    "cpu_s",
                    "pre_work_wall_s",
                    "pre_work_cpu_s",
                    "startup_inclusive_wall_s",
                    "startup_inclusive_cpu_s",
                    "retained_bytes",
                )
            },
        })
    print(
        json.dumps({
            "scope": "synthetic control-plane; not production overhead",
            "timing_scopes": {
                "wall_s/cpu_s": "run_persistent_worker, including real atomic status I/O",
                "pre_work": "test-module loading plus fixture setup; excludes interpreter startup",
                "startup_inclusive": "Popen through reap; includes interpreter, setup, assertions and teardown",
                "parent_observation": "wall includes sampled completion latency; child CPU excludes parent sampling",
            },
            "arms": arms,
            "paired_differences": pairs,
        })
    )
