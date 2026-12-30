"""Failed-worker evidence, distinct from a later supervisor TERM or clean close."""

import copy
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil
import pytest

import chipiron
from chipiron.environments.morpion.bootstrap import continual_operator as operator
from chipiron.environments.morpion.bootstrap import managed_sessions as managed
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.persistent_worker_state import (
    read_process_identity,
)
from tests.environments.test_morpion_managed_sessions import controlled_close, snapshot

if TYPE_CHECKING:
    from collections.abc import Iterator


def _reaped_birth() -> tuple[int, str]:
    """Use a real private process birth, then reap it before endpoint inspection."""
    with subprocess.Popen(["sleep", "5"], start_new_session=True) as process:
        try:
            identity = read_process_identity(process.pid)
            assert identity is not None
            return process.pid, identity[2]
        finally:
            process.terminate()
            process.wait(timeout=2)


@pytest.fixture(scope="module")
def prepared_endpoint(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[MorpionBootstrapPaths, dict[str, Any]]:
    """Prepare one immutable enrollment/launch at its original absolute root."""
    root = tmp_path_factory.mktemp("failed-supervisor") / "normal"
    operator.prepare_continual_experiment(
        MorpionBootstrapArgs(work_dir=root, training_device="cpu"),
        MorpionContinualLearningPolicy(max_elapsed_seconds=2, min_available_ram_mb=1),
        managed_sessions=True,
        model_only_activation=False,
    )
    fresh = MorpionBootstrapPaths.from_work_dir(root)
    controlled_close(fresh, crash="launch")
    _, state = snapshot(fresh)
    data = state.metadata[managed.KEY]
    launch = managed._read(fresh, data["active"], managed._reader())
    started = launch["started_monotonic_s"]
    worker, ticks = _reaped_birth()
    supervisor, supervisor_ticks = _reaped_birth()
    owner = launch["owner"]
    identity = {
        **{key: owner[key] for key in ("boot", "host", "pid_namespace")},
        "pid": worker,
        "start_ticks": ticks,
        "session": worker,
        "monitor_pid": owner["pid"],
        "monitor_start_ticks": owner["start_ticks"],
    }
    link = {
        "enrollment_id": data["enrollment_id"],
        "launch": data["active"],
        "authorized_seconds": data["authorized_seconds"],
    }
    decision = {
        "reason": "persistent_worker_failed",
        "managed_session": link,
        "monotonic_s": started + 0.4,
        "budget_elapsed_seconds": 0.4,
        "triggering_worker_pid": worker,
        "supervisor_pid": supervisor,
        "supervisor_exit_code": None,
        "supervisor_shutdown": None,
        "control_failure": None,
        "worker_failures": [[worker, "persistent_worker_failed"]],
        "workers": [
            {
                "pid": worker,
                "status": {
                    "schema_version": 1,
                    "worker": "growth",
                    "identity": identity,
                    "phase": "stopped",
                    "exit_code": 1,
                    "process_started_monotonic_s": started + 0.1,
                    "job_started_monotonic_s": started + 0.2,
                    "heartbeat_monotonic_s": started + 0.3,
                },
            }
        ],
    }
    receipt = {
        "reason": decision["reason"],
        "decision": decision,
        "managed_session": link,
        "budget_elapsed_seconds": 0.6,
        "elapsed_seconds": 0.6,
        "cleanup_confirmed_monotonic_s": started + 0.5,
        "shutdown_confirmed": True,
        "admission_closed": True,
        "forced_group_cleanup": False,
        "shutdown_grace_expired": False,
        "supervisor_exit_code": 143,
        "managed_owned_groups": [worker, supervisor],
        "environment_owned_processes": {
            str(worker): ticks,
            str(supervisor): supervisor_ticks,
        },
    }
    return fresh, receipt


@pytest.fixture
def endpoint(
    prepared_endpoint: tuple[MorpionBootstrapPaths, dict[str, Any]],
) -> Iterator[tuple[MorpionBootstrapPaths, dict[str, Any]]]:
    """Reset every mutable receipt; endpoint inspection cannot mutate the shared root."""
    paths, baseline = prepared_endpoint
    receipt = copy.deepcopy(baseline)
    _, state = snapshot(paths)
    launch_path = managed._record_path(
        paths, state.metadata[managed.KEY]["active"]["id"]
    )
    immutable = {
        path: path.read_bytes()
        for path in (paths.run_state_path, paths.bootstrap_config_path, launch_path)
    }
    identity = receipt["decision"]["workers"][0]["status"]["identity"]
    atomic_json(
        paths.pipeline_dir / "live_checkpoint_v1/live.json",
        {"phase": "FAILED", "workers": {"growth": {"identity": identity}}},
    )
    _write(paths, receipt)
    # This production-reader control also detects leaked damage from a prior
    # case. Each xdist worker has its own absolute root and module preparation.
    config, state = snapshot(paths)
    assert (
        managed.failed_live_endpoint(paths, config, state)["close"]["consumed_seconds"]
        == 0.6
    )
    yield paths, receipt
    assert all(path.read_bytes() == value for path, value in immutable.items())
    assert baseline["decision"]["workers"][0]["status"]["phase"] == "stopped"


def _write(paths: MorpionBootstrapPaths, receipt: dict[str, Any]) -> None:
    """Publish the controlled decision and cleanup with exact usage linkage."""
    monitor = paths.work_dir / "resource_monitor"
    for name, value in [
        ("session_123.json", receipt),
        ("decision_123.json", receipt["decision"]),
        (
            "usage.json",
            {
                "session": "123",
                "reason": receipt["reason"],
                "elapsed_seconds": receipt["budget_elapsed_seconds"],
                "managed_session": receipt["managed_session"],
            },
        ),
    ]:
        atomic_json(monitor / name, value)


@pytest.mark.fast
@pytest.mark.parametrize("code", [1, 143])
def test_failed_endpoint_preserves_credit_without_clean_success(
    endpoint: tuple[Any, dict[str, Any]], code: int
) -> None:
    """A proved failure can be copied later; it cannot finalize or renew itself."""
    paths, receipt = endpoint
    receipt["supervisor_exit_code"] = code
    _write(paths, receipt)
    config, state = snapshot(paths)
    original = paths.run_state_path.read_bytes()
    result = managed.failed_live_endpoint(paths, config, state)
    assert result["close"]["consumed_seconds"] == 0.6
    assert result["data"]["authorized_seconds"] == 2
    assert result["data"]["active"] == result["close"]["launch"]
    assert not managed._clean_shutdown(receipt)
    with pytest.raises(ValueError):
        managed.recover_close_owned(paths, config)
    assert paths.run_state_path.read_bytes() == original


@pytest.mark.fast
@pytest.mark.parametrize(
    "field,value",
    [
        ("supervisor_exit_code", True),
        ("supervisor_exit_code", -15),
        ("shutdown_confirmed", False),
        ("admission_closed", False),
        ("forced_group_cleanup", True),
        ("shutdown_grace_expired", True),
        ("cleanup_confirmed_monotonic_s", None),
        ("cleanup_confirmed_monotonic_s", 0),
        ("elapsed_seconds", 0),
        ("elapsed_seconds", float("inf")),
        ("environment_owned_processes", {}),
        ("managed_owned_groups", []),
        ("decision.control_failure", "invalid_supervisor_shutdown"),
        ("decision.supervisor_shutdown", {}),
        ("decision.supervisor_exit_code", 143),
        ("decision.supervisor_pid", True),
        ("decision.triggering_worker_pid", True),
        ("decision.worker_failures", []),
        ("decision.workers", []),
        ("decision.monotonic_s", 0),
        ("decision.budget_elapsed_seconds", 0),
        ("decision.managed_session", {}),
        ("status.schema_version", True),
        ("status.worker", "unknown"),
        ("status.phase", "idle"),
        ("status.exit_code", 0),
        ("status.exit_code", 143),
        ("status.exit_code", True),
        ("status.heartbeat_monotonic_s", float("inf")),
        ("status.heartbeat_monotonic_s", 0),
        ("status.job_started_monotonic_s", float("nan")),
        ("status.process_started_monotonic_s", 0),
        ("identity.pid", 1),
        ("identity.start_ticks", "1"),
        ("identity.session", 1),
        ("identity.monitor_pid", 1),
        ("identity.monitor_start_ticks", "1"),
        ("identity.host", "other-host"),
        ("identity.boot", "00000000-0000-0000-0000-000000000001"),
        ("identity.pid_namespace", "other-namespace"),
    ],
)
def test_exit143_requires_original_failure_and_shutdown_proof(
    endpoint: tuple[Any, dict[str, Any]], field: str, value: Any
) -> None:
    """No scalar exit status repairs missing, conflicting or unbound evidence."""
    paths, receipt = endpoint
    status = receipt["decision"]["workers"][0]["status"]
    objects = {
        "decision": receipt["decision"],
        "status": status,
        "identity": status["identity"],
    }
    if "." in field:
        scope, key = field.split(".")
        objects[scope][key] = value
    else:
        receipt[field] = value
    _write(paths, receipt)
    config, state = snapshot(paths)
    original = paths.run_state_path.read_bytes()
    with pytest.raises(ValueError):
        managed.failed_live_endpoint(paths, config, state)
    assert paths.run_state_path.read_bytes() == original


@pytest.mark.fast
@pytest.mark.parametrize(
    "damage", ["late-failure", "live-process", "usage", "live-phase", "duplicate"]
)
def test_exit143_refuses_late_failure_live_process_or_changed_credit(
    endpoint: tuple[Any, dict[str, Any]], damage: str
) -> None:
    """Retained evidence never substitutes for present quiescence or original credit."""
    paths, receipt = endpoint
    decision = receipt["decision"]
    if damage == "late-failure":
        decision["workers"][0]["status"]["heartbeat_monotonic_s"] = (
            decision["monotonic_s"] + 0.1
        )
    elif damage == "live-process":
        current = read_process_identity(os.getpid())
        assert current is not None
        receipt["environment_owned_processes"][str(os.getpid())] = current[2]
    elif damage == "duplicate":
        decision["workers"].append(copy.deepcopy(decision["workers"][0]))
    _write(paths, receipt)
    if damage == "usage":
        usage = paths.work_dir / "resource_monitor/usage.json"
        atomic_json(usage, {**json.loads(usage.read_text()), "elapsed_seconds": 0})
    elif damage == "live-phase":
        live = paths.pipeline_dir / "live_checkpoint_v1/live.json"
        atomic_json(live, {**json.loads(live.read_text()), "phase": "RUNNING"})
    config, state = snapshot(paths)
    with pytest.raises(ValueError):
        managed.failed_live_endpoint(paths, config, state)


def _native_failed_monitor(root: Path) -> None:
    """Use the production monitor and shell with four inert status-writing roles."""
    policy = MorpionContinualLearningPolicy(
        max_elapsed_seconds=60,
        worker_max_seconds=None,
        shutdown_grace_seconds=5,
        min_available_ram_mb=1,
    )
    operator.prepare_continual_experiment(
        MorpionBootstrapArgs(work_dir=root, training_device="cpu"),
        policy,
        managed_sessions=True,
        model_only_activation=False,
    )
    stub = root.parent / "python_failed_worker"
    stub.write_text(
        f"#!{sys.executable}\n"
        """import os,signal,sys,time
from pathlib import Path
if "-c" in sys.argv:
    code=sys.argv[sys.argv.index("-c")+1]
    if "reevaluation_queue_v1" in code or "control.recv" in code:
        os.execv(sys.executable,[sys.executable,*sys.argv[1:]])
    if "latest_tree_snapshot_path" in code:print("fixture-source");sys.exit(0)
    sys.exit(1)
assert "--persistent-worker" in sys.argv
from chipiron.environments.morpion.bootstrap.persistent_worker_state import WorkerJobState
root=Path(os.environ["MORPION_WORK_DIR"])
role=sys.argv[sys.argv.index("--pipeline-stage")+1]
state=WorkerJobState(root,role)
failed=False
def stop(*_args):
    if not failed:state.update("stopped",exit_code=143)
    state.close();sys.exit(143)
signal.signal(signal.SIGTERM,stop)
state.update("idle")
if role=="growth":
    while len(list((root/"pipeline/worker_processes").glob("*.json")))<4:time.sleep(.02)
    state.update("stopped",exit_code=1)
    failed=True
while True:
    if not failed:state.update("idle")
    time.sleep(.05)
"""
    )
    stub.chmod(0o755)
    original_popen = subprocess.Popen

    def launch(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        kwargs["env"] = {**kwargs["env"], "PYTHON_BIN": str(stub)}
        return original_popen(*args, **kwargs)

    paths = MorpionBootstrapPaths.from_work_dir(root)
    (root / "resource_monitor").mkdir(exist_ok=True)
    script = (
        Path(__file__).resolve().parents[2] / "scripts/launch_morpion_gnome_cluster.sh"
    )
    with pytest.MonkeyPatch.context() as patch, ExitStack() as resources:
        patch.setenv("MORPION_PERSISTENT_WORKERS", "1")
        patch.setenv("MORPION_PERSISTENT_REEVALUATION", "1")
        patch.setattr(operator.subprocess, "Popen", launch)
        with pytest.raises(ValueError, match="Persistent worker group failed"):
            operator._run_monitored(
                paths,
                script,
                policy,
                root / "resource_monitor",
                psutil,
                resources,
                managed_ceiling=60,
            )


@pytest.mark.fast
def test_native_failure_precedes_supervisor143_and_remains_recoverable(
    tmp_path: Path,
) -> None:
    """A real monitor/shell proves the race without launching scientific stages."""
    root = tmp_path / "native"
    source = str(Path(chipiron.__file__).resolve().parents[1])
    with subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            "from pathlib import Path; import sys; from tests.environments.test_morpion_failed_supervisor_recovery import _native_failed_monitor; _native_failed_monitor(Path(sys.argv[1]))",
            str(root),
        ],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join([
                source,
                str(Path(__file__).resolve().parents[2]),
            ]),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=75)
        finally:
            if process.poll() is None:
                # Let the real monitor close its owned groups before returning
                # a failed fixture; a timeout must not strand four native roles.
                process.terminate()
                process.communicate(timeout=10)
    assert process.returncode == 0, output[-10000:]
    paths = MorpionBootstrapPaths.from_work_dir(root)
    config, state = snapshot(paths)
    original = paths.run_state_path.read_bytes()
    endpoint = managed.failed_live_endpoint(paths, config, state)
    receipt = json.loads(
        (
            root
            / f"resource_monitor/session_{endpoint['close']['native_session']}.json"
        ).read_text()
    )
    decision = receipt["decision"]
    assert receipt["supervisor_exit_code"] == 143
    assert decision["supervisor_exit_code"] is None
    assert decision["supervisor_shutdown"] is None
    assert decision["reason"] == "persistent_worker_failed"
    assert len(list((root / "pipeline/worker_processes").glob("*.json"))) == 4
    assert receipt["budget_elapsed_seconds"] >= decision["budget_elapsed_seconds"] > 0
    assert endpoint["close"]["consumed_seconds"] == receipt["budget_elapsed_seconds"]
    assert endpoint["data"]["authorized_seconds"] == 60
    assert not managed._clean_shutdown(receipt)
    assert paths.run_state_path.read_bytes() == original
