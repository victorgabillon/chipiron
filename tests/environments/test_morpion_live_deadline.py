"""Accelerated native monitor control with real lock-owning child processes."""

import json
import math
import os
import signal
import subprocess
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psutil
import pytest

from chipiron.environments.morpion.bootstrap import continual_operator as operator
from chipiron.environments.morpion.bootstrap import live_state, managed_sessions
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from tests.environments.test_morpion_persistent_workers import _unmanaged_configuration


def test_insufficient_resumed_live_credit_refuses_before_native_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The remaining credit must contain checkpoint AND closure, with no reset."""
    monkeypatch.setenv("MORPION_FINAL_PAUSE_CHARGED_SECONDS", "34740")
    _unmanaged_configuration(tmp_path)
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    monitor = tmp_path / "resource_monitor"
    monitor.mkdir()
    usage = monitor / "usage.json"
    usage.write_text('{"elapsed_seconds":34800.25}')
    original = usage.read_bytes()
    config = operator.load_bootstrap_config(paths.bootstrap_config_path)
    config = replace(
        config,
        runtime=replace(
            config.runtime,
            live_checkpoint_seconds=3600,
            live_checkpoint_reserve_seconds=1200,
        ),
    )
    monkeypatch.setattr(operator, "load_bootstrap_config", lambda _: config)
    monkeypatch.setattr(
        operator, "load_bootstrap_run_state", lambda _: SimpleNamespace(metadata={})
    )
    monkeypatch.setattr(
        operator.subprocess,
        "Popen",
        lambda *_a, **_kw: pytest.fail("Exhausted original budget launched workers"),
    )
    handlers = {
        number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)
    }
    with (
        ExitStack() as resources,
        pytest.raises(ValueError, match="Remaining native credit"),
    ):
        operator._run_monitored(
            paths,
            tmp_path / "never-started.sh",
            MorpionContinualLearningPolicy(max_elapsed_seconds=36000),
            monitor,
            psutil,
            resources,
            managed_ceiling=36000,
        )
    assert usage.read_bytes() == original
    assert not list(monitor.glob("session_*.json"))
    assert all(
        signal.getsignal(number) == handler for number, handler in handlers.items()
    )


@pytest.mark.fast
@pytest.mark.parametrize(
    "mode,consumed",
    [
        ("normal", 0),
        ("stalled", 0),
        ("forced", 0),
        ("normal", 10000.25),
        ("forced", 10000),
    ],
)
def test_live_final_pause_and_absolute_closure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    consumed: float,
) -> None:
    """Exercise the complete monitor, TERM/KILL and receipts, not an extracted condition."""
    monkeypatch.setenv("MORPION_FINAL_PAUSE_CHARGED_SECONDS", "34740")
    _unmanaged_configuration(tmp_path)
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    monitor = tmp_path / "resource_monitor"
    monitor.mkdir()
    (monitor / "usage.json").write_text(json.dumps({"elapsed_seconds": consumed}))
    paths.pipeline_dir.mkdir(exist_ok=True)
    lock = paths.pipeline_dir / ".growth_patch_consumer.lock"
    lock.touch()
    state = SimpleNamespace(metadata={}, tree_size_at_last_save=1)
    paths.run_state_path.write_text(json.dumps(vars(state)))
    original_state = paths.run_state_path.read_bytes()
    clock = [100000.0]
    origin = clock[0]
    requests = []
    barriers = []
    finalized = []
    waits = []
    handles = []
    pause_ref = {"id": "pause-fixture", "sha256": "0" * 64}
    config = operator.load_bootstrap_config(paths.bootstrap_config_path)
    config = replace(
        config,
        runtime=replace(
            config.runtime,
            live_checkpoint_seconds=3600,
            live_checkpoint_reserve_seconds=1200,
        ),
    )
    monkeypatch.setattr(operator, "load_bootstrap_config", lambda _: config)
    monkeypatch.setattr(operator, "load_bootstrap_run_state", lambda _: state)
    monkeypatch.setattr(operator, "scientific_records", lambda _: [])
    monkeypatch.setattr(operator, "available_ram_mb", lambda: 20000.0)
    monkeypatch.setattr(
        managed_sessions, "begin_owned", lambda *_a, **_kw: {"launch": "fixture"}
    )
    monkeypatch.setattr(
        managed_sessions, "pending_pause", lambda *_: pause_ref if requests else None
    )
    monkeypatch.setattr(
        managed_sessions,
        "finalize_managed_session_owned",
        lambda *_: finalized.append(clock[0]),
    )

    def pause(_: Any) -> dict[str, Any]:
        requests.append(consumed + clock[0] - origin)
        return {"request": pause_ref}

    monkeypatch.setattr(managed_sessions, "request_pause", pause)
    monkeypatch.setattr(
        live_state,
        "read_owned",
        lambda *_: {
            "phase": "PAUSED" if barriers else "RUNNING",
            "barrier": None,
            "incarnation": "fixture",
            "deadline": origin + 35940 - consumed,
            "reserve_seconds": 1200,
        },
    )
    monkeypatch.setattr(
        live_state, "request_barrier_owned", lambda *_a, **kw: barriers.append(kw)
    )
    script = tmp_path / "supervisor.sh"
    script.write_text("""#!/bin/bash
exec "$PYTHON_BIN" -I -B -c '
import fcntl,json,os,signal,time
from pathlib import Path
p=Path(os.environ["MORPION_WORK_DIR"])
mode=os.environ["TEST_DEADLINE_MODE"]
if mode!="normal":
 f=(p/"pipeline/.growth_patch_consumer.lock").open("rb")
 fcntl.flock(f,fcntl.LOCK_EX)
signal.signal(signal.SIGTERM,signal.SIG_IGN if mode=="forced" else lambda *_:exit(0))
live=p/"pipeline/live_checkpoint_v1/live.json"; live.parent.mkdir(parents=True,exist_ok=True)
live.write_text(json.dumps({"incarnation":"fixture","workers":{"growth":{"identity":{"monitor_pid":int(os.environ["MORPION_RESOURCE_MONITOR_PID"]),"monitor_start_ticks":os.environ["MORPION_RESOURCE_MONITOR_START_TICKS"]}}}}))
(p/"ready").write_text(str(os.getpid()))
while True:time.sleep(.05)
'
""")
    monkeypatch.setenv("TEST_DEADLINE_MODE", mode)
    original_popen = subprocess.Popen

    def launch(*args: Any, **kwargs: Any) -> Any:
        assert (
            float(kwargs["env"]["MORPION_LIVE_DEADLINE"]) == origin + 35940 - consumed
        )
        assert int(kwargs["env"]["MORPION_CLUSTER_MAX_SECONDS"]) == math.floor(
            35940 - consumed
        )
        assert float(kwargs["env"]["MORPION_CLUSTER_ABSOLUTE_DEADLINE"]) == (
            origin + 36000 - consumed
        )
        assert float(kwargs["env"]["MORPION_CLUSTER_WORK_DEADLINE"]) == (
            origin + 35940 - consumed
        )
        handle = original_popen(*args, **kwargs)
        handles.append(handle)
        deadline = time.monotonic() + 5
        while not (tmp_path / "ready").exists():
            assert time.monotonic() < deadline and handle.poll() is None
            time.sleep(0.01)
        clock[0] = origin + 34739 - consumed
        original_wait = handle.wait

        def wait(timeout: float | None = None) -> int:
            if timeout is not None:
                waits.append((consumed + clock[0] - origin, timeout))
                assert clock[0] + timeout <= origin + 36000 - consumed
                if mode == "forced" and timeout > 5 and handle.poll() is None:
                    clock[0] += timeout
                    raise subprocess.TimeoutExpired(handle.args, timeout)
            result = original_wait(timeout=2 if timeout is None else min(2, timeout))
            clock[0] += 0.1
            return result

        monkeypatch.setattr(handle, "wait", wait)
        return handle

    def advance(_: float) -> None:
        clock[0] = (
            origin
            + ((34741 if mode == "normal" else 35940) if requests else 34740)
            - consumed
        )

    monkeypatch.setattr(operator.subprocess, "Popen", launch)
    monkeypatch.setattr(
        operator,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock[0],
            sleep=advance,
            time_ns=time.time_ns,
            clock_gettime=time.clock_gettime,
            CLOCK_BOOTTIME=time.CLOCK_BOOTTIME,
        ),
    )
    try:
        with ExitStack() as resources:
            if mode == "normal":
                operator._run_monitored(
                    paths,
                    script,
                    MorpionContinualLearningPolicy(
                        max_elapsed_seconds=36000,
                        min_available_ram_mb=1,
                        min_free_disk_mb=1,
                    ),
                    monitor,
                    psutil,
                    resources,
                    managed_ceiling=36000,
                )
            else:
                with pytest.raises(ValueError, match="Persistent worker group failed"):
                    operator._run_monitored(
                        paths,
                        script,
                        MorpionContinualLearningPolicy(
                            max_elapsed_seconds=36000,
                            min_available_ram_mb=1,
                            min_free_disk_mb=1,
                        ),
                        monitor,
                        psutil,
                        resources,
                        managed_ceiling=36000,
                    )
    finally:
        for handle in handles:
            if handle.poll() is None:
                os.killpg(handle.pid, signal.SIGKILL)
                handle.wait(timeout=2)
    receipt = next(
        json.loads(p.read_text())
        for p in monitor.glob("session_*.json")
        if not p.name.endswith(".native.json")
    )
    assert requests == [34740]
    if mode == "normal":
        assert barriers == [{"reason": "pause", "deadline": origin + 35940 - consumed}]
    assert receipt["shutdown_confirmed"] and receipt["admission_closed"]
    assert receipt["forced_group_cleanup"] == (mode == "forced")
    assert receipt["reason"] == (
        "operator_pause" if mode == "normal" else "live_checkpoint_deadline_exhausted"
    )
    assert bool(finalized) == (mode == "normal")
    assert receipt["budget_elapsed_seconds"] < 36000
    assert receipt["decision"]["budget_elapsed_seconds"] == (
        34741 if mode == "normal" else 35940
    )
    assert (
        receipt["scratch_retained_for_deadline"] and Path(receipt["scratch"]).exists()
    )
    assert paths.run_state_path.read_bytes() == original_state
    assert not psutil.pid_exists(int((tmp_path / "ready").read_text()))
    assert waits
