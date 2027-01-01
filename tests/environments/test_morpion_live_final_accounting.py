"""Compose native bounded shutdown, a tiny complete cut and managed accounting.

Only time and participant dispatch are controlled: the monitor, cut preparation,
validation, authority publication and managed lifecycle are production callers.
This source regression is not an installed or full-size checkpoint-fit witness.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import psutil
import pytest

from chipiron.environments.morpion.bootstrap import continual_operator as operator
from chipiron.environments.morpion.bootstrap import (
    live_prediction_origins,
    live_recovery,
    live_state,
    managed_sessions,
)
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.execution_profile import (
    bootstrap_execution,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
    growth_tree_ownership,
    read_object,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    MorpionBootstrapLauncherArgs,
)
from chipiron.environments.morpion.bootstrap.live_growth import initialize_live_growth
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_live_runtime import _prepare
from tests.environments.test_morpion_managed_sessions import controlled_close

if TYPE_CHECKING:
    from pathlib import Path

_PARTICIPANTS = """import json,os,signal,subprocess,sys,time
from pathlib import Path
children=[]
stopping=False
def stop(*_):
 global stopping
 stopping=True
signal.signal(signal.SIGTERM,stop)
try:
 for _ in range(3):
  children.append(subprocess.Popen([sys.executable,'-I','-B','-c','import time;time.sleep(60)']))
 def identity(pid):
  fields=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()
  return {'pid':pid,'start_ticks':fields[19],'session':int(fields[3]),
   'monitor_pid':int(os.environ['MORPION_RESOURCE_MONITOR_PID']),
   'monitor_start_ticks':os.environ['MORPION_RESOURCE_MONITOR_START_TICKS'],
   'boot':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
   'pid_namespace':os.readlink('/proc/self/ns/pid')}
 roles=json.loads(os.environ['TEST_CLOSURE_ROLES'])
 workers=dict(zip(roles,map(identity,[os.getpid(),*[p.pid for p in children]]),strict=True))
 ready=Path(os.environ['MORPION_WORK_DIR'],'participants.json')
 temporary=ready.with_suffix('.tmp')
 temporary.write_text(json.dumps(workers))
 temporary.replace(ready)
 while not stopping:time.sleep(.01)
finally:
 for child in children:
  if child.poll() is None:child.terminate()
 for child in children:child.wait(timeout=2)
"""


def _composed_monitor(root: Path, mode: str) -> None:
    """Run in a separate owner process so final inspection proves quiescence."""
    with pytest.MonkeyPatch.context() as monkeypatch, ExitStack() as lifetime:
        local_leaderboard(monkeypatch, root.parent)
        monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
        monkeypatch.delenv("CHIPIRON_SHARED_PREPARATION_REUSE", raising=False)
        monkeypatch.setenv("CHIPIRON_CANDIDATE_WORKERS", "1")
        lifetime.enter_context(
            bootstrap_execution(
                MorpionBootstrapArgs(
                    root,
                    training_device="cpu",
                    execution_profile="strict_math",
                    torch_intra_op_threads=1,
                    torch_inter_op_threads=1,
                ),
                process_start=True,
            )
        )
        args, paths = _prepare(root, seconds=36000, checkpoint_reserve_seconds=1200)
        # Reuse the small accounting fixture solely for prior, already-closed credit.
        # The session under test must produce its own native monitor receipts.
        controlled_close(paths, early=True)
        prior = load_bootstrap_run_state(paths.run_state_path).metadata[
            managed_sessions.KEY
        ]
        consumed = prior["consumed_seconds"]
        assert consumed == 1.25
        clock = [time.monotonic()]
        origin = clock[0]
        monitor = root / "resource_monitor"
        monkeypatch.setenv("MORPION_FINAL_PAUSE_CHARGED_SECONDS", "34740")
        monkeypatch.setenv(
            "TEST_CLOSURE_ROLES",
            json.dumps(["growth", *sorted(live_state.ROLES - {"growth"})]),
        )
        script = root / "supervisor.sh"
        script.write_text(
            '#!/bin/bash\nexec "$PYTHON_BIN" -I -B -c '
            "'" + _PARTICIPANTS.replace("'", "'\"'\"'") + "'\n"
        )
        handles = []
        waits = []
        cuts = []
        workers = {}
        incarnation = ""
        runner = None
        tracker = None
        last_positive = b""
        final_attempted = False
        interrupted = False

        def verify(prepared: Any) -> None:
            if final_attempted and mode == "verify_interrupted":
                raise SystemExit(143)
            assert runner is not None and tracker is not None
            live_recovery.validate_runtime_cut(paths, prepared, runner, tracker)

        def cut() -> None:
            assert runner is not None and tracker is not None

            def prepare(frozen: Any) -> Any:
                prepared = live_recovery.prepare_runtime_cut(
                    paths, frozen, runner, tracker
                )
                cuts.append(prepared.latest_runtime_checkpoint_path)
                return prepared

            with growth_tree_ownership(paths), growth_receipt_ownership(paths):
                value = live_state.read_owned(paths, incarnation)
                for role, identity in workers.items():
                    live_state.park_owned(
                        paths, incarnation, role, identity, value["barrier"]["id"]
                    )
                saved = live_state.commit_cut_owned(
                    paths, incarnation, workers["growth"], prepare, verify
                )
                assert saved.latest_runtime_checkpoint_path is not None
                checkpoint = root / saved.latest_runtime_checkpoint_path
                live_prediction_origins.accept_checkpoint_binding(
                    tracker,
                    checkpoint,
                    read_object(checkpoint.parent / live_recovery.ORIGINS)["origins"],
                )

        original_popen = subprocess.Popen

        def launch(*arguments: Any, **kwargs: Any) -> Any:
            nonlocal runner, tracker, workers, incarnation, last_positive
            environment = kwargs["env"]
            assert float(environment["MORPION_LIVE_DEADLINE"]) == (
                origin + 35940 - consumed
            )
            assert float(environment["MORPION_CLUSTER_ABSOLUTE_DEADLINE"]) == (
                origin + 36000 - consumed
            )
            handle = original_popen(*arguments, **kwargs)
            handles.append(handle)
            ready = root / "participants.json"
            deadline = time.monotonic() + 5
            while not ready.exists():
                assert time.monotonic() < deadline and handle.poll() is None
                time.sleep(0.01)
            workers = read_object(ready)
            # Place the last periodic cut inside its original maximum-loss window
            # before jumping to the final pause. An overdue cut must still refuse.
            clock[0] = origin + 33000 - consumed
            for name, value in environment.items():
                if name.startswith("MORPION_") or name in {"TMPDIR", "SQLITE_TMPDIR"}:
                    monkeypatch.setenv(name, value)
            # The fixture executes Growth in this process; mirror the existing
            # bind_monitored_storage helper after adopting the monitor's routing.
            monkeypatch.setattr(tempfile, "tempdir", environment["TMPDIR"])
            launcher = MorpionBootstrapLauncherArgs(
                args, pipeline_stage="growth", scientific=True, max_cycles=1
            )
            with growth_tree_ownership(paths), growth_receipt_ownership(paths):
                runner, state, sources, models = initialize_live_growth(
                    launcher, paths, load_bootstrap_run_state(paths.run_state_path)
                )
                lifetime.callback(sources.close)
                lifetime.callback(models.close)
                lifetime.callback(runner.discard_uncommitted_runtime)
                tracker = runner.prediction_origins()
                assert tracker is not None
                value = live_state.create_owned(
                    paths,
                    state,
                    workers,
                    deadline=origin + 35940 - consumed,
                    last_cut_started=clock[0],
                    max_loss_seconds=3600,
                    reserve_seconds=1200,
                )
                incarnation = value["incarnation"]
                live_state.request_barrier_owned(paths, incarnation, reason="periodic")
            cut()
            last_positive = paths.run_state_path.read_bytes()
            assert len(cuts) == 1
            clock[0] = origin + 34739 - consumed
            original_wait = handle.wait

            def wait(timeout: float | None = None) -> int:
                if timeout is not None:
                    waits.append(timeout)
                    assert clock[0] + timeout <= origin + 36000 - consumed
                result = original_wait(
                    timeout=2 if timeout is None else min(2, timeout)
                )
                clock[0] += 0.1
                return result

            monkeypatch.setattr(handle, "wait", wait)
            return handle

        def advance(_: float) -> None:
            nonlocal final_attempted, interrupted
            value = read_object(live_state.root_path(paths))
            if value["barrier"] is None:
                clock[0] = origin + 34740 - consumed
            elif not final_attempted:
                assert value["barrier"]["reason"] == "pause"
                assert value["barrier"]["deadline"] == origin + 35940 - consumed
                final_attempted = True
                if mode == "verify_interrupted":
                    with pytest.raises(SystemExit) as failure:
                        cut()
                    assert failure.value.code == 143
                    interrupted = True
                    assert paths.run_state_path.read_bytes() == last_positive
                else:
                    cut()
                clock[0] = origin + (35940 if interrupted else 34741) - consumed
            else:
                time.sleep(0.01)
                clock[0] += 0.01

        fake_time = SimpleNamespace(
            monotonic=lambda: clock[0],
            sleep=advance,
            time_ns=time.time_ns,
            clock_gettime=time.clock_gettime,
            CLOCK_BOOTTIME=time.CLOCK_BOOTTIME,
        )
        monkeypatch.setattr(operator, "time", fake_time)
        monkeypatch.setattr(live_state, "time", fake_time)
        monkeypatch.setattr(managed_sessions, "time", fake_time)
        monkeypatch.setattr(operator.subprocess, "Popen", launch)
        try:
            with ExitStack() as resources:
                assert args.continual_learning is not None
                if mode == "verify_interrupted":
                    with pytest.raises(
                        ValueError, match="Persistent worker group failed"
                    ):
                        operator._run_monitored(
                            paths,
                            script,
                            args.continual_learning,
                            monitor,
                            psutil,
                            resources,
                            managed_ceiling=36000,
                        )
                else:
                    operator._run_monitored(
                        paths,
                        script,
                        args.continual_learning,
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
        assert final_attempted and len(cuts) == 2 and cuts[0] != cuts[1] and waits
        state = load_bootstrap_run_state(paths.run_state_path)
        assert state.tree_size_at_last_save == 1
        assert state.latest_runtime_checkpoint_path == cuts[0 if interrupted else 1]
        assert read_object(live_state.root_path(paths))["phase"] == (
            "FAILED" if interrupted else "PAUSED"
        )
        assert all(
            not psutil.pid_exists(identity["pid"]) for identity in workers.values()
        )
        (root / "result.json").write_text(
            json.dumps({
                "clock": clock[0],
                "origin": origin,
                "consumed": consumed,
                "prior_sessions": prior["sessions"],
                "cuts": cuts,
                "workers": workers,
            })
        )


@pytest.mark.parametrize("mode", ["normal", "verify_interrupted"])
def test_final_cut_native_receipt_and_managed_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A durable cut and reaped workers alone never authorize an uncertain close."""
    root = tmp_path / "work"
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys;from pathlib import Path;"
                "from tests.environments.test_morpion_live_final_accounting "
                "import _composed_monitor;_composed_monitor(Path(sys.argv[1]),sys.argv[2])"
            ),
            str(root),
            mode,
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = read_object(root / "result.json")
    # Inspection shares the deliberately accelerated clock, after the real owner exited.
    monkeypatch.setattr(
        managed_sessions, "time", SimpleNamespace(monotonic=lambda: result["clock"])
    )
    paths = MorpionBootstrapPaths.from_work_dir(root)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    state = load_bootstrap_run_state(paths.run_state_path)
    summary = managed_sessions.inspect(paths, config, state)
    assert summary is not None
    usage = read_object(root / "resource_monitor/usage.json")
    identifier = usage["session"]
    receipt = read_object(root / f"resource_monitor/session_{identifier}.json")
    decision = read_object(root / f"resource_monitor/decision_{identifier}.json")
    assert receipt["decision"] == decision
    assert usage["elapsed_seconds"] == receipt["budget_elapsed_seconds"]
    assert result["consumed"] + receipt["elapsed_seconds"] == pytest.approx(
        usage["elapsed_seconds"]
    )
    assert receipt["shutdown_confirmed"] and receipt["admission_closed"]
    assert not receipt["forced_group_cleanup"] and not receipt["shutdown_grace_expired"]
    assert decision["worker_failures"] == [] and decision["control_failure"] is None
    assert receipt["scratch_retained_for_deadline"]
    assert usage["elapsed_seconds"] < 36000
    assert decision["native_deadlines"] == {
        "absolute_monotonic_s": result["origin"] + 36000 - result["consumed"],
        "checkpoint_monotonic_s": result["origin"] + 35940 - result["consumed"],
        "final_pause_monotonic_s": result["origin"] + 34740 - result["consumed"],
        "initial_consumed_seconds": result["consumed"],
    }
    original = paths.run_state_path.read_bytes()
    if mode == "normal":
        assert receipt["reason"] == "operator_pause"
        assert decision["budget_elapsed_seconds"] == 34741
        assert summary["status"] == "paused" and summary["active"] is None
        assert summary["consumed_seconds"] == usage["elapsed_seconds"]
        assert summary["sessions"][:-1] == result["prior_sessions"]
        assert len(summary["sessions"]) == 2
        managed_sessions.recover_close_owned(paths, config)
    else:
        assert receipt["reason"] == "live_checkpoint_deadline_exhausted"
        assert decision["budget_elapsed_seconds"] == 35940
        assert (
            summary["status"] == "blocked/uncertain" and summary["active"] is not None
        )
        assert summary["consumed_seconds"] == result["consumed"]
        assert summary["sessions"] == result["prior_sessions"]
        assert summary["pending_native_decision"] == decision
        with pytest.raises(ValueError, match="no positively validated close"):
            managed_sessions.recover_close_owned(paths, config)
        with pytest.raises(ValueError, match="uncertain shutdown or consumed credit"):
            managed_sessions.failed_live_endpoint(paths, config, state)
        with pytest.raises(ValueError, match="active/uncertain or history full"):
            managed_sessions.begin_owned(
                paths, config, "refused-resume", result["clock"], 60
            )
    assert paths.run_state_path.read_bytes() == original
