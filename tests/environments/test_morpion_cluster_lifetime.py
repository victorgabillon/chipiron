"""Bounded foreground hosting uses the existing stages and stops their descendants."""

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts/launch_morpion_gnome_cluster.sh"
)


def _process_has_exited(pid: int) -> bool:
    """Read procfs atomically enough to tolerate a concurrently reaped process."""
    try:
        status = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError, ProcessLookupError:
        return True
    return status.rsplit(") ", 1)[1].startswith(("Z", "X"))


@pytest.mark.parametrize("interrupt", [False, True, "monitor_death"])
def test_headless_cluster_stops_all_four_worker_groups(
    tmp_path: Path, *, interrupt: bool | str
) -> None:
    """Real shell supervision terminates even descendants that ignore TERM."""
    stub = tmp_path / "python_stub"
    stub.write_text("""#!/usr/bin/env python3
import json, os, signal, subprocess, sys, time
from pathlib import Path
if "--pipeline-stage" not in sys.argv:
    if "-c" in sys.argv:
        if "latest_tree_snapshot_path" in sys.argv[2]:
            print("fixed-source")
            sys.exit(0)
        sys.exit(1)
    sys.exit(0)
stage=sys.argv[sys.argv.index("--pipeline-stage")+1]
if "--reader-cache-dir" in sys.argv:
    cache=Path(sys.argv[sys.argv.index("--reader-cache-dir")+1])
    cache.mkdir(parents=True,exist_ok=True)
    (cache/"owned.sqlite3").write_bytes(b"private lifecycle fixture")
child=subprocess.Popen([sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"])
# Publish readiness only once the complete PID record can be read.
identity=Path(os.environ["MORPION_WORK_DIR"], stage+".json")
temporary=identity.with_suffix('.tmp')
temporary.write_text(json.dumps({"pid":os.getpid(),"child":child.pid}))
temporary.replace(identity)
time.sleep(60)
""")
    stub.chmod(0o755)
    env = dict(
        os.environ,
        MORPION_WORK_DIR=str(tmp_path),
        PYTHON_BIN=str(stub),
        MORPION_CLUSTER_HEADLESS="1",
        MORPION_CLUSTER_MAX_SECONDS="20" if interrupt else "3",
        MORPION_CLUSTER_STOP_GRACE_SECONDS="1",
        MORPION_CLUSTER_OPEN_STATUS="0",
        MORPION_CLUSTER_SHOW_RECAP="0",
        MORPION_GROWTH_SHOW_RECAP="0",
        MORPION_CLUSTER_WORKERS="all",
        MORPION_SEED_MODELS_FROM_WORK_DIR="",
    )
    owner = None
    if interrupt == "monitor_death":
        owner = subprocess.Popen(["sleep", "60"])
        env["MORPION_RESOURCE_MONITOR_PID"] = str(owner.pid)
        env["MORPION_RESOURCE_MONITOR_START_TICKS"] = (
            Path(f"/proc/{owner.pid}/stat").read_text().rsplit(") ", 1)[1].split()[19]
        )
    process = subprocess.Popen(
        ["bash", str(_SCRIPT)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 8
        stages = ("growth", "dataset_worker", "training_worker", "reevaluation")
        while time.monotonic() < deadline and not all(
            (tmp_path / f"{stage}.json").exists() for stage in stages
        ):
            time.sleep(0.05)
        assert all((tmp_path / f"{stage}.json").exists() for stage in stages)
        if owner is not None:
            owner.kill()
            owner.wait(timeout=3)
        elif interrupt:
            process.send_signal(signal.SIGTERM)
        output, _ = process.communicate(timeout=13)
        assert process.returncode == (143 if interrupt is True else 0), output
        if owner is not None:
            assert "resource monitor exited" in output
        assert "all worker groups stopped" in output
        for line in output.splitlines():
            if "private_reader_cache=" in line:
                assert not Path(line.split("private_reader_cache=")[1]).exists()
        for stage in stages:
            for pid in json.loads((tmp_path / f"{stage}.json").read_text()).values():
                # Successful launcher exit itself confirms quiescence, without a
                # second test-only grace period that hides incomplete shutdown.
                assert _process_has_exited(pid), (pid, output)
    finally:
        if owner is not None and owner.poll() is None:
            owner.kill()
            owner.wait(timeout=3)
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            process.communicate(timeout=13)


def test_cluster_rejects_horizon_over_twelve_hours(tmp_path: Path) -> None:
    """The cap includes the shutdown grace period, before any worker is spawned."""
    env = dict(
        os.environ,
        MORPION_CLUSTER_HEADLESS="1",
        MORPION_WORK_DIR=str(tmp_path),
        MORPION_CLUSTER_MAX_SECONDS="43200",
        MORPION_CLUSTER_STOP_GRACE_SECONDS="60",
    )
    result = subprocess.run(
        ["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, timeout=5
    )
    assert result.returncode != 0
    assert "at most 43200" in result.stderr
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("worker_exit", [0, 1])
def test_growth_reserve_stops_restarts_without_hiding_failure(
    tmp_path: Path, worker_exit: int
) -> None:
    """The actual shell stops a successful Growth poll, never a failing one."""
    import sys

    stub = tmp_path / "python_stub"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import os,sys\n"
        "from pathlib import Path\n"
        "if '-c' in sys.argv:\n"
        "    code=sys.argv[2]; sys.argv=sys.argv[2:]; exec(code); sys.exit(0)\n"
        "if '--pipeline-stage' not in sys.argv: sys.exit(0)\n"
        "with Path(os.environ['MORPION_WORK_DIR'],'calls').open('a') as f:\n"
        "    f.write('growth\\n')\n"
        f"sys.exit({worker_exit})\n"
    )
    stub.chmod(0o755)
    result = subprocess.run(
        ["bash", str(_SCRIPT)],
        env=dict(
            os.environ,
            MORPION_WORK_DIR=str(tmp_path),
            PYTHON_BIN=str(stub),
            MORPION_SCIENTIFIC="0",
            MORPION_PERSISTENT_WORKERS="0",
            MORPION_CLUSTER_HEADLESS="1",
            MORPION_CLUSTER_MAX_SECONDS="10",
            MORPION_CLUSTER_STOP_GRACE_SECONDS="1",
            MORPION_CLUSTER_OPEN_STATUS="0",
            MORPION_CLUSTER_SHOW_RECAP="0",
            MORPION_GROWTH_SHOW_RECAP="0",
            MORPION_CLUSTER_WORKERS="growth",
            MORPION_SEED_MODELS_FROM_WORK_DIR="",
            MORPION_GROWTH_HARD_DEADLINE=str(time.monotonic() + 10),
            MORPION_GROWTH_FINALIZATION_SECONDS="30",
        ),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == worker_exit, result.stdout + result.stderr
    assert (tmp_path / "calls").read_text().splitlines() == ["growth"]
    assert ("not restarting" in result.stdout) == (worker_exit == 0)
    assert "all worker groups stopped" in result.stdout


def test_scientific_cache_cleanup_follows_group_quiescence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the supervisor's private cache is retired after ignoring-TERM children stop."""
    monkeypatch.setenv("MORPION_SCIENTIFIC", "1")
    (tmp_path / "run_state.json").write_text(
        '{"latest_tree_snapshot_path": "fixed-source"}'
    )
    test_headless_cluster_stops_all_four_worker_groups(tmp_path, interrupt=True)


@pytest.mark.parametrize(
    ("stop", "persistence"),
    [
        (stop, persistence)
        for stop in ("worker_death", "term", "int", "monitor_death")
        for persistence in ("all", "queued", "growth")
    ]
    + [("cold_worker_failure", "queued")],
)
def test_persistent_supervisor_reaps_orphans_before_cache_cleanup(
    tmp_path: Path, stop: str, persistence: str
) -> None:
    """Python is its group leader; even an orphan holding stdout cannot hide death."""
    import sys

    stub = tmp_path / "persistent_python_stub"
    stub.write_text(
        f"#!{sys.executable}\n"
        """
import json,os,signal,subprocess,sys,time
from pathlib import Path
if '-c' in sys.argv:
    index=sys.argv.index('-c'); code=sys.argv[index+1]
    sys.argv=[sys.argv[0], *sys.argv[index+2:]]
    exec(code)
    sys.exit(0)
if '--pipeline-stage' not in sys.argv:
    print('source')
    sys.exit(0)
stage=sys.argv[sys.argv.index('--pipeline-stage')+1]
mode=os.environ['MORPION_PERSISTENT_WORKERS']
persistent=mode=='1' or (mode=='growth' and stage=='growth') or stage=='reevaluation'
assert ('--persistent-worker' in sys.argv)==persistent
assert ('--worker-poll-seconds' in sys.argv)==persistent
if stage=='reevaluation':
    assert sys.argv[sys.argv.index('--reevaluation-max-nodes-per-patch')+1]=='2048'
if '--reader-cache-dir' in sys.argv:
    cache=Path(sys.argv[sys.argv.index('--reader-cache-dir')+1]);cache.mkdir(parents=True,exist_ok=True)
    (cache/'owned.sqlite3').write_bytes(b'private')
streams = {}
if os.environ.get('FIXTURE_COLD_FAILURE') == '1' and stage == 'training_worker':
    streams = {'stdout': subprocess.DEVNULL, 'stderr': subprocess.DEVNULL}
child=subprocess.Popen([sys.executable,'-c','import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)'], **streams)
# Publish readiness only once the complete PID record can be read.
identity=Path(os.environ['MORPION_WORK_DIR'],stage+'.json')
temporary=identity.with_suffix('.tmp')
temporary.write_text(json.dumps({'pid':os.getpid(),'child':child.pid}))
temporary.replace(identity)
time.sleep(60)
""",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    (tmp_path / "run_state.json").write_text(
        '{"latest_tree_snapshot_path":"source"}', encoding="utf-8"
    )
    (tmp_path / "bootstrap_config.json").write_text(
        '{"metadata":{"reevaluation_queue_v1":{"chunk_rows":2048}}}'
    )
    owner = subprocess.Popen(["sleep", "60"])
    env = dict(
        os.environ,
        MORPION_PERSISTENT_WORKERS={"all": "1", "queued": "0", "growth": "growth"}[
            persistence
        ],
        MORPION_PERSISTENT_REEVALUATION="auto",
        MORPION_SCIENTIFIC="1",
        MORPION_WORK_DIR=str(tmp_path),
        PYTHON_BIN=str(stub),
        MORPION_CLUSTER_HEADLESS="1",
        MORPION_CLUSTER_MAX_SECONDS="20",
        MORPION_CLUSTER_STOP_GRACE_SECONDS="1",
        MORPION_CLUSTER_WORKERS="all",
        MORPION_CLUSTER_OPEN_STATUS="0",
        MORPION_CLUSTER_SHOW_RECAP="0",
        MORPION_GROWTH_SHOW_RECAP="0",
        MORPION_SEED_MODELS_FROM_WORK_DIR="",
        FIXTURE_COLD_FAILURE="1" if stop == "cold_worker_failure" else "0",
        MORPION_RESOURCE_MONITOR_PID=str(owner.pid),
        MORPION_RESOURCE_MONITOR_START_TICKS=Path(f"/proc/{owner.pid}/stat")
        .read_text(encoding="utf-8")
        .rsplit(") ", 1)[1]
        .split()[19],
    )
    process = subprocess.Popen(
        ["bash", str(_SCRIPT)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        stages = ("growth", "dataset_worker", "training_worker", "reevaluation")
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not all(
            (tmp_path / f"{s}.json").exists() for s in stages
        ):
            time.sleep(0.05)
        assert all((tmp_path / f"{s}.json").exists() for s in stages)
        pids = {s: json.loads((tmp_path / f"{s}.json").read_text()) for s in stages}
        if stop in {"worker_death", "cold_worker_failure"}:
            stage = (
                "training_worker"
                if persistence == "all" or stop == "cold_worker_failure"
                else "growth"
                if persistence == "growth"
                else "reevaluation"
            )
            os.kill(pids[stage]["pid"], signal.SIGKILL)
        elif stop == "monitor_death":
            owner.kill()
            owner.wait(timeout=3)
        else:
            process.send_signal(signal.SIGTERM if stop == "term" else signal.SIGINT)
        output, _ = process.communicate(timeout=13)
        assert (
            process.returncode
            == {
                "worker_death": 1,
                "cold_worker_failure": 1,
                "monitor_death": 0,
                "term": 143,
                "int": 130,
            }[stop]
        ), output
        assert "all worker groups stopped" in output
        if stop == "worker_death":
            assert "persistent worker exited" in output
        elif stop == "cold_worker_failure":
            assert "worker group failed" in output
            assert "ending group for supervised shutdown" in output
            assert "restarting in" not in output
            assert (
                json.loads((tmp_path / "training_worker.json").read_text())
                == pids["training_worker"]
            )
        for info in pids.values():
            assert all(_process_has_exited(pid) for pid in info.values()), output
        for line in output.splitlines():
            if "private_reader_cache=" in line:
                assert not Path(line.split("private_reader_cache=")[1]).exists()
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            process.communicate(timeout=13)
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=3)


@pytest.mark.fast
@pytest.mark.parametrize("value", ["1", "growth", "invalid"])
def test_persistent_cluster_refuses_unsupported_unmonitored_mode(
    tmp_path: Path, value: str
) -> None:
    """Opt-in validation precedes creation of logs, caches or scientific directories."""
    destination = tmp_path / "absent"
    env = dict(
        os.environ,
        MORPION_WORK_DIR=str(destination),
        MORPION_PERSISTENT_WORKERS=value,
        MORPION_SCIENTIFIC="0",
        MORPION_CLUSTER_HEADLESS="1",
    )
    result = subprocess.run(
        ["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, timeout=5
    )
    assert result.returncode != 0 and not destination.exists()


@pytest.mark.fast
@pytest.mark.parametrize("mode", [None, "0", "1", "growth"])
def test_native_monitor_defaults_only_growth_to_persistent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    """The supervisor receives the native default or exact explicit override."""
    from tests.environments.test_morpion_persistent_shutdown import _owned_deadline

    if mode is None:
        monkeypatch.delenv("MORPION_PERSISTENT_WORKERS", raising=False)
    else:
        monkeypatch.setenv("MORPION_PERSISTENT_WORKERS", mode)
    original_popen = subprocess.Popen
    captured = []

    def launch(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        environment = kwargs.get("env")
        assert isinstance(environment, dict)
        captured.append(environment["MORPION_PERSISTENT_WORKERS"])
        return original_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    result = _owned_deadline(tmp_path, monkeypatch, 0)
    assert result["shutdown_confirmed"]
    assert captured == ["growth" if mode is None else mode]
