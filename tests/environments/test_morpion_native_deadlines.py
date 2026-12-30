"""Original operational deadlines with real kernel locks and accelerated clocks."""

import fcntl
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chipiron.environments.morpion.bootstrap import generation_publication_io as io
from chipiron.environments.morpion.bootstrap import native_deadlines
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
    shared_preparation as shared,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
    state_split_cache as split,
)

_KEYS = (
    "MORPION_CLUSTER_WORK_DEADLINE",
    "MORPION_LIVE_DEADLINE",
    "MORPION_GROWTH_HARD_DEADLINE",
    "MORPION_GROWTH_JOB_DEADLINE",
)


@pytest.fixture(autouse=True)
def isolated_deadlines(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never inherit the executing developer's operational allowance."""
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("MORPION_CLUSTER_ABSOLUTE_DEADLINE", raising=False)
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "60")


def test_original_deadline_is_minimum_not_renewed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit bound replaces a legacy timeout, never another native bound."""
    assert native_deadlines.work_deadline() is None
    assert native_deadlines.work_deadline(1000) == 1000
    for key, value in zip(_KEYS, (400, 300, 200, 100), strict=True):
        monkeypatch.setenv(key, str(value))
        assert native_deadlines.work_deadline(1000) == value
    assert native_deadlines.work_deadline(50) == 50


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "", "bad"])
def test_invalid_inherited_clock_refuses(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """A malformed inherited bound is never replaced with a fresh allowance."""
    monkeypatch.setenv(_KEYS[0], value)
    with pytest.raises(ValueError):
        native_deadlines.work_deadline(1000)


def _lock_case(tmp_path: Path, kind: str) -> tuple[Any, Path, Any]:
    """Select the real production ownership entry, not a substitute lock loop."""
    if kind == "publication":
        paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
        paths.pipeline_dir.mkdir(parents=True)
        return (
            io,
            paths.pipeline_dir / ".growth_patch_consumer.lock",
            lambda: io.growth_receipt_ownership(paths, create=False, wait=True),
        )
    if kind == "shared":
        return shared, tmp_path / ".lock", lambda: shared._ownership(tmp_path)
    return split, tmp_path / ".lock", lambda: split._lock(tmp_path / ".lock")


@pytest.mark.parametrize("kind", ["publication", "shared", "split"])
@pytest.mark.parametrize("event", ["healthy_slow", "expired", "interrupted"])
def test_real_contended_lock_uses_original_allowance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, event: str
) -> None:
    """A healthy 601s owner is allowed; expiry/interruption never steals its lock."""
    module, lock_path, acquire = _lock_case(tmp_path, kind)
    clock = [100.0]
    monkeypatch.setenv(_KEYS[0], "1000")
    with lock_path.open("a+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def advance(_seconds: float) -> None:
            if event == "interrupted":
                raise SystemExit(143)
            clock[0] = 701.0 if event == "healthy_slow" else 1000.0
            if event == "healthy_slow":
                fcntl.flock(owner, fcntl.LOCK_UN)

        monkeypatch.setattr(
            module,
            "time",
            SimpleNamespace(monotonic=lambda: clock[0], time=time.time, sleep=advance),
        )
        if event == "healthy_slow":
            with acquire():
                assert clock[0] == 701.0
                with lock_path.open("rb") as contender, pytest.raises(BlockingIOError):
                    fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            refusal = (
                SystemExit
                if event == "interrupted"
                else (TimeoutError, BlockingIOError)
            )
            with pytest.raises(refusal), acquire():
                pytest.fail("Refused ownership entered its body")
            with lock_path.open("rb") as contender, pytest.raises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("kind", ["publication", "shared", "split"])
def test_expired_clock_refuses_even_an_uncontended_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """No new work starts merely because a lock becomes available after expiry."""
    _module, path, acquire = _lock_case(tmp_path, kind)
    path.touch()
    monkeypatch.setenv(_KEYS[0], "0")
    with pytest.raises((TimeoutError, BlockingIOError)), acquire():
        pytest.fail("Expired original allowance admitted work")


def test_growth_admission_remains_nonblocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inherited clocks do not turn initial admission into a waiting publisher."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    paths.pipeline_dir.mkdir(parents=True)
    monkeypatch.setenv(_KEYS[0], str(time.monotonic() + 1000))
    with (paths.pipeline_dir / ".growth_patch_consumer.lock").open("a+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (
            pytest.raises(io.GrowthAdmissionContendedError),
            io.growth_receipt_ownership(paths, create=False, admission=True),
        ):
            pytest.fail("Competing initial admission acquired ownership")


def test_failure_fence_uses_closure_not_expired_work_allowance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure can be fenced after work expiry, never after absolute closure."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    paths.pipeline_dir.mkdir(parents=True)
    (paths.pipeline_dir / ".growth_patch_consumer.lock").touch()
    monkeypatch.setenv(_KEYS[0], "0")
    monkeypatch.setenv("MORPION_CLUSTER_ABSOLUTE_DEADLINE", str(time.monotonic() + 30))
    with io.growth_receipt_ownership(
        paths, create=False, wait=True, wait_until=time.monotonic() + 1, closing=True
    ):
        pass
    monkeypatch.setenv("MORPION_CLUSTER_ABSOLUTE_DEADLINE", "0")
    with (
        pytest.raises(io.GrowthOwnershipBlockingIOError),
        io.growth_receipt_ownership(
            paths,
            create=False,
            wait=True,
            wait_until=time.monotonic() + 1,
            closing=True,
        ),
    ):
        pytest.fail("Absolute closing budget was renewed")


def test_shared_existing_reader_keeps_nonblocking_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The existing deadline=now cache probe does not consume or renew native time."""
    monkeypatch.setenv(_KEYS[0], str(time.monotonic() + 1000))
    with (
        shared._ownership(tmp_path, deadline=time.monotonic()),
        pytest.raises(TimeoutError),
        shared._ownership(tmp_path, deadline=time.monotonic()),
    ):
        pytest.fail("Contended existing-only probe waited or stole ownership")


def _shell_function(name: str, following: str) -> str:
    source = (
        Path(__file__).resolve().parents[2] / "scripts/launch_morpion_gnome_cluster.sh"
    ).read_text()
    start = source.index(name + "() {")
    return source[start : source.index(following, start)] + "\n"


def test_shell_phase_waits_share_original_endpoint(tmp_path: Path) -> None:
    """TERM/KILL reserve receipt time inside the same absolute inherited cap."""
    script = _shell_function("cluster_wait_deadline", "\nstop_headless_workers()")
    # This inert helper is the real shell function; its only subprocess is the
    # existing Python clock arithmetic. No worker or scientific process runs.
    result = subprocess.run(
        [
            "bash",
            "-c",
            script
            + """
SECONDS=17
term_start="$SECONDS"; term=$(cluster_wait_deadline 30 25)
kill_start="$SECONDS"; kill=$(cluster_wait_deadline 5 20)
printf "%s %s %s %s\\n" "$term_start" "$term" "$kill_start" "$kill"
""",
        ],
        env=dict(
            os.environ,
            PYTHON_BIN=sys.executable,
            MORPION_CLUSTER_ABSOLUTE_DEADLINE=str(time.monotonic() + 27),
        ),
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    term_start, term, kill_start, kill = map(int, result.stdout.split())
    assert 0 <= term - term_start <= 1
    assert 0 <= kill - kill_start <= 4


def test_shell_term_trap_preserves_successful_deadline_calculation() -> None:
    """A cancelled ACK's exit status cannot falsely exhaust TERM grace."""
    script = _shell_function("cluster_wait_deadline", "\nstop_headless_workers()")
    script += """
SECONDS=17
trap 'before=$SECONDS; deadline=$(cluster_wait_deadline 3 25); status=$?; echo "$before $deadline $status"' TERM
bash -c 'kill -TERM "$PPID"; exit 7'
"""
    result = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=5, check=False
    )
    before, deadline, status = map(int, result.stdout.split())
    assert status == 0, (result.stdout, result.stderr)
    assert deadline == before + 3


@pytest.mark.parametrize("ignore_term", [False, True])
def test_actual_shell_absolute_closure_reaps_owned_group(
    tmp_path: Path, ignore_term: bool
) -> None:
    """The real shell TERM/KILL/reap path retains accounted scratch on closure."""
    script = (
        _shell_function("worker_groups_running", "\nresource_monitor_running()")
        + _shell_function("cluster_wait_deadline", "\nstop_headless_workers()")
        + _shell_function("stop_headless_workers", "\n# Only the monitor/supervisor")
        + """
set -u
CLUSTER_STOPPED=0; CLUSTER_STOP_FAILED=0; CLUSTER_WORKER_FAILED=0
CLUSTER_TERM_DEADLINE=""; CLUSTER_KILL_CONFIRM_SECONDS=5
CLUSTER_CACHE_ROOT="$TEST_ROOT/cache"; mkdir "$CLUSTER_CACHE_ROOT"
mkfifo "$TEST_ROOT/ready"
setsid "$PYTHON_BIN" -I -B -c '
import os,signal,sys
from pathlib import Path
signal.signal(signal.SIGTERM,signal.SIG_IGN if os.environ["IGNORE_TERM"]=="1" else lambda *_:sys.exit(0))
with (Path(os.environ["TEST_ROOT"])/"ready").open("w") as stream:stream.write("ready\\n")
while True:signal.pause()
' &
worker=$!; echo "$worker" > "$TEST_ROOT/pid"
CLUSTER_PIDS=("$worker")
read -r ready < "$TEST_ROOT/ready"
stop_headless_workers
echo "RESULT $CLUSTER_STOP_FAILED $CLUSTER_WORKER_FAILED"
"""
    )
    child = subprocess.Popen(
        ["bash", "-c", script],
        env=dict(
            os.environ,
            PYTHON_BIN=sys.executable,
            TEST_ROOT=str(tmp_path),
            IGNORE_TERM="1" if ignore_term else "0",
            MORPION_CLUSTER_STOP_GRACE_SECONDS="2",
            MORPION_CLUSTER_ABSOLUTE_DEADLINE=str(time.monotonic() + 30),
            MORPION_SUPERVISOR_SHUTDOWN_FD="3",
        ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = child.communicate(timeout=8)
        assert child.returncode == 0, (stdout, stderr)
        assert f"RESULT {int(ignore_term)} {int(ignore_term)}" in stdout
        assert (tmp_path / "cache").is_dir()
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / "pid").read_text()), 0)
    finally:
        if child.poll() is None:
            if (tmp_path / "pid").exists():
                with suppress(ProcessLookupError):
                    os.killpg(int((tmp_path / "pid").read_text()), signal.SIGKILL)
            child.kill()
            child.communicate(timeout=3)


def test_shell_ack_stall_consumes_one_original_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partial ACK cannot renew its socket timeout or consume TERM/KILL reserve."""
    source = _shell_function(
        "supervisor_shutdown_intent", '\nif [[ "$MORPION_CLUSTER_HEADLESS"'
    )
    code = source.split(" -c '\n", 1)[1].rsplit("\n'", 1)[0]
    clock = [100.0]
    timeouts = []

    class Control:
        """Only transport is controlled; execute the exact production helper."""

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_args: Any) -> None:
            pass

        def settimeout(self, seconds: float) -> None:
            timeouts.append(seconds)

        def sendall(self, _payload: bytes) -> None:
            clock[0] += 2

        def recv(self, _size: int) -> bytes:
            clock[0] += 3
            return b"o"

    import socket

    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(socket, "socket", lambda **_kwargs: Control())
    for key, value in {
        "MORPION_CLUSTER_STOP_GRACE_SECONDS": "30",
        "MORPION_CLUSTER_MAX_SECONDS": "35940",
        "MORPION_RESOURCE_MONITOR_SESSION": "fixture",
        "MORPION_RESOURCE_MONITOR_PID": str(os.getpid()),
        "MORPION_RESOURCE_MONITOR_START_TICKS": "fixture",
        "MORPION_SUPERVISOR_SHUTDOWN_FD": "1",
        "MORPION_CLUSTER_ABSOLUTE_DEADLINE": "160",
    }.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(TimeoutError, match="Original shutdown acknowledgement"):
        exec(compile(code, "actual-supervisor-helper", "exec"), {})
    assert timeouts == [5, 3]
    assert clock[0] == 105  # Still 55s for TERM/KILL/reap/receipt; no renewed ACK.
