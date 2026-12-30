"""A failed native fixture cannot hide its primary failure or skip other roles."""

import io
import signal
import subprocess
import sys
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from tests.environments.test_morpion_live_runtime import (
    _INPUT_PREPARERS,
    _close_native_roles,
    _reply,
)


def _child(mode: str) -> subprocess.Popen[str]:
    """Use actual pipes and a blocked process, without neural/scientific work."""
    return subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import signal,sys\n"
                "print('LIVE_FIXTURE:{}',flush=True)\n"
                "assert sys.stdin.readline().strip()=='stop'\n"
                "if sys.argv[1]=='blocked': signal.pause()\n"
                "if sys.argv[1]=='failed': raise SystemExit(7)\n"
            ),
            mode,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


@pytest.mark.parametrize("mode", ["blocked", "failed"])
@pytest.mark.parametrize("primary_failure", [False, True])
def test_native_cleanup_preserves_failure_and_reaps_all_roles(
    mode: str, primary_failure: bool
) -> None:
    """One broken role/owner still closes later roles, status, logs and registry."""
    children = {"dataset_worker": _child(mode), "training_worker": _child("clean")}
    primary = AssertionError("original startup or scientific assertion")
    events: list[str] = []

    def broken_owner() -> None:
        events.append("owner")
        message = "owner disposal failed"
        raise RuntimeError(message)

    log = io.StringIO()
    resources = [
        SimpleNamespace(close=broken_owner),
        SimpleNamespace(close=lambda: events.append("status")),
        log,
    ]
    with ExitStack() as fallback:
        for child in children.values():
            fallback.callback(child.wait, timeout=5)
            fallback.callback(
                lambda child=child: child.kill() if child.poll() is None else None
            )
            assert _reply(child) == {}
            _INPUT_PREPARERS[child.pid] = lambda: False
        expected = AssertionError if primary_failure else ExceptionGroup
        with pytest.raises(expected) as caught:
            try:
                if primary_failure:
                    raise primary
            finally:
                _close_native_roles(
                    children,
                    resources,
                    None,
                    sys.exception(),
                    timeout_seconds=0.1,
                )
        if primary_failure:
            assert caught.value is primary
            assert any("owner disposal failed" in note for note in primary.__notes__)
            assert any("dataset_worker" in note for note in primary.__notes__)
        else:
            assert isinstance(caught.value, ExceptionGroup)
            assert any(
                isinstance(error, RuntimeError) for error in caught.value.exceptions
            )
        assert children["dataset_worker"].returncode == (
            -signal.SIGKILL if mode == "blocked" else 7
        )
        assert children["training_worker"].returncode == 0
        assert events == ["owner", "status"]
        assert log.closed
        for child in children.values():
            assert child.pid not in _INPUT_PREPARERS
            assert child.stdin is not None and child.stdin.closed
            assert child.stdout is not None and child.stdout.closed


def test_native_cleanup_preserves_expected_worker_death() -> None:
    """Deliberately killed roles retain the original negative-exit assertion."""
    child = _child("clean")
    try:
        assert _reply(child) == {}
        child.kill()
        child.wait(timeout=5)
        _close_native_roles({"training_worker": child}, [], {"training_worker"}, None)
        assert child.returncode == -signal.SIGKILL
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)
