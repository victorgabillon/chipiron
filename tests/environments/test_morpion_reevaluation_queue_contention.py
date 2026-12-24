"""Queued planning yields only before ownership; retries retain scientific state."""

import fcntl
import json
import os
from contextlib import ExitStack, contextmanager
from importlib import import_module
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import persistent_worker as persistent
from chipiron.environments.morpion.bootstrap import persistent_worker_state as status
from chipiron.environments.morpion.bootstrap import reevaluation_queue as queue
from chipiron.environments.morpion.bootstrap import reevaluation_worker as worker
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    GrowthOwnershipBlockingIOError,
    growth_receipt_ownership,
)
from chipiron.environments.morpion.bootstrap.model_activation import (
    activate_model,
    prepare_model_activation_request,
)
from chipiron.environments.morpion.bootstrap.reevaluation_reader_source import (
    active_reader_session,
    persistent_reevaluation_reader,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.test_morpion_growth_admission_contention import (
    held_by_another_process,
)
from tests.environments.test_morpion_payload_retirement import grow
from tests.environments.test_morpion_persistent_workers import _identity, _launcher
from tests.environments.test_morpion_reevaluation_queue import enable, queued, setup
from tests.environments.test_morpion_rolling_reevaluation import inventory, propose

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def test_busy_planning_preserves_queue_and_reader_then_commits_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real flock contention cannot kill a producer or skip/duplicate an EMA row."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths)
    before = paths.run_state_path.read_bytes()
    source = inventory(paths, 1)
    lock = paths.pipeline_dir / ".growth_patch_consumer.lock"
    inode = lock.stat().st_ino
    # Keep baseline reproduction short; corrected planning does not wait at all.
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "0.01")

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("Contended planning must not inspect the queue or infer rows")

    with persistent_reevaluation_reader() as session:
        assert propose(args).patch_written and session.produced
        view = session.view
        assert view is not None
        spool = {p: p.read_bytes() for p in queue.directory(paths).glob("*.json")}
        with held_by_another_process(lock), monkeypatch.context() as busy:
            busy.setattr(queue, "plan", forbidden)
            busy.setattr(
                worker.MorpionActiveModelNodeReevaluationEvaluator,
                "evaluate_node_window",
                forbidden,
            )
            result = propose(args)
            assert result.reason == "ownership_contended"
            assert not result.patch_written and result.num_rows == 0
            assert not session.produced and session.view is view
            assert paths.run_state_path.read_bytes() == before
            assert spool == {
                p: p.read_bytes() for p in queue.directory(paths).glob("*.json")
            }
            assert not paths.pipeline_reevaluation_patch_path.exists()
            assert not paths.pipeline_reevaluation_cursor_path.exists()
            # The denied job must release producer ownership even while Growth
            # remains busy, so activation is not fenced by an abandoned producer.
            with (paths.pipeline_dir / ".reevaluation_producer.lock").open("rb") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert propose(args).patch_written and session.view is view
        chunks = queued(paths).chunks
        assert [row.node_id for chunk in chunks for row in chunk.patch.rows] == list(
            source[:2]
        )
        assert paths.run_state_path.read_bytes() == before
        cursor = chunks[-1].patch.metadata["atomic_reevaluation"]["next_cursor"]
    assert lock.stat().st_ino == inode
    previous_receipts = receipt_ledger(load_bootstrap_run_state(paths.run_state_path))
    committed = grow(paths)
    receipts = receipt_ledger(committed)
    new_receipts = set(receipts) - set(previous_receipts)
    assert len(new_receipts) == 1
    assert receipts[new_receipts.pop()].rows_requested == 2
    assert committed.metadata["atomic_reevaluation"]["accepted_cursor"] == cursor
    assert not queued(paths).chunks
    assert set(receipt_ledger(grow(paths))) == set(receipts)


def test_persistent_queue_defers_then_reads_new_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dispatcher survives admission contention and refreshes model authority."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths)
    request = prepare_model_activation_request(paths, training_generation=1)
    results = []
    cleanups = []
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "0.01")
    with ExitStack() as holder:
        holder.enter_context(
            held_by_another_process(paths.pipeline_dir / ".growth_patch_consumer.lock")
        )

        @contextmanager
        def execution(configured: Any) -> Iterator[Any]:
            yield configured

        def job(_configured: Any, *, _job_id: int | None = None) -> int:
            assert _job_id == len(results) + 1
            result = propose(args)
            session = active_reader_session()
            assert session is not None and session.produced == result.patch_written
            results.append(result)
            return 0

        def cleanup() -> None:
            cleanups.append(len(results))
            if len(results) == 1:
                assert results[0].reason == "ownership_contended"
                holder.close()
                activate_model(paths, request)

        monkeypatch.setattr(
            persistent,
            "monitored_identity",
            lambda: {**_identity(), "session": os.getpid()},
        )
        monkeypatch.setattr(status, "monitored_identity", _identity)
        monkeypatch.setattr(persistent, "launcher_execution", execution)
        monkeypatch.setattr(persistent, "_cleanup", cleanup)
        launcher = import_module("chipiron.environments.morpion.bootstrap.launcher")
        monkeypatch.setattr(launcher, "_run_launcher_cli", job)
        assert (
            persistent.run_persistent_worker(
                _launcher(
                    paths.work_dir,
                    pipeline_stage="reevaluation",
                    worker_poll_seconds=0.01,
                )
            )
            == 0
        )
    assert [result.reason for result in results] == ["ownership_contended", None]
    assert cleanups == [1, 2]
    assert (
        queued(paths).chunks[0].patch.metadata["atomic_reevaluation"]["model"]
        == request["candidate"]
    )
    process = json.loads(
        (paths.pipeline_dir / "worker_processes/reevaluation.json").read_text()
    )
    assert process["exit_code"] == 0 and process["completed_jobs"] == 2
    assert active_reader_session() is None


@pytest.mark.parametrize("boundary", ["planning", "publication", "release"])
@pytest.mark.parametrize(
    "error_type", [GrowthOwnershipBlockingIOError, BlockingIOError, ValueError]
)
def test_owned_queue_errors_remain_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
    error_type: type[Exception],
) -> None:
    """Never interpret failure in planning, publication or cleanup as a busy lock."""
    args, paths, _ = setup(tmp_path / "work", monkeypatch)
    enable(paths)
    before = paths.run_state_path.read_bytes()

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        message = "injected owned queue failure"
        raise error_type(message)

    @contextmanager
    def failed_release(*args: Any, **kwargs: Any) -> Iterator[None]:
        with growth_receipt_ownership(*args, **kwargs):
            yield
        fail()

    if boundary == "release":
        monkeypatch.setattr(worker, "growth_receipt_ownership", failed_release)
    else:
        monkeypatch.setattr(
            queue, "plan" if boundary == "planning" else "publish", fail
        )
    with pytest.raises(error_type, match="injected owned queue failure"):
        propose(args)
    assert paths.run_state_path.read_bytes() == before
    assert not list(queue.directory(paths).glob("*.json"))
    assert not paths.pipeline_reevaluation_cursor_path.exists()
    with growth_receipt_ownership(paths):
        assert not paths.pipeline_reevaluation_patch_path.exists()
    with (paths.pipeline_dir / ".reevaluation_producer.lock").open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
