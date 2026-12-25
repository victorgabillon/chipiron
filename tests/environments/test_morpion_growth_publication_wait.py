"""Tiny durable graphs, real flock contention and the existing publication fence."""

import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from threading import Event
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import generation_publication_io as locks
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    GrowthPatchReceiptSession,
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.config import (
    load_bootstrap_config,
    save_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.persistent_worker import _interrupt
from chipiron.environments.morpion.bootstrap.run_state import (
    load_bootstrap_run_state,
    save_bootstrap_run_state,
)
from tests.environments.morpion_atomic_reevaluation_helpers import (
    publish_proposal,
    setup_atomic,
)
from tests.environments.morpion_durable_closed_helpers import (
    ClosedPublicationRunner,
    run_closed_publication,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )

pytestmark = pytest.mark.fast


@contextmanager
def collision(
    paths: MorpionBootstrapPaths,
    monkeypatch: pytest.MonkeyPatch,
    *,
    release_on_wait: bool = True,
    change: Callable[[], None] | None = None,
    interrupt: int | None = None,
) -> Iterator[list[object]]:
    """Hold the real publication lease AFTER preparation, with bounded barriers."""
    held, release = Event(), Event()
    prepared: list[object] = []
    pins: list[tuple[str, int]] = []
    original = GrowthPatchReceiptSession.prepare_growth
    sleep = time.sleep
    with ThreadPoolExecutor(max_workers=1) as executor:

        def publisher() -> None:
            with locks.growth_receipt_ownership(paths):
                held.set()
                assert release.wait(5), "Test publisher was not released"
                if change is not None:
                    change()

        def prepare(session: Any, update: Any) -> None:
            original(session, update)
            prepared.append(update)
            assert len(prepared) == 1, "Growth preparation was repeated"
            publication = session.publication
            assert publication is not None
            pins.extend([
                (publication.identifier, publication.version),
                (
                    locks.publication_records(update.source.metadata)[-1]["id"],
                    publication.version,
                ),
            ])
            futures.append(executor.submit(publisher))
            assert held.wait(5), "Test publisher did not acquire ownership"

        def waiting(seconds: float) -> None:
            # Growth still exclusively owns its tree and the prepared result.
            with (
                pytest.raises(locks.GrowthOwnershipBlockingIOError),
                locks.growth_tree_ownership(paths),
            ):
                pytest.fail("Waiting Growth released exclusive tree ownership")
            for identifier, version in pins:
                with (
                    pytest.raises(BlockingIOError),
                    locks.capsule_lease(
                        paths.work_dir,
                        identifier,
                        exclusive=True,
                        nonblocking=True,
                        version=version,
                    ),
                ):
                    pytest.fail("Waiting Growth lost its source or result pin")
            if interrupt is not None:
                os.kill(os.getpid(), interrupt)
            if release_on_wait:
                release.set()
                futures[0].result(timeout=5)
            sleep(seconds)

        futures = []
        with monkeypatch.context() as patch:
            patch.setattr(GrowthPatchReceiptSession, "prepare_growth", prepare)
            patch.setattr(locks.time, "sleep", waiting)
            previous = signal.signal(interrupt, _interrupt) if interrupt else None
            try:
                yield prepared
            finally:
                if interrupt is not None:
                    signal.signal(interrupt, previous)
                release.set()
                for future in futures:
                    future.result(timeout=5)


@pytest.mark.parametrize("wait_seconds", ["0", "1"])
def test_prepared_work_survives_transient_contention_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wait_seconds: str
) -> None:
    """The zero-wait control discards; bounded waiting accepts the same work once."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", wait_seconds)
    args, paths, source = setup_atomic(tmp_path)
    proposal = publish_proposal(paths)
    runner = ClosedPublicationRunner()
    runner.grow_delta = 1
    with collision(paths, monkeypatch) as prepared:
        result = run_closed_publication(args, runner)
    assert len(prepared) == 1 and runner.apply_calls == 1
    assert load_bootstrap_run_state(paths.run_state_path) == result
    if wait_seconds == "0":
        assert result == source
        assert paths.pipeline_reevaluation_patch_path.exists()
    else:
        assert result.generation == source.generation + 1
        assert result.tree_size_at_last_save == source.tree_size_at_last_save + 1
        assert set(receipt_ledger(result)) == {proposal.patch_id}
        assert not paths.pipeline_reevaluation_patch_path.exists()
        cold = ClosedPublicationRunner()
        assert run_closed_publication(args, cold, max_cycles=0) == result
        assert cold.apply_calls == 0


@pytest.mark.parametrize("changed_field", ["config", "evaluator", "termination"])
def test_wait_does_not_accept_changed_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed_field: str
) -> None:
    """Recheck scientific prerequisites after the competing owner releases."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "1")
    args, paths, source = setup_atomic(tmp_path)
    publish_proposal(paths)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    changed = replace(
        config,
        runtime=replace(
            config.runtime, save_after_seconds=config.runtime.save_after_seconds + 1
        ),
    )
    latest = source
    if changed_field == "evaluator":
        latest = replace(source, active_evaluator_name="changed-incumbent")
    elif changed_field == "termination":
        latest = replace(
            source, metadata={**source.metadata, "experiment_termination": {}}
        )

    def change() -> None:
        if changed_field == "config":
            save_bootstrap_config(changed, paths.bootstrap_config_path)
        else:
            # Fault injection at the authority boundary: even before deeper
            # authentication, changed evaluator/termination inputs must be refused.
            save_bootstrap_run_state(latest, paths.run_state_path, durable=True)

    with collision(paths, monkeypatch, change=change):
        assert run_closed_publication(args, ClosedPublicationRunner()) == latest
    assert load_bootstrap_run_state(paths.run_state_path) == latest
    assert paths.pipeline_reevaluation_patch_path.exists()
    assert receipt_ledger(source) == {}


def test_publication_wait_exhaustion_preserves_unaccepted_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait has one finite allowance; it neither steals nor retries a commit."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "0.05")
    args, paths, source = setup_atomic(tmp_path)
    publish_proposal(paths)
    with collision(paths, monkeypatch, release_on_wait=False) as prepared:
        assert run_closed_publication(args, ClosedPublicationRunner()) == source
    assert len(prepared) == 1
    assert paths.pipeline_reevaluation_patch_path.exists()
    assert load_bootstrap_run_state(paths.run_state_path) == source
    with locks.growth_tree_ownership(paths), locks.growth_receipt_ownership(paths):
        assert receipt_ledger(source) == {}


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
def test_native_shutdown_or_deadline_interrupts_prepared_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, number: int
) -> None:
    """Native supervision interrupts the wait without accepting or renewing work."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "60")
    args, paths, source = setup_atomic(tmp_path)
    publish_proposal(paths)
    with (
        collision(paths, monkeypatch, interrupt=number),
        pytest.raises(SystemExit) as stopped,
    ):
        run_closed_publication(args, ClosedPublicationRunner())
    assert stopped.value.code == 128 + number
    assert load_bootstrap_run_state(paths.run_state_path) == source
    assert paths.pipeline_reevaluation_patch_path.exists()
    with locks.growth_tree_ownership(paths), locks.growth_receipt_ownership(paths):
        assert receipt_ledger(source) == {}


def test_initial_admission_remains_nonblocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 60-second publication setting must never delay initial Growth admission."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "60")
    args, paths, source = setup_atomic(tmp_path)

    def unexpected_sleep(_seconds: float) -> None:
        pytest.fail("Initial Growth admission waited")

    monkeypatch.setattr(locks.time, "sleep", unexpected_sleep)
    with (
        locks.growth_receipt_ownership(paths),
        pytest.raises(locks.GrowthOwnershipBlockingIOError),
    ):
        run_closed_publication(args, ClosedPublicationRunner())
    assert load_bootstrap_run_state(paths.run_state_path) == source


def test_uncertain_commit_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after durable acceptance propagates; cold recovery sees one receipt."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "1")
    args, paths, source = setup_atomic(tmp_path)
    proposal = publish_proposal(paths)
    commit = GrowthPatchReceiptSession.commit_growth
    accepted = []

    def uncertain(session: Any, update: Any) -> Any:
        accepted.append(commit(session, update))
        message = "uncertain commit outcome"
        raise OSError(message)

    with monkeypatch.context() as patch:
        patch.setattr(GrowthPatchReceiptSession, "commit_growth", uncertain)
        with (
            collision(paths, patch),
            pytest.raises(OSError, match="uncertain commit outcome"),
        ):
            run_closed_publication(args, ClosedPublicationRunner())
    assert len(accepted) == 1
    result = load_bootstrap_run_state(paths.run_state_path)
    assert result == accepted[0] and result.generation == source.generation + 1
    assert set(receipt_ledger(result)) == {proposal.patch_id}
    assert (
        run_closed_publication(args, ClosedPublicationRunner(), max_cycles=0) == result
    )


def test_original_publication_deadline_is_not_renewed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing D/T deadlines remain binding even when the kernel lock is free."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "60")
    _, paths, source = setup_atomic(tmp_path)
    original_deadline = time.monotonic() - 0.01
    with (
        pytest.raises(locks.GrowthOwnershipBlockingIOError, match="deadline exhausted"),
        locks.growth_receipt_ownership(paths, wait=True, wait_until=original_deadline),
    ):
        pytest.fail("Expired original allowance was renewed")
    assert load_bootstrap_run_state(paths.run_state_path) == source
