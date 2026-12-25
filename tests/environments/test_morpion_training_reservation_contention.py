"""Training defers only failed ownership acquisition before reserving Ready."""

import json
import os
import signal
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import continuous_publication
from chipiron.environments.morpion.bootstrap import training_publication as training
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    GrowthOwnershipBlockingIOError,
    growth_receipt_ownership,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.persistent_worker_state import (
    WorkerJobState,
)
from chipiron.environments.morpion.bootstrap.pipeline_orchestrator import (
    run_next_pipeline_training_stage_once,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_fenced_dataset_helpers import (
    run_dataset as run_fenced_dataset,
)
from tests.environments.test_morpion_continual_publication import grow
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_continuous_runtime import fixture
from tests.environments.test_morpion_dataset_admission_contention import _wait
from tests.environments.test_morpion_dataset_contention_boundaries import unpinned
from tests.environments.test_morpion_learning_schedule import monitored as monitored

if TYPE_CHECKING:
    from pathlib import Path


def run_dataset(args: Any, **kwargs: Any) -> Any:
    """Dispatch a real bounded job independently of the pytest process's age."""
    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    worker = WorkerJobState(paths.work_dir, "dataset_worker")
    try:
        worker.update("running", job_id=1, job_started_monotonic_s=time.monotonic())
        return run_fenced_dataset(args, **kwargs)
    finally:
        worker.update("stopped")
        worker.close()


@pytest.mark.usefixtures("continuous")
def test_training_reservation_repolls_latest_ready_in_same_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass dispatch, contend on real Growth ownership, then train G3 once."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "15")
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    generation = grow(args).generation
    run_dataset(args, generation=generation)
    initial = load_bootstrap_run_state(paths.run_state_path)
    old_ready = continuous_publication.load_frame(paths, initial).state.ready
    assert old_ready is not None
    signals = tmp_path / "signals"
    signals.mkdir()
    children: list[subprocess.Popen[Any]] = []
    with (
        (tmp_path / "training.log").open("w") as training_log,
        (tmp_path / "growth.log").open("w") as growth_log,
    ):
        try:
            for stage, log in (
                ("training_worker", training_log),
                ("growth", growth_log),
            ):
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "tests.environments.dataset_admission_workload",
                        str(paths.work_dir),
                        str(signals),
                        stage,
                        "training_admission",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                children.append(child)
                if stage == "training_worker":
                    _wait(signals / "admission-entered", child)
                    assert (
                        json.loads((signals / "dispatch-results.jsonl").read_text())[
                            "result"
                        ]
                        is True
                    )
                    before = paths.run_state_path.read_bytes()
            worker, growth = children
            _wait(signals / "growth-owned", growth)
            # Existing 15 s production allowance remains unchanged; the worker
            # must return to its actual poll well before it could expire.
            _wait(signals / "training-contended", worker, timeout=5)
            _wait(signals / "next-poll-entered", worker, timeout=5)
            assert worker.poll() is None and growth.poll() is None
            elapsed = json.loads((signals / "admission-elapsed.json").read_text())
            assert elapsed < 5
            assert paths.run_state_path.read_bytes() == before
            frame = continuous_publication.load_frame(paths, initial)
            assert frame.state.ready == old_ready and frame.state.cohort is None
            assert frame.state.reserved_promotion is None
            assert not paths.pipeline_training_claim_path_for_generation(
                generation
            ).exists()
            assert not list(
                (paths.work_dir / "training_publications_v1/staging").glob("*")
            )
            assert not (signals / "training-attempts.jsonl").exists()
            unpinned(paths, initial)
            (signals / "release-growth").touch()
            assert growth.wait(timeout=60) == 0
            current = load_bootstrap_run_state(paths.run_state_path)
            assert current.generation == generation + 1
            run_dataset(args, generation=current.generation)
            current = load_bootstrap_run_state(paths.run_state_path)
            ready = continuous_publication.load_frame(paths, current).state.ready
            assert ready is not None and ready != old_ready
            assert worker.poll() is None
            (signals / "resume-training").touch()
            assert worker.wait(timeout=60) == 0, "See retained training.log"
        finally:
            for name in ("release-growth", "resume-training"):
                (signals / name).touch()
            for child in children:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
    results = [
        json.loads(line)
        for line in (signals / "training-results.jsonl").read_text().splitlines()
    ]
    assert results == [
        {
            "stage": "training",
            "generation": None,
            "ran_stage": False,
            "reason": "ownership_contended",
        },
        {
            "stage": "training",
            "generation": current.generation,
            "ran_stage": True,
            "reason": None,
        },
    ]
    selected = [
        json.loads(line)["generation"]
        for line in (signals / "selected-training.jsonl").read_text().splitlines()
    ]
    assert selected == [generation, current.generation]
    attempts = [
        json.loads(line)
        for line in (signals / "training-attempts.jsonl").read_text().splitlines()
    ]
    assert len(attempts) == 1 and attempts[0]["generation"] == current.generation
    state = load_bootstrap_run_state(paths.run_state_path)
    frame = continuous_publication.load_frame(paths, state)
    accepted = [
        r for r in publication_records(state.metadata) if "accepted_training" in r
    ]
    assert len(accepted) == 1 and accepted[0]["generation"] == current.generation
    assert accepted[0]["accepted_training"]["attempt_id"] == attempts[0]["attempt_id"]
    assert frame.state.last_accepted_round == 1 and frame.state.cohort is None
    assert not paths.pipeline_training_claim_path_for_generation(
        current.generation
    ).exists()
    unpinned(paths, state)
    (tmp_path / "training-reservation-receipt.json").write_text(
        json.dumps(
            {
                "worker_pid": worker.pid,
                "growth_pid": growth.pid,
                "contention_seconds": elapsed,
                "selected_generations": selected,
                "old_ready": old_ready.to_metadata(),
                "new_ready": ready.to_metadata(),
                "results": results,
                "accepted": accepted,
                "attempts": attempts,
                "exit_codes": [child.returncode for child in children],
            },
            indent=2,
        )
    )


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize(
    "error_type", [GrowthOwnershipBlockingIOError, OSError, ValueError]
)
def test_training_reservation_transaction_error_remains_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """The worker must not convert an error inside owned admission to no-work."""
    args, paths = fixture(tmp_path / "work")
    generation = grow(args).generation
    run_dataset(args, generation=generation)
    before = paths.run_state_path.read_bytes()
    entered = False

    def fail(_path: Any) -> Any:
        nonlocal entered
        entered = True
        with (
            pytest.raises(GrowthOwnershipBlockingIOError),
            growth_receipt_ownership(paths),
        ):
            pytest.fail("Expected exclusive Training admission ownership")
        message = "inside Training reservation"
        raise error_type(message)

    monkeypatch.setattr(training, "load_bootstrap_run_state", fail)
    with pytest.raises(error_type, match="inside Training reservation"):
        run_next_pipeline_training_stage_once(args)
    assert entered and paths.run_state_path.read_bytes() == before
    assert not paths.pipeline_training_claim_path_for_generation(generation).exists()
    unpinned(paths, load_bootstrap_run_state(paths.run_state_path))
    with growth_receipt_ownership(paths):
        pass


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("error_type", [OSError, ValueError])
def test_training_reservation_unrelated_acquisition_error_remains_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """An I/O/configuration error entering admission is not lock contention."""
    args, paths = fixture(tmp_path / "work")
    generation = grow(args).generation
    run_dataset(args, generation=generation)
    before = paths.run_state_path.read_bytes()

    def fail(_paths: Any) -> Any:
        message = "unrelated Training acquisition error"
        raise error_type(message)

    monkeypatch.setattr(training, "growth_receipt_ownership", fail)
    with pytest.raises(error_type, match="unrelated Training acquisition error"):
        run_next_pipeline_training_stage_once(args)
    assert paths.run_state_path.read_bytes() == before
    assert not paths.pipeline_training_claim_path_for_generation(generation).exists()
    unpinned(paths, load_bootstrap_run_state(paths.run_state_path))
