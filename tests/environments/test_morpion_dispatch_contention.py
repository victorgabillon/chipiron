"""The second pre-admission acquisition defers to the same persistent worker."""

import json
import os
import signal
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_lifecycle,
    continuous_publication,
    pipeline_orchestrator,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    GrowthOwnershipBlockingIOError,
    growth_receipt_ownership,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.pipeline_claims import (
    load_active_pipeline_stage_claim,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_fenced_dataset_helpers import run_dataset
from tests.environments.test_morpion_continual_publication import grow
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_continuous_runtime import fixture
from tests.environments.test_morpion_dataset_admission_contention import _wait
from tests.environments.test_morpion_learning_schedule import monitored as monitored

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("stage", ["dataset", "training"])
def test_second_dispatch_reloads_in_same_persistent_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Real Growth holds the lock only AFTER the worker's first admission check."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "15")
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    old_generation = grow(args).generation
    signals = tmp_path / "signals"
    signals.mkdir()
    children: list[subprocess.Popen[Any]] = []
    with (
        (tmp_path / "worker.log").open("w") as worker_log,
        (tmp_path / "growth.log").open("w") as growth_log,
    ):
        try:
            for name, log in ((stage + "_worker", worker_log), ("growth", growth_log)):
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "tests.environments.dataset_admission_workload",
                        str(paths.work_dir),
                        str(signals),
                        name,
                        "dispatch",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                children.append(child)
                if name != "growth":
                    _wait(signals / "dispatch-entered", child)
                    before = paths.run_state_path.read_bytes()
            worker, growth = children
            _wait(signals / "growth-owned", growth)
            # Five seconds is a fixture bound, shorter than the unchanged 15 s
            # production wait: a regression cannot pass by eventually timing out.
            _wait(signals / (stage + "-contended"), worker, timeout=5)
            _wait(signals / "next-poll-entered", worker, timeout=5)
            assert worker.poll() is None and growth.poll() is None
            assert paths.run_state_path.read_bytes() == before
            result_path = signals / (stage + "-results.jsonl")
            first = json.loads(result_path.read_text())
            assert first == {
                "stage": stage,
                "generation": None,
                "ran_stage": False,
                "reason": "ownership_contended",
            }
            dispatch = json.loads((signals / "dispatch-results.jsonl").read_text())
            assert dispatch["result"] is False and dispatch["elapsed_s"] < 5
            state = load_bootstrap_run_state(paths.run_state_path)
            frame = continuous_publication.load_frame(paths, state)
            assert frame.state.dataset_job is None and frame.state.cohort is None
            assert frame.state.reserved_promotion is None
            for claim_path in (
                paths.pipeline_dataset_claim_path_for_generation(old_generation),
                paths.pipeline_training_claim_path_for_generation(old_generation),
            ):
                assert load_active_pipeline_stage_claim(claim_path) is None
            (signals / "release-growth").touch()
            assert growth.wait(timeout=60) == 0
            generation = load_bootstrap_run_state(paths.run_state_path).generation
            assert generation > old_generation
            if stage == "training":
                run_dataset(args, generation=generation)
            assert worker.poll() is None
            (signals / ("resume-" + stage)).touch()
            assert worker.wait(timeout=60) == 0, "See retained worker.log"
        finally:
            for name in ("release-growth", "resume-training", "resume-dataset"):
                (signals / name).touch()
            for child in children:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
    results = [json.loads(line) for line in result_path.read_text().splitlines()]
    assert len(results) == (3 if stage == "dataset" else 2)
    completed = [row for row in results if row["ran_stage"]]
    assert completed == [
        {"stage": stage, "generation": generation, "ran_stage": True, "reason": None}
    ]
    state = load_bootstrap_run_state(paths.run_state_path)
    frame = continuous_publication.load_frame(paths, state)
    accepted = [
        record
        for record in publication_records(state.metadata)
        if "accepted_" + stage in record
    ]
    assert len(accepted) == 1 and accepted[0]["generation"] == generation
    assert frame.state.dataset_job is None and frame.state.cohort is None
    if stage == "training":
        assert frame.state.last_accepted_round == 1
    else:
        assert frame.state.ready is not None
    for claim_path in (
        paths.pipeline_dataset_claim_path_for_generation(generation),
        paths.pipeline_training_claim_path_for_generation(generation),
    ):
        assert load_active_pipeline_stage_claim(claim_path) is None
    (tmp_path / "dispatch-receipt.json").write_text(
        json.dumps(
            {
                "stage": stage,
                "worker_pid": worker.pid,
                "growth_pid": growth.pid,
                "old_generation": old_generation,
                "accepted_generation": generation,
                "first_dispatch": dispatch,
                "results": results,
                "accepted": accepted,
                "exit_codes": [child.returncode for child in children],
            },
            indent=2,
        )
    )


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("training", [False, True], ids=["dataset", "training"])
def test_dispatch_acquisition_only_is_deferred(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training: bool
) -> None:
    """A second real flock cannot enter; no deadline is needed for discovery."""
    _args, paths = fixture(tmp_path / "work")
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "0")
    before = paths.run_state_path.read_bytes()
    with growth_receipt_ownership(paths):
        assert continuous_lifecycle.prepare_dispatch(paths, training=training) is False
    assert paths.run_state_path.read_bytes() == before
    assert continuous_lifecycle.prepare_dispatch(paths, training=training) is True
    assert paths.run_state_path.read_bytes() == before


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("training", [False, True], ids=["dataset", "training"])
@pytest.mark.parametrize(
    "error_type", [GrowthOwnershipBlockingIOError, OSError, ValueError]
)
def test_dispatch_transaction_error_is_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training: bool,
    error_type: type[Exception],
) -> None:
    """Callers must not catch errors raised after the second lock was acquired."""
    args, paths = fixture(tmp_path / "work")
    before = paths.run_state_path.read_bytes()

    def load(_path: Any) -> Any:
        # A separate open description proves that the helper owns the real lock.
        with (
            pytest.raises(GrowthOwnershipBlockingIOError),
            growth_receipt_ownership(paths),
        ):
            pytest.fail("Expected exclusive dispatch ownership")
        message = "inside dispatch transaction"
        raise error_type(message)

    # Patch only the lifecycle's state read, not earlier promotion/reconciliation.
    monkeypatch.setattr(continuous_lifecycle, "load_bootstrap_run_state", load)
    worker = (
        pipeline_orchestrator.run_next_pipeline_training_stage_once
        if training
        else pipeline_orchestrator.run_next_pipeline_dataset_stage_once
    )
    with pytest.raises(error_type, match="inside dispatch transaction"):
        worker(args)
    assert paths.run_state_path.read_bytes() == before
    with growth_receipt_ownership(paths):
        pass


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("training", [False, True], ids=["dataset", "training"])
@pytest.mark.parametrize("error_type", [OSError, ValueError])
def test_dispatch_unrelated_acquisition_error_is_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training: bool,
    error_type: type[Exception],
) -> None:
    """Only typed lock contention may defer, never an I/O or configuration error."""
    _args, paths = fixture(tmp_path / "work")
    before = paths.run_state_path.read_bytes()

    def fail(_paths: Any) -> Any:
        message = "unrelated acquisition error"
        raise error_type(message)

    monkeypatch.setattr(continuous_lifecycle, "growth_receipt_ownership", fail)
    with pytest.raises(error_type, match="unrelated acquisition error"):
        continuous_lifecycle.prepare_dispatch(paths, training=training)
    assert paths.run_state_path.read_bytes() == before
