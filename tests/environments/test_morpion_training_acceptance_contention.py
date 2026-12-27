"""A completed ordinary Training result must survive publication contention."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import training_publication as training
from chipiron.environments.morpion.bootstrap.continuous_training import admitted
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.pipeline.stages import (
    run_pipeline_training_stage,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_fenced_dataset_helpers import run_dataset
from tests.environments.morpion_job_helpers import preparation_job
from tests.environments.test_morpion_comparison_publication_contention import (
    consumed_proofs,
)
from tests.environments.test_morpion_continual_publication import grow
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_continuous_runtime import fixture
from tests.environments.test_morpion_dataset_admission_contention import _wait
from tests.environments.test_morpion_learning_schedule import monitored as monitored

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def result_bytes(directory: Path) -> dict[str, str]:
    """Include model weights, candidate Adam state and the sealed proposal."""
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.usefixtures("continuous")
def test_completed_training_waits_then_accepts_once_in_same_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hold the real lock beyond its generic wait, inside the original job budget."""
    generic_wait = 1
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", str(generic_wait))
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    generation = grow(args).generation
    with preparation_job(paths, "dataset"):
        run_dataset(args, generation=generation)
    signals = tmp_path / "signals"
    signals.mkdir()
    receipt: dict[str, Any] = {
        "generation": generation,
        "generic_wait_seconds": generic_wait,
    }
    with (signals / "worker.log").open("w") as log:
        child = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "tests.environments.training_acceptance_workload",
                str(paths.work_dir),
                str(signals),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            _wait(signals / "acceptance-entered", child)
            snapshot = json.loads((signals / "job.json").read_text())
            receipt["worker"] = snapshot
            assert snapshot["pid"] == child.pid
            assert snapshot["deadline"] - time.monotonic() > 45
            state = load_bootstrap_run_state(paths.run_state_path)
            frame = publication.load_frame(paths, state)
            job = publication.read_record(
                paths, publication.Ref.from_metadata(snapshot["job"]), frame.context
            )
            assert job.payload.stage == "TRAIN" and job.payload.ready is not None
            assert frame.state.reserved_promotion is None
            assert frame.state.last_accepted_round == 0
            assert not any(
                "accepted_training" in r for r in publication_records(state.metadata)
            )
            assert len(consumed_proofs(paths, job)) == 1
            clock = paths.work_dir / job.payload.budget.path
            clock_before = clock.read_bytes()
            result_directory = training._directory(
                paths, snapshot["reference"]["attempt_id"]
            )
            immutable = result_bytes(result_directory)
            assert immutable
            receipt["result_sha256"] = immutable
            before = paths.run_state_path.read_bytes()
            (signals / "authority-before.json").write_bytes(before)
            with growth_receipt_ownership(paths):
                (signals / "attempt").touch()
                _wait(signals / "ownership-contended", child)
                receipt["ownership"] = json.loads(
                    (signals / "ownership.json").read_text()
                )
                contention = json.loads((signals / "contention.json").read_text())
                receipt["contention"] = contention
                assert contention["pid"] == child.pid
                assert receipt["ownership"]["wait"] is True
                assert receipt["ownership"]["wait_until"] == snapshot["deadline"]
                # Observe an actual failed flock before exceeding the generic
                # budget. The authenticated original job deadline still governs.
                release_after = contention["at"] + generic_wait + 0.1
                time.sleep(max(0.0, release_after - time.monotonic()))
                assert time.monotonic() - contention["at"] > generic_wait
                assert child.poll() is None
                receipt["observed_after_generic_wait"] = {
                    "worker_alive": child.poll() is None,
                    "primary_error": json.loads(
                        (signals / "primary-error.json").read_text()
                    )
                    if (signals / "primary-error.json").exists()
                    else None,
                    "remaining_seconds": snapshot["deadline"] - time.monotonic(),
                    "unchanged_authority": paths.run_state_path.read_bytes() == before,
                }
                assert paths.run_state_path.read_bytes() == before
                assert time.monotonic() < snapshot["deadline"]
                assert not (signals / "acceptance-returned.json").exists()
                assert result_bytes(result_directory) == immutable
                receipt["release_started"] = time.monotonic()
            receipt["release_finished"] = time.monotonic()
            receipt["exit_code"] = child.wait(timeout=60)
            (signals / "authority-after.json").write_bytes(
                paths.run_state_path.read_bytes()
            )
            assert not (signals / "primary-error.json").exists(), (
                signals / "primary-error.json"
            ).read_text()
            assert child.returncode == 0, (signals / "worker.log").read_text()
            assert (signals / "idempotent-retry").exists()
            returned = json.loads((signals / "acceptance-returned.json").read_text())
            assert (
                returned["pid"] == child.pid
                and returned["reference"] == snapshot["reference"]
            )
            assert returned["returned"] < snapshot["deadline"]
            assert returned["returned"] >= receipt["release_started"]
            computations = [
                json.loads(line)
                for line in (signals / "computations.jsonl").read_text().splitlines()
            ]
            assert len(computations) == 1 and computations[0]["pid"] == child.pid
            assert computations[0]["finished"] <= snapshot["entered"]
            state = load_bootstrap_run_state(paths.run_state_path)
            accepted = [
                r
                for r in publication_records(state.metadata)
                if "accepted_training" in r
            ]
            assert len(accepted) == 1 and accepted[0]["generation"] == generation
            assert accepted[0]["accepted_training"] == snapshot["reference"]
            frame = publication.load_frame(paths, state)
            assert frame.state.last_accepted_round == 1 and frame.state.cohort is None
            assert len(consumed_proofs(paths, job)) == 1
            assert clock.read_bytes() == clock_before
            assert result_bytes(result_directory) == immutable
            assert not paths.pipeline_training_claim_path_for_generation(
                generation
            ).exists()
            assert "stage=training_worker idle" in (signals / "worker.log").read_text()
            receipt.update(success=True, computations=computations, accepted=accepted)
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
            receipt["final_exit_code"] = child.returncode
            (tmp_path / "acceptance-contention-receipt.json").write_text(
                json.dumps(receipt, indent=2) + "\n"
            )


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("fault", ["job-expiry", "launch-expiry", "claim", "io"])
def test_training_acceptance_revalidates_under_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Clock/claim changes and I/O errors after ownership must refuse the result."""
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    generation = grow(args).generation
    with preparation_job(paths, "dataset"):
        run_dataset(args, generation=generation)
    accept = training.accept_training
    ownership = training.growth_receipt_ownership
    observed = []

    def checked(p: Any, reference: dict[str, Any]) -> Any:
        before = paths.run_state_path.read_bytes()
        deadline = training._acceptance_deadline(p, reference)
        assert deadline is not None
        proposal = training._proposal(p, reference)
        job = admitted(
            p, load_bootstrap_run_state(paths.run_state_path), proposal["admission"]
        )
        budget = publication.read_record(paths, job.payload.budget, job.context)
        job_deadline = publication.read_ref(paths, budget.payload.clock_evidence)[
            "deadline"
        ]
        claim_path = paths.pipeline_training_claim_path_for_generation(generation)
        claim = claim_path.read_bytes()
        claim_end = datetime.fromisoformat(
            json.loads(claim)["expires_at_utc"]
        ).timestamp()

        @contextmanager
        def changed(*a: Any, **kw: Any) -> Iterator[None]:
            assert kw["wait_until"] == deadline
            with ownership(*a, **kw):
                observed.append(fault)
                if fault == "io":
                    message = "Training acceptance I/O after ownership"
                    raise OSError(message)
                if fault == "claim":
                    atomic_json(
                        claim_path, {**json.loads(claim), "claim_id": "replaced"}
                    )
                    try:
                        yield
                    finally:
                        claim_path.write_bytes(claim)
                else:
                    # Exhaust the actual immutable deadline after lock acquisition;
                    # no replacement job or clock is written by this fixture.
                    now = time.monotonic()
                    later = (job_deadline if fault == "job-expiry" else deadline) + 1
                    wall = time.time() + later - now
                    # The reservation must still be valid when the clock expires;
                    # otherwise claim expiry hides the budget check under test.
                    assert wall < claim_end
                    with monkeypatch.context() as clock:
                        clock.setattr(time, "monotonic", lambda: later)
                        clock.setattr(time, "time", lambda: wall)
                        yield

        with monkeypatch.context() as at:
            at.setattr(training, "growth_receipt_ownership", changed)
            try:
                return accept(p, reference)
            finally:
                assert paths.run_state_path.read_bytes() == before

    monkeypatch.setattr(training, "accept_training", checked)
    error = OSError if fault == "io" else ValueError
    message = {
        "io": "Training acceptance I/O after ownership",
        "claim": "Job claim was replaced or removed",
        "job-expiry": "allowance exhausted|deadline exhausted",
        "launch-expiry": "allowance exhausted|deadline exhausted",
    }[fault]
    assert args.continual_learning is not None
    with preparation_job(paths, "training"), pytest.raises(error, match=message):
        run_pipeline_training_stage(
            args,
            generation=generation,
            claim_ttl_seconds=2 * args.continual_learning.job_budget_seconds,
        )
    assert observed == [fault]
    state = load_bootstrap_run_state(paths.run_state_path)
    assert not any(
        "accepted_training" in r for r in publication_records(state.metadata)
    )
    assert publication.load_frame(paths, state).state.last_accepted_round == 0
    with growth_receipt_ownership(paths):
        pass
