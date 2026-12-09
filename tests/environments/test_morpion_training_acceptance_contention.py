"""A completed ordinary Training result must survive publication contention."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import training_publication as training
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    growth_receipt_ownership,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_fenced_dataset_helpers import run_dataset
from tests.environments.test_morpion_comparison_publication_contention import (
    consumed_proofs,
)
from tests.environments.test_morpion_continual_publication import grow
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_continuous_runtime import fixture
from tests.environments.test_morpion_dataset_admission_contention import _wait
from tests.environments.test_morpion_learning_schedule import monitored as monitored

if TYPE_CHECKING:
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
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "15")
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    generation = grow(args).generation
    run_dataset(args, generation=generation)
    signals = tmp_path / "signals"
    signals.mkdir()
    receipt: dict[str, Any] = {"generation": generation, "generic_wait_seconds": 15}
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
                _wait(signals / "ownership-attempting", child)
                receipt["ownership"] = json.loads(
                    (signals / "ownership.json").read_text()
                )
                assert receipt["ownership"]["wait"] is True
                # The worker has completed the actual training. Only acceptance waits.
                time.sleep(16)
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
