"""Observe a real persistent Training result at its final acceptance boundary."""

import fcntl
import json
import os
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from chipiron.environments.morpion.bootstrap import (
    continuous_training,
    cycle_training,
    launcher,
)
from chipiron.environments.morpion.bootstrap import training_publication as training
from chipiron.environments.morpion.bootstrap.continuous_contract import record_ref
from chipiron.environments.morpion.bootstrap.prepared_dataset import (
    _continuous_reader_deadline,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state


def main() -> int:
    """Keep the real trainer, sealed result, acceptance and worker cleanup unchanged."""
    root, signals = Path(sys.argv[1]), Path(sys.argv[2])
    train = cycle_training.train_and_select_evaluators_streaming
    accept = training.accept_training
    ownership = training.growth_receipt_ownership

    def save(name: str, data: Any) -> None:
        (signals / name).write_text(json.dumps(data, indent=2) + "\n")

    def trained(*args: Any, **kwargs: Any) -> Any:
        result = train(*args, **kwargs)
        with (signals / "computations.jsonl").open("a") as stream:
            stream.write(
                json.dumps({"pid": os.getpid(), "finished": time.monotonic()}) + "\n"
            )
        return result

    @contextmanager
    def accepting_ownership(*args: Any, **kwargs: Any) -> Any:
        save(
            "ownership.json",
            {
                "pid": os.getpid(),
                "wait": kwargs.get("wait"),
                "wait_until": kwargs.get("wait_until"),
                "started": time.monotonic(),
            },
        )
        (signals / "ownership-attempting").touch()
        flock = fcntl.flock
        lock_path = args[0].pipeline_dir / ".growth_patch_consumer.lock"
        expected = lock_path.stat()

        def observed_flock(fd: Any, operation: int) -> Any:
            try:
                return flock(fd, operation)
            except BlockingIOError:
                if (
                    operation == fcntl.LOCK_EX | fcntl.LOCK_NB
                    and not (signals / "ownership-contended").exists()
                ):
                    actual = os.fstat(fd if isinstance(fd, int) else fd.fileno())
                    if (actual.st_dev, actual.st_ino) == (
                        expected.st_dev,
                        expected.st_ino,
                    ):
                        save(
                            "contention.json",
                            {"pid": os.getpid(), "at": time.monotonic()},
                        )
                        (signals / "ownership-contended").touch()
                raise

        fcntl.flock = observed_flock
        try:
            with ownership(*args, **kwargs):
                yield
        finally:
            fcntl.flock = flock

    def accepted(paths: Any, reference: dict[str, Any]) -> Any:
        proposal = training._proposal(paths, reference)
        state = load_bootstrap_run_state(paths.run_state_path)
        job = continuous_training.admitted(paths, state, proposal["admission"])
        deadline = _continuous_reader_deadline(paths, job)
        save(
            "job.json",
            {
                "pid": os.getpid(),
                "job": record_ref(job).to_metadata(),
                "ready": job.payload.ready.to_metadata(),
                "reference": reference,
                "proposal": proposal,
                "deadline": deadline,
                "entered": time.monotonic(),
            },
        )
        (signals / "acceptance-entered").touch()
        coordination_deadline = time.monotonic() + 30
        while not (signals / "attempt").exists():
            if time.monotonic() >= coordination_deadline:
                message = "Controller did not release Training acceptance barrier"
                raise TimeoutError(message)
            time.sleep(0.01)
        started = time.monotonic()
        (signals / "acceptance-attempting").touch()
        training.growth_receipt_ownership = accepting_ownership
        try:
            result = accept(paths, reference)
        except BaseException as exc:
            save(
                "primary-error.json",
                {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                    "wait_seconds": time.monotonic() - started,
                    "original_budget_remaining_seconds": deadline - time.monotonic(),
                    "pid": os.getpid(),
                },
            )
            raise
        finally:
            training.growth_receipt_ownership = ownership
        save(
            "acceptance-returned.json",
            {
                "pid": os.getpid(),
                "reference": reference,
                "returned": time.monotonic(),
                "generation": result.generation,
            },
        )
        # A retry of this same immutable result must not train or commit again.
        before = paths.run_state_path.read_bytes()
        assert accept(paths, reference) == result
        assert paths.run_state_path.read_bytes() == before
        (signals / "idempotent-retry").touch()
        return result

    cycle_training.train_and_select_evaluators_streaming = trained
    training.accept_training = accepted
    return launcher.main([
        "--work-dir",
        str(root),
        "--scientific",
        "--pipeline-stage",
        "training_worker",
        "--persistent-worker",
        "--worker-max-jobs",
        "1",
        "--worker-poll-seconds",
        "1",
        "--max-cycles",
        "1",
        "--no-print-startup-summary",
    ])


if __name__ == "__main__":
    raise SystemExit(main())
