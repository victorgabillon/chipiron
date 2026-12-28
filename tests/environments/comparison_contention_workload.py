"""One stock persistent Training invocation, with explicit publication barriers."""

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from chipiron.environments.morpion.bootstrap import (
    continuous_inputs,
    launcher,
    promotion,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import record_ref
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state


def main() -> int:
    """Keep the real service, reader, evaluations, decision and worker cleanup."""
    root, signals, boundary = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    consume = continuous_inputs.consumed_owned
    ownership = promotion.growth_receipt_ownership
    evaluate = promotion._evaluate
    entries = 0

    def pause(point: str) -> None:
        if boundary != point:
            return
        (signals / "entered").write_text(point)
        deadline = time.monotonic() + 30
        while not (signals / "attempt").exists():
            if time.monotonic() >= deadline:
                message = "Controller did not release comparison barrier"
                raise TimeoutError(message)
            time.sleep(0.01)
        (signals / "attempting").touch()

    def consumed(
        p: Any, job: Any, ready: Any, *, deadline: float, **access: Any
    ) -> None:
        state = load_bootstrap_run_state(p.run_state_path)
        reserved = promotion.reservation(p, state)
        assert reserved is not None
        (signals / "job.json").write_text(
            json.dumps({
                "pid": os.getpid(),
                "job": record_ref(job).to_metadata(),
                "ready": record_ref(ready).to_metadata(),
                "reservation": record_ref(reserved).to_metadata(),
                "deadline": deadline,
            })
        )
        pause("consumption")
        consume(p, job, ready, deadline=deadline, **access)

    @contextmanager
    def owned(*args: Any, **kwargs: Any) -> Any:
        nonlocal entries
        entries += 1
        if entries == 2:
            pause("decision")
        elif entries == 3:
            pause("cleanup")
        with ownership(*args, **kwargs):
            yield

    def evaluated(*args: Any, **kwargs: Any) -> float:
        result = evaluate(*args, **kwargs)
        with (signals / "evaluations.jsonl").open("a") as stream:
            stream.write(
                json.dumps({
                    "pid": os.getpid(),
                    "model": args[3].to_metadata(),
                    "loss": result,
                })
                + "\n"
            )
        return result

    continuous_inputs.consumed_owned = consumed
    promotion.growth_receipt_ownership = owned
    promotion._evaluate = evaluated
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
