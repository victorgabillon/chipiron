"""Observe real persistent Growth jobs without replacing dispatch or cleanup."""

import json
import os
import time
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from chipiron.environments.morpion.bootstrap import launcher
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
)
from chipiron.environments.morpion.bootstrap.persistent_worker_state import (
    WorkerJobState,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
)

if TYPE_CHECKING:
    from pathlib import Path


def worker(args: Any, evidence: Path, entered: Any, release: Any, jobs: int) -> None:
    """Pause only after the actual first job and its allocator cleanup reach idle."""
    os.setsid()
    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    status_path = paths.pipeline_dir / "worker_processes/growth.json"
    original_update = WorkerJobState.update
    original_restore = AnemoneMorpionSearchRunner.load_or_create
    original_grow = AnemoneMorpionSearchRunner.grow

    def observe(operation: str, **details: Any) -> None:
        status = json.loads(status_path.read_text())
        with (evidence / "operations.jsonl").open("a") as output:
            output.write(
                json.dumps({
                    "operation": operation,
                    "job_id": status["job_id"],
                    "at_monotonic_s": time.monotonic(),
                    **details,
                })
                + "\n"
            )

    def restore(instance: Any, checkpoint: Any, *a: Any, **kw: Any) -> Any:
        state = load_bootstrap_run_state(paths.run_state_path)
        result = original_restore(instance, checkpoint, *a, **kw)
        observe(
            "restore",
            checkpoint=str(checkpoint),
            authority_checkpoint=state.latest_runtime_checkpoint_path,
            authority_generation=state.generation,
            nodes=instance.current_tree_size(),
        )
        return result

    def grow(instance: Any, *a: Any, **kw: Any) -> Any:
        before = instance.current_tree_size()
        result = original_grow(instance, *a, **kw)
        observe("grow", before_nodes=before, after_nodes=instance.current_tree_size())
        return result

    def update(instance: Any, phase: str, **details: Any) -> None:
        original_update(instance, phase, **details)
        if phase != "idle" or "completed_jobs" not in details:
            return
        job = details["completed_jobs"]
        (evidence / f"job-{job}-state.json").write_bytes(
            paths.run_state_path.read_bytes()
        )
        (evidence / f"job-{job}-boundary-receipt.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "authority_sha256": file_digest(paths.run_state_path),
                    "status": dict(instance.record),
                },
                indent=2,
            )
        )
        if job == 1:
            entered.set()
            assert release.wait(120), "Controller did not release first completed job"

    with (evidence / "persistent-growth.log").open("w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        with (
            patch.object(WorkerJobState, "update", update),
            patch.object(AnemoneMorpionSearchRunner, "load_or_create", restore),
            patch.object(AnemoneMorpionSearchRunner, "grow", grow),
        ):
            result = launcher.main([
                "--work-dir",
                str(args.work_dir),
                "--scientific",
                "--pipeline-stage",
                "growth",
                "--persistent-worker",
                "--worker-max-jobs",
                str(jobs),
                "--worker-poll-seconds",
                "0.05",
                "--max-cycles",
                "1",
                "--no-print-startup-summary",
            ])
        assert result == 0
