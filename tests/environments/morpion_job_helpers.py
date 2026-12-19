"""Native per-dispatch clocks for finite in-process scientific fixtures."""

import json
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap.persistent_worker_state import (
    WorkerJobState,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


@contextmanager
def preparation_job(paths: Any, stage: str) -> Iterator[WorkerJobState]:
    """Give real fixture work its own dispatch clock, not the age of pytest."""
    worker = {"dataset": "dataset_worker", "training": "training_worker"}.get(
        stage, stage
    )
    with closing(WorkerJobState(paths.work_dir, worker)) as job:
        job.update("running", job_id=1)
        exit_code = 1
        try:
            yield job
            exit_code = 0
        finally:
            job.update("stopped", exit_code=exit_code)
            with (paths.work_dir.parent / "preparation-jobs.jsonl").open("a") as log:
                log.write(json.dumps(job.record) + "\n")
