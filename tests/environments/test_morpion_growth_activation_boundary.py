"""A durable activation completes one real persistent job; ordinary Growth resumes."""

import json
import multiprocessing
import os
import signal
import time
from contextlib import closing, contextmanager, suppress
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import prepared_dataset_intent as intent
from chipiron.environments.morpion.bootstrap import promotion
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import (
    Comparison,
    ControlRecord,
    Reservation,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    GenerationPublicationError,
    committed_evaluator,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.persistent_worker_state import (
    WorkerJobState,
    monitored_identity,
    read_job_status,
)
from chipiron.environments.morpion.bootstrap.pipeline import stages
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    load_reevaluation_patch,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments import test_morpion_continual_publication as continual_fixture
from tests.environments.growth_activation_boundary_workload import worker
from tests.environments.morpion_fenced_dataset_helpers import run_dataset
from tests.environments.test_morpion_activation_publication_overlap import (
    finished,
    workers,
)
from tests.environments.test_morpion_continual_publication import grow
from tests.environments.test_morpion_continuous_races import activation_fixture
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_learning_schedule import monitored as monitored
from tests.environments.test_morpion_model_activation_edges import propose

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def accepted(state: Any) -> dict[int, Any]:
    """Keep exact durable Dataset, Ready and candidate Training references."""
    return {
        r["generation"]: {
            k: r[k]
            for k in ("accepted_dataset", "continuous_ready", "accepted_training")
            if k in r
        }
        for r in publication_records(state.metadata)
        if "accepted_dataset" in r
    }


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


@pytest.mark.fast
@pytest.mark.usefixtures("monitored")
@pytest.mark.parametrize(
    ("stage", "worker"),
    [
        ("growth", "growth"),
        ("dataset", "dataset_worker"),
        ("training", "training_worker"),
        ("reevaluation", "reevaluation"),
    ],
)
def test_fixture_dispatch_uses_native_worker_name(
    tmp_path: Path, stage: str, worker: str
) -> None:
    """Register each fixture role with the real status writer and dispatch clock."""
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )

    paths = MorpionBootstrapPaths.from_work_dir(tmp_path / "work")
    owner = monitored_identity()
    with preparation_job(paths, stage) as job:
        assert job.path == paths.pipeline_dir / "worker_processes" / f"{worker}.json"
        running = json.loads(job.path.read_text())
        assert running == job.record
        assert running["worker"] == worker and running["identity"] == owner
        assert running["phase"] == "running" and running["job_id"] == 1
        assert 0 < time.monotonic() - running["job_started_monotonic_s"] < 300
    stopped = json.loads(job.path.read_text())
    assert stopped["phase"] == "stopped" and stopped["exit_code"] == 0
    assert stopped["job_started_monotonic_s"] == running["job_started_monotonic_s"]


def prepare_promotion(args: Any, paths: Any) -> None:
    """Use finite real training and comparison, never force a winning model."""
    for _ in range(2):
        generation = grow(args).generation
        with preparation_job(paths, "dataset"):
            run_dataset(args, generation=generation)
        with preparation_job(paths, "training"):
            assert (
                stages.run_pipeline_training_stage(
                    args, generation=generation
                ).training_status
                == "done"
            )
        # The native Training poll dispatches comparison as a separate job.
        # Its deadline must not read the preceding completed Training status.
        with preparation_job(paths, "training"):
            promotion.service(paths, args, ttl_seconds=60, owner=None)
        reserved = promotion.reservation(
            paths, load_bootstrap_run_state(paths.run_state_path)
        )
        assert reserved is not None and isinstance(reserved.payload, Reservation)
        compared = publication.read_record(
            paths, reserved.payload.comparison, reserved.context
        )
        assert isinstance(compared, ControlRecord) and isinstance(
            compared.payload, Comparison
        )
        if compared.payload.decision == "promote":
            return
        promotion.activate_at_boundary(paths)
    pytest.fail("The existing finite fixture did not justify a real promotion")


@pytest.mark.usefixtures("monitored")
@pytest.mark.parametrize("stage", ["dataset", "training"])
def test_preparation_dispatch_clock_excludes_pytest_age(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """An aged process needs a real dispatch; the 300-second budget is unchanged."""
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )

    paths = MorpionBootstrapPaths.from_work_dir(tmp_path / "work")
    owner = monitored_identity()
    birth = int(owner["start_ticks"]) / os.sysconf("SC_CLK_TCK")
    monkeypatch.setattr(
        intent,
        "time",
        SimpleNamespace(
            monotonic=time.monotonic,
            time=time.time,
            CLOCK_BOOTTIME=time.CLOCK_BOOTTIME,
            clock_gettime=lambda _clock: birth + 301,
        ),
    )
    claim = SimpleNamespace(
        stage=stage,
        expires_at_utc=datetime.fromtimestamp(time.time() + 600, UTC).isoformat(),
    )
    with pytest.raises(
        GenerationPublicationError, match="Original Dataset job allowance exhausted"
    ):
        intent.original_deadline(paths, 300, claim, owner)
    with preparation_job(paths, stage) as job:
        end, _ = intent.original_deadline(paths, 300, claim, owner)
        assert job.identity == owner and job.record["phase"] == "running"
        assert end == job.record["job_started_monotonic_s"] + 300
        assert 0 < end - time.monotonic() <= 300
        (tmp_path / "preparation-clock-receipt.json").write_text(
            json.dumps({
                "stage": stage,
                "fallback_process_age_s": 301,
                "fallback_refused": True,
                "dispatch": job.record,
                "deadline_monotonic_s": end,
            })
        )


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("activate", [False, True])
def test_persistent_growth_stops_at_activation_then_grows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, activate: bool
) -> None:
    """Real cleanup/idle, exact cold reload, nonzero published Growth, one drain."""

    def policy(**kwargs: Any) -> MorpionContinualLearningPolicy:
        return MorpionContinualLearningPolicy(worker_max_seconds=300, **kwargs)

    # Set the real budget before genesis, rather than editing admitted config.
    with monkeypatch.context() as configure:
        configure.setattr(continual_fixture, "MorpionContinualLearningPolicy", policy)
        args, paths = activation_fixture(
            tmp_path / "work", monkeypatch, supervisor_limit_seconds=600
        )
    assert args.continual_learning.worker_max_seconds == 300
    pending = None
    if activate:
        prepare_promotion(args, paths)
        assert propose(args).patch_written
        pending = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
    before = load_bootstrap_run_state(paths.run_state_path)
    refs = accepted(before)
    if activate:
        assert refs and all("accepted_training" in r for r in refs.values())
    context = multiprocessing.get_context("spawn")
    entered, release = context.Event(), context.Event()
    child = context.Process(
        target=worker, args=(args, tmp_path, entered, release, 2 if activate else 1)
    )
    child.start()
    try:
        assert entered.wait(120), (
            "First real job did not reach idle; see persistent-growth.log"
        )
        assert child.is_alive()
        observed = read_job_status(paths.work_dir, child.pid, 999)
        assert observed.age == 0 and observed.record is not None
        assert (
            observed.record["phase"] == "idle"
            and observed.record["completed_jobs"] == 1
        )
        assert observed.record["cleanup"]["evidence_status"] == "completed"
        assert (
            observed.record["heartbeat_monotonic_s"]
            - observed.record["job_started_monotonic_s"]
            < args.continual_learning.worker_max_seconds
        )
        first = load_bootstrap_run_state(tmp_path / "job-1-state.json")
        assert load_bootstrap_run_state(paths.run_state_path) == first
        assert accepted(first) == refs
        first_head = publication_records(first.metadata)[-1]
        first_model = committed_evaluator(paths.work_dir, first)[0]
        operations = [
            json.loads(line)
            for line in (tmp_path / "operations.jsonl").read_text().splitlines()
        ]
        if activate:
            assert "activation_request_sha256" in first_head
            assert first_model != committed_evaluator(paths.work_dir, before)[0]
            assert first.tree_size_at_last_save == before.tree_size_at_last_save
            assert not any(o["operation"] == "grow" for o in operations)
            assert len(receipt_ledger(first)) == len(receipt_ledger(before)) + 1
            assert pending is not None
            assert (
                receipt_ledger(first)[pending.patch_id].committed_generation
                == before.generation + 1
            )
            assert (
                first.metadata["atomic_reevaluation"]["accepted_cursor"]
                == pending.metadata["atomic_reevaluation"]["next_cursor"]
            )
        else:
            assert "activation_request_sha256" not in first_head
            assert first.generation == before.generation + 1
            assert first.tree_size_at_last_save > before.tree_size_at_last_save
            assert any(
                o["operation"] == "grow" and o["after_nodes"] > o["before_nodes"]
                for o in operations
            )
        # A separate process restores the first committed checkpoint while the
        # real persistent worker is idle, after its real cleanup released locks.
        with workers(args, tmp_path) as (start, _, _):
            finished(start("cold"))
        cold = json.loads((tmp_path / "c72-cold-runtime.json").read_text())
        assert cold["evaluator"] == first_model
        assert cold["restored_nodes"] == first.tree_size_at_last_save
        (tmp_path / "first-cold-receipt.json").write_text(json.dumps(cold))
        release.set()
        finished(child)
        final = load_bootstrap_run_state(paths.run_state_path)
        if activate:
            assert final.generation == first.generation + 1
            assert final.tree_size_at_last_save > first.tree_size_at_last_save
            assert committed_evaluator(paths.work_dir, final)[0] == first_model
            assert receipt_ledger(final) == receipt_ledger(first)
            assert (
                final.metadata["atomic_reevaluation"]["accepted_cursor"]
                == first.metadata["atomic_reevaluation"]["accepted_cursor"]
            )
            assert accepted(final) == refs
            assert (
                sum(
                    "activation_request_sha256" in r
                    for r in publication_records(final.metadata)
                )
                == 1
            )
            second = json.loads((tmp_path / "job-2-boundary-receipt.json").read_text())
            first_receipt = json.loads(
                (tmp_path / "job-1-boundary-receipt.json").read_text()
            )
            assert (
                second["status"]["dispatch_state_sha256"]
                == first_receipt["authority_sha256"]
            )
            operations = [
                json.loads(line)
                for line in (tmp_path / "operations.jsonl").read_text().splitlines()
            ]
            restores = [
                o
                for o in operations
                if o["job_id"] == 2 and o["operation"] == "restore"
            ]
            assert len(restores) == 1
            assert restores[0]["checkpoint"] == str(
                paths.work_dir / first.latest_runtime_checkpoint_path
            )
            assert restores[0]["nodes"] == first.tree_size_at_last_save
            assert any(
                o["job_id"] == 2
                and o["operation"] == "grow"
                and o["after_nodes"] > o["before_nodes"]
                for o in operations
            )
        with workers(args, tmp_path) as (start, _, _):
            finished(start("cold"))
        assert load_bootstrap_run_state(tmp_path / "c72-cold-state.json") == final
        cold = json.loads((tmp_path / "c72-cold-runtime.json").read_text())
        assert (
            cold["evaluator"] == first_model
            and cold["restored_nodes"] == final.tree_size_at_last_save
        )
    finally:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGKILL)
        child.join(timeout=10)
        assert not child.is_alive()
        child.close()
