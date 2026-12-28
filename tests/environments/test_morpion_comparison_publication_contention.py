"""Reserved comparisons retain their inputs and original allowance across contention."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_inputs,
    continuous_training,
    promotion,
)
from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import prepared_dataset as prepared
from chipiron.environments.morpion.bootstrap.continuous_contract import record_ref
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    GrowthOwnershipBlockingIOError,
    growth_receipt_ownership,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.pipeline.stages import (
    run_pipeline_training_stage,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    load_bootstrap_run_state,
    save_bootstrap_run_state,
)
from tests.environments.morpion_fenced_dataset_helpers import run_dataset
from tests.environments.test_morpion_continual_publication import grow
from tests.environments.test_morpion_continuous_lease import holder
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_continuous_runtime import fixture
from tests.environments.test_morpion_dataset_admission_contention import _wait
from tests.environments.test_morpion_learning_schedule import monitored as monitored

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def pending(root: Path) -> tuple[Any, Any, int]:
    """Use actual extraction, both supported model recipes and accepted Training."""
    args, paths = fixture(root, supervisor_limit_seconds=180)
    generation = grow(args).generation
    run_dataset(args, generation=generation)
    assert (
        run_pipeline_training_stage(args, generation=generation).training_status
        == "done"
    )
    return args, paths, generation


@contextmanager
def worker(paths: Any, signals: Path, boundary: str) -> Iterator[Any]:
    """Retain logs and kill only this fixture's process group on assertion failure."""
    signals.mkdir()
    with (signals / "worker.log").open("w") as log:
        child = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "tests.environments.comparison_contention_workload",
                str(paths.work_dir),
                str(signals),
                boundary,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield child
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)


def consumed_proofs(paths: Any, job: Any) -> list[Any]:
    """Count authenticated durable consumption proofs for this exact job only."""
    state = load_bootstrap_run_state(paths.run_state_path)
    return [
        publication.read_ref(paths, publication.Ref.from_metadata(ref))
        for generation in publication_records(state.metadata)
        for ref in generation.get("continuous_consumed", [])
        if publication.read_ref(paths, publication.Ref.from_metadata(ref))["job_id"]
        == job.payload.id
    ]


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("boundary", ["consumption", "decision", "cleanup"])
def test_reserved_comparison_waits_in_same_persistent_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """A real publication holder outlasts the generic wait, not the admitted job."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "0.05")
    args, paths, generation = pending(tmp_path / "work")
    signals = tmp_path / "signals"
    with worker(paths, signals, boundary) as child:
        _wait(signals / "entered", child)
        snapshot = json.loads((signals / "job.json").read_text())
        state = load_bootstrap_run_state(paths.run_state_path)
        reserved = promotion.reservation(paths, state)
        assert reserved is not None
        job = publication.read_record(
            paths, publication.Ref.from_metadata(snapshot["job"]), reserved.context
        )
        clock_bytes = (paths.work_dir / job.payload.budget.path).read_bytes()
        with growth_receipt_ownership(paths):
            before = paths.run_state_path.read_bytes()
            (signals / "attempt").touch()
            _wait(signals / "attempting", child)
            time.sleep(0.3)  # Deliberately exceeds the configured generic 0.05 s wait.
            assert child.poll() is None, (signals / "worker.log").read_text()
            assert paths.run_state_path.read_bytes() == before
            if boundary == "consumption":
                ready = publication.read_record(paths, job.payload.ready, job.context)
                # Collector must not wait for a reader while holding publication.
                assert not prepared.retire(
                    paths, ready.payload.accepted_dataset.descriptor_sha256
                )
                assert consumed_proofs(paths, job) == []
            assert time.monotonic() < snapshot["deadline"]
        assert child.wait(timeout=60) == 0, (signals / "worker.log").read_text()
        assert snapshot["pid"] == child.pid
    state = load_bootstrap_run_state(paths.run_state_path)
    current = promotion.reservation(paths, state)
    assert current is not None and current.payload.phase == "VERIFIED"
    assert current.payload.comparison_job == record_ref(job)
    assert current.payload.incumbent == reserved.payload.incumbent
    assert current.payload.population == reserved.payload.population
    assert current.payload.opportunity == reserved.payload.opportunity
    assert (paths.work_dir / job.payload.budget.path).read_bytes() == clock_bytes
    proofs = consumed_proofs(paths, job)
    assert len(proofs) == 1 and proofs[0]["ready"] == snapshot["ready"]
    decision = publication.read_record(
        paths, current.payload.comparison, current.context
    )
    evaluations = [
        json.loads(line)
        for line in (signals / "evaluations.jsonl").read_text().splitlines()
    ]
    assert len(evaluations) == 2 and {e["pid"] for e in evaluations} == {child.pid}
    assert evaluations[0]["model"] == decision.payload.candidate.to_metadata()
    assert evaluations[1]["model"] == decision.payload.incumbent.to_metadata()
    assert evaluations[0]["loss"] == decision.payload.candidate_loss
    assert evaluations[1]["loss"] == decision.payload.incumbent_loss
    assert not paths.pipeline_training_claim_path_for_generation(generation).exists()
    assert "stage=training_worker idle" in (signals / "worker.log").read_text()
    # Already verified comparisons cannot evaluate again or append another decision.
    before = paths.run_state_path.read_bytes()
    assert promotion.service(paths, args, ttl_seconds=60, owner=None) is None
    assert paths.run_state_path.read_bytes() == before
    (tmp_path / "comparison-receipt.json").write_text(
        json.dumps(
            {
                "boundary": boundary,
                "worker": snapshot,
                "exit_code": child.returncode,
                "evaluations": evaluations,
                "decision": current.payload.comparison.to_metadata(),
                "consumption_proofs": proofs,
            },
            indent=2,
        )
    )


@pytest.mark.usefixtures("continuous")
def test_interrupted_comparison_recovers_same_inputs_and_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIGINT unwinds leases; a new proven owner resumes the reservation, not selection."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "0.05")
    _, paths, _generation = pending(tmp_path / "work")
    first = tmp_path / "first"
    with worker(paths, first, "consumption") as child:
        _wait(first / "entered", child)
        snapshot = json.loads((first / "job.json").read_text())
        with growth_receipt_ownership(paths):
            before = paths.run_state_path.read_bytes()
            (first / "attempt").touch()
            _wait(first / "attempting", child)
            os.killpg(child.pid, signal.SIGINT)
            assert child.wait(timeout=10) == 130
            assert paths.run_state_path.read_bytes() == before
        assert not (first / "evaluations.jsonl").exists()
    second = tmp_path / "second"
    with worker(paths, second, "none") as resumed:
        assert resumed.wait(timeout=60) == 0, (second / "worker.log").read_text()
    after = json.loads((second / "job.json").read_text())
    assert after["pid"] != snapshot["pid"]
    assert after["deadline"] == snapshot["deadline"]
    assert after["ready"] == snapshot["ready"]
    state = load_bootstrap_run_state(paths.run_state_path)
    reserved = promotion.reservation(paths, state)
    assert reserved is not None and reserved.payload.phase == "VERIFIED"
    job = publication.read_record(
        paths, reserved.payload.comparison_job, reserved.context
    )
    assert len(consumed_proofs(paths, job)) == 1
    assert len((second / "evaluations.jsonl").read_text().splitlines()) == 2


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("boundary", ["consumption", "decision"])
def test_comparison_original_expiry_is_not_renewed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Real clock expiry refuses consumption and keeps the primary timeout identifiable."""
    args, paths, _generation = pending(tmp_path / "work")
    reader_job = continuous_training.reader_job
    consume = continuous_inputs.consumed_owned
    ownership = promotion.growth_receipt_ownership
    observed = []
    entries = 0

    def short_job(*args: Any, **kwargs: Any) -> Any:
        job = reader_job(*args, **kwargs)
        budget = publication.read_record(paths, job.payload.budget, job.context)
        clock = publication.read_ref(paths, budget.payload.clock_evidence)
        clock = publication.put_proof(
            paths,
            {
                **clock,
                "deadline": time.monotonic() + 3,
                "utc_deadline": time.time() + 3,
            },
        )
        budget = publication.put_record(
            paths,
            replace(budget, payload=replace(budget.payload, clock_evidence=clock)),
        )
        return replace(job, payload=replace(job.payload, budget=budget))

    def expired(
        p: Any, job: Any, ready: Any, *, deadline: float, **access: Any
    ) -> None:
        if boundary != "consumption":
            consume(p, job, ready, deadline=deadline, **access)
            return
        before = paths.run_state_path.read_bytes()
        with holder(
            paths.pipeline_dir / ".growth_patch_consumer.lock",
            paths.pipeline_dir / ".growth_tree_owner.lock",
            until_exit=True,
        ):
            with pytest.raises(GrowthOwnershipBlockingIOError) as error:
                consume(p, job, ready, deadline=deadline, **access)
            assert time.monotonic() >= deadline
            assert paths.run_state_path.read_bytes() == before
            assert consumed_proofs(paths, job) == []
            observed.append(error.value)
            raise error.value

    @contextmanager
    def expired_decision(*args: Any, **kwargs: Any) -> Iterator[None]:
        nonlocal entries
        entries += 1
        if boundary != "decision" or entries != 2:
            with ownership(*args, **kwargs):
                yield
            return
        before = paths.run_state_path.read_bytes()
        with holder(
            paths.pipeline_dir / ".growth_patch_consumer.lock",
            paths.pipeline_dir / ".growth_tree_owner.lock",
            until_exit=True,
        ):
            with (
                pytest.raises(GrowthOwnershipBlockingIOError) as error,
                ownership(*args, **kwargs),
            ):
                pytest.fail("Expired comparison cannot commit")
            assert time.monotonic() >= kwargs["wait_until"]
            assert paths.run_state_path.read_bytes() == before
            observed.append(error.value)
            raise error.value

    monkeypatch.setattr(continuous_training, "reader_job", short_job)
    monkeypatch.setattr(continuous_inputs, "consumed_owned", expired)
    monkeypatch.setattr(promotion, "growth_receipt_ownership", expired_decision)
    with pytest.raises(GrowthOwnershipBlockingIOError) as error:
        promotion.service(paths, args, ttl_seconds=60, owner=None)
    assert observed == [error.value]


@pytest.mark.usefixtures("continuous")
def test_training_reader_uses_same_admitted_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shared ordinary Training reader also survives publication contention."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "0.05")
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    generation = grow(args).generation
    run_dataset(args, generation=generation)
    consume = continuous_inputs.consumed_owned
    jobs = []

    def contended(
        p: Any, job: Any, ready: Any, *, deadline: float, **access: Any
    ) -> None:
        assert job.payload.stage == "TRAIN"
        clock = (paths.work_dir / job.payload.budget.path).read_bytes()
        with holder(
            paths.pipeline_dir / ".growth_patch_consumer.lock",
            paths.pipeline_dir / ".growth_tree_owner.lock",
            seconds=0.3,
        ):
            started = time.monotonic()
            consume(p, job, ready, deadline=deadline, **access)
            assert time.monotonic() - started >= 0.3
        assert (paths.work_dir / job.payload.budget.path).read_bytes() == clock
        assert len(consumed_proofs(paths, job)) == 1
        jobs.append(job)

    monkeypatch.setattr(continuous_inputs, "consumed_owned", contended)
    assert (
        run_pipeline_training_stage(args, generation=generation).training_status
        == "done"
    )
    assert len(jobs) == 1
    state = load_bootstrap_run_state(paths.run_state_path)
    assert publication.load_frame(paths, state).state.last_accepted_round == 1


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("boundary", ["consumption", "decision"])
def test_replaced_reservation_cannot_consume_or_decide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Reload durable reservation after waiting; never use the earlier reader snapshot."""
    args, paths, _generation = pending(tmp_path / "work")
    consume = continuous_inputs.consumed_owned
    ownership = promotion.growth_receipt_ownership
    entries = 0
    replaced_bytes = []

    def invalidate() -> None:
        with growth_receipt_ownership(paths):
            state = load_bootstrap_run_state(paths.run_state_path)
            frame = publication.load_frame(paths, state)
            invalid = replace(frame.state, reserved_promotion=None)
            save_bootstrap_run_state(
                replace(
                    state,
                    metadata={**state.metadata, publication.KEY: invalid.to_metadata()},
                ),
                paths.run_state_path,
                durable=True,
            )
        replaced_bytes.append(paths.run_state_path.read_bytes())

    def invalid_consume(*args: Any, **kwargs: Any) -> None:
        if boundary == "consumption":
            invalidate()
        consume(*args, **kwargs)

    @contextmanager
    def invalid_decision(*args: Any, **kwargs: Any) -> Iterator[None]:
        nonlocal entries
        entries += 1
        if boundary == "decision" and entries == 2:
            invalidate()
        with ownership(*args, **kwargs):
            yield

    monkeypatch.setattr(continuous_inputs, "consumed_owned", invalid_consume)
    monkeypatch.setattr(promotion, "growth_receipt_ownership", invalid_decision)
    with pytest.raises(ValueError, match="Reader is not the reserved comparison"):
        promotion.service(paths, args, ttl_seconds=60, owner=None)
    assert replaced_bytes == [paths.run_state_path.read_bytes()]


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize(
    "primary", [ValueError("primary comparison failure"), SystemExit(130)]
)
def test_cleanup_failure_preserves_primary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    primary: BaseException,
) -> None:
    """A secondary cleanup failure cannot replace an error or the native stop signal."""
    args, paths, _generation = pending(tmp_path / "work")
    ownership = promotion.growth_receipt_ownership
    entries = 0

    def failed(*args: Any, **kwargs: Any) -> None:
        raise primary

    @contextmanager
    def cleanup_failed(*args: Any, **kwargs: Any) -> Iterator[None]:
        nonlocal entries
        entries += 1
        if entries == 2:
            if isinstance(primary, SystemExit):
                assert kwargs == {"wait": False, "wait_until": None}
            message = "secondary cleanup failure"
            raise OSError(message)
        with ownership(*args, **kwargs):
            yield

    monkeypatch.setattr(continuous_inputs, "consumed_owned", failed)
    monkeypatch.setattr(promotion, "growth_receipt_ownership", cleanup_failed)
    with pytest.raises(type(primary)) as caught:
        promotion.service(paths, args, ttl_seconds=60, owner=None)
    assert caught.value is primary
    assert "Comparison claim cleanup failed; preserving primary failure" in caplog.text
    assert "secondary cleanup failure" in caplog.text
