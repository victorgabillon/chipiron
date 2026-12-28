"""No-work before admission; original allowance and identity after preparation."""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import dataset_publication as dataset
from chipiron.environments.morpion.bootstrap import prepared_dataset as prepared
from chipiron.environments.morpion.bootstrap import prepared_dataset_storage as storage
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    PUBLICATION_KEY,
    GrowthOwnershipBlockingIOError,
    capsule_lease,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.pipeline import stages
from chipiron.environments.morpion.bootstrap.pipeline_orchestrator import (
    run_next_pipeline_dataset_stage_once,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_fenced_dataset_helpers import run_dataset
from tests.environments.test_morpion_continual_publication import grow
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_continuous_runtime import fixture
from tests.environments.test_morpion_dataset_admission_contention import _wait
from tests.environments.test_morpion_learning_schedule import monitored as monitored
from tests.environments.test_morpion_prepared_dataset import one

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@contextmanager
def processes(paths: Any, root: Path) -> Iterator[Any]:
    """Retain logs and reap whole process groups even on a failed assertion."""
    children: list[subprocess.Popen[Any]] = []
    logs = []

    def start(mode: str) -> subprocess.Popen[Any]:
        log = (root / f"{mode}.log").open("w")
        logs.append(log)
        child = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "tests.environments.dataset_contention_workload",
                str(paths.work_dir),
                str(root),
                mode,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        children.append(child)
        return child

    try:
        yield start
    finally:
        (root / "release").touch()
        (root / "resume").touch()
        for child in children:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
        for log in logs:
            log.close()


def unpinned(paths: Any, state: Any) -> None:
    """Prove the source lease was released with an exclusive nonblocking pin."""
    record = publication_records(state.metadata)[-1]
    with capsule_lease(
        paths.work_dir, record["id"], version=3, exclusive=True, nonblocking=True
    ):
        pass


def poll(args: Any) -> Any:
    """Use the production source selection and scientific Dataset path."""
    return run_next_pipeline_dataset_stage_once(
        args, use_streaming_sharded_reader=True, allow_scientific_v2=True
    )


@pytest.mark.usefixtures("continuous")
def test_selected_source_contention_repolls_current_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real second-acquisition race leaves no claim; the live poll selects G3."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "15")
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    initial = grow(args)
    signals = tmp_path / "signals"
    signals.mkdir()
    with processes(paths, signals) as start:
        worker = start("admission")
        _wait(signals / "waiting", worker)
        before = paths.run_state_path.read_bytes()
        holder = start("holder")
        _wait(signals / "owned", holder)
        _wait(signals / "contended.json", worker, timeout=5)
        assert worker.poll() is None
        assert json.loads((signals / "admission-elapsed.json").read_text()) < 2
        assert json.loads((signals / "contended.json").read_text()) == {
            "stage": "dataset",
            "generation": None,
            "ran_stage": False,
            "reason": "ownership_contended",
        }
        assert paths.run_state_path.read_bytes() == before
        assert not paths.pipeline_dataset_claim_path_for_generation(
            initial.generation
        ).exists()
        assert not list((paths.work_dir / "dataset_publications_v1/staging").glob("*"))
        unpinned(paths, initial)
        (signals / "release").touch()
        assert holder.wait(timeout=10) == 0
        current = grow(args)
        assert current.generation == initial.generation + 1
        (signals / "resume").touch()
        assert worker.wait(timeout=60) == 0, "See admission.log"
    state = load_bootstrap_run_state(paths.run_state_path)
    accepted = [
        r for r in publication_records(state.metadata) if "accepted_dataset" in r
    ]
    assert len(accepted) == 1 and accepted[0]["generation"] == current.generation
    frame = publication.load_frame(paths, state)
    assert frame.state.ready is not None and frame.state.dataset_job is None
    assert len((signals / "extractions.jsonl").read_text().splitlines()) == 1
    assert len((signals / "extraction-starts.jsonl").read_text().splitlines()) == 1
    assert len((signals / "ready-commits.jsonl").read_text().splitlines()) == 1
    unpinned(paths, state)
    (tmp_path / "admission-repoll-receipt.json").write_text(
        json.dumps(
            {
                "selected_before": initial.generation,
                "accepted_after": current.generation,
                "worker_exit": worker.returncode,
                "contention": json.loads((signals / "contended.json").read_text()),
                "accepted": accepted[0]["accepted_dataset"],
            },
            indent=2,
        )
    )


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("boundary", ["preparation_start", "preparation_ready"])
def test_preparation_waits_original_budget_without_reextraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Real flock lasts beyond the configured legacy wait; one Ready is accepted."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "0.1")
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    generation = grow(args).generation
    signals = tmp_path / "signals"
    signals.mkdir()
    with processes(paths, signals) as start:
        worker = start(boundary)
        _wait(signals / "waiting", worker)
        key, original = one(paths)
        before = paths.run_state_path.read_bytes()
        ready_path = storage.directory(paths, key) / "ready.json"
        ready_bytes = ready_path.read_bytes() if ready_path.exists() else None
        assert (ready_bytes is not None) == (boundary == "preparation_ready")
        holder = start("holder")
        _wait(signals / "owned", holder)
        _wait(signals / "acquiring", worker)
        time.sleep(0.3)  # Test-only shortened legacy wait, original budget unchanged.
        assert worker.poll() is None and holder.poll() is None
        assert paths.run_state_path.read_bytes() == before
        (signals / "release").touch()
        assert holder.wait(timeout=10) == 0
        assert worker.wait(timeout=60) == 0, "See preparation log"
    final_key, final = one(paths)
    assert final_key == key and final["phase"] == "COMPLETE"
    for field in ("accepted", "source", "recipe", "deadline", "utc_deadline"):
        assert final[field] == original[field]
    storage.ready_descriptor(paths, final)
    if ready_bytes is not None:
        assert ready_path.read_bytes() == ready_bytes
    assert len((signals / "extractions.jsonl").read_text().splitlines()) == 1
    assert len((signals / "extraction-starts.jsonl").read_text().splitlines()) == 1
    assert len((signals / "ready-commits.jsonl").read_text().splitlines()) == 1
    state = load_bootstrap_run_state(paths.run_state_path)
    frame = publication.load_frame(paths, state)
    assert frame.state.ready is not None and frame.state.dataset_job is None
    assert not paths.pipeline_dataset_claim_path_for_generation(generation).exists()
    before_retry = paths.run_state_path.read_bytes()
    prepared.prepare_accepted(paths, args, generation)
    assert paths.run_state_path.read_bytes() == before_retry
    unpinned(paths, state)
    wait = json.loads((signals / "wait.json").read_text())
    assert wait["wait_s"] > 0.1 and wait["deadline"] == original["deadline"]
    (tmp_path / "ready-wait-receipt.json").write_text(
        json.dumps(
            {
                "boundary": boundary,
                "wait": wait,
                "original": original,
                "final": final,
                "worker_exit": worker.returncode,
                "ready": frame.state.ready.to_metadata(),
            },
            indent=2,
        )
    )


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("mode", ["expiry", "shutdown"])
def test_ready_wait_expiry_and_shutdown_leave_no_false_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A real elapsed deadline or SIGTERM unwinds the native persistent worker."""
    monkeypatch.setenv("MORPION_WORKER_OWNERSHIP_WAIT_SECONDS", "0.1")
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    generation = grow(args).generation
    signals = tmp_path / "signals"
    signals.mkdir()
    with processes(paths, signals) as start:
        worker = start(mode)
        _wait(signals / "waiting", worker)
        key, original = one(paths)
        holder = start("holder")
        _wait(signals / "owned", holder)
        _wait(signals / "acquiring", worker)
        if mode == "shutdown":
            os.killpg(worker.pid, signal.SIGTERM)
        code = worker.wait(timeout=35)
        assert code == (143 if mode == "shutdown" else 1), "See retained worker log"
        if mode == "expiry":
            assert time.monotonic() >= original["deadline"]
            assert (
                "Original publication ownership deadline exhausted"
                in (signals / "expiry.log").read_text()
            )
        (signals / "release").touch()
        assert holder.wait(timeout=10) == 0
    state = load_bootstrap_run_state(paths.run_state_path)
    final_key, final = one(paths)
    assert final_key == key and final["phase"] == "PREPARING"
    assert final["deadline"] == original["deadline"]
    frame = publication.load_frame(paths, state)
    assert frame.state.ready is None
    assert (
        publication_records(state.metadata)[-1]["accepted_dataset"]
        == original["accepted"]
    )
    assert state.generation == generation
    assert not (signals / "ready-commits.jsonl").exists()
    unpinned(paths, state)
    with storage.lease(paths, key, deadline=time.monotonic() + 1):
        pass  # The terminated producer released its prepared-input lease too.
    (tmp_path / "ready-stop-receipt.json").write_text(
        json.dumps(
            {
                "mode": mode,
                "exit_code": code,
                "deadline": original["deadline"],
                "checked_at": time.monotonic(),
                "generation": state.generation,
                "ready": None,
                "accepted": original["accepted"],
            },
            indent=2,
        )
    )


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("error_type", [GrowthOwnershipBlockingIOError, ValueError])
def test_error_inside_initial_transaction_remains_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """The exact ownership exception raised after acquisition is not no-work."""
    args, _paths = fixture(tmp_path / "work")
    grow(args)
    original = dataset._record
    admit = stages.admit_dataset
    reached = False

    def failed(*args: Any, **kwargs: Any) -> Any:
        nonlocal reached
        original(*args, **kwargs)
        reached = True
        message = "inside admitted ownership transaction"
        raise error_type(message)

    @contextmanager
    def admitted(*args: Any, **kwargs: Any) -> Iterator[Any]:
        # Discovery also uses _record: arm the injection only once the real
        # stage has finished selection and entered admit_dataset itself.
        with monkeypatch.context() as scoped:
            scoped.setattr(dataset, "_record", failed)
            with admit(*args, **kwargs) as result:
                yield result

    monkeypatch.setattr(stages, "admit_dataset", admitted)
    with pytest.raises(
        error_type, match="inside admitted ownership transaction"
    ) as caught:
        poll(args)
    assert reached and not isinstance(
        caught.value, dataset.DatasetAdmissionContendedError
    )


@pytest.mark.usefixtures("continuous")
@pytest.mark.parametrize("failure", ["claim", "source", "expired", "body"])
def test_ready_rechecks_after_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """An acquired lock cannot authorize stale identity, expiry or a failed commit."""
    args, paths = fixture(tmp_path / "work", supervisor_limit_seconds=180)
    generation = grow(args).generation
    ownership, save = prepared.growth_receipt_ownership, prepared._save
    read_unowned = prepared._read_unowned
    reading = False
    calls = 0
    before_commit = b""
    error = RuntimeError("ready publication body failure")

    def failing_save(*args: Any, **kwargs: Any) -> None:
        if args[3]["phase"] == "COMPLETE":
            raise error
        save(*args, **kwargs)

    def fresh_read(*args: Any, **kwargs: Any) -> Any:
        nonlocal reading
        previous = reading
        reading = True
        try:
            return read_unowned(*args, **kwargs)
        finally:
            reading = previous

    @contextmanager
    def acquired(*args: Any, **kwargs: Any) -> Iterator[None]:
        nonlocal calls, before_commit
        if not reading:
            calls += 1
        with ownership(*args, **kwargs), monkeypatch.context() as clock:
            if (
                not reading
                and (storage.directory(paths, one(paths)[0]) / "ready.json").exists()
            ):
                # Inject only after preparation and actual final-lock acquisition.
                assert (storage.directory(paths, one(paths)[0]) / "ready.json").exists()
                if failure == "claim":
                    path = paths.pipeline_dataset_claim_path_for_generation(generation)
                    value = json.loads(path.read_text())
                    value["claim_id"] = "replacement"
                    path.write_text(json.dumps(value))
                elif failure == "source":
                    value = json.loads(paths.run_state_path.read_text())
                    value["metadata"][PUBLICATION_KEY]["generations"][-1][
                        "accepted_dataset"
                    ]["descriptor_sha256"] = "0" * 64
                    paths.run_state_path.write_text(json.dumps(value))
                elif failure == "expired":
                    record = one(paths)[1]
                    clock.setattr(time, "monotonic", lambda: record["deadline"] + 1)
                    clock.setattr(time, "time", lambda: record["utc_deadline"] + 1)
                before_commit = paths.run_state_path.read_bytes()
            yield

    monkeypatch.setattr(prepared, "growth_receipt_ownership", acquired)
    monkeypatch.setattr(prepared, "_read_unowned", fresh_read)
    if failure == "body":
        monkeypatch.setattr(prepared, "_save", failing_save)
    expected = {
        "claim": "Dataset claim replaced during preparation",
        "source": "Prepared Dataset authority differs",
        "expired": "Preparation allowance exhausted or clock changed",
        "body": "ready publication body failure",
    }
    with pytest.raises(
        RuntimeError if failure == "body" else ValueError, match=expected[failure]
    ) as caught:
        run_dataset(args, generation=generation)
    if failure == "body":
        assert caught.value is error
    assert calls == 2 and before_commit
    assert paths.run_state_path.read_bytes() == before_commit
    assert one(paths)[1]["phase"] == "PREPARING"
    frame = publication.load_frame(
        paths, load_bootstrap_run_state(paths.run_state_path)
    )
    assert frame.state.ready is None
