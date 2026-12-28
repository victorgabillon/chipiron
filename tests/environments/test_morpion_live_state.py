"""A live checkpoint barrier drains existing work without granting more credit."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from chipiron.environments.morpion.bootstrap import live_state as live
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
    save_bootstrap_run_state,
)


def _context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    deadline: float = 1000.0,
) -> tuple[
    MorpionBootstrapPaths,
    dict[str, dict[str, Any]],
    dict[str, Any],
    list[float],
]:
    """Supply preauthenticated identities to the lock-owned root primitives."""
    clock = [100.0]
    monkeypatch.setattr(live, "require_live_participants", lambda _: None)
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    initial = replace(
        initialize_bootstrap_run_state(),
        generation=1,
        cycle_index=0,
        tree_size_at_last_save=1,
        metadata={live.KEY: {"mode": "live"}},
    )
    save_bootstrap_run_state(initial, paths.run_state_path)
    workers = {
        role: {
            "pid": 200 + index,
            "start_ticks": str(1000 + index),
            "monitor_pid": 100,
            "monitor_start_ticks": "500",
        }
        for index, role in enumerate(sorted(live.ROLES))
    }
    value = live.create_owned(
        paths,
        initial,
        workers,
        deadline=deadline,
        last_cut_started=clock[0],
        max_loss_seconds=300.0,
        reserve_seconds=40.0,
    )
    return paths, workers, value, clock


def test_actual_participant_identity_and_death_are_checked() -> None:
    """Kernel identity, not an idle status file, fences each registered role."""
    children = []
    workers = {}
    parent = Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()
    try:
        for role in sorted(live.ROLES):
            child = subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", "import sys; sys.stdin.read()"],
                stdin=subprocess.PIPE,
            )
            children.append(child)
            fields = (
                Path(f"/proc/{child.pid}/stat").read_text().rsplit(") ", 1)[1].split()
            )
            workers[role] = {
                "pid": child.pid,
                "start_ticks": fields[19],
                "session": int(fields[3]),
                "monitor_pid": os.getpid(),
                "monitor_start_ticks": parent[19],
                "boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "pid_namespace": os.readlink("/proc/self/ns/pid"),
            }
        live.require_live_participants(workers)
        changed = {key: dict(value) for key, value in workers.items()}
        changed["growth"]["start_ticks"] = "0"
        with pytest.raises(ValueError, match="died or changed"):
            live.require_live_participants(changed)
        children[0].communicate(timeout=5)
        with pytest.raises((FileNotFoundError, ValueError)):
            live.require_live_participants(workers)
    finally:
        for child in children:
            child.communicate(timeout=5)


def test_barrier_closes_new_admissions_but_drains_exact_existing_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Barrier closes new admissions but drains exact existing jobs."""
    paths, workers, value, _clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    durable = paths.run_state_path.read_bytes()
    for role in ("growth", "training_worker"):
        live.admit_owned(paths, incarnation, role, workers[role], role)
    barrier = live.request_barrier_owned(paths, incarnation, reason="periodic")
    with pytest.raises(ValueError, match="admission is closed"):
        live.admit_owned(
            paths, incarnation, "dataset_worker", workers["dataset_worker"], "new"
        )

    before = live.root_path(paths).read_bytes()
    with pytest.raises(ValueError, match="acceptance lost"):
        live.accept_owned(
            paths,
            incarnation,
            "training_worker",
            workers["training_worker"],
            "training_worker",
            barrier["revision"] - 1,
            live.scientific_state(barrier),
        )
    assert live.root_path(paths).read_bytes() == before

    trained = live.scientific_state(barrier)
    trained = replace(trained, metadata={**trained.metadata, "accepted_training": "T1"})
    accepted = live.accept_owned(
        paths,
        incarnation,
        "training_worker",
        workers["training_worker"],
        "training_worker",
        barrier["revision"],
        trained,
    )
    advanced = replace(
        live.scientific_state(accepted),
        generation=2,
        cycle_index=1,
        tree_size_at_last_save=2,
    )
    accepted = live.accept_owned(
        paths,
        incarnation,
        "growth",
        workers["growth"],
        "growth",
        accepted["revision"],
        advanced,
    )
    assert accepted["phase"] == "DRAINING"
    assert live.scientific_state(accepted) == advanced
    assert advanced.metadata["accepted_training"] == "T1"
    with pytest.raises(ValueError, match="acceptance lost"):
        live.accept_owned(
            paths,
            incarnation,
            "growth",
            workers["growth"],
            "growth",
            accepted["revision"],
            advanced,
        )
    assert paths.run_state_path.read_bytes() == durable


@pytest.mark.parametrize(
    "damage", ["descriptor", "history", "other_role", "foreign_consumption"]
)
def test_consumer_annotations_cannot_rewrite_accepted_science(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Domain acceptance still cannot replace the original source or another owner."""
    paths, workers, value, _clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    value = live.admit_owned(paths, incarnation, "growth", workers["growth"], "G")
    previous = live.scientific_state(value)
    record = {"source": {"generation": 2}, "descriptor": {"identity": "original"}}
    proposed = replace(
        previous,
        generation=2,
        metadata={
            **previous.metadata,
            live.KEY: {**previous.metadata[live.KEY], "sources": [record]},
        },
    )
    value = live.accept_owned(
        paths,
        incarnation,
        "growth",
        workers["growth"],
        "G",
        value["revision"],
        proposed,
    )
    previous = live.scientific_state(value)
    record = {**record, "continuous_admissions": [{"identity": "admitted"}]}
    admitted = replace(
        previous,
        metadata={
            **previous.metadata,
            live.KEY: {**previous.metadata[live.KEY], "sources": [record]},
        },
    )
    value = live.admit_owned(
        paths,
        incarnation,
        "dataset_worker",
        workers["dataset_worker"],
        "D",
        proposed=admitted,
        expected_revision=value["revision"],
    )
    changed = {
        "descriptor": {**record, "descriptor": {"identity": "replaced"}},
        "history": {**record, "continuous_admissions": []},
        "other_role": {**record, "accepted_training": {"identity": "foreign"}},
        "foreign_consumption": {
            **record,
            "continuous_consumed": [{"identity": "not-a-Training-reader"}],
        },
    }[damage]
    proposed = replace(
        admitted,
        metadata={
            **admitted.metadata,
            live.KEY: {**admitted.metadata[live.KEY], "sources": [changed]},
        },
    )
    before = live.root_path(paths).read_bytes()
    with pytest.raises(ValueError, match="Scientific acceptance replaced"):
        live.accept_owned(
            paths,
            incarnation,
            "dataset_worker",
            workers["dataset_worker"],
            "D",
            value["revision"],
            proposed,
        )
    assert live.root_path(paths).read_bytes() == before


@pytest.mark.parametrize("invalid", ["active", "identity", "incarnation", "barrier"])
def test_park_requires_completed_job_and_current_worker_and_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    """Park requires completed job and current worker and barrier."""
    paths, workers, value, _clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    if invalid == "active":
        live.admit_owned(paths, incarnation, "growth", workers["growth"], "G1")
    value = live.request_barrier_owned(paths, incarnation, reason="periodic")
    before = live.root_path(paths).read_bytes()
    identity = workers["growth"]
    if invalid == "identity":
        identity = {**identity, "start_ticks": "reused-pid"}
    with pytest.raises(ValueError):
        live.park_owned(
            paths,
            "old-incarnation" if invalid == "incarnation" else incarnation,
            "growth",
            identity,
            "old-barrier" if invalid == "barrier" else value["barrier"]["id"],
        )
    assert live.root_path(paths).read_bytes() == before


def test_all_four_participants_must_park_and_cannot_redispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All four participants must park and cannot redispatch."""
    paths, workers, value, _clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    value = live.request_barrier_owned(paths, incarnation, reason="pause")
    barrier = value["barrier"]["id"]
    for index, role in enumerate(sorted(live.ROLES)):
        value = live.park_owned(paths, incarnation, role, workers[role], barrier)
        assert value["phase"] == ("FROZEN" if index == 3 else "DRAINING")
        with pytest.raises(ValueError, match="admission is closed"):
            live.admit_owned(paths, incarnation, role, workers[role], "late-job")
    assert all(worker["parked"] == barrier for worker in value["workers"].values())
    before = live.root_path(paths).read_bytes()
    with pytest.raises(ValueError, match="Cannot park"):
        live.park_owned(paths, incarnation, "growth", workers["growth"], barrier)
    assert live.root_path(paths).read_bytes() == before


def test_observed_worker_loss_fences_every_role_before_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absent participant cannot be replaced by an old idle heartbeat."""
    paths, workers, value, _clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    live.admit_owned(paths, incarnation, "growth", workers["growth"], "G1")
    durable = paths.run_state_path.read_bytes()

    def missing(_workers: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr(live, "require_live_participants", missing)
    with pytest.raises(FileNotFoundError):
        live.read_owned(paths, incarnation)
    for role in live.ROLES:
        with pytest.raises(ValueError, match="failed"):
            live.admit_owned(paths, incarnation, role, workers[role], "retry")
    assert paths.run_state_path.read_bytes() == durable


def test_failure_fences_every_role_without_touching_the_recovery_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure fences every role without touching the recovery root."""
    paths, workers, value, _clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    durable = paths.run_state_path.read_bytes()
    for role in sorted(live.ROLES):
        live.admit_owned(paths, incarnation, role, workers[role], role)
    value = live.request_barrier_owned(paths, incarnation, reason="periodic")
    proposed = live.scientific_state(value)
    live.fail_owned(paths, incarnation, "training participant disappeared")
    failed = live.root_path(paths).read_bytes()
    for role in sorted(live.ROLES):
        with pytest.raises(ValueError, match="failed"):
            live.accept_owned(
                paths,
                incarnation,
                role,
                workers[role],
                role,
                value["revision"],
                proposed,
            )
        with pytest.raises(ValueError, match="failed"):
            live.finish_job_owned(paths, incarnation, role, workers[role], role)
        with pytest.raises(ValueError, match="failed"):
            live.admit_owned(paths, incarnation, role, workers[role], "retry")
        with pytest.raises(ValueError, match="failed"):
            live.park_owned(
                paths, incarnation, role, workers[role], value["barrier"]["id"]
            )
    with pytest.raises(ValueError, match="replacement incarnation"):
        live.fail_owned(paths, "replacement-incarnation", "late failure")
    assert live.root_path(paths).read_bytes() == failed
    assert paths.run_state_path.read_bytes() == durable


@pytest.mark.parametrize(
    "deadline,trigger,end", [(300.0, 260.0, 300.0), (1000.0, 360.0, 400.0)]
)
def test_cut_target_reserves_drain_and_save_inside_original_credit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deadline: float,
    trigger: float,
    end: float,
) -> None:
    """Cut target reserves drain and save inside original credit."""
    paths, _workers, value, clock = _context(tmp_path, monkeypatch, deadline=deadline)
    assert not live.checkpoint_due(value, now=trigger - 0.001)
    assert live.checkpoint_due(value, now=trigger)
    clock[0] = trigger
    value = live.request_barrier_owned(
        paths, value["incarnation"], reason="periodic", deadline=deadline + 1000.0
    )
    assert value["barrier"]["deadline"] == end
    assert value["deadline"] == deadline
    assert end - trigger == value["reserve_seconds"]


def test_earlier_barrier_deadline_cannot_extend_inflight_acceptance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Earlier barrier deadline cannot extend inflight acceptance."""
    paths, workers, value, clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    live.admit_owned(paths, incarnation, "growth", workers["growth"], "G1")
    value = live.request_barrier_owned(paths, incarnation, reason="periodic")
    clock[0] = value["barrier"]["deadline"]
    assert clock[0] < value["deadline"]
    before = live.root_path(paths).read_bytes()
    with pytest.raises(ValueError):
        live.accept_owned(
            paths,
            incarnation,
            "growth",
            workers["growth"],
            "G1",
            value["revision"],
            live.scientific_state(value),
        )
    with pytest.raises(ValueError):
        live.finish_job_owned(paths, incarnation, "growth", workers["growth"], "G1")
    assert live.root_path(paths).read_bytes() == before


@pytest.mark.parametrize("role", sorted(live.ROLES))
@pytest.mark.parametrize("operation", ["admit", "accept", "finish"])
@pytest.mark.parametrize("deadline,cutoff", [(300.0, 300.0), (1000.0, 400.0)])
def test_no_barrier_cannot_extend_the_recoverable_progress_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    operation: str,
    deadline: float,
    cutoff: float,
) -> None:
    """All busy roles expire at the intrinsic cutoff without a cooperative barrier."""
    paths, workers, value, clock = _context(tmp_path, monkeypatch, deadline=deadline)
    incarnation = value["incarnation"]
    if operation != "admit":
        value = live.admit_owned(paths, incarnation, role, workers[role], "job")
    assert value["barrier"] is None and live.acceptance_deadline(value) == cutoff
    clock[0] = cutoff
    before = live.root_path(paths).read_bytes()
    durable = paths.run_state_path.read_bytes()
    with pytest.raises(ValueError):
        if operation == "admit":
            live.admit_owned(paths, incarnation, role, workers[role], "job")
        elif operation == "accept":
            live.accept_owned(
                paths,
                incarnation,
                role,
                workers[role],
                "job",
                value["revision"],
                live.scientific_state(value),
            )
        else:
            live.finish_job_owned(paths, incarnation, role, workers[role], "job")
    assert live.root_path(paths).read_bytes() == before
    assert paths.run_state_path.read_bytes() == durable


@pytest.mark.parametrize("role", sorted(live.ROLES))
def test_inflight_progress_still_accepts_before_intrinsic_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    """Drain time is usable under the same cutoff; it never becomes a new grant."""
    paths, workers, value, clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    value = live.admit_owned(paths, incarnation, role, workers[role], "job")
    clock[0] = live.acceptance_deadline(value) - 0.001
    accepted = live.accept_owned(
        paths,
        incarnation,
        role,
        workers[role],
        "job",
        value["revision"],
        live.scientific_state(value),
    )
    assert accepted["workers"][role]["job"] is None
    assert live.acceptance_deadline(accepted) == 400.0


def test_expired_drain_cannot_park_its_last_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missed drain deadline cannot authorize checkpoint construction."""
    paths, workers, value, clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    barrier = live.request_barrier_owned(paths, incarnation, reason="periodic")
    roles = sorted(live.ROLES)
    for role in roles[:-1]:
        live.park_owned(
            paths, incarnation, role, workers[role], barrier["barrier"]["id"]
        )
    clock[0] = barrier["barrier"]["deadline"]
    before = live.root_path(paths).read_bytes()
    with pytest.raises(ValueError, match="Cannot park"):
        live.park_owned(
            paths, incarnation, roles[-1], workers[roles[-1]], barrier["barrier"]["id"]
        )
    assert live.root_path(paths).read_bytes() == before
