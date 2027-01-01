"""One incarnation's volatile scientific authority and synchronous cut barrier.

The existing Growth publication lock serializes every owned function below. This
root is coordination, never recovery: only run_state.json can restore a run. Domain
owners still validate their proposals before calling accept_owned. No graph, model
or journal is copied here, and no scientific algorithm is implemented here.
"""

import logging
import math
import os
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from chipiron.bootstrap.observation import event, observed, phase
from chipiron.environments.morpion.bootstrap.performance_trace import observed_job

from . import live_source
from .continuous_contract import Ref, Source
from .derived.provenance import atomic_json
from .graph_history import record_graph
from .persistent_worker_state import STAGES
from .publication_integrity import read_object, require
from .run_state import (
    MorpionBootstrapRunState,
    _run_state_from_dict,
    load_bootstrap_run_state,
    save_bootstrap_run_state,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from .bootstrap_paths import MorpionBootstrapPaths

LOGGER = logging.getLogger(__name__)

KEY = live_source.KEY
ROLES = STAGES


def root_path(paths: MorpionBootstrapPaths) -> Path:
    """Use the existing workspace accounting domain, with no external service."""
    return paths.pipeline_dir / KEY / "live.json"


def _clock(value: float) -> None:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0,
        "Invalid live clock.",
    )


def read_owned(paths: MorpionBootstrapPaths, incarnation: str) -> dict[str, Any]:
    """Refuse a missing, replaced or failed live root; never fall back to disk."""
    value = read_object(root_path(paths))
    require(
        value.get("schema_version") == 1
        and value.get("incarnation") == incarnation
        and value["state"]["metadata"].get(KEY, {}).get("mode") == "live"
        and value["state"]["metadata"][KEY].get("incarnation") == incarnation
        and value.get("work_dir") == str(paths.work_dir.resolve())
        and value.get("phase") in {"RUNNING", "DRAINING", "FROZEN", "PAUSED"}
        and frozenset(value.get("workers", {})) == ROLES,
        "Live authority missing, failed or belongs to another incarnation.",
    )
    if value["phase"] != "PAUSED":
        try:
            require_live_participants({
                role: worker["identity"] for role, worker in value["workers"].items()
            })
        except OSError, ValueError:
            fail_owned(paths, incarnation, "registered scientific participant lost")
            raise
    return value


def scientific_state(value: dict[str, Any]) -> MorpionBootstrapRunState:
    """Decode the existing state wire, without inventing checkpoint identities."""
    return _run_state_from_dict(value["state"])


def _write(paths: MorpionBootstrapPaths, value: dict[str, Any]) -> None:
    value["revision"] += 1
    atomic_json(root_path(paths), value)


def require_live_participants(workers: dict[str, dict[str, Any]]) -> None:
    """Recheck parked kernel identities; an idle file is not proof of a live worker.

    Registration already authenticates monitor ancestry. These fresh checks also
    run after construction so death/PID reuse cannot complete a successful cut.
    """
    boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    namespace = os.readlink("/proc/self/ns/pid")
    pids: set[int] = set()
    for identity in workers.values():
        pid = identity["pid"]
        require(
            isinstance(pid, int)
            and not isinstance(pid, bool)
            and pid > 0
            and pid not in pids,
            "Live roles require distinct registered processes.",
        )
        pids.add(pid)
        fields = (
            Path(f"/proc/{pid}/stat")
            .read_text(encoding="utf-8")
            .rsplit(") ", 1)[1]
            .split()
        )
        monitor = (
            Path(f"/proc/{identity['monitor_pid']}/stat")
            .read_text(encoding="utf-8")
            .rsplit(") ", 1)[1]
            .split()
        )
        require(
            fields[0] not in {"Z", "X"}
            and monitor[0] not in {"Z", "X"}
            and fields[19] == identity["start_ticks"]
            and int(fields[3]) == identity["session"]
            and monitor[19] == identity["monitor_start_ticks"]
            and identity["boot"] == boot
            and identity["pid_namespace"]
            == namespace
            == os.readlink(f"/proc/{pid}/ns/pid"),
            "A registered scientific participant or monitor died or changed.",
        )


def create_owned(
    paths: MorpionBootstrapPaths,
    initial: MorpionBootstrapRunState,
    workers: dict[str, dict[str, Any]],
    *,
    deadline: float,
    last_cut_started: float,
    max_loss_seconds: float,
    reserve_seconds: float,
) -> dict[str, Any]:
    """Create a fresh live root after genesis/restore and participant admission.

    Callers authenticate process identities and the common restored closure first.
    Existing roots are never adopted or overwritten here, even if they look idle.
    """
    now = time.monotonic()
    for number in (deadline, last_cut_started, max_loss_seconds, reserve_seconds):
        _clock(number)
    require(
        last_cut_started <= now < deadline
        and 0 < reserve_seconds < max_loss_seconds <= 3600,
        "Invalid original deadline or construction-inclusive checkpoint target.",
    )
    require(
        frozenset(workers) == ROLES,
        "Every scientific participant must select live authority.",
    )
    require(
        initial.metadata.get(KEY, {}).get("mode") == "live"
        and not root_path(paths).exists(),
        "Live mode requires explicit genesis/recovery; ordinary runs cannot be adopted.",
    )
    require_live_participants(workers)
    incarnation = uuid.uuid4().hex
    initial = replace(
        initial,
        metadata={
            **initial.metadata,
            KEY: {**initial.metadata[KEY], "incarnation": incarnation},
        },
    )
    value = {
        "schema_version": 1,
        "work_dir": str(paths.work_dir.resolve()),
        "incarnation": incarnation,
        "revision": 0,
        "phase": "RUNNING",
        "state": asdict(initial),
        "workers": {
            role: {"identity": identity, "job": None, "parked": None}
            for role, identity in workers.items()
        },
        "barrier": None,
        "deadline": deadline,
        "last_cut_started": last_cut_started,
        "max_loss_seconds": max_loss_seconds,
        "reserve_seconds": reserve_seconds,
    }
    atomic_json(root_path(paths), value)
    record_graph(paths, initial, kind="restored", incarnation=incarnation, revision=0)
    return value


def _worker(
    value: dict[str, Any], role: str, identity: dict[str, Any]
) -> dict[str, Any]:
    require(role in ROLES, "Unknown live scientific role.")
    worker: dict[str, Any] = value["workers"][role]
    require(worker["identity"] == identity, "Scientific worker identity changed.")
    return worker


def request_input_owned(
    paths: MorpionBootstrapPaths,
    incarnation: str,
    role: str,
    identity: dict[str, Any],
    source: Source,
    name: str,
) -> dict[str, Any]:
    """Request existing-Source input without admitting a scientific job.

    The Growth owner resolves eligibility again before touching its current graph.
    A request itself grants no source, resource reservation or new time allowance.
    """
    require(
        (role, name)
        in {("dataset_worker", "dataset_rows"), ("reevaluation", "reevaluation_nodes")},
        "Input request belongs to another scientific role.",
    )
    value = read_owned(paths, incarnation)
    worker = _worker(value, role, identity)
    require(
        value["phase"] == "RUNNING"
        and time.monotonic() < acceptance_deadline(value)
        and worker["job"] is None
        and worker["parked"] is None,
        "Live input request is closed, occupied or expired.",
    )
    live_source.read_source(paths, scientific_state(value), source)
    request = {"source": source.to_metadata(), "name": name}
    if worker.get("input_request") != request:
        worker["input_request"] = request
        _write(paths, value)
    return value


def admit_owned(
    paths: MorpionBootstrapPaths,
    incarnation: str,
    role: str,
    identity: dict[str, Any],
    job_id: str,
    *,
    proposed: MorpionBootstrapRunState | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Bind an already domain-admitted job; close only new work during a barrier."""
    value = read_owned(paths, incarnation)
    worker = _worker(value, role, identity)
    require(
        value["phase"] == "RUNNING"
        and time.monotonic() < acceptance_deadline(value)
        and worker["job"] is None
        and worker["parked"] is None
        and isinstance(job_id, str)
        and bool(job_id),
        "Live job admission is closed, occupied or expired.",
    )
    if proposed is not None:
        previous = scientific_state(value)
        require(
            value["revision"] == expected_revision
            and replace(proposed, metadata=previous.metadata) == previous,
            "Live admission changed scientific execution state or lost its revision.",
        )
        _validate_proposal(previous, proposed, role)
        value["state"] = asdict(proposed)
    worker["job"] = job_id
    # Input demand remains pending until this actual consumer admission, not
    # merely until Growth finishes preparing a payload that may be coalesced.
    worker.pop("input_request", None)
    _write(paths, value)
    event(
        "science.admitted",
        role=role,
        job_id=job_id,
        incarnation=incarnation,
        revision=value["revision"],
        generation=value["state"]["generation"],
    )
    return value


@observed("science.accept")
def accept_owned(
    paths: MorpionBootstrapPaths,
    incarnation: str,
    role: str,
    identity: dict[str, Any],
    job_id: str,
    expected_revision: int,
    proposed: MorpionBootstrapRunState,
    *,
    finish: bool = True,
) -> dict[str, Any]:
    """Accept a domain-validated result without making it crash recoverable.

    Callers reconcile worker progress and source/model/receipt prerequisites under
    ordinary ownership before this compare-and-replace. A parked worker cannot
    mutate. An already admitted result may finish while admission is closed.
    """
    value = read_owned(paths, incarnation)
    worker = _worker(value, role, identity)
    previous = scientific_state(value)
    require(
        value["phase"] in {"RUNNING", "DRAINING"}
        and value["revision"] == expected_revision
        and time.monotonic() < acceptance_deadline(value)
        and worker["job"] == job_id
        and worker["parked"] is None,
        "Live acceptance lost its job, revision, deadline or unparked ownership.",
    )
    _validate_proposal(previous, proposed, role)
    value["state"] = asdict(proposed)
    if finish:
        worker["job"] = None
    _write(paths, value)
    event(
        "science.accepted",
        role=role,
        job_id=job_id,
        incarnation=incarnation,
        revision=value["revision"],
        generation=proposed.generation,
    )
    if role == "growth":
        record_graph(
            paths,
            proposed,
            kind="live",
            incarnation=incarnation,
            revision=value["revision"],
            job_id=job_id,
        )
    return value


def _validate_proposal(
    previous: MorpionBootstrapRunState,
    proposed: MorpionBootstrapRunState,
    role: str,
) -> None:
    """Keep the accepted graph owner, source identities and immutable recovery mode."""
    previous_mode = dict(previous.metadata[KEY])
    proposed_mode = dict(proposed.metadata[KEY])
    _validate_sources(
        previous_mode.pop("sources", []),
        proposed_mode.pop("sources", []),
        role,
        previous.generation,
        proposed.generation,
    )
    require(
        previous_mode == proposed_mode,
        "Scientific acceptance cannot change recovery mode or original authority.",
    )
    if role != "growth":
        require(
            replace(proposed, metadata=previous.metadata) == previous,
            "Only Growth may change graph/model execution state.",
        )
    else:
        require(
            previous.generation <= proposed.generation <= previous.generation + 1
            and previous.cycle_index
            <= proposed.cycle_index
            <= previous.cycle_index + 1,
            "Live scientific clocks moved backward or skipped a boundary.",
        )


def _validate_sources(
    previous: list[dict[str, Any]],
    proposed: list[dict[str, Any]],
    role: str,
    previous_generation: int,
    generation: int,
) -> None:
    """Keep source identity immutable while domain owners attach validated results."""
    require(
        isinstance(previous, list)
        and isinstance(proposed, list)
        and len(previous) <= len(proposed) <= len(previous) + (role == "growth"),
        "Scientific acceptance cannot replace or drop accepted input identities.",
    )
    singles = {
        "accepted_dataset": "dataset_worker",
        "accepted_training": "training_worker",
        "continuous_ready": "dataset_worker",
        "continuous_retirement": "dataset_worker",
        "dataset_rows": "growth",
        "reevaluation_nodes": "growth",
    }
    lists = {"continuous_admissions", "continuous_dispositions", "continuous_consumed"}
    annotations = set(singles) | lists
    for old, new in zip(previous, proposed, strict=False):
        require(
            {k: v for k, v in old.items() if k not in annotations}
            == {k: v for k, v in new.items() if k not in annotations},
            "Scientific acceptance replaced an immutable input identity.",
        )
        for key, owner in singles.items():
            if key in {"dataset_rows", "reevaluation_nodes"} and key in new:
                require(
                    isinstance(new[key], dict), "Invalid accepted live input reference."
                )
                Ref.from_metadata(new[key])
            require(
                new.get(key) == old.get(key)
                or (role == owner and key not in old and key in new),
                "Scientific acceptance replaced or reassigned an accepted result.",
            )
        for key in lists:
            before, after = old.get(key, []), new.get(key, [])
            require(
                isinstance(before, list)
                and isinstance(after, list)
                and after[: len(before)] == before
                and (
                    before == after
                    or key == "continuous_dispositions"
                    or (key == "continuous_consumed" and role == "training_worker")
                    or (
                        key == "continuous_admissions"
                        and role in {"dataset_worker", "training_worker"}
                    )
                ),
                "Scientific acceptance replaced an admission/disposition history.",
            )
    if len(proposed) > len(previous):
        require(
            set(proposed[-1]) == {"source", "descriptor"}
            and proposed[-1]["source"]["generation"]
            == generation
            == previous_generation + 1,
            "Input descriptor differs from the accepted logical generation.",
        )


def finish_job_owned(
    paths: MorpionBootstrapPaths,
    incarnation: str,
    role: str,
    identity: dict[str, Any],
    job_id: str,
) -> dict[str, Any]:
    """Finish a no-work/refused job only after its domain proves no uncertain mutation."""
    value = read_owned(paths, incarnation)
    worker = _worker(value, role, identity)
    require(
        value["phase"] in {"RUNNING", "DRAINING"}
        and time.monotonic() < acceptance_deadline(value)
        and worker["job"] == job_id
        and worker["parked"] is None,
        "Live job cannot finish after a fence or park.",
    )
    worker["job"] = None
    _write(paths, value)
    return value


def acceptance_deadline(value: dict[str, Any]) -> float:
    """Bound accepted progress even if busy participants have not requested a cut."""
    barrier = value["barrier"]
    end: float = min(
        value["deadline"], value["last_cut_started"] + value["max_loss_seconds"]
    )
    if barrier is not None:
        end = min(end, barrier["deadline"])
    return end


def checkpoint_due(value: dict[str, Any], *, now: float | None = None) -> bool:
    """Reserve draining, construction, validation and sync inside the target."""
    current = time.monotonic() if now is None else now
    _clock(current)
    complete_by: float = min(
        value["deadline"], value["last_cut_started"] + value["max_loss_seconds"]
    )
    reserve: float = value["reserve_seconds"]
    return current >= complete_by - reserve


@observed_job("barrier")
def request_barrier_owned(
    paths: MorpionBootstrapPaths,
    incarnation: str,
    *,
    reason: Literal["periodic", "pause", "termination"],
    deadline: float | None = None,
) -> dict[str, Any]:
    """Close admissions; in-flight results still accept before their workers park."""
    value = read_owned(paths, incarnation)
    require(reason in {"periodic", "pause", "termination"}, "Invalid barrier reason.")
    if value["phase"] in {"DRAINING", "FROZEN"}:
        barrier = value["barrier"]
        require(
            barrier["reason"] in {"periodic", reason},
            "Cannot replace an already requested final barrier.",
        )
        if deadline is not None:
            _clock(deadline)
            barrier["deadline"] = min(barrier["deadline"], deadline)
        require(time.monotonic() < barrier["deadline"], "Recovery-cut target exceeded.")
        barrier["reason"] = reason
        _write(paths, value)
        event(
            "checkpoint.barrier",
            incarnation=incarnation,
            phase=value["phase"],
            **value["barrier"],
        )
        return value
    require(value["phase"] == "RUNNING", "A live checkpoint barrier is already active.")
    end = min(value["deadline"], value["last_cut_started"] + value["max_loss_seconds"])
    if deadline is not None:
        _clock(deadline)
        end = min(end, deadline)
    require(time.monotonic() < end, "Recovery-cut completion target already exceeded.")
    value["phase"] = "DRAINING"
    value["barrier"] = {
        "id": uuid.uuid4().hex,
        "reason": reason,
        "deadline": end,
        "requested": time.monotonic(),
    }
    _write(paths, value)
    event(
        "checkpoint.barrier",
        incarnation=incarnation,
        phase=value["phase"],
        **value["barrier"],
    )
    return value


@observed_job("barrier")
def park_owned(
    paths: MorpionBootstrapPaths,
    incarnation: str,
    role: str,
    identity: dict[str, Any],
    barrier_id: str,
) -> dict[str, Any]:
    """Acknowledge quiescence only after completion; dispatch stays parked until release."""
    value = read_owned(paths, incarnation)
    worker = _worker(value, role, identity)
    require(
        value["phase"] == "DRAINING"
        and value["barrier"]["id"] == barrier_id
        and time.monotonic() < value["barrier"]["deadline"]
        and worker["job"] is None
        and worker["parked"] is None,
        "Cannot park an active, stale or already parked participant.",
    )
    worker["parked"] = barrier_id
    if all(w["parked"] == barrier_id for w in value["workers"].values()):
        value["phase"] = "FROZEN"
    _write(paths, value)
    event(
        "checkpoint.park",
        incarnation=incarnation,
        role=role,
        phase=value["phase"],
        barrier_id=barrier_id,
        requested=value["barrier"]["requested"],
    )
    if value["phase"] == "FROZEN":
        event(
            "checkpoint.frozen",
            barrier_id=barrier_id,
            participants=len(value["workers"]),
        )
    return value


def fail_owned(paths: MorpionBootstrapPaths, incarnation: str, reason: str) -> None:
    """Fence every role; unexpected failure never restores Growth alone."""
    value = read_object(root_path(paths))
    require(
        value["incarnation"] == incarnation, "Cannot fence a replacement incarnation."
    )
    require(isinstance(reason, str) and bool(reason), "Missing live failure reason.")
    value["phase"] = "FAILED"
    value["failure"] = reason
    _write(paths, value)


@observed("checkpoint.commit")
def commit_cut_owned(
    paths: MorpionBootstrapPaths,
    incarnation: str,
    identity: dict[str, Any],
    prepare: Callable[[MorpionBootstrapRunState], MorpionBootstrapRunState],
    verify: Callable[[MorpionBootstrapRunState], None],
) -> MorpionBootstrapRunState:
    """Publish one complete, verified cut; an uncertain attempt cannot be retried.

    Growth calls under tree/publication ownership after every participant parked.
    The domain preparation saves the native graph and synchronizes the COMPLETE
    worker closure; verification is the same closure reader used at recovery.
    Neither callback may replace run_state.json. Recovery selects only that root.
    """
    value = read_owned(paths, incarnation)
    barrier = value["barrier"]
    _worker(value, "growth", identity)
    require(
        value["phase"] == "FROZEN"
        and barrier is not None
        and all(
            worker["parked"] == barrier["id"] and worker["job"] is None
            for worker in value["workers"].values()
        )
        and time.monotonic() < barrier["deadline"],
        "A complete parked barrier is required before checkpoint construction.",
    )
    require_live_participants({
        role: w["identity"] for role, w in value["workers"].items()
    })
    assert isinstance(barrier, dict)
    frozen = scientific_state(value)
    previous_root = paths.run_state_path.read_bytes()
    value["phase"] = "SAVING"
    _write(paths, value)
    try:
        prepared = prepare(frozen)
        # A storage boundary cannot change science or the accepted logical clock.
        require(
            replace(
                prepared,
                latest_runtime_checkpoint_path=frozen.latest_runtime_checkpoint_path,
                latest_tree_snapshot_path=frozen.latest_tree_snapshot_path,
                tree_size_at_last_save=frozen.tree_size_at_last_save,
                last_save_unix_s=frozen.last_save_unix_s,
                metadata=frozen.metadata,
            )
            == frozen,
            "Checkpoint construction changed accepted science.",
        )
        old_metadata, new_metadata = dict(frozen.metadata), dict(prepared.metadata)
        old_mode, new_mode = dict(old_metadata.pop(KEY)), dict(new_metadata.pop(KEY))
        old_mode.pop("closure", None)
        new_mode.pop("closure", None)
        require(
            old_metadata == new_metadata and old_mode == new_mode,
            "Checkpoint construction changed accepted frame, queue or original credit.",
        )
        verify(prepared)
        require(
            paths.run_state_path.read_bytes() == previous_root,
            "Recovery root changed during checkpoint construction.",
        )
        require_live_participants({
            role: w["identity"] for role, w in value["workers"].items()
        })
        actual = read_object(root_path(paths))
        require(
            actual == value and time.monotonic() < barrier["deadline"],
            "Live authority or completion deadline changed during the cut.",
        )
        event("checkpoint.root_replace_attempted", generation=prepared.generation)
        with phase("checkpoint.authority_publication"):
            save_bootstrap_run_state(prepared, paths.run_state_path, durable=True)
            event("checkpoint.root_replace_returned", generation=prepared.generation)
        require(
            load_bootstrap_run_state(paths.run_state_path) == prepared,
            "Published recovery root does not match the complete cut.",
        )
        require(
            time.monotonic() < barrier["deadline"],
            "Checkpoint synchronization exceeded its completion target.",
        )
        value["state"] = asdict(prepared)
        # The conservative anchor includes drain and construction, never just
        # measures sixty minutes after a potentially lengthy previous save.
        value["last_cut_started"] = barrier["requested"]
        value["last_cut_completed"] = time.monotonic()
        if barrier["reason"] == "periodic":
            from .managed_sessions import KEY as MANAGED
            from .managed_sessions import pending_pause

            managed = prepared.metadata.get(MANAGED)
            if isinstance(managed, dict) and managed["active"] is not None:
                pause = pending_pause(
                    paths,
                    {
                        "enrollment_id": managed["enrollment_id"],
                        "launch": managed["active"],
                        "authorized_seconds": managed["authorized_seconds"],
                    },
                )
                if pause is not None:
                    # The verified complete frame and every participant are still
                    # parked under this owner. Finish THIS cut without reopening
                    # admission; a request after this read takes the normal fallback.
                    barrier["reason"] = "pause"
                require(
                    time.monotonic() < barrier["deadline"],
                    "Pause authentication exceeded the original cut deadline.",
                )
        value["phase"] = "RUNNING" if barrier["reason"] == "periodic" else "PAUSED"
        if value["phase"] == "RUNNING":
            for worker in value["workers"].values():
                worker["parked"] = None
            value["barrier"] = None
        _write(paths, value)
        record_graph(
            paths,
            prepared,
            kind="checkpoint",
            incarnation=incarnation,
            revision=value["revision"],
            barrier_id=barrier["id"],
        )
    except BaseException:
        LOGGER.exception(
            "Live checkpoint failed before cleanup; publication may be uncertain"
        )
        # Replacement may have succeeded. Fence all participants and let an
        # independent recovery read the root; never retry the uncertain commit.
        fail_owned(paths, incarnation, "checkpoint construction/publication failed")
        raise
    return prepared
