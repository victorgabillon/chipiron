"""Explicit time authorization under the existing native and Growth owners.

Only durable run-state references admit records. Scientific publication, candidate
continuation and the native sampler remain authoritative for their own work.
"""

import hashlib
import json
import math
import os
import re
import socket
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .derived.provenance import atomic_json, inside
from .generation_publication_io import (
    GenerationPublicationError,
    artifact_digest,
    artifact_stat_identity,
    growth_receipt_ownership,
    object_digest,
    publication_records,
    publish_directory_if_absent,
    require,
    sync_artifact,
)
from .run_state import load_bootstrap_run_state, save_bootstrap_run_state
from .worker_result_io import workspace_epoch

if TYPE_CHECKING:
    from collections.abc import Callable

    from .bootstrap_paths import MorpionBootstrapPaths
    from .config import MorpionBootstrapConfig
    from .lifecycle_metadata import Metadata
    from .run_state import MorpionBootstrapRunState

KEY = "managed_sessions_v1"
MAX_GRANTS = 256
MAX_SESSIONS = 1024
MAX_RECORD = 16 * 1024
TIME_ENDS = {"maximum_elapsed_time", "supervisor_deadline"}


@dataclass(frozen=True)
class AdditionalTimeRequest:
    """Carry one preview-bound intent unchanged across process replacement."""

    seconds: int
    request_id: str
    predecessor: dict[str, Any] | None


def positive_seconds(value: str) -> int:
    """Accept decimal seconds, without bool/float/sign coercion."""
    require(
        bool(re.fullmatch(r"[0-9]{1,5}", value)),
        "Additional time must be decimal seconds (1..43200).",
    )
    result = int(value)
    require(1 <= result <= 43200, "Additional time must be in 1..43200 seconds.")
    return result


def _number(value: Any) -> float:
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        "Invalid managed clock.",
    )
    try:
        result = float(value)
    except OverflowError as exc:
        message = "Managed clock overflow."
        raise ValueError(message) from exc
    require(
        math.isfinite(result) and 0 <= result <= 2**53 - 1,
        "Nonfinite/backward/overflow managed clock.",
    )
    return result


def _integer(value: Any, maximum: int) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= maximum,
        "Invalid managed integer.",
    )
    return int(value)


def capability(work_dir: Path) -> dict[str, Any]:
    """Create an explicit capability only while preparing a new normal run."""
    return {
        "schema_version": 1,
        "enrollment_id": uuid4().hex,
        "work_dir": str(work_dir.resolve()),
    }


def enroll(
    config: MorpionBootstrapConfig, state: MorpionBootstrapRunState
) -> MorpionBootstrapRunState:
    """Attach enrollment to the existing fresh genesis transaction, never an old run."""
    marker = config.metadata.get(KEY)
    if marker is None:
        return state
    from .config import bootstrap_config_sha256

    raw_policy = config.metadata["continual_learning"]
    require(isinstance(raw_policy, dict), "Missing continual policy for managed time.")
    assert isinstance(raw_policy, dict)
    initial = raw_policy["max_elapsed_seconds"]
    require(
        _integer(initial, 43200) >= 1,
        "Managed genesis requires a bounded initial allowance.",
    )
    require(
        state.generation == 1 and KEY not in state.metadata,
        "Managed enrollment requires fresh genesis.",
    )
    require(isinstance(marker, dict), "Malformed managed capability.")
    assert isinstance(marker, dict)
    data: dict[str, Any] = {
        **marker,
        "identity": workspace_epoch(state),
        "config_sha256": bootstrap_config_sha256(config),
        "initial_seconds": initial,
        "authorized_seconds": initial,
        "consumed_seconds": 0.0,
        "grants": [],
        "sessions": [],
        "active": None,
    }
    return replace(state, metadata={**state.metadata, KEY: data})


def _reader() -> Metadata:
    from .lifecycle_metadata import Metadata

    return Metadata()


def _record_path(paths: MorpionBootstrapPaths, identifier: str) -> Path:
    require(
        bool(
            re.fullmatch(
                r"(?:grant-[a-f0-9]{64}|(?:launch|close|pause|failed)-[0-9]{1,32})",
                identifier,
            )
        ),
        "Invalid managed object identity.",
    )
    return (
        paths.work_dir
        / "resource_monitor/managed_v1/objects"
        / identifier
        / "record.json"
    )


def _read(
    paths: MorpionBootstrapPaths, ref: dict[str, Any], reader: Metadata
) -> dict[str, Any]:
    require(set(ref) == {"id", "sha256"}, "Malformed managed reference.")
    path = _record_path(paths, ref["id"])
    require(path.stat().st_size <= MAX_RECORD, "Oversized managed descriptor.")
    value = reader.read(path)
    require(object_digest(value) == ref["sha256"], "Managed descriptor changed.")
    return value


@lru_cache(maxsize=16)
def observation_clock_anchor(
    work_dir: Path,
    incarnation: str,
    enrollment: str,
    reference: tuple[str, str],
    monitor: tuple[str, str, str],
) -> tuple[float, float, float, str]:
    """Authenticate one immutable launch for diagnostics, never grant credit.

    Cache only this small descriptor per incarnation/process. The scientific
    supervisor already owns full history validation; observations do not repeat
    closure hashing or claim a final accounting receipt.
    """
    from .bootstrap_paths import MorpionBootstrapPaths

    require(bool(incarnation), "Missing observation incarnation.")
    paths = MorpionBootstrapPaths.from_work_dir(work_dir)
    identifier, digest = reference
    launch = _read(paths, {"id": identifier, "sha256": digest}, _reader())
    session, pid, ticks = monitor
    require(
        identifier == "launch-" + session
        and launch["native_session"] == session
        and launch["enrollment_id"] == enrollment,
        "Observation differs from the active managed launch.",
    )
    owner = launch["owner"]
    require(
        _same_scope(owner)
        and str(owner["pid"]) == pid
        and owner["start_ticks"] == ticks,
        "Observation monitor identity differs.",
    )
    started = _number(launch["started_monotonic_s"])
    consumed = _number(launch["consumed_seconds"])
    authorized = _number(launch["authorized_seconds"])
    require(consumed <= authorized, "Observation offset exceeds launch allowance.")
    return started, consumed, authorized, identifier + ":" + digest


def _put(
    paths: MorpionBootstrapPaths, identifier: str, value: dict[str, Any]
) -> dict[str, Any]:
    require(
        len(json.dumps(value, allow_nan=False).encode()) <= MAX_RECORD,
        "Managed descriptor bound exceeded.",
    )
    path = _record_path(paths, identifier)
    ref = {"id": identifier, "sha256": object_digest(value)}
    if path.exists():
        require(_read(paths, ref, _reader()) == value, "Conflicting managed object.")
        return ref
    from .lifecycle_metadata import entries as _entries

    maximum_objects = MAX_GRANTS + 4 * MAX_SESSIONS
    if path.parent.parent.exists():
        _entries(path.parent.parent, maximum_objects)
        require(
            len(_entries(path.parent.parent, maximum_objects)) < maximum_objects,
            "Managed object bound exceeded.",
        )
    staging = path.parent.parent.parent / "staging"
    if staging.exists():
        require(
            len(_entries(staging, maximum_objects)) < maximum_objects,
            "Managed staging bound exceeded.",
        )
    stage = staging / uuid4().hex
    stage.mkdir(parents=True)
    atomic_json(stage / "record.json", value)
    sync_artifact(stage, paths.work_dir)
    path.parent.parent.mkdir(parents=True, exist_ok=True)
    publish_directory_if_absent(stage, path.parent, paths.work_dir)
    return ref


def _commit(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState, data: dict[str, Any]
) -> MorpionBootstrapRunState:
    require(
        len(json.dumps(data, allow_nan=False).encode()) <= 1024**2,
        "Managed metadata bound exceeded.",
    )
    state = replace(state, metadata={**state.metadata, KEY: data})
    save_bootstrap_run_state(state, paths.run_state_path, durable=True)
    return state


def validate(
    paths: MorpionBootstrapPaths,
    config: MorpionBootstrapConfig,
    state: MorpionBootstrapRunState,
    reader: Metadata | None = None,
) -> dict[str, Any] | None:
    """Join bounded operational history to the existing workspace/config authority."""
    marker, data = config.metadata.get(KEY), state.metadata.get(KEY)
    if marker is None and data is None:
        return None
    from .config import bootstrap_config_sha256
    from .reevaluation_queue import configured_policy
    from .reevaluation_queue import policy as queue_policy

    require(
        configured_policy(config.metadata) == queue_policy(state),
        "Managed reevaluation queue differs from its sealed configuration.",
    )

    require(
        isinstance(marker, dict) and isinstance(data, dict),
        "Missing managed enrollment; no historical adoption.",
    )
    assert isinstance(marker, dict) and isinstance(data, dict)
    from .live_continuation_origin import KEY as CONTINUATION
    from .live_continuation_origin import read_origin

    origin = read_origin(paths, state)
    if origin is not None:
        require(marker == origin["parent_capability"], "Inherited capability changed.")
        marker = origin["enrollment"]
    require(
        marker
        == {
            "schema_version": 1,
            "enrollment_id": data.get("enrollment_id"),
            "work_dir": str(paths.work_dir.resolve()),
        }
        and isinstance(marker["schema_version"], int)
        and not isinstance(marker["schema_version"], bool)
        and bool(re.fullmatch(r"[a-f0-9]{32}", str(data["enrollment_id"]))),
        "Unsupported managed enrollment.",
    )
    require(
        set(data)
        == {
            "schema_version",
            "enrollment_id",
            "identity",
            "work_dir",
            "config_sha256",
            "initial_seconds",
            "authorized_seconds",
            "consumed_seconds",
            "grants",
            "sessions",
            "active",
        }
        | ({CONTINUATION} if origin is not None else set()),
        "Unsupported managed state.",
    )
    require(
        data["schema_version"] == 1 and not isinstance(data["schema_version"], bool),
        "Unsupported managed state version.",
    )
    raw_policy = config.metadata["continual_learning"]
    require(isinstance(raw_policy, dict), "Missing continual policy for managed time.")
    assert isinstance(raw_policy, dict)
    initial = raw_policy["max_elapsed_seconds"]
    require(
        data["work_dir"] == marker["work_dir"],
        "Managed workspace root differs from fresh enrollment.",
    )
    require(
        data["identity"] == workspace_epoch(state)
        and data["config_sha256"]
        == bootstrap_config_sha256(config)
        == state.metadata["bootstrap_config_hash"],
        "Managed workspace/config identity changed.",
    )
    require(
        data["initial_seconds"] == initial
        and _integer(data["initial_seconds"], 43200) >= 1,
        "Managed initial allowance changed.",
    )
    require(
        isinstance(data["grants"], list)
        and len(data["grants"]) <= MAX_GRANTS
        and isinstance(data["sessions"], list)
        and len(data["sessions"]) <= MAX_SESSIONS,
        "Managed history bound exceeded.",
    )
    reader = reader or _reader()
    require(
        len(json.dumps(data, allow_nan=False).encode()) <= 1024**2,
        "Managed metadata bound exceeded.",
    )
    total, ids = (
        (
            data["initial_seconds"]
            if origin is None
            else origin["credit"]["authorized_seconds"]
        ),
        set(),
    )
    grants: list[dict[str, Any]] = []
    launches: list[dict[str, Any]] = []
    closes: list[dict[str, Any]] = []
    consumed = 0.0 if origin is None else origin["credit"]["charged_seconds"]
    for ref in data["sessions"]:
        close = _read(paths, ref, reader)
        require(
            close["enrollment_id"] == data["enrollment_id"]
            and close["validated"] is True
            and close["previous_close"]
            == (data["sessions"][len(closes) - 1] if closes else None),
            "Managed close chain differs.",
        )
        launch = _read(paths, close["launch"], reader)
        require(
            launch["previous_close"] == close["previous_close"]
            and launch["enrollment_id"] == data["enrollment_id"]
            and _number(launch["consumed_seconds"]) == consumed,
            "Managed launch/close linkage differs.",
        )
        require(
            _number(close["consumed_seconds"]) >= consumed,
            "Managed cumulative usage moved backward.",
        )
        consumed = _number(close["consumed_seconds"])
        _native(paths, close, reader)
        launches.append(launch)
        closes.append(close)
    for ref in data["grants"]:
        grant = _read(paths, ref, reader)
        require(
            grant["enrollment_id"] == data["enrollment_id"]
            and grant["request_id"] not in ids
            and grant["previous_authorized"] == total
            and grant["previous_close"] in data["sessions"],
            "Managed grant chain differs.",
        )
        predecessor = closes[data["sessions"].index(grant["previous_close"])]
        require(
            grant["consumed_seconds"] == predecessor["consumed_seconds"]
            and predecessor["reason"] in TIME_ENDS
            and total - grant["consumed_seconds"] < 1,
            "Grant did not follow a clean spent endpoint.",
        )
        grants.append(grant)
        ids.add(grant["request_id"])
        seconds = _integer(grant["seconds"], 43200)
        require(seconds > 0, "Empty managed grant.")
        total += seconds
        require(grant["authorized_seconds"] == total, "Managed grant total differs.")
    for index, launch in enumerate(launches):
        allowed = (
            data["initial_seconds"]
            if origin is None
            else origin["credit"]["authorized_seconds"]
        )
        for grant in grants:
            if data["sessions"].index(grant["previous_close"]) < index:
                allowed = grant["authorized_seconds"]
        require(
            launch["authorized_seconds"] == allowed,
            "Launch used an unadmitted authorization total.",
        )
    require(
        _integer(data["authorized_seconds"], 2**53 - 1) == total
        and _number(data["consumed_seconds"]) == consumed,
        "Managed totals do not match committed records.",
    )
    if data["active"] is not None:
        launch = _read(paths, data["active"], reader)
        require(
            launch["enrollment_id"] == data["enrollment_id"]
            and launch["authorized_seconds"] == total
            and launch["consumed_seconds"] == consumed
            and launch["previous_close"] == (data["sessions"][-1] if closes else None),
            "Active managed launch differs.",
        )
    return dict(data)


def preserve_capability(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    persisted: MorpionBootstrapConfig,
    requested: MorpionBootstrapConfig,
) -> MorpionBootstrapConfig:
    """Keep fresh enrollment when existing Growth reconstructs canonical args/config."""
    from .config import bootstrap_config_sha256
    from .fork_origin import preserve

    requested = preserve(paths, state, persisted, requested)
    data = validate(paths, persisted, state)
    if data is None:
        return requested
    requested = replace(
        requested, metadata={**requested.metadata, KEY: persisted.metadata[KEY]}
    )
    require(
        bootstrap_config_sha256(requested) == bootstrap_config_sha256(persisted),
        "Managed Growth cannot change the persisted scientific recipe or resource caps.",
    )
    return requested


def _local_identity() -> dict[str, Any]:
    fields = (
        Path("/proc/self/stat").read_text(encoding="utf-8").rsplit(") ", 1)[1].split()
    )
    return {
        "host": object_digest({
            "name": socket.gethostname(),
            "machine": Path("/etc/machine-id").read_text(encoding="utf-8").strip(),
        }),
        "boot": Path("/proc/sys/kernel/random/boot_id")
        .read_text(encoding="utf-8")
        .strip(),
        "pid_namespace": os.readlink("/proc/self/ns/pid"),
        "pid": os.getpid(),
        "start_ticks": fields[19],
    }


def _same_scope(identity: dict[str, Any], *, closed: bool = False) -> bool:
    current = _local_identity()
    require(
        isinstance(identity.get("boot"), str)
        and re.fullmatch(
            r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", identity["boot"]
        )
        is not None,
        "Invalid managed boot identity.",
    )
    require(
        all(identity[k] == current[k] for k in ("host", "pid_namespace")),
        "Managed renewal requires the same host/PID namespace.",
    )
    same_boot = bool(identity["boot"] == current["boot"])
    require(same_boot or closed, "An unclosed managed launch cannot cross a reboot.")
    return same_boot


def _owner_running(identity: dict[str, Any]) -> bool:
    """Recognize the enrolled local monitor without signaling or trusting a reused PID."""
    _same_scope(identity)
    try:
        fields = (
            Path(f"/proc/{identity['pid']}/stat")
            .read_text(encoding="utf-8")
            .rsplit(") ", 1)[1]
            .split()
        )
    except FileNotFoundError:
        return False
    return fields[19] == identity["start_ticks"] and fields[0] not in {"Z", "X"}


def pending_pause(
    paths: MorpionBootstrapPaths,
    link: dict[str, Any],
) -> dict[str, Any] | None:
    """Read an immutable request bound to this exact managed launch, never its successor."""
    launch = link["launch"]
    identifier = "pause-" + launch["id"].removeprefix("launch-")
    if not _record_path(paths, identifier).exists():
        return None
    reader = _reader()
    owner = _read(paths, launch, reader)
    require(
        owner.get("pause_supported") is True
        and owner["enrollment_id"] == link["enrollment_id"]
        and owner["authorized_seconds"] == link["authorized_seconds"],
        "Pause is unsupported or belongs to a different managed launch.",
    )
    value = {"operation": "pause", "managed_session": link}
    ref = {"id": identifier, "sha256": object_digest(value)}
    require(_read(paths, ref, reader) == value, "Pause request changed.")
    return ref


def request_pause(paths: MorpionBootstrapPaths) -> dict[str, Any]:
    """Request existing monitor shutdown; this is not a completion receipt or time grant."""
    from .config import load_bootstrap_config

    config = load_bootstrap_config(paths.bootstrap_config_path)
    state = load_bootstrap_run_state(paths.run_state_path)
    data = validate(paths, config, state)
    require(data is not None, "Pause requires an enrolled managed run.")
    assert data is not None
    if data["active"] is None:
        summary = inspect(paths, config, state)
        require(
            summary is not None and summary["status"] == "paused",
            "No active managed run to pause.",
        )
        return {"status": "already-paused", "work_dir": str(paths.work_dir)}
    launch = _read(paths, data["active"], _reader())
    require(
        launch.get("pause_supported") is True,
        "This monitor does not support voluntary pause.",
    )
    require(
        _owner_running(launch["owner"]),
        "Managed monitor is not alive; inspect recovery evidence.",
    )
    link = {
        "enrollment_id": data["enrollment_id"],
        "launch": data["active"],
        "authorized_seconds": data["authorized_seconds"],
    }
    # No Growth lease: the monitor must be interruptible while publication owns it.
    # A close racing this write can only leave an inert request for the old session.
    ref = _put(
        paths,
        "pause-" + launch["native_session"],
        {"operation": "pause", "managed_session": link},
    )
    return {
        "status": "pause-requested",
        "work_dir": str(paths.work_dir),
        "request": ref,
        "completion": "Use status to verify authenticated paused closure before resuming.",
    }


def _clean_shutdown(receipt: dict[str, Any]) -> bool:
    """Only a durable, positive native close can outlive its boot's process IDs."""
    decision = receipt.get("decision", {})
    return (
        receipt.get("shutdown_confirmed") is True
        and receipt.get("forced_group_cleanup") is False
        and receipt.get("shutdown_grace_expired") is False
        and isinstance(receipt.get("supervisor_exit_code"), int)
        and not isinstance(receipt.get("supervisor_exit_code"), bool)
        and receipt["supervisor_exit_code"] in {0, 143}
        and decision.get("worker_failures") == []
        and decision.get("control_failure") is None
    )


def _quiescent(
    launch: dict[str, Any],
    receipt: dict[str, Any],
    *,
    closing: bool = False,
    failed_accounting: bool = False,
) -> None:
    identity = launch["owner"]
    same_boot = _same_scope(
        identity, closed=not closing and (failed_accounting or _clean_shutdown(receipt))
    )
    current = _local_identity()
    path = Path(f"/proc/{identity['pid']}/stat")
    if same_boot and path.exists() and not (closing and identity == current):
        fields = path.read_text(encoding="utf-8").rsplit(") ", 1)[1].split()
        require(
            fields[19] != identity["start_ticks"],
            "Prior managed monitor is still alive.",
        )
    groups = receipt.get("managed_owned_groups")
    require(isinstance(groups, list), "Missing managed group-reaping evidence.")
    assert isinstance(groups, list)
    for group in groups:
        require(
            isinstance(group, int) and not isinstance(group, bool) and group > 1,
            "Invalid owned group identity.",
        )
    if not same_boot:
        # A PID/group number from a closed former boot cannot identify a current
        # process. Never kill or reject an unrelated process that reused it.
        return
    for proc in Path("/proc").iterdir():
        if proc.name.isdecimal():
            try:
                fields = (
                    (proc / "stat")
                    .read_text(encoding="utf-8")
                    .rsplit(") ", 1)[1]
                    .split()
                )
            except FileNotFoundError:
                continue
            require(int(fields[2]) not in groups, "Prior managed worker group remains.")


def _native(
    paths: MorpionBootstrapPaths,
    close: dict[str, Any],
    reader: Metadata,
    *,
    reboot_recovery: bool = False,
    failed_accounting: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    identifier = close["native_session"]
    require(
        bool(re.fullmatch(r"[0-9]{1,32}", identifier)),
        "Invalid native session identity.",
    )
    monitor = paths.work_dir / "resource_monitor"
    for kind in ("decision", "session"):
        require(
            reader.digest(monitor / f"{kind}_{identifier}.json")
            == close["native_sha256"][kind],
            "Native managed receipt changed.",
        )
    receipt = reader.read(monitor / f"session_{identifier}.json")
    decision = reader.read(monitor / f"decision_{identifier}.json")
    require(
        receipt["decision"] == decision
        and receipt["budget_elapsed_seconds"] == close["consumed_seconds"]
        and close["reason"] == receipt["reason"]
        and (
            decision["reason"] == close["reason"]
            or (
                failed_accounting
                and decision["reason"] == "supervisor_deadline"
                and close["reason"]
                in {
                    "supervisor_failed_during_shutdown",
                    "supervisor_shutdown_grace_expired",
                }
            )
        ),
        "Managed native decision/cleanup linkage differs.",
    )
    require(
        _number(decision["budget_elapsed_seconds"])
        <= _number(close["consumed_seconds"]),
        "Managed decisive/cleanup clocks conflict.",
    )
    launch = _read(paths, close["launch"], reader)
    if reboot_recovery:
        from .live_continuation_origin import confirmed_forced_shutdown

        confirmed_forced_shutdown(launch, receipt)
    same_boot = _same_scope(
        launch["owner"],
        closed=reboot_recovery
        or failed_accounting
        or (close.get("validated") is True and _clean_shutdown(receipt)),
    )
    require(
        not reboot_recovery or not same_boot,
        "Forced recovery requires a different boot.",
    )
    decisive = _number(decision["monotonic_s"])
    require(
        _number(launch["started_monotonic_s"]) <= decisive
        and (not same_boot or decisive <= time.monotonic()),
        "Invalid future/backward native decision clock.",
    )
    require(
        math.isclose(
            _number(decision["budget_elapsed_seconds"]),
            launch["consumed_seconds"] + decisive - launch["started_monotonic_s"],
            rel_tol=0,
            abs_tol=1e-7,
        ),
        "Native cumulative/monotonic clocks differ.",
    )
    link = {
        "enrollment_id": launch["enrollment_id"],
        "launch": close["launch"],
        "authorized_seconds": launch["authorized_seconds"],
    }
    require(
        receipt.get("managed_session")
        == decision.get("managed_session")
        == close["usage"].get("managed_session")
        == link,
        "Native managed execution binding differs.",
    )
    if close["reason"] == "operator_pause":
        require(
            decision.get("pause_request") is not None
            and decision["pause_request"] == pending_pause(paths, link)
            and (failed_accounting or _clean_shutdown(receipt))
            and receipt.get("admission_closed") is True,
            "Pause lacks an authenticated request and clean shutdown.",
        )
    return receipt, decision


def _failed_worker_before_shutdown(
    launch: dict[str, Any], receipt: dict[str, Any]
) -> None:
    """Prove a native-observed failure before a still-running supervisor was stopped.

    Exit 143 records the supervisor's later termination, not the worker's result.
    Only the original decision and kernel-observed birth inventory can establish
    this distinction; a current status file or exit code alone cannot repair it.
    """
    from .persistent_worker_state import STAGES, read_process_identity

    decision = receipt["decision"]
    owner = launch["owner"]
    trigger = decision.get("triggering_worker_pid")
    supervisor = decision.get("supervisor_pid")
    require(
        isinstance(trigger, int)
        and not isinstance(trigger, bool)
        and trigger > 1
        and isinstance(supervisor, int)
        and not isinstance(supervisor, bool)
        and supervisor > 1
        and supervisor != trigger
        and decision.get("supervisor_exit_code", 0) is None
        and "control_failure" in decision
        and decision["control_failure"] is None
        and "supervisor_shutdown" in decision
        and decision["supervisor_shutdown"] is None
        and [trigger, "persistent_worker_failed"] in decision["worker_failures"],
        "Exit 143 lacks a failed worker before native supervisor shutdown.",
    )
    workers = decision.get("workers")
    require(isinstance(workers, list), "Missing decisive worker observations.")
    assert isinstance(workers, list)
    observed = [
        worker.get("status")
        for worker in workers
        if isinstance(worker, dict) and worker.get("pid") == trigger
    ]
    require(
        len(observed) == 1 and isinstance(observed[0], dict),
        "Missing or ambiguous decisive failed worker.",
    )
    status = observed[0]
    assert isinstance(status, dict)
    identity = status.get("identity")
    require(isinstance(identity, dict), "Missing failed worker birth identity.")
    assert isinstance(identity, dict)
    births = receipt.get("environment_owned_processes")
    groups = receipt.get("managed_owned_groups")
    require(
        isinstance(births, dict)
        and isinstance(groups, list)
        and status.get("schema_version") == 1
        and not isinstance(status.get("schema_version"), bool)
        and status.get("worker") in STAGES
        and status.get("phase") == "stopped"
        and isinstance(status.get("exit_code"), int)
        and not isinstance(status.get("exit_code"), bool)
        and status["exit_code"] not in {0, 143}
        and identity.get("pid") == trigger
        and identity.get("monitor_pid") == owner["pid"]
        and identity.get("monitor_start_ticks") == owner["start_ticks"]
        and all(
            identity.get(key) == owner[key] for key in ("boot", "host", "pid_namespace")
        )
        and str(trigger) in births
        and births.get(str(trigger)) == identity.get("start_ticks")
        and str(supervisor) in births
        and supervisor in groups
        and identity.get("session") in groups,
        "Failed worker does not bind the original monitored launch and birth inventory.",
    )
    assert isinstance(births, dict)
    started = _number(launch["started_monotonic_s"])
    decisive = _number(decision["monotonic_s"])
    cleanup = _number(receipt.get("cleanup_confirmed_monotonic_s"))
    elapsed = _number(receipt.get("elapsed_seconds"))
    require(
        started
        <= _number(status.get("process_started_monotonic_s"))
        <= _number(status.get("job_started_monotonic_s"))
        <= _number(status.get("heartbeat_monotonic_s"))
        <= decisive
        <= cleanup
        <= started + elapsed
        <= time.monotonic()
        and math.isclose(
            _number(receipt["budget_elapsed_seconds"]),
            _number(launch["consumed_seconds"]) + elapsed,
            rel_tol=0,
            abs_tol=1e-7,
        ),
        "Failed worker decision, shutdown and consumed clocks conflict.",
    )
    # The monitor recorded these births from the inherited launch environment,
    # independently of worker status. A reused PID is not the former process.
    for pid, ticks in births.items():
        require(
            isinstance(pid, str)
            and re.fullmatch(r"[1-9][0-9]*", pid) is not None
            and int(pid) > 1
            and isinstance(ticks, str)
            and re.fullmatch(r"[1-9][0-9]*", ticks) is not None,
            "Invalid native process birth inventory.",
        )
        actual = read_process_identity(int(pid))
        require(
            actual is None or actual[2] != ticks,
            "An original failed launch process remains active.",
        )


def _failed_accounting(
    paths: MorpionBootstrapPaths,
    data: dict[str, Any],
    record: dict[str, Any],
    reader: Metadata,
    *,
    closing: bool = False,
) -> None:
    """Authenticate factual failure accounting, never scientific recoverability."""
    launch = _read(paths, data["active"], reader)
    require(
        record["outcome"] == "FAILED"
        and record["launch"] == data["active"]
        and record["native_session"] == launch["native_session"]
        and record["enrollment_id"] == data["enrollment_id"]
        and record["selected_root_sha256"] == reader.digest(paths.run_state_path),
        "Failed accounting differs from its launch or selected root.",
    )
    receipt, decision = _native(paths, record, reader, failed_accounting=True)
    same_boot = _same_scope(launch["owner"], closed=not closing)
    usage = reader.read(paths.work_dir / "resource_monitor/usage.json")
    consumed = _number(record["consumed_seconds"])
    cleanup = _number(receipt["cleanup_confirmed_monotonic_s"])
    # Compare in the monitor's cumulative-budget domain with its exact operation
    # order. Reconstructing an absolute clock can round beyond either endpoint.
    started = launch["started_monotonic_s"]
    previous = launch["consumed_seconds"]
    require(
        usage == record["usage"]
        and usage["session"] == launch["native_session"]
        and usage["reason"] == receipt["reason"]
        and usage["elapsed_seconds"] == consumed >= data["consumed_seconds"]
        and math.isclose(
            _number(receipt["elapsed_seconds"]),
            consumed - launch["consumed_seconds"],
            rel_tol=0,
            abs_tol=1e-7,
        )
        and _number(decision["monotonic_s"]) <= cleanup
        and previous + cleanup - started <= consumed
        and (not same_boot or consumed <= previous + time.monotonic() - started)
        and receipt.get("shutdown_confirmed") is True
        and receipt.get("admission_closed") is True
        and isinstance(receipt.get("supervisor_exit_code"), int)
        and not isinstance(receipt["supervisor_exit_code"], bool),
        "Failed accounting has uncertain shutdown or consumed credit.",
    )
    # Forced reaping is a factual FAILED endpoint, never a clean close. Recheck
    # kernel identities independently; no upper credit bound can hide an overrun.
    _quiescent(launch, receipt, closing=closing, failed_accounting=True)
    from .persistent_worker_state import read_process_identity

    identities = receipt.get("environment_owned_processes")
    require(
        isinstance(identities, dict), "Missing failed process-disposition evidence."
    )
    assert isinstance(identities, dict)
    for pid, ticks in identities.items():
        require(
            isinstance(pid, str)
            and pid.isdecimal()
            and int(pid) > 1
            and isinstance(ticks, str)
            and ticks.isdecimal(),
            "Invalid failed process identity.",
        )
        actual = read_process_identity(int(pid)) if same_boot else None
        require(actual is None or actual[2] != ticks, "A failed native worker remains.")
    live_path = paths.pipeline_dir / "live_checkpoint_v1/live.json"
    live_digest = reader.digest(live_path) if live_path.exists() else None
    require(live_digest == record["live_sha256"], "Failed live evidence changed.")
    if live_digest is not None:
        live = reader.read(live_path)
        for worker in live["workers"].values():
            identity = worker["identity"]
            require(
                identity["monitor_pid"] == launch["owner"]["pid"]
                and identity["monitor_start_ticks"] == launch["owner"]["start_ticks"],
                "Failed live worker belongs to another monitor.",
            )
            actual = read_process_identity(identity["pid"]) if same_boot else None
            require(
                actual is None or actual[2] != identity["start_ticks"],
                "A failed live worker remains active.",
            )


def finalize_failed_session_owned(paths: MorpionBootstrapPaths) -> None:
    """Seal native failure facts without publishing or modifying a scientific root.

    The unresolved launch remains a scientific fence. This deterministic immutable
    record may finish accounting even when the final cut or positive close failed.
    """
    from .config import load_bootstrap_config

    with growth_receipt_ownership(paths, create=False):
        state = load_bootstrap_run_state(paths.run_state_path)
        data = validate(
            paths, load_bootstrap_config(paths.bootstrap_config_path), state
        )
        require(
            data is not None and data["active"] is not None, "No failed active launch."
        )
        assert data is not None and isinstance(data["active"], dict)
        reader = _reader()
        launch = _read(paths, data["active"], reader)
        require(
            launch["owner"] == _local_identity(),
            "Failure belongs to another native owner.",
        )
        identifier = launch["native_session"]
        monitor = paths.work_dir / "resource_monitor"
        receipt = reader.read(monitor / f"session_{identifier}.json")
        live_path = paths.pipeline_dir / "live_checkpoint_v1/live.json"
        record = {
            "outcome": "FAILED",
            "enrollment_id": data["enrollment_id"],
            "launch": data["active"],
            "native_session": identifier,
            "consumed_seconds": receipt["budget_elapsed_seconds"],
            "reason": receipt["reason"],
            "usage": reader.read(monitor / "usage.json"),
            "native_sha256": {
                kind: reader.digest(monitor / f"{kind}_{identifier}.json")
                for kind in ("decision", "session")
            },
            "selected_root_sha256": reader.digest(paths.run_state_path),
            "live_sha256": reader.digest(live_path) if live_path.exists() else None,
        }
        _failed_accounting(paths, data, record, reader, closing=True)
        _put(paths, "failed-" + identifier, record)


def failed_live_endpoint(
    paths: MorpionBootstrapPaths,
    config: MorpionBootstrapConfig,
    state: MorpionBootstrapRunState,
) -> dict[str, Any]:
    """Prove a failed endpoint's termination/credit without inventing clean success."""
    data = validate(paths, config, state)
    require(data is not None and data["active"] is not None, "No failed active launch.")
    assert data is not None and isinstance(data["active"], dict)
    reader = _reader()
    launch = _read(paths, data["active"], reader)
    identifier = launch["native_session"]
    monitor = paths.work_dir / "resource_monitor"
    receipt = reader.read(monitor / f"session_{identifier}.json")
    usage = reader.read(monitor / "usage.json")
    close: dict[str, Any] = {
        "launch": data["active"],
        "native_session": identifier,
        "native_sha256": {
            kind: reader.digest(monitor / f"{kind}_{identifier}.json")
            for kind in ("decision", "session")
        },
        "consumed_seconds": receipt["budget_elapsed_seconds"],
        "reason": receipt["reason"],
        "usage": usage,
    }
    reboot = receipt["reason"] == "operator_SIGTERM"
    receipt, decision = _native(paths, close, reader, reboot_recovery=reboot)
    require(
        (
            reboot
            or (
                receipt["reason"] == "persistent_worker_failed"
                and receipt.get("shutdown_confirmed") is True
                and receipt.get("admission_closed") is True
                and receipt.get("forced_group_cleanup") is False
                and receipt.get("shutdown_grace_expired") is False
                and isinstance(receipt.get("supervisor_exit_code"), int)
                and not isinstance(receipt.get("supervisor_exit_code"), bool)
                and receipt["supervisor_exit_code"] in {1, 143}
                and bool(decision.get("worker_failures"))
                and decision.get("control_failure") is None
            )
        )
        and usage["session"] == identifier
        and usage["reason"] == receipt["reason"]
        and usage["elapsed_seconds"] == close["consumed_seconds"]
        and math.isfinite(close["consumed_seconds"])
        and data["consumed_seconds"]
        <= close["consumed_seconds"]
        < data["authorized_seconds"],
        "Failed worker endpoint has uncertain shutdown or consumed credit.",
    )
    if reboot:
        close["reboot_recovery"] = {
            "prior_boot": launch["owner"]["boot"],
            "recovery_boot": _local_identity()["boot"],
        }
    else:
        if receipt["supervisor_exit_code"] == 143:
            _failed_worker_before_shutdown(launch, receipt)
        _quiescent(launch, receipt)
    from .generation_publication_io import read_object

    failed = paths.pipeline_dir / "live_checkpoint_v1/live.json"
    if failed.exists():
        from .persistent_worker_state import read_process_identity

        live = read_object(failed)
        require(reboot or live["phase"] == "FAILED", "Live authority is not failed.")
        for worker in live["workers"].values():
            identity = worker["identity"]
            if reboot:
                require(
                    all(
                        identity[k] == launch["owner"][k]
                        for k in ("boot", "host", "pid_namespace")
                    ),
                    "Live worker does not belong to the terminated boot.",
                )
                continue
            actual = read_process_identity(identity["pid"])
            require(
                actual is None or actual[2] != identity["start_ticks"],
                "A failed live worker remains active.",
            )
    return {"data": data, "launch": launch, "close": close}


def inspect(
    paths: MorpionBootstrapPaths,
    config: MorpionBootstrapConfig,
    state: MorpionBootstrapRunState,
    reader: Metadata | None = None,
) -> dict[str, Any] | None:
    """Return bounded native-accounting status without reserving authority."""
    reader = reader or _reader()
    data = validate(paths, config, state, reader)
    if data is None:
        return None
    monitor = paths.work_dir / "resource_monitor"
    last, endpoint = (data["sessions"][-1] if data["sessions"] else None), None
    if last is not None:
        close = _read(paths, last, reader)
        receipt, decision = _native(paths, close, reader)
        _quiescent(_read(paths, close["launch"], reader), receipt)
        endpoint = {
            "session": close["native_session"],
            "reason": close["reason"],
            "decision": decision,
            "cleanup_elapsed_seconds": close["consumed_seconds"],
        }
    if data["active"] is not None:
        launch = _read(paths, data["active"], reader)
        failed_path = _record_path(paths, "failed-" + launch["native_session"])
        if failed_path.exists():
            failed = reader.read(failed_path)
            _failed_accounting(paths, data, failed, reader)
            return {
                **data,
                "status": "blocked/uncertain",
                "accounting_status": "FAILED",
                "committed_consumed_seconds": data["consumed_seconds"],
                "consumed_seconds": failed["consumed_seconds"],
                "failed_endpoint": failed,
                "last_endpoint": endpoint,
                "launch": launch,
                "pending_native_decision": reader.read(
                    monitor / f"decision_{launch['native_session']}.json"
                ),
            }
        status = "running" if _owner_running(launch["owner"]) else "blocked/uncertain"
        close_path = _record_path(paths, "close-" + launch["native_session"])
        if close_path.exists():
            close = reader.read(close_path)
            require(
                close["validated"] is True
                and close["launch"] == data["active"]
                and close["previous_close"] == launch["previous_close"],
                "Interrupted close linkage differs.",
            )
            receipt, _ = _native(paths, close, reader)
            _quiescent(launch, receipt)
            status = "accounting-finalization-required"
        decision_path = monitor / f"decision_{launch['native_session']}.json"
        pending = reader.read(decision_path) if decision_path.is_file() else None
        return {
            **data,
            "status": status,
            "last_endpoint": endpoint,
            "launch": launch,
            "pending_native_decision": pending,
        }
    # Every attempt must join a positively validated committed close. Sidecars share IDs.
    expected = {_read(paths, ref, reader)["native_session"] for ref in data["sessions"]}
    if monitor.exists():
        from .lifecycle_metadata import entries as _entries

        observed = {
            p.name.removeprefix("session_").split(".", 1)[0]
            for p in _entries(monitor, MAX_SESSIONS * 4 + 16)
            if p.name.startswith("session_")
        }
        decisions = {
            p.stem.removeprefix("decision_")
            for p in _entries(monitor, MAX_SESSIONS * 4 + 16)
            if p.name.startswith("decision_") and p.suffix == ".json"
        }
        require(
            observed == decisions == expected,
            "Incomplete/unreferenced managed native attempt.",
        )
    if last is not None:
        usage = reader.read(monitor / "usage.json")
        close = _read(paths, last, reader)
        require(usage == close["usage"], "Managed finalized usage differs.")
    else:
        from .live_continuation_origin import read_origin

        origin = read_origin(paths, state)
        if origin is None:
            require(
                not (monitor / "usage.json").exists(),
                "Unmanaged usage cannot enroll in managed time.",
            )
        else:
            require(
                reader.read(monitor / "usage.json")
                == {
                    "elapsed_seconds": origin["credit"]["charged_seconds"],
                    "live_continuation": data["live_continuation"],
                },
                "Continuation initial accounting changed.",
            )
    remaining = max(0.0, data["authorized_seconds"] - data["consumed_seconds"])
    status = (
        "scientific-terminal"
        if state.metadata.get("experiment_termination") is not None
        else "ready"
        if remaining >= 1
        else "clean-time-ended"
    )
    if (
        status != "scientific-terminal"
        and endpoint is not None
        and endpoint["reason"] not in TIME_ENDS | {"supervisor_exit", "operator_pause"}
    ):
        status = "blocked/uncertain"
    if (
        status == "ready"
        and endpoint is not None
        and endpoint["reason"] == "operator_pause"
    ):
        status = "paused"
    if (
        status not in {"blocked/uncertain", "scientific-terminal"}
        and data["grants"]
        and _read(paths, data["grants"][-1], reader)["previous_close"] == last
    ):
        status = "admitted-not-launched"
    return {**data, "status": status, "last_endpoint": endpoint}


def latest_request(
    paths: MorpionBootstrapPaths,
    summary: dict[str, Any],
    reader: Metadata | None = None,
) -> dict[str, Any]:
    """Resolve the current admitted request from its committed reference."""
    require(bool(summary["grants"]), "Missing committed time request.")
    return _read(paths, summary["grants"][-1], reader or _reader())


def request_has_closed_successor(
    summary: dict[str, Any], grant: dict[str, Any]
) -> bool:
    """Report whether a request already produced a closed native session."""
    predecessor = grant["previous_close"]
    sessions: list[dict[str, Any]] = summary["sessions"]
    require(predecessor in sessions, "Managed request predecessor is missing.")
    return len(sessions) > sessions.index(predecessor) + 1


def plan_additional_time(
    paths: MorpionBootstrapPaths,
    summary: dict[str, Any] | None,
    seconds: int,
    request_id: str | None = None,
) -> tuple[AdditionalTimeRequest, bool]:
    """Bind a finite intent to one exact prior clean stop; duplicate IDs add nothing."""
    require(
        summary is not None,
        "Additional time requires fresh managed enrollment; no historical adoption.",
    )
    assert summary is not None
    require(
        _integer(seconds, 43200) >= 1, "Additional time must be in 1..43200 seconds."
    )
    require(
        summary["status"]
        not in {
            "blocked/uncertain",
            "accounting-finalization-required",
            "scientific-terminal",
        },
        "Managed run is blocked/uncertain or scientifically terminal.",
    )
    predecessor = summary["sessions"][-1] if summary["sessions"] else None
    identifier = request_id or object_digest({
        "enrollment": summary["enrollment_id"],
        "previous_close": predecessor,
        "action": "add-time",
    })
    require(
        bool(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", identifier)),
        "Request ID must contain 1..64 ASCII letters, digits, underscore or hyphen.",
    )
    for ref in summary["grants"]:
        grant = _read(paths, ref, _reader())
        if grant["request_id"] == identifier:
            require(
                grant["seconds"] == seconds,
                "Conflicting reuse of additional-time request ID.",
            )
            return AdditionalTimeRequest(
                seconds, identifier, grant["previous_close"]
            ), True
    require(len(summary["grants"]) < MAX_GRANTS, "Managed grant bound exceeded.")
    endpoint = summary["last_endpoint"]
    require(
        endpoint is not None
        and endpoint["reason"] in TIME_ENDS
        and summary["authorized_seconds"] - summary["consumed_seconds"] < 1,
        "Additional time requires a confirmed clean spent time endpoint.",
    )
    require(
        summary["authorized_seconds"] + seconds - summary["consumed_seconds"] >= 1,
        "Grant cannot cover overshoot plus one second; increase the explicit increment.",
    )
    return AdditionalTimeRequest(seconds, identifier, predecessor), False


def _anchor(state: MorpionBootstrapRunState) -> dict[str, Any]:
    records = publication_records(state.metadata)
    return {
        "head": {k: records[-1][k] for k in ("id", "descriptor_sha256")},
        "accepted_refs_sha256": object_digest([
            {k: r[k] for k in ("id", "accepted_dataset", "accepted_training") if k in r}
            for r in records
        ]),
    }


def admit_additional_time_owned(
    paths: MorpionBootstrapPaths,
    config: MorpionBootstrapConfig,
    state: MorpionBootstrapRunState,
    request: AdditionalTimeRequest | None,
) -> tuple[MorpionBootstrapRunState, bool]:
    """Commit one grant under existing owners; return false for an already spent request."""
    summary = inspect(paths, config, state)
    require(
        summary is not None
        and summary["status"] not in {"blocked/uncertain", "scientific-terminal"},
        "Managed work is blocked/uncertain or terminal.",
    )
    assert summary is not None
    if request is None:
        return state, summary["authorized_seconds"] - summary["consumed_seconds"] >= 1
    checked, duplicate = plan_additional_time(
        paths, summary, request.seconds, request.request_id
    )
    require(
        checked == request,
        "Additional-time predecessor changed before admission; preview again.",
    )
    if duplicate:
        # Old requests never launch work belonging to a later grant.
        latest = _read(paths, summary["grants"][-1], _reader())
        return state, (
            latest["request_id"] == request.request_id
            and not request_has_closed_successor(summary, latest)
            and summary["authorized_seconds"] - summary["consumed_seconds"] >= 1
        )
    data = {k: summary[k] for k in state.metadata[KEY]}
    value = {
        "enrollment_id": data["enrollment_id"],
        "request_id": request.request_id,
        "seconds": request.seconds,
        "previous_close": request.predecessor,
        "previous_authorized": data["authorized_seconds"],
        "consumed_seconds": data["consumed_seconds"],
        "authorized_seconds": data["authorized_seconds"] + request.seconds,
        **_anchor(state),
    }
    ref = _put(paths, "grant-" + object_digest(request.request_id), value)
    return _commit(
        paths,
        state,
        {
            **data,
            "grants": [*data["grants"], ref],
            "authorized_seconds": value["authorized_seconds"],
        },
    ), True


def begin_owned(
    paths: MorpionBootstrapPaths,
    config: MorpionBootstrapConfig,
    identifier: str,
    started: float,
    supervisor_limit: int,
    *,
    operational_deadlines: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Durably reserve one launch before spawn, under monitor then Growth ownership."""
    with growth_receipt_ownership(paths, create=False):
        state = load_bootstrap_run_state(paths.run_state_path)
        data = validate(paths, config, state)
        require(
            data is not None
            and data["active"] is None
            and len(data["sessions"]) < MAX_SESSIONS,
            "Managed launch is active/uncertain or history full.",
        )
        assert data is not None
        require(_number(started) <= time.monotonic(), "Future managed launch clock.")
        value = {
            "enrollment_id": data["enrollment_id"],
            "native_session": identifier,
            "owner": _local_identity(),
            "pause_supported": True,
            "started_monotonic_s": started,
            "authorized_seconds": data["authorized_seconds"],
            "consumed_seconds": data["consumed_seconds"],
            "previous_close": data["sessions"][-1] if data["sessions"] else None,
            "supervisor_limit_seconds": supervisor_limit,
            **(
                {"operational_deadlines": operational_deadlines}
                if operational_deadlines is not None
                else {}
            ),
            **_anchor(state),
        }
        ref = _put(paths, "launch-" + identifier, value)
        # Deferred runtime import: both modules are initialized before this call.
        from .continuous_lifecycle import resume_owned  # pylint: disable=cyclic-import

        if state.metadata.get("live_checkpoint_v1", {}).get("mode") != "live":
            state = resume_owned(paths, state)
        _commit(paths, state, {**data, "active": ref})
        return {
            "enrollment_id": data["enrollment_id"],
            "launch": ref,
            "authorized_seconds": data["authorized_seconds"],
        }


def finalize_managed_session_owned(
    paths: MorpionBootstrapPaths, config: MorpionBootstrapConfig, identifier: str
) -> None:
    """Publish positive completion only AFTER every native success/failure check passed."""
    with growth_receipt_ownership(paths, create=False):
        state = load_bootstrap_run_state(paths.run_state_path)
        data = validate(paths, config, state)
        require(
            data is not None and data["active"] is not None,
            "Missing managed launch during close.",
        )
        assert data is not None and isinstance(data["active"], dict)
        reader = _reader()
        launch = _read(paths, data["active"], reader)
        require(
            launch["native_session"] == identifier
            and launch["owner"] == _local_identity(),
            "Managed close belongs to another native owner.",
        )
        monitor = paths.work_dir / "resource_monitor"
        receipt = reader.read(monitor / f"session_{identifier}.json")
        decision = reader.read(monitor / f"decision_{identifier}.json")
        usage = reader.read(monitor / "usage.json")
        require(
            receipt["reason"] == decision["reason"] == usage["reason"]
            and receipt["decision"] == decision
            and usage["session"] == identifier
            and receipt["budget_elapsed_seconds"] == usage["elapsed_seconds"]
            and receipt["shutdown_confirmed"] is True
            and receipt["forced_group_cleanup"] is False
            and receipt["shutdown_grace_expired"] is False
            and isinstance(receipt["supervisor_exit_code"], int)
            and not isinstance(receipt["supervisor_exit_code"], bool)
            and receipt["supervisor_exit_code"] in (0, 143)
            and decision["worker_failures"] == []
            and decision["control_failure"] is None,
            "Managed native completion is not clean.",
        )
        if decision["reason"] == "operator_pause":
            link = {
                "enrollment_id": data["enrollment_id"],
                "launch": data["active"],
                "authorized_seconds": data["authorized_seconds"],
            }
            require(
                decision.get("pause_request") is not None
                and decision["pause_request"] == pending_pause(paths, link)
                and receipt.get("admission_closed") is True,
                "Pause lacks its authenticated managed request.",
            )
        _quiescent(launch, receipt, closing=True)
        from .prepared_dataset_storage import settle_owned

        live = state.metadata.get("live_checkpoint_v1", {}).get("mode") == "live"
        if not live:
            state = settle_owned(paths, state)
        # Deferred runtime import: both modules are initialized before this call.
        from .continuous_lifecycle import suspend_owned  # pylint: disable=cyclic-import

        if not live:
            state = suspend_owned(paths, state)
        consumed = _number(usage["elapsed_seconds"])
        require(
            data["consumed_seconds"]
            <= _number(decision["budget_elapsed_seconds"])
            <= consumed,
            "Managed clock moved backward.",
        )
        if decision["reason"] == "maximum_elapsed_time":
            require(
                decision["budget_elapsed_seconds"] >= data["authorized_seconds"],
                "Native elapsed endpoint predates its admitted deadline.",
            )
        if decision["reason"] == "supervisor_deadline":
            require(
                isinstance(decision.get("supervisor_shutdown"), dict),
                "Missing authenticated early supervisor deadline.",
            )
        close = {
            "enrollment_id": data["enrollment_id"],
            "launch": data["active"],
            "native_session": identifier,
            "previous_close": launch["previous_close"],
            "consumed_seconds": consumed,
            "reason": decision["reason"],
            "validated": True,
            "usage": usage,
            "native_sha256": {
                kind: reader.digest(monitor / f"{kind}_{identifier}.json")
                for kind in ("decision", "session")
            },
            **_anchor(state),
        }
        ref = _put(paths, "close-" + identifier, close)
        _commit(
            paths,
            state,
            {
                **data,
                "sessions": [*data["sessions"], ref],
                "consumed_seconds": consumed,
                "active": None,
            },
        )


def recover_close_owned(
    paths: MorpionBootstrapPaths, config: MorpionBootstrapConfig
) -> None:
    """Finish only a positively validated close whose final root commit was interrupted."""
    with growth_receipt_ownership(paths, create=False):
        state = load_bootstrap_run_state(paths.run_state_path)
        data = validate(paths, config, state)
        if data is None or data["active"] is None:
            return
        reader = _reader()
        launch = _read(paths, data["active"], reader)
        path = _record_path(paths, "close-" + launch["native_session"])
        require(
            path.is_file(),
            "Managed launch has no positively validated close; explicit recovery required.",
        )
        close = reader.read(path)
        ref = {
            "id": "close-" + launch["native_session"],
            "sha256": object_digest(close),
        }
        require(
            close["validated"] is True
            and close["launch"] == data["active"]
            and close["previous_close"] == launch["previous_close"]
            and _anchor(state)
            == {k: close[k] for k in ("head", "accepted_refs_sha256")},
            "Interrupted managed close differs from authority.",
        )
        receipt, _ = _native(paths, close, reader)
        _quiescent(launch, receipt)
        require(
            close["usage"]
            == reader.read(paths.work_dir / "resource_monitor/usage.json")
            and _number(close["consumed_seconds"]) >= data["consumed_seconds"],
            "Incomplete managed close usage.",
        )
        # Deferred runtime import: both modules are initialized before this call.
        from .continuous_lifecycle import suspend_owned  # pylint: disable=cyclic-import

        if state.metadata.get("live_checkpoint_v1", {}).get("mode") != "live":
            state = suspend_owned(paths, state)
        _commit(
            paths,
            state,
            {
                **data,
                "sessions": [*data["sessions"], ref],
                "consumed_seconds": close["consumed_seconds"],
                "active": None,
            },
        )


class ManagedScientificTerminationError(GenerationPublicationError):
    """Authenticated terminal work refusal; never permission for scientific work."""


def validate_scientific_termination(
    paths: MorpionBootstrapPaths,
    config: MorpionBootstrapConfig,
    state: MorpionBootstrapRunState,
) -> None:
    """Authenticate a terminal snapshot against its immutable Growth seal.

    This metadata-only observation authorizes waiting, never admission or takeover.
    Old unsealed terminal workspaces are not adopted or repaired.
    """
    terminal = state.metadata.get("experiment_termination")
    require(isinstance(terminal, dict), "Missing scientific termination.")
    assert isinstance(terminal, dict)
    if state.metadata.get("live_checkpoint_v1", {}).get("mode") == "live":
        from .live_source import KEY as LIVE
        from .worker_result_io import (
            CUT,
            ORIGINS,
            check_declared_closure,
            scientific_identity,
        )

        check_declared_closure(paths, state)
        assert state.latest_runtime_checkpoint_path is not None
        checkpoint = inside(paths.work_dir, state.latest_runtime_checkpoint_path)
        sidecar_path = inside(
            paths.work_dir, paths.relative_to_work_dir(checkpoint.parent / ORIGINS)
        )
        require(
            paths.relative_to_work_dir(sidecar_path)
            in {ref["path"] for ref in state.metadata[LIVE]["closure"]},
            "Terminal cut has no authenticated origin sidecar.",
        )
        sidecar = json.loads(sidecar_path.read_bytes())
        policy = config.metadata["continual_learning"]
        require(isinstance(policy, dict), "Missing terminal learning policy.")
        assert isinstance(policy, dict)
        payload = sidecar["origins"]
        require(
            sidecar["contract"] == CUT
            and sidecar["scientific_sha256"] == scientific_identity(state)
            and payload["checkpoint_sha256"] == artifact_digest(checkpoint)
            and payload["next_generation"] == state.generation + 1
            and len(payload["creation"]) == state.tree_size_at_last_save
            and set(terminal)
            == {
                "reason",
                "maximum_unique_nodes",
                "committed_unique_nodes",
                "timestamp_utc",
            }
            and terminal["reason"]
            in {
                "maximum_unique_nodes",
                "next_complete_expansion_exceeds_unique_node_budget",
            }
            and _integer(terminal["maximum_unique_nodes"], 2**53 - 1)
            == policy["max_tree_nodes"]
            and 0
            < _integer(
                terminal["committed_unique_nodes"], terminal["maximum_unique_nodes"]
            )
            == state.tree_size_at_last_save
            and isinstance(terminal["timestamp_utc"], str)
            and bool(terminal["timestamp_utc"]),
            "Unauthenticated live scientific termination.",
        )
        return
    head = publication_records(state.metadata)[-1]
    reader = _reader()
    seal = inside(paths.work_dir, head["descriptor_path"])
    sealed = reader.data(seal)
    require(
        hashlib.sha256(sealed).hexdigest() == head["descriptor_sha256"],
        "Terminal publication seal changed.",
    )
    descriptor = json.loads(sealed)
    policy = config.metadata["continual_learning"]
    require(isinstance(policy, dict), "Missing terminal learning policy.")
    assert isinstance(policy, dict)
    require(
        descriptor.get("experiment_termination") == terminal
        and descriptor["id"] == head["id"]
        and descriptor["generation"] == head["generation"] == state.generation
        and head["checkpoint_path"] == state.latest_runtime_checkpoint_path
        and head["tree_snapshot_path"] == state.latest_tree_snapshot_path
        and descriptor["bootstrap_config_hash"]
        == state.metadata["bootstrap_config_hash"]
        and set(terminal)
        == {"reason", "maximum_unique_nodes", "committed_unique_nodes", "timestamp_utc"}
        and terminal["reason"]
        in {
            "maximum_unique_nodes",
            "next_complete_expansion_exceeds_unique_node_budget",
        }
        and _integer(terminal["maximum_unique_nodes"], 2**53 - 1)
        == policy["max_tree_nodes"]
        and 0
        < _integer(terminal["committed_unique_nodes"], terminal["maximum_unique_nodes"])
        == state.tree_size_at_last_save
        and isinstance(terminal["timestamp_utc"], str)
        and bool(terminal["timestamp_utc"]),
        "Unauthenticated scientific termination.",
    )


def require_managed_execution(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState | None = None
) -> None:
    """Fence managed writers with the actual live monitor ancestry and active launch."""
    from .config import load_bootstrap_config

    if not paths.bootstrap_config_path.is_file():
        return
    config = load_bootstrap_config(paths.bootstrap_config_path)
    if KEY not in config.metadata and (state is None or KEY not in state.metadata):
        return
    state = state or load_bootstrap_run_state(paths.run_state_path)
    data = validate(paths, config, state)
    require(
        data is not None and data["active"] is not None,
        "Managed scientific work requires an active nonterminal native session.",
    )
    assert data is not None and isinstance(data["active"], dict)
    from .persistent_worker_state import monitored_identity

    identity = monitored_identity()
    launch = _read(paths, data["active"], _reader())
    owner = launch["owner"]
    _same_scope(owner)
    require(
        identity["monitor_pid"] == owner["pid"]
        and identity["monitor_start_ticks"] == owner["start_ticks"]
        and os.environ.get("MORPION_RESOURCE_MONITOR_SESSION")
        == launch["native_session"],
        "Managed writer does not belong to the active native session.",
    )
    if state.metadata.get("experiment_termination") is not None:
        validate_scientific_termination(paths, config, state)
        message = (
            "Managed scientific work requires an active nonterminal native session."
        )
        raise ManagedScientificTerminationError(message)


def status_summary(paths: MorpionBootstrapPaths) -> dict[str, Any] | None:
    """Read normal managed status; never associate or alter an experiment wrapper."""
    from .config import bootstrap_config_from_dict
    from .run_state import _run_state_from_dict

    reader = _reader()
    if not paths.bootstrap_config_path.is_file():
        return None
    try:
        config = bootstrap_config_from_dict(reader.read(paths.bootstrap_config_path))
        state = _run_state_from_dict(reader.read(paths.run_state_path))
        if KEY not in config.metadata and KEY not in state.metadata:
            return None
        summary = inspect(paths, config, state, reader)
        assert summary is not None
        if (
            summary["active"] is not None
            and summary["status"] == "blocked/uncertain"
            and summary.get("accounting_status") != "FAILED"
        ):
            import fcntl

            launch = summary["launch"]
            owner = launch["owner"]
            _same_scope(owner)
            proc = Path(f"/proc/{owner['pid']}/stat")
            if (
                proc.exists()
                and proc.read_text(encoding="utf-8").rsplit(") ", 1)[1].split()[19]
                == owner["start_ticks"]
            ):
                with (paths.work_dir / "resource_monitor/owner.lock").open(
                    "rb"
                ) as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pending = summary.get("pending_native_decision")
                        summary["status"] = (
                            "running"
                            if pending is None
                            else "blocked/uncertain"
                            if pending.get("worker_failures")
                            or pending.get("control_failure")
                            else "stopping"
                        )
                    else:
                        fcntl.flock(lock, fcntl.LOCK_UN)
        summary["remaining_seconds"] = max(
            0.0, summary["authorized_seconds"] - summary["consumed_seconds"]
        )
        summary["accounting"] = (
            "authenticated FAILED native usage; scientific recovery remains fenced"
            if summary.get("accounting_status") == "FAILED"
            else "unfinalized native attempt; prior committed usage only"
            if summary["active"] is not None
            else "finalized native usage; live work is not refunded or finalized here"
        )
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {"status": "blocked/uncertain", "error": str(exc)}
    return summary


def load_recovery_owned(
    paths: MorpionBootstrapPaths,
    config: MorpionBootstrapConfig,
    *,
    validate_scientific: Callable[[MorpionBootstrapRunState], None],
    expected_root_sha256: str | None = None,
) -> tuple[MorpionBootstrapRunState, float]:
    """Return the checked durable cut and proven credit, without changing either.

    ``validate_scientific`` must check the actual graph, every candidate's matching
    Adam/parents, datasets, queue/cursor, RNG and scheduling dependencies. It must
    reject omitted semantic dependencies, not merely trust the declared list.
    Caller remains responsible for all-participant fencing and restoring this
    entire returned closure before new admission. Uncertain accounting refuses.
    """
    from .run_state import _run_state_from_dict
    from .worker_result_io import check_declared_closure

    root = inside(paths.work_dir, paths.relative_to_work_dir(paths.run_state_path))
    raw = root.read_bytes()
    require(
        expected_root_sha256 is None
        or hashlib.sha256(raw).hexdigest() == expected_root_sha256,
        "Recovery root differs from selected authority.",
    )
    state = _run_state_from_dict(json.loads(raw))
    identity = object_digest(asdict(state))
    fences = check_declared_closure(paths, state)
    validate_scientific(state)
    require(
        object_digest(asdict(state)) == identity,
        "Scientific validator mutated selected recovery state.",
    )
    summary = inspect(paths, config, state)
    require(
        summary is not None
        and summary["status"] in {"ready", "paused", "admitted-not-launched"},
        "Recovery requires proven original remaining credit; explicit recovery required.",
    )
    assert summary is not None
    authorized, consumed = summary["authorized_seconds"], summary["consumed_seconds"]
    require(
        all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
            for value in (authorized, consumed)
        )
        and authorized - consumed >= 1,
        "Original managed credit is invalid or exhausted.",
    )
    require(
        all(artifact_stat_identity(path) == before for path, before in fences.items()),
        "Recovery dependency changed during validation.",
    )
    require(
        object_digest(asdict(state)) == identity, "Recovery accounting mutated state."
    )
    require(root.read_bytes() == raw, "Recovery root changed during validation.")
    return state, float(authorized - consumed)
