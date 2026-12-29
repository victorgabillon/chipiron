"""Bounded session-clock evidence, without recovery or external-parent traversal.

Native managed receipts measure durations but currently carry no paired wall
anchors. They can establish a running-time total, not dates for scientific rows.
"""

import math
import re
from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    object_digest,
    require,
)

from .experiment_clock import ActiveSpan
from .formatting import object_mapping as mapping
from .performance_evidence import MAX_AUTHORITY_BYTES, EvidenceReader
from .performance_timeline import number

if TYPE_CHECKING:
    from pathlib import Path

_MANAGED = "managed_sessions_v1"
_MAX_RUNS = 8
_MAX_SESSIONS = 64


def _managed(state: dict[str, Any]) -> dict[str, Any]:
    return mapping(mapping(state.get("metadata")).get(_MANAGED))


def _record(reader: EvidenceReader, base: Path, ref: dict[str, Any]) -> dict[str, Any]:
    require(
        set(ref) == {"id", "sha256"}
        and isinstance(ref["id"], str)
        and re.fullmatch(r"(?:launch|close)-[0-9]{1,32}", ref["id"]) is not None,
        "Malformed session reference",
    )
    value = reader.read(
        base / "resource_monitor/managed_v1/objects" / ref["id"] / "record.json"
    )
    require(
        bool(value) and object_digest(value) == ref["sha256"], "Session hash mismatch"
    )
    return value


def _parent(
    reader: EvidenceReader, state: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    managed = _managed(state)
    ref = mapping(managed.get("live_continuation"))
    require(
        set(ref) == {"path", "sha256"}
        and isinstance(ref["path"], str)
        and ref["path"].startswith("genesis/live-continuation/"),
        "Missing continuation identity",
    )
    path = reader.root / ref["path"]
    origin = reader.read(path, digest=ref["sha256"])
    request = mapping(origin.get("request"))
    credit = mapping(origin.get("credit"))
    require(
        origin.get("contract") == "failed-live-checkpoint-continuation-v1"
        and origin.get("target") == managed.get("work_dir") == request.get("target")
        and mapping(origin.get("enrollment")).get("enrollment_id")
        == managed.get("enrollment_id")
        and origin.get("config_hash")
        == mapping(state.get("metadata")).get("bootstrap_config_hash")
        and object_digest(request) == origin.get("request_sha256")
        and credit == request.get("credit")
        and origin.get("source_producer") == request.get("source_producer")
        and origin.get("target_producer") == request.get("target_producer"),
        "Continuation binding mismatch",
    )
    amounts = [
        number(credit.get(key))
        for key in (
            "parent_consumed_seconds",
            "charged_seconds",
            "authorized_seconds",
            "remaining_seconds",
        )
    ]
    require(
        all(v is not None and v >= 0 for v in amounts), "Unknown continuation credit"
    )
    consumed, charged, authorized, remaining = cast("list[float]", amounts)
    require(
        consumed <= charged == authorized - remaining, "Invalid continuation credit"
    )
    evidence = origin.get("evidence")
    require(
        isinstance(evidence, list) and 1 <= len(evidence) <= 16,
        "Missing ancestry evidence",
    )
    paths = set()
    assert isinstance(evidence, list)
    for item in evidence:
        require(
            isinstance(item, dict)
            and set(item) == {"path", "sha256"}
            and isinstance(item["path"], str)
            and item["path"] not in paths,
            "Ambiguous ancestry evidence",
        )
        paths.add(item["path"])
        require(
            bool(
                reader.read(
                    reader.root / item["path"],
                    limit=MAX_AUTHORITY_BYTES,
                    digest=item["sha256"],
                )
            ),
            "Missing copied ancestry",
        )
    base = path.parent / "parent"
    endpoint = mapping(request.get("endpoint"))
    session = endpoint.get("native_session")
    launch = mapping(request.get("launch"))
    require(
        isinstance(session, str)
        and re.fullmatch(r"[0-9]{1,32}", session) is not None
        and launch.get("id") == "launch-" + session,
        "Missing parent session identity",
    )
    required = {
        str((base / name).relative_to(reader.root))
        for name in (
            "run_state.json",
            f"resource_monitor/session_{session}.json",
            f"resource_monitor/managed_v1/objects/launch-{session}/record.json",
        )
    }
    require(required <= paths, "Parent clock evidence is not sealed")
    parent = reader.read(
        base / "run_state.json",
        limit=MAX_AUTHORITY_BYTES,
        digest=request.get("parent_root_sha256"),
    )
    require(
        bool(parent)
        and _managed(parent).get("work_dir") == request.get("parent")
        and _managed(parent).get("active") == request.get("launch")
        and _managed(parent).get("authorized_seconds") == authorized
        and endpoint.get("consumed_seconds") == consumed,
        "Parent lineage mismatch",
    )
    return origin, parent, base


def _sessions(
    reader: EvidenceReader, state: dict[str, Any], base: Path, initial: float
) -> tuple[list[dict[str, Any]], float, list[dict[str, Any]]]:
    managed = _managed(state)
    run, enrollment = managed.get("work_dir"), managed.get("enrollment_id")
    require(
        isinstance(run, str)
        and bool(run)
        and isinstance(enrollment, str)
        and bool(enrollment),
        "Missing managed run identity",
    )
    closes = managed.get("sessions")
    require(
        isinstance(closes, list) and len(closes) <= _MAX_SESSIONS,
        "Missing or oversized session chain",
    )
    previous, consumed = None, initial
    segments, events = [], []
    assert isinstance(closes, list)
    refs = [(ref, True) for ref in closes]
    if managed.get("active") is not None:
        refs.append((managed["active"], False))
    for ref, closed in refs:
        if not closed:
            require(
                number(managed.get("consumed_seconds")) == consumed,
                "Saved session prefix accounting differs",
            )
        close = _record(reader, base, ref) if closed else {}
        launch_ref = close.get("launch") if closed else ref
        require(isinstance(launch_ref, dict), "Missing session launch reference")
        assert isinstance(launch_ref, dict)
        launch = _record(reader, base, launch_ref)
        session = launch.get("native_session")
        require(
            isinstance(session, str)
            and re.fullmatch(r"[0-9]{1,32}", session) is not None
            and launch_ref["id"] == "launch-" + session,
            "Invalid native session identity",
        )
        assert isinstance(session, str)
        require(
            launch.get("enrollment_id") == enrollment
            and launch.get("previous_close") == previous
            and number(launch.get("consumed_seconds")) == consumed,
            "Incomplete session prefix",
        )
        if closed:
            require(
                close.get("enrollment_id") == enrollment
                and close.get("validated") is True
                and close.get("previous_close") == previous
                and close.get("native_session") == session,
                "Invalid close chain",
            )
        native = reader.read(
            base / f"resource_monitor/session_{session}.json",
            digest=mapping(close.get("native_sha256")).get("session"),
        )
        elapsed, endpoint = (
            number(native.get("elapsed_seconds")),
            number(native.get("budget_elapsed_seconds")),
        )
        link = mapping(native.get("managed_session"))
        require(
            elapsed is not None
            and elapsed >= 0
            and endpoint is not None
            and math.isclose(endpoint, consumed + elapsed, rel_tol=0, abs_tol=1e-7)
            and link.get("enrollment_id") == enrollment
            and link.get("launch") == launch_ref
            and link.get("authorized_seconds") == launch.get("authorized_seconds")
            and native.get("shutdown_confirmed") is True,
            "Missing or inconsistent final session duration",
        )
        if closed:
            require(
                number(close.get("consumed_seconds")) == endpoint,
                "Close accounting mismatch",
            )
        elapsed, endpoint = cast("float", elapsed), cast("float", endpoint)
        started = number(launch.get("started_monotonic_s"))
        boot = mapping(launch.get("owner")).get("boot")
        require(
            started is not None
            and started >= 0
            and isinstance(boot, str)
            and bool(boot),
            "Missing session clock identity",
        )
        segments.append({
            "key": f"{enrollment}:{session}",
            "run": run,
            "session": session,
            "start": None,
            "end": None,
            "elapsed_seconds": elapsed,
            "incarnation": mapping(
                mapping(state.get("metadata")).get("live_checkpoint_v1")
            ).get("incarnation"),
            "boot": boot,
            "started_monotonic_s": started,
            "reason": native.get("reason"),
            "source": str(base / f"resource_monitor/session_{session}.json"),
            "budget_start_seconds": consumed,
            "authorized_seconds": launch.get("authorized_seconds"),
            # _run_monitored creates the native identity with time.time_ns()
            # just before starting its monotonic clock. This is a display
            # estimate, never an exact paired clock or a scientific timestamp.
            "estimated_start_unix_s": int(session) / 1e9
            if re.fullmatch(r"[0-9]{19}", session)
            and 946684800 <= int(session) / 1e9 <= 4102444800
            else None,
        })
        events.extend(
            _operational_events(reader, state, base, segments[-1], launch, native)
        )
        consumed, previous = endpoint, ref
    require(bool(segments), "No verified session intervals")
    if managed.get("active") is None:
        require(
            number(managed.get("consumed_seconds")) == consumed,
            "Saved closed-session accounting differs",
        )
    return segments, consumed, events


def _operational_events(
    reader: EvidenceReader,
    state: dict[str, Any],
    base: Path,
    segment: dict[str, Any],
    launch: dict[str, Any],
    native: dict[str, Any],
) -> list[dict[str, Any]]:
    """Position current-incarnation operations, never scientific samples or dates.

    Copied ancestors lack a retained live authority, so their durations remain
    available without borrowing this incarnation's clocks or worker identities.
    """
    path = base / "pipeline/live_checkpoint_v1/live.json"
    if base != reader.root or not path.is_file():
        return []
    live = reader.read(path, limit=MAX_AUTHORITY_BYTES)
    incarnation = segment["incarnation"]
    live_state = mapping(live.get("state"))
    owner = mapping(launch.get("owner"))
    workers = mapping(live.get("workers"))
    decision = mapping(native.get("decision"))
    # Native receipt links were authenticated by _sessions. Bind its observed
    # worker identity too; PID reuse and a different boot must never date a cut.
    identities = [
        mapping(mapping(worker).get("identity")) for worker in workers.values()
    ]
    observed = decision.get("workers", [])
    identity_mismatch = (
        not isinstance(incarnation, str)
        or not incarnation
        or live.get("incarnation") != incarnation
        or mapping(mapping(live_state.get("metadata")).get("live_checkpoint_v1")).get(
            "incarnation"
        )
        != incarnation
        or live.get("work_dir") != segment["run"]
        or set(workers)
        != {"growth", "dataset_worker", "training_worker", "reevaluation"}
        or any(
            not owner.get(key)
            for key in ("boot", "host", "pid_namespace", "pid", "start_ticks")
        )
        or any(
            identity.get("boot") != owner["boot"]
            or identity.get("host") != owner["host"]
            or identity.get("pid_namespace") != owner["pid_namespace"]
            or identity.get("monitor_pid") != owner["pid"]
            or identity.get("monitor_start_ticks") != owner["start_ticks"]
            for identity in identities
        )
        or decision.get("managed_session") != native.get("managed_session")
        or not isinstance(observed, list)
        or not any(
            mapping(mapping(item).get("status")).get("identity")
            == mapping(workers["growth"]).get("identity")
            and mapping(item).get("pid")
            == mapping(mapping(workers["growth"]).get("identity")).get("pid")
            for item in observed
        )
    )
    if identity_mismatch:
        return []
    events: list[dict[str, Any]] = []

    def append(label: str, clock: object, source: str) -> None:
        instant = number(clock)
        if instant is None:
            return
        offset = instant - segment["started_monotonic_s"]
        if 0 <= offset <= segment["elapsed_seconds"]:
            events.append({
                "event": label,
                "segment": segment["key"],
                "offset_seconds": offset,
                "time": None,
                "source": source,
                "run": segment["run"],
                "session": segment["session"],
            })

    completed, started = (
        number(live.get("last_cut_completed")),
        number(live.get("last_cut_started")),
    )
    cut_matches = (
        completed is not None
        and started is not None
        and started <= completed
        and state.get("latest_runtime_checkpoint_path") is not None
        and live_state.get("latest_runtime_checkpoint_path")
        == state.get("latest_runtime_checkpoint_path")
        and live_state.get("last_save_unix_s") == state.get("last_save_unix_s")
    )
    if cut_matches:
        append("Checkpoint cut completed (operational)", completed, str(path))
    if live.get("phase") == "FAILED":
        append(
            "Failed cut drain requested (operational)",
            mapping(live.get("barrier")).get("requested"),
            str(path),
        )
    append(
        "Native monitor decision (operational)",
        decision.get("monotonic_s"),
        segment["source"],
    )
    append(
        "Native cleanup confirmed (operational)",
        native.get("cleanup_confirmed_monotonic_s"),
        segment["source"],
    )
    return events


def load_timeline(
    reader: EvidenceReader, origin: dict[str, Any], parent: dict[str, Any]
) -> dict[str, Any]:
    """Retain verified duration evidence and refuse unsupported calendar mapping.

    The caller supplies its authenticated immediate ancestry. Older origins are
    followed only through hashed references copied inside this workspace. An
    unavailable final receipt or prefix remains unknown, never a zero duration.
    """
    reasons: list[str] = []
    runs = []
    state, base = reader.authority, reader.root
    seen = set()
    try:
        for depth in range(_MAX_RUNS):
            managed = _managed(state)
            identity = managed.get("work_dir")
            require(
                isinstance(identity, str) and identity not in seen,
                "Repeated or missing lineage identity",
            )
            seen.add(identity)
            if managed.get("live_continuation"):
                ancestor, older, older_base = _parent(reader, state)
                if depth == 0:
                    require(
                        ancestor == origin and older == parent,
                        "Immediate ancestry changed",
                    )
            else:
                ancestor, older, older_base = {}, {}, base
            runs.append((state, base, ancestor))
            if not ancestor:
                break
            state, base = older, older_base
        else:
            require(False, "Continuation depth exceeds display bound")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        reasons.append(str(exc))
    segments, events, spans = [], [], []
    endpoint = None
    adjustment = 0.0
    sessions = set()
    for state, base, ancestor in reversed(runs):
        credit = mapping(ancestor.get("credit"))
        initial = number(credit.get("charged_seconds")) if ancestor else 0.0
        try:
            require(initial is not None, "Missing initial credit")
            initial = cast("float", initial)
            if ancestor:
                parent_consumed = number(credit.get("parent_consumed_seconds"))
                if endpoint != parent_consumed:
                    reasons.append("Missing ancestral duration prefix")
                require(parent_consumed is not None, "Unknown parent consumption")
                parent_consumed = cast("float", parent_consumed)
                difference = initial - parent_consumed
                adjustment += difference
                events.append({
                    "event": "Continuation credit adjustment, not running time",
                    "seconds": difference,
                    "time": None,
                    "run": _managed(state).get("work_dir"),
                })
            rows, endpoint, operational = _sessions(reader, state, base, initial)
            for row in rows:
                require(row["session"] not in sessions, "Repeated native session")
                sessions.add(row["session"])
                segments.append(row)
                events.append({
                    "event": "Final native session",
                    "segment": row["key"],
                    "time": None,
                    **row,
                })
                if row["elapsed_seconds"] > 0:
                    spans.append(
                        ActiveSpan(
                            row["key"], timedelta(seconds=row["elapsed_seconds"])
                        )
                    )
            events.extend(operational)
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            reasons.append(str(exc))
            endpoint = None
    prefix_complete = bool(segments) and not reasons
    reasons.append(
        "Native session receipts have no paired wall-clock anchors; dated observations cannot be assigned active offsets."
    )
    return {
        "lineage": tuple(
            {"state": state, "base": str(base)}
            for state, base, _ancestor in reversed(runs)
        ),
        "spans": tuple(spans),
        "complete": False,
        "prefix_complete": prefix_complete,
        "reasons": tuple(dict.fromkeys(reasons)),
        "events": tuple(events),
        "segments": tuple(segments),
        "active_seconds": sum(row["elapsed_seconds"] for row in segments)
        if prefix_complete
        else None,
        "accounted_seconds": endpoint if prefix_complete else None,
        "credit_adjustment_seconds": adjustment if prefix_complete else None,
    }
