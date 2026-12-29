"""Read only measured session durations; incomplete history never becomes zero."""

import copy
import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap.dashboard.performance_evidence import (
    EvidenceReader,
)
from chipiron.environments.morpion.bootstrap.dashboard.timeline_reader import (
    load_timeline,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    object_digest,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


def _write(root: Path, name: str, data: dict[str, Any]) -> dict[str, str]:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return {"path": name, "sha256": hashlib.sha256(raw).hexdigest()}


def _run(
    root: Path, prefix: str, session: str, consumed: float, elapsed: float
) -> dict[str, Any]:
    enrollment = "enrollment-" + session
    launch = {
        "enrollment_id": enrollment,
        "native_session": session,
        "previous_close": None,
        "consumed_seconds": consumed,
        "authorized_seconds": 100,
        "started_monotonic_s": 10.0,
        "owner": {"boot": "boot-" + session},
    }
    active = {"id": "launch-" + session, "sha256": object_digest(launch)}
    _write(
        root,
        prefix + f"resource_monitor/managed_v1/objects/launch-{session}/record.json",
        launch,
    )
    native = {
        "elapsed_seconds": elapsed,
        "budget_elapsed_seconds": consumed + elapsed,
        "shutdown_confirmed": True,
        "reason": "persistent_worker_failed",
        "managed_session": {
            "launch": active,
            "enrollment_id": enrollment,
            "authorized_seconds": 100,
        },
    }
    _write(root, prefix + f"resource_monitor/session_{session}.json", native)
    state = {
        "metadata": {
            "bootstrap_config_hash": "science",
            "live_checkpoint_v1": {"incarnation": "incarnation-" + session},
            "managed_sessions_v1": {
                "work_dir": str(root) if not prefix else "/never/open/parent",
                "enrollment_id": enrollment,
                "active": active,
                "sessions": [],
                "authorized_seconds": 100,
                "consumed_seconds": consumed,
            },
        }
    }
    _write(root, prefix + "run_state.json", state)
    return state


def _derived(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    prefix = "genesis/live-continuation/example/"
    parent = _run(root, prefix + "parent/", "1", 0, 29.5)
    state = _run(root, "", "2", 30, 12.25)
    names = [
        "run_state.json",
        "resource_monitor/session_1.json",
        "resource_monitor/managed_v1/objects/launch-1/record.json",
    ]
    evidence = []
    for name in names:
        path = prefix + "parent/" + name
        evidence.append({
            "path": path,
            "sha256": hashlib.sha256((root / path).read_bytes()).hexdigest(),
        })
    credit = {
        "authorized_seconds": 100,
        "charged_seconds": 30,
        "parent_consumed_seconds": 29.5,
        "remaining_seconds": 70,
    }
    request = {
        "parent": "/never/open/parent",
        "target": str(root),
        "credit": credit,
        "launch": parent["metadata"]["managed_sessions_v1"]["active"],
        "parent_root_sha256": evidence[0]["sha256"],
        "endpoint": {"native_session": "1", "consumed_seconds": 29.5},
    }
    origin = {
        "contract": "failed-live-checkpoint-continuation-v1",
        "target": str(root),
        "enrollment": {"enrollment_id": "enrollment-2"},
        "config_hash": "science",
        "request": request,
        "request_sha256": object_digest(request),
        "credit": credit,
        "evidence": evidence,
    }
    ref = _write(root, prefix + "origin.json", origin)
    state["metadata"]["managed_sessions_v1"]["live_continuation"] = ref
    _write(root, "run_state.json", state)
    return origin, parent


def test_duration_prefix_does_not_invent_wall_anchors_or_credit_time(
    tmp_path: Path,
) -> None:
    """Different boots and rounding charges preserve measured elapsed durations."""
    origin, parent = _derived(tmp_path)
    reader = EvidenceReader(tmp_path, [])
    result = load_timeline(reader, origin, parent)
    assert result["prefix_complete"] and not result["complete"]
    assert result["active_seconds"] == 41.75
    assert result["accounted_seconds"] == 42.25
    assert result["credit_adjustment_seconds"] == 0.5
    assert [s.duration.total_seconds() for s in result["spans"]] == [29.5, 12.25]
    assert [s["session"] for s in result["segments"]] == ["1", "2"]
    assert all(s["start"] is None and s["end"] is None for s in result["segments"])
    assert all(s.start is None and s.end is None for s in result["spans"])
    assert load_timeline(reader, origin, parent) == result
    assert not reader.warnings


def test_closed_pause_chain_counts_incremental_sessions_once(tmp_path: Path) -> None:
    """Finalized sessions retain their own elapsed time across a paused boundary."""
    first = _run(tmp_path, "", "1", 0, 10)
    second = _run(tmp_path, "", "2", 10, 4)
    previous = None
    closes = []
    for session, state, total in [("1", first, 10), ("2", second, 14)]:
        managed = state["metadata"]["managed_sessions_v1"]
        launch_path = (
            f"resource_monitor/managed_v1/objects/launch-{session}/record.json"
        )
        launch = json.loads((tmp_path / launch_path).read_text())
        launch.update(enrollment_id="enrollment-1", previous_close=previous)
        _write(tmp_path, launch_path, launch)
        active = {"id": "launch-" + session, "sha256": object_digest(launch)}
        native_path = f"resource_monitor/session_{session}.json"
        native = json.loads((tmp_path / native_path).read_text())
        native["managed_session"].update(launch=active, enrollment_id="enrollment-1")
        native_ref = _write(tmp_path, native_path, native)
        close = {
            "enrollment_id": "enrollment-1",
            "native_session": session,
            "previous_close": previous,
            "launch": active,
            "validated": True,
            "consumed_seconds": total,
            "native_sha256": {"session": native_ref["sha256"]},
        }
        _write(
            tmp_path,
            f"resource_monitor/managed_v1/objects/close-{session}/record.json",
            close,
        )
        previous = {"id": "close-" + session, "sha256": object_digest(close)}
        closes.append(previous)
        managed.update(active=None, enrollment_id="enrollment-1", sessions=closes)
        managed["consumed_seconds"] = total
    _write(tmp_path, "run_state.json", second)
    result = load_timeline(EvidenceReader(tmp_path, []), {}, {})
    assert result["prefix_complete"]
    assert result["active_seconds"] == result["accounted_seconds"] == 14
    assert [s.duration.total_seconds() for s in result["spans"]] == [10, 4]
    assert result["credit_adjustment_seconds"] == 0


@pytest.mark.parametrize("elapsed", [0, None, -1, True])
def test_zero_duration_is_distinct_from_missing_invalid_or_boolean(
    tmp_path: Path, elapsed: Any
) -> None:
    """A true zero survives; unavailable clocks cannot masquerade as an empty run."""
    _run(tmp_path, "", "1", 0, 0)
    path = tmp_path / "resource_monitor/session_1.json"
    data = json.loads(path.read_text())
    data["elapsed_seconds"] = elapsed
    path.write_text(json.dumps(data))
    result = load_timeline(EvidenceReader(tmp_path, []), {}, {})
    assert result["prefix_complete"] is (type(elapsed) is int and elapsed == 0)
    assert result["active_seconds"] == (
        0 if type(elapsed) is int and elapsed == 0 else None
    )
    assert result["spans"] == ()


@pytest.mark.parametrize(
    "damage", ["missing", "digest", "lineage", "unsealed", "missing_prefix", "cycle"]
)
def test_ancestry_or_session_ambiguity_withholds_complete_clock(
    tmp_path: Path, damage: str
) -> None:
    """Missing copies, altered identity and repeated ancestry never acquire authority."""
    origin, parent = _derived(tmp_path)
    if damage in {"missing", "digest"}:
        path = tmp_path / origin["evidence"][1]["path"]
        if damage == "missing":
            path.unlink()
        else:
            path.write_text("{}")
    else:
        if damage == "lineage":
            origin["request"]["parent"] = "/different/parent"
        elif damage == "unsealed":
            origin["evidence"].pop()
        else:
            path = tmp_path / origin["evidence"][0]["path"]
            changed = copy.deepcopy(parent)
            managed = changed["metadata"]["managed_sessions_v1"]
            if damage == "missing_prefix":
                managed["live_continuation"] = {
                    "path": "genesis/live-continuation/missing/origin.json",
                    "sha256": "0" * 64,
                }
            else:
                managed["work_dir"] = str(tmp_path)
                origin["request"]["parent"] = str(tmp_path)
            ref = _write(tmp_path, str(path.relative_to(tmp_path)), changed)
            origin["evidence"][0] = ref
            origin["request"]["parent_root_sha256"] = ref["sha256"]
            parent = changed
        origin["request_sha256"] = object_digest(origin["request"])
        ref = _write(tmp_path, "genesis/live-continuation/example/origin.json", origin)
        state = json.loads((tmp_path / "run_state.json").read_text())
        state["metadata"]["managed_sessions_v1"]["live_continuation"] = ref
        _write(tmp_path, "run_state.json", state)
    result = load_timeline(EvidenceReader(tmp_path, []), origin, parent)
    assert not result["complete"] and not result["prefix_complete"]
    assert result["active_seconds"] is None
    assert len(result["reasons"]) > 1


def test_oversized_duration_is_unknown_not_a_dashboard_crash(tmp_path: Path) -> None:
    """Finite malformed receipts can exceed datetime limits without granting time."""
    _run(tmp_path, "", "1", 0, 1e100)
    result = load_timeline(EvidenceReader(tmp_path, []), {}, {})
    assert not result["prefix_complete"]
    assert result["active_seconds"] is None
    assert result["accounted_seconds"] is None


def _operational(root: Path) -> dict[str, Any]:
    """Retain a later failed live frame and its own monitor's final receipt."""
    state = _run(root, "", "1", 0, 20)
    state.update(
        latest_runtime_checkpoint_path="cuts/first/checkpoint", last_save_unix_s=1000
    )
    launch_path = "resource_monitor/managed_v1/objects/launch-1/record.json"
    launch = json.loads((root / launch_path).read_text())
    launch["owner"].update(
        host="host", pid_namespace="namespace", pid=50, start_ticks="100"
    )
    _write(root, launch_path, launch)
    active = {"id": "launch-1", "sha256": object_digest(launch)}
    state["metadata"]["managed_sessions_v1"]["active"] = active
    _write(root, "run_state.json", state)
    identities = {
        role: {
            "boot": "boot-1",
            "host": "host",
            "pid_namespace": "namespace",
            "monitor_pid": 50,
            "monitor_start_ticks": "100",
            "pid": index + 60,
            "start_ticks": "110",
        }
        for index, role in enumerate((
            "growth",
            "dataset_worker",
            "training_worker",
            "reevaluation",
        ))
    }
    live = {
        "work_dir": str(root),
        "incarnation": "incarnation-1",
        "phase": "FAILED",
        "state": copy.deepcopy(state),
        "last_cut_started": 20,
        "last_cut_completed": 22,
        "barrier": {"requested": 25},
        "workers": {
            role: {"identity": identity} for role, identity in identities.items()
        },
    }
    # Later accepted RAM is not the selected checkpoint, nor dated by its cut.
    live["state"]["generation"] = 999
    live["state"]["metadata"]["tree"] = {"node_count": 9999}
    _write(root, "pipeline/live_checkpoint_v1/live.json", live)
    native_path = "resource_monitor/session_1.json"
    native = json.loads((root / native_path).read_text())
    native["managed_session"]["launch"] = active
    native.update(
        cleanup_confirmed_monotonic_s=30,
        decision={
            "monotonic_s": 28,
            "managed_session": copy.deepcopy(native["managed_session"]),
            "workers": [{"pid": 60, "status": {"identity": identities["growth"]}}],
        },
    )
    _write(root, native_path, native)
    return live


def test_operational_offsets_do_not_date_science_or_create_wall_anchors(
    tmp_path: Path,
) -> None:
    """Only same-session operational evidence obtains an elapsed coordinate."""
    _operational(tmp_path)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
    result = load_timeline(EvidenceReader(tmp_path, []), {}, {})
    events = [event for event in result["events"] if "offset_seconds" in event]
    assert [event["offset_seconds"] for event in events] == [12, 15, 18, 20]
    assert all(
        event["segment"] == "enrollment-1:1" and event["session"] == "1"
        for event in events
    )
    assert all(
        event["time"] is None and "nodes" not in event and "generation" not in event
        for event in events
    )
    assert all(event["run"] == str(tmp_path) and event["source"] for event in events)
    assert result["prefix_complete"] and result["active_seconds"] == 20
    assert not result["complete"] and result["spans"][0].start is None
    assert before == {path: path.read_bytes() for path in before}


@pytest.mark.parametrize(
    "damage",
    [
        "incarnation",
        "nested_incarnation",
        "boot",
        "missing_boot",
        "monitor",
        "native_worker",
        "native_launch",
    ],
)
def test_foreign_operational_identity_withholds_events(
    tmp_path: Path, damage: str
) -> None:
    """Stale live roots and foreign process clocks never inherit a valid prefix."""
    live = _operational(tmp_path)
    if damage == "incarnation":
        live["incarnation"] = "stale"
    elif damage == "nested_incarnation":
        live["state"]["metadata"]["live_checkpoint_v1"]["incarnation"] = "stale"
    elif damage in {"boot", "missing_boot", "monitor"}:
        identity = live["workers"]["growth"]["identity"]
        if damage == "monitor":
            identity["monitor_start_ticks"] = "another-process"
        else:
            identity["boot"] = "another-boot" if damage == "boot" else None
    else:
        path = tmp_path / "resource_monitor/session_1.json"
        native = json.loads(path.read_text())
        if damage == "native_worker":
            native["decision"]["workers"][0]["status"]["identity"]["start_ticks"] = (
                "reused-pid"
            )
        else:
            native["decision"]["managed_session"]["launch"]["id"] = "launch-2"
        path.write_text(json.dumps(native))
    _write(tmp_path, "pipeline/live_checkpoint_v1/live.json", live)
    result = load_timeline(EvidenceReader(tmp_path, []), {}, {})
    assert not any("offset_seconds" in event for event in result["events"])
    assert result["prefix_complete"] and result["active_seconds"] == 20


def test_outside_session_and_mismatched_checkpoint_are_not_observations(
    tmp_path: Path,
) -> None:
    """Reject foreign cut provenance and clocks outside measured session bounds."""
    live = _operational(tmp_path)
    live["state"]["latest_runtime_checkpoint_path"] = "cuts/another/checkpoint"
    live["barrier"]["requested"] = 9
    _write(tmp_path, "pipeline/live_checkpoint_v1/live.json", live)
    path = tmp_path / "resource_monitor/session_1.json"
    native = json.loads(path.read_text())
    native["decision"]["monotonic_s"] = True
    native["cleanup_confirmed_monotonic_s"] = 31
    path.write_text(json.dumps(native))
    result = load_timeline(EvidenceReader(tmp_path, []), {}, {})
    assert not any("offset_seconds" in event for event in result["events"])
    assert result["active_seconds"] == 20
