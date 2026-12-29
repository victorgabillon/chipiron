"""Accepted graph point history retains identity without fabricating clocks."""

import json
import os
import random
import subprocess
import sys
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import graph_history as history
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.dashboard.performance_evidence import (
    EvidenceReader,
)
from chipiron.environments.morpion.bootstrap.phase_report import load_traces
from chipiron.environments.morpion.bootstrap.run_state import (
    MorpionBootstrapRunState,
    initialize_bootstrap_run_state,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _history_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a declared fixture allowance, never a production run allocation."""
    monkeypatch.setenv(history.LIMIT_ENV, str(1024 * 1024))


def journal(root: Path) -> Path:
    """Locate the existing diagnostic namespace without scanning payloads."""
    return root / "pipeline/performance/runtime" / history.JOURNAL


def state(generation: int = 2) -> MorpionBootstrapRunState:
    """Supply only scalars already present at an accepted Growth boundary."""
    return replace(
        initialize_bootstrap_run_state(),
        generation=generation,
        tree_size_at_last_save=10,
        latest_runtime_checkpoint_path="cuts/prior/checkpoint",
        metadata={
            "tree": {"node_count": 12, "branch_count": 15},
            "managed_sessions_v1": {
                "identity": {"workspace_id": "workspace", "epoch_id": "epoch"},
                "active": {"id": "launch", "sha256": "known"},
            },
        },
    )


def read(root: Path) -> list[dict[str, Any]]:
    """Read history through the shared confined evidence reader."""
    return history.load_graph_history(EvidenceReader(root, []))


def test_accepted_points_duplicate_restart_and_distinct_clocks(tmp_path: Path) -> None:
    """An event retains its first time; restored ancestry is a distinct sample."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    expected_rng = random.getstate()
    history.record_graph(
        paths, state(), kind="live", incarnation="first", revision=3, job_id="job"
    )
    [first] = read(tmp_path)
    history.record_graph(
        paths, state(), kind="live", incarnation="first", revision=3, job_id="job"
    )
    assert read(tmp_path) == [first]
    assert (
        first["nodes"] == 12
        and first["checkpoint_relationship"] == "last_durable_ancestor"
    )
    assert first["active_elapsed_s"] is None and first["charged_elapsed_s"] is None
    history.record_graph(
        paths,
        state(),
        kind="checkpoint",
        incarnation="first",
        revision=4,
        barrier_id="barrier",
        charged_elapsed_s=30,
        charged_clock_evidence="owner-receipt",
    )
    history.record_graph(
        paths,
        state(),
        kind="restored",
        incarnation="next",
        revision=0,
        active_elapsed_s=10,
        active_clock_evidence="verified-active-span",
    )
    rows = read(tmp_path)
    assert len(rows) == 3
    assert {row["kind"] for row in rows} == {"live", "checkpoint", "restored"}
    assert next(row for row in rows if row["kind"] == "checkpoint")["nodes"] == 10
    resumed = next(row for row in rows if row["kind"] == "restored")
    assert resumed["active_elapsed_s"] == 10 and resumed["charged_elapsed_s"] is None
    assert random.getstate() == expected_rng


@pytest.mark.parametrize("nodes", [True, -1, "12", float("nan")])
def test_strict_counts_and_unestablished_clocks(tmp_path: Path, nodes: object) -> None:
    """Counts reject coercion, and time without an evidence identity stays unknown."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    candidate = replace(state(), metadata={"tree": {"node_count": nodes}})
    history.record_graph(paths, candidate, kind="live", incarnation="run", revision=1)
    assert not list(tmp_path.rglob("graph-*.json"))
    history.record_graph(
        paths, state(), kind="live", incarnation="run", revision=1, active_elapsed_s=100
    )
    assert read(tmp_path)[0]["active_elapsed_s"] is None


def test_full_history_survives_256_samples_restart_and_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real dashboard rows retain every point, first dates and restart gaps."""
    from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import (
        observation_change,
        tree_rows,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        load_dashboard_snapshot,
    )

    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    start = datetime(2026, 12, 29, tzinfo=UTC).timestamp()
    clock = [start]
    monkeypatch.setattr(history.time, "time", lambda: clock[0])
    monkeypatch.setenv("MORPION_RESOURCE_MONITOR_SESSION", "first-session")
    for generation in range(300):
        clock[0] = start + generation
        candidate = replace(
            state(generation), metadata={"tree": {"node_count": generation + 10}}
        )
        history.record_graph(
            paths, candidate, kind="live", incarnation="first", revision=generation
        )
    first_bytes = journal(tmp_path).read_bytes()
    monkeypatch.setenv("MORPION_RESOURCE_MONITOR_SESSION", "second-session")
    clock[0] = start + 3600
    history.record_graph(
        paths, state(4), kind="restored", incarnation="second", revision=0
    )
    clock[0] += 10
    history.record_graph(paths, state(5), kind="live", incarnation="second", revision=1)
    clock[0] += 10
    history.record_graph(
        paths, state(5), kind="checkpoint", incarnation="second", revision=2
    )
    assert journal(tmp_path).read_bytes().startswith(first_bytes)
    retained = read(tmp_path)
    assert len(retained) == 303
    assert retained[0]["observed_unix_s"] == start
    assert retained[299]["nodes"] == 309
    assert len({row["sequence"] for row in retained}) == 303
    snapshot = replace(load_dashboard_snapshot(tmp_path), time_mode="Wall time")
    plotted = tree_rows(snapshot)
    assert len(plotted) == 303
    assert {row["nodes"] for row in plotted[-3:]} == {10, 12}
    assert len({row["segment"] for row in plotted[:300]}) == 1
    assert plotted[299]["segment"] != plotted[301]["segment"]
    assert plotted[301]["segment"] != plotted[302]["segment"]
    assert observation_change(plotted, 301)["previous"] is None
    assert plotted[300]["time"] - plotted[299]["time"] == pytest.approx(
        (3600 - 299) / 3600
    )
    assert all(row["active_elapsed_s"] is None for row in plotted)
    again = tree_rows(replace(load_dashboard_snapshot(tmp_path), time_mode="Wall time"))
    assert [row["observed_at"] for row in again] == [
        row["observed_at"] for row in plotted
    ]


def test_capacity_retains_early_samples_and_persistent_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A full journal never rotates or silently becomes complete after restart."""
    monkeypatch.setenv(history.LIMIT_ENV, "4096")
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    history.record_graph(paths, state(), kind="live", incarnation="first", revision=0)
    first = journal(tmp_path).read_bytes()
    for revision in range(1, 8):
        history.record_graph(
            paths, state(), kind="live", incarnation="first", revision=revision
        )
    assert journal(tmp_path).read_bytes().startswith(first)
    assert journal(tmp_path).stat().st_size <= 4096
    reader = EvidenceReader(tmp_path, [])
    assert history.load_graph_history(reader)[0]["sequence"] == 0
    assert any("capacity exhausted" in warning for warning in reader.warnings)
    assert "Graph history incomplete" in caplog.text
    history.record_graph(
        paths, state(), kind="restored", incarnation="second", revision=0
    )
    assert journal(tmp_path).read_bytes().startswith(first)


@pytest.mark.parametrize("boundary", ["partial", "disk"])
def test_failed_append_never_erases_samples_or_masks_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    boundary: str,
) -> None:
    """Actual live hooks keep scientific results when the diagnostic sink fails."""
    from chipiron.environments.morpion.bootstrap import live_state as live
    from tests.environments.test_morpion_live_state import _context

    paths, workers, value, _clock = _context(tmp_path, monkeypatch)
    incarnation = value["incarnation"]
    initial = journal(tmp_path).read_bytes()
    durable = paths.run_state_path.read_bytes()
    rng = random.getstate()
    admitted = live.admit_owned(paths, incarnation, "growth", workers["growth"], "job")
    before = live.scientific_state(admitted)
    proposed = replace(
        before,
        generation=2,
        cycle_index=1,
        metadata={**before.metadata, "tree": {"node_count": 14}},
    )
    if boundary == "partial":
        with journal(tmp_path).open("ab") as stream:
            stream.write(b'{"interrupted":')
    else:
        original_open = history.os.open

        def fail_journal(path: Any, *args: Any, **kwargs: Any) -> Any:
            if Path(path).name == history.JOURNAL:
                message = "disk full"
                raise OSError(message)
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(history.os, "open", fail_journal)
    accepted = live.accept_owned(
        paths,
        incarnation,
        "growth",
        workers["growth"],
        "job",
        admitted["revision"],
        proposed,
    )
    assert live.scientific_state(accepted) == proposed
    assert paths.run_state_path.read_bytes() == durable
    assert random.getstate() == rng
    assert journal(tmp_path).read_bytes().startswith(initial)
    assert "Graph history incomplete" in caplog.text
    reader = EvidenceReader(tmp_path, [])
    assert history.load_graph_history(reader)
    assert reader.warnings


def test_real_acceptance_checkpoint_and_restore_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actual root hooks emit accepted and durable samples in their order."""
    from chipiron.environments.morpion.bootstrap import live_state as live
    from tests.environments.test_morpion_live_state import _context

    paths, workers, root, _clock = _context(tmp_path, monkeypatch)
    incarnation = root["incarnation"]
    admitted = live.admit_owned(paths, incarnation, "growth", workers["growth"], "job")
    initial = live.scientific_state(admitted)
    proposed = replace(
        initial,
        generation=2,
        cycle_index=1,
        metadata={**initial.metadata, "tree": {"node_count": 14}},
    )
    live.accept_owned(
        paths,
        incarnation,
        "growth",
        workers["growth"],
        "job",
        admitted["revision"],
        proposed,
    )
    barrier = live.request_barrier_owned(paths, incarnation, reason="periodic")
    for role in live.ROLES:
        live.park_owned(
            paths, incarnation, role, workers[role], barrier["barrier"]["id"]
        )
    prepared = live.commit_cut_owned(
        paths,
        incarnation,
        workers["growth"],
        lambda current: replace(
            current,
            tree_size_at_last_save=14,
            latest_runtime_checkpoint_path="cuts/complete/checkpoint",
        ),
        lambda _: None,
    )
    rows = read(tmp_path)
    assert [row["kind"] for row in rows] == ["restored", "live", "checkpoint"]
    assert [row["nodes"] for row in rows] == [1, 14, 14]
    assert rows[1]["checkpoint_relationship"] == "last_durable_ancestor"
    assert rows[2]["checkpoint_path"] == prepared.latest_runtime_checkpoint_path
    assert rows[2]["barrier_id"] == barrier["barrier"]["id"]
    assert all(
        row["active_elapsed_s"] is None and row["charged_elapsed_s"] is None
        for row in rows
    )


def test_short_write_is_visible_and_never_repaired_by_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An actual short append preserves the prior prefix and exposes the lost tail."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    history.record_graph(paths, state(), kind="live", incarnation="run", revision=0)
    before = journal(tmp_path).read_bytes()
    original = history.os.fdopen

    @contextmanager
    def short_writer(*args: Any, **kwargs: Any) -> Iterator[Any]:
        with original(*args, **kwargs) as stream:
            yield SimpleNamespace(
                seek=stream.seek,
                read=stream.read,
                write=lambda raw: stream.write(raw[:12]),
            )

    monkeypatch.setattr(history.os, "fdopen", short_writer)
    history.record_graph(paths, state(), kind="live", incarnation="run", revision=1)
    damaged = journal(tmp_path).read_bytes()
    assert damaged.startswith(before) and len(damaged) == len(before) + 12
    history.record_graph(
        paths, state(), kind="restored", incarnation="next", revision=0
    )
    assert journal(tmp_path).read_bytes() == damaged
    reader = EvidenceReader(tmp_path, [])
    assert len(history.load_graph_history(reader)) == 1
    assert any("partial" in warning for warning in reader.warnings)


def test_missing_declared_allowance_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No production storage allocation is silently chosen by the recorder."""
    monkeypatch.delenv(history.LIMIT_ENV)
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    history.record_graph(paths, state(), kind="live", incarnation="run", revision=0)
    assert not journal(tmp_path).exists()
    reader = EvidenceReader(tmp_path, [])
    assert not history.load_graph_history(reader)
    assert any(history.LIMIT_ENV in warning for warning in reader.warnings)


@pytest.mark.parametrize("target", ["journal", "directory"])
def test_linked_history_refused(tmp_path: Path, target: str) -> None:
    """Neither writer nor dashboard follows linked diagnostic evidence."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    outside = tmp_path / "other"
    outside.mkdir()
    path = journal(tmp_path)
    path.parent.mkdir(parents=True)
    if target == "journal":
        (outside / "data").write_text("protected")
        path.symlink_to(outside / "data")
    else:
        path.parent.rmdir()
        path.parent.symlink_to(outside, target_is_directory=True)
    history.record_graph(paths, state(), kind="live", incarnation="run", revision=0)
    reader = EvidenceReader(tmp_path, [])
    assert not history.load_graph_history(reader)
    assert any("linked" in warning for warning in reader.warnings)
    assert sorted(p.name for p in outside.iterdir()) == (
        ["data"] if target == "journal" else []
    )


@pytest.mark.parametrize(
    ("elapsed", "evidence", "expected"),
    [
        (0, "owner-clock", 0.0),
        (1.5, "owner-clock", 1.5),
        (1.5, None, None),
        (1.5, "", None),
        (True, "owner-clock", None),
        (-1.0, "owner-clock", None),
        (float("nan"), "owner-clock", None),
        (float("inf"), "owner-clock", None),
        (None, "owner-clock", None),
    ],
)
def test_invalid_clock_stays_unknown_without_losing_accepted_point(
    tmp_path: Path,
    elapsed: float | None,
    evidence: str | None,
    expected: float | None,
) -> None:
    """Retain accepted graph counts even when an optional clock is unavailable."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    history.record_graph(
        paths,
        state(),
        kind="live",
        incarnation="run",
        revision=1,
        active_elapsed_s=elapsed,
        active_clock_evidence=evidence,
        charged_elapsed_s=elapsed,
        charged_clock_evidence=evidence,
    )
    [row] = read(tmp_path)
    assert row["nodes"] == 12
    assert row["active_elapsed_s"] == row["charged_elapsed_s"] == expected
    assert (
        row["active_clock_evidence"]
        == row["charged_clock_evidence"]
        == (evidence if expected is not None else None)
    )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("format", "unknown"),
        ("kind", "checkpoint"),
        ("sample_id", None),
        ("sample_id", ["live", "run", 1, 2]),
        ("sample_id", ["live", "other", 1, 2, "cuts/prior/checkpoint"]),
        ("nodes", True),
        ("nodes", -1),
        ("nodes", "12"),
        ("generation", -1),
        ("revision", True),
        ("incarnation", 1),
    ],
)
def test_malformed_snapshot_is_omitted_with_warning(
    tmp_path: Path, field: str, invalid: object
) -> None:
    """Refuse malformed retained observations after an undamaged read succeeds."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    history.record_graph(paths, state(), kind="live", incarnation="run", revision=1)
    assert len(read(tmp_path)) == 1
    path = journal(tmp_path)
    row = json.loads(path.read_text())
    row[field] = invalid
    if field in ("incarnation", "revision", "generation"):
        row["sample_id"][
            ("kind", "incarnation", "revision", "generation").index(field)
        ] = invalid
    path.write_text(json.dumps(row) + "\n")
    reader = EvidenceReader(tmp_path, [])
    assert not history.load_graph_history(reader)
    assert any("malformed graph history" in warning for warning in reader.warnings)


def test_permission_failure_disabled_mode_and_no_payload_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only diagnostic slots can be read; failure has no effect on state or result."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    candidate = state()
    original = history.os.open
    opened = []

    def opening(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.name == history.JOURNAL
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(history.os, "open", opening)
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_GRAPH_HISTORY", "0")
    history.record_graph(paths, candidate, kind="live", incarnation="run", revision=1)
    assert not opened
    monkeypatch.delenv("CHIPIRON_BOOTSTRAP_GRAPH_HISTORY")
    history.record_graph(paths, candidate, kind="live", incarnation="run", revision=1)
    assert opened and candidate == state()
    monkeypatch.setattr(
        history,
        "_append",
        lambda *a, **k: (_ for _ in ()).throw(PermissionError("denied")),
    )
    history.record_graph(paths, state(3), kind="live", incarnation="run", revision=2)
    assert candidate == state()


def test_four_real_worker_spans_overlap_with_separate_parent_makespan(
    tmp_path: Path,
) -> None:
    """A controlled IPC gate yields real overlap; union is not a causal-path claim."""
    code = """import sys,time
from pathlib import Path
from typing import Any
from chipiron.bootstrap.observation import phase
from chipiron.environments.morpion.bootstrap import performance_trace as t
t._slot=lambda _:int(sys.argv[1])
print("ready",flush=True)
sys.stdin.readline()
with t.trace_scope(sys.argv[2]), phase("fixture.overlap"):
 time.sleep(0.1)
"""
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        CHIPIRON_BOOTSTRAP_TRACE_DIR=str(tmp_path),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        CHIPIRON_BOOTSTRAP_TRACE_SESSION="four-worker-fixture",
    )
    children = [
        subprocess.Popen(
            [sys.executable, "-B", "-c", code, str(i), worker],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for i, worker in enumerate(("growth", "dataset", "training", "reevaluation"))
    ]
    try:
        for child in children:
            assert child.stdout is not None
            assert child.stdout.readline().strip() == "ready"
        start = time.monotonic()
        for child in children:
            assert child.stdin is not None
            child.stdin.write("go\n")
            child.stdin.flush()
        for child in children:
            _, stderr = child.communicate(timeout=10)
            assert child.returncode == 0, stderr
        parent_makespan = time.monotonic() - start
        summary = load_traces(tmp_path)
        assert summary["records"] == 4
        intervals = [
            row for row in summary["timeline"] if row["phase"] == "fixture.overlap"
        ]
        union = sum(summary["aligned_observed_union_s_by_session_boot"].values())
        assert (
            len(intervals) == 4
            and sum(row["elapsed_s"] for row in intervals) > union * 1.2
        )
        assert parent_makespan > 0 and union > 0
        (tmp_path / "four-worker-receipt.json").write_text(
            json.dumps({
                "parent_gate_to_reaped_wall_s": parent_makespan,
                "observed_invocation_union_s": union,
                "sum_worker_span_s": sum(row["elapsed_s"] for row in intervals),
                "scope": "controlled sleeping fixture, IPC and teardown included in parent; not production critical path",
            })
        )
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate(timeout=5)


def test_managed_charge_anchor_restart_and_live_budget_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use actual immutable launch records once per incarnation, never wall estimates."""
    from chipiron.environments.morpion.bootstrap import managed_sessions
    from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import (
        tree_rows,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.timeline_view import (
        timeline_status,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        load_dashboard_snapshot,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        object_digest,
    )

    owner = managed_sessions._local_identity()
    monkeypatch.setenv("MORPION_RESOURCE_MONITOR_PID", str(owner["pid"]))
    monkeypatch.setenv("MORPION_RESOURCE_MONITOR_START_TICKS", owner["start_ticks"])
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    reads = []
    original_read = managed_sessions._read

    def counted(*args: Any) -> dict[str, Any]:
        reads.append(args[1]["id"])
        return original_read(*args)

    monkeypatch.setattr(managed_sessions, "_read", counted)
    for session, consumed in (("100", 0), ("101", 10000.25)):
        monkeypatch.setenv("MORPION_RESOURCE_MONITOR_SESSION", session)
        launch = {
            "native_session": session,
            "enrollment_id": "fixture-enrollment",
            "owner": owner,
            "started_monotonic_s": time.monotonic() - 5,
            "consumed_seconds": consumed,
            "authorized_seconds": 36000,
        }
        path = (
            tmp_path
            / "resource_monitor/managed_v1/objects"
            / ("launch-" + session)
            / "record.json"
        )
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(launch))
        managed = {
            "work_dir": str(tmp_path),
            "enrollment_id": "fixture-enrollment",
            "active": {"id": "launch-" + session, "sha256": object_digest(launch)},
        }
        for revision in range(2):
            candidate = replace(
                state(2 + revision),
                metadata={
                    "tree": {"node_count": 12 + revision},
                    "managed_sessions_v1": managed,
                },
            )
            history.record_graph(
                paths, candidate, kind="live", incarnation=session, revision=revision
            )
    rows = read(tmp_path)
    assert reads == ["launch-100", "launch-101"]
    assert len(rows) == 4
    assert all(
        row["active_elapsed_s"] is None and row["clock_gap"] is None for row in rows
    )
    assert 5 <= rows[0]["charged_elapsed_s"] < 10
    assert 10005.25 <= rows[2]["charged_elapsed_s"] < 10010.25
    assert rows[2]["session_elapsed_s"] < 10
    snapshot = replace(load_dashboard_snapshot(tmp_path), time_mode="Experiment budget")
    plotted = tree_rows(snapshot)
    assert len(plotted) == 4
    assert [row["time"] * 3600 for row in plotted] == pytest.approx([
        row["charged_elapsed_s"] for row in rows
    ])
    assert plotted[0]["segment"] != plotted[2]["segment"]
    assert "Observed cumulative charge" in timeline_status(snapshot)
    assert all("not finalized" in row["position_kind"] for row in plotted)


@pytest.mark.parametrize(
    "mutation", ["boot", "session", "enrollment", "digest", "future"]
)
def test_unbound_launch_clock_keeps_graph_observation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    """Refuse misleading clock anchors without losing accepted graph scalars."""
    from chipiron.environments.morpion.bootstrap import managed_sessions
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        object_digest,
    )

    owner = managed_sessions._local_identity()
    monkeypatch.setenv("MORPION_RESOURCE_MONITOR_PID", str(owner["pid"]))
    monkeypatch.setenv("MORPION_RESOURCE_MONITOR_START_TICKS", owner["start_ticks"])
    monkeypatch.setenv("MORPION_RESOURCE_MONITOR_SESSION", "100")
    launch = {
        "native_session": "100",
        "enrollment_id": "fixture",
        "owner": owner
        | (
            {"boot": "00000000-0000-0000-0000-000000000000"}
            if mutation == "boot"
            else {}
        ),
        "started_monotonic_s": time.monotonic() + (100 if mutation == "future" else -5),
        "consumed_seconds": 0,
        "authorized_seconds": 36000,
    }
    if mutation == "session":
        launch["native_session"] = "101"
    if mutation == "enrollment":
        launch["enrollment_id"] = "different"
    path = tmp_path / "resource_monitor/managed_v1/objects/launch-100/record.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(launch))
    candidate = replace(
        state(),
        metadata={
            "tree": {"node_count": 12},
            "managed_sessions_v1": {
                "work_dir": str(tmp_path),
                "enrollment_id": "fixture",
                "active": {
                    "id": "launch-100",
                    "sha256": "0" * 64
                    if mutation == "digest"
                    else object_digest(launch),
                },
            },
        },
    )
    history.record_graph(
        MorpionBootstrapPaths.from_work_dir(tmp_path),
        candidate,
        kind="live",
        incarnation="fixture",
        revision=1,
    )
    [row] = read(tmp_path)
    assert row["nodes"] == 12 and row["charged_elapsed_s"] is None
    assert row["active_elapsed_s"] is None and row["clock_gap"]
