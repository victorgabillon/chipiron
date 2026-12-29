"""Accepted graph point history retains identity without fabricating clocks."""

import json
import os
import random
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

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


def test_bounded_rotation_and_corrupt_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retention is capped; interrupted/corrupt observation cannot repair science."""
    monkeypatch.setattr(history, "RUNTIME_SLOTS", 2)
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    for generation in range(7):
        history.record_graph(
            paths,
            state(generation),
            kind="live",
            incarnation="run",
            revision=generation,
        )
    assert sorted(row["generation"] for row in read(tmp_path)) == [5, 6]
    files = list(tmp_path.rglob("graph-*.json"))
    assert len(files) == 2 and all(p.stat().st_size <= history.MAX_BYTES for p in files)
    files[0].write_text('{"interrupted":')
    assert len(read(tmp_path)) == 1
    history.record_graph(paths, state(8), kind="live", incarnation="run", revision=8)
    assert read(tmp_path)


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
    [path] = list(tmp_path.rglob("graph-*.json"))
    row = json.loads(path.read_text())
    row[field] = invalid
    if field in ("incarnation", "revision", "generation"):
        row["sample_id"][
            ("kind", "incarnation", "revision", "generation").index(field)
        ] = invalid
    path.write_text(json.dumps(row))
    reader = EvidenceReader(tmp_path, [])
    assert not history.load_graph_history(reader)
    assert reader.warnings == [f"{path.name}: malformed graph history"]


def test_permission_failure_disabled_mode_and_no_payload_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only diagnostic slots can be read; failure has no effect on state or result."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    candidate = state()
    opened = []
    original = Path.open

    def opening(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.name.startswith("graph-")
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opening)
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_GRAPH_HISTORY", "0")
    history.record_graph(paths, candidate, kind="live", incarnation="run", revision=1)
    assert not opened
    monkeypatch.delenv("CHIPIRON_BOOTSTRAP_GRAPH_HISTORY")
    history.record_graph(paths, candidate, kind="live", incarnation="run", revision=1)
    assert opened and candidate == state()
    monkeypatch.setattr(
        history,
        "_write",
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
