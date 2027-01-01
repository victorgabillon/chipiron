"""Bounded observations preserve scientific results, errors and byte reads."""

import hashlib
import json
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.bootstrap import observation
from chipiron.bootstrap.coordination import file_reference
from chipiron.bootstrap.integrity import file_digest
from chipiron.environments.morpion.bootstrap import performance_trace as trace
from chipiron.environments.morpion.bootstrap.phase_report import (
    interval_union,
    load_traces,
    render_html,
    summarize,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


def records(root: Path) -> list[dict[str, Any]]:
    """Read only this test's bounded diagnostic slots."""
    return [
        json.loads(p.read_bytes())
        for p in (root / "pipeline/performance/runtime").glob("trace-*.json")
    ]


def test_hash_counts_paths_hardlinks_content_and_no_extra_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three real hash calls are measured; inode/content dedup requires no rehash."""
    source = tmp_path / "data"
    source.mkdir()
    first, linked, copied = (source / name for name in ("a", "b", "c"))
    first.write_bytes(b"abc" * 100)
    os.link(first, linked)
    copied.write_bytes(first.read_bytes())
    monkeypatch.setenv(trace.ENV, str(tmp_path / "diag"))
    rng = random.getstate()
    opened = []
    original_open = Path.open

    def tracked(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if path in {first, linked, copied} and mode == "rb":
            opened.append(path)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked)
    expected_digest = hashlib.sha256(b"abc" * 100).hexdigest()
    with trace.trace_scope("checkpoint"), observation.phase("checkpoint.dependencies"):
        for path in (first, linked, copied):
            assert file_digest(path) == expected_digest
        assert file_reference(source, first).bytes == 300
    [record] = records(tmp_path / "diag")
    assert record["counters"]["hash.calls"] == 4
    assert record["counters"]["hash.logical_bytes"] == 1200
    assert record["hash_inventory"]["paths"] == 3
    assert record["hash_inventory"]["inodes"] == 2
    assert record["hash_inventory"]["contents"] == 1
    assert record["hash_inventory"]["inode_bytes"] == 600
    assert record["hash_inventory"]["content_bytes"] == 300
    assert random.getstate() == rng
    assert opened == [first, linked, copied, first]


def test_disabled_has_no_observer_reads_or_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disabled decorator returns exact results with no clock/resource collection."""
    monkeypatch.delenv(trace.ENV, raising=False)
    monkeypatch.setattr(
        trace, "PhaseTrace", lambda *_: pytest.fail("constructed disabled trace")
    )

    @trace.observed_job("growth")
    @observation.observed("growth.search")
    def work() -> object:
        return expected

    expected = object()
    assert work() is expected
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt, SystemExit])
def test_original_error_traceback_and_failed_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[BaseException]
) -> None:
    """Failed attempt is retained, original exception is propagated exactly once."""
    monkeypatch.setenv(trace.ENV, str(tmp_path))
    expected = error_type("original publication failure")
    with (
        pytest.raises(error_type) as caught,
        trace.trace_scope("checkpoint"),
        observation.phase("checkpoint.authority_publication"),
    ):
        raise expected
    assert caught.value is expected
    [record] = records(tmp_path)
    assert record["outcome"] == "failed"
    assert "original publication failure" in record["failure"]["traceback"]
    assert record["aggregates"]["checkpoint.authority_publication"]["failures"] == 1
    assert observation.CURRENT.get() is None
    summary = load_traces(tmp_path)
    assert summary["failures"][0]["type"] == error_type.__name__
    assert "original publication failure" in summary["failures"][0]["traceback"]
    assert "original publication failure" in render_html(summary)
    assert "unmeasured" in summary["failures"][0]["commit_certainty"]


@pytest.mark.parametrize("where", ["begin", "end", "persist", "io"])
def test_observer_failure_never_masks_scientific_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Even sink/clock failures leave the original result/error in control."""
    monkeypatch.setenv(trace.ENV, str(tmp_path))

    def fail(*_: Any, **__: Any) -> Any:
        message = "diagnostic sink denied"
        raise PermissionError(message)

    if where == "io":
        monkeypatch.setattr(trace, "_io", lambda: None)
    else:
        monkeypatch.setattr(trace.PhaseTrace, where, fail)
    expected = RuntimeError("science")
    with (
        pytest.raises(RuntimeError) as caught,
        trace.trace_scope("training"),
        observation.phase("training.candidate"),
    ):
        raise expected
    assert caught.value is expected
    assert observation.CURRENT.get() is None


def test_nested_self_time_bounds_and_dropped_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Losing timeline rows does not multiply parent/child elapsed totals."""
    monkeypatch.setenv(trace.ENV, str(tmp_path))
    monkeypatch.setattr(trace, "MAX_ROWS", 3)
    with trace.trace_scope("dataset"), observation.phase("dataset.total"):
        for _ in range(10):
            with observation.phase("dataset.sampling"):
                observation.count("rows", 1)
    [record] = records(tmp_path)
    assert len(record["phases"]) == 3
    assert record["dropped_rows"] == 8
    outer = record["aggregates"]["dataset.total"]
    child = record["aggregates"]["dataset.sampling"]
    assert outer["inclusive_s"] >= child["inclusive_s"]
    assert outer["self_s"] == pytest.approx(outer["inclusive_s"] - child["inclusive_s"])
    assert record["counters"]["rows"] == 10
    assert load_traces(tmp_path)["warnings"]


def test_restart_incomplete_missing_and_corrupt_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead invocation stays incomplete; a new one cannot close its interval."""
    monkeypatch.setattr(
        trace, "_slot", lambda identity: 1 if "restart" in identity else 0
    )
    original_identity = trace.process_identity
    dead = trace.PhaseTrace(tmp_path, "growth")
    monkeypatch.setattr(
        trace, "process_identity", lambda: original_identity() + ":restart"
    )
    resumed = trace.PhaseTrace(tmp_path, "growth")
    resumed.persist("completed")
    assert dead.invocation != resumed.invocation
    summary = load_traces(tmp_path)
    assert summary["records"] == 2
    assert any("incomplete" in warning for warning in summary["warnings"])
    bad = tmp_path / "pipeline/performance/runtime/trace-2.json"
    bad.write_text("{" * 17000)
    assert any("trace-2" in warning for warning in load_traces(tmp_path)["warnings"])
    assert load_traces(tmp_path / "missing")["records"] == 0


def test_observed_ring_and_inventory_are_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No accumulating generation directory or unbounded file identity cache."""
    monkeypatch.setattr(trace, "_slot", lambda _: 0)
    monkeypatch.setattr(trace, "MAX_FILES", 1)
    for _ in range(3):
        collector = trace.PhaseTrace(tmp_path, "growth")
        for name in ("a", "b"):
            path = tmp_path / name
            path.write_bytes(name.encode())
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                collector.file(path, stream, digest)
        collector.persist("completed")
    [record] = records(tmp_path)
    assert record["hash_inventory"]["saturated"]
    assert record["hash_inventory"]["paths"] == 1
    assert record["counters"]["hash.logical_bytes"] == 2
    assert len(json.dumps(record).encode()) <= trace.MAX_RUNTIME_BYTES


def test_report_overlap_sessions_malformed_and_html_escaping() -> None:
    """Four concurrent workers are not summed into a fictitious critical path."""
    records_in = [
        {
            "worker": worker,
            "session_id": "same",
            "process_identity": "boot:" + worker,
            "boot_id": "boot",
            "invocation_id": worker,
            "unix_anchor_s": 100,
            "outcome": "completed",
            "total": {"started_unix_s": 100, "finished_unix_s": 110, "elapsed_s": 10},
            "aggregates": {},
            "phases": [
                {"phase": "<script>", "start_s": 0, "elapsed_s": 10, "self_s": 10}
            ],
        }
        for worker in ("growth", "dataset", "training", "reevaluation")
    ]
    summary = summarize(records_in)
    assert list(summary["aligned_observed_union_s_by_session_boot"].values()) == [10]
    rendered = render_html(summary)
    assert "&lt;script&gt;" in rendered and "<script>" not in rendered
    assert "not causal critical path" in rendered
    assert interval_union([(0, 3), (2, 5), (10, 11)]) == 6


def test_busy_or_crashed_sink_slot_never_removes_another_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fixed temporary slots stay bounded and unavailable without blocking science."""
    monkeypatch.setattr(trace, "_slot", lambda _: 0)
    directory = tmp_path / "pipeline/performance/runtime"
    directory.mkdir(parents=True)
    stale = directory / "trace-0.tmp"
    stale.write_text("partial dead writer")
    for _ in range(3):
        collector = trace.PhaseTrace(tmp_path, "growth")
        collector.persist("completed")
    assert stale.read_text() == "partial dead writer"
    assert not list(directory.glob("trace-*.json"))
    assert set(directory.iterdir()) == {
        stale,
        directory / "cumulative-growth.lock",
        directory / "cumulative-growth.json",
    }
    summary = load_traces(tmp_path)
    [total] = summary["cumulative"]
    assert total["counts"]["started"] == 3
    assert total["counts"]["completed"] == 3
    assert total["counts"]["failed"] == 0
    assert total["counts"]["unclosed"] == 0
    assert summary["warnings"]


def test_inherited_hash_reuse_retains_independent_prepare_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Count actual leaf hashes on a tiny controlled cut; no scientific qualification."""
    from collections import Counter
    from dataclasses import replace
    from types import SimpleNamespace

    from chipiron.environments.morpion.bootstrap import (
        live_continuation_origin,
        live_prediction_origins,
        live_recovery,
        training_publication,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.continuous_publication import reference
    from chipiron.environments.morpion.bootstrap.run_state import (
        initialize_bootstrap_run_state,
    )

    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    donor = tmp_path / "historical-donor"
    donor.write_bytes(b"old immutable dependency")
    old = tmp_path / "old-checkpoint"
    old.write_bytes(b"old graph")
    paths.bootstrap_config_path.write_text("controlled test configuration")
    config = SimpleNamespace(evaluators=SimpleNamespace(evaluators=[]))
    monkeypatch.setattr(live_recovery, "load_bootstrap_config", lambda _: config)
    monkeypatch.setattr(live_recovery, "bootstrap_config_sha256", lambda _: "a" * 64)
    monkeypatch.setattr(live_continuation_origin, "read_origin", lambda *_: None)
    monkeypatch.setattr(training_publication, "latest_candidate_parents", lambda *_: {})
    monkeypatch.setattr(live_recovery, "_source_bindings", lambda *_: None)
    monkeypatch.setattr(live_recovery, "publication_records", lambda _: [])
    from chipiron.environments.morpion.bootstrap import continuous_resources

    monkeypatch.setattr(
        continuous_resources, "require_reader_disk_headroom", lambda **_: None
    )
    state = replace(
        initialize_bootstrap_run_state(),
        latest_runtime_checkpoint_path="old-checkpoint",
        metadata={
            "bootstrap_config_hash": "a" * 64,
            live_recovery.KEY: {
                "mode": "live",
                "sources": [],
                "closure": [reference(paths, p).to_metadata() for p in (donor, old)],
            },
        },
    )
    tracker = SimpleNamespace(
        generation=state.generation + 1,
        model_sha256="model",
        live_bindings={},
        creation={},
    )
    runner = SimpleNamespace(
        prediction_origins=lambda: tracker,
        scientific_runtime=lambda: object(),
        save_checkpoint=lambda path: path.write_bytes(b"new graph"),
    )
    real_dependencies = live_recovery._runtime_dependencies

    def dependencies(*args: Any, **kwargs: Any) -> Any:
        refs, models = real_dependencies(*args, **kwargs)
        models["model"] = (
            old  # Isolate origin/model science, retain REAL dependency hashing.
        )
        return refs, models

    monkeypatch.setattr(live_recovery, "_runtime_dependencies", dependencies)
    monkeypatch.setattr(live_prediction_origins, "bind_checkpoint", lambda *_: {})
    counts: Counter[Path] = Counter()
    original = trace.PhaseTrace.file

    def hashed(self: trace.PhaseTrace, path: Path, stream: Any, digest: str) -> None:
        counts[path] += 1
        original(self, path, stream, digest)

    monkeypatch.setattr(trace.PhaseTrace, "file", hashed)
    monkeypatch.setenv(trace.ENV, str(tmp_path / "diag"))
    with trace.trace_scope("checkpoint"):
        prepared = live_recovery.prepare_runtime_cut(paths, state, runner, tracker)
        assert counts[donor] == 2  # scoped inventory once + prepared closure once
        live_recovery.validate_runtime_cut(paths, prepared, runner, tracker)
        assert counts[donor] == 4  # independent closure + fresh scoped inventory


def test_native_cut_preserves_nine_adams_rng_and_rollback_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse the real tiny nine-Adam interruption oracle with observation enabled."""
    from tests.environments.test_morpion_live_checkpoint import (
        test_native_graph_and_worker_state_recover_one_cut as native_oracle,
    )

    monkeypatch.setenv(trace.ENV, str(tmp_path / "diagnostics"))
    native_oracle(tmp_path, monkeypatch)
    assert records(tmp_path / "diagnostics")


def test_missing_resource_clock_is_not_zero_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unavailable counters stay unknown while valid phase clocks remain usable."""
    monkeypatch.setenv(trace.ENV, str(tmp_path))
    monkeypatch.setattr(trace, "optional_measurement", lambda: None)
    monkeypatch.setattr(trace, "_io", lambda: None)
    with trace.trace_scope("training"), observation.phase("training.candidate"):
        pass
    summary = load_traces(tmp_path)
    assert summary["resources"][0]["io_delta"] is None
    assert summary["resources"][0]["cpu_s"] is None
    assert summary["warnings"]
    assert sum(summary["aligned_observed_union_s_by_session_boot"].values()) < 1


def test_restart_clock_anchors_and_budget_offset_are_observational(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record native session/explicit restart anchors without using credit as time."""
    monkeypatch.setenv(trace.ENV, str(tmp_path))
    monkeypatch.setenv("MORPION_RESOURCE_MONITOR_SESSION", "native-session")
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_EXPERIMENT", "experiment-fixture")
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_BUDGET_OFFSET_SECONDS", "32945")
    with trace.trace_scope("training"), observation.phase("training.candidate"):
        pass
    [record] = records(tmp_path)
    assert record["session_id"] == "native-session"
    assert record["experiment_id"] == "experiment-fixture"
    assert record["cumulative_budget_offset_s"] == 32945
    assert record["restart_anchor"]["monotonic_s"] == record["monotonic_anchor_s"]
    assert record["anchor_utc"].endswith("+00:00")
    assert record["clock_end"]["monotonic_s"] >= record["monotonic_anchor_s"]
    summary = load_traces(tmp_path)
    assert sum(summary["aligned_observed_union_s_by_session_boot"].values()) < 1
    assert summary["resources"][0]["cumulative_budget_offset_s"] == 32945


def test_wall_adjustment_does_not_relocate_monotonic_spans() -> None:
    """Reuse G's clock refusal; retained elapsed costs survive an unplaceable span."""
    row = {
        "worker": "growth",
        "session_id": "same",
        "process_identity": "boot:1",
        "boot_id": "boot",
        "invocation_id": "jump",
        "unix_anchor_s": 100,
        "monotonic_anchor_s": 0,
        "clock_end": {"unix_s": 200, "monotonic_s": 10},
        "outcome": "completed",
        "total": {"elapsed_s": 10},
        "phases": [
            {
                "id": 1,
                "parent": None,
                "phase": "growth.search",
                "start_s": 0,
                "elapsed_s": 10,
                "self_s": 10,
            }
        ],
        "aggregates": {"growth.search": {"calls": 1, "inclusive_s": 10, "self_s": 10}},
    }
    summary = summarize([row])
    assert summary["timeline"][0]["unix_start_s"] is None
    assert summary["costs"]["growth.search"]["inclusive_s"] == 10
    assert not summary["aligned_observed_union_s_by_session_boot"]
    assert summary["warnings"]


def test_static_report_reuses_operations_reader_without_dashboard_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The opt-in export joins G's existing summary; the ordinary CLI stays unchanged."""
    from dataclasses import dataclass

    from chipiron.environments.morpion.bootstrap import performance_report

    @dataclass
    class Summary:
        timeline: list[dict[str, Any]]
        warnings: list[str]
        diagnostics: dict[str, Any]

    monkeypatch.setattr(
        performance_report,
        "load_performance_summary",
        lambda _: Summary(
            [
                {
                    "Stage": "wait",
                    "Worker": "training_worker",
                    "Wait reason": "learning_boundary",
                }
            ],
            ["partial legacy evidence"],
            {"evidence_complete": False},
        ),
    )
    monkeypatch.setenv(trace.ENV, str(tmp_path / "diag"))
    with trace.trace_scope("growth"), observation.phase("growth.search"):
        pass
    assert (
        performance_report.main([
            "--work-dir",
            str(tmp_path),
            "--phases",
            "--trace-dir",
            str(tmp_path / "diag"),
        ])
        == 0
    )
    value = json.loads(capsys.readouterr().out)
    assert value["operations"]["timeline"][0]["Wait reason"] == "learning_boundary"
    assert value["operations"]["warnings"] == ["partial legacy evidence"]
    assert (
        performance_report.main([
            "--work-dir",
            str(tmp_path),
            "--phases",
            "--trace-dir",
            str(tmp_path / "diag"),
            "--html",
        ])
        == 0
    )
    assert "learning_boundary" in capsys.readouterr().out


def test_cumulative_survives_rollover_restart_and_unclosed_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detail collisions cannot erase totals; a lost end never invents elapsed time."""
    monkeypatch.setenv(trace.ENV, str(tmp_path))
    monkeypatch.setattr(trace, "_slot", lambda _: 0)
    monkeypatch.setattr(trace, "process_identity", lambda: "boot-a:1:10")
    for _ in range(260):
        with (
            trace.trace_scope("growth", job_id=0),
            observation.phase("worker.boundary_refusal_wait"),
            observation.phase("growth.search"),
        ):
            observation.count("dispatch.no_work_reported")
    trace.PhaseTrace(tmp_path, "growth")  # Simulated interrupted invocation.
    monkeypatch.setattr(trace, "process_identity", lambda: "boot-b:2:20")
    with (
        trace.trace_scope("growth", job_id=0),
        observation.phase("worker.boundary_refusal_wait"),
        observation.phase("growth.search"),
    ):
        observation.count("dispatch.progress_reported")
        completed = observation.CURRENT.get()
    assert isinstance(completed, trace.PhaseTrace)
    completed.persist("completed")  # Repeated final flush cannot double-count.
    summary = load_traces(tmp_path)
    [total] = summary["cumulative"]
    assert summary["records"] == 1
    assert total["counts"]["started"] == 262
    assert total["counts"]["completed"] == 261
    assert total["counts"]["unclosed"] == 1
    assert total["counts"]["process_segments"] == 2
    assert total["aggregates"]["growth.search"]["calls"] == 261
    assert total["aggregates"]["worker.boundary_refusal_wait"]["calls"] == 261
    assert total["counters"]["dispatch.no_work_reported"] == 260
    assert total["first_anchor"]["boot_id"] == "boot-a"
    assert total["last_anchor"]["boot_id"] == "boot-b"
    assert total["pending_invocation"] is None
    assert any("totals partial" in warning for warning in summary["warnings"])
    assert "Cumulative observed totals" in render_html(summary)
    assert "dispatch.no_work_reported" in render_html(summary)


@pytest.mark.parametrize(
    "damage",
    [
        "malformed",
        "linked",
        "linked_temp",
        "linked_lock",
        "capacity",
        "disk",
        "partial",
        "source",
    ],
)
def test_cumulative_loss_keeps_prior_bytes_and_scientific_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """Never reset invalid history, follow links, or mask science on partial writes."""
    from contextlib import contextmanager

    from chipiron.environments.morpion.bootstrap import runtime_performance as runtime

    monkeypatch.setenv(trace.ENV, str(tmp_path))
    with trace.trace_scope("growth"):
        observation.count("prior")
    root = tmp_path / "pipeline/performance/runtime"
    path = root / "cumulative-growth.json"
    if damage == "malformed":
        path.write_text("{")
    elif damage.startswith("linked"):
        target = tmp_path / "foreign"
        linked_path = path.with_suffix(
            {"linked": ".json", "linked_temp": ".tmp", "linked_lock": ".lock"}[damage]
        )
        target.write_text("foreign")
        linked_path.unlink(missing_ok=True)
        linked_path.symlink_to(target)
    elif damage == "capacity":
        monkeypatch.setattr(runtime, "MAX_SUMMARY_BYTES", 16)
    elif damage == "source":
        monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_SOURCE", "changed-source")
    elif damage == "partial":
        original_open = Path.open

        @contextmanager
        def partial_open(candidate: Path, *args: Any, **kwargs: Any) -> Iterator[Any]:
            with original_open(candidate, *args, **kwargs) as stream:

                class ShortWriter:
                    def write(self, raw: str) -> int:
                        return stream.write(raw[: len(raw) // 2])

                yield ShortWriter() if candidate == path.with_suffix(".tmp") else stream

        monkeypatch.setattr(Path, "open", partial_open)
    else:
        original = Path.replace

        def fail_summary(source: Path, target: Path) -> Path:
            if target == path:
                message = "disk full"
                raise OSError(message)
            return original(source, target)

        monkeypatch.setattr(Path, "replace", fail_summary)
    previous = path.read_bytes()
    error = RuntimeError("original science")
    with pytest.raises(RuntimeError) as caught, trace.trace_scope("growth"):
        raise error
    assert caught.value is error
    assert path.read_bytes() == previous
    assert (root / "cumulative-growth.gap").is_file()
    assert load_traces(tmp_path)["warnings"]
    if damage.startswith("linked"):
        assert target.read_text() == "foreign"


@pytest.mark.parametrize("damage", ["none", "missing", "finish", "emit"])
def test_boundary_observation_loss_preserves_primary_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """A failed cleanup keeps measured timestamps, or an explicit gap, and its error."""
    from chipiron.environments.morpion.bootstrap import runtime_performance as runtime

    monkeypatch.setenv(trace.ENV, str(tmp_path))
    measured = {
        "process_identity": runtime.process_identity(),
        "started_unix_s": 100,
        "finished_unix_s": 102,
        "elapsed_s": 2.0,
        "cpu_s": 0.25,
        "children_cpu_s": None,
    }

    def finish(_: Any) -> dict[str, object]:
        if damage == "finish":
            message = "secondary measurement failure"
            raise OSError(message)
        return {} if damage == "missing" else measured.copy()

    def refuse(*_: Any) -> None:
        message = "secondary emission failure"
        raise OSError(message)

    monkeypatch.setattr(runtime, "optional_finish", finish)
    if damage == "emit":
        monkeypatch.setattr(runtime, "observe_worker_boundary", refuse)
    original = ValueError("original cleanup failure")
    rng = random.getstate()
    with (
        pytest.raises(ValueError) as caught,
        trace.trace_scope("growth", experiment_id=str(tmp_path)),
        runtime.measured_worker_boundary(tmp_path, "growth", 1, "worker_cleanup"),
    ):
        raise original
    assert caught.value is original and random.getstate() == rng
    summary = load_traces(tmp_path)
    [total] = summary["cumulative"]
    assert total["counts"]["failed"] == 1
    assert total["pending_invocation"] is None
    assert summary["warnings"]
    if damage == "none":
        assert total["boundaries"]["worker_cleanup"] == {
            "calls": 1,
            "failed": 1,
            "elapsed_s": 2.0,
            "cpu_s": 0.25,
        }
        cursor = total["boundary_cursors"]["worker_cleanup"]
        assert (cursor["started_unix_s"], cursor["finished_unix_s"]) == (100, 102)
        assert "failed boundary" in render_html(summary)
    else:
        assert not total.get("boundaries")
        assert any("totals partial" in warning for warning in summary["warnings"])


def test_cumulative_killed_writer_releases_ownership_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Active writer is excluded; SIGKILL leaves a recoverable, visibly lost update."""
    import select
    import subprocess
    import sys

    monkeypatch.setenv(trace.ENV, str(tmp_path))
    with trace.trace_scope("growth"):
        observation.count("prior")
    path = tmp_path / "pipeline/performance/runtime/cumulative-growth.json"
    previous = path.read_bytes()
    # The child uses exactly the observer ownership seam, with no scientific work.
    script = (
        "import signal,sys; from pathlib import Path; "
        "from chipiron.environments.morpion.bootstrap.runtime_performance "
        "import _summary_writer; "
        "owner=_summary_writer(Path(sys.argv[1])); temporary=owner.__enter__(); "
        "temporary.write_text('partial'); print('ready',flush=True); signal.pause()"
    )
    with subprocess.Popen(
        [sys.executable, "-B", "-c", script, str(path)], stdout=subprocess.PIPE
    ) as child:
        try:
            assert child.stdout is not None
            ready, _, _ = select.select([child.stdout], [], [], 3)
            assert ready and child.stdout.readline() == b"ready\n"
            lock_inode = path.with_suffix(".lock").stat().st_ino
            with trace.trace_scope("growth"):
                observation.count("contended_update")
            assert path.read_bytes() == previous
            assert path.with_suffix(".tmp").read_text() == "partial"
        finally:
            child.kill()
            child.wait(timeout=3)
    assert child.returncode == -9
    assert path.with_suffix(".tmp").read_text() == "partial"
    with trace.trace_scope("growth"):
        observation.count("restarted_update")
    [total] = load_traces(tmp_path)["cumulative"]
    assert total["counts"]["completed"] == 2
    assert total["counters"] == {"prior": 1, "restarted_update": 1}
    assert not path.with_suffix(".tmp").exists()
    assert path.with_suffix(".lock").stat().st_ino == lock_inode
    assert path.with_suffix(".gap").exists()
    assert any("totals partial" in item for item in load_traces(tmp_path)["warnings"])


def test_cumulative_boundary_rollover_restart_and_duplicate_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing measured intervals survive collisions, duplicate delivery and restart."""
    from chipiron.environments.morpion.bootstrap import runtime_performance as runtime

    monkeypatch.setenv(trace.ENV, str(tmp_path))
    monkeypatch.setattr(runtime, "_slot", lambda _: 0)
    monkeypatch.setattr(trace, "process_identity", lambda: "boot-a:1:10")
    with trace.trace_scope("growth", experiment_id=str(tmp_path)):
        pass
    measurement: dict[str, object] = {
        "process_identity": "boot-a:1:10",
        "started_unix_s": 100,
        "finished_unix_s": 102,
        "elapsed_s": 2.0,
        "cpu_s": 0.25,
        "children_cpu_s": None,
        "evidence_status": "completed",
    }
    for job in range(1, 261):
        for stage in runtime.SUMMARY_BOUNDARIES:
            runtime.observe_worker_boundary(tmp_path, "growth", job, stage, measurement)
            runtime.observe_worker_boundary(tmp_path, "growth", job, stage, measurement)
    monkeypatch.setattr(trace, "process_identity", lambda: "boot-b:2:20")
    with trace.trace_scope("growth", experiment_id=str(tmp_path)):
        pass
    measurement.update(process_identity="boot-b:2:20", evidence_status="incomplete")
    runtime.observe_worker_boundary(tmp_path, "growth", 1, "worker_poll", measurement)
    runtime.observe_worker_boundary(tmp_path, "growth", 1, "worker_poll", measurement)
    [total] = load_traces(tmp_path)["cumulative"]
    assert total["boundaries"]["worker_cleanup"] == {
        "calls": 260,
        "completed": 260,
        "elapsed_s": 520.0,
        "cpu_s": 65.0,
    }
    assert total["boundaries"]["worker_poll"] == {
        "calls": 261,
        "completed": 260,
        "incomplete": 1,
        "elapsed_s": 522.0,
        "cpu_s": 65.25,
    }
    assert total["boundary_cursors"]["worker_poll"]["started_unix_s"] == 100
    assert total["counts"]["process_segments"] == 2
    assert total["counts"]["completed"] == 2  # Boundary writes are not invocations.
    assert "worker_cleanup" in render_html(load_traces(tmp_path))
    previous = total["boundaries"]
    # An old process cannot replay its boundary into the current process segment.
    measurement["process_identity"] = "boot-a:1:10"
    runtime.observe_worker_boundary(tmp_path, "growth", 261, "worker_poll", measurement)
    assert load_traces(tmp_path)["cumulative"][0]["boundaries"] == previous
    assert load_traces(tmp_path)["warnings"]
