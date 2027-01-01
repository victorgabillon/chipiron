"""Cleanup observations distinguish executed operations without changing authority."""

import random
import sys
import time
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.bootstrap import observation
from chipiron.environments.morpion.bootstrap import live_worker, persistent_worker
from chipiron.environments.morpion.bootstrap import performance_trace as trace
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.phase_report import load_traces
from tests.environments.test_morpion_live_consumer_authority import (
    consumer as consumer,
)
from tests.environments.test_morpion_live_consumer_authority import (
    live_fixture as live_fixture,
)
from tests.environments.test_morpion_live_consumer_authority import (
    monitored as monitored,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def cleanup_world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Only replace operation bodies; run the actual ordering and phase collector."""
    import torch

    from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
        state_split,
        state_split_cache,
    )

    world = SimpleNamespace(
        events=[], clock=0.0, cuda=True, survivors=False, children=False, fail=None
    )

    def operation(name: str, result: Any = None) -> Any:
        world.events.append(name)
        world.clock += 1.0
        if world.fail is not None and world.fail[0] == name:
            raise world.fail[1]
        return result

    monkeypatch.setattr(
        state_split, "_split", SimpleNamespace(cache_clear=lambda: operation("split"))
    )
    monkeypatch.setattr(
        state_split_cache,
        "_cached",
        SimpleNamespace(cache_clear=lambda: operation("cached")),
    )
    monkeypatch.setattr(
        persistent_worker, "gc", SimpleNamespace(collect=lambda: operation("gc", 7))
    )
    monkeypatch.setattr(
        torch,
        "cuda",
        SimpleNamespace(
            is_initialized=lambda: operation("cuda_check", world.cuda),
            synchronize=lambda: operation("cuda_sync"),
            empty_cache=lambda: operation("cuda_empty"),
        ),
    )

    def session(pid: int) -> int:
        if pid == 4:
            raise ProcessLookupError
        return 1 if pid == 0 or world.survivors else 2

    monkeypatch.setattr(
        persistent_worker, "os", SimpleNamespace(getpid=lambda: 1, getsid=session)
    )
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(
            process_iter=lambda: operation(
                "session_scan", [SimpleNamespace(pid=pid) for pid in (1, 2, 4)]
            ),
            Process=lambda: SimpleNamespace(
                children=lambda *, recursive: operation(
                    "children_scan", [2] if world.children else []
                )
            ),
        ),
    )
    monkeypatch.setattr(
        trace,
        "time",
        SimpleNamespace(
            monotonic=lambda: world.clock,
            process_time=lambda: world.clock,
            time=time.time,
            time_ns=time.time_ns,
        ),
    )
    return world


@pytest.mark.parametrize("cuda", [False, True])
def test_cleanup_costs_are_separate_and_inclusive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_world: SimpleNamespace,
    cuda: bool,
) -> None:
    """Known fake durations verify nesting, actual calls and conditional omissions."""
    cleanup_world.cuda = cuda
    monkeypatch.setenv(trace.ENV, str(tmp_path))
    rng = random.getstate()
    with trace.trace_scope("dataset_worker"):
        persistent_worker._cleanup()
    [total] = load_traces(tmp_path)["cumulative"]
    phases = total["aggregates"]
    leaves = {
        "split_caches": 2.0,
        "gc": 1.0,
        "cuda_check": 1.0,
        "session_scan": 1.0,
        "children_scan": 1.0,
    }
    if cuda:
        leaves.update(cuda_synchronize=1.0, cuda_empty_cache=1.0)
    for name, duration in leaves.items():
        assert phases[f"worker.cleanup.{name}"] == {
            "calls": 1,
            "inclusive_s": duration,
            "self_s": duration,
            "cpu_s": duration,
            "failures": 0,
        }
    assert phases["worker.cleanup"]["inclusive_s"] == sum(leaves.values())
    assert phases["worker.cleanup"]["self_s"] == 0
    assert len(phases) == len(leaves) + 1
    assert total["counters"] == {
        "cleanup.split_cache_clears": 2,
        "cleanup.gc_collected": 7,
        "cleanup.cuda_initialized" if cuda else "cleanup.cuda_uninitialized": 1,
        "cleanup.session_processes_scanned": 3,
        "cleanup.session_survivors": 0,
        "cleanup.children_seen": 0,
    }
    assert cleanup_world.events == [
        "split",
        "cached",
        "gc",
        "cuda_check",
        *(["cuda_sync", "cuda_empty"] if cuda else []),
        "session_scan",
        "children_scan",
    ]
    assert random.getstate() == rng


@pytest.mark.parametrize("survivor", ["session", "child"])
def test_cleanup_refusal_preserves_short_circuit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_world: SimpleNamespace,
    survivor: str,
) -> None:
    """A session survivor still prevents the later child scan and idle success."""
    cleanup_world.survivors = survivor == "session"
    cleanup_world.children = survivor == "child"
    monkeypatch.setenv(trace.ENV, str(tmp_path))
    with (
        pytest.raises(ValueError, match="left child processes"),
        trace.trace_scope("dataset_worker"),
    ):
        persistent_worker._cleanup()
    [total] = load_traces(tmp_path)["cumulative"]
    assert total["counts"]["failed"] == 1
    assert total["aggregates"]["worker.cleanup"]["failures"] == 1
    if survivor == "session":
        assert "children_scan" not in cleanup_world.events
        assert "worker.cleanup.children_scan" not in total["aggregates"]
        assert total["counters"]["cleanup.children_scan_skipped"] == 1
        assert total["counters"]["cleanup.session_survivors"] == 1
    else:
        assert total["counters"]["cleanup.children_seen"] == 1


@pytest.mark.parametrize(
    "operation",
    [
        "split",
        "cached",
        "gc",
        "cuda_check",
        "cuda_sync",
        "cuda_empty",
        "session_scan",
        "children_scan",
    ],
)
@pytest.mark.parametrize("error_type", [ValueError, SystemExit])
def test_cleanup_primary_failure_stops_later_operations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_world: SimpleNamespace,
    operation: str,
    error_type: type[BaseException],
) -> None:
    """Original exceptions, including supervised signals, remain authoritative."""
    primary = error_type("primary cleanup failure")
    cleanup_world.fail = (operation, primary)
    monkeypatch.setenv(trace.ENV, str(tmp_path))
    with pytest.raises(error_type) as caught, trace.trace_scope("dataset_worker"):
        persistent_worker._cleanup()
    assert caught.value is primary and cleanup_world.events[-1] == operation
    [total] = load_traces(tmp_path)["cumulative"]
    assert total["aggregates"]["worker.cleanup"]["failures"] == 1
    assert total["pending_invocation"] is None


def test_disabled_cleanup_observer_has_no_collection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_world: SimpleNamespace,
) -> None:
    """Disabled observations add no observer clocks, resource reads or files."""
    monkeypatch.delenv(trace.ENV, raising=False)
    monkeypatch.setattr(trace, "PhaseTrace", lambda *_: pytest.fail("collector"))
    persistent_worker._cleanup()
    assert len(cleanup_world.events) == 8
    assert list(tmp_path.iterdir()) == [] and observation.CURRENT.get() is None


def test_cleanup_totals_survive_detail_rollover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_world: SimpleNamespace,
) -> None:
    """Existing bounded summaries retain these costs after diagnostic rows expire."""
    monkeypatch.setenv(trace.ENV, str(tmp_path))
    monkeypatch.setattr(trace, "MAX_ROWS", 1)
    monkeypatch.setattr(trace, "_slot", lambda _: 0)
    for _ in range(3):
        with trace.trace_scope("dataset_worker"):
            persistent_worker._cleanup()
    [total] = load_traces(tmp_path)["cumulative"]
    assert total["aggregates"]["worker.cleanup"]["calls"] == 3
    assert total["aggregates"]["worker.cleanup"]["inclusive_s"] == 24
    assert total["counters"]["cleanup.split_cache_clears"] == 6
    assert total["counters"]["cleanup.gc_collected"] == 21
    assert len(cleanup_world.events) == 24
    assert (
        len(list((tmp_path / "pipeline/performance/runtime").glob("trace-*.json"))) == 1
    )


def test_dispatch_false_is_not_an_allocation_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real loop retains cleanup, refusal handling and honest Boolean counters."""
    from tests.environments.test_morpion_persistent_workers import (
        test_live_boundary_and_dispatch_observations_preserve_cleanup as exercise,
    )

    exercise(tmp_path, monkeypatch)
    [total] = load_traces(tmp_path)["cumulative"]
    assert total["counters"]["dispatch.false_return_work_unknown"] == 1
    assert total["aggregates"]["worker.dispatch"]["calls"] == 3
    # This span records the thrown typed contention too; dispatch.failed does not.
    assert total["aggregates"]["worker.dispatch"]["failures"] == 1
    assert "dispatch.failed" not in total["counters"]
    assert total["aggregates"]["worker.dispatch_identity"]["calls"] == 3


def test_live_dataset_admission_and_finish_are_distinct(
    consumer: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Actual accepted rows and native preparation complete their original live job."""
    from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json

    f = consumer
    atomic_json(
        f.paths.pipeline_dir / "worker_processes/dataset_worker.json",
        {
            "identity": f.identity,
            "phase": "running",
            "job_started_monotonic_s": time.monotonic(),
        },
    )
    monkeypatch.setenv(trace.ENV, str(f.paths.work_dir))
    assert live_worker.run_live_dataset(f.args, f.paths, f.incarnation, f.identity)
    [total] = load_traces(f.paths.work_dir)["cumulative"]
    assert total["counters"]["dataset.admitted"] == 1
    assert total["counters"]["dataset.finished"] == 1
    assert "dataset.retirement.admitted" not in total["counters"]
    assert not any(
        key.startswith("dataset.returned_false") for key in total["counters"]
    )
    assert f.paths.run_state_path.read_bytes() == f.recovery


@pytest.mark.parametrize("outcome", ["completed", "deferred", "failed"])
def test_live_retirement_admission_precedes_false_return(
    consumer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """Real live ownership/admit/finish distinguishes retirement from no generation.

    The per-key storage operation is controlled; its admitted authority, original
    error and subsequent Dataset False branch all execute their production paths.
    """
    from chipiron.environments.morpion.bootstrap import (
        continuous_publication,
        prepared_dataset,
        prepared_dataset_storage,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        growth_receipt_ownership,
    )

    f = consumer
    monkeypatch.setenv(trace.ENV, str(f.paths.work_dir))
    monkeypatch.setattr(
        prepared_dataset_storage,
        "entries",
        lambda _state: {"fixture-key": {"phase": "COMPLETE"}},
    )
    monkeypatch.setattr(
        continuous_publication, "dispatch_generation", lambda *_a, **_kw: None
    )
    primary = RuntimeError("primary retirement failure")
    calls = []

    def retire(*_: Any, **__: Any) -> bool:
        with growth_receipt_ownership(f.paths):
            root = live_worker.live_state.read_owned(f.paths, f.incarnation)
            assert root["workers"]["dataset_worker"]["job"] is not None
        calls.append("retirement")
        if outcome == "failed":
            raise primary
        return outcome == "completed"

    monkeypatch.setattr(prepared_dataset, "retire", retire)
    if outcome == "failed":
        with pytest.raises(RuntimeError) as caught:
            live_worker.run_live_dataset(f.args, f.paths, f.incarnation, f.identity)
        assert caught.value is primary
    else:
        assert not live_worker.run_live_dataset(
            f.args, f.paths, f.incarnation, f.identity
        )
    assert calls == ["retirement"]
    [total] = load_traces(f.paths.work_dir)["cumulative"]
    counters = total["counters"]
    assert counters["dataset.retirement.admitted"] == 1
    assert counters["dataset.retirement.keys_attempted"] == 1
    assert "dataset.admitted" not in counters
    if outcome == "failed":
        assert "dataset.retirement.finished" not in counters
        assert not any(key.startswith("dataset.returned_false") for key in counters)
        assert total["aggregates"]["dataset.retirement"]["failures"] == 1
    else:
        assert counters[f"dataset.retirement.keys_{outcome}"] == 1
        assert counters["dataset.retirement.finished"] == 1
        assert counters["dataset.returned_false.no_generation"] == 1
    with growth_receipt_ownership(f.paths):
        root = live_worker.live_state.read_owned(f.paths, f.incarnation)
        assert (root["workers"]["dataset_worker"]["job"] is not None) == (
            outcome == "failed"
        )
    assert f.paths.run_state_path.read_bytes() == f.recovery


@pytest.mark.parametrize(
    "reason", ["phase_not_running", "no_generation", "input_requested"]
)
def test_dataset_false_reason_does_not_infer_worklessness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """Exercise the actual early branches without a new return or scheduling protocol."""
    from chipiron.environments.morpion.bootstrap import (
        continuous_publication,
        live_source,
    )

    identity = {"fixture": True}
    root = {
        "phase": "PAUSED" if reason == "phase_not_running" else "RUNNING",
        "workers": {"dataset_worker": {"identity": identity, "job": None}},
    }
    calls = []
    monkeypatch.setenv(trace.ENV, str(tmp_path))
    monkeypatch.setattr(
        live_worker,
        "_retire_live_inputs",
        lambda *_: calls.append("retirement_checked"),
    )
    monkeypatch.setattr(
        live_worker, "growth_receipt_ownership", lambda *_a, **_kw: nullcontext()
    )
    monkeypatch.setattr(live_worker.live_state, "read_owned", lambda *_: root)
    monkeypatch.setattr(live_worker.live_state, "scientific_state", lambda *_: object())
    monkeypatch.setattr(
        continuous_publication,
        "dispatch_generation",
        lambda *_a, **_kw: None if reason == "no_generation" else 2,
    )
    monkeypatch.setattr(continuous_publication, "source", lambda *_: object())
    monkeypatch.setattr(live_source, "input_reference", lambda *_: None)
    monkeypatch.setattr(
        live_worker.live_state,
        "request_input_owned",
        lambda *_: calls.append("input_requested"),
    )
    assert not live_worker.run_live_dataset(
        SimpleNamespace(),
        MorpionBootstrapPaths.from_work_dir(tmp_path),
        "fixture",
        identity,
    )
    [total] = load_traces(tmp_path)["cumulative"]
    assert total["counters"] == {f"dataset.returned_false.{reason}": 1}
    assert calls == [
        "retirement_checked",
        *(["input_requested"] if reason == "input_requested" else []),
    ]
