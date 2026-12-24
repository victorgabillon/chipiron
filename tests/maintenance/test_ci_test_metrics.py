"""Collection alone must never count as complete CI execution."""

import importlib.util
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType


@pytest.fixture
def metrics() -> ModuleType:
    """Load the existing standalone reporter without changing import paths."""
    path = Path(__file__).resolve().parents[2] / "scripts/ci_test_metrics.py"
    spec = importlib.util.spec_from_file_location("metrics_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.fast
@pytest.mark.parametrize(
    "fault",
    [
        "missing_setup",
        "duplicate_setup",
        "missing_call",
        "extra_call",
        "missing_teardown",
        "duplicate_identity",
        "unexpected_test",
    ],
)
def test_execution_guard_refuses_incomplete_or_duplicate_evidence(
    metrics: ModuleType, fault: str
) -> None:
    """Missing work and repeated work both invalidate a purported full pass."""
    recorder = metrics.TestMetrics()
    recorder.selected = ["test_ok", "test_skip"]
    recorder.reports = [
        {"nodeid": "test_ok", "phase": phase, "outcome": "passed"}
        for phase in ("setup", "call", "teardown")
    ] + [
        {"nodeid": "test_skip", "phase": "setup", "outcome": "skipped"},
        {"nodeid": "test_skip", "phase": "teardown", "outcome": "passed"},
    ]
    assert recorder.execution_errors() == []
    if fault.startswith("missing_"):
        phase = fault.removeprefix("missing_")
        recorder.reports = [r for r in recorder.reports if r["phase"] != phase]
    elif fault == "duplicate_setup":
        recorder.reports.append(recorder.reports[0])
    elif fault == "extra_call":
        recorder.reports.append({
            "nodeid": "test_skip",
            "phase": "call",
            "outcome": "passed",
        })
    elif fault == "duplicate_identity":
        recorder.selected.append("test_ok")
    else:
        recorder.reports.append({
            "nodeid": "unselected",
            "phase": "setup",
            "outcome": "passed",
        })
    assert recorder.execution_errors()


@pytest.mark.fast
@pytest.mark.parametrize("collect_only", [False, True])
def test_reporter_preserves_real_execution_and_collection(
    tmp_path: Path, collect_only: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real passes/skips and intentional collection-only runs retain distinct evidence."""
    (tmp_path / "test_probe.py").write_text(
        "import pytest\ndef test_ok(): pass\n"
        "@pytest.mark.skip(reason='probe skip')\ndef test_skip(): pass\n"
    )
    script = Path(__file__).resolve().parents[2] / "scripts/ci_test_metrics.py"
    args = [sys.executable, str(script), "-q", "test_probe.py"]
    if collect_only:
        args.append("--collect-only")
    parent_output = tmp_path / "parent-metrics.json"
    parent_output.write_text("parent evidence")
    monkeypatch.setenv("CI_TEST_METRICS_OUTPUT", str(parent_output))
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "CI_TEST_METRICS_OUTPUT"
    }
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    result = subprocess.run(
        args, cwd=tmp_path, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert parent_output.read_text() == "parent evidence"
    report = json.loads((tmp_path / ".ci-reports/tests.json").read_text())
    assert len(report["selected_ids"]) == 2
    assert report["collect_only"] is collect_only
    assert report["execution_errors"] == []
    assert bool(report["reports"]) is not collect_only


@pytest.mark.fast
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("fails", [False, True])
def test_module_plugin_preserves_phases_and_exit_status(
    tmp_path: Path, workers: int, fails: bool
) -> None:
    """The integration observer records real distributed passes, skips and failures."""
    (tmp_path / "test_probe.py").write_text(
        f"import pytest\ndef test_result(): assert {not fails}\n"
        "@pytest.mark.skip(reason='probe skip')\ndef test_skip(): pass\n"
    )
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "integration.json"
    env = {
        **os.environ,
        "PYTHONPATH": str(root),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_PLUGINS": "scripts.ci_test_metrics,xdist.plugin",
        "CI_TEST_METRICS_OUTPUT": str(output),
    }
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-n", str(workers), "test_probe.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == int(fails), result.stdout + result.stderr
    report = json.loads(output.read_text())
    assert len(report["selected_ids"]) == 2
    assert report["execution_errors"] == []
    assert report["exit_code"] == int(fails)
    assert len(report["reports"]) == 5
    assert len(report["worker_collections"]) == workers
    failure = tmp_path / ".ci-reports/first-failure.json"
    assert failure.exists() is fails
    if fails:
        first = json.loads(failure.read_text())
        assert first["nodeid"] == "test_probe.py::test_result"
        assert first["phase"] == "call"
        assert "assert False" in first["longrepr"]
        assert "First failing test: test_probe.py::test_result" in result.stdout


@pytest.mark.fast
def test_duration_partition_keeps_every_current_id_and_splits_real_g100(
    metrics: ModuleType,
) -> None:
    """New tests cannot disappear; stale cost entries cannot create executions."""
    split = metrics.duration_plan()["split_nodeids"]
    ids = [
        *split,
        "tests/new.py::test_new[one]",
        "tests/new.py::test_new[two]",
        "tests/environments/test_morpion_growth_acceptance.py::test_other",
    ]
    assignment = metrics.assign_shards(ids, 4)
    assert assignment == metrics.assign_shards(list(reversed(ids)), 4)
    assert assignment[split[0]] != assignment[split[1]]
    assert assignment[ids[2]] == assignment[ids[3]]
    assert set(assignment) == set(ids)
    selections = [metrics.select_shard(ids, index, 4) for index in range(4)]
    assert Counter(n for selected in selections for n in selected) == Counter(ids)


@pytest.mark.fast
def test_expensive_file_starts_first_without_reordering_its_cases(
    metrics: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The xdist queue gets cost order while fixture/parameter order stays intact."""
    monkeypatch.setattr(
        metrics,
        "duration_plan",
        lambda: {
            "split_nodeids": [],
            "seconds_by_unit": {"slow.py": 100, "fast.py": 1, "stale.py": 500},
        },
    )
    ids = ["fast.py::test_a", "slow.py::test_z", "slow.py::test_a"]
    assert metrics.select_shard(ids, 0, 1) == [ids[1], ids[2], ids[0]]
    assert metrics.assign_shards([], 4) == {}
    with pytest.raises(ValueError, match="positive"):
        metrics.assign_shards(ids, 0)


@pytest.mark.fast
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("profile", ["normal", "pedantic"])
def test_reviewed_pedantic_marker_filters_individual_cases_before_sharding(
    tmp_path: Path, workers: int, profile: str
) -> None:
    """A long parameter leaves normal; its short sibling and complete FULL remain."""
    (tmp_path / "test_probe.py").write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('size',['small','large'])\n"
        "def test_case(size): pass\n"
    )
    (tmp_path / "conftest.py").write_text(
        "import ci_test_metrics\n"
        "def pytest_configure(config):\n"
        " ci_test_metrics.pedantic_plan = lambda: {"
        "'seconds_by_nodeid': {'test_probe.py::test_case[large]': 61}}\n"
    )
    script = Path(__file__).resolve().parents[2] / "scripts/ci_test_metrics.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "-q",
            "-n",
            str(workers),
            "--ci-profile=" + profile,
            "test_probe.py",
        ],
        cwd=tmp_path,
        env={
            key: value
            for key, value in os.environ.items()
            if key != "CI_TEST_METRICS_OUTPUT"
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / ".ci-reports/tests.json").read_text())
    small = "test_probe.py::test_case[small]"
    large = "test_probe.py::test_case[large]"
    assert report["profile"] == profile
    assert report["selected_ids"] == (
        [small] if profile == "normal" else [small, large]
    )
    assert report["deselected_ids"] == ([large] if profile == "normal" else [])
    assert report["pedantic_ids"] == [large]
    assert not report["execution_errors"]
    assert len(report["reports"]) == 3 * len(report["selected_ids"])


@pytest.mark.fast
@pytest.mark.parametrize("seconds", [60.0, 60.01])
def test_new_over_minute_case_is_reported_without_aborting_execution(
    tmp_path: Path, metrics: ModuleType, seconds: float
) -> None:
    """Record newly slow cases for review, without timing out a running test."""
    recorder = metrics.TestMetrics()
    recorder.selected = ["test_new"]
    recorder.reports = [
        {
            "nodeid": "test_new",
            "phase": phase,
            "outcome": "passed",
            "duration": duration,
        }
        for phase, duration in [("setup", 0.0), ("call", seconds), ("teardown", 0.0)]
    ]
    output = tmp_path / "metrics.json"
    assert metrics.write_report(recorder, 0, metrics.time.monotonic(), output) == 0
    report = json.loads(output.read_text())
    assert report["over_minute_cases"] == (
        {"test_new": seconds} if seconds > 60 else {}
    )


@pytest.mark.fast
@pytest.mark.parametrize("profile", ["normal", "pedantic"])
def test_unreviewed_pedantic_marker_refuses_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    """A hand-applied marker cannot silently remove an ordinary regression."""
    (tmp_path / "test_probe.py").write_text(
        "import pytest\n@pytest.mark.pedantic\n"
        "def test_unreviewed(): raise AssertionError('must not execute')\n"
    )
    parent_output = tmp_path / "parent-metrics.json"
    parent_output.write_text("parent evidence")
    monkeypatch.setenv("CI_TEST_METRICS_OUTPUT", str(parent_output))
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "CI_TEST_METRICS_OUTPUT"
    }
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[2] / "scripts/ci_test_metrics.py"),
            "--ci-profile=" + profile,
            "test_probe.py",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode != 0
    assert "Unreviewed pedantic case: test_probe.py::test_unreviewed" in (
        result.stdout + result.stderr
    )
    assert "must not execute" not in result.stdout + result.stderr
    assert parent_output.read_text() == "parent evidence"
