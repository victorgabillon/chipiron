"""Collection alone must never count as complete CI execution."""

import importlib.util
import json
import os
import selectors
import subprocess
import sys
import time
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
def test_reporter_refuses_lost_workers(metrics: ModuleType, tmp_path: Path) -> None:
    """An otherwise successful empty worker pool cannot satisfy its declared plan."""
    recorder = metrics.TestMetrics()
    recorder.execution_plan = {"workers": 4, "distribution": "loadfile"}
    output = tmp_path / "metrics.json"
    assert metrics.write_report(recorder, 0, 0.0, output) == 1
    assert json.loads(output.read_text())["execution_errors"] == [
        "Unexpected xdist worker count"
    ]


@pytest.mark.fast
@pytest.mark.parametrize("collect_only", [False, True])
def test_reporter_preserves_real_execution_and_collection(
    tmp_path: Path, collect_only: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real passes/skips and intentional collection-only runs retain distinct evidence."""
    (tmp_path / "test_probe.py").write_text(
        "import pytest\n@pytest.mark.fast\ndef test_ok(): pass\n"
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
    assert report["fast_ids"] == ["test_probe.py::test_ok"]
    assert report["collect_only"] is collect_only
    assert report["execution_errors"] == []
    assert bool(report["reports"]) is not collect_only


@pytest.mark.fast
@pytest.mark.parametrize("workers", [0, 2, 8])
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
    assert report["execution_plan"]["workers"] == workers
    assert {r["worker_id"] for r in report["reports"]} <= (
        set(report["worker_collections"]) or {"master"}
    )
    failure = tmp_path / ".ci-reports/first-failure.json"
    assert failure.exists() is fails
    if fails:
        first = json.loads(failure.read_text())
        assert first["nodeid"] == "test_probe.py::test_result"
        assert first["phase"] == "call"
        assert "assert False" in first["longrepr"]
        assert "First failing test: test_probe.py::test_result" in result.stdout


@pytest.mark.fast
@pytest.mark.parametrize("distribution,workers", [("loadfile", 8), ("load", 3)])
def test_local_worker_distribution(
    tmp_path: Path, distribution: str, workers: int
) -> None:
    """Real xdist workers execute separate files or independent parameter cases."""
    if distribution == "loadfile":
        for i in range(workers):
            (tmp_path / f"test_{i}.py").write_text(
                "import time\ndef test_ok(): time.sleep(0.02)\n"
            )
    else:
        (tmp_path / "test_cases.py").write_text(
            "import pytest, time\n@pytest.mark.parametrize('case', range(3))\n"
            "def test_ok(case): time.sleep(0.02)\n"
        )
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "metrics.json"
    env = {
        **os.environ,
        "PYTHONPATH": str(root),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_PLUGINS": "scripts.ci_test_metrics,xdist.plugin",
        "CI_TEST_METRICS_OUTPUT": str(output),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-n",
            str(workers),
            "--dist=" + distribution,
            "--max-worker-restart=0",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text())
    assert report["execution_plan"] == {
        "workers": workers,
        "distribution": distribution,
    }
    assert len(report["selected_ids"]) == workers
    assert len(report["reports"]) == 3 * workers
    assert {r["worker_id"] for r in report["reports"]} == {
        f"gw{i}" for i in range(workers)
    }


@pytest.mark.fast
def test_local_torch_thread_plan_is_explicit(tmp_path: Path) -> None:
    """The opt-in test process cap uses the native helper before any model work."""
    (tmp_path / "test_threads.py").write_text(
        "import torch\ndef test_threads():\n"
        " assert torch.get_num_threads() == torch.get_num_interop_threads() == 1\n"
    )
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "metrics.json"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(root), str(root / "src"))),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_PLUGINS": "scripts.ci_test_metrics",
        "CI_TEST_METRICS_OUTPUT": str(output),
    }
    result = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "--ci-torch-threads=1"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(output.read_text())["torch_threads"] == 1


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
    assert (
        assignment["tests/new.py::test_new[one]"]
        == assignment["tests/new.py::test_new[two]"]
    )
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
        lambda profile="pedantic": {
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
def test_final_accounting_witness_uses_existing_serial_shard(
    metrics: ModuleType,
) -> None:
    """Keep the composed real-process deadline witness in the isolation lane."""
    path = "tests/environments/test_morpion_live_final_accounting.py"
    ids = [
        path + "::test_final_cut_native_receipt_and_managed_close[normal]",
        path + "::test_final_cut_native_receipt_and_managed_close[verify_interrupted]",
    ]
    assigned = metrics.assign_shards(ids, 6, "normal", workers=[1, 3, 3, 3, 3, 3])
    assert set(assigned) == set(ids)
    assert set(assigned.values()) == {0}


@pytest.mark.fast
def test_capacity_placement_isolates_process_witnesses_and_orders_feedback(
    metrics: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use actual slots, retain fixture islands, and never lose or repeat work."""
    costs = {f"case_{i}.py": 20 - i for i in range(18)}
    costs.update({"sensitive.py": 30, "contract.py": 0.1})
    monkeypatch.setattr(
        metrics,
        "duration_plan",
        lambda profile="normal": {
            "split_nodeids": [],
            "seconds_by_unit": costs,
            "isolated_files": ["sensitive.py"],
            "feedback_files": ["contract.py"],
        },
    )
    ids = [f"{path}::test_{case}" for path in costs for case in ("b", "a")]
    capacities = [1, 3, 3]
    assigned = metrics.assign_shards(ids, 3, "normal", workers=capacities)
    assert assigned == metrics.assign_shards(
        list(reversed(ids)), 3, "normal", workers=capacities
    )
    assert assigned["sensitive.py::test_a"] == 0
    selections = [
        metrics.select_shard(ids, i, 3, "normal", workers=capacities) for i in range(3)
    ]
    assert Counter(n for group in selections for n in group) == Counter(ids)
    for path in costs:
        group = selections[assigned[path + "::test_b"]]
        assert [n for n in group if n.startswith(path + "::")] == [
            path + "::test_b",
            path + "::test_a",
        ]
    assert selections[assigned["contract.py::test_a"]][:2] == [
        "contract.py::test_b",
        "contract.py::test_a",
    ]
    assert assigned != metrics.assign_shards(ids, 3, "normal", workers=2)
    assert metrics.worker_counts(4, 3) == [4, 4, 4]
    for invalid in (True, 0, 5, [1, 3], [1, True, 3], [1, 2.5, 3], "3"):
        with pytest.raises(ValueError, match="capacities"):
            metrics.assign_shards(ids, 3, "normal", workers=invalid)


@pytest.mark.fast
def test_loadfile_regrouping_cannot_invent_parallel_capacity(
    metrics: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two split units colocated on a runner consume one loadfile worker."""
    ids = [
        "same.py::test_a",
        "same.py::test_b",
        "same.py::test_c",
        "other.py::test_a",
        "tail.py::test_a",
    ]
    monkeypatch.setattr(
        metrics,
        "duration_plan",
        lambda profile="normal": {
            "split_nodeids": ids[:3],
            "seconds_by_unit": {
                ids[0]: 10,
                ids[1]: 9,
                ids[2]: 8,
                "other.py": 7,
                "tail.py": 6,
            },
        },
    )
    # One runner provides two slots, but its same-file cases cannot split them.
    assert set(metrics.assign_shards(ids, 1, "normal", workers=2).values()) == {0}
    two = metrics.assign_shards(ids, 2, "normal", workers=2)
    assert two == dict(zip(ids, [0, 1, 1, 0, 1], strict=True))


@pytest.mark.fast
def test_normal_fixture_affinity_preserves_membership_order_and_pedantic(
    metrics: ModuleType, tmp_path: Path
) -> None:
    """Each mode earns one parent; ordinary and FULL cases retain exact identities."""
    plan = metrics.duration_plan("normal")
    groups = plan["affinity_groups"]
    members = [node for nodes in groups.values() for node in nodes]
    assert len(groups) == 4 and len(members) == len(set(members)) == 55
    split = plan["split_nodeids"]
    ids = [*members, *split, "tests/new.py::test_new"]
    assignment = metrics.assign_shards(ids, 6, "normal")
    assert assignment == metrics.assign_shards(list(reversed(ids)), 6, "normal")
    for unit, nodes in groups.items():
        assert len({assignment[node] for node in nodes}) == 1
        assert all(metrics.partition_unit(node, "normal") == unit for node in nodes)
    assert len({assignment[nodes[0]] for nodes in groups.values()}) == 4
    selections = [metrics.select_shard(ids, i, 6, "normal") for i in range(6)]
    assert Counter(n for selection in selections for n in selection) == Counter(ids)
    for nodes in groups.values():
        selected = selections[assignment[nodes[0]]]
        assert [node for node in selected if node in nodes] == nodes
    assert "affinity_groups" not in metrics.duration_plan("pedantic")
    for node in members:
        assert metrics.partition_unit(node) == node.split("::", 1)[0]
        assert metrics.partition_unit(node, "pedantic") == metrics.partition_unit(node)
    assert all(metrics.partition_unit(node, "normal") == node for node in split)
    global_split = metrics.duration_plan("pedantic")["split_nodeids"]
    assert all(
        metrics.partition_unit(node, "pedantic") == node for node in global_split
    )
    local_split = [node for node in split if node not in global_split]
    expected = {
        "tests/environments/test_morpion_fork.py::test_no_write_refusal[" + case + "]"
        for case in (
            "adam",
            "claim",
            "pin",
            "hardlink",
            "profile",
            "seal",
            "retired",
            "symlink",
        )
    } | {
        (
            "tests/environments/test_morpion_continuous_races.py::"
            "test_admitted_work_crosses_real_activation[extraction]"
        ),
        (
            "tests/environments/test_morpion_continuous_races.py::"
            "test_admitted_work_crosses_real_activation[cohort-acceptance]"
        ),
        (
            "tests/environments/test_morpion_continuous_races.py::"
            "test_fresh_cold_activation_then_nonzero_growth"
        ),
    }
    assert set(local_split) == expected
    assert all(
        metrics.partition_unit(node, "pedantic") == node.split("::", 1)[0]
        for node in local_split
    )

    # Drift reporting must use the same profile-local units as shard placement.
    recorder = metrics.TestMetrics()
    recorder.profile = "normal"
    recorder.selected = members + local_split
    recorder.reports = [
        {"nodeid": node, "phase": phase, "outcome": "passed", "duration": 1.0}
        for node in recorder.selected
        for phase in ("setup", "call", "teardown")
    ]
    output = tmp_path / "affinity.json"
    assert metrics.write_report(recorder, 0, time.monotonic(), output) == 0
    assert json.loads(output.read_text())["duration_drift"]["unknown_units"] == []


@pytest.mark.fast
@pytest.mark.parametrize(
    "fault",
    [
        "not_mapping",
        "unit",
        "nested_unit",
        "empty_name",
        "not_members",
        "single_member",
        "duplicate",
        "overlap",
        "cross_file",
        "split_member",
        "local_split_member",
        "invalid_member",
    ],
)
def test_duration_plan_rejects_malformed_or_ambiguous_affinity(
    metrics: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """A fixture group cannot silently steal a split case or cross file ownership."""
    unit = "tests/group.py::affinity:mode"
    nodes = ["tests/group.py::test_parent", "tests/group.py::test_child"]
    groups = {unit: nodes}
    split = []
    local_split = []
    if fault == "not_mapping":
        groups = []
    elif fault == "unit":
        groups = {"invalid": nodes}
    elif fault == "nested_unit":
        groups = {"tests/group.py::nested::affinity:mode": nodes}
    elif fault == "empty_name":
        groups = {"tests/group.py::affinity:": nodes}
    elif fault == "not_members":
        groups = {unit: nodes[0]}
    elif fault == "single_member":
        groups = {unit: nodes[:1]}
    elif fault == "duplicate":
        nodes.append(nodes[0])
    elif fault == "overlap":
        groups["tests/group.py::affinity:other"] = list(nodes)
    elif fault == "cross_file":
        nodes[1] = "tests/other.py::test_child"
    elif fault == "split_member":
        split = nodes[:1]
    elif fault == "local_split_member":
        local_split = nodes[:1]
    else:
        nodes[1] = None
    path = tmp_path / "durations.json"
    path.write_text(
        json.dumps({
            "schema": 2,
            "split_nodeids": split,
            "profiles": {
                "normal": {
                    "seconds_by_unit": {unit: 1},
                    "affinity_groups": groups,
                    "split_nodeids": local_split,
                }
            },
        })
    )
    monkeypatch.setattr(metrics, "PLAN_PATH", path)
    with pytest.raises((TypeError, ValueError), match="affinity"):
        metrics.duration_plan("normal")


@pytest.mark.fast
@pytest.mark.parametrize(
    "local",
    [
        "not-a-list",
        [None],
        ["tests/group.py"],
        ["tests/group.py::test_global"],
        ["tests/group.py::test_local"] * 2,
    ],
)
def test_duration_plan_rejects_malformed_or_duplicate_profile_splits(
    metrics: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local: object
) -> None:
    """Profile cases are additive and cannot duplicate global ownership."""
    path = tmp_path / "durations.json"
    path.write_text(
        json.dumps({
            "schema": 2,
            "split_nodeids": ["tests/group.py::test_global"],
            "profiles": {
                "normal": {
                    "seconds_by_unit": {"tests/group.py": 1},
                    "split_nodeids": local,
                }
            },
        })
    )
    monkeypatch.setattr(metrics, "PLAN_PATH", path)
    with pytest.raises((TypeError, ValueError), match="split"):
        metrics.duration_plan("normal")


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


@pytest.mark.fast
@pytest.mark.parametrize("phase", ["setup", "call", "teardown"])
def test_first_failure_has_immediate_detail_and_retains_first_receipt(
    metrics: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    phase: str,
) -> None:
    """The controller exposes the cause before session completion, once only."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    report = pytest.TestReport(
        nodeid="test_probe.py::test_first",
        location=("test_probe.py", 0, "test_first"),
        keywords={},
        outcome="failed",
        longrepr="PermissionError: diagnostic probe",
        when=phase,
    )
    metrics.record_first_failure(report)
    immediate = capsys.readouterr().out
    assert "First failing test: test_probe.py::test_first" in immediate
    assert "PermissionError: diagnostic probe" in immediate
    assert "::error::First failing test:" in immediate
    receipt_path = tmp_path / ".ci-reports/first-failure.json"
    original = receipt_path.read_bytes()
    assert json.loads(original)["phase"] == phase
    report.nodeid = "test_probe.py::test_later"
    report.longrepr = "a later failure"
    metrics.record_first_failure(report)
    assert capsys.readouterr().out == ""
    assert receipt_path.read_bytes() == original


@pytest.mark.fast
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("phase", ["setup", "call", "teardown"])
def test_failure_detail_arrives_before_unrelated_work_finishes(
    tmp_path: Path, phase: str, workers: int
) -> None:
    """The real installed-CI reporter flushes causes before its shard finishes."""
    probe = tmp_path / "test_probe.py"
    probe.write_text(
        "import time\nfrom pathlib import Path\nimport pytest\n"
        "@pytest.fixture\ndef resource():\n"
        f" if {phase!r} == 'setup': raise RuntimeError('actionable-setup')\n"
        " yield\n"
        f" if {phase!r} == 'teardown': raise RuntimeError('actionable-teardown')\n"
        "def test_first(resource):\n"
        f" if {phase!r} == 'call': raise RuntimeError('actionable-call')\n"
        "def test_later():\n"
        " deadline = time.monotonic() + 15\n"
        " while not Path('release').exists() and time.monotonic() < deadline:\n"
        "  time.sleep(0.02)\n"
        " assert Path('release').exists()\n"
    )
    root = Path(__file__).resolve().parents[2]
    environment = {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_PLUGINS": "xdist.plugin",
        "CHIPIRON_TEST_INSTALLED": "1",
    }
    environment.pop("CI_TEST_METRICS_OUTPUT", None)
    with subprocess.Popen(
        [
            sys.executable,
            str(root / "scripts/ci_test_metrics.py"),
            "-q",
            "-n",
            str(workers),
            "--dist=loadfile",
            str(probe),
        ],
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as process:
        assert process.stdout is not None
        output = b""
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                deadline = time.monotonic() + 10
                while f"actionable-{phase}".encode() not in output:
                    remaining = deadline - time.monotonic()
                    assert remaining > 0, output.decode()
                    assert selector.select(remaining), output.decode()
                    chunk = os.read(process.stdout.fileno(), 65536)
                    assert chunk, output.decode()
                    output += chunk
            assert b"First failing test:" in output
            assert process.poll() is None
            receipt = json.loads(
                (tmp_path / ".ci-reports/first-failure.json").read_text()
            )
            assert receipt["phase"] == phase
            assert f"actionable-{phase}" in receipt["longrepr"]
        finally:
            (tmp_path / "release").touch()
            tail, _ = process.communicate(timeout=20)
        assert process.returncode == 1, (output + tail).decode()
    metrics = json.loads((tmp_path / ".ci-reports/tests.json").read_text())
    assert metrics["exit_code"] == 1
    assert metrics["execution_errors"] == []
    assert len(metrics["selected_ids"]) == 2


@pytest.mark.fast
def test_unknown_cost_drift_is_observed_without_changing_selection(
    metrics: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown timing remains visible and cannot remove a selected test."""
    monkeypatch.setattr(
        metrics,
        "duration_plan",
        lambda profile="pedantic": {
            "split_nodeids": [],
            "seconds_by_unit": {"known.py": 3.0},
        },
    )
    recorder = metrics.TestMetrics()
    recorder.selected = ["known.py::test_a", "new.py::test_b"]
    recorder.reports = [
        {"nodeid": node, "phase": phase, "outcome": "passed", "duration": duration}
        for node, duration in zip(recorder.selected, [1.0, 2.0], strict=True)
        for phase in ("setup", "call", "teardown")
    ]
    output = tmp_path / "metrics.json"
    assert metrics.write_report(recorder, 0, time.monotonic(), output) == 0
    data = json.loads(output.read_text())
    assert data["selected_ids"] == recorder.selected
    assert data["duration_drift"] == {
        "unknown_units": ["new.py"],
        "unknown_phase_seconds": 6.0,
        "unknown_cost_share": 2 / 3,
    }
    recorder.collect_only = True
    recorder.reports = []
    assert metrics.write_report(recorder, 0, time.monotonic(), output) == 0
    assert (
        json.loads(output.read_text())["duration_drift"]["unknown_cost_share"] is None
    )
