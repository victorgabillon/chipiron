"""Historical cost replay must preserve selection and reject incomplete evidence."""

import copy
import importlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

package = ModuleType("latency_fixture")
package.__path__ = [str(Path(__file__).resolve().parents[2] / "scripts")]
sys.modules[package.__name__] = package
latency = importlib.import_module("latency_fixture.ci_latency")
metrics = importlib.import_module("latency_fixture.ci_test_metrics")
pytestmark = pytest.mark.fast


def test_replay_uses_actual_workers_without_splitting_files() -> None:
    """Four workers shorten independent files, but cannot split one fixture."""
    ids = [f"test_{file}.py::test_{case}" for file in range(4) for case in range(4)]
    costs = dict.fromkeys(ids, 1.0)
    assert latency.replay(ids, costs, count_order=False, workers=1) == 16
    assert latency.replay(ids, costs, count_order=False, workers=2) == 8
    assert latency.replay(ids, costs, count_order=False, workers=4) == 4
    assert latency.replay(ids[:4], costs, count_order=False, workers=4) == 4
    with pytest.raises(ValueError, match="positive explicit worker"):
        latency.replay(ids, costs, count_order=False, workers=True)


def test_shared_queue_uses_fast_runner_without_dropping_fixture_groups() -> None:
    """A slow VM must not retain work that an idle VM could execute."""
    groups = {f"fixture-{i}": 10.0 for i in range(8)}
    fixed = latency.runner_queue_projection(
        groups,
        groups,
        [1.0, 0.5],
        workers=2,
        placement={name: i % 2 for i, name in enumerate(groups)},
    )
    dynamic = latency.runner_queue_projection(groups, groups, [1.0, 0.5], workers=2)
    assert max(fixed["runner_test_seconds"]) == 40
    assert max(dynamic["runner_test_seconds"]) == 30
    assert set(dynamic["assignment"]) == set(groups)
    assert sum(dynamic["worker_busy_seconds"]) == 100
    assert dynamic["advisory_only"] and not dynamic["complete_qualification"]


def test_more_workers_cannot_split_an_indivisible_fixture() -> None:
    """An ideal scheduler still has the longest fixture's duration floor."""
    result = latency.runner_queue_projection(
        {"native-parent": 100.0, "contract": 1.0},
        {},
        [1.0, 1.0],
        workers=4,
    )
    assert max(result["runner_test_seconds"]) == 100
    assert result["assignment"] == {"contract": 0, "native-parent": 0}


@pytest.mark.parametrize("fault", ["speed", "duration", "placement", "workers"])
def test_queue_projection_refuses_unknown_or_invalid_resource_inputs(
    fault: str,
) -> None:
    """Unknown work is not silently assigned zero consumption."""
    groups = {"fixture": float("nan") if fault == "duration" else 10.0}
    with pytest.raises(ValueError, match="Invalid queue"):
        latency.runner_queue_projection(
            groups,
            {},
            [0.0 if fault == "speed" else 1.0],
            workers=0 if fault == "workers" else 2,
            placement={} if fault == "placement" else None,
        )


def write(path: Path, value: Any) -> None:
    """Store a small synthetic receipt in this test's private directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def history(tmp_path: Path) -> Path:
    """Two complete profiles with distinct costs and a real excluded case."""
    ids = [f"test_component_{i}.py::test_contract" for i in range(16)]
    slow = "test_expensive.py::test_real_process"
    origin = datetime(2026, 12, 26, tzinfo=UTC)
    for run, profile in ((11, "normal"), (12, "pedantic")):
        full = [*ids, slow]
        selected = ids if profile == "normal" else full
        reference = {
            "profile": "pedantic",
            "collect_only": True,
            "exit_code": 0,
            "reports": [],
            "execution_errors": [],
            "selected_ids": full,
            "deselected_ids": [],
            "pedantic_ids": [slow],
            "shard": None,
        }
        folder = tmp_path / str(run)
        write(folder / "full-0/full-reference-tests.json", reference)
        jobs = []
        for index in range(4):
            chosen = selected[index::4]
            omitted = [node for node in selected if node not in chosen]
            shard = {"index": index, "count": 4}
            worker = {
                "selected": chosen,
                "deselected": omitted,
                "shard": shard,
                "profile": profile,
                "pedantic_ids": [slow],
            }
            receipt = {
                "profile": profile,
                "collect_only": False,
                "exit_code": 0,
                "execution_errors": [],
                "pedantic_ids": [slow],
                "selected_ids": chosen,
                "deselected_ids": omitted,
                "shard": shard,
                "worker_collections": {"gw0": worker, "gw1": copy.deepcopy(worker)},
                "reports": [
                    {
                        "nodeid": node,
                        "phase": phase,
                        "outcome": "passed",
                        "duration": 1 if profile == "normal" else 2,
                    }
                    for node in chosen
                    for phase in ("setup", "call", "teardown")
                ],
            }
            write(folder / f"full-{index}/full-tests.json", receipt)
            write(folder / f"full-{index}/candidate.json", {"candidate": str(run) * 20})
            jobs.append((f"pytest (full-{index})", 10, 110))
        jobs.extend([
            ("scope", 0, 3),
            ("quality", 3, 10),
            ("static", 10, 90),
            ("full-evidence", 110, 119),
            ("test", 119, 120),
        ])
        write(
            tmp_path / f"jobs-{run}.json",
            {
                "jobs": [
                    {
                        "name": name,
                        "started_at": (origin + timedelta(seconds=start)).isoformat(),
                        "completed_at": (origin + timedelta(seconds=end)).isoformat(),
                    }
                    for name, start, end in jobs
                ]
            },
        )
        write(tmp_path / f"run-{run}.json", {"created_at": origin.isoformat()})
        write(tmp_path / f"artifacts-{run}.json", {"artifacts": []})
    return tmp_path


@pytest.mark.parametrize(
    "fault",
    [
        "failed",
        "missing_phase",
        "missing_shard",
        "profile",
        "missing_profile",
        "reference_execution",
        "reference_failure",
        "nan",
        "negative",
    ],
)
def test_replay_rejects_failed_or_ambiguous_evidence(history: Path, fault: str) -> None:
    """Even complete-looking selections cannot train from failed or invalid work."""
    path = history / "11/full-0/full-tests.json"
    data = latency.read(path)
    if fault == "missing_shard":
        path.unlink()
    elif fault.startswith("reference_"):
        path = history / "11/full-0/full-reference-tests.json"
        data = latency.read(path)
        if fault == "reference_execution":
            data["collect_only"] = False
        else:
            data["exit_code"] = 1
        write(path, data)
    else:
        if fault == "failed":
            data["exit_code"] = 1
            data["reports"][1]["outcome"] = "failed"
        elif fault == "missing_phase":
            data["reports"].pop()
        elif fault == "profile":
            data["profile"] = "unknown"
        elif fault == "missing_profile":
            del data["profile"]
        else:
            data["reports"][0]["duration"] = float("nan") if fault == "nan" else -1
        write(path, data)
    with pytest.raises((ValueError, KeyError)):
        latency.run_metrics(history / "11")
    with pytest.raises((ValueError, KeyError)):
        latency.build_plan(history, [11], profile="normal")


def test_refresh_requires_both_profiles_and_keeps_distinct_costs(history: Path) -> None:
    """NORMAL and FULL costs are separate; an incomplete refresh is never written."""
    with pytest.raises(ValueError, match="both NORMAL and FULL"):
        latency.build_plan(history, [11])
    plan = latency.build_plan(history, [11, 12])
    assert plan["schema"] == 2
    unit = "test_component_0.py"
    assert plan["profiles"]["normal"]["seconds_by_unit"][unit] == 3
    assert plan["profiles"]["pedantic"]["seconds_by_unit"][unit] == 6
    assert "test_expensive.py" not in plan["profiles"]["normal"]["seconds_by_unit"]
    assert plan["profiles"]["pedantic"]["seconds_by_unit"]["test_expensive.py"] == 6
    previous = latency.read(latency.PLAN_PATH)["profiles"]["normal"]
    for key in ("affinity_groups", "split_nodeids", "placement_seed_runs"):
        assert plan["profiles"]["normal"][key] == previous[key]


@pytest.mark.parametrize("workers", [2, 4])
def test_declared_worker_plan_can_supply_complete_costs(
    history: Path, workers: int
) -> None:
    """Accept explicit experiment receipts without changing projection math."""
    folder = history / "11"
    for path in folder.glob("full-*/full-tests.json"):
        candidate = latency.read(path.parent / "candidate.json")
        candidate["run_plan"] = {
            "covered_workers": workers,
            "installer": "uv",
            "torch_threads": 1,
        }
        write(path.parent / "candidate.json", candidate)
        data = latency.read(path)
        worker = data["worker_collections"]["gw0"]
        data["worker_collections"] = {
            f"gw{i}": copy.deepcopy(worker) for i in range(workers)
        }
        data["execution_plan"] = {"workers": workers, "distribution": "loadfile"}
        write(path, data)
    lanes, selected, profile = latency.run_metrics(folder)
    assert len(lanes) == 4 and len(selected) == 16 and profile == "normal"
    plan = latency.build_plan(history, [11], profile="normal")
    assert sum(plan["profiles"]["normal"]["seconds_by_unit"].values()) == 48
    result = latency.analyze(history, 11)
    assert result["observed_covered_workers"] == workers
    assert result["worker_plan_provenance"] == "declared_candidate_run_plan"
    assert result["projection_workers"] == 2


@pytest.mark.parametrize("fault", ["undeclared", "partial", "null", "count", "mixed"])
def test_costs_refuse_ambiguous_worker_provenance(history: Path, fault: str) -> None:
    """A shard's self-reported parallelism is not an approved runtime plan."""
    folder = history / "11"
    for index in range(4):
        path = folder / f"full-{index}/candidate.json"
        candidate = latency.read(path)
        if fault != "undeclared" and not (fault == "partial" and index == 0):
            candidate["run_plan"] = {
                "covered_workers": 4 if fault == "mixed" and index == 0 else 2,
                "installer": "uv",
                "torch_threads": 1,
            }
        if fault == "null" and index == 0:
            candidate["run_plan"] = None
        write(path, candidate)
    path = folder / "full-0/full-tests.json"
    data = latency.read(path)
    if fault == "undeclared":
        data["worker_collections"].update({
            f"gw{i}": copy.deepcopy(data["worker_collections"]["gw0"]) for i in (2, 3)
        })
    elif fault == "count":
        data["execution_plan"] = {"workers": 4, "distribution": "loadfile"}
    write(path, data)
    with pytest.raises(ValueError):
        latency.run_metrics(folder)


@pytest.mark.parametrize("profile,run", [("normal", 11), ("pedantic", 12)])
def test_explicit_refresh_preserves_other_profile_and_selection(
    history: Path, monkeypatch: pytest.MonkeyPatch, profile: str, run: int
) -> None:
    """Refresh placement costs without changing another profile or membership."""
    previous = latency.read(latency.PLAN_PATH)
    plan = latency.build_plan(history, [run], profile=profile)
    other = "pedantic" if profile == "normal" else "normal"
    assert plan["split_nodeids"] == previous["split_nodeids"]
    assert plan["profiles"][other] == previous["profiles"][other]
    assert plan["profiles"][profile]["training_runs"][0]["run_id"] == run
    for key in ("affinity_groups", "split_nodeids", "placement_seed_runs"):
        if key in previous["profiles"][profile]:
            assert plan["profiles"][profile][key] == previous["profiles"][profile][key]
    _, selected, _ = latency.run_metrics(history / str(run))
    monkeypatch.setattr(
        metrics,
        "duration_plan",
        lambda profile="pedantic": {
            **plan["profiles"][profile],
            "split_nodeids": plan["split_nodeids"],
        },
    )
    groups = [metrics.select_shard(selected, i, 6, profile) for i in range(6)]
    assert Counter(n for group in groups for n in group) == Counter(selected)
    assert metrics.assign_shards(selected, 6, profile) == metrics.assign_shards(
        list(reversed(selected)), 6, profile
    )


@pytest.mark.parametrize("runs", [[], [12], [11, 12]])
def test_explicit_refresh_rejects_missing_or_other_profile(
    history: Path, runs: list[int]
) -> None:
    """Explicit NORMAL refresh cannot consume pedantic or absent evidence."""
    with pytest.raises(ValueError, match="profile"):
        latency.build_plan(history, runs, profile="normal")


def test_refresh_cli_rejects_wrong_profile_before_writing(
    history: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The explicit CLI cannot publish a report or plan from another profile."""
    report, plan = history / "report.json", history / "plan.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ci_latency",
            str(history),
            "--runs",
            "12",
            "--output",
            str(report),
            "--write-plan",
            str(plan),
            "--profile",
            "normal",
        ],
    )
    with pytest.raises(ValueError, match="requested refresh profile"):
        latency.main()
    assert not report.exists() and not plan.exists()


@pytest.mark.parametrize("run", [11, 12])
def test_replay_conserves_selection_and_phase_work_at_four_six_eight(
    history: Path, run: int
) -> None:
    """Placement forecasts retain every identity and report wall and runner costs."""
    lanes, reference, profile = latency.run_metrics(history / str(run))
    observed = {node: 0.0 for node in reference}
    for lane in lanes:
        for report in lane["reports"]:
            observed[report["nodeid"]] += report["duration"]
    result = latency.analyze(history, run)
    assert result["profile"] == profile
    assert result["measured"]["verdict_seconds"] == 120
    assert result["measured"]["runner_seconds"] == 500
    assert [item["shards"] for item in result["simulation"]] == [4, 6, 8]
    for item in result["simulation"]:
        count = item["shards"]
        groups = [
            metrics.select_shard(reference, index, count, profile)
            for index in range(count)
        ]
        assert Counter(node for group in groups for node in group) == Counter(reference)
        assert sum(observed[node] for group in groups for node in group) == sum(
            observed.values()
        )
        assert len(item["test_seconds"]) == count
        assert item["estimated_verdict_seconds"] > 0
        assert item["estimated_runner_seconds"] >= item["estimated_verdict_seconds"]


@pytest.mark.parametrize("profile", ["missing", "malformed"])
def test_cost_loader_refuses_missing_or_malformed_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    """An absent or invalid profile cannot fall back to another cost model."""
    plan = {
        "schema": 2,
        "split_nodeids": [],
        "profiles": {"pedantic": {"seconds_by_unit": {"test.py": 1}}},
    }
    if profile == "malformed":
        plan["profiles"]["normal"] = {"seconds_by_unit": {"test.py": float("nan")}}
    path = tmp_path / "plan.json"
    write(path, plan)
    monkeypatch.setattr(metrics, "PLAN_PATH", path)
    metrics.duration_plan.cache_clear()
    try:
        with pytest.raises((ValueError, KeyError)):
            metrics.duration_plan("normal")
    finally:
        metrics.duration_plan.cache_clear()
