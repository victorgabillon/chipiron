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
