"""Replay retained CI timings without running tests, installing, or using the network."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

from .ci_test_metrics import (
    PLAN_PATH,
    duration_plan,
    partition_unit,
    select_shard,
    worker_counts,
)
from .ci_validation import check_execution, check_run_plan


def read(path: Path) -> Any:
    """Read an existing evidence receipt."""
    return json.loads(path.read_text(encoding="utf-8"))


def seconds(start: str, end: str) -> float:
    """Compare GitHub UTC timestamps, not the machine's local clock."""
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def covered_worker_contract(
    candidates: list[dict[str, Any]], profile: str
) -> tuple[int | list[int], str]:
    """Use declared plans, or the fixed historical two-worker contract.

    Never infer permission from reported workers. Legacy evidence predates the
    run-plan field; missing one plan among declared plans is not legacy evidence.
    This checks retained provenance, not its external GitHub authentication.
    """
    if not candidates or any(not isinstance(item, dict) for item in candidates):
        message = "Missing historical candidate provenance"
        raise ValueError(message)
    if all("run_plan" not in item for item in candidates):
        return 2, "legacy_fixed_two_workers"
    plans = [check_run_plan(item.get("run_plan"), profile) for item in candidates]
    if any(plan != plans[0] for plan in plans):
        message = "Mixed historical runtime plans"
        raise ValueError(message)
    return plans[0]["covered_workers"], "declared_candidate_run_plan"


def build_plan(
    root: Path, runs: list[int], *, profile: str | None = None
) -> dict[str, Any]:
    """Refresh independent profile medians from successful complete executions."""
    if profile not in {None, "normal", "pedantic"}:
        message = "Unknown refresh profile"
        raise ValueError(message)
    profiles = (profile,) if profile else ("normal", "pedantic")
    samples: dict[str, dict[str, list[float]]] = {
        selected: defaultdict(list) for selected in profiles
    }
    provenance: dict[str, list[Any]] = {profile: [] for profile in samples}
    for run in runs:
        metrics, reference, observed_profile = run_metrics(root / str(run))
        if observed_profile not in samples:
            message = "Historical receipts differ from requested refresh profile"
            raise ValueError(message)
        totals: dict[str, float] = defaultdict(float)
        for lane in metrics:
            for report in lane["reports"]:
                totals[partition_unit(report["nodeid"], observed_profile)] += report[
                    "duration"
                ]
        for unit, cost in totals.items():
            samples[observed_profile][unit].append(cost)
        provenance[observed_profile].append({
            "run_id": run,
            "candidate": read(root / str(run) / "full-0/candidate.json"),
            "artifacts": read(root / f"artifacts-{run}.json")["artifacts"],
            "selected": len(reference),
        })
    if not all(samples.values()):
        message = (
            "Refreshing the plan requires evidence for the requested profile"
            if profile
            else "Refreshing the plan requires both NORMAL and FULL evidence"
        )
        raise ValueError(message)
    previous = read(PLAN_PATH)
    plan = {
        "schema": 2,
        "split_nodeids": duration_plan()["split_nodeids"],
        "profiles": {},
    }
    if profile:
        # Preserve the other profile, its provenance and reviewed split cases.
        # Validate both profiles rather than silently repairing an invalid plan.
        for selected in ("normal", "pedantic"):
            duration_plan(selected)
        plan = previous
    plan["profiles"].update({
        profile: {
            **{
                key: value
                for key, value in previous["profiles"].get(profile, {}).items()
                if key
                in {
                    "affinity_groups",
                    "placement_seed_runs",
                    "split_nodeids",
                    "isolated_files",
                    "feedback_files",
                }
            },
            "training_runs": provenance[profile],
            "seconds_by_unit": {
                unit: round(statistics.median(costs), 6)
                for unit, costs in sorted(units.items())
            },
        }
        for profile, units in samples.items()
    })
    return plan


def run_metrics(folder: Path) -> tuple[list[dict[str, Any]], list[str], str]:
    """Read a complete historical partition; never turn failed work into costs."""
    paths = sorted(folder.glob("full-*/full-tests.json"))
    metrics = [read(path) for path in paths]
    if not metrics:
        message = "No historical shard metrics"
        raise ValueError(message)
    profile = metrics[0]["profile"]
    if profile not in {"normal", "pedantic"}:
        message = "Unknown historical profile"
        raise ValueError(message)
    workers, _ = covered_worker_contract(
        [read(path.parent / "candidate.json") for path in paths], profile
    )
    count = metrics[0]["shard"]["count"]
    if sorted(m["shard"]["index"] for m in metrics) != list(range(count)):
        message = "Incomplete historical partition"
        raise ValueError(message)
    reference = read(folder / "full-0/full-reference-tests.json")
    if (
        reference["collect_only"] is not True
        or reference["profile"] != "pedantic"
        or reference["exit_code"] != 0
        or reference["reports"]
        or reference.get("shard") is not None
    ):
        message = "Invalid historical reference collection"
        raise ValueError(message)
    selected = [
        n
        for n in reference["selected_ids"]
        if profile == "pedantic" or n not in reference["pedantic_ids"]
    ]
    observed = []
    for lane in metrics:
        check_execution(
            lane, workers_expected=worker_counts(workers, count)[lane["shard"]["index"]]
        )
        if any(
            not math.isfinite(r["duration"]) or r["duration"] < 0
            for r in lane["reports"]
        ):
            message = "Invalid historical phase duration"
            raise ValueError(message)
        if lane["profile"] != profile or lane["shard"]["count"] != count:
            message = "Mixed historical profile or partition"
            raise ValueError(message)
        observed.extend(lane["selected_ids"])
    if Counter(observed) != Counter(selected) or len(set(selected)) != len(selected):
        message = "Historical receipts do not cover the reference exactly once"
        raise ValueError(message)
    return metrics, selected, profile


def replay(
    nodeids: list[str],
    durations: dict[str, float],
    *,
    count_order: bool,
    workers: int = 2,
) -> float:
    """Model xdist loadfile's explicit workers and <=2-pending-tests refill.

    Recorded setup/call/teardown costs stay fixed. IPC, collection, coverage
    reporting, runner contention and queue delays are not generated by this model.
    """
    if type(workers) is not int or workers < 1:
        message = "Replay requires a positive explicit worker count"
        raise ValueError(message)
    groups: dict[str, list[str]] = {}
    for nodeid in nodeids:
        groups.setdefault(nodeid.split("::", 1)[0], []).append(nodeid)
    scopes = list(groups.values())
    if count_order:
        scopes.sort(key=lambda scope: -len(scope))
    queue = deque(scopes)
    pending: list[deque[str]] = [deque() for _ in range(workers)]
    clocks = [0.0] * workers

    def assign(worker: int) -> None:
        if queue:
            pending[worker].extend(queue.popleft())

    for worker in range(workers):
        assign(worker)
    for worker in range(workers):
        if len(pending[worker]) <= 2:
            assign(worker)
    while any(pending):
        worker = min(
            (worker for worker in range(workers) if pending[worker]),
            key=lambda worker: clocks[worker] + durations[pending[worker][0]],
        )
        clocks[worker] += durations[pending[worker].popleft()]
        if len(pending[worker]) <= 2:
            assign(worker)
    return max(clocks)


def runner_queue_projection(
    groups: dict[str, float],
    estimates: dict[str, float],
    runner_speeds: list[float],
    *,
    workers: int,
    placement: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Model an ideal shared queue or fixed runner placement, never execute work.

    Groups must already respect fixture affinity. Their costs are fixed elapsed
    phase sums, not CPU measurements. Speeds apply to every worker on one runner.
    This omits dispatch, repeated setup, memory/CPU contention and infrastructure
    changes needed for a real cross-runner queue; it supplies no coverage evidence.
    """
    if (
        not groups
        or workers < 1
        or not runner_speeds
        or any(not math.isfinite(v) or v <= 0 for v in runner_speeds)
        or any(not math.isfinite(v) or v < 0 for v in groups.values())
        or any(not math.isfinite(v) or v < 0 for v in estimates.values())
        or (
            placement is not None
            and (
                set(placement) != set(groups)
                or any(not 0 <= v < len(runner_speeds) for v in placement.values())
            )
        )
    ):
        message = "Invalid queue projection inputs"
        raise ValueError(message)
    clocks = [[0.0] * workers for _ in runner_speeds]
    busy = [0.0] * len(runner_speeds)
    assigned: dict[str, int] = {}
    for group in sorted(groups, key=lambda group: (-estimates.get(group, 1), group)):
        eligible = (
            range(len(runner_speeds)) if placement is None else [placement[group]]
        )
        runner, worker = min(
            ((runner, worker) for runner in eligible for worker in range(workers)),
            key=lambda pair: (clocks[pair[0]][pair[1]], *pair),
        )
        cost = groups[group] / runner_speeds[runner]
        clocks[runner][worker] += cost
        busy[runner] += cost
        assigned[group] = runner
    return {
        "advisory_only": True,
        "complete_qualification": False,
        "kind": "ideal shared queue" if placement is None else "fixed placement",
        "runner_test_seconds": [max(worker_clocks) for worker_clocks in clocks],
        "worker_busy_seconds": busy,
        "assignment": assigned,
    }


def analyze(root: Path, run: int) -> dict[str, Any]:
    """Report observed current-lane costs and 4/6/8-shard fixed-cost replays."""
    folder = root / str(run)
    metrics, reference, profile = run_metrics(folder)
    workers, worker_provenance = covered_worker_contract(
        [read(path) for path in sorted(folder.glob("full-*/candidate.json"))], profile
    )
    durations: dict[str, float] = defaultdict(float)
    for lane in metrics:
        for report in lane["reports"]:
            durations[report["nodeid"]] += report["duration"]
    jobs = {job["name"]: job for job in read(root / f"jobs-{run}.json")["jobs"]}
    start = read(root / f"run-{run}.json")["created_at"]
    job_seconds = {
        name: seconds(job["started_at"], job["completed_at"])
        for name, job in jobs.items()
        if job["started_at"] and job["completed_at"]
    }
    ends = {name: seconds(start, jobs[name]["completed_at"]) for name in job_seconds}
    capacities = worker_counts(workers, len(metrics))
    actual = [
        replay(m["selected_ids"], durations, count_order=False, workers=capacities[i])
        for i, m in enumerate(metrics)
    ]
    residuals = [
        job_seconds[f"pytest (full-{i})"] - cost for i, cost in enumerate(actual)
    ]
    delay = statistics.median(
        seconds(start, jobs[f"pytest (full-{i})"]["started_at"])
        for i in range(len(metrics))
    )
    auxiliary = {
        name: value
        for name, value in ends.items()
        if name not in {"test", "pedantic", "full-evidence"}
        and not name.startswith("pytest (full-")
    }
    verdict = ends.get("test", ends.get("pedantic"))
    if verdict is None:
        message = "Missing aggregate verdict timestamp"
        raise ValueError(message)
    tail = verdict - max(
        *auxiliary.values(), *(ends[f"pytest (full-{i})"] for i in range(len(metrics)))
    )
    nonshard_cost = sum(
        value
        for name, value in job_seconds.items()
        if not name.startswith("pytest (full-")
    )
    simulations = []
    for count in (4, 6, 8):
        selections = [select_shard(reference, i, count, profile) for i in range(count)]
        if Counter(n for group in selections for n in group) != Counter(reference):
            message = "Proposed placement changed membership"
            raise ValueError(message)
        costs = [replay(group, durations, count_order=False) for group in selections]
        runner_costs = [cost + statistics.median(residuals) for cost in costs]
        simulations.append({
            "shards": count,
            "test_seconds": costs,
            "estimated_verdict_seconds": max(
                delay + max(runner_costs), *auxiliary.values()
            )
            + tail,
            "estimated_runner_seconds": nonshard_cost + sum(runner_costs),
        })
    known = duration_plan(profile)["seconds_by_unit"]
    unknown = {
        partition_unit(n, profile)
        for n in reference
        if partition_unit(n, profile) not in known
    }
    unknown_seconds = sum(
        cost for n, cost in durations.items() if partition_unit(n, profile) in unknown
    )
    return {
        "run_id": run,
        "profile": profile,
        "observed_covered_workers": workers,
        "worker_plan_provenance": worker_provenance,
        "projection_workers": 2,
        "projection_limit": "Fixed two-worker replay; observed phase costs from another worker count do not measure two-worker performance or contention.",
        "selected": len(reference),
        "source": read(folder / "full-0/candidate.json"),
        "measured": {
            "verdict_seconds": verdict,
            "runner_seconds": sum(job_seconds.values()),
            "job_seconds": job_seconds,
        },
        "drift": {
            "unknown_units": sorted(unknown),
            "unknown_phase_seconds": unknown_seconds,
            "unknown_cost_share": unknown_seconds / sum(durations.values())
            if durations
            else None,
            "observed_shard_imbalance": max(actual) / statistics.mean(actual)
            if any(actual)
            else None,
        },
        "simulation": simulations,
    }


def main() -> None:
    """Write a small reviewable report; never download or execute missing evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--runs", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write-plan", type=Path)
    parser.add_argument("--profile", choices=("normal", "pedantic"))
    args = parser.parse_args()
    if args.profile and not args.write_plan:
        parser.error("--profile requires --write-plan")
    plan = (
        build_plan(args.evidence, args.runs, profile=args.profile)
        if args.write_plan
        else None
    )
    result = {
        "kind": "historical replay, not a GitHub candidate measurement",
        "assumptions": "Fixed observed phase costs; median observed setup/coverage residual and start delay, same aggregate tail and two xdist workers, sufficient concurrent runners. The committed profile plan may contain this run: not held-out validation. No prediction of build/fixture improvements or queue contention.",
        "runs": [analyze(args.evidence, run) for run in args.runs],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.write_plan:
        args.write_plan.write_text(
            json.dumps(plan, indent=2) + "\n",
            encoding="utf-8",
        )
    print(args.output)


if __name__ == "__main__":
    main()
