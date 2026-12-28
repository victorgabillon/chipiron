"""Run pytest and retain actual serial or distributed test identity evidence."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Generator

    from _pytest.reports import TestReport


SHARD_COUNT = 6
PARTITION = "profile-cost-lpt-capacity-affinity-v4"
PLAN_PATH = Path(__file__).resolve().parents[1] / ".github/ci-test-durations.json"
PEDANTIC_PATH = Path(__file__).resolve().parents[1] / ".github/ci-pedantic-tests.json"


def validation_profile() -> str:
    """Keep direct FULL/release calls complete; hosted CI opts into normal."""
    profile = os.environ.get("CHIPIRON_CI_PROFILE", "pedantic")
    if profile not in {"normal", "pedantic"}:
        message = f"Unknown CI profile: {profile}"
        raise ValueError(message)
    return profile


@lru_cache(maxsize=1)
def pedantic_plan() -> dict[str, Any]:
    """Read reviewed individual case costs independently of shard placement."""
    plan = json.loads(PEDANTIC_PATH.read_text(encoding="utf-8"))
    costs = plan["seconds_by_nodeid"]
    if (
        plan["schema"] != 1
        or plan["threshold_seconds"] != 60
        or not costs
        or any(
            "::" not in nodeid or not math.isfinite(cost) or cost <= 60
            for nodeid, cost in costs.items()
        )
    ):
        message = "Invalid pedantic duration classification"
        raise ValueError(message)
    return plan


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Apply the reviewed marker before pytest evaluates marker expressions."""
    reviewed = pedantic_plan()["seconds_by_nodeid"]
    for item in items:
        if item.get_closest_marker("pedantic") and item.nodeid not in reviewed:
            message = f"Unreviewed pedantic case: {item.nodeid}"
            raise pytest.UsageError(message)
        if item.nodeid in reviewed:
            item.add_marker("pedantic")


def shard_for(nodeid: str, count: int) -> int:
    """Reproduce the original file-hash partition for historical comparisons."""
    if count < 1:
        message = "Shard count must be positive"
        raise ValueError(message)
    path = nodeid.split("::", 1)[0]
    return int.from_bytes(hashlib.sha256(path.encode()).digest()[:8], "big") % count


@lru_cache(maxsize=2)
def duration_plan(profile: str = "pedantic") -> dict[str, Any]:
    """Read reviewed profile costs; they affect placement, never selection."""
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if plan["schema"] != 2 or profile not in {"normal", "pedantic"}:
        message = "Invalid historical duration plan or profile"
        raise ValueError(message)
    costs = plan["profiles"][profile]["seconds_by_unit"]
    if not costs or any(
        not math.isfinite(value) or value < 0 for value in costs.values()
    ):
        message = "Invalid historical duration costs"
        raise ValueError(message)
    global_split = plan["split_nodeids"]
    profile_split = plan["profiles"][profile].get("split_nodeids", [])
    if not isinstance(global_split, list) or not isinstance(profile_split, list):
        message = "Invalid historical split cases"
        raise TypeError(message)
    split = [*global_split, *profile_split]
    if any(
        not isinstance(nodeid, str)
        or not nodeid.partition("::")[0].endswith(".py")
        or not nodeid.partition("::")[2]
        or "::affinity:" in nodeid
        for nodeid in split
    ) or len(split) != len(set(split)):
        message = "Invalid or duplicate historical split case"
        raise ValueError(message)
    groups = plan["profiles"][profile].get("affinity_groups", {})
    if not isinstance(groups, dict):
        message = "Invalid historical affinity groups"
        raise TypeError(message)
    affinity: dict[str, str] = {}
    for unit, members in groups.items():
        if (
            not isinstance(unit, str)
            or "::affinity:" not in unit
            or unit.count("::") != 1
            or not unit.split("::", 1)[0].endswith(".py")
            or not unit.partition("::affinity:")[2]
            or not isinstance(members, list)
            or len(members) < 2
        ):
            message = "Invalid historical affinity group"
            raise ValueError(message)
        path = unit.split("::", 1)[0]
        for nodeid in members:
            if (
                not isinstance(nodeid, str)
                or not nodeid.startswith(path + "::")
                or nodeid == path + "::"
                or "::affinity:" in nodeid
                or nodeid in affinity
                or nodeid in split
            ):
                message = "Invalid or ambiguous historical affinity member"
                raise ValueError(message)
            affinity[nodeid] = unit
    for key in ("isolated_files", "feedback_files"):
        paths = plan["profiles"][profile].get(key, [])
        if (
            not isinstance(paths, list)
            or any(
                not isinstance(path, str) or not path.endswith(".py") or "::" in path
                for path in paths
            )
            or len(paths) != len(set(paths))
        ):
            message = "Invalid scheduling file classification"
            raise ValueError(message)
    return {
        **plan["profiles"][profile],
        "split_nodeids": split,
        "affinity_by_nodeid": affinity,
    }


def partition_unit(nodeid: str, profile: str = "pedantic") -> str:
    """Keep files intact except reviewed cases and profile-local fixture groups."""
    plan = duration_plan(profile)
    if nodeid in plan.get("affinity_by_nodeid", {}):
        return str(plan["affinity_by_nodeid"][nodeid])
    return nodeid if nodeid in plan["split_nodeids"] else nodeid.split("::", 1)[0]


def worker_counts(workers: int | list[int], count: int) -> list[int]:
    """Expand an explicit bounded capacity without inferring it from execution."""
    counts = [workers] * count if type(workers) is int else workers
    if (
        count < 1
        or not isinstance(counts, list)
        or len(counts) != count
        or any(type(value) is not int or not 1 <= value <= 4 for value in counts)
    ):
        message = "Worker capacities require a positive shard count and one to four workers each"
        raise ValueError(message)
    return list(counts)


def assign_shards(
    nodeids: list[str],
    count: int,
    profile: str = "pedantic",
    *,
    workers: int | list[int] = 2,
) -> dict[str, int]:
    """Balance current units using actual capacity and loadfile fixture locality.

    Durations affect placement only. Unknown units cost one second per collected
    case; removed tests are never resurrected. Lexical/slot tie breaks make every
    worker and the independent evidence verifier compute the same assignment.
    """
    counts = worker_counts(workers, count)
    units = Counter(partition_unit(nodeid, profile) for nodeid in nodeids)
    plan = duration_plan(profile)
    history = plan["seconds_by_unit"]
    costs = {unit: history.get(unit, size) for unit, size in units.items()}
    slots = [
        lane
        for rank in range(max(counts))
        for lane in range(count)
        if rank < counts[lane]
    ]
    loads = [0.0] * len(slots)
    # A serial lane isolates its real process trees from competing pytest work.
    isolated = set(plan.get("isolated_files", [])) if counts[0] == 1 else set()
    file_slots: dict[tuple[int, str], int] = {}
    assignment = {}
    for unit in sorted(
        units,
        key=lambda unit: (unit.split("::", 1)[0] not in isolated, -costs[unit], unit),
    ):
        path = unit.split("::", 1)[0]
        available = [
            slot
            for slot, lane in enumerate(slots)
            if (path not in isolated or lane == 0)
            and (profile == "pedantic" or file_slots.get((lane, path), slot) == slot)
        ]
        # Splits from the same file on one runner rejoin under xdist loadfile.
        # Charge that same virtual worker rather than inventing parallelism.
        worker = min(available, key=lambda slot: (loads[slot], slot))
        assignment[unit] = slots[worker]
        file_slots[slots[worker], path] = worker
        loads[worker] += max(costs[unit], 0.001)
    return {nodeid: assignment[partition_unit(nodeid, profile)] for nodeid in nodeids}


def select_shard(
    nodeids: list[str],
    index: int,
    count: int,
    profile: str = "pedantic",
    *,
    workers: int | list[int] = 2,
) -> list[str]:
    """Start cheap contracts before expensive files, retaining each file's order."""
    assignments = assign_shards(nodeids, count, profile, workers=workers)
    selected = [nodeid for nodeid in nodeids if assignments[nodeid] == index]
    units = Counter(partition_unit(nodeid, profile) for nodeid in selected)
    history = duration_plan(profile)["seconds_by_unit"]
    feedback = set(duration_plan(profile).get("feedback_files", []))
    file_costs: dict[str, float] = {}
    for unit, size in units.items():
        path = unit.split("::", 1)[0]
        file_costs[path] = file_costs.get(path, 0.0) + history.get(unit, size)
    return sorted(
        selected,
        key=lambda nodeid: (
            nodeid.split("::", 1)[0] not in feedback,
            -file_costs[nodeid.split("::", 1)[0]],
            nodeid.split("::", 1)[0],
        ),
    )


def record_first_failure(report: TestReport) -> None:
    """Retain the first failed phase immediately, even if a later test hangs."""
    if not report.failed:
        return
    output = Path(".ci-reports/first-failure.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "nodeid": report.nodeid,
                    "phase": report.when,
                    "observed_at": datetime.now(UTC).isoformat(),
                    "longrepr": str(report.longrepr),
                },
                stream,
                indent=2,
            )
    except FileExistsError:
        return
    message = f"First failing test: {report.nodeid} ({report.when})"
    print(message, flush=True)
    print(str(report.longrepr), flush=True)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error::{escaped}", flush=True)


class TestMetrics:
    """Observe real test phases and optionally partition the normal selection by file."""

    def __init__(self, *, is_worker: bool = False) -> None:
        """Create an invocation-local recorder."""
        self.is_worker = is_worker
        self.profile = "pedantic"
        self.pedantic_ids: list[str] = []
        self.fast_ids: list[str] = []
        self.selected: list[str] = []
        self.deselected: list[str] = []
        self.reports: list[dict[str, object]] = []
        self.worker_collections: dict[str, dict[str, Any]] = {}
        self.collect_only = False
        self.shard: dict[str, Any] | None = None
        self.execution_plan: dict[str, Any] = {}
        self.torch_threads: int | None = None

    def execution_errors(self) -> list[str]:
        """Fail closed on missing or duplicate executions, including setup skips."""
        errors = []
        expected = Counter(self.selected)
        if any(count != 1 for count in expected.values()):
            errors.append("Duplicate selected test identities")
        for phase in ("setup", "call", "teardown"):
            required = (
                Counter(
                    str(report["nodeid"])
                    for report in self.reports
                    if report["phase"] == "setup" and report["outcome"] == "passed"
                )
                if phase == "call"
                else expected
            )
            observed = Counter(
                str(report["nodeid"])
                for report in self.reports
                if report["phase"] == phase
            )
            if required != observed:
                errors.append(
                    f"{phase}: missing={required - observed}; extra={observed - required}"
                )
        return errors

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> Generator[None]:
        """Partition only after the unchanged normal collection/filtering hooks."""
        yield
        self.pedantic_ids = [
            item.nodeid for item in items if item.get_closest_marker("pedantic")
        ]
        if self.profile == "normal":
            excluded = [item for item in items if item.nodeid in self.pedantic_ids]
            items[:] = [item for item in items if item.nodeid not in self.pedantic_ids]
            config.hook.pytest_deselected(items=excluded)
        index = config.getoption("ci_shard_index")
        count = config.getoption("ci_shard_count")
        if index is None:
            return
        assert count is not None  # Both options were validated by pytest_configure.
        self.shard = {
            "index": index,
            "count": count,
            "algorithm": PARTITION,
            "full_selected_ids": [item.nodeid for item in items],
            "full_deselected_ids": self.deselected.copy(),
        }
        selected = select_shard(
            [item.nodeid for item in items],
            index,
            count,
            self.profile,
            workers=json.loads(config.getoption("ci_covered_workers")),
        )
        ranks = {nodeid: rank for rank, nodeid in enumerate(selected)}
        excluded = [item for item in items if item.nodeid not in ranks]
        items[:] = sorted(
            (item for item in items if item.nodeid in ranks),
            key=lambda item: ranks[item.nodeid],
        )
        config.hook.pytest_deselected(items=excluded)

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        """Retain the final selection after marker filtering."""
        self.selected = [item.nodeid for item in session.items]
        self.fast_ids = [
            item.nodeid for item in session.items if item.get_closest_marker("fast")
        ]

    def pytest_deselected(self, items: list[pytest.Item]) -> None:
        """Retain excluded identities so disappearance remains visible."""
        self.deselected.extend(item.nodeid for item in items)

    def pytest_runtest_logreport(self, report: TestReport) -> None:
        """Record every phase, including failures and skips."""
        if not self.is_worker:
            record_first_failure(report)
        self.reports.append({
            "nodeid": report.nodeid,
            "phase": report.when,
            "duration": report.duration,
            "outcome": report.outcome,
            "worker_id": getattr(report, "worker_id", "master"),
            "started_at": report.start,
            "completed_at": report.stop,
        })

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Return actual worker collections to the controlling pytest process."""
        if hasattr(session.config, "workeroutput"):
            session.config.workeroutput["ci_collection"] = {
                "selected": self.selected,
                "deselected": self.deselected,
                "shard": self.shard,
                "profile": self.profile,
                "pedantic_ids": self.pedantic_ids,
                "torch_threads": self.torch_threads,
            }

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node: Any, error: object) -> None:
        """Require identical full collections from every successful worker."""
        if error is not None:
            return  # xdist already fails the invocation for the crashed worker.
        collection = node.workeroutput["ci_collection"]
        for other in self.worker_collections.values():
            if collection != other:
                message = "Workers reported different selected or deselected tests."
                raise RuntimeError(message)
        self.worker_collections[node.gateway.id] = collection
        self.selected = collection["selected"]
        self.deselected = collection["deselected"]
        self.shard = collection["shard"]
        self.profile = collection["profile"]
        self.pedantic_ids = collection["pedantic_ids"]


RECORDER: TestMetrics | None = None
STARTED = time.monotonic()


def pytest_addoption(parser: pytest.Parser) -> None:
    """Enable explicit sharding; the default invocation remains unpartitioned."""
    parser.addoption(
        "--ci-profile", choices=("normal", "pedantic"), default=validation_profile()
    )
    parser.addoption("--ci-shard-index", type=int, default=None)
    parser.addoption("--ci-shard-count", type=int, default=None)
    parser.addoption("--ci-torch-threads", type=int, default=None)
    parser.addoption(
        "--ci-covered-workers", default=os.environ.get("CI_COVERED_WORKERS", "2")
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register the same observer in the controller and every xdist worker."""
    global RECORDER
    index = config.getoption("ci_shard_index")
    count = config.getoption("ci_shard_count")
    if (index is None) != (count is None) or (
        index is not None and (count is None or count < 1 or not 0 <= index < count)
    ):
        message = "Specify both shard options with 0 <= index < count"
        raise pytest.UsageError(message)
    RECORDER = TestMetrics(is_worker=hasattr(config, "workerinput"))
    config.addinivalue_line("markers", "pedantic: expensive optional cases")
    RECORDER.profile = config.getoption("ci_profile")
    if index is not None:
        counts = worker_counts(
            json.loads(config.getoption("ci_covered_workers")), count
        )
        if (
            not hasattr(config, "workerinput")
            and config.option.numprocesses != counts[index]
        ):
            message = "Actual workers differ from declared shard capacity"
            raise pytest.UsageError(message)
    RECORDER.collect_only = config.option.collectonly
    threads = config.getoption("ci_torch_threads")
    if threads is not None:
        if threads < 1:
            message = "Torch test thread count must be positive"
            raise pytest.UsageError(message)
        from chipiron.learning.torch_runtime import configure_torch_process_threads

        configure_torch_process_threads(intra_op=threads, inter_op=threads)
        RECORDER.torch_threads = threads
    if not RECORDER.is_worker:
        workers = getattr(config.option, "numprocesses", None) or 0
        if type(workers) is not int or workers < 0:
            message = "Use an explicit nonnegative pytest worker count"
            raise pytest.UsageError(message)
        RECORDER.execution_plan = {
            "workers": workers,
            "distribution": getattr(config.option, "dist", "no"),
        }
    config.pluginmanager.register(RECORDER, "ci-test-metrics-recorder")


def main() -> int:
    """Pass through pytest's arguments and exit code, adding only measurements."""
    started = time.monotonic()
    # Loading by name makes pytest pass this plugin to xdist's subprocesses too.
    code = pytest.main(["-p", "ci_test_metrics", *sys.argv[1:]])
    recorder = sys.modules["ci_test_metrics"].RECORDER
    assert recorder is not None
    return write_report(recorder, code, started, Path(".ci-reports/tests.json"))


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session) -> None:
    """Optionally observe the unchanged python -m pytest integration command."""
    output = os.environ.get("CI_TEST_METRICS_OUTPUT")
    if output and not hasattr(session.config, "workeroutput"):
        assert RECORDER is not None
        session.exitstatus = write_report(
            RECORDER, session.exitstatus, STARTED, Path(output)
        )


def write_report(recorder: TestMetrics, code: int, started: float, output: Path) -> int:
    """Retain selections and phases, rejecting incomplete successful executions."""
    execution_errors = [] if recorder.collect_only else recorder.execution_errors()
    if (
        not recorder.collect_only
        and recorder.execution_plan
        and len(recorder.worker_collections) != recorder.execution_plan["workers"]
    ):
        execution_errors.append("Unexpected xdist worker count")
    if execution_errors and code == pytest.ExitCode.OK:
        code = pytest.ExitCode.TESTS_FAILED
    for error in execution_errors:
        print(f"CI execution identity failure: {error}", file=sys.stderr)
    phase_costs: Counter[str] = Counter()
    for report in recorder.reports:
        phase_costs[str(report["nodeid"])] += float(report["duration"])
    known = duration_plan(recorder.profile)["seconds_by_unit"]
    unknown = {
        partition_unit(n, recorder.profile)
        for n in recorder.selected
        if partition_unit(n, recorder.profile) not in known
    }
    unknown_seconds = sum(
        cost
        for n, cost in phase_costs.items()
        if partition_unit(n, recorder.profile) in unknown
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "profile": recorder.profile,
                "pedantic_ids": recorder.pedantic_ids,
                "fast_ids": recorder.fast_ids,
                "duration_drift": {
                    "unknown_units": sorted(unknown),
                    "unknown_phase_seconds": unknown_seconds,
                    "unknown_cost_share": unknown_seconds / sum(phase_costs.values())
                    if phase_costs
                    else None,
                },
                "over_minute_cases": {
                    nodeid: round(seconds, 6)
                    for nodeid, seconds in phase_costs.items()
                    if seconds > 60
                },
                "selected_ids": recorder.selected,
                "deselected_ids": recorder.deselected,
                "reports": recorder.reports,
                "execution_plan": recorder.execution_plan,
                "torch_threads": recorder.torch_threads,
                "worker_collections": recorder.worker_collections,
                "shard": recorder.shard,
                "collect_only": recorder.collect_only,
                "execution_errors": execution_errors,
                "elapsed_seconds": time.monotonic() - started,
                "exit_code": int(code),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
