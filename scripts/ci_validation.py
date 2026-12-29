"""Verify partitioned CI evidence and conservatively select full/scoped/reused work.

This does not grant scientific publication authority. Unavailable reuse evidence
selects a new FULL run; only complete same-tree PR evidence can avoid that run.
"""

import argparse
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
import urllib.request
import zipfile
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from .ci_test_metrics import (
    PARTITION,
    SHARD_COUNT,
    TestMetrics,
    assign_shards,
    pedantic_plan,
    select_shard,
    validation_profile,
    worker_counts,
)

FULL_LANES = tuple(f"full-{i}" for i in range(SHARD_COUNT))
LANES = (*FULL_LANES, "fast", "dashboard", "integration")
REQUIRED_JOBS = {
    "scope",
    "quality",
    "static",
    "full-evidence",
    "test",
    *(f"pytest ({lane})" for lane in LANES),
}
INPUTS = (
    "tests",
    "specs",
    "examples",
    ".github/anemone-contracts.json",
    "src/chipiron",
    "scripts",
    ".github/scripts",
    "Makefile",
    "pyproject.toml",
    "requirements-ci.txt",
    ".github/ci-source-contracts.json",
    ".github/ci-cpu-constraints.txt",
    ".github/ci-test-durations.json",
    ".github/ci-pedantic-tests.json",
    ".github/ci-fast-pr-tests.json",
    ".github/workflows/ci.yaml",
)
# Deliberately literal, reviewed prose paths: no general docs/** or suffix rule.
DOC_PATHS = {"docs/testing.md", "docs/ci_validation.md"}
MAX_REUSE_AGE = timedelta(days=7)
# Shadow proposals only: these literal component mappings grant no CI authority.
# Include direct scientific consumers of symmetry, not only its unit tests.
SHADOW_COMPONENTS = {
    "src/chipiron/displays/integer_reduction_svg_adapter.py": (
        "isolated_non_scientific",
        ("tests/displays/test_integer_reduction_svg_adapter.py",),
    ),
    "src/chipiron/environments/morpion/symmetry.py": (
        "local_algorithm",
        (
            "tests/environments/test_morpion_symmetry.py",
            "tests/environments/test_morpion_continual_training.py",
            "tests/environments/test_morpion_actor_model.py",
            "tests/environments/test_morpion_actor_interfaces.py",
            "tests/environments/test_morpion_shared_input_reuse.py",
            "tests/environments/test_morpion_action_comparisons.py",
        ),
    ),
}


def require(condition: bool, message: str) -> None:
    """Refuse incomplete, ambiguous or contradictory evidence."""
    if not condition:
        raise ValueError(message)


def git(*args: str) -> str:
    """Read immutable local Git identities."""
    return subprocess.check_output(["git", *args], text=True).strip()


def source_identity() -> dict[str, Any]:
    """Describe the checkout without confusing a commit with its source tree."""
    return {
        "candidate": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "parents": git("show", "-s", "--format=%P", "HEAD").split(),
        "git_objects": {path: git("rev-parse", f"HEAD:{path}") for path in INPUTS},
    }


def digest(data: bytes) -> str:
    """Hash artifact bytes, never a filename or version string."""
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> Any:
    """Decode a mandatory evidence file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    """Write only this job's private evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def fast_pr_ids() -> list[str]:
    """Read the literal owner-approved uncovered PR witnesses, never a risk map."""
    plan = read_json(
        Path(__file__).resolve().parents[1] / ".github/ci-fast-pr-tests.json"
    )
    ids = plan["nodeids"]
    require(
        plan["schema"] == 1
        and isinstance(ids, list)
        and len(ids) == len(set(ids)) == 37
        and all(
            isinstance(n, str) and n.startswith("tests/") and "::" in n for n in ids
        ),
        "Invalid reviewed FAST PR membership",
    )
    return list(ids)


def fast_command(event: str, profile: str) -> list[str]:
    """Keep the complete uncovered suite except for ordinary PR feedback."""
    require(profile in {"normal", "pedantic"}, "Unknown FAST profile")
    require(
        event in {"pull_request", "push", "schedule", "workflow_dispatch"},
        "Unknown FAST event",
    )
    return [
        sys.executable,
        "scripts/ci_test_metrics.py",
        "-n",
        "2",
        "--dist=loadfile",
        "--strict-markers",
        f"--ci-profile={profile}",
        "--no-cov",
        "-m",
        "fast and not integration and not external_data",
        "--junitxml=.ci-reports/fast.xml",
        *(fast_pr_ids() if event == "pull_request" and profile == "normal" else []),
    ]


def check_run_plan(plan: Any, profile: str) -> dict[str, Any]:
    """Authenticate the declared experiment inputs independently of test output."""
    require(
        isinstance(plan, dict)
        and set(plan) == {"covered_workers", "installer", "torch_threads"}
        and plan["installer"] in {"pip", "uv"}
        and type(plan["torch_threads"]) is int
        and plan["torch_threads"] == 1,
        "Missing or unapproved declared runtime plan",
    )
    workers = plan["covered_workers"]
    counts = worker_counts(workers, SHARD_COUNT)
    require(
        (type(workers) is int and workers in {2, 3, 4})
        or workers in ([1, 3, 3, 3, 3, 3], [1, 4, 4, 4, 4, 4]),
        "Missing or unapproved declared runtime plan",
    )
    require(
        profile == "normal" or counts == [2] * SHARD_COUNT,
        "Unapproved pedantic runtime plan",
    )
    return plan


def seal(root: Path) -> None:
    """Bind all retained runtime files, including raw coverage and distributions."""
    files = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "Evidence symlink")
        if path.is_file() and path.name != "artifact-files.json":
            files[path.relative_to(root).as_posix()] = digest(path.read_bytes())
    write_json(root / "artifact-files.json", files)


def check_seal(root: Path) -> dict[str, str]:
    """Require exact artifact membership and bytes before interpreting receipts."""
    wanted = read_json(root / "artifact-files.json")
    actual = {}
    for path in root.rglob("*"):
        require(not path.is_symlink(), "Evidence symlink")
        if path.is_file() and path.name != "artifact-files.json":
            actual[path.relative_to(root).as_posix()] = digest(path.read_bytes())
    require(bool(wanted) and wanted == actual, "Artifact membership/hash mismatch")
    return actual


def check_execution(metrics: dict[str, Any], *, workers_expected: int = 2) -> None:
    """Recheck real phases rather than trusting a green result or stored error list."""
    require(
        type(workers_expected) is int and workers_expected >= 0,
        "Expected worker count must be an explicit nonnegative integer",
    )
    if "execution_plan" in metrics:
        require(
            type(metrics["execution_plan"]["workers"]) is int
            and metrics["execution_plan"]["workers"] == workers_expected,
            "Declared xdist worker count differs from the approved run plan",
        )
    require(
        metrics["exit_code"] == 0 and not metrics["collect_only"], "No execution pass"
    )
    require(bool(metrics["selected_ids"]), "Empty execution")
    require(not metrics["execution_errors"], "Recorded execution error")
    recorder = TestMetrics()
    recorder.selected = metrics["selected_ids"]
    recorder.reports = metrics["reports"]
    require(not recorder.execution_errors(), "Incomplete/duplicate execution phases")
    require(
        all(
            r["phase"] in {"setup", "call", "teardown"}
            and r["outcome"] in {"passed", "skipped"}
            for r in recorder.reports
        ),
        "Failed/unknown execution outcome",
    )
    workers = metrics["worker_collections"]
    require(len(workers) == workers_expected, "Unexpected xdist worker count")
    for worker in workers.values():
        require(
            worker["selected"] == recorder.selected
            and worker["deselected"] == metrics["deselected_ids"]
            and worker.get("shard") == metrics.get("shard")
            and worker["profile"] == metrics["profile"]
            and worker["pedantic_ids"] == metrics["pedantic_ids"],
            "Worker disagreement",
        )


def check_local_execution(
    metrics: dict[str, Any],
    reference: dict[str, Any],
    *,
    workers_expected: int,
    distribution: str = "loadfile",
) -> None:
    """Verify a local pass against independent collection and its declared plan."""
    check_execution(metrics, workers_expected=workers_expected)
    require(
        reference["collect_only"] is True
        and reference["exit_code"] == 0
        and not reference["reports"]
        and not reference["execution_errors"]
        and reference["execution_plan"]["workers"] == 0
        and reference["shard"] is None
        and metrics["shard"] is None,
        "Invalid local unsharded reference/execution",
    )
    require(
        metrics["execution_plan"]
        == {"workers": workers_expected, "distribution": distribution},
        "Local execution plan differs",
    )
    for key in ("profile", "selected_ids", "deselected_ids", "pedantic_ids"):
        require(metrics[key] == reference[key], f"Local reference differs: {key}")
    threads = reference.get("torch_threads")
    require(metrics.get("torch_threads") == threads, "Local Torch thread plan differs")
    require(
        all(
            w.get("torch_threads") == threads
            for w in metrics["worker_collections"].values()
        ),
        "Worker Torch thread plan differs",
    )
    allowed_workers = set(metrics["worker_collections"]) or {"master"}
    require(
        all(r["worker_id"] in allowed_workers for r in metrics["reports"]),
        "Phase reported by an undeclared worker",
    )
    phases_by_node: dict[str, set[str]] = {}
    for report in metrics["reports"]:
        phases_by_node.setdefault(report["nodeid"], set()).add(report["worker_id"])
    require(
        all(len(workers) == 1 for workers in phases_by_node.values()),
        "A test's phases moved between workers",
    )


def pedantic_reference_ids(reference: dict[str, Any]) -> set[str]:
    """Check the complete reference against the exact manifest for local and CI use."""
    require(
        reference["collect_only"] is True
        and reference["exit_code"] == 0
        and not reference["reports"]
        and reference.get("shard") is None,
        "Invalid independent unsharded reference",
    )
    require(reference["profile"] == "pedantic", "Reference must collect all cases")
    full = reference["selected_ids"]
    require(
        bool(full) and len(set(full)) == len(full), "Invalid FULL reference identities"
    )
    reviewed = set(pedantic_plan()["seconds_by_nodeid"])
    require(reviewed <= set(full), "Pedantic manifest contains unresolved cases")
    require(
        Counter(reference["pedantic_ids"]) == Counter(reviewed),
        "Reference pedantic IDs differ from the reviewed manifest",
    )
    return reviewed


def check_qualification(q: dict[str, Any], source: dict[str, Any]) -> None:
    """Validate all scientific receipts and exact FULL partition equivalence."""
    require(
        q["schema"] in {1, 2} and q["source"] == source, "Wrong qualification source"
    )
    profile = q["profile"]
    require(profile in {"normal", "pedantic"}, "Unknown qualification profile")
    require(
        q["full_qualification"] == (profile == "pedantic" and q["complete"]),
        "Normal evidence cannot claim FULL qualification",
    )
    require(set(q["lanes"]) == set(LANES), "Missing/extra runtime lane")
    contract = read_json(Path(".github/ci-source-contracts.json"))
    packages = contract["packages"] | contract.get("candidate_package_overrides", {})
    reference = q["reference"]
    marked = pedantic_reference_ids(reference)
    full = reference["selected_ids"]
    excluded = reference["deselected_ids"]
    if profile == "normal":
        excluded = [*excluded, *(nodeid for nodeid in full if nodeid in marked)]
        full = [nodeid for nodeid in full if nodeid not in marked]
    require(
        bool(full) and len(set(full)) == len(full), "Invalid FULL reference identities"
    )
    fast = reference["fast_ids"]
    require(
        bool(fast)
        and len(fast) == len(set(fast))
        and set(fast) <= set(reference["selected_ids"]),
        "Invalid independent FAST membership",
    )
    expected_fast = (
        fast_pr_ids()
        if q["event"] == "pull_request" and profile == "normal"
        else [n for n in fast if profile == "pedantic" or n not in marked]
    )
    require(
        set(expected_fast) <= set(fast) & set(full),
        "Reviewed FAST case missing or excluded",
    )
    run_plan = check_run_plan(
        q["lanes"]["full-0"]["candidate"].get("run_plan"), profile
    )
    capacities = worker_counts(run_plan["covered_workers"], SHARD_COUNT)
    assignments = assign_shards(full, SHARD_COUNT, profile=profile, workers=capacities)
    observed: list[str] = []
    common_identity = None
    common_dependencies = None
    common_execution = None
    for lane, record in q["lanes"].items():
        candidate = record["candidate"]
        require(
            candidate.get("run_plan") == run_plan, "Cross-runner runtime plan changed"
        )
        require(
            all(candidate[key] == value for key, value in source.items()),
            "Lane source mismatch",
        )
        require(
            candidate["lane"] == lane
            and candidate["run_id"] == q["run_id"]
            and (
                candidate["run_attempt"] == q["run_attempt"]
                if q["schema"] == 1
                else candidate["run_attempt"] == record["job"]["origin_attempt"]
            )
            and candidate["event"] == q["event"],
            "Foreign lane/attempt",
        )
        if q["schema"] == 2:
            job = record["job"]
            require(
                job["name"] == f"pytest ({lane})"
                and job["conclusion"] == "success"
                and 1 <= int(job["origin_attempt"]) <= int(q["run_attempt"]),
                "Unsuccessful/foreign producer job",
            )
            execution = {
                key: candidate[key]
                for key in ("environment", "distributions", "distribution_artifact")
            }
            distributions = execution["distributions"]
            require(
                len(distributions) == 2
                and sum(n.endswith(".whl") for n in distributions) == 1
                and sum(n.endswith(".tar.gz") for n in distributions) == 1
                and all(
                    re.fullmatch(r"[0-9a-f]{64}", h) for h in distributions.values()
                )
                and bool(execution["environment"])
                and execution["distribution_artifact"]
                == f"ci-distributions-{source['candidate']}-{q['run_id']}-{q['quality_job']['origin_attempt']}",
                "Invalid runtime build/environment evidence",
            )
            if common_execution is None:
                common_execution = execution
            require(
                execution == common_execution, "Cross-attempt runtime inputs changed"
            )
        identity = record["identity-before"]
        require(
            identity == record["identity-after"], "Installed bytes changed during tests"
        )
        require(set(identity) == {*packages, "chipiron"}, "Scientific identity missing")
        chipiron = identity["chipiron"]
        require(
            chipiron["reference"] == source["candidate"]
            and chipiron["mode"] == "build-candidate"
            and chipiron["editable"] is False
            and chipiron["source_members"] > 0
            and chipiron["package_members"] > 0,
            "Wrong tested installed candidate",
        )
        if common_identity is None:
            common_identity = identity
        require(
            identity == common_identity, "Cross-runner scientific identity mismatch"
        )
        dependencies = {
            p["name"].lower().replace("_", "-"): p["version"]
            for p in record["dependencies"]
        }
        if common_dependencies is None:
            common_dependencies = dependencies
        require(
            dependencies == common_dependencies,
            "Cross-runner dependency versions changed",
        )
        for name, package in packages.items():
            require(
                dependencies[name] == package["version"]
                and identity[name]["members"] == len(package["files"])
                and identity[name]["origin"].endswith(
                    f"/site-packages/{package['module']}/__init__.py"
                ),
                "Scientific dependency mismatch",
            )
        require(
            bool(record["files"])
            and all(
                re.fullmatch(r"[0-9a-f]{64}", sha) for sha in record["files"].values()
            ),
            "Missing artifact hashes",
        )
        metric_file = "full-tests.json" if lane in FULL_LANES else f"{lane}-tests.json"
        require(
            {
                "candidate.json",
                "identity-before.json",
                "identity-after.json",
                "dependencies.json",
                metric_file,
            }
            <= record["files"].keys(),
            "Missing scientific receipt hashes",
        )
        metrics = record["metrics"]
        require(
            candidate["profile"] == metrics["profile"] == profile,
            "Mixed validation profiles",
        )
        if profile == "normal":
            require(
                not set(metrics["selected_ids"]).intersection({
                    *marked,
                    *pedantic_plan()["seconds_by_nodeid"],
                    *metrics["pedantic_ids"],
                }),
                "Pedantic case executed in normal CI",
            )
        workers = capacities[FULL_LANES.index(lane)] if lane in FULL_LANES else 2
        check_execution(metrics, workers_expected=0 if lane == "dashboard" else workers)
        if lane in FULL_LANES:
            require(
                metrics.get("execution_plan")
                == {"workers": workers, "distribution": "loadfile"}
                and metrics.get("torch_threads") == run_plan["torch_threads"],
                "Covered execution differs from the declared runtime plan",
            )
            index = FULL_LANES.index(lane)
            shard = metrics["shard"]
            require(
                shard
                == {
                    "index": index,
                    "count": SHARD_COUNT,
                    "algorithm": PARTITION,
                    "full_selected_ids": full,
                    "full_deselected_ids": excluded,
                },
                "FULL collection mismatch",
            )
            expected = select_shard(
                full, index, SHARD_COUNT, profile=profile, workers=capacities
            )
            require(metrics["selected_ids"] == expected, "Wrong shard assignment")
            require(
                Counter(metrics["deselected_ids"])
                == Counter(excluded)
                + Counter(n for n in full if assignments[n] != index),
                "Unaccounted shard deselection",
            )
            require(
                {".coverage", "full-coverage.json", "full.xml"}
                <= record["files"].keys(),
                "Missing FULL coverage/JUnit",
            )
            observed.extend(metrics["selected_ids"])
        else:
            require(metrics.get("shard") is None, "Unexpected auxiliary sharding")
            if lane == "fast":
                require(
                    Counter(metrics["selected_ids"]) == Counter(expected_fast),
                    "Wrong uncovered FAST membership",
                )
                require("fast.xml" in record["files"], "Missing FAST JUnit")
            if lane == "dashboard":
                require("dashboard.xml" in record["files"], "Missing dashboard JUnit")
    require(Counter(observed) == Counter(full), "FULL union is not exactly once")
    files = q["lanes"]["full-0"]["files"]
    require(
        sum(n.endswith(".whl") for n in files) == 1
        and sum(n.endswith(".tar.gz") for n in files) == 1,
        "Missing tested wheel/sdist artifacts",
    )
    if q["schema"] == 2:
        require(
            q["quality_job"]["conclusion"] == "success", "Unsuccessful build producer"
        )
        require(
            all(
                files.get(n) == h for n, h in common_execution["distributions"].items()
            ),
            "Retained distributions differ from tested bytes",
        )


def api(path: str) -> Any:
    """Read GitHub provenance with a read-only token; never execute response content."""
    request = urllib.request.Request(
        f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def artifacts_for(run_id: str) -> list[dict[str, Any]]:
    """Bound discovery; an unexpectedly large result is not partial evidence."""
    payload = api(f"actions/runs/{run_id}/artifacts?per_page=100")
    require(payload["total_count"] <= 100, "Ambiguous artifact pagination")
    require(isinstance(payload["artifacts"], list), "Malformed artifact list")
    return cast("list[dict[str, Any]]", payload["artifacts"])


def execution_fingerprint(job: dict[str, Any]) -> str:
    """GitHub rewrites inherited job IDs/attempts, but preserves execution facts."""
    fields = (
        "name",
        "status",
        "conclusion",
        "started_at",
        "completed_at",
        "runner_id",
        "runner_name",
        "steps",
    )
    require(
        job["status"] == "completed"
        and job["started_at"]
        and job["completed_at"]
        and job["steps"],
        "Incomplete producer execution",
    )
    return digest(
        json.dumps({key: job[key] for key in fields}, sort_keys=True).encode()
    )


def producer_jobs(run_id: str, attempt: str) -> dict[str, Any]:
    """Resolve contiguous inherited executions, bounded to ten attempts.

    A complete rerun establishes fresh origins even beyond this history window.
    Never substitute an earlier success for the latest failed execution.
    """
    names = {"quality", *(f"pytest ({lane})" for lane in LANES)}
    result: dict[str, Any] = {}
    pending = set(names)
    current = int(attempt)
    require(current > 0, "Invalid run attempt")
    for number in range(current, max(0, current - 10), -1):
        payload = api(f"actions/runs/{run_id}/attempts/{number}/jobs?per_page=100")
        jobs = payload["jobs"]
        require(payload["total_count"] == len(jobs) <= 100, "Incomplete producer jobs")
        relevant = [job for job in jobs if job["name"] in names]
        require(
            len({job["name"] for job in relevant}) == len(relevant),
            "Ambiguous producer jobs",
        )
        by_name = {job["name"]: job for job in relevant}
        if number == current:
            require(set(by_name) == names, "Missing producer jobs")
        for name in tuple(pending):
            job = by_name.get(name)
            if job is None:
                require(name in result, "Missing current producer")
                pending.remove(name)
                continue
            require(str(job["run_id"]) == run_id, "Foreign producer run")
            if number != current and (
                job["status"] != "completed"
                or not job["started_at"]
                or not job["completed_at"]
                or not job["steps"]
            ):
                pending.remove(name)
                continue
            fingerprint = execution_fingerprint(job)
            if name in result and result[name]["execution_sha256"] != fingerprint:
                pending.remove(name)
                continue
            result[name] = {
                "name": name,
                "origin_attempt": str(number),
                "id": job["id"],
                "execution_sha256": fingerprint,
                "conclusion": job["conclusion"],
            }
        if number == 1:
            pending.clear()
        if not pending:
            return result
    require(not pending, "Producer history exceeds ten attempts; use a complete rerun")
    return result


def runtime_artifacts(
    source: dict[str, Any], run_id: str, attempt: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Choose exactly the original artifact for each latest producer execution."""
    jobs = producer_jobs(run_id, attempt)
    artifacts = artifacts_for(run_id)
    result = {}
    for lane in LANES:
        origin = jobs[f"pytest ({lane})"]["origin_attempt"]
        name = f"ci-validation-{lane}-{source['candidate']}-{run_id}-{origin}"
        matches = [a for a in artifacts if a["name"] == name]
        require(len(matches) == 1, "Missing/ambiguous producer artifact")
        artifact = matches[0]
        require(
            not artifact["expired"]
            and re.fullmatch(r"sha256:[0-9a-f]{64}", artifact["digest"]),
            "Unavailable producer artifact",
        )
        result[lane] = artifact
    return result, jobs


def select_runtime_artifacts() -> None:
    """Pass exact retained IDs to the standard artifact action, without rerunning tests."""
    artifacts, _ = runtime_artifacts(
        source_identity(), os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"]
    )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(
            "artifact_ids=" + ",".join(str(a["id"]) for a in artifacts.values()) + "\n"
        )


def assemble(inputs: Path) -> None:
    """Read same-run downloaded evidence and publish a still-incomplete qualification."""
    source = source_identity()
    q: dict[str, Any] = {
        "schema": 2,
        "source": source,
        "profile": validation_profile(),
        "full_qualification": False,
        "complete": False,
        "run_id": os.environ["GITHUB_RUN_ID"],
        "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "event": os.environ["GITHUB_EVENT_NAME"],
        "lanes": {},
    }
    remote, jobs = runtime_artifacts(source, q["run_id"], q["run_attempt"])
    q["quality_job"] = jobs["quality"]
    require(len(list(inputs.iterdir())) == len(LANES), "Wrong artifact directory count")
    for lane in LANES:
        artifact = remote[lane]
        name = artifact["name"]
        root = inputs / name
        files = check_seal(root)
        require(
            not artifact["expired"] and artifact["digest"].startswith("sha256:"),
            "Unavailable runtime artifact",
        )
        require(
            files == download_json(artifact, "artifact-files.json"),
            "Downloaded files differ from GitHub-authenticated manifest",
        )
        record = {
            key: read_json(root / f"{key}.json")
            for key in (
                "candidate",
                "identity-before",
                "identity-after",
                "dependencies",
            )
        }
        metric_name = "full-tests" if lane in FULL_LANES else f"{lane}-tests"
        record.update(
            metrics=read_json(root / f"{metric_name}.json"),
            files=files,
            artifact={key: artifact[key] for key in ("id", "name", "digest")},
            job=jobs[f"pytest ({lane})"],
        )
        q["lanes"][lane] = record
        if lane == "full-0":
            q["reference"] = read_json(root / "full-reference-tests.json")
    check_qualification(q, source)
    write_json(Path(".ci-reports/qualification.json"), q)


def check_coverage(inputs: Path, combined: Path) -> None:
    """Require the combined coverage report to retain every shard's lines and arcs."""
    q = read_json(Path(".ci-reports/qualification.json"))
    require(q["complete"] is False, "Coverage qualification already complete")
    require(q["source"] == source_identity(), "Coverage candidate changed")
    check_qualification(q, q["source"])
    parts = []
    for lane in FULL_LANES:
        record = q["lanes"][lane]
        folder = inputs / record["artifact"]["name"]
        require(check_seal(folder) == record["files"], "Coverage artifact changed")
        parts.append(folder)
    # Reuse the existing complete installed-source/Git byte verifier. The
    # aggregate installs the authenticated tested wheel at its original path.
    spec = importlib.util.spec_from_file_location(
        "coverage_scientific_ci", Path(".github/scripts/scientific_ci.py")
    )
    require(spec is not None and spec.loader is not None, "Missing scientific verifier")
    assert spec is not None and spec.loader is not None
    scientific = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scientific)
    tested = q["lanes"]["full-0"]["identity-before"]["chipiron"]
    installed = Path(tested["origin"]).parent
    require(
        scientific.verify_chipiron_sources(installed.parent, q["source"]["candidate"])
        == (tested["source_members"], tested["package_members"]),
        "Installed coverage source identity changed",
    )
    from .ci_coverage import verify_union

    final = verify_union(
        parts,
        Path(".coverage"),
        None,
        installed,
        Path("src/chipiron").resolve(),
        workers=4,
    )
    write_json(combined, final)
    q["complete"] = True
    q["full_qualification"] = q["profile"] == "pedantic"
    q["coverage"] = {"sha256": digest(combined.read_bytes()), "totals": final["totals"]}
    write_json(Path(".ci-reports/qualification.json"), q)


def documentation_only(base: str, candidate: str) -> bool:
    """Allow only nonempty modifications to an explicit set of existing prose files."""
    changed = (
        subprocess
        .check_output([
            "git",
            "diff",
            "--no-renames",
            "--name-status",
            "-z",
            base,
            candidate,
        ])
        .decode()
        .split("\0")
    )
    changed = changed[:-1] if changed[-1] == "" else changed
    if not changed or len(changed) % 2:
        return False
    for status, name in zip(changed[::2], changed[1::2], strict=True):
        if status != "M" or name not in DOC_PATHS:
            return False
        for ref in (base, candidate):
            if not git("ls-tree", ref, "--", name).startswith("100644 blob "):
                return False
            text = subprocess.check_output(["git", "show", f"{ref}:{name}"]).decode(
                "utf-8"
            )
            if "\0" in text:
                return False
    return True


def shadow_selection(
    changes: list[tuple[str, str]],
    reference: dict[str, Any],
    observations: list[dict[str, Any]],
    *,
    verified_prose: bool = False,
    release: bool = False,
) -> dict[str, Any]:
    """Compare a risk proposal with real inventory/outcomes; never select CI work."""
    pedantic_reference_ids(reference)
    full = reference["selected_ids"]
    categories: set[str] = set()
    files: set[str] = set()
    for status, path in changes:
        if status != "M":
            category = "unknown"
        elif path in DOC_PATHS and verified_prose:
            category = "documentation"
        elif path in SHADOW_COMPONENTS:
            category, component_files = SHADOW_COMPONENTS[path]
            files.update(component_files)
        elif path.startswith((".github/", "scripts/", "requirements")) or path in {
            "pyproject.toml",
            "uv.lock",
            "tox.ini",
            "Makefile",
            ".coveragerc",
            "tests/conftest.py",
            "src/chipiron/utils/path_runtime.py",
        }:
            category = "dependency_build_runtime"
        elif path.startswith((
            "src/chipiron/environments/morpion/",
            "src/chipiron/learningprocesses/",
            "src/chipiron/players/",
            "src/chipiron/models/",
            "tests/environments/test_morpion_",
            "tests/learning/",
        )):
            category = "shared_science_persistence"
        else:
            category = "unknown"
        categories.add(category)
    if not changes:
        categories.add("unknown")
    if release:
        categories.add("release")
    missing = sorted(files - {node.split("::", 1)[0] for node in full})
    broad = bool(missing) or bool(
        categories
        - {
            "documentation",
            "isolated_non_scientific",
            "local_algorithm",
        }
    )
    proposed = [node for node in full if broad or node.split("::", 1)[0] in files]
    proposed_set = set(proposed)
    recorder = TestMetrics()
    for metrics in observations:
        require(not metrics["collect_only"], "Shadow observations must be executions")
        recorder.selected.extend(metrics["selected_ids"])
        recorder.reports.extend(metrics["reports"])
    observed_set = set(recorder.selected)
    require(observed_set <= set(full), "Observed ID outside FULL reference")
    require(
        all(
            report["nodeid"] in observed_set
            and report["phase"] in {"setup", "call", "teardown"}
            and report["outcome"] in {"passed", "failed", "skipped"}
            and type(report["duration"]) in {int, float}
            and math.isfinite(report["duration"])
            and report["duration"] >= 0
            for report in recorder.reports
        ),
        "Invalid shadow outcome or duration",
    )
    failed = sorted({
        str(report["nodeid"])
        for report in recorder.reports
        if report["outcome"] == "failed"
    })
    errors = recorder.execution_errors() if observations else []
    return {
        "schema": 1,
        "authority": "shadow_only",
        "categories": sorted(categories),
        "broad_fallback": broad,
        "unresolved_test_files": missing,
        "reference_ids": full,
        "proposed_selected_ids": proposed,
        "omitted_ids": [node for node in full if node not in proposed_set],
        "observed_failed_ids": failed,
        "missed_observed_failures": [
            node for node in failed if node not in proposed_set
        ],
        "unobserved_ids": sorted(set(full) - observed_set),
        "observation_errors": errors,
        "full_comparison_complete": bool(observations)
        and not errors
        and Counter(recorder.selected) == Counter(full)
        and all(
            m["exit_code"] in {0, 1} and not m["execution_errors"] for m in observations
        ),
        "observed_phase_seconds": sum(float(r["duration"]) for r in recorder.reports)
        if observations
        else None,
        "proposed_observed_phase_seconds": sum(
            float(r["duration"])
            for r in recorder.reports
            if r["nodeid"] in proposed_set
        )
        if observations
        else None,
    }


def shadow(args: argparse.Namespace) -> None:
    """Read immutable diff and existing receipts without changing routing or outcomes."""
    require(args.base and args.reference, "Shadow requires --base and --reference")
    base = git("rev-parse", f"{args.base}^{{commit}}")
    candidate = git("rev-parse", f"{args.candidate}^{{commit}}")
    raw = (
        subprocess
        .check_output([
            "git",
            "diff",
            "--no-renames",
            "--name-status",
            "-z",
            base,
            candidate,
        ])
        .decode()
        .split("\0")
    )
    if raw[-1] == "":
        raw.pop()
    require(len(raw) % 2 == 0, "Malformed changed-path inventory")
    changes = list(zip(raw[::2], raw[1::2], strict=True))
    # Renames, deletions, additions, mode changes and symlinks remain broad.
    changes = [
        (
            status
            if all(
                git("ls-tree", ref, "--", name).startswith("100644 blob ")
                for ref in (base, candidate)
            )
            else "T",
            name,
        )
        for status, name in changes
    ]
    result = shadow_selection(
        changes,
        read_json(args.reference),
        [read_json(p) for p in args.metrics],
        verified_prose=documentation_only(base, candidate),
        release=args.release,
    )
    result.update(
        base=base,
        candidate=candidate,
        tree=git("rev-parse", f"{candidate}^{{tree}}"),
        changes=changes,
    )
    write_json(args.output, result)
    print(
        f"Shadow only: {len(result['proposed_selected_ids'])}/{len(result['reference_ids'])} cases; {', '.join(result['categories'])}"
    )


def check_reuse(
    main: dict[str, Any],
    pr: dict[str, Any],
    run: dict[str, Any],
    jobs: list[dict[str, Any]],
    q: dict[str, Any],
    tested: dict[str, Any],
    artifacts: list[dict[str, Any]],
    head_prs: list[dict[str, Any]],
    *,
    repository_id: int,
    workflow_id: int,
    now: datetime,
) -> None:
    """Authenticate the exact merge topology, tree, run and scientifically complete evidence."""
    require(len(main["parents"]) == 2, "Squash/rebase/direct pushes require FULL")
    require(
        pr["merged"] is True
        and pr["base"]["ref"] == "main"
        and pr["merge_commit_sha"] == main["candidate"]
        and pr["head"]["sha"] == main["parents"][1]
        and pr["head"]["repo"]["id"] == repository_id
        and pr["base"]["repo"]["id"] == repository_id,
        "Untrusted/nonmatching PR",
    )
    require(
        run["event"] == "pull_request"
        and run["status"] == "completed"
        and run["conclusion"] == "success"
        and run["workflow_id"] == workflow_id
        and run["path"] == ".github/workflows/ci.yaml"
        and run["repository"]["id"] == repository_id
        and run["head_repository"]["id"] == repository_id
        and run["head_sha"] == main["parents"][1],
        "Untrusted/failed workflow",
    )
    require(
        [p["number"] for p in head_prs] == [pr["number"]],
        "Ambiguous tested-head PR association",
    )
    # GitHub can clear a run's PR list after merge. The authenticated head-commit
    # association remains mandatory; a populated, conflicting run list is refused.
    require(
        [p["number"] for p in run["pull_requests"]] in ([], [pr["number"]]),
        "Ambiguous PR provenance",
    )
    age = now - datetime.fromisoformat(run["updated_at"].replace("Z", "+00:00"))
    require(timedelta(0) <= age <= MAX_REUSE_AGE, "Expired/future evidence")
    require(
        Counter(j["name"] for j in jobs) == Counter(REQUIRED_JOBS)
        and all(
            j["status"] == "completed"
            and j["conclusion"] == "success"
            and j["run_id"] == run["id"]
            for j in jobs
        ),
        "Incomplete required jobs",
    )
    source = q["source"]
    require(
        source["tree"] == main["tree"]
        and source["parents"] == main["parents"]
        and source["git_objects"] == main["git_objects"],
        "Merge inputs changed",
    )
    require(
        tested["sha"] == source["candidate"]
        and tested["tree"]["sha"] == source["tree"]
        and [p["sha"] for p in tested["parents"]] == main["parents"],
        "Unauthenticated tested commit",
    )
    require(
        q["profile"] == validation_profile()
        and q["event"] == "pull_request"
        and q["run_id"] == str(run["id"])
        and q["run_attempt"] == str(run["run_attempt"])
        and q["complete"] is True
        and re.fullmatch(r"[0-9a-f]{64}", q["coverage"]["sha256"]) is not None,
        "Incomplete/foreign qualification",
    )
    check_qualification(q, source)
    by_id = {a["id"]: a for a in artifacts}
    if q["schema"] == 2:
        origins = producer_jobs(q["run_id"], q["run_attempt"])
        require(q["quality_job"] == origins["quality"], "Build provenance changed")
        for lane, record in q["lanes"].items():
            require(
                record["job"] == origins[f"pytest ({lane})"],
                "Producer provenance changed",
            )
    for record in q["lanes"].values():
        expected = record["artifact"]
        current = by_id[expected["id"]]
        require(
            not current["expired"]
            and all(current[k] == v for k, v in expected.items()),
            "Missing/expired/replaced scientific artifact",
        )


class ArtifactRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward the GitHub credential to an artifact storage redirect."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Follow storage redirects without copying the API authorization header."""
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected.remove_header("Authorization")
        return redirected


def download_json(
    artifact: dict[str, Any], member: str = "qualification.json"
) -> dict[str, Any]:
    """Check GitHub's archive digest before parsing a bounded JSON member."""
    require(
        not artifact["expired"] and artifact["size_in_bytes"] < 64 * 1024**2,
        "Expired/oversized qualification",
    )
    expected_url = (
        f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}"
        f"/actions/artifacts/{artifact['id']}/zip"
    )
    require(artifact["archive_download_url"] == expected_url, "Foreign artifact URL")
    request = urllib.request.Request(
        expected_url,
        headers={
            "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.build_opener(ArtifactRedirect()).open(
        request, timeout=20
    ) as response:
        data = response.read(64 * 1024**2 + 1)
    require(
        len(data) <= 64 * 1024**2 and "sha256:" + digest(data) == artifact["digest"],
        "Qualification archive digest mismatch",
    )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        require(
            archive.namelist().count(member) == 1,
            "Ambiguous qualification member",
        )
        info = archive.getinfo(member)
        require(info.file_size < 64 * 1024**2, "Oversized qualification JSON")
        result = json.loads(archive.read(info))
        require(isinstance(result, dict), "Malformed qualification")
        return cast("dict[str, Any]", result)


def try_reuse(main: dict[str, Any]) -> dict[str, Any]:
    """Find one bounded latest successful PR run; any uncertainty falls back to FULL."""
    require(len(main["parents"]) == 2, "No supported two-parent merge")
    prs = api(f"commits/{main['candidate']}/pulls?per_page=100")
    matching = [
        p for p in prs if p["merge_commit_sha"] == main["candidate"] and p["merged_at"]
    ]
    require(len(matching) == 1, "No unambiguous merged PR")
    pr = api(f"pulls/{matching[0]['number']}")
    head_prs = api(f"commits/{pr['head']['sha']}/pulls?per_page=100")
    workflow = api("actions/workflows/ci.yaml")
    payload = api(
        f"actions/workflows/{workflow['id']}/runs?event=pull_request&status=success"
        f"&head_sha={pr['head']['sha']}&per_page=100"
    )
    require(payload["total_count"] <= 100, "Ambiguous run pagination")
    runs = sorted(payload["workflow_runs"], key=lambda r: r["id"], reverse=True)
    failures = []
    for run in runs[:3]:
        try:
            artifacts = artifacts_for(str(run["id"]))
            suffix = f"-{run['id']}-{run['run_attempt']}"
            candidates = [
                a
                for a in artifacts
                if a["name"].startswith("ci-qualification-")
                and a["name"].endswith(suffix)
            ]
            require(len(candidates) == 1, "No unique qualification artifact")
            q = download_json(candidates[0])
            require(
                candidates[0]["name"]
                == f"ci-qualification-{q['source']['candidate']}{suffix}",
                "Qualification name mismatch",
            )
            tested = api(f"git/commits/{q['source']['candidate']}")
            jobs = api(
                f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100"
            )
            require(jobs["total_count"] <= 100, "Incomplete job pagination")
            check_reuse(
                main,
                pr,
                run,
                jobs["jobs"],
                q,
                tested,
                artifacts,
                head_prs,
                repository_id=int(os.environ["GITHUB_REPOSITORY_ID"]),
                workflow_id=workflow["id"],
                now=datetime.now(UTC),
            )
            return {
                "mode": "reuse",
                "reason": "Authenticated equivalent PR merge tree",
                "candidate": main["candidate"],
                "parents": main["parents"],
                "run_attempt": str(run["run_attempt"]),
                "tested_candidate": q["source"]["candidate"],
                "tree": main["tree"],
                "pr": pr["number"],
                "run_id": str(run["id"]),
                "qualification_digest": candidates[0]["digest"],
            }
        except (
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            OSError,
            zipfile.BadZipFile,
        ) as error:
            failures.append(str(error))
    raise ValueError("No qualifying PR evidence: " + "; ".join(failures))


def route() -> None:
    """Select work explicitly; failure to establish reuse always means new FULL."""
    result: dict[str, Any] = {"mode": "full", "reason": "Default complete validation"}
    try:
        event = os.environ["GITHUB_EVENT_NAME"]
        candidate = os.environ["GITHUB_SHA"]
        require(git("rev-parse", "HEAD") == candidate, "Wrong checkout")
        if event == "pull_request":
            payload = read_json(Path(os.environ["GITHUB_EVENT_PATH"]))
            base = payload["pull_request"]["base"]["sha"]
            if documentation_only(base, candidate):
                result = {
                    "mode": "docs",
                    "reason": "Only reviewed prose paths modified",
                    "base": base,
                    "candidate": candidate,
                }
        elif event == "push" and os.environ["GITHUB_REF"] == "refs/heads/main":
            result = try_reuse(source_identity())
    except (
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        OSError,
        zipfile.BadZipFile,
    ) as error:
        result = {"mode": "full", "reason": f"Evidence reuse refused: {error}"}
    result["profile"] = validation_profile()
    result["tests_executed_by_scope_job"] = False
    write_json(Path(".ci-reports/validation-route.json"), result)
    print(json.dumps(result, indent=2))
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"mode={result['mode']}\n")
        # Reporting only: retain the original uploaded receipt and acceptance gates.
        output.write(f"report={json.dumps(result)}\n")


def main() -> None:
    """Expose bounded workflow operations without a second test runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        choices=(
            "route",
            "seal",
            "assemble",
            "coverage",
            "shadow",
            "select-artifacts",
            "fast",
        ),
    )
    parser.add_argument("path", nargs="?", type=Path, default=Path(".ci-reports"))
    parser.add_argument("--base")
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--metrics", type=Path, nargs="*", default=[])
    parser.add_argument("--release", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path(".ci-reports/risk-selection-shadow.json")
    )
    args = parser.parse_args()
    if args.operation == "fast":
        subprocess.run(
            fast_command(os.environ["GITHUB_EVENT_NAME"], validation_profile()),
            check=True,
        )
    elif args.operation == "route":
        route()
    elif args.operation == "seal":
        seal(args.path)
    elif args.operation == "assemble":
        assemble(args.path)
    elif args.operation == "select-artifacts":
        select_runtime_artifacts()
    elif args.operation == "shadow":
        shadow(args)
    else:
        check_coverage(args.path, Path(".ci-reports/full-coverage.json"))


if __name__ == "__main__":
    main()
