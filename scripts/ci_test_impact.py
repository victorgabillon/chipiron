"""Offline import-impact comparison; never routes CI or certifies omitted tests."""

import argparse
import ast
import io
import json
import subprocess
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .ci_latency import covered_worker_contract, replay
from .ci_test_metrics import worker_counts
from .ci_validation import check_execution, documentation_only, git, shadow_selection


def snapshot(ref: str) -> dict[str, str]:
    """Read tracked Python blobs without imports, checkout writes or worktree scans."""
    entries = subprocess.check_output(["git", "ls-tree", "-rz", ref]).split(b"\0")
    blobs = []
    for entry in filter(None, entries):
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, sha = metadata.split()
        path = raw_path.decode()
        if path.endswith(".py") and mode in (b"100644", b"100755") and kind == b"blob":
            blobs.append((path, sha))
    stream = io.BytesIO(
        subprocess.check_output(
            ["git", "cat-file", "--batch"],
            input=b"".join(sha + b"\n" for _, sha in blobs),
        )
    )
    result = {}
    for path, _ in blobs:
        size = int(stream.readline().split()[2])
        result[path] = stream.read(size).decode("utf-8-sig")
        if stream.read(1) != b"\n":
            message = "Invalid Git blob boundary"
            raise ValueError(message)
    return result


def reverse_imports(sources: dict[str, str]) -> tuple[dict[str, set[str]], list[str]]:
    """Overapproximate literal imports, relative imports and package initialization.

    This is not a sound Python dependency analysis: strings, plugins, native code,
    file reads and shared fixture ownership need additional evidence.
    """
    modules = {}
    for path in sources:
        name = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
        modules[name.removesuffix(".__init__")] = path
    reverse: dict[str, set[str]] = defaultdict(set)
    opaque = []
    for module, path in modules.items():
        try:
            tree = ast.parse(sources[path], filename=path)
        except SyntaxError:
            opaque.append(path)
            continue
        imports = []
        package = module if path.endswith("/__init__.py") else module.rpartition(".")[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                parent = package.split(".") if package else []
                if node.level:
                    parent = parent[: len(parent) - node.level + 1]
                    base = ".".join([*parent, *([node.module] if node.module else [])])
                else:
                    base = node.module or ""
                imports.append(base)
                imports.extend(f"{base}.{alias.name}" for alias in node.names)
            elif isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", ""))
                if name in {
                    "__import__",
                    "import_module",
                    "exec",
                    "eval",
                    "Popen",
                    "system",
                }:
                    opaque.append(path)
        # Importing any submodule also initializes its regular parent packages.
        imports.append(module)
        for imported in imports:
            parts = imported.split(".")
            for index in range(1, len(parts) + 1):
                dependency = modules.get(".".join(parts[:index]))
                if dependency and dependency != path:
                    reverse[dependency].add(path)
    return dict(reverse), sorted(set(opaque))


def impacted_files(
    before: dict[str, str], after: dict[str, str], changed: set[str]
) -> tuple[set[str], list[str]]:
    """Follow both graphs: deleting an import must not erase the old dependency."""
    reverse: dict[str, set[str]] = defaultdict(set)
    opaque = set()
    for sources in (before, after):
        edges, uncertain = reverse_imports(sources)
        opaque.update(uncertain)
        for dependency, callers in edges.items():
            reverse[dependency].update(callers)
    affected = set(changed)
    pending = list(changed)
    while pending:
        for caller in reverse.get(pending.pop(), set()) - affected:
            affected.add(caller)
            pending.append(caller)
    return affected, sorted(opaque)


def compare(
    before: dict[str, str],
    after: dict[str, str],
    changes: list[tuple[str, str]],
    qualification: dict[str, Any],
    *,
    verified_prose: bool = False,
) -> dict[str, Any]:
    """Compare a deliberately incomplete static proposal with the existing guard."""
    workers, worker_provenance = covered_worker_contract(
        [record.get("candidate") for record in qualification["lanes"].values()],
        qualification["profile"],
    )
    observations = [
        record["metrics"]
        for lane, record in sorted(qualification["lanes"].items())
        if lane.startswith("full-")
    ]
    counts = worker_counts(workers, len(observations))
    for index, metrics in enumerate(observations):
        check_execution(metrics, workers_expected=counts[index])
    inventory = qualification["reference"]
    nodes = [node for metrics in observations for node in metrics["selected_ids"]]
    expected = [
        node
        for node in inventory["selected_ids"]
        if qualification["profile"] == "pedantic"
        or node not in inventory["pedantic_ids"]
    ]
    if Counter(nodes) != Counter(expected) or len(set(nodes)) != len(nodes):
        message = "Incomplete historical selection"
        raise ValueError(message)
    affected, opaque = impacted_files(before, after, {path for _, path in changes})
    static = [node for node in expected if node.split("::", 1)[0] in affected]
    guarded = shadow_selection(
        changes, inventory, observations, verified_prose=verified_prose
    )
    # Even a reviewed narrow component keeps every additional literal caller.
    proposed = set(guarded["proposed_selected_ids"]) | set(static)
    broad = guarded["broad_fallback"] or (
        bool(opaque) and guarded["categories"] != ["documentation"]
    )
    if broad:
        proposed = set(inventory["selected_ids"])
    selected = [node for node in expected if node in proposed]
    durations: dict[str, float] = defaultdict(float)
    for metrics in observations:
        for report in metrics["reports"]:
            durations[report["nodeid"]] += report["duration"]
    return {
        "authority": "advisory_only",
        "complete_qualification": False,
        "candidate_collection_required": True,
        "profile": qualification["profile"],
        "observed_covered_workers": workers,
        "worker_plan_provenance": worker_provenance,
        "changes": changes,
        "static_candidate_ids": static,
        "proposed_selected_ids": selected,
        "broad_fallback": broad,
        "risk_categories": guarded["categories"],
        "opaque_python_files": opaque,
        "unobserved_changed_test_files": sorted(
            path
            for _, path in changes
            if path.startswith("tests/")
            and path.endswith(".py")
            and path not in {node.split("::", 1)[0] for node in expected}
        ),
        "historical_selected": len(expected),
        "historical_phase_seconds": sum(durations.values()),
        "static_phase_seconds": sum(durations[node] for node in static),
        "proposed_phase_seconds": sum(durations[node] for node in selected),
        "static_two_worker_test_seconds": replay(static, durations, count_order=False),
        "cost_limit": "Historical phases/two-worker replay only; omit setup, collection, coverage, new cases, fixture cold-start and runner variability. Four-worker phase costs do not measure two-worker performance or contention. Not a wall-time measurement.",
    }


def main() -> None:
    """Require the entire cumulative diff from the recorded evidence tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    if zipfile.is_zipfile(args.qualification):
        with zipfile.ZipFile(args.qualification) as archive:
            qualification = json.loads(archive.read("qualification.json"))
    else:
        qualification = json.loads(args.qualification.read_text())
    baseline = git("rev-parse", f"{args.baseline}^{{commit}}")
    candidate = git("rev-parse", f"{args.candidate}^{{commit}}")
    if (
        not qualification["complete"]
        or git("rev-parse", f"{baseline}^{{tree}}") != qualification["source"]["tree"]
    ):
        message = "Baseline must match the complete evidence tree"
        raise ValueError(message)
    raw = (
        subprocess
        .check_output([
            "git",
            "diff",
            "--no-renames",
            "--name-status",
            "-z",
            baseline,
            candidate,
        ])
        .decode()
        .split("\0")[:-1]
    )
    changes = list(zip(raw[::2], raw[1::2], strict=True))
    result = compare(
        snapshot(baseline),
        snapshot(candidate),
        changes,
        qualification,
        verified_prose=documentation_only(baseline, candidate),
    )
    result.update(
        baseline=baseline,
        candidate=candidate,
        candidate_tree=git("rev-parse", f"{candidate}^{{tree}}"),
        planning_seconds=time.monotonic() - started,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Advisory: {len(result['proposed_selected_ids'])}/{result['historical_selected']} historical cases; {result['planning_seconds']:.3f}s planning"
    )


if __name__ == "__main__":
    main()
