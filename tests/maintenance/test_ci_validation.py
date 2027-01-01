"""Fail-closed partition, artifact, routing and same-tree PR reuse contracts."""

import copy
import importlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
# tests/scripts is a real package. Load the CI namespace privately so neither
# collection nor these tests change application/pytest import-path precedence.
package = ModuleType("ci_speed_fixture")
package.__path__ = [str(ROOT / "scripts")]
sys.modules[package.__name__] = package
spec = importlib.util.spec_from_file_location(
    "ci_speed_fixture.ci_validation", ROOT / "scripts/ci_validation.py"
)
assert spec is not None and spec.loader is not None
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
PARTITION, SHARD_COUNT = gate.PARTITION, gate.SHARD_COUNT
pytestmark = pytest.mark.fast


def execution(ids: list[str], shard: dict[str, Any] | None = None) -> dict[str, Any]:
    """Make complete receipt fixtures; real plugin execution is exercised separately."""
    worker = {
        "selected": ids,
        "deselected": [],
        "shard": shard,
        "profile": gate.validation_profile(),
        "pedantic_ids": [],
    }
    return {
        "profile": gate.validation_profile(),
        "pedantic_ids": [],
        "selected_ids": ids,
        "deselected_ids": [],
        "collect_only": False,
        "exit_code": 0,
        "execution_errors": [],
        "shard": shard,
        "reports": [
            {"nodeid": n, "phase": p, "outcome": "passed", "duration": 0.1}
            for n in ids
            for p in ("setup", "call", "teardown")
        ],
        "worker_collections": {
            "gw0": copy.deepcopy(worker),
            "gw1": copy.deepcopy(worker),
        },
    }


def full_ids() -> list[str]:
    """Use two real file names in every partition, including parameterized cases."""
    return sorted(
        f"test_partition_{index}.py::test_ok[{p}]"
        for index in range(2 * SHARD_COUNT)
        for p in range(2)
    )


@pytest.mark.parametrize("workers", [2, 4, 6, 8])
def test_local_workers_keep_explicit_plan_and_reference(workers: int) -> None:
    """Different local counts must preserve every phase and collection check."""
    data = execution(["test_one.py::test_ok", "test_two.py::test_ok"])
    sample = data["worker_collections"]["gw0"]
    data["worker_collections"] = {
        f"gw{i}": copy.deepcopy(sample) for i in range(workers)
    }
    data["execution_plan"] = {"workers": workers, "distribution": "loadfile"}
    for r in data["reports"]:
        r["worker_id"] = "gw0"
    reference = copy.deepcopy(data)
    reference.update(collect_only=True, reports=[], worker_collections={})
    reference["execution_plan"] = {"workers": 0, "distribution": "no"}
    gate.check_local_execution(data, reference, workers_expected=workers)
    with pytest.raises(ValueError, match="approved run plan"):
        gate.check_local_execution(data, reference, workers_expected=workers + 1)
    changed = copy.deepcopy(data)
    changed["worker_collections"].pop("gw0")
    with pytest.raises(ValueError, match="worker count"):
        gate.check_local_execution(changed, reference, workers_expected=workers)
    for key in ("selected_ids", "deselected_ids", "pedantic_ids", "profile"):
        changed = copy.deepcopy(reference)
        if key == "profile":
            changed[key] = "normal" if data[key] != "normal" else "pedantic"
        else:
            changed[key] = ["unexpected"]
        with pytest.raises(ValueError, match="Local reference differs"):
            gate.check_local_execution(data, changed, workers_expected=workers)
    changed = copy.deepcopy(data)
    changed["reports"][0]["worker_id"] = "unknown"
    with pytest.raises(ValueError, match="undeclared worker"):
        gate.check_local_execution(changed, reference, workers_expected=workers)
    changed = copy.deepcopy(data)
    changed["reports"][0]["worker_id"] = "gw1"
    with pytest.raises(ValueError, match="moved between workers"):
        gate.check_local_execution(changed, reference, workers_expected=workers)
    changed = copy.deepcopy(data)
    changed["reports"].pop()
    with pytest.raises(ValueError, match="Incomplete/duplicate"):
        gate.check_local_execution(changed, reference, workers_expected=workers)
    with pytest.raises(ValueError, match="execution plan differs"):
        gate.check_local_execution(
            data, reference, workers_expected=workers, distribution="load"
        )


@pytest.mark.parametrize("workers", [True, -1, 2.0, "2"])
def test_expected_worker_count_requires_explicit_integer(workers: Any) -> None:
    """Coercion must not turn malformed run-plan values into valid evidence."""
    with pytest.raises(ValueError, match="explicit nonnegative integer"):
        gate.check_execution({}, workers_expected=workers)


def test_runtime_receipt_binds_the_same_inputs_as_the_aggregate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real receipt writer must not omit newly authenticated source inputs."""
    specification = importlib.util.spec_from_file_location(
        "runtime_receipt_fixture", ROOT / ".github/scripts/ci_evidence.py"
    )
    assert specification is not None and specification.loader is not None
    writer = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(writer)
    candidate = "a" * 40

    def git_output(args: list[str], **_kwargs: Any) -> str:
        if args == ["git", "rev-parse", "HEAD"]:
            return candidate
        if args[1] == "show":
            return " ".join(["c" * 40, "d" * 40])
        if args[-1].endswith("^{tree}"):
            return "b" * 40
        assert args[-1].removeprefix(candidate + ":") in gate.INPUTS
        return "e" * 40

    monkeypatch.setattr(writer.subprocess, "check_output", git_output)
    for name, value in {
        "GITHUB_SHA": candidate,
        "CI_TEST_LANE": "dashboard",
        "CI_COVERED_WORKERS": "4",
        "GITHUB_ENV": str(tmp_path / "github-env"),
        "CI_INSTALLER": "uv",
        "GITHUB_RUN_ID": "7",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_EVENT_NAME": "pull_request",
        "CI_DISTRIBUTION_ARTIFACT": "build-1",
        "ImageOS": "ubuntu24",
        "ImageVersion": "20261227",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".ci-dist").mkdir()
    (tmp_path / ".ci-dist/chipiron.whl").write_bytes(b"wheel")
    (tmp_path / ".ci-dist/chipiron.tar.gz").write_bytes(b"source")
    for lane, capacity in [
        ("dashboard", 4),
        ("dashboard", [1, 4, 4, 4, 4, 4]),
        ("full-0", [1, 4, 4, 4, 4, 4]),
        ("full-1", [1, 4, 4, 4, 4, 4]),
    ]:
        environment = tmp_path / f"github-env-{lane}"
        monkeypatch.setenv("CI_TEST_LANE", lane)
        monkeypatch.setenv("CI_COVERED_WORKERS", json.dumps(capacity))
        monkeypatch.setenv("GITHUB_ENV", str(environment))
        writer.main()
        receipt = gate.read_json(tmp_path / ".ci-reports/candidate.json")
        assert receipt["git_objects"] == {path: "e" * 40 for path in gate.INPUTS}
        assert receipt["lane"] == lane
        assert receipt["run_plan"]["covered_workers"] == capacity
        if lane == "dashboard":
            assert not environment.exists()
        else:
            workers = 1 if lane == "full-0" else 4
            assert environment.read_text() == f"CI_LANE_WORKERS={workers}\n"
        assert receipt["distribution_artifact"] == "build-1"
        assert receipt["distributions"]["chipiron.whl"] == gate.digest(b"wheel")
        assert receipt["environment"]["python"] == sys.version


@pytest.fixture
def evidence(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Build a fully bound PR/main pair with distinct SHAs and an equal tree."""
    monkeypatch.setattr(gate, "pedantic_plan", lambda: {"seconds_by_nodeid": {}})
    source = {
        "candidate": "a" * 40,
        "tree": "b" * 40,
        "parents": ["c" * 40, "d" * 40],
        "git_objects": {p: "e" * 40 for p in gate.INPUTS},
    }
    contract = gate.read_json(ROOT / ".github/ci-source-contracts.json")
    packages = contract["packages"] | contract.get("candidate_package_overrides", {})
    identity = {
        name: {
            "members": len(p["files"]),
            "origin": f"/env/site-packages/{p['module']}/__init__.py",
        }
        for name, p in packages.items()
    }
    identity["chipiron"] = {
        "reference": source["candidate"],
        "mode": "build-candidate",
        "editable": False,
        "source_members": 539,
        "package_members": 577,
    }
    ids = full_ids()
    monkeypatch.setattr(gate, "fast_pr_ids", lambda: ids[:1])
    q: dict[str, Any] = {
        "schema": 1,
        "profile": gate.validation_profile(),
        "full_qualification": gate.validation_profile() == "pedantic",
        "source": source,
        "run_id": "7",
        "run_attempt": "1",
        "event": "pull_request",
        "complete": True,
        "lanes": {},
        "coverage": {"sha256": "f" * 64},
        "reference": {
            "profile": "pedantic",
            "pedantic_ids": [],
            "collect_only": True,
            "exit_code": 0,
            "reports": [],
            "selected_ids": ids,
            "fast_ids": ids[:1],
            "deselected_ids": [],
            "shard": None,
        },
    }
    artifacts = []
    for lane in gate.LANES:
        shard = None
        selected = ids[:1] if lane == "fast" else [f"{lane}::test_aux"]
        if lane in gate.FULL_LANES:
            index = gate.FULL_LANES.index(lane)
            shard = {
                "index": index,
                "count": SHARD_COUNT,
                "algorithm": PARTITION,
                "full_selected_ids": ids,
                "full_deselected_ids": [],
            }
            selected = gate.select_shard(ids, index, SHARD_COUNT, profile=q["profile"])
        metrics = execution(selected, shard)
        if lane == "dashboard":
            metrics["worker_collections"] = {}
        if shard is not None:
            # This shared receipt is relabeled by profile-contract tests. Two
            # workers are valid for either profile; four are tested separately.
            workers = 2
            sample = metrics["worker_collections"]["gw0"]
            metrics["worker_collections"] = {
                f"gw{i}": copy.deepcopy(sample) for i in range(workers)
            }
            metrics["execution_plan"] = {"workers": workers, "distribution": "loadfile"}
            metrics["torch_threads"] = 1
            deselected = [n for n in ids if n not in selected]
            metrics["deselected_ids"] = deselected
            for worker in metrics["worker_collections"].values():
                worker["deselected"] = deselected
        artifact = {
            "id": len(artifacts) + 1,
            "name": f"artifact-{lane}",
            "digest": "sha256:" + "1" * 64,
        }
        artifacts.append({**artifact, "expired": False})
        files = {
            name: "2" * 64
            for name in (
                "candidate.json",
                "identity-before.json",
                "identity-after.json",
                "dependencies.json",
                "full-tests.json" if shard else f"{lane}-tests.json",
            )
        }
        if shard:
            files.update({
                name: "3" * 64
                for name in (".coverage", "full-coverage.json", "full.xml")
            })
        if lane == "full-0":
            files.update({"chipiron.whl": "4" * 64, "chipiron.tar.gz": "5" * 64})
        if lane == "fast":
            files["fast.xml"] = "6" * 64
        if lane == "dashboard":
            files["dashboard.xml"] = "6" * 64
        q["lanes"][lane] = {
            "candidate": {
                **source,
                "lane": lane,
                "profile": gate.validation_profile(),
                "run_plan": {
                    "covered_workers": 2,
                    "installer": "uv",
                    "torch_threads": 1,
                },
                "run_id": "7",
                "run_attempt": "1",
                "event": "pull_request",
                "distribution_artifact": f"ci-distributions-{source['candidate']}-7-1",
                "distributions": {
                    "chipiron.whl": "4" * 64,
                    "chipiron.tar.gz": "5" * 64,
                },
                "environment": {
                    "python": "3.14.10",
                    "runner_image": "ubuntu24",
                    "runner_image_version": "20261227",
                },
            },
            "identity-before": copy.deepcopy(identity),
            "identity-after": copy.deepcopy(identity),
            "dependencies": [
                {"name": n, "version": p["version"]} for n, p in packages.items()
            ],
            "metrics": metrics,
            "files": files,
            "artifact": artifact,
        }
    now = datetime(2026, 11, 16, 12, tzinfo=UTC)
    return {
        "main": {**source, "candidate": "6" * 40},
        "pr": {
            "number": 17,
            "merged": True,
            "merge_commit_sha": "6" * 40,
            "head": {"sha": "d" * 40, "repo": {"id": 19}},
            "base": {"ref": "main", "repo": {"id": 19}},
        },
        "run": {
            "id": 7,
            "run_attempt": 1,
            "event": "pull_request",
            "status": "completed",
            "conclusion": "success",
            "workflow_id": 23,
            "path": ".github/workflows/ci.yaml",
            "repository": {"id": 19},
            "head_repository": {"id": 19},
            "head_sha": "d" * 40,
            "pull_requests": [{"number": 17}],
            "updated_at": now.isoformat(),
        },
        "jobs": [
            {"name": name, "run_id": 7, "status": "completed", "conclusion": "success"}
            for name in sorted(gate.REQUIRED_JOBS)
        ],
        "q": q,
        "tested": {
            "sha": source["candidate"],
            "tree": {"sha": source["tree"]},
            "parents": [{"sha": p} for p in source["parents"]],
        },
        "artifacts": artifacts,
        "head_prs": [{"number": 17}],
        "repository_id": 19,
        "workflow_id": 23,
        "now": now,
    }


def test_distinct_commit_same_reviewed_merge_tree_reuses(
    evidence: dict[str, Any],
) -> None:
    """Source equivalence, not commit equality, permits a normal reviewed merge."""
    assert evidence["main"]["candidate"] != evidence["q"]["source"]["candidate"]
    gate.check_reuse(**evidence)
    evidence["run"]["pull_requests"] = []
    gate.check_reuse(**evidence)
    for association in ([], [{"number": 18}], [{"number": 17}, {"number": 18}]):
        evidence["head_prs"] = association
        with pytest.raises(ValueError, match="tested-head PR association"):
            gate.check_reuse(**evidence)


@pytest.mark.parametrize(
    "fault",
    [
        "base_advanced",
        "squash",
        "rebase",
        "tree",
        "configuration",
        "dependency",
        "identity_missing",
        "identity_changed",
        "artifact_missing",
        "artifact_expired",
        "artifact_digest",
        "failed_job",
        "skipped_job",
        "missing_job",
        "cancelled_run",
        "partial",
        "wrong_attempt",
        "fork",
        "foreign_workflow",
        "ambiguous_pr",
        "expired",
        "failed_phase",
        "missing_teardown",
        "duplicate_execution",
        "wrong_selection",
        "wrong_reference",
        "worker_disagreement",
        "missing_lane",
        "dashboard_workers",
        "dashboard_phases",
        "dashboard_junit",
        "duration_plan",
        "coverage",
        "distribution",
    ],
)
def test_reuse_refuses_incomplete_or_changed_evidence(
    evidence: dict[str, Any], fault: str
) -> None:
    """Every uncertain scientific or GitHub identity forces new FULL validation."""
    q = evidence["q"]
    lane = q["lanes"]["full-0"]
    if fault == "base_advanced":
        evidence["main"]["parents"][0] = "9" * 40
    elif fault in {"squash", "rebase"}:
        evidence["main"]["parents"] = ["c" * 40]
    elif fault == "tree":
        evidence["main"]["tree"] = "9" * 40
    elif fault == "configuration":
        evidence["main"]["git_objects"] = {
            **evidence["main"]["git_objects"],
            "pyproject.toml": "9" * 40,
        }
    elif fault == "dependency":
        lane["dependencies"][0]["version"] = "0.0.0"
    elif fault == "identity_missing":
        del lane["identity-before"]["algorhino-anemone"]
    elif fault == "identity_changed":
        lane["identity-after"]["chipiron"]["reference"] = "9" * 40
    elif fault == "artifact_missing":
        evidence["artifacts"].pop()
    elif fault == "artifact_expired":
        evidence["artifacts"][0]["expired"] = True
    elif fault == "artifact_digest":
        evidence["artifacts"][0]["digest"] = "sha256:" + "9" * 64
    elif fault == "failed_job":
        evidence["jobs"][0]["conclusion"] = "failure"
    elif fault == "skipped_job":
        evidence["jobs"][0]["conclusion"] = "skipped"
    elif fault == "missing_job":
        evidence["jobs"].pop()
    elif fault == "cancelled_run":
        evidence["run"]["conclusion"] = "cancelled"
    elif fault == "partial":
        q["complete"] = False
        q["full_qualification"] = False
    elif fault == "wrong_attempt":
        q["run_attempt"] = "2"
    elif fault == "fork":
        evidence["pr"]["head"]["repo"]["id"] = 20
    elif fault == "foreign_workflow":
        evidence["run"]["workflow_id"] = 24
    elif fault == "ambiguous_pr":
        evidence["run"]["pull_requests"].append({"number": 18})
    elif fault == "expired":
        evidence["now"] += timedelta(days=8)
    elif fault == "failed_phase":
        lane["metrics"]["reports"][0]["outcome"] = "failed"
    elif fault == "missing_teardown":
        lane["metrics"]["reports"].pop()
    elif fault == "duplicate_execution":
        lane["metrics"]["reports"].append(lane["metrics"]["reports"][0])
    elif fault == "wrong_selection":
        lane["metrics"]["selected_ids"].pop()
    elif fault == "wrong_reference":
        q["reference"]["selected_ids"] = q["reference"]["selected_ids"][1:]
    elif fault == "worker_disagreement":
        lane["metrics"]["worker_collections"]["gw1"]["selected"] = []
    elif fault == "missing_lane":
        del q["lanes"]["dashboard"]
    elif fault == "dashboard_workers":
        q["lanes"]["dashboard"]["metrics"]["worker_collections"] = {"gw0": {}}
    elif fault == "dashboard_phases":
        q["lanes"]["dashboard"]["metrics"]["reports"].pop()
    elif fault == "dashboard_junit":
        del q["lanes"]["dashboard"]["files"]["dashboard.xml"]
    elif fault == "duration_plan":
        evidence["main"]["git_objects"] = {
            **evidence["main"]["git_objects"],
            ".github/ci-test-durations.json": "9" * 40,
        }
    elif fault == "coverage":
        del q["coverage"]
    else:
        del lane["files"]["chipiron.whl"]
    with pytest.raises((KeyError, ValueError)):
        gate.check_reuse(**evidence)


def test_main_advance_requires_new_equivalent_candidate(
    evidence: dict[str, Any],
) -> None:
    """A new base can reuse only new evidence with that exact merge topology."""
    evidence["main"]["parents"] = ["9" * 40, "d" * 40]
    with pytest.raises(ValueError):
        gate.check_reuse(**evidence)
    evidence["q"] = copy.deepcopy(evidence["q"])
    evidence["q"]["source"]["parents"] = evidence["main"]["parents"]
    for lane in evidence["q"]["lanes"].values():
        lane["candidate"]["parents"] = evidence["main"]["parents"]
    evidence["tested"]["parents"][0]["sha"] = "9" * 40
    gate.check_reuse(**evidence)


def test_artifact_seal_detects_missing_added_and_corrupt_files(tmp_path: Path) -> None:
    """Raw coverage and installed evidence cannot disappear or change in transit."""
    path = tmp_path / ".coverage"
    path.write_bytes(b"raw coverage")
    gate.seal(tmp_path)
    gate.check_seal(tmp_path)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        gate.check_seal(tmp_path)
    path.unlink()
    with pytest.raises(ValueError):
        gate.check_seal(tmp_path)
    path.write_bytes(b"raw coverage")
    (tmp_path / "extra").write_text("unexpected")
    with pytest.raises(ValueError):
        gate.check_seal(tmp_path)


def test_hosted_worker_comparison_requires_a_declared_consistent_plan(
    evidence: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounded worker experiments preserve qualification and reject ambiguity."""
    monkeypatch.setattr(
        gate, "fast_pr_ids", lambda: evidence["q"]["reference"]["fast_ids"]
    )
    for workers in (2, 3, 4, [1, 3, 3, 3, 3, 3], [1, 4, 4, 4, 4, 4]):
        q = copy.deepcopy(evidence["q"])
        q.update(profile="normal", full_qualification=False)
        plan = {"covered_workers": workers, "installer": "uv", "torch_threads": 1}
        for lane, record in q["lanes"].items():
            record["candidate"].update(profile="normal", run_plan=copy.deepcopy(plan))
            if lane in gate.FULL_LANES:
                index = gate.FULL_LANES.index(lane)
                selected = gate.select_shard(
                    q["reference"]["selected_ids"],
                    index,
                    SHARD_COUNT,
                    "normal",
                    workers=workers,
                )
                record["metrics"] = execution(selected, record["metrics"]["shard"])
                record["metrics"]["deselected_ids"] = [
                    n for n in q["reference"]["selected_ids"] if n not in selected
                ]
            metrics = record["metrics"]
            metrics["profile"] = "normal"
            for worker in metrics["worker_collections"].values():
                worker["profile"] = "normal"
                worker["deselected"] = metrics["deselected_ids"]
            if lane in gate.FULL_LANES:
                actual_workers = gate.worker_counts(workers, SHARD_COUNT)[
                    gate.FULL_LANES.index(lane)
                ]
                sample = metrics["worker_collections"]["gw0"]
                metrics["worker_collections"] = {
                    f"gw{i}": copy.deepcopy(sample) for i in range(actual_workers)
                }
                metrics["execution_plan"] = {
                    "workers": actual_workers,
                    "distribution": "loadfile",
                }
                metrics["torch_threads"] = 1
        gate.check_qualification(q, q["source"])
        for fault in ("missing", "cross_lane", "observed_workers", "threads"):
            broken = copy.deepcopy(q)
            record = broken["lanes"]["full-0"]
            if fault == "missing":
                del record["candidate"]["run_plan"]
            elif fault == "cross_lane":
                broken["lanes"]["fast"]["candidate"]["run_plan"]["installer"] = "pip"
            elif fault == "observed_workers":
                record["metrics"]["execution_plan"]["workers"] = 6
            else:
                record["metrics"]["torch_threads"] = None
            with pytest.raises(ValueError):
                gate.check_qualification(broken, broken["source"])
    with pytest.raises(ValueError, match="runtime plan"):
        gate.check_run_plan({**plan, "covered_workers": 4}, "pedantic")


def test_artifact_redirect_strips_github_credential() -> None:
    """The signed storage URL must not receive repository credentials."""
    req = urllib.request.Request(
        "https://api.github.com/archive", headers={"Authorization": "Bearer private"}
    )
    redirected = gate.ArtifactRedirect().redirect_request(
        req, None, 302, "Found", {}, "https://storage.example/archive"
    )
    assert redirected is not None and not redirected.has_header("Authorization")


@pytest.mark.parametrize(
    "profile, capacities",
    [
        pytest.param("normal", 2, id="normal"),
        pytest.param("pedantic", 2, id="pedantic"),
        pytest.param("normal", 3, id="normal-three-workers"),
        pytest.param("normal", [1, 4, 4, 4, 4, 4], id="normal-isolated"),
    ],
)
def test_real_four_shard_xdist_selection_matches_unsharded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    capacities: int | list[int],
) -> None:
    """Execute hosted pytest argv with real workers and retain local Tox semantics."""
    monkeypatch.setenv("CHIPIRON_CI_PROFILE", profile)
    for name in {n.split("::")[0] for n in full_ids()}:
        (tmp_path / name).write_text(
            "import pytest\n@pytest.mark.parametrize('x',[0,1])\ndef test_ok(x): assert x < 2\n@pytest.mark.skip(reason='setup skip')\ndef test_skip(): pass\n"
            "@pytest.mark.pedantic\ndef test_pedantic(): pass\n"
        )
    (tmp_path / "conftest.py").write_text(
        "import json\nfrom pathlib import Path\nimport ci_test_metrics\n"
        "def pytest_configure(config):\n"
        " ci_test_metrics.pedantic_plan = lambda: {'seconds_by_nodeid': {\n"
        "  p.name + '::test_pedantic': 61 for p in Path('.').glob('test_partition_*.py')}}\n"
        " if not hasattr(config, 'workerinput'):\n"
        "  Path('parsed.json').write_text(json.dumps({\n"
        "   'args': list(config.invocation_params.args),\n"
        "   'collect_only': config.option.collectonly,\n"
        "   'workers': config.option.numprocesses,\n"
        "   'dist': config.option.dist,\n"
        "   'reorder': config.option.loadscopereorder,\n"
        "   'marker': config.option.markexpr,\n"
        "   'index': config.getoption('ci_shard_index'),\n"
        "   'count': config.getoption('ci_shard_count')}))\n"
    )
    workflow = yaml.load(
        (ROOT / ".github/workflows/ci.yaml").read_text(), Loader=yaml.BaseLoader
    )
    steps = workflow["jobs"]["pytest"]["steps"]
    tox = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["tox"]
    local_command = next(
        command
        for command in tox["env"]["py314"]["commands"]
        if command[:2] == ["python", "scripts/ci_test_metrics.py"]
    )
    required_args = [
        arg.replace("{env:CHIPIRON_TEST_WORKERS:2}", "2")
        for arg in local_command[2:]
        if isinstance(arg, str) and not arg.startswith("--basetemp=")
    ]

    def run(index: int | None) -> dict[str, Any]:
        name = (
            "Collect unchanged unsharded FULL reference"
            if index is None
            else "Test installed package"
        )
        shell = next(s["run"] for s in steps if s.get("name") == name)
        shell = shell.splitlines()[0].replace("${{ runner.temp }}", str(tmp_path))
        shell = shell.replace("${{ matrix.shard }}", str(index))
        workers = gate.worker_counts(capacities, SHARD_COUNT)[index or 0]
        shell = shell.replace('"$CI_LANE_WORKERS"', str(workers))
        command = shlex.split(shell)
        if "scripts/ci_runner_resources.py" in command:
            command = command[command.index("--") + 1 :]
        assert command[:2] == [".tox/py314/bin/python", "scripts/ci_test_metrics.py"]
        expected_args = list(required_args)
        if index is not None:
            expected_args[expected_args.index("-n") + 1] = str(workers)
        assert command[2 : 2 + len(expected_args)] == expected_args
        command[:2] = [sys.executable, str(ROOT / "scripts/ci_test_metrics.py")]
        result = subprocess.run(
            command,
            cwd=tmp_path,
            env={
                **{
                    key: value
                    for key, value in os.environ.items()
                    if key != "CI_TEST_METRICS_OUTPUT"
                },
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                "PYTEST_PLUGINS": "xdist.plugin,pytest_cov.plugin",
                "CI_COVERED_WORKERS": json.dumps(capacities),
            },
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        parsed = gate.read_json(tmp_path / "parsed.json")
        assert parsed == {
            "args": ["-p", "ci_test_metrics", *command[2:]],
            "collect_only": index is None,
            "workers": 0 if index is None else workers,
            "dist": "no" if index is None else "loadfile",
            "reorder": index is None,
            "marker": "not integration and not external_data",
            "index": index,
            "count": None if index is None else SHARD_COUNT,
        }
        metrics = gate.read_json(tmp_path / ".ci-reports/tests.json")
        assert metrics["collect_only"] == (index is None)
        return metrics

    reference = run(None)
    files = sorted({nodeid.split("::")[0] for nodeid in full_ids()})
    assert reference["selected_ids"] == [
        f"{filename}::{case}"
        for filename in files
        for case in ("test_ok[0]", "test_ok[1]", "test_skip", "test_pedantic")
    ]
    assert reference["pedantic_ids"] == [
        f"{filename}::test_pedantic" for filename in files
    ]
    seen: list[str] = []
    for index in range(SHARD_COUNT):
        metrics = run(index)
        gate.check_execution(
            metrics, workers_expected=gate.worker_counts(capacities, SHARD_COUNT)[index]
        )
        expected = [
            n
            for n in reference["selected_ids"]
            if profile == "pedantic" or n not in reference["pedantic_ids"]
        ]
        assert metrics["shard"]["full_selected_ids"] == expected
        assert metrics["profile"] == profile
        seen.extend(metrics["selected_ids"])
    assert Counter(seen) == Counter(expected)
    assert all(count == 1 for count in Counter(seen).values())


@pytest.mark.parametrize(
    "event", ["schedule", "workflow_dispatch", "push", "pull_request"]
)
def test_route_uncertainty_never_skips_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    """Scheduled/manual/direct/ambiguous pushes and unknown PR changes stay complete."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setattr(gate, "git", lambda *args: "a" * 40)
    monkeypatch.setattr(gate, "source_identity", dict)
    monkeypatch.setattr(
        gate,
        "try_reuse",
        lambda source: (_ for _ in ()).throw(ValueError("No evidence")),
    )
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(tmp_path / "missing-event.json"))
    gate.route()
    assert (
        gate.read_json(tmp_path / ".ci-reports/validation-route.json")["mode"] == "full"
    )


def test_documentation_policy_checks_content_paths_modes_and_nonempty_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dependencies, workflow, tests, renames, symlinks and unknown docs never qualify."""
    monkeypatch.chdir(tmp_path)

    def run(*args: str) -> str:
        return subprocess.check_output(["git", *args], text=True).strip()

    run("init", "-q")
    run("config", "user.email", "ci@example.invalid")
    run("config", "user.name", "CI test")
    (tmp_path / "docs").mkdir()
    doc = tmp_path / "docs/testing.md"
    doc.write_text("Original prose\n")
    run("add", ".")
    run("commit", "-qm", "base")
    base = run("rev-parse", "HEAD")
    assert not gate.documentation_only(base, base)
    doc.write_text("Updated prose\n")
    run("commit", "-qam", "docs")
    assert gate.documentation_only(base, "HEAD")
    doc.unlink()
    doc.symlink_to("elsewhere")
    run("add", ".")
    run("commit", "-qm", "symlink")
    assert not gate.documentation_only(base, "HEAD")
    for name in (
        "pyproject.toml",
        ".github/workflows/ci.yaml",
        "tests/test_unknown.py",
        "docs/unknown.md",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("new input\n")
        run("add", ".")
        run("commit", "-qm", "stronger")
        assert not gate.documentation_only(base, "HEAD")
    # Exercise the actual CLI on this real multi-risk diff, including its symlink.
    monkeypatch.setattr(gate, "pedantic_plan", lambda: {"seconds_by_nodeid": {}})
    reference = {
        "profile": "pedantic",
        "pedantic_ids": [],
        "collect_only": True,
        "exit_code": 0,
        "reports": [],
        "shard": None,
        "selected_ids": ["test_contract.py::test_pass"],
        "deselected_ids": [],
    }
    gate.write_json(tmp_path / "reference.json", reference)
    route_path = tmp_path / ".ci-reports/validation-route.json"
    gate.write_json(route_path, {"mode": "full", "reason": "Authoritative route"})
    prior_route = route_path.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ci_validation",
            "shadow",
            "--base",
            base,
            "--reference",
            str(tmp_path / "reference.json"),
        ],
    )
    gate.main()
    result = gate.read_json(tmp_path / ".ci-reports/risk-selection-shadow.json")
    assert result["authority"] == "shadow_only"
    assert result["proposed_selected_ids"] == reference["selected_ids"]
    assert result["base"] == base and result["candidate"] == run("rev-parse", "HEAD")
    assert result["tree"] == run("rev-parse", "HEAD^{tree}")
    assert ["T", "docs/testing.md"] in result["changes"]
    assert route_path.read_bytes() == prior_route


@pytest.mark.parametrize(
    ("status", "path", "category"),
    [
        (
            "M",
            "src/chipiron/environments/morpion/bootstrap/continuous_resources.py",
            "shared_science_persistence",
        ),
        (
            "M",
            "tests/environments/test_morpion_lifecycle_continuation.py",
            "shared_science_persistence",
        ),
        (
            "M",
            "tests/environments/test_morpion_managed_storage.py",
            "shared_science_persistence",
        ),
        ("M", ".github/workflows/ci.yaml", "dependency_build_runtime"),
        ("M", "pyproject.toml", "dependency_build_runtime"),
        ("M", "scripts/ci_validation.py", "dependency_build_runtime"),
        ("M", "src/chipiron/new_component.py", "unknown"),
        ("M", "docs/unknown.md", "unknown"),
        ("D", "docs/testing.md", "unknown"),
        ("T", "docs/testing.md", "unknown"),
        ("A", "src/chipiron/displays/integer_reduction_svg_adapter.py", "unknown"),
    ],
)
def test_shadow_broad_risks_retain_historical_failure_witnesses(
    evidence: dict[str, Any],
    status: str,
    path: str,
    category: str,
) -> None:
    """PR188 storage/shutdown and native lifecycle failures cannot be narrowed away."""
    reference = evidence["q"]["reference"]
    reference["selected_ids"] = [
        "tests/environments/test_morpion_managed_storage.py::test_fd_permission_race_requires_positive_process_death",
        "tests/environments/test_morpion_monitor_shutdown_edges.py::test_cleanup_discovery_exception_reaps_owned_processes_and_restores_handlers",
        "tests/environments/test_morpion_lifecycle_continuation.py::test_native_pause_resume_lifecycle",
    ]
    data = execution(reference["selected_ids"])
    data["reports"][1]["outcome"] = "failed"
    data["exit_code"] = 1
    result = gate.shadow_selection([(status, path)], reference, [data])
    assert result["authority"] == "shadow_only"
    assert result["categories"] == [category]
    assert result["broad_fallback"]
    assert result["proposed_selected_ids"] == reference["selected_ids"]
    assert result["full_comparison_complete"]
    assert result["observed_failed_ids"] == [reference["selected_ids"][0]]
    assert result["missed_observed_failures"] == []


@pytest.mark.parametrize("component", list(gate.SHADOW_COMPONENTS))
def test_shadow_component_selection_exposes_missed_failures_and_missing_inventory(
    evidence: dict[str, Any],
    component: str,
) -> None:
    """A shadow miss remains visible; missing mapped files force complete selection."""
    category, files = gate.SHADOW_COMPONENTS[component]
    reference = evidence["q"]["reference"]
    expected = [f"{name}::test_contract[p]" for name in files]
    other = "tests/other.py::test_unexpected_consumer"
    reference["selected_ids"] = [*expected, other]
    data = execution(reference["selected_ids"])
    data["reports"][-2]["outcome"] = "failed"
    data["exit_code"] = 1
    result = gate.shadow_selection([("M", component)], reference, [data])
    assert result["categories"] == [category]
    assert result["proposed_selected_ids"] == expected
    assert result["omitted_ids"] == [other]
    assert result["missed_observed_failures"] == [other]
    assert result["full_comparison_complete"]
    assert result["proposed_observed_phase_seconds"] < result["observed_phase_seconds"]
    mixed = gate.shadow_selection(
        [("M", component), ("M", "unknown.py")], reference, [data]
    )
    assert mixed["broad_fallback"]
    assert mixed["proposed_selected_ids"] == reference["selected_ids"]
    assert mixed["missed_observed_failures"] == []
    reference["selected_ids"] = [other]
    missing = gate.shadow_selection([("M", component)], reference, [])
    assert missing["broad_fallback"]
    assert missing["unresolved_test_files"] == sorted(files)
    assert missing["proposed_selected_ids"] == [other]
    assert missing["observed_phase_seconds"] is None
    assert not missing["full_comparison_complete"]


def test_shadow_prose_release_unknown_and_incomplete_evidence(
    evidence: dict[str, Any],
) -> None:
    """Prose requires existing verification; release and ambiguity stay complete."""
    reference = evidence["q"]["reference"]
    changes = [("M", "docs/testing.md")]
    for options in ({}, {"release": True, "verified_prose": True}):
        result = gate.shadow_selection(changes, reference, [], **options)
        assert result["proposed_selected_ids"] == reference["selected_ids"]
    assert gate.shadow_selection([], reference, [])["broad_fallback"]
    data = execution(reference["selected_ids"])
    data["reports"].pop()
    result = gate.shadow_selection(changes, reference, [data], verified_prose=True)
    assert result["categories"] == ["documentation"]
    assert result["proposed_selected_ids"] == []
    assert result["observation_errors"]
    assert not result["full_comparison_complete"]
    with pytest.raises(ValueError, match="outside FULL"):
        gate.shadow_selection(changes, reference, [execution(["unknown.py::test_new"])])
    duplicate = copy.deepcopy(reference)
    duplicate["selected_ids"].append(duplicate["selected_ids"][0])
    with pytest.raises(ValueError, match="reference identities"):
        gate.shadow_selection(changes, duplicate, [])
    data["reports"][0]["duration"] = float("nan")
    with pytest.raises(ValueError, match="outcome or duration"):
        gate.shadow_selection(changes, reference, [data])


def test_early_workflow_checks_without_coverage() -> None:
    """Run the actual lightweight step without the installed coverage dependency."""
    workflow = yaml.load(
        (ROOT / ".github/workflows/ci.yaml").read_text(), Loader=yaml.BaseLoader
    )
    step = next(
        s
        for s in workflow["jobs"]["quality"]["steps"]
        if s.get("name") == "Check orchestration contracts before runtime setup"
    )
    command = shlex.split(step["run"])
    assert command[:3] == ["python", "-m", "pytest"]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['coverage'] = None; "
                "sys.modules['pytest_cov'] = None; "
                "import pytest; raise SystemExit(pytest.main(sys.argv[1:]))"
            ),
            *command[3:],
        ],
        cwd=ROOT,
        env={**os.environ, **step["env"]},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("failure", ["none", "update", "install"])
def test_system_installation_preserves_failure_and_partial_log(
    tmp_path: Path, failure: str
) -> None:
    """The real hosted script stops on setup failure and retains its exact output."""
    sudo = tmp_path / "sudo"
    sudo.write_text(
        "#!/usr/bin/env bash\n"
        'echo "$*" >> "$APT_CALLS"\n'
        'echo "fake apt: $*"\n'
        'if [[ "$APT_FAILURE" != none && " $* " == *" $APT_FAILURE "* ]]; '
        "then exit 42; fi\n"
    )
    sudo.chmod(0o755)
    calls = tmp_path / "apt-calls"
    result = subprocess.run(
        ["bash", str(ROOT / ".github/scripts/install_system_dependencies.sh")],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "APT_CALLS": str(calls),
            "APT_FAILURE": failure,
        },
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    commands = calls.read_text().splitlines()
    assert len(commands) == (1 if failure == "update" else 2)
    assert result.returncode == (0 if failure == "none" else 42)
    assert ("::error title=System dependency installation failed" in result.stdout) == (
        failure != "none"
    )
    assert (tmp_path / ".ci-reports/system-dependencies.log").read_text() == "".join(
        f"fake apt: {command}\n" for command in commands
    )
    assert "APT::Update::Error-Mode=any update" in commands[0]
    for command in commands:
        assert "Acquire::http::Timeout=30" in command
        assert "Acquire::https::Timeout=30" in command
        assert "Acquire::Retries=0" in command
        assert "DPkg::Lock::Timeout=60" in command
    if len(commands) == 2:
        assert commands[1].startswith("env DEBIAN_FRONTEND=noninteractive apt-get ")
        assert "--fix-missing" not in commands[1]


def test_workflow_preserves_resource_selection_identity_and_aggregate_contracts() -> (
    None
):
    """Explicit profiles preserve resource, installed identity and aggregate checks."""
    workflow = yaml.load(
        (ROOT / ".github/workflows/ci.yaml").read_text(), Loader=yaml.BaseLoader
    )
    jobs = workflow["jobs"]
    assert "needs" not in jobs["quality"]
    assert set(jobs["pytest"]["needs"]) == {"scope", "quality"}
    assert all(
        "needs.scope" not in step.get("if", "") for step in jobs["quality"]["steps"]
    )
    job = jobs["pytest"]
    assert [x["lane"] for x in job["strategy"]["matrix"]["include"]] == list(gate.LANES)
    assert job["strategy"]["fail-fast"] == "false" and job["timeout-minutes"] == "120"
    steps = job["steps"]
    for name in ("pytest", "static"):
        system = next(
            s
            for s in jobs[name]["steps"]
            if s.get("name") == "Install system deps (Qt + OpenGL bits)"
        )
        assert system["timeout-minutes"] == "5"
        assert system["run"] == "bash .github/scripts/install_system_dependencies.sh"
        assert "continue-on-error" not in system
        if name == "pytest":
            assert system["if"] == "matrix.lane != 'dashboard'"
        else:
            assert "if" not in system
    full = next(s for s in steps if s.get("name") == "Test installed package")
    assert full["timeout-minutes"] == "60"
    assert (
        f"--ci-shard-count={SHARD_COUNT}" in full["run"]
        and "--no-loadscope-reorder" in full["run"]
    )
    command = shlex.split(
        full["run"]
        .replace('"$CI_LANE_WORKERS"', "4")
        .replace("${{ runner.temp }}", "/tmp")
        .replace("${{ matrix.shard }}", "0")
    )
    assert command[:2] == [".tox/py314/bin/python", "scripts/ci_runner_resources.py"]
    command = command[command.index("--") + 1 :]
    assert command[:2] == [".tox/py314/bin/python", "scripts/ci_test_metrics.py"]
    assert command[command.index("-n") + 1] == "4"
    assert "--ci-torch-threads=1" in command
    assert command[command.index("-m") + 1] == "not integration and not external_data"
    setup = next(
        s for s in steps if s.get("name") == "Build installed test environment"
    )
    assert "bash .github/scripts/install_test_environment.sh" in setup["run"]
    shared = next(
        s
        for s in jobs["quality"]["steps"]
        if s.get("name") == "Share immutable candidate distributions"
    )["with"]
    # upload-artifact excludes hidden directories unless explicitly enabled.
    assert shared["include-hidden-files"] == "true"
    assert shared["path"].splitlines() == [".ci-dist/*.whl", ".ci-dist/*.tar.gz"]
    assert shared["if-no-files-found"] == "error"
    download = next(
        s for s in steps if s.get("name") == "Reuse candidate distributions"
    )["with"]
    assert jobs["quality"]["outputs"]["distribution_name"] == shared["name"]
    assert download["name"] == "${{ needs.quality.outputs.distribution_name }}"
    assert job["env"]["CI_DISTRIBUTION_ARTIFACT"] == download["name"]
    assert download["path"] == ".ci-dist"
    assert (
        sum("python -m build" in s.get("run", "") for s in jobs["quality"]["steps"])
        == 1
    )
    assert "PIP_LOG" not in job["env"]
    install = next(
        s for s in steps if s.get("name") == "Build installed test environment"
    )
    assert 'if [ "$CI_TEST_LANE" = full-0 ]; then' in install["run"]
    assert (
        'export PIP_LOG="$GITHUB_WORKSPACE/.ci-reports/pip-install.log"'
        in install["run"]
    )
    assert not any("python -m build" in s.get("run", "") for s in steps)
    assert not any("make test-pr" in step.get("run", "") for step in steps)
    fast_step = next(
        s
        for s in steps
        if s.get("name") == "Independent FAST installed-package feedback"
    )
    assert ".tox/py314/bin/python -m scripts.ci_validation fast" in fast_step["run"]
    dashboard = next(
        step
        for step in steps
        if step.get("name") == "Dashboard installed-package regression"
    )
    assert dashboard["if"] == "matrix.lane == 'dashboard'"
    assert dashboard["env"]["MPLBACKEND"] == "Agg"
    assert "--no-cov -n 0" in dashboard["run"]
    assert "import streamlit" in dashboard["run"]
    verify = [s for s in steps if "verify-candidate" in s.get("run", "")]
    assert len(verify) == 2 and verify[-1]["if"] == "always()"
    assert "pip check" in verify[-1]["run"]
    assert jobs["test"]["if"] == "${{ always() }}"
    assert "inputs.pedantic" in jobs["test"]["name"]
    assert "'pedantic' || 'test'" in jobs["test"]["name"]
    assert set(jobs["test"]["needs"]) == {
        "scope",
        "quality",
        "pytest",
        "static",
        "full-evidence",
    }
    assert "schedule" in workflow["on"]
    assert (
        workflow["on"]["workflow_dispatch"]["inputs"]["pedantic"]["default"] == "false"
    )
    capacity = workflow["env"]["CI_COVERED_WORKERS"]
    assert "inputs.pedantic && '2'" in capacity
    assert "inputs.covered_workers || '[1,3,3,3,3,3]'" in capacity
    assert (
        workflow["on"]["workflow_dispatch"]["inputs"]["covered_workers"]["default"]
        == "[1,3,3,3,3,3]"
    )
    profile = workflow["env"]["CHIPIRON_CI_PROFILE"]
    assert "workflow_dispatch" in profile and "inputs.pedantic" in profile
    assert "'pedantic' || 'normal'" in profile
    collect = next(
        step
        for step in steps
        if step.get("name") == "Collect unchanged unsharded FULL reference"
    )
    assert "--ci-profile=pedantic" in collect["run"]
    aggregate = jobs["full-evidence"]
    assert aggregate["if"] == "always() && needs.scope.outputs.mode == 'full'"
    retained = next(
        s for s in aggregate["steps"] if "artifact-ids" in s.get("with", {})
    )
    assert (
        retained["with"]["artifact-ids"] == "${{ steps.evidence.outputs.artifact_ids }}"
    )
    assert retained["with"]["github-token"] == "${{ github.token }}"
    assert all("uses" not in step for step in jobs["test"]["steps"])
    assert jobs["scope"]["outputs"]["report"] == "${{ steps.route.outputs.report }}"
    assert jobs["test"]["steps"][-1]["env"]["SCOPE_REPORT"] == (
        "${{ needs.scope.outputs.report }}"
    )
    route_upload = next(
        step
        for step in jobs["scope"]["steps"]
        if step.get("uses") == "actions/upload-artifact@v7"
    )
    assert route_upload["with"]["path"] == ".ci-reports/validation-route.json"
    assert route_upload["with"]["if-no-files-found"] == "error"
    shadow = next(
        step
        for step in aggregate["steps"]
        if step.get("name") == "Observe risk selection against existing broad evidence"
    )
    assert shadow["continue-on-error"] == "true"
    assert (
        "--reference .ci-inputs/ci-validation-full-0-*/full-reference-tests.json"
        in shadow["run"]
    )
    assert "--metrics .ci-inputs/ci-validation-full-*/full-tests.json" in shadow["run"]
    assert aggregate["steps"].index(shadow) < next(
        index
        for index, step in enumerate(aggregate["steps"])
        if "ci_validation assemble" in step.get("run", "")
    )
    assert workflow["permissions"] == {"contents": "read"}
    assert "pull_request_target" not in workflow["on"]
    assert jobs["scope"]["permissions"] == {
        "contents": "read",
        "actions": "read",
        "pull-requests": "read",
    }
    assert jobs["full-evidence"]["permissions"] == {
        "contents": "read",
        "actions": "read",
    }
    for name, definition in jobs.items():
        if name not in {"scope", "full-evidence"}:
            assert "permissions" not in definition
        assert set(definition.get("permissions", {}).values()) <= {"read"}


@pytest.mark.parametrize("mode", ["full", "docs", "reuse"])
@pytest.mark.parametrize(
    "fault", [None, "scope", "quality", "pytest", "static", "full-evidence"]
)
def test_aggregate_shell_gate_rejects_interrupted_or_partial_results(
    tmp_path: Path, mode: str, fault: str | None
) -> None:
    """Execute the actual final shell gate, including skipped-job semantics."""
    workflow = yaml.load(
        (ROOT / ".github/workflows/ci.yaml").read_text(), Loader=yaml.BaseLoader
    )
    command = workflow["jobs"]["test"]["steps"][0]["run"]
    statuses = {
        "scope": "success",
        "quality": "success",
        "pytest": "success",
        "static": "success",
        "full-evidence": "success",
    }
    if mode != "full":
        statuses.update(
            pytest="skipped", static="skipped", **{"full-evidence": "skipped"}
        )
    if fault is not None:
        statuses[fault] = "cancelled"
    names = {
        "scope": "SCOPE_RESULT",
        "quality": "QUALITY_RESULT",
        "pytest": "PYTEST_RESULT",
        "static": "STATIC_RESULT",
        "full-evidence": "EVIDENCE_RESULT",
    }
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", command],
        env={
            **os.environ,
            "VALIDATION_MODE": mode,
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            **{names[k]: v for k, v in statuses.items()},
        },
        check=False,
    )
    assert (result.returncode == 0) == (fault is None)
    if fault is None and mode != "full":
        assert "No runtime tests executed" in (tmp_path / "summary").read_text()


def test_real_coverage_combine_preserves_lines_branches_and_child_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use actual SQLite coverage files, not a fabricated coverage success flag."""
    coverage_gate = importlib.import_module("ci_speed_fixture.ci_coverage")
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "sample"
    source.mkdir()
    (source / "subject.py").write_text(
        "def choose(x):\n    if x:\n        return 1\n    return 0\n"
    )
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import sys, subprocess\nfrom sample.subject import choose\n"
        "assert choose(int(sys.argv[1]) % 2) in (0, 1)\n"
        "subprocess.run([sys.executable, '-c', 'from sample.subject import choose; choose(1)'], check=True)\n"
    )
    rc = tmp_path / ".coveragerc"
    rc.write_text(
        "[run]\nbranch = true\nparallel = true\npatch = subprocess\nsource = sample\n"
    )
    inputs = tmp_path / "inputs"

    def coverage(*args: str, data: Path) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "coverage", *args],
            env={**os.environ, "COVERAGE_FILE": str(data), "COVERAGE_RCFILE": str(rc)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    raw = []
    for index, lane in enumerate(gate.FULL_LANES):
        folder = inputs / lane
        folder.mkdir(parents=True)
        data = folder / ".coverage"
        coverage("run", str(driver), str(index), data=data)
        # One parent and one actual child-process report must be present.
        assert len(list(folder.glob(".coverage.*"))) == 2
        coverage("combine", data=data)
        coverage("json", "-o", str(folder / "full-coverage.json"), data=data)
        raw.append(str(data))
    data = tmp_path / ".coverage"
    combined = tmp_path / "combined.json"
    coverage("combine", "--keep", *raw, data=data)
    coverage("json", "-o", str(combined), data=data)
    parts = [inputs / lane for lane in gate.FULL_LANES]
    final = coverage_gate.verify_union(parts, data, combined, source, tmp_path / "src")
    assert any(f["executed_branches"] for f in final["files"].values())
    four_workers = coverage_gate.verify_union(
        parts, data, combined, source, tmp_path / "src", workers=4
    )
    four_workers["meta"]["timestamp"] = final["meta"]["timestamp"]
    assert four_workers == final
    parallel = coverage_gate.verify_union(
        parts, data, combined, source, tmp_path / "src", workers=2
    )
    parallel["meta"]["timestamp"] = final["meta"]["timestamp"]
    assert parallel == final
    fresh = coverage_gate.verify_union(
        parts, data, None, source, tmp_path / "src", workers=2
    )
    fresh["meta"]["timestamp"] = final["meta"]["timestamp"]
    assert fresh == final
    for workers in (0, 3):
        with pytest.raises(ValueError, match="workers must be 1, 2 or 4"):
            coverage_gate.verify_union(
                parts, data, combined, source, tmp_path / "src", workers=workers
            )
    fragment = parts[-1] / "full-coverage.json"
    saved = fragment.read_bytes()
    broken = gate.read_json(fragment)
    broken["files"].clear()
    gate.write_json(fragment, broken)
    with pytest.raises(
        ValueError, match=r"(?s)Coverage reconstruction failed.*raw/source"
    ):
        coverage_gate.verify_union(
            parts, data, combined, source, tmp_path / "src", workers=2
        )
    fragment.write_bytes(saved)
    for fault in ("lines", "branches", "membership", "exclusions", "branch_mode"):
        broken = copy.deepcopy(final)
        file = next(iter(broken["files"].values()))
        if fault in {"lines", "branches"}:
            file[f"executed_{fault}"].pop()
        elif fault == "membership":
            broken["files"].popitem()
        elif fault == "exclusions":
            file["excluded_lines"].append(999)
        else:
            broken["meta"]["branch_coverage"] = False
        gate.write_json(combined, broken)
        with pytest.raises(ValueError):
            coverage_gate.verify_union(parts, data, combined, source, tmp_path / "src")


@pytest.mark.parametrize("retry", [False, True])
def test_assemble_requires_sealed_complete_same_run_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: dict[str, Any],
    retry: bool,
) -> None:
    """Compose exact original lane directories, including a partial job retry."""
    monkeypatch.chdir(tmp_path)
    contract = tmp_path / ".github/ci-source-contracts.json"
    contract.parent.mkdir()
    contract.write_bytes((ROOT / ".github/ci-source-contracts.json").read_bytes())
    q = evidence["q"]
    if retry:
        q["run_attempt"] = "2"
        q["lanes"]["dashboard"]["candidate"]["run_attempt"] = "2"
    monkeypatch.setattr(gate, "source_identity", lambda: q["source"])
    monkeypatch.setenv("GITHUB_RUN_ID", q["run_id"])
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", q["run_attempt"])
    monkeypatch.setenv("GITHUB_EVENT_NAME", q["event"])
    inputs = tmp_path / "inputs"
    artifacts = []
    jobs = producer_fixture()
    if retry:
        jobs["pytest (dashboard)"]["origin_attempt"] = "2"
    monkeypatch.setattr(gate, "producer_jobs", lambda *_: jobs)
    for lane, record in q["lanes"].items():
        record["candidate"]["distributions"] = dict.fromkeys(
            ("chipiron.whl", "chipiron.tar.gz"), gate.digest(b"retained artifact")
        )
        name = f"ci-validation-{lane}-{q['source']['candidate']}-{q['run_id']}-{record['candidate']['run_attempt']}"
        folder = inputs / name
        folder.mkdir(parents=True)
        for filename in record["files"]:
            (folder / filename).write_text("retained artifact")
        for key in ("candidate", "identity-before", "identity-after", "dependencies"):
            gate.write_json(folder / f"{key}.json", record[key])
        metric_name = "full" if lane in gate.FULL_LANES else lane
        gate.write_json(folder / f"{metric_name}-tests.json", record["metrics"])
        if lane == "full-0":
            gate.write_json(folder / "full-reference-tests.json", q["reference"])
        gate.seal(folder)
        artifacts.append({
            "name": name,
            "id": len(artifacts) + 1,
            "expired": False,
            "digest": "sha256:" + "f" * 64,
        })
    monkeypatch.setattr(gate, "artifacts_for", lambda run: artifacts)
    monkeypatch.setattr(
        gate,
        "download_json",
        lambda artifact, member: gate.read_json(inputs / artifact["name"] / member),
    )
    gate.assemble(inputs)
    assembled = gate.read_json(Path(".ci-reports/qualification.json"))
    assert assembled["complete"] is False
    gate.check_qualification(assembled, q["source"])
    monkeypatch.setattr(
        gate, "download_json", lambda artifact, member: {"changed": "0" * 64}
    )
    with pytest.raises(ValueError, match="authenticated manifest"):
        gate.assemble(inputs)
    (inputs / artifacts[0]["name"] / "identity-before.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        gate.assemble(inputs)


def producer_fixture() -> dict[str, Any]:
    """Original execution attribution, distinct from GitHub's inherited job IDs."""
    return {
        name: {
            "name": name,
            "origin_attempt": "1",
            "id": index,
            "execution_sha256": "a" * 64,
            "conclusion": "success",
        }
        for index, name in enumerate(
            ["quality", *(f"pytest ({x})" for x in gate.LANES)], 1
        )
    }


def test_partial_retry_uses_execution_origin_despite_rewritten_job_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model PR194: eleven inherited executions acquire new IDs and attempt fields."""
    original = [
        {
            "id": index,
            "name": name,
            "run_id": 7,
            "run_attempt": 1,
            "status": "completed",
            "conclusion": "success",
            "started_at": "start1",
            "completed_at": "end1",
            "runner_id": index,
            "runner_name": f"runner{index}",
            "runner_group_id": 0,
            "steps": [{"name": "run", "conclusion": "success"}],
        }
        for index, name in enumerate(producer_fixture(), 1)
    ]
    latest = copy.deepcopy(original)
    for job in latest:
        job.update(id=job["id"] + 100, run_attempt=2, runner_group_id=None)
        if job["name"] == "pytest (dashboard)":
            job.update(started_at="start2", completed_at="end2")
    snapshots = {1: original, 2: latest}

    def api(path: str) -> Any:
        jobs = snapshots[int(path.split("/")[4])]
        return {"total_count": len(jobs), "jobs": jobs}

    monkeypatch.setattr(gate, "api", api)
    origins = gate.producer_jobs("7", "2")
    assert origins["quality"]["origin_attempt"] == "1"
    assert origins["pytest (full-0)"]["origin_attempt"] == "1"
    assert origins["pytest (dashboard)"]["origin_attempt"] == "2"
    assert origins["quality"]["id"] == original[0]["id"]
    dashboard = next(j for j in latest if j["name"] == "pytest (dashboard)")
    dashboard["conclusion"] = "failure"
    failed = gate.producer_jobs("7", "2")["pytest (dashboard)"]
    assert failed["origin_attempt"] == "2" and failed["conclusion"] == "failure"
    latest.append(copy.deepcopy(dashboard))
    with pytest.raises(ValueError, match="Ambiguous producer"):
        gate.producer_jobs("7", "2")
    latest.pop()
    for job in latest:
        job.update(started_at="start2", completed_at="end2", conclusion="success")
    assert all(
        j["origin_attempt"] == "2" for j in gate.producer_jobs("7", "2").values()
    )


@pytest.mark.parametrize("fault", [None, "missing", "expired", "duplicate", "digest"])
def test_retry_download_selects_exact_original_artifact_or_refuses(
    evidence: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    fault: str | None,
) -> None:
    """A historical success without its original sealed bytes is not reusable."""
    q = evidence["q"]
    jobs = producer_fixture()
    jobs["pytest (dashboard)"]["origin_attempt"] = "2"
    artifacts = [
        {
            "id": index,
            "name": f"ci-validation-{lane}-{q['source']['candidate']}-7-{jobs[f'pytest ({lane})']['origin_attempt']}",
            "digest": "sha256:" + "a" * 64,
            "expired": False,
        }
        for index, lane in enumerate(gate.LANES, 1)
    ]
    monkeypatch.setattr(gate, "producer_jobs", lambda *_: jobs)
    monkeypatch.setattr(gate, "artifacts_for", lambda _: artifacts)
    if fault == "missing":
        artifacts.pop()
    elif fault == "expired":
        artifacts[0]["expired"] = True
    elif fault == "duplicate":
        artifacts.append(copy.deepcopy(artifacts[0]))
    elif fault == "digest":
        artifacts[0]["digest"] = "unverified"
    if fault:
        with pytest.raises(ValueError, match="artifact"):
            gate.runtime_artifacts(q["source"], "7", "2")
    else:
        selected, _ = gate.runtime_artifacts(q["source"], "7", "2")
        assert len(selected) == len(gate.LANES)
        assert selected["full-0"]["name"].endswith("-1")
        assert selected["dashboard"]["name"].endswith("-2")


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "failed",
        "attempt",
        "build",
        "environment",
        "profile",
        "phase",
        "membership",
        "raw_coverage",
    ],
)
def test_mixed_attempts_keep_all_original_qualification_requirements(
    evidence: dict[str, Any],
    fault: str | None,
) -> None:
    """Only successful exact-input lanes can compose complete profile evidence."""
    q = evidence["q"]
    jobs = producer_fixture()
    q.update(schema=2, run_attempt="2", quality_job=jobs["quality"])
    for lane, record in q["lanes"].items():
        record["job"] = jobs[f"pytest ({lane})"]
    dashboard = q["lanes"]["dashboard"]
    dashboard["job"]["origin_attempt"] = "2"
    dashboard["candidate"]["run_attempt"] = "2"
    target = q["lanes"]["full-0"]
    if fault == "failed":
        target["job"]["conclusion"] = "failure"
    elif fault == "attempt":
        target["candidate"]["run_attempt"] = "2"
    elif fault == "build":
        target["candidate"]["distributions"]["chipiron.whl"] = "0" * 64
    elif fault == "environment":
        target["candidate"]["environment"]["python"] = "3.15"
    elif fault == "profile":
        target["candidate"]["profile"] = (
            "pedantic" if q["profile"] == "normal" else "normal"
        )
    elif fault == "phase":
        target["metrics"]["reports"].pop()
    elif fault == "membership":
        target["metrics"]["selected_ids"].pop()
    elif fault == "raw_coverage":
        target["files"].pop(".coverage")
    if fault:
        with pytest.raises(ValueError):
            gate.check_qualification(q, q["source"])
    else:
        gate.check_qualification(q, q["source"])
        assert target["candidate"]["run_attempt"] == "1"
        assert dashboard["candidate"]["run_attempt"] == "2"


def test_postmerge_reuse_reauthenticates_mixed_attempt_producers(
    evidence: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The post-merge path independently rechecks original execution attribution."""
    q = evidence["q"]
    jobs = producer_fixture()
    q.update(schema=2, run_attempt="2", quality_job=copy.deepcopy(jobs["quality"]))
    evidence["run"]["run_attempt"] = 2
    for lane, record in q["lanes"].items():
        record["job"] = copy.deepcopy(jobs[f"pytest ({lane})"])
    monkeypatch.setattr(gate, "producer_jobs", lambda *_: jobs)
    gate.check_reuse(**evidence)
    jobs["pytest (full-0)"]["execution_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="Producer provenance changed"):
        gate.check_reuse(**evidence)


def test_api_discovery_reuses_only_authenticated_successful_candidate(
    evidence: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise bounded discovery, artifact naming and all downstream checks together."""
    q = evidence["q"]
    artifact = {
        "id": 99,
        "name": f"ci-qualification-{q['source']['candidate']}-7-1",
        "digest": "sha256:" + "3" * 64,
    }
    artifacts = [*evidence["artifacts"], artifact]
    monkeypatch.setenv("GITHUB_REPOSITORY_ID", "19")

    def api(path: str) -> Any:
        if path.startswith("commits/"):
            return [
                {
                    "number": 17,
                    "merge_commit_sha": evidence["main"]["candidate"],
                    "merged_at": "present",
                }
            ]
        if path == "pulls/17":
            return evidence["pr"]
        if path == "actions/workflows/ci.yaml":
            return {"id": 23}
        if path.startswith("actions/workflows/23/runs"):
            return {"total_count": 1, "workflow_runs": [evidence["run"]]}
        if path.startswith("actions/runs/7/artifacts"):
            return {"total_count": len(artifacts), "artifacts": artifacts}
        if path.startswith("git/commits/"):
            return evidence["tested"]
        if path.startswith("actions/runs/7/attempts/1/jobs"):
            return {"total_count": len(evidence["jobs"]), "jobs": evidence["jobs"]}
        raise AssertionError(path)

    monkeypatch.setattr(gate, "api", api)
    monkeypatch.setattr(gate, "download_json", lambda value: q)
    evidence["run"]["updated_at"] = datetime.now(UTC).isoformat()
    evidence["run"]["pull_requests"] = []  # Real post-merge GitHub response.
    result = gate.try_reuse(evidence["main"])
    assert (
        result["mode"] == "reuse"
        and result["tested_candidate"] == q["source"]["candidate"]
    )
    evidence["jobs"].pop()
    with pytest.raises(ValueError, match="No qualifying PR evidence"):
        gate.try_reuse(evidence["main"])
    artifacts.pop()
    with pytest.raises(ValueError, match="No unique qualification"):
        gate.try_reuse(evidence["main"])


def test_download_checks_github_archive_digest_before_reading_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repository artifact name or JSON claim alone cannot authenticate bytes."""
    import io
    import zipfile
    from types import SimpleNamespace

    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("qualification.json", '{"complete": true}')
    payload = data.getvalue()
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("GH_TOKEN", "private-fixture")
    monkeypatch.setattr(
        gate.urllib.request,
        "build_opener",
        lambda handler: SimpleNamespace(
            open=lambda request, timeout: io.BytesIO(payload)
        ),
    )
    artifact = {
        "id": 7,
        "expired": False,
        "size_in_bytes": len(payload),
        "archive_download_url": "https://api.github.com/repos/owner/repo/actions/artifacts/7/zip",
        "digest": "sha256:" + gate.digest(payload),
    }
    assert gate.download_json(artifact) == {"complete": True}
    artifact["digest"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="digest mismatch"):
        gate.download_json(artifact)


@pytest.mark.parametrize("fault", ["forbidden", "missing_digest", "expired_artifact"])
def test_unavailable_authenticated_reuse_routes_to_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Denied read permissions or unavailable artifact evidence never skip FULL."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setattr(gate, "git", lambda *args: "a" * 40)
    monkeypatch.setattr(gate, "source_identity", dict)

    def unavailable(source: dict[str, Any]) -> dict[str, Any]:
        if fault == "forbidden":
            raise urllib.error.HTTPError(
                "https://api.github.com/fixture", 403, "Forbidden", None, None
            )
        if fault == "missing_digest":
            raise KeyError("digest")
        message = "Expired scientific artifact"
        raise ValueError(message)

    monkeypatch.setattr(gate, "try_reuse", unavailable)
    gate.route()
    receipt = gate.read_json(tmp_path / ".ci-reports/validation-route.json")
    assert receipt["mode"] == "full"
    assert receipt["tests_executed_by_scope_job"] is False
    outputs = dict(
        line.split("=", 1) for line in (tmp_path / "output").read_text().splitlines()
    )
    assert outputs["mode"] == "full"
    assert json.loads(outputs["report"]) == receipt


@pytest.mark.parametrize("mode", ["full", "docs", "reuse"])
def test_final_report_preserves_the_original_route_without_downloading_an_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """The report is literal data; the uploaded receipt and acceptance stay intact."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setattr(gate, "git", lambda *args: "a" * 40)
    monkeypatch.setattr(gate, "source_identity", dict)
    monkeypatch.setattr(
        gate,
        "try_reuse",
        lambda source: {
            "mode": mode,
            "tested_candidate": "b" * 40,
            "reason": "Literal $(touch injected)\nmode=unknown",
        },
    )
    gate.route()
    outputs = dict(
        line.split("=", 1) for line in (tmp_path / "output").read_text().splitlines()
    )
    receipt = gate.read_json(tmp_path / ".ci-reports/validation-route.json")
    assert outputs["mode"] == mode
    assert json.loads(outputs["report"]) == receipt
    workflow = yaml.load(
        (ROOT / ".github/workflows/ci.yaml").read_text(), Loader=yaml.BaseLoader
    )
    step = workflow["jobs"]["test"]["steps"][-1]
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "SCOPE_REPORT": outputs["report"],
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr
    assert gate.read_json(tmp_path / "summary") == receipt
    assert not (tmp_path / "injected").exists()
    missing = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            "SCOPE_REPORT": "",
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        },
        capture_output=True,
        check=False,
        timeout=5,
    )
    assert missing.returncode != 0
    assert gate.read_json(tmp_path / "summary") == receipt


def test_parser_contract_restores_shared_capture_before_metrics_warning(
    tmp_path: Path,
) -> None:
    """Run the real producer/consumer order that failed in the hosted FULL-3 worker."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--no-cov",
            "-n",
            "0",
            "-q",
            "-o",
            f"cache_dir={tmp_path / 'cache'}",
            f"--basetemp={tmp_path / 'pytest'}",
            "tests/learning/test_parsley_consumer_compatibility.py::test_chess_launcher_extra_args_resolve_presets",
            "tests/environments/test_morpion_bootstrap_performance.py::test_metrics_io_failure_does_not_fail_science",
        ],
        cwd=ROOT,
        env={**os.environ, "CHIPIRON_OUTPUT_DIR": str(tmp_path / "output")},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout


def test_coverage_membership_requires_raw_evidence_and_complete_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproduce the seven asymmetric installed/checkout paths with real raw DBs."""
    from coverage import Coverage, CoverageData

    coverage_gate = importlib.import_module("ci_speed_fixture.ci_coverage")
    monkeypatch.chdir(tmp_path)
    installed = tmp_path / "site/chipiron"
    checkout = tmp_path / "src/chipiron"
    installed.mkdir(parents=True)
    checkout.mkdir(parents=True)
    # Same seven path shapes and shard membership as retained run 44040060171.
    exclusive_installed = [
        "environments/chess/players/args/__init__.py",
        "environments/chess/players/args/chess_player_args.py",
        "environments/chess/players/wiring/__init__.py",
        "environments/chess/players/wiring/chess_wiring.py",
    ]
    exclusive_checkout = [
        "debug/tree_search_debug_selector.py",
        "environments/integer_reduction/players/evaluators/integer_reduction_state_evaluator.py",
        "environments/integer_reduction/players/evaluators/wiring.py",
    ]
    code = "def choose(value):\n    if value:\n        return 1\n    return 0\nignored = 0  # pragma: no cover\n"
    for name in [
        "common.py",
        "never_imported.py",
        *exclusive_installed,
        *exclusive_checkout,
    ]:
        for folder in (installed, checkout):
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("" if name.endswith("__init__.py") else code)
    (tmp_path / ".coveragerc").write_text("[run]\nbranch=true\n")
    parts = [tmp_path / f"full-{i}" for i in range(4)]
    raw = []
    for index, folder in enumerate(parts):
        folder.mkdir()
        cov = Coverage(data_file=str(folder / ".coverage"))
        cov.start()
        selected = [installed / "common.py"]
        if index == 0:
            selected += [installed / name for name in exclusive_installed]
            selected += [checkout / name for name in exclusive_checkout[1:]]
        elif index == 1:
            selected += [checkout / exclusive_checkout[0]]
        for path in selected:
            namespace: dict[str, Any] = {}
            exec(compile(path.read_bytes(), str(path), "exec"), namespace)
            if "choose" in namespace:
                namespace["choose"](1)
        cov.stop()
        # Limit the fixture to its actual sources, excluding this test's frame.
        data = CoverageData(basename=str(folder / ".coverage"))
        data.add_arcs({str(p): cov.get_data().arcs(str(p)) or [] for p in selected})
        data.write()
        cov = Coverage(data_file=str(folder / ".coverage"))
        cov.load()
        cov.json_report(
            morfs=[str(p) for p in selected], outfile=str(folder / "full-coverage.json")
        )
        gate.seal(folder)
        raw.append(str(folder / ".coverage"))
    cov = Coverage(data_file=str(tmp_path / ".coverage"))
    cov.combine(data_paths=raw, keep=True)
    cov.save()
    combined = tmp_path / "combined.json"
    cov.json_report(outfile=str(combined))

    def verify(*, workers: int = 1, fresh: bool = False) -> dict[str, Any]:
        return dict(
            coverage_gate.verify_union(
                parts,
                tmp_path / ".coverage",
                None if fresh else combined,
                installed,
                checkout,
                workers=workers,
            )
        )

    final = verify()
    parallel = verify(workers=2)
    parallel["meta"]["timestamp"] = final["meta"]["timestamp"]
    assert parallel == final
    fresh = verify(fresh=True)
    fresh["meta"]["timestamp"] = final["meta"]["timestamp"]
    assert fresh == final
    sets = [set(gate.read_json(p / "full-coverage.json")["files"]) for p in parts]
    assert len(set.union(*sets) - set.intersection(*sets)) == 7
    never = final["files"]["site/chipiron/never_imported.py"]
    assert never["missing_lines"] and not never["executed_lines"]
    assert never["excluded_lines"]
    assert len(final["files"]) == len(list(installed.rglob("*.py"))) + 3
    # A reported execution cannot disappear merely because other shards have it.
    fragment = parts[0] / "full-coverage.json"
    saved = fragment.read_bytes()
    broken = gate.read_json(fragment)
    broken["files"].pop(
        next(name for name in broken["files"] if "chess_player_args" in name)
    )
    gate.write_json(fragment, broken)
    with pytest.raises(ValueError, match="raw/source"):
        verify()
    fragment.write_bytes(saved)
    # Extra/missing source, changed executable statements and altered exclusions.
    for mutation in ("extra", "missing", "lines", "exclusion", "total"):
        broken = gate.read_json(fragment)
        name = next(name for name in broken["files"] if "chess_wiring.py" in name)
        if mutation == "extra":
            broken["files"]["foreign.py"] = broken["files"][name]
        elif mutation == "missing":
            broken["files"].pop(name)
        elif mutation == "lines":
            broken["files"][name]["executed_lines"].append(999)
        elif mutation == "exclusion":
            broken["files"][name]["excluded_lines"] = []
        else:
            broken["totals"]["covered_lines"] += 1
        gate.write_json(fragment, broken)
        with pytest.raises(ValueError):
            verify()
        with pytest.raises(ValueError):
            verify(fresh=True)
        fragment.write_bytes(saved)
    # Raw mutation cannot be hidden behind unchanged percentages/reports.
    raw_path = parts[0] / ".coverage"
    saved_raw = raw_path.read_bytes()
    data = CoverageData(basename=str(raw_path))
    data.read()
    data.add_arcs({str(installed / "common.py"): [(2, 999)]})
    data.write()
    with pytest.raises(ValueError):
        verify()
    with pytest.raises(ValueError):
        verify(fresh=True)
    raw_path.write_bytes(saved_raw)
    # A self-consistent rewrite of raw data and JSON is still unauthenticated:
    # the aggregate must compare the seal with the GitHub-authenticated manifest.
    data = CoverageData(basename=str(raw_path))
    data.read()
    data.add_arcs({str(installed / "common.py"): [(2, 1)]})
    data.write()
    changed = Coverage(data_file=str(raw_path))
    changed.load()
    changed.json_report(outfile=str(fragment))
    with pytest.raises(ValueError, match="hash mismatch"):
        gate.check_seal(parts[0])
    raw_path.write_bytes(saved_raw)
    fragment.write_bytes(saved)
    gate.check_seal(parts[0])
    raw_path.unlink()
    with pytest.raises(ValueError, match="Missing raw"):
        verify()
    raw_path.write_bytes(saved_raw)
    alias = checkout / exclusive_checkout[0]
    alias.write_text(code + "changed = True\n")
    with pytest.raises(ValueError, match="bytes changed"):
        verify()
    monkeypatch.setattr(
        coverage_gate,
        "reconstruct_part",
        lambda _folder: pytest.fail("Dispatched before validating all sources"),
    )
    with pytest.raises(ValueError, match="bytes changed"):
        verify(workers=2)


@pytest.mark.parametrize("fault", ["source", "execution", "artifact"])
def test_coverage_gate_rechecks_qualification_before_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evidence: dict[str, Any],
    fault: str,
) -> None:
    """Coverage cannot turn a failed execution or changed receipt into qualification."""
    monkeypatch.chdir(tmp_path)
    q = copy.deepcopy(evidence["q"])
    q["complete"] = False
    q["full_qualification"] = False
    contract = tmp_path / ".github/ci-source-contracts.json"
    contract.parent.mkdir()
    contract.write_bytes((ROOT / ".github/ci-source-contracts.json").read_bytes())
    current = copy.deepcopy(q["source"])
    if fault == "source":
        current["tree"] = "f" * 40
    elif fault == "execution":
        q["lanes"]["full-3"]["metrics"]["exit_code"] = 1
    monkeypatch.setattr(gate, "source_identity", lambda: current)
    monkeypatch.setattr(gate, "check_seal", lambda _root: {"altered": "0" * 64})
    gate.write_json(Path(".ci-reports/qualification.json"), q)
    with pytest.raises(ValueError):
        gate.check_coverage(tmp_path / "inputs", tmp_path / "combined.json")
    assert gate.read_json(Path(".ci-reports/qualification.json"))["complete"] is False


@pytest.mark.parametrize("profile", ["normal", "pedantic"])
def test_qualification_checks_profile_without_claiming_normal_is_full(
    evidence: dict[str, Any], profile: str
) -> None:
    """Identical complete receipts retain their explicit validation scope."""
    q = evidence["q"]
    q["profile"] = profile
    q["full_qualification"] = profile == "pedantic"
    for lane in q["lanes"].values():
        lane["candidate"]["profile"] = profile
        lane["metrics"]["profile"] = profile
        for worker in lane["metrics"]["worker_collections"].values():
            worker["profile"] = profile
    gate.check_qualification(q, q["source"])
    q["full_qualification"] = not q["full_qualification"]
    with pytest.raises(ValueError, match="cannot claim FULL"):
        gate.check_qualification(q, q["source"])


def test_profile_costs_cannot_relabel_shard_evidence(
    evidence: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Different profile costs require their own placement, even with identical IDs."""
    planner = sys.modules[gate.TestMetrics.__module__]
    files = sorted({node.split("::", 1)[0] for node in full_ids()})
    monkeypatch.setattr(
        planner,
        "duration_plan",
        lambda profile="pedantic": {
            "split_nodeids": [],
            "seconds_by_unit": {
                name: index + 1 if profile == "normal" else 2
                for index, name in enumerate(files)
            },
        },
    )
    q = evidence["q"]
    for profile in ("pedantic", "normal"):
        q["profile"] = profile
        q["full_qualification"] = profile == "pedantic"
        for lane in q["lanes"].values():
            lane["candidate"]["profile"] = profile
            lane["metrics"]["profile"] = profile
            for worker in lane["metrics"]["worker_collections"].values():
                worker["profile"] = profile
        if profile == "pedantic":
            gate.check_qualification(q, q["source"])
        else:
            with pytest.raises(ValueError, match="Wrong shard assignment"):
                gate.check_qualification(q, q["source"])


@pytest.mark.parametrize(
    "fault", ["mixed_profile", "unclassified_reference", "slow_in_normal"]
)
def test_profile_gate_refuses_missing_or_contradictory_selection(
    evidence: dict[str, Any], monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Neither a profile mismatch nor an incorrectly filtered case can pass."""
    q = evidence["q"]
    q["profile"] = "normal"
    q["full_qualification"] = False
    for lane in q["lanes"].values():
        lane["candidate"]["profile"] = "normal"
        lane["metrics"]["profile"] = "normal"
        for worker in lane["metrics"]["worker_collections"].values():
            worker["profile"] = "normal"
    if fault == "mixed_profile":
        q["lanes"]["integration"]["candidate"]["profile"] = "pedantic"
        message = "Mixed validation profiles"
    elif fault == "unclassified_reference":
        slow = q["reference"]["selected_ids"][0]
        monkeypatch.setattr(
            gate, "pedantic_plan", lambda: {"seconds_by_nodeid": {slow: 61}}
        )
        message = "differ from the reviewed manifest"
    else:
        metrics = q["lanes"]["integration"]["metrics"]
        metrics["pedantic_ids"] = metrics["selected_ids"].copy()
        message = "Pedantic case executed"
    with pytest.raises(ValueError, match=message):
        gate.check_qualification(q, q["source"])


@pytest.mark.parametrize("fault", [None, "missing", "extra", "duplicate", "stale"])
def test_complete_reference_requires_exact_reviewed_manifest(
    evidence: dict[str, Any], monkeypatch: pytest.MonkeyPatch, fault: str | None
) -> None:
    """Local and hosted qualification cannot omit or invent reviewed identities."""
    reference = evidence["q"]["reference"]
    slow, ordinary = reference["selected_ids"][:2]
    monkeypatch.setattr(
        gate, "pedantic_plan", lambda: {"seconds_by_nodeid": {slow: 61}}
    )
    reference["pedantic_ids"] = [slow]
    if fault == "missing":
        reference["pedantic_ids"] = []
    elif fault == "extra":
        reference["pedantic_ids"].append(ordinary)
    elif fault == "duplicate":
        reference["pedantic_ids"].append(slow)
    elif fault == "stale":
        reference["selected_ids"].remove(slow)
    if fault is None:
        assert gate.pedantic_reference_ids(reference) == {slow}
    else:
        with pytest.raises(ValueError, match="manifest"):
            gate.pedantic_reference_ids(reference)


@pytest.mark.parametrize(
    "event", ["pull_request", "push", "schedule", "workflow_dispatch"]
)
@pytest.mark.parametrize("profile", ["normal", "pedantic"])
def test_only_ordinary_pr_uses_reviewed_uncovered_witnesses(
    event: str, profile: str
) -> None:
    """Nightly, manual/release and local FAST retain their full marker selection."""
    command = gate.fast_command(event, profile)
    selected = [arg for arg in command if arg.startswith("tests/")]
    assert selected == (
        gate.fast_pr_ids() if event == "pull_request" and profile == "normal" else []
    )
    assert "--no-cov" in command
    assert (
        command[command.index("-m") + 1]
        == "fast and not integration and not external_data"
    )
    assert "ci_validation fast" not in (ROOT / "Makefile").read_text()
    assert len(gate.fast_pr_ids()) == 37


@pytest.mark.parametrize("event", ["pull_request", "schedule", "workflow_dispatch"])
@pytest.mark.parametrize("fault", ["missing", "extra", "duplicate", "reference", "xml"])
def test_uncovered_membership_is_checked_against_independent_reference(
    evidence: dict[str, Any], event: str, fault: str
) -> None:
    """Neither PR omission nor a truncated nightly suite can qualify."""
    q = evidence["q"]
    q["event"] = event
    for record in q["lanes"].values():
        record["candidate"]["event"] = event
    gate.check_qualification(q, q["source"])
    fast = q["lanes"]["fast"]
    if fault == "reference":
        q["reference"]["fast_ids"] = []
    elif fault == "xml":
        fast["files"].pop("fast.xml")
    else:
        ids = list(fast["metrics"]["selected_ids"])
        if fault == "missing":
            ids.clear()
        elif fault == "extra":
            ids.append(q["reference"]["selected_ids"][1])
        else:
            ids.append(ids[0])
        fast["metrics"] = execution(ids)
    with pytest.raises(ValueError):
        gate.check_qualification(q, q["source"])


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_full_uncovered_events_cannot_reuse_pr_subset(
    evidence: dict[str, Any], event: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same covered receipt needs every FAST case outside ordinary PRs."""
    q = evidence["q"]
    monkeypatch.setenv("CHIPIRON_CI_PROFILE", "normal")
    q["reference"]["fast_ids"] = q["reference"]["selected_ids"][:2]
    q["profile"] = "normal"
    q["full_qualification"] = False
    for record in q["lanes"].values():
        record["candidate"]["profile"] = "normal"
        record["metrics"]["profile"] = "normal"
        for worker in record["metrics"]["worker_collections"].values():
            worker["profile"] = "normal"
    gate.check_qualification(q, q["source"])
    q["event"] = event
    for record in q["lanes"].values():
        record["candidate"]["event"] = event
    with pytest.raises(ValueError, match="Wrong uncovered FAST membership"):
        gate.check_qualification(q, q["source"])
    q["lanes"]["fast"]["metrics"] = execution(q["reference"]["fast_ids"])
    q["lanes"]["fast"]["metrics"]["profile"] = "normal"
    gate.check_qualification(q, q["source"])
