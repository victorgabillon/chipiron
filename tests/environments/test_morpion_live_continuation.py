"""Real four-role scientific continuation with explicitly controlled close telemetry.

The fixture executes actual search, learning, activation, EMA and recovery. Its
small coordinator supplies unit-test native telemetry after reaping real workers;
this is not represented as an installed supervisor acceptance.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from coverage.config import CoverageConfig

import chipiron
from chipiron.environments.morpion.bootstrap import (
    live_continuation_origin,
    live_state,
    managed_sessions,
)
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
    object_digest,
)
from chipiron.environments.morpion.bootstrap.live_continuation import continue_live
from chipiron.environments.morpion.bootstrap.live_continuation_origin import read_origin
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.worker_result_io import scientific_identity
from tests.environments.test_morpion_committed_evaluator_restore import fingerprint
from tests.environments.test_morpion_live_runtime import (
    _run,
    native_cut,
    native_interactions,
    native_runtime,
)
from tests.environments.test_morpion_unique_node_budget import payload


def _science(runtime: tuple[Any, ...]) -> dict[str, Any]:
    """Compare graph/RNG/selector payloads and actual candidate tensor values."""
    _, paths, growth, _, owner, _ = runtime
    current = live_state.scientific_state(
        live_state.read_owned(paths, growth.incarnation)
    )
    models = {}
    for name, relative in (current.latest_model_bundle_paths or {}).items():
        weights = torch.load(paths.work_dir / relative / "param.pt", weights_only=True)
        models[name] = object_digest({
            key: value.tolist() for key, value in weights.items()
        })
    return {
        "graph": fingerprint(owner.runner),
        "native": payload(owner.runner),
        "weights": models,
    }


def _close(paths: MorpionBootstrapPaths, *, failed: bool) -> None:
    """Use actual measured clocks and the fixture's real monitor identity."""
    state = load_bootstrap_run_state(paths.run_state_path)
    data = state.metadata[managed_sessions.KEY]
    launch = managed_sessions._read(paths, data["active"], managed_sessions._reader())
    now = time.monotonic()
    spent = data["consumed_seconds"] + now - launch["started_monotonic_s"]
    reason = "persistent_worker_failed" if failed else "operator_pause"
    link = {
        "enrollment_id": data["enrollment_id"],
        "launch": data["active"],
        "authorized_seconds": data["authorized_seconds"],
    }
    decision = {
        "reason": reason,
        "monotonic_s": now,
        "budget_elapsed_seconds": spent,
        "worker_failures": [[123, "injected fixture death"]] if failed else [],
        "control_failure": None,
        "managed_session": link,
    }
    if not failed:
        managed_sessions.request_pause(paths)
        decision["pause_request"] = managed_sessions.pending_pause(paths, link)
    identifier = launch["native_session"]
    usage = {
        "session": identifier,
        "elapsed_seconds": spent,
        "reason": reason,
        "managed_session": link,
    }
    receipt = {
        "reason": reason,
        "decision": decision,
        "budget_elapsed_seconds": spent,
        "shutdown_confirmed": True,
        "admission_closed": True,
        "forced_group_cleanup": False,
        "shutdown_grace_expired": False,
        "supervisor_exit_code": 1 if failed else 0,
        "managed_owned_groups": [],
        "managed_session": link,
    }
    monitor = paths.work_dir / "resource_monitor"
    (monitor / "owner.lock").touch(exist_ok=True)
    for name, value in [
        (f"decision_{identifier}.json", decision),
        (f"session_{identifier}.json", receipt),
        ("usage.json", usage),
    ]:
        atomic_json(monitor / name, value)
    if not failed:
        managed_sessions.finalize_managed_session_owned(
            paths, load_bootstrap_config(paths.bootstrap_config_path), identifier
        )


def _parent(root: Path) -> None:
    with pytest.MonkeyPatch.context() as patch:
        terminated: set[str] = set()
        with native_runtime(root, patch, terminated_roles=terminated) as runtime:
            _, paths, growth, children, _owner, advance = runtime
            native_interactions(runtime)
            native_cut(runtime)
            atomic_json(root.parent / "oracle.json", _science(runtime))
            assert advance()
            assert _run(children["dataset_worker"])
            assert _run(children["training_worker"])
            atomic_json(root.parent / "continued-oracle.json", _science(runtime))
            child = children["dataset_worker"]
            terminated.add("dataset_worker")
            child.kill()
            child.wait(timeout=5)
            with pytest.raises((OSError, ValueError)):
                growth.boundary()
        _close(paths, failed=True)


def _resume(root: Path, *, first: bool) -> None:
    with pytest.MonkeyPatch.context() as patch:
        with native_runtime(root, patch, resume=True, managed_resume=True) as runtime:
            _, paths, _, children, _owner, advance = runtime
            if first:
                oracle = json.loads((root.parent / "oracle.json").read_text())
                assert _science(runtime) == oracle
            assert advance()
            assert _run(children["dataset_worker"])
            assert _run(children["training_worker"])
            if first:
                assert _science(runtime) == json.loads(
                    (root.parent / "continued-oracle.json").read_text()
                )
            native_cut(runtime, reason="pause")
        _close(paths, failed=False)


def _child(root: Path, action: str, *, source: str | None = None) -> None:
    environment = dict(os.environ)
    if source is not None and "COVERAGE_PROCESS_CONFIG" in environment:
        # The deliberately different predecessor is reference code, not the
        # installed candidate. Retain its branch/subprocess data separately;
        # candidate recovery and subsequent workers keep ordinary CI coverage.
        coverage = CoverageConfig.deserialize(environment["COVERAGE_PROCESS_CONFIG"])
        reference = root.parent / "predecessor-coverage"
        reference.mkdir(exist_ok=True)
        coverage.data_file = str(reference / ".coverage")
        environment["COVERAGE_PROCESS_CONFIG"] = coverage.serialize()
    source = source or str(Path(chipiron.__file__).resolve().parents[1])
    command = "from pathlib import Path; import sys; from tests.environments.test_morpion_live_continuation import _parent,_resume; p=Path(sys.argv[1]); _parent(p) if sys.argv[2]=='parent' else _resume(p,first=sys.argv[2]=='resume')"
    completed = subprocess.run(
        [sys.executable, "-B", "-c", command, str(root), action],
        env={
            **environment,
            "PYTHONPATH": os.pathsep.join([
                source,
                str(Path(__file__).resolve().parents[2]),
            ]),
        },
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert completed.returncode == 0, (completed.stdout + completed.stderr)[-10000:]


def test_failed_live_cut_continues_without_renewal_or_scientific_reset(
    tmp_path: Path,
) -> None:
    """Keep the cut's complete science, charge spent credit and resume twice."""
    parent = tmp_path / "parent"
    old_code = tmp_path / "old-code"
    shutil.copytree(
        Path(chipiron.__file__).parent,
        old_code / "chipiron",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    with (old_code / "chipiron/__init__.py").open("a") as stream:
        stream.write("\n# Controlled predecessor: distinct code, identical science.\n")
    _child(parent, "parent", source=str(old_code))
    paths = MorpionBootstrapPaths.from_work_dir(parent)
    original = paths.run_state_path.read_bytes()
    saved = load_bootstrap_run_state(paths.run_state_path)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    assert (
        managed_sessions.inspect(paths, config, saved)["status"] == "blocked/uncertain"
    )
    usage_path = parent / "resource_monitor/usage.json"
    usage_bytes = usage_path.read_bytes()
    usage = json.loads(usage_bytes)
    atomic_json(usage_path, {**usage, "elapsed_seconds": 0})
    with pytest.raises(ValueError, match="credit"):
        continue_live(parent, 300, dry_run=True)
    usage_path.write_bytes(usage_bytes)
    live_path = live_state.root_path(paths)
    live_bytes = live_path.read_bytes()
    live = json.loads(live_bytes)
    live["workers"]["dataset_worker"]["identity"].update({
        "pid": os.getpid(),
        "start_ticks": Path("/proc/self/stat")
        .read_text()
        .rsplit(") ", 1)[1]
        .split()[19],
    })
    atomic_json(live_path, live)
    with pytest.raises(ValueError, match="remains active"):
        continue_live(parent, 300, dry_run=True)
    live_path.write_bytes(live_bytes)
    checkpoint = parent / saved.latest_runtime_checkpoint_path
    item = next(path for path in checkpoint.rglob("*") if path.is_file())
    contents = item.read_bytes()
    item.write_bytes(contents + b" ")
    with pytest.raises(ValueError, match="changed"):
        continue_live(parent, 300, dry_run=True)
    item.write_bytes(contents)
    config_bytes = paths.bootstrap_config_path.read_bytes()
    paths.bootstrap_config_path.write_bytes(config_bytes + b" ")
    with pytest.raises(ValueError, match="changed"):
        continue_live(parent, 300, dry_run=True)
    paths.bootstrap_config_path.write_bytes(config_bytes)
    with pytest.raises(ValueError, match="renew"):
        continue_live(parent, 600, dry_run=True)
    plan = continue_live(parent, 300, dry_run=True)
    result = continue_live(parent, 300)
    child = MorpionBootstrapPaths.from_work_dir(Path(result["target"]))
    inherited = load_bootstrap_run_state(child.run_state_path)
    assert scientific_identity(inherited) == scientific_identity(saved)
    assert (
        child.bootstrap_config_path.read_bytes()
        == paths.bootstrap_config_path.read_bytes()
    )
    assert paths.run_state_path.read_bytes() == original
    assert managed_sessions.inspect(child, config, inherited)["consumed_seconds"] == 300
    assert read_origin(child, inherited)["request_sha256"] == plan["request_sha256"]
    child_original = child.run_state_path.read_bytes()
    assert continue_live(parent, 300)["action"] == "existing-continuation"
    assert child.run_state_path.read_bytes() == child_original
    with pytest.raises(ValueError, match="Conflicting"):
        continue_live(parent, 299)
    archived = parent.with_name("unavailable-parent")
    parent.rename(archived)
    try:
        _child(child.work_dir, "resume")
    finally:
        archived.rename(parent)
    after = load_bootstrap_run_state(child.run_state_path)
    summary = managed_sessions.inspect(child, config, after)
    assert summary["status"] == "paused" and summary["consumed_seconds"] > 300
    assert after.generation > saved.generation
    _child(child.work_dir, "again")
    final = load_bootstrap_run_state(child.run_state_path)
    assert (
        managed_sessions.inspect(child, config, final)["consumed_seconds"]
        > summary["consumed_seconds"]
    )
    assert paths.run_state_path.read_bytes() == original
    assert file_digest(paths.run_state_path) == plan["request"]["parent_root_sha256"]


def test_explicit_code_transition_preserves_other_producer_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the declared code revision changes; ordinary resume stays exact."""
    before = {"revision": "old", "torch": "2.16", "evaluator": "model-a"}
    after = {**before, "revision": "corrected"}
    paths = MorpionBootstrapPaths.from_work_dir(Path("unused"))
    state: Any = None
    origin: Any = None
    monkeypatch.setattr(live_continuation_origin, "read_origin", lambda *_: origin)
    assert live_continuation_origin.effective_producer(paths, state, before) == before
    origin = {"source_producer": before, "target_producer": after}
    assert live_continuation_origin.effective_producer(paths, state, before) == after
    assert live_continuation_origin.effective_producer(paths, state, after) == after
    activated = {**after, "evaluator": "model-b"}
    assert (
        live_continuation_origin.effective_producer(paths, state, activated)
        == activated
    )
    for changed in ({"revision": "unreviewed"}, {"torch": "different"}):
        with pytest.raises(ValueError, match="Unsupported"):
            live_continuation_origin.effective_producer(
                paths, state, {**before, **changed}
            )
    origin["target_producer"] = {**after, "torch": "different"}
    with pytest.raises(ValueError, match="Unsupported"):
        live_continuation_origin.effective_producer(paths, state, before)
