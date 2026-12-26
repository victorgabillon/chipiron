"""Installed, bounded real continuation checks for the user-run validation command."""

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest
import torch
from anemone.checkpoints.rng_state import rollout_random_generator

from chipiron.environments.morpion.bootstrap import lifecycle
from chipiron.environments.morpion.bootstrap import training_publication as training
from chipiron.environments.morpion.bootstrap.continuous_contract import Policy
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    publication_records,
)
from chipiron.environments.morpion.bootstrap.pipeline.stages import (
    run_pipeline_training_stage,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_fenced_dataset_helpers import (
    local_leaderboard,
    run_dataset,
)
from tests.environments.test_morpion_checkpoint_parity import _selection_signature
from tests.environments.test_morpion_committed_evaluator_restore import fingerprint
from tests.environments.test_morpion_continual_publication import grow, setup_continual

if TYPE_CHECKING:
    from pathlib import Path


def equal_state(left: Any, right: Any) -> None:
    """Compare actual tensors and Adam slots, not serialized provenance UUIDs."""
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor) and torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal_state(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            equal_state(a, b)
    else:
        assert left == right


def inert_supervisor(path: Path) -> Path:
    """Real owned shell/monitor receipt, not a fabricated session or experiment."""
    path.write_text("#!/bin/bash\nsleep 1\n")
    return path


@pytest.mark.exhaustive
def test_installed_normal_fresh_resume_and_zero_write_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the actual installed CLI; its brief inert supervisor does no scientific work."""
    monkeypatch.delenv("MORPION_PERSISTENT_WORKERS", raising=False)
    root = tmp_path / "normal"
    script = inert_supervisor(tmp_path / "supervisor.sh")
    prefix = [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "chipiron.environments.morpion.bootstrap.operator_cli",
        "start",
        "--work-dir",
        str(root),
    ]
    result = subprocess.run(
        [
            *prefix,
            "--cluster-script",
            str(script),
            "--",
            "--training-device",
            "cpu",
            "--max-tree-nodes",
            "1000",
            "--max-elapsed-seconds",
            "30",
            "--min-available-ram-mb",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    state = json.loads((root / "run_state.json").read_text())
    state["metadata"].pop("managed_sessions_v1", None)
    assert state["metadata"]["continuous_pipeline_v1"]["policy_sha256"] == (
        Policy().digest()
    )
    usage = json.loads((root / "resource_monitor/usage.json").read_text())
    assert usage["elapsed_seconds"] > 0
    result = subprocess.run(prefix, capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, result.stdout + result.stderr
    after = json.loads((root / "resource_monitor/usage.json").read_text())
    assert after["elapsed_seconds"] > usage["elapsed_seconds"]
    after_state = json.loads((root / "run_state.json").read_text())
    after_state["metadata"].pop("managed_sessions_v1", None)
    assert after_state == state
    before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = subprocess.run(
        [*prefix, "--mode", "fresh"], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 2
    assert {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.exhaustive
def test_committed_prefix_resume_keeps_every_candidate_adam_and_rng(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three real accepted rounds; native entry between prefix/suffix never resets losers.

    The scientific stages are small direct fixtures. Native monitor sessions own
    only the inert shell; their timings are not claimed as fixture training usage.
    UUID/path/source receipt bytes are not cross-workspace equality assertions.
    """
    monkeypatch.delenv("MORPION_PERSISTENT_WORKERS", raising=False)
    monkeypatch.setenv("CHIPIRON_CANDIDATE_WORKERS", "1")
    local_leaderboard(monkeypatch, tmp_path)
    cases = {}
    for label in ["continuous", "resumed"]:
        base = tmp_path / label
        args, paths = setup_continual(base / "work", memory_floor_mb=1)
        script = inert_supervisor(base / "supervisor.sh")
        assert lifecycle.execute_start(paths.work_dir, "resume", (), script) == 0
        for number in range(3):
            state = grow(args)
            run_dataset(args, generation=state.generation)
            accepted = run_pipeline_training_stage(args, generation=state.generation)
            assert (
                run_pipeline_training_stage(args, generation=state.generation)
                == accepted
            )
            if label == "resumed" and number == 0:
                # An unaccepted private attempt is deliberately not a candidate parent.
                private = (
                    paths.work_dir / "training_publications_v1/staging" / ("f" * 32)
                )
                private.mkdir(parents=True, exist_ok=True)
                (private / "unfinished").write_text("not accepted")
                before = paths.run_state_path.read_bytes()
                plan = lifecycle.plan_start(paths.work_dir, cluster_script=script)
                assert (
                    plan["action"] == "resume" and len(plan["candidate_parents"]) == 2
                )
                assert (
                    lifecycle.execute_start(paths.work_dir, "resume", (), script) == 0
                )
                assert paths.run_state_path.read_bytes() == before
        state = load_bootstrap_run_state(paths.run_state_path)
        reference = publication_records(state.metadata)[-1][training.ACCEPTED]
        proposal = training._proposal(paths, reference)
        candidates = {}
        for name, model in proposal["models"].items():
            bundle = paths.work_dir / model["path"]
            manifest = json.loads((bundle / "morpion_manifest.json").read_text())[
                "metadata"
            ]
            candidates[name] = {
                "weights": torch.load(
                    bundle / "param.pt", map_location="cpu", weights_only=True
                ),
                "adam": torch.load(
                    bundle / "optimizer.pt", map_location="cpu", weights_only=True
                ),
                "seed": manifest["continuation"]["seed"],
                "steps": manifest["continuation"]["final_optimizer_step_count"],
                "train": manifest["num_train_samples"],
                "validation": manifest["num_validation_samples"],
            }
        from chipiron.environments.morpion.bootstrap.model_activation import _runner

        runner, effective = _runner(paths, state)
        try:
            assert state.latest_runtime_checkpoint_path is not None
            runner.load_or_create(
                paths.work_dir / state.latest_runtime_checkpoint_path, None, effective
            )
            runner.grow(1)
            growth = (
                fingerprint(runner),
                _selection_signature(runner),
                repr(runner._random_generator.getstate()),
                repr(rollout_random_generator(runner._runtime).getstate()),
            )
        finally:
            runner.discard_uncommitted_runtime()
        cases[label] = (
            candidates,
            proposal["status"]["selected_evaluator_name"],
            proposal["status"]["metadata"]["continual_selection"][
                "validation_population"
            ],
            growth,
        )
    equal_state(cases["continuous"], cases["resumed"])
    assert (
        len(cases["resumed"][0]) == 2
    )  # Both winner and losing candidate retain state.
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("operation", ["pause", "cancel"])
def test_native_pause_resume_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """Real genesis, monitor, CLI inspection/pause and resume; inert shell, no training.

    This source-capable bounded fixture does not claim installed entrypoint acceptance.
    Existing installed lifecycle fixtures retain that final qualification responsibility.
    """
    import time

    from chipiron.environments.morpion.bootstrap import managed_sessions as managed
    from chipiron.environments.morpion.bootstrap import operator_cli
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.continual_operator import (
        prepare_continual_experiment,
    )
    from tests.environments.test_morpion_managed_sessions import snapshot

    monkeypatch.delenv("MORPION_PERSISTENT_WORKERS", raising=False)
    root = tmp_path / "experiment"
    finish = tmp_path / "finish"
    supervisor = tmp_path / "supervisor.sh"
    supervisor.write_text(
        '#!/bin/bash\ntrap "exit 143" TERM\n'
        f'if test -e "{finish}"; then exit 0; fi\n'
        "while :; do sleep 0.05; done\n"
    )
    recipe = tmp_path / "experiment.args"
    recipe.write_text(
        f'start\n--work-dir "{root}"\n--cluster-script "{supervisor}"\n'
        "--dry-run\n--\n--training-device cpu\n--max-elapsed-seconds 30\n"
        "--min-available-ram-mb 1\n--min-free-disk-mb 1\n--shutdown-grace-seconds 2\n"
    )
    assert operator_cli.main(["@" + str(recipe)]) == 0
    assert not root.exists()
    parsed = operator_cli.build_parser().parse_args(["@" + str(recipe)])
    native = lifecycle._recipe(root, parsed.recipe[1:], None)  # pylint: disable=protected-access
    prepare_continual_experiment(
        native.bootstrap_args,
        native.continual_policy,
        managed_sessions=True,
    )
    paths = MorpionBootstrapPaths.from_work_dir(root)
    original_config = paths.bootstrap_config_path.read_bytes()
    original_state = snapshot(paths)[1]

    def cold_graph() -> str:
        from chipiron.environments.morpion.bootstrap import model_activation
        from chipiron.environments.morpion.bootstrap.generation_publication_io import (
            committed_evaluator,
        )

        _config, saved = snapshot(paths)
        runner, effective = model_activation._runner(paths, saved)  # pylint: disable=protected-access
        _active, bundle = committed_evaluator(root, saved)
        try:
            runner.load_or_create(
                root / saved.latest_runtime_checkpoint_path, bundle, effective
            )
            return fingerprint(runner)
        finally:
            runner.discard_uncommitted_runtime()

    original_graph = cold_graph()
    # Installed qualification uses the complete public wrapper. Source-only quick
    # checks invoke the actual monitor component under its real owner lock, without
    # spoofing an installation or weakening the wrapper's installed-source guard.
    driver = """
import sys, fcntl
from pathlib import Path
from contextlib import ExitStack
import chipiron, psutil
from chipiron.environments.morpion.bootstrap import lifecycle
from chipiron.environments.morpion.bootstrap import continual_operator as operator
from chipiron.environments.morpion.bootstrap.bootstrap_paths import MorpionBootstrapPaths
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.learning_policy import policy_from_metadata
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
root, script = map(Path, sys.argv[1:])
if Path(chipiron.__file__).is_relative_to(sys.prefix):
    raise SystemExit(lifecycle.execute_start(root, 'resume', (), script))
plan = lifecycle.plan_start(root, 'resume', cluster_script=script)
assert plan['action'] == 'resume'
paths = MorpionBootstrapPaths.from_work_dir(root)
monitor = root / 'resource_monitor'
monitor.mkdir(exist_ok=True)
with (monitor / 'owner.lock').open('a') as lock, ExitStack() as resources:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    atomic_json(monitor / 'supervisor.json', plan['supervisor'])
    policy = policy_from_metadata(load_bootstrap_config(paths.bootstrap_config_path).metadata)
    operator._run_monitored(paths, script, policy, monitor, psutil, resources,
                            managed_ceiling=plan['managed_session']['authorized_seconds'])
"""
    command = [sys.executable, "-B", "-c", driver, str(root), str(supervisor)]
    log = tmp_path / "monitor.log"
    with (
        log.open("w") as output,
        subprocess.Popen(command, stdout=output, stderr=output) as child,
    ):
        try:
            deadline = time.monotonic() + 15
            while True:
                config, state = snapshot(paths)
                active = state.metadata[managed.KEY]["active"]
                if active is not None:
                    break
                assert child.poll() is None, log.read_text()
                assert time.monotonic() < deadline, log.read_text()
                time.sleep(0.02)
            assert operator_cli.main(["status", "--work-dir", str(root)]) == 0
            assert managed.inspect(paths, config, state)["status"] == "running"
            if operation == "pause":
                assert operator_cli.main(["pause", "--work-dir", str(root)]) == 0
            else:
                child.terminate()
            assert child.wait(timeout=10) == 0, log.read_text()
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
    config, state = snapshot(paths)
    paused = managed.inspect(paths, config, state)
    if operation == "cancel":
        assert paused["status"] == "blocked/uncertain"
        assert paused["last_endpoint"]["reason"] == "operator_SIGTERM"
        assert (
            lifecycle.plan_start(root, "resume", cluster_script=supervisor)["action"]
            == "no-work"
        )
        return
    assert cold_graph() == original_graph
    assert paused["status"] == "paused"
    assert paused["last_endpoint"]["reason"] == "operator_pause"
    assert 0 < paused["consumed_seconds"] < paused["authorized_seconds"] == 30
    assert paused["last_endpoint"]["decision"]["pause_request"]
    assert (
        state.latest_runtime_checkpoint_path
        == original_state.latest_runtime_checkpoint_path
    )
    assert operator_cli.main(["pause", "--work-dir", str(root)]) == 0
    request = paused["last_endpoint"]["decision"]["pause_request"]
    request_path = (
        root / "resource_monitor/managed_v1/objects" / request["id"] / "record.json"
    )
    request_bytes = request_path.read_bytes()
    request_path.write_text('{"operation":"pause","managed_session":{}}')
    with pytest.raises(ValueError, match="descriptor changed"):
        lifecycle.plan_start(root, "resume", cluster_script=supervisor)
    request_path.write_bytes(request_bytes)
    before = paths.run_state_path.read_bytes()
    with pytest.raises(ValueError, match="conflicts"):
        lifecycle.plan_start(
            root, recipe=["--max-elapsed-seconds", "31"], cluster_script=supervisor
        )
    assert paths.run_state_path.read_bytes() == before
    resumed = lifecycle.plan_start(root, "resume", cluster_script=supervisor)
    assert resumed["action"] == "resume"
    assert resumed["remaining_seconds"] == 30 - paused["consumed_seconds"]
    finish.touch()
    result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    final = managed.inspect(paths, *snapshot(paths))
    assert cold_graph() == original_graph
    assert final["status"] == "ready"
    assert final["last_endpoint"]["reason"] == "supervisor_exit"
    assert final["consumed_seconds"] > paused["consumed_seconds"]
    assert final["authorized_seconds"] == 30
    assert len(final["sessions"]) == 2 and final["active"] is None
    assert paths.bootstrap_config_path.read_bytes() == original_config
    assert (
        snapshot(paths)[1].latest_runtime_checkpoint_path
        == original_state.latest_runtime_checkpoint_path
    )
