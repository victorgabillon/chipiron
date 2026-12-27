"""Fresh public defaults, immutable historical policy and installed native entrypoint."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

import pytest

from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.continuous_contract import Policy
from chipiron.environments.morpion.bootstrap.continuous_publication import load_frame
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    publication_records,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    _scientific_args,
    launcher_args_from_cli,
)
from chipiron.environments.morpion.bootstrap.learning_policy import policy_from_metadata
from chipiron.environments.morpion.bootstrap.learning_schedule import (
    BoundedGrowthWindow,
    preparation_environment,
    schedule_from_metadata,
)
from chipiron.environments.morpion.bootstrap.managed_sessions import (
    KEY as MANAGED_SESSION_KEY,
)
from chipiron.environments.morpion.bootstrap.model_activation import (
    MODEL_ONLY_POLICY,
    POLICY,
    activation_policy,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.scientific_publication_initialization import (
    resolve_model_only_activation,
)


@pytest.mark.fast
@pytest.mark.parametrize("target", ["effective", "tree", "direct"])
def test_no_file_defaults_and_explicit_targets(tmp_path: Path, target: str) -> None:
    """The real prepare parser supplies a schedule without erasing an explicit target."""
    parsed = launcher_args_from_cli([
        "--scientific",
        "--scientific-operation",
        "prepare-continuous",
        "--work-dir",
        str(tmp_path / "new"),
        "--dataset-target-source",
        target,
    ])
    assert parsed.bootstrap_args.learning_schedule == Policy()
    assert Policy().activation == "owned_cold_model_only_v1"
    assert parsed.bootstrap_args.dataset_target_source == target
    assert parsed.continual_policy.automatic_activation
    assert resolve_model_only_activation(parsed.bootstrap_args, None)
    assert not (tmp_path / "new").exists()


@pytest.mark.fast
def test_python_fresh_resolution_preserves_explicit_choices(tmp_path: Path) -> None:
    """Fresh Python mode changes; unspecified scientific targets are never invented."""
    args = MorpionBootstrapArgs.new_scientific(
        tmp_path / "python", target_source="direct"
    )
    assert resolve_model_only_activation(args, None)
    assert not resolve_model_only_activation(args, False)
    assert not resolve_model_only_activation(
        replace(args, learning_schedule=Policy(activation="owned_cold_full")), None
    )
    assert not resolve_model_only_activation(
        replace(args, learning_schedule=BoundedGrowthWindow(2)), None
    )
    with pytest.raises(ValueError, match="explicit Dataset targets"):
        resolve_model_only_activation(
            replace(args, dataset_target_source=None, use_backed_up_value=True), None
        )
    with pytest.raises(ValueError, match="differs from the declared"):
        resolve_model_only_activation(replace(args, learning_schedule=Policy()), False)
    assert not args.work_dir.exists()


@pytest.mark.fast
def test_historical_policy_bytes_and_scoped_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit full wire bytes remain c180a2cc-compatible, even after the default changes."""
    old = {
        "kind": "bounded_continuous_v1",
        "max_teacher_epoch_lag": 1,
        "max_source_age_cycles": 8,
        "max_unresolved_growth_cycles": 8,
        "max_promotion_growth_cycles": 2,
        "activation": "owned_cold_full",
        "selection": "newest_complete_once",
        "slots": [1, 1, 1, 1, 1, 1],
    }
    full = Policy.from_metadata(old)
    assert full.to_metadata() == old
    expected = hashlib.sha256(
        json.dumps(old, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert full.digest() == expected != Policy().digest()
    monkeypatch.delenv("CHIPIRON_SHARED_PREPARATION", raising=False)
    with preparation_environment(full):
        assert os.environ["CHIPIRON_SHARED_PREPARATION"] == "1"
    assert "CHIPIRON_SHARED_PREPARATION" not in os.environ
    monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "0")
    with preparation_environment(Policy()):
        assert os.environ["CHIPIRON_SHARED_PREPARATION"] == "0"


def invoke(
    argv: list[str], log: Path, *, env: dict[str, str], timeout: int = 480
) -> None:
    """Retain child diagnostics and reap its complete process group on validation failure."""
    import signal

    import psutil

    with log.open("w") as stream:
        child = subprocess.Popen(
            argv,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            child.wait(timeout=timeout)
        finally:
            if child.poll() is None:
                descendants = psutil.Process(child.pid).children(recursive=True)
                for process in reversed(descendants):
                    with suppress(psutil.NoSuchProcess):
                        process.kill()
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
                psutil.wait_procs(descendants, timeout=10)
        assert child.returncode == 0, log.read_text()


@pytest.mark.parametrize("mode", ["default", "full", "ema", "queued"])
def test_installed_start_promotes_grows_and_restores(tmp_path: Path, mode: str) -> None:
    """The actual start command, installed worker paths and new cold processes agree."""
    import chipiron

    assert Path(chipiron.__file__).is_relative_to(Path(sys.prefix)), (
        "Run this entrypoint regression on the installed candidate wheel"
    )
    root = tmp_path / "run"
    tests_root = Path(__file__).resolve().parents[2]
    code = "import sys; sys.path.insert(0,sys.argv.pop(1)); from tests.environments.progressive_default_workload import main; main()"
    helper = [sys.executable, "-I", "-B", "-c", code, str(tests_root)]
    script = tmp_path / "fixture-supervisor.sh"
    script.write_text(
        "#!/bin/bash\nexec "
        + shlex.join([*helper, "session"])
        + ' "$MORPION_WORK_DIR"\n'
    )
    recipe = [
        "--training-device",
        "cpu",
        "--execution-profile",
        "strict_math",
        "--torch-intra-op-threads",
        "1",
        "--torch-inter-op-threads",
        "1",
        "--learning-seed",
        "1729",
        "--dataset-target-source",
        "effective",
        "--max-growth-steps-per-cycle",
        "1",
        "--rollout-after-opening",
        "--rollout-max-extra-steps",
        "200",
        "--max-rows",
        "32",
        # Bound this tiny fixture's output reservation; retain the production
        # 20 GiB free-disk floor and 4 GiB scratch allowance.
        "--max-workspace-mb",
        "8192",
        "--max-tree-nodes",
        "20000",
        "--max-elapsed-seconds",
        "420",
        "--worker-max-seconds",
        "300",
        "--min-available-ram-mb",
        "1",
        "--shutdown-grace-seconds",
        "5",
    ]
    if mode in {"ema", "queued"}:
        recipe += ["--reevaluation-blend-alpha", "0.1"]
    if mode == "queued":
        # One real terminal rollout per opening is sufficient for the managed
        # lifecycle witness. The default/full/EMA qualification cases retain
        # their full-width rollouts and every case keeps its scientific assertions.
        recipe += [
            "--queued-reevaluation",
            "--rollout-allocation-count",
            "1",
            "--rollout-allocation-random-seed",
            "1729",
        ]
    if mode == "full":
        policy_path = tmp_path / "full-policy.json"
        policy_path.write_text(
            json.dumps(Policy(activation="owned_cold_full").to_metadata())
        )
        recipe += ["--continuous-pipeline-policy", str(policy_path)]
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("MORPION_", "CHIPIRON_SHARED_PREPARATION")):
            env.pop(key)
    env["CHIPIRON_CANDIDATE_WORKERS"] = "1"
    invoke(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "chipiron.environments.morpion.bootstrap.operator_cli",
            "start",
            "--work-dir",
            str(root),
            "--cluster-script",
            str(script),
            "--",
            *recipe,
        ],
        tmp_path / "start.log",
        env=env,
    )
    observations = json.loads((tmp_path / "entry-observations.json").read_text())
    paths = MorpionBootstrapPaths.from_work_dir(root)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    learning = policy_from_metadata(config.metadata)
    assert learning is not None and learning.seed == 1729
    assert learning.max_workspace_mb == 8192
    assert learning.min_free_disk_mb == 20480
    assert learning.max_scratch_mb == 4096
    assert config.runtime.reevaluation_blend_alpha == (
        0.1 if mode in {"ema", "queued"} else 1.0
    )
    assert config.search.rollout.enabled
    assert config.search.rollout.max_extra_steps == 200
    assert config.search.rollout.allocation_count == (1 if mode == "queued" else None)
    assert config.search.rollout.allocation_random_seed == (
        1729 if mode == "queued" else None
    )
    state = load_bootstrap_run_state(paths.run_state_path)
    if mode == "queued":
        from chipiron.environments.morpion.bootstrap import reevaluation_queue
        from chipiron.environments.morpion.bootstrap.managed_sessions import validate

        assert (
            reevaluation_queue.policy(state) == config.metadata[reevaluation_queue.KEY]
        )
        damaged = replace(
            state,
            metadata={
                **state.metadata,
                reevaluation_queue.KEY: {
                    **reevaluation_queue.DEFAULT_POLICY,
                    "capacity_rows": 32768,
                },
            },
        )
        with pytest.raises(ValueError, match="sealed configuration"):
            validate(paths, config, damaged)
    expected = Policy(activation="owned_cold_full") if mode == "full" else Policy()
    assert schedule_from_metadata(config.metadata) == expected
    # Recognition of BOTH persisted hashes must work independently of Policy().
    frame = load_frame(paths, state)
    assert frame.context.policy_sha256 == expected.digest()
    resumed = _scientific_args(MorpionBootstrapArgs(root), config)
    assert resumed.queued_reevaluation == (mode == "queued")
    assert resumed.learning_schedule == expected
    assert activation_policy(paths, state) == (
        POLICY if mode == "full" else MODEL_ONLY_POLICY
    )
    assert observations["mode"] == expected.activation
    assert observations["grown"]["nodes"] > observations["switch"]["nodes"]
    assert "activation_request_sha256" in next(
        r
        for r in publication_records(state.metadata)
        if r["generation"] == observations["switch"]["generation"]
    )
    for repeat in (1, 2):
        destination = tmp_path / f"cold-{repeat}.json"
        invoke(
            [*helper, "cold", str(root), str(destination)],
            tmp_path / f"cold-{repeat}.log",
            env=env,
        )
        assert json.loads(destination.read_text()) == observations["cold"]
    # Resume preview cannot migrate a full run to the new default or rewrite its authority.
    before = paths.run_state_path.read_bytes()
    invoke(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "chipiron.environments.morpion.bootstrap.operator_cli",
            "start",
            "--work-dir",
            str(root),
            "--cluster-script",
            str(script),
            "--dry-run",
        ],
        tmp_path / "resume-preview.log",
        env=env,
    )
    assert paths.run_state_path.read_bytes() == before
    preview = json.loads((tmp_path / "resume-preview.log").read_text())
    assert preview["action"] == "resume" and preview["remaining_seconds"] > 0
    assert preview["last_endpoint"]["reason"] == "supervisor_exit"
    assert preview["managed_session"]["authorized_seconds"] == 420
    assert preview["managed_session"]["grants"] == []
    if mode != "full":
        from chipiron.environments.morpion.bootstrap.fork import plan_fork

        target = tmp_path / "unsupported-fork"
        with pytest.raises(ValueError, match="Fork of prediction-tracked/model-only"):
            plan_fork(root, target, 300, 20000)
        assert not target.exists() and paths.run_state_path.read_bytes() == before
    # Resume the remaining budget with the same recorded supervisor, not a grant.
    assert (
        hashlib.sha256(script.read_bytes()).hexdigest()
        == preview["supervisor"]["sha256"]
    )
    invoke(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "chipiron.environments.morpion.bootstrap.operator_cli",
            "start",
            "--work-dir",
            str(root),
            "--cluster-script",
            str(script),
        ],
        tmp_path / "resume.log",
        env=env,
    )
    managed = load_bootstrap_run_state(paths.run_state_path).metadata[
        MANAGED_SESSION_KEY
    ]
    assert managed["active"] is None and len(managed["sessions"]) == 2
    assert managed["authorized_seconds"] == 420 and managed["grants"] == []
    resumed_cold = json.loads((tmp_path / "resume-observations.json").read_text())
    for repeat in (1, 2):
        destination = tmp_path / f"resumed-cold-{repeat}.json"
        invoke(
            [*helper, "cold", str(root), str(destination)],
            tmp_path / f"resumed-cold-{repeat}.log",
            env=env,
        )
        assert json.loads(destination.read_text()) == resumed_cold


@pytest.mark.parametrize("progressive", [True, False])
def test_python_initialization_is_explicit_only_for_full(
    tmp_path: Path, progressive: bool
) -> None:
    """The public Python preparation creates actual tracked genesis without a Policy argument."""
    from chipiron.environments.morpion.bootstrap.continual_operator import (
        prepare_continual_experiment,
    )
    from chipiron.environments.morpion.bootstrap.learning_policy import (
        MorpionContinualLearningPolicy,
    )
    from chipiron.environments.morpion.bootstrap.prediction_origin_publication import (
        read_committed_prediction_origins,
    )

    root = tmp_path / "python"
    args = replace(
        MorpionBootstrapArgs.new_scientific(root, target_source="direct"),
        training_device="cpu",
    )
    policy = MorpionContinualLearningPolicy()
    if progressive:
        state = prepare_continual_experiment(args, policy)
    else:
        state = prepare_continual_experiment(args, policy, model_only_activation=False)
    paths = MorpionBootstrapPaths.from_work_dir(root)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    assert (
        _scientific_args(MorpionBootstrapArgs(root), config).dataset_target_source
        == "direct"
    )
    assert activation_policy(paths, state) == (
        MODEL_ONLY_POLICY if progressive else POLICY
    )
    origins = read_committed_prediction_origins(
        root, publication_records(state.metadata)[-1]
    )
    if progressive:
        assert origins is not None and len(origins.current_origins) == 1
    else:
        assert origins is None


@pytest.mark.parametrize("target", ["effective", "direct"])
def test_prepare_continuous_entry_without_policy_file(
    tmp_path: Path, target: str
) -> None:
    """The low-level public CLI persists the same default as start, without worker launch."""
    root = tmp_path / "prepared"
    env = dict(os.environ)
    env.pop("CHIPIRON_SHARED_PREPARATION", None)
    env["CHIPIRON_CANDIDATE_WORKERS"] = "1"
    invoke(
        [
            sys.executable,
            "-I",
            "-B",
            "-m",
            "chipiron.environments.morpion.bootstrap.launcher",
            "--scientific",
            "--scientific-operation",
            "prepare-continuous",
            "--work-dir",
            str(root),
            "--training-device",
            "cpu",
            "--execution-profile",
            "strict_math",
            "--torch-intra-op-threads",
            "1",
            "--torch-inter-op-threads",
            "1",
            "--dataset-target-source",
            target,
        ],
        tmp_path / "prepare.log",
        env=env,
    )
    paths = MorpionBootstrapPaths.from_work_dir(root)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    state = load_bootstrap_run_state(paths.run_state_path)
    assert state.generation == state.tree_size_at_last_save == 1
    assert schedule_from_metadata(config.metadata) == Policy()
    assert activation_policy(paths, state) == MODEL_ONLY_POLICY
    assert load_frame(paths, state).context.policy_sha256 == Policy().digest()
    assert (
        _scientific_args(MorpionBootstrapArgs(root), config).dataset_target_source
        == target
    )


@pytest.mark.fast
@pytest.mark.parametrize("flag", ["--use-backed-up-value", "--no-use-backed-up-value"])
def test_legacy_target_choice_is_not_reinterpreted(tmp_path: Path, flag: str) -> None:
    """The legacy preference is not an alias for an exact mixed-source value slot."""
    parsed = launcher_args_from_cli([
        "--scientific",
        "--scientific-operation",
        "prepare-continuous",
        "--work-dir",
        str(tmp_path / "new"),
        flag,
    ])
    assert parsed.bootstrap_args.dataset_target_source is None
    assert parsed.bootstrap_args.use_backed_up_value == (
        flag == "--use-backed-up-value"
    )
    with pytest.raises(ValueError, match="explicit Dataset targets"):
        resolve_model_only_activation(parsed.bootstrap_args, None)
    assert not (tmp_path / "new").exists()


def test_cold_observation_matches_independent_native_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The smaller observer keeps the complete native payload and all origin evidence."""
    from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
    from tests.environments.progressive_default_workload import cold
    from tests.environments.test_morpion_activation_completion import cold_state
    from tests.environments.test_morpion_progressive_refusals import model_only_factory

    local_leaderboard(monkeypatch, tmp_path)
    _, paths, _ = model_only_factory(tmp_path / "work")
    before = paths.run_state_path.read_bytes()
    expected = cold_state(paths)
    observed = cold(paths)
    assert observed["payload"] == expected
    assert observed["origins"]
    projected = cold(paths, include_payload=False)
    assert projected == {
        key: value for key, value in observed.items() if key != "payload"
    }
    assert paths.run_state_path.read_bytes() == before
