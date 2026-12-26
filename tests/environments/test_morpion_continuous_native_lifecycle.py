"""Actual native stop/resume and settled continuous fork; no synthetic close receipts."""

import os
import shlex
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_lifecycle,
    continuous_publication,
    fork,
    managed_sessions,
    training_publication,
)
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import Policy
from chipiron.environments.morpion.bootstrap.fork_origin import seeds
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments import test_morpion_managed_native as native
from tests.environments.test_morpion_continuous_runtime import candidate_family
from tests.environments.test_morpion_continuous_runtime import continuous as continuous
from tests.environments.test_morpion_fork import cli
from tests.environments.test_morpion_learning_schedule import monitored as monitored


@pytest.fixture
def native_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Any:
    """Prepare the real native parent before any monitored worker starts."""
    request.getfixturevalue("continuous")
    # This pytest process initializes/inspects the parent outside the native
    # worker tree. Each invoke below establishes its own actual monitor.
    monkeypatch.delenv("MORPION_RESOURCE_MONITOR_PID")
    monkeypatch.delenv("MORPION_RESOURCE_MONITOR_START_TICKS")
    monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
    monkeypatch.delenv("CHIPIRON_SHARED_PREPARATION_REUSE", raising=False)
    original = native.prepare_continual_experiment

    def prepare(args: Any, policy: Any, **kwargs: Any) -> Any:
        return original(
            replace(
                args,
                learning_schedule=Policy(activation="owned_cold_full"),
                evaluators_config=candidate_family(),
            ),
            replace(policy, automatic_activation=True),
            **kwargs,
        )

    with monkeypatch.context() as setup:
        setup.setattr(native, "prepare_continual_experiment", prepare)
        return native.initialize(tmp_path / "parent")


def test_native_parent_genesis_is_outside_worker_monitor(native_parent: Any) -> None:
    """Native genesis must precede the monitor, which owns child scratch routing."""
    assert "MORPION_RESOURCE_MONITOR_PID" not in os.environ
    paths = MorpionBootstrapPaths.from_work_dir(native_parent.work_dir)
    state = load_bootstrap_run_state(paths.run_state_path)
    assert state.metadata[managed_sessions.KEY]["active"] is None
    assert state.latest_runtime_checkpoint_path is not None
    assert (paths.work_dir / state.latest_runtime_checkpoint_path).exists()


def test_actual_native_resume_and_settled_fork(
    tmp_path: Path, native_parent: Any
) -> None:
    """Close children before suspension, preserve both own lineages and fork at epoch zero."""
    args = native_parent
    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    script = tmp_path / "supervisor.sh"
    script.write_text(
        "#!/bin/bash\nexec "
        + shlex.quote(sys.executable)
        + " -B "
        + shlex.quote(
            str(Path(native.__file__).with_name("managed_session_workload.py"))
        )
        + ' "$MORPION_WORK_DIR"\n'
    )
    result = native.invoke(paths.work_dir, script, 1)
    assert result.returncode == 0, result.stdout + result.stderr
    state = load_bootstrap_run_state(paths.run_state_path)
    first = continuous_publication.load_frame(paths, state)
    assert not first.state.admission_open and first.state.pending_promotion is not None
    assert state.metadata[managed_sessions.KEY]["active"] is None
    with pytest.raises(ValueError, match=r"[Uu]nsettled"):
        fork.plan_fork(paths.work_dir, tmp_path / "busy", 300, 10000)
    names = list(candidate_family().evaluators)
    parents = training_publication.latest_candidate_parents(paths, state, names)
    result = native.invoke(
        paths.work_dir,
        script,
        1,
        "--add-time",
        str(native.SESSION_SECONDS),
        "--request-id",
        "continuous-second-session",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    state = load_bootstrap_run_state(paths.run_state_path)
    frame = continuous_publication.load_frame(paths, state)
    assert not frame.state.admission_open and frame.state.last_accepted_round == 2
    data = state.metadata[managed_sessions.KEY]
    assert data["active"] is None and len(data["sessions"]) == 2
    latest = training_publication.latest_candidate_parents(paths, state, names)
    for name in names:
        proposal = training_publication._proposal(
            paths, latest[name]["accepted_training"]
        )
        assert proposal["admission"]["parents"][name] == parents[name]
    continuous_lifecycle.settled_discard(paths)
    state = load_bootstrap_run_state(paths.run_state_path)
    continuous_lifecycle.require_settled(paths, state)
    child_root = tmp_path / "child"
    cli(paths.work_dir, child_root)
    child_paths = MorpionBootstrapPaths.from_work_dir(child_root)
    child = load_bootstrap_run_state(child_paths.run_state_path)
    child_frame = continuous_publication.load_frame(child_paths, child)
    from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        publication_records,
    )
    from chipiron.environments.morpion.bootstrap.learning_schedule import (
        schedule_from_metadata,
    )
    from chipiron.environments.morpion.bootstrap.model_activation import (
        POLICY,
        activation_policy,
    )
    from chipiron.environments.morpion.bootstrap.prediction_origin_publication import (
        read_committed_prediction_origins,
    )

    assert schedule_from_metadata(
        load_bootstrap_config(child_paths.bootstrap_config_path).metadata
    ) == Policy(activation="owned_cold_full")
    assert (
        activation_policy(child_paths, child)
        == activation_policy(paths, state)
        == POLICY
    )
    assert (
        read_committed_prediction_origins(
            child_paths.work_dir, publication_records(child.metadata)[-1]
        )
        is None
    )
    assert (
        read_committed_prediction_origins(
            paths.work_dir, publication_records(state.metadata)[-1]
        )
        is None
    )
    assert (
        child_frame.state.incumbent_epoch == 0
        and child_frame.state.last_accepted_round == 0
    )
    imported = seeds(child_paths, child, verify=True)
    assert imported.keys() == latest.keys()
    for name in names:
        assert imported[name]["model"]["sha256"] == latest[name]["model"]["sha256"]
        assert imported[name]["weights_sha256"] == latest[name]["weights_sha256"]
