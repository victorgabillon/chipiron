"""Optional worker watchdogs retain cumulative and resource shutdown authority."""

import os
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from chipiron.environments.morpion.bootstrap import persistent_worker_state as status
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.continual_operator import (
    resource_limit_reason,
)
from chipiron.environments.morpion.bootstrap.launcher import launcher_args_from_cli
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
    policy_from_metadata,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionPipelineStageClaim,
)
from chipiron.environments.morpion.bootstrap.prepared_dataset_intent import (
    original_deadline,
)
from tests.environments.test_morpion_monitor_accounting import run_sample
from tests.environments.test_morpion_persistent_workers import _identity

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.fast
@pytest.mark.parametrize("options", [[], ["--worker-max-seconds", "none"]])
def test_fresh_cli_disables_independent_worker_timeout(options: list[str]) -> None:
    """Both omitted and explicit none persist an unambiguous uncapped policy."""
    parsed = launcher_args_from_cli([
        "--scientific",
        "--scientific-operation",
        "prepare-continuous",
        "--work-dir",
        "/unused/optional-worker-timeout",
        "--max-elapsed-seconds",
        "43200",
        *options,
    ])
    policy = parsed.continual_policy
    assert isinstance(policy, MorpionContinualLearningPolicy)
    assert policy.worker_max_seconds is None
    assert policy.job_budget_seconds == 43200
    assert policy.to_metadata()["worker_max_seconds"] is None
    assert policy_from_metadata({"continual_learning": policy.to_metadata()}) == policy


@pytest.mark.fast
def test_historical_policy_retains_timeout_and_serialized_identity() -> None:
    """A saved 600s policy is never silently upgraded to the new default."""
    old = MorpionContinualLearningPolicy(worker_max_seconds=600).to_metadata()
    loaded = policy_from_metadata({"continual_learning": old})
    assert loaded is not None
    assert loaded.worker_max_seconds == loaded.job_budget_seconds == 600
    assert loaded.to_metadata() == old
    missing = policy_from_metadata({"continual_learning": {}})
    assert missing is not None and missing.worker_max_seconds == 7200


@pytest.mark.fast
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "none"])
def test_timeout_metadata_rejects_malformed_values(value: object) -> None:
    """Only a positive integer or JSON null defines the policy."""
    with pytest.raises(ValueError, match="worker_max_seconds"):
        policy_from_metadata({"continual_learning": {"worker_max_seconds": value}})


@pytest.mark.fast
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize(
    "worker", ["growth", "dataset_worker", "training_worker", "reevaluation"]
)
def test_worker_can_cross_600_seconds_without_ending_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    persistent: bool,
    worker: str,
) -> None:
    """Exercise the monitor, including the ordinary Growth path of the real stop."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1606.0,
        after=1606.25,
        phase="running",
        job_start=1000.0,
        persistent=persistent,
        worker=worker,
        policy=MorpionContinualLearningPolicy(
            max_elapsed_seconds=900, shutdown_grace_seconds=1
        ),
    )
    assert result["reason"] == "supervisor_exit"
    decision = result["native_decision"]
    assert decision["sample"]["longest_worker_seconds"] > 600
    assert decision["sample"]["longest_limited_worker_seconds"] == 0
    assert all(not w["runtime_limited"] for w in decision["workers"])
    assert result["usage_samples"][0]["reason"] == "running"


@pytest.mark.fast
@pytest.mark.parametrize("persistent", [False, True])
def test_optional_watchdog_preserves_prior_consumption_and_total_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, persistent: bool
) -> None:
    """300s already spent plus 600s now exhausts 900s without a new allowance."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1600.0,
        after=1600.0,
        consumed=300.0,
        phase="running",
        job_start=1000.0,
        persistent=persistent,
        policy=MorpionContinualLearningPolicy(
            max_elapsed_seconds=900, shutdown_grace_seconds=1
        ),
    )
    assert result["reason"] == "maximum_elapsed_time"
    assert result["native_decision"]["budget_elapsed_seconds"] == 900
    assert result["supervisor_limit_seconds"] == 600
    assert result["shutdown_confirmed"] and result["admission_closed"]


@pytest.mark.fast
@pytest.mark.parametrize(
    ("metric", "value", "expected"),
    [
        ("available_ram_mb", 0, "minimum_available_ram"),
        ("free_disk_mb", 0, "minimum_free_disk"),
        ("group_rss_mb", 100000, "maximum_process_group_rss"),
        ("workspace_mb", 100000, "maximum_workspace_disk"),
        ("scratch_mb", 100000, "maximum_scratch_disk"),
    ],
)
def test_resource_limits_still_stop_an_uncapped_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric: str,
    value: float,
    expected: str,
) -> None:
    """The actual monitor still closes admission and confirms shutdown on pressure."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1606.0,
        after=1606.25,
        phase="running",
        job_start=1000.0,
        policy=MorpionContinualLearningPolicy(
            max_elapsed_seconds=900, shutdown_grace_seconds=1
        ),
        resource_sample={metric: value},
    )
    assert result["reason"] == expected
    assert result["shutdown_confirmed"] and result["admission_closed"]


@pytest.mark.fast
def test_explicit_worker_cap_and_managed_ceiling_remain_authoritative() -> None:
    """Optional worker policy neither hides explicit timeouts nor changes grants."""
    policy = MorpionContinualLearningPolicy(max_elapsed_seconds=900)
    sample = {
        "available_ram_mb": 100000,
        "free_disk_mb": 100000,
        "group_rss_mb": 1,
        "workspace_mb": 1,
        "scratch_mb": 1,
        "longest_worker_seconds": 601,
    }
    assert resource_limit_reason(policy, sample, 700) is None
    assert (
        resource_limit_reason(replace(policy, worker_max_seconds=600), sample, 700)
        == "maximum_worker_runtime"
    )
    assert (
        resource_limit_reason(policy, sample, 1200, elapsed_ceiling_seconds=1200)
        == "maximum_elapsed_time"
    )


@pytest.mark.fast
@pytest.mark.parametrize("claim_seconds", [800, 1200])
@pytest.mark.parametrize("stage", ["dataset", "training"])
def test_uncapped_job_keeps_original_finite_claim_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    claim_seconds: int,
    stage: str,
) -> None:
    """Preparation and training can exceed 600s but cannot reset or outrun claims."""
    clock = [1000.0]
    monkeypatch.setattr(status.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(status.time, "time", lambda: 10000.0 + clock[0] - 1000.0)
    monkeypatch.setattr(status, "monitored_identity", _identity)
    ticks = int(_identity()["start_ticks"]) / os.sysconf("SC_CLK_TCK")
    monkeypatch.setattr(status.time, "clock_gettime", lambda _kind: ticks + 10)
    state = status.WorkerJobState(tmp_path, stage + "_worker")
    state.update("running", job_started_monotonic_s=1000.0)
    claim = MorpionPipelineStageClaim(
        generation=2,
        stage=stage,
        claim_id="original-dispatch",
        claimed_at_utc=datetime.fromtimestamp(10000, UTC).isoformat(),
        expires_at_utc=datetime.fromtimestamp(10000 + claim_seconds, UTC).isoformat(),
    )
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    policy = MorpionContinualLearningPolicy(max_elapsed_seconds=900)
    duration = min(claim_seconds, 900)
    try:
        clock[0] = 1601.0
        end, wall_end = original_deadline(
            paths, policy.job_budget_seconds, claim, _identity()
        )
        assert end == 1000 + duration and wall_end == 10000 + duration
        clock[0] = end
        with pytest.raises(
            ValueError, match="Original Dataset job allowance exhausted"
        ):
            original_deadline(paths, policy.job_budget_seconds, claim, _identity())
    finally:
        state.close()

