"""Growth age stays measurable while only its authenticated job cap is optional."""

import json
import os
import signal
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from chipiron.environments.morpion.bootstrap import (
    persistent_worker_state as status,
)
from chipiron.environments.morpion.bootstrap import runtime_performance
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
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


def policy(*, limited: bool = False) -> MorpionContinualLearningPolicy:
    """Keep the intended overall and other-worker budgets distinct."""
    return MorpionContinualLearningPolicy(
        max_elapsed_seconds=900,
        worker_max_seconds=300,
        limit_growth_job_runtime=limited,
        shutdown_grace_seconds=1,
    )


@pytest.mark.fast
def test_growth_policy_is_explicit_and_roundtrips() -> None:
    """Historical defaults stay capped; fresh CLI/metadata can opt out for Growth."""
    default = MorpionContinualLearningPolicy()
    assert default.limit_growth_job_runtime
    assert "limit_growth_job_runtime" not in default.to_metadata()
    assert (
        policy_from_metadata({"continual_learning": default.to_metadata()}) == default
    )
    configured = policy()
    assert configured.to_metadata()["limit_growth_job_runtime"] is False
    assert (
        policy_from_metadata({"continual_learning": configured.to_metadata()})
        == configured
    )
    cli = [
        "--scientific",
        "--scientific-operation",
        "prepare-continuous",
        "--work-dir",
        "/unused/fresh-growth-policy",
        "--max-elapsed-seconds",
        "900",
        "--worker-max-seconds",
        "300",
    ]
    assert launcher_args_from_cli(cli).continual_policy.limit_growth_job_runtime
    parsed = launcher_args_from_cli([*cli, "--no-limit-growth-job-runtime"])
    assert not parsed.continual_policy.limit_growth_job_runtime
    assert parsed.continual_policy.worker_max_seconds == 300
    assert parsed.continual_policy.max_elapsed_seconds == 900


@pytest.mark.fast
@pytest.mark.parametrize("value", [None, 0, 1, "false"])
def test_growth_policy_rejects_nonboolean_metadata(value: object) -> None:
    """Malformed input must not acquire an exemption through truthiness."""
    with pytest.raises(ValueError, match="limit_growth_job_runtime must be boolean"):
        policy_from_metadata({
            "continual_learning": {"limit_growth_job_runtime": value}
        })


@pytest.mark.fast
@pytest.mark.parametrize("phase", ["running", "cleanup"])
@pytest.mark.parametrize(
    ("worker", "limited", "expected"),
    [
        ("growth", False, "supervisor_exit"),
        ("growth", True, "maximum_worker_runtime"),
        ("dataset_worker", False, "maximum_worker_runtime"),
        ("training_worker", False, "maximum_worker_runtime"),
        ("reevaluation", False, "maximum_worker_runtime"),
    ],
)
def test_only_verified_growth_can_cross_300_seconds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    worker: str,
    limited: bool,
    expected: str,
) -> None:
    """The real monitor/native status reader keeps actual age and bounded age apart."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1300.0,
        after=1300.25,
        phase=phase,
        job_start=1000.0,
        policy=policy(limited=limited),
        worker=worker,
    )
    assert result["reason"] == expected
    decision = result["native_decision"]
    assert decision["sample"]["longest_worker_seconds"] == pytest.approx(300.25)
    bounded = limited or worker != "growth"
    assert decision["sample"]["longest_limited_worker_seconds"] == pytest.approx(
        300.25 if bounded else 0
    )
    observed = decision["workers"][0]
    assert observed["accounted_job_age_s"] == pytest.approx(300.25)
    assert observed["runtime_limited"] is bounded
    assert result["policy"]["worker_max_seconds"] == 300
    if bounded:
        assert decision["triggering_worker_pid"] == os.getpid()
    else:
        assert result["usage_samples"][0]["reason"] == "running"


@pytest.mark.fast
def test_growth_keeps_running_until_global_900_second_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One monitor session observes 301s, 600s then stops at 900s without resetting age."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1301.0,
        phase="running",
        job_start=1000.0,
        policy=policy(),
        later_samples=(1600.0, 1900.0),
    )
    assert [
        (sample["elapsed_seconds"], sample["reason"])
        for sample in result["usage_samples"][:3]
    ] == [(301.0, "running"), (600.0, "running"), (900.0, "maximum_elapsed_time")]
    decision = result["native_decision"]
    assert result["reason"] == decision["reason"] == "maximum_elapsed_time"
    assert decision["budget_elapsed_seconds"] == 900
    assert decision["workers"][0]["accounted_job_age_s"] == 900
    assert decision["sample"]["longest_worker_seconds"] == 900
    assert decision["sample"]["longest_limited_worker_seconds"] == 0
    assert result["supervisor_limit_seconds"] == 900
    assert result["shutdown_confirmed"] and result["admission_closed"]


@pytest.mark.fast
@pytest.mark.parametrize(
    "worker", ["dataset_worker", "training_worker", "reevaluation"]
)
def test_long_growth_does_not_mask_another_workers_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, worker: str
) -> None:
    """A 600s Growth cannot hide or be blamed for a different worker's 301s overrun."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1600.0,
        after=1600.25,
        phase="running",
        job_start=1000.0,
        policy=policy(),
        additional_worker=worker,
    )
    decision = result["native_decision"]
    assert result["reason"] == decision["reason"] == "maximum_worker_runtime"
    assert decision["sample"]["longest_worker_seconds"] == pytest.approx(600.25)
    assert decision["sample"]["longest_limited_worker_seconds"] == pytest.approx(301.25)
    assert decision["triggering_worker_pid"] == os.getppid()
    assert len(decision["workers"]) == 2
    assert [w["runtime_limited"] for w in decision["workers"]] == [False, True]


@pytest.mark.fast
@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "start_ticks",
        "monitor_ticks",
        "worker",
        "stale_idle",
        "command_stage",
    ],
)
def test_invalid_growth_identity_keeps_the_fallback_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """The actual status parser refuses exemptions for absent/recycled/invalid evidence."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1600.0,
        after=1600.25,
        phase="running",
        job_start=1000.0,
        policy=policy(),
        status_damage=damage,
    )
    decision = result["native_decision"]
    assert result["reason"] == "maximum_worker_runtime"
    assert decision["triggering_worker_pid"] == os.getpid()
    assert decision["workers"][0]["status"] is None
    assert decision["workers"][0]["runtime_limited"]


@pytest.mark.fast
def test_nonpersistent_growth_keeps_its_process_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command-line stage alone cannot opt an unregistered process out of the cap."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1600.0,
        after=1600.25,
        phase="running",
        job_start=1000.0,
        policy=policy(),
        persistent=False,
    )
    assert result["reason"] == "maximum_worker_runtime"
    assert result["native_decision"]["triggering_worker_pid"] == os.getpid()
    assert not result["native_decision"]["workers"]


@pytest.mark.fast
@pytest.mark.parametrize(
    ("metric", "value", "expected"),
    [
        ("available_ram_mb", 0, "minimum_available_ram"),
        ("free_disk_mb", 0, "minimum_free_disk"),
        ("group_rss_mb", 8193, "maximum_process_group_rss"),
        ("workspace_mb", 32769, "maximum_workspace_disk"),
        ("scratch_mb", 4097, "maximum_scratch_disk"),
    ],
)
def test_growth_age_optout_preserves_resource_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    metric: str,
    value: float,
    expected: str,
) -> None:
    """A running exempt Growth still stops at the original memory and disk limits."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1301.0,
        after=1301.0,
        phase="running",
        job_start=1000.0,
        policy=policy(),
        resource_sample={metric: value},
    )
    assert result["reason"] == expected
    assert result["native_decision"]["workers"][0]["accounted_job_age_s"] == 301


@pytest.mark.fast
@pytest.mark.parametrize(
    ("interrupt", "phase", "stop_signal", "expected"),
    [
        (True, "running", signal.SIGINT, "operator_SIGINT"),
        (True, "running", signal.SIGTERM, "operator_SIGTERM"),
        (False, "stopped", signal.SIGINT, "unexpected_persistent_worker_stop"),
    ],
)
def test_manual_stop_and_worker_failure_remain_effective(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interrupt: bool,
    phase: str,
    stop_signal: signal.Signals,
    expected: str,
) -> None:
    """Exemption changes only runtime enforcement, not cancellation or failure priority."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1301.0,
        after=1301.0,
        phase=phase,
        job_start=1000.0,
        policy=policy(),
        interrupt=interrupt,
        interrupt_signal=stop_signal,
    )
    assert result["reason"] == expected
    assert result["shutdown_confirmed"] and result["admission_closed"]


@pytest.mark.fast
def test_global_shutdown_still_kills_a_stuck_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The existing grace and process-group kill survive an unbounded Growth job."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1900.0,
        after=1900.0,
        phase="running",
        job_start=1000.0,
        policy=policy(),
        fail_shutdown=True,
    )
    assert result["reason"] == "maximum_elapsed_time"
    assert result["forced_signals"] == [(os.getpgid(os.getpid()), signal.SIGKILL)]
    assert result["shutdown_grace_expired"]


@pytest.mark.fast
def test_each_growth_job_duration_is_retained_without_clamping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing per-job observations retain 401.25s and 17.5s, not a capped age."""
    clock = [1000.0]
    monkeypatch.setattr(runtime_performance.time, "perf_counter", lambda: clock[0])
    # Existing collision-free fixture identity gives distinct slots for jobs 1/2.
    monkeypatch.setattr(
        runtime_performance, "process_identity", lambda: "worker-observation-test"
    )
    for job, duration in ((1, 401.25), (2, 17.5)):
        observation = runtime_performance.WorkerObservation(
            tmp_path, "growth", job_id=job
        )
        clock[0] += duration
        observation.finish(0)
    records = [
        json.loads(path.read_text())
        for path in (tmp_path / "pipeline/performance/runtime").glob(
            "worker-growth-*.json"
        )
    ]
    assert {record["job_id"]: record["elapsed_s"] for record in records} == {
        1: 401.25,
        2: 17.5,
    }
    assert all(record["evidence_status"] == "completed" for record in records)


@pytest.mark.fast
@pytest.mark.parametrize("stage", ["dataset", "training"])
def test_original_other_worker_deadline_is_not_extended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """The native Dataset/Training clock still expires at original dispatch + 300s."""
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
        expires_at_utc=datetime.fromtimestamp(10600, UTC).isoformat(),
    )
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    try:
        clock[0] = 1299.5
        end, wall_end = original_deadline(
            paths, policy().worker_max_seconds, claim, _identity()
        )
        assert end == 1300 and wall_end == 10300
        clock[0] = 1300
        with pytest.raises(
            ValueError, match="Original Dataset job allowance exhausted"
        ):
            original_deadline(paths, policy().worker_max_seconds, claim, _identity())
    finally:
        state.close()
