"""Focused recovery checks: no scientific workers, real time waits or downloads."""

import json
import sys
from importlib import import_module
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import continual_operator as operator
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.operator_cli import build_parser
from tests.environments.test_morpion_monitor_accounting import run_sample

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def endpoint(tmp_path: Path) -> tuple[MorpionBootstrapPaths, dict[str, Any], Path]:
    """Create a closed watchdog endpoint with matching native recovery evidence."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    paths.run_state_path.write_text('{"saved": "tree and accepted parents"}')
    paths.bootstrap_config_path.write_text('{"worker_max_seconds": 600}')
    monitor = tmp_path / "resource_monitor"
    monitor.mkdir()
    decision = {
        "reason": "maximum_worker_runtime",
        "worker_failures": [],
        "control_failure": None,
    }
    receipt = {
        "reason": "maximum_worker_runtime",
        "decision": decision,
        "shutdown_confirmed": True,
        "admission_closed": True,
        "forced_group_cleanup": False,
        "shutdown_grace_expired": False,
        "supervisor_exit_code": 143,
        "budget_elapsed_seconds": 7000.0,
    }
    path = monitor / "session_123.json"
    path.write_text(json.dumps(receipt))
    summary = {
        "status": "blocked/uncertain",
        "active": None,
        "sessions": [{"id": "close-123", "sha256": "a" * 64}],
        "last_endpoint": {
            "session": "123",
            "reason": "maximum_worker_runtime",
            "decision": decision,
        },
        "authorized_seconds": 43200,
        "consumed_seconds": 7000.0,
    }
    return paths, summary, path


@pytest.mark.fast
def test_recovery_is_bound_to_saved_state_and_budget(endpoint: Any) -> None:
    """Bind recovery authorization to the saved payload and cumulative budget."""
    paths, summary, _ = endpoint
    before = {p: p.read_bytes() for p in paths.work_dir.rglob("*") if p.is_file()}
    result = operator.validate_worker_timeout_recovery(paths, summary, "a" * 64)
    assert result["authorized_seconds"] == 43200
    assert result["consumed_seconds"] == 7000
    assert result["additional_seconds"] == 0
    assert result["effective_monitor_worker_max_seconds"] is None
    assert before == {
        p: p.read_bytes() for p in paths.work_dir.rglob("*") if p.is_file()
    }
    paths.run_state_path.write_text('{"saved": "different head"}')
    assert operator.validate_worker_timeout_recovery(paths, summary, "a" * 64) != result


@pytest.mark.fast
@pytest.mark.parametrize(
    "damage", ["stale", "active", "missing", "reason", "spent", "clock", "ready"]
)
def test_recovery_refuses_other_endpoints(endpoint: Any, damage: str) -> None:
    """Reject stale, active, unrelated or exhausted recovery predecessors."""
    paths, summary, _ = endpoint
    expected = "a" * 64
    if damage == "stale":
        expected = "b" * 64
    elif damage == "active":
        summary["active"] = {"id": "live"}
    elif damage == "missing":
        summary["sessions"] = []
    elif damage == "reason":
        summary["last_endpoint"]["reason"] = "minimum_free_disk"
    elif damage == "spent":
        summary["authorized_seconds"] = 7000
    elif damage == "clock":
        summary["consumed_seconds"] = 6999
    else:
        summary["status"] = "ready"
    with pytest.raises(ValueError):
        operator.validate_worker_timeout_recovery(paths, summary, expected)


@pytest.mark.fast
@pytest.mark.parametrize(
    "damage",
    [
        "shutdown_confirmed",
        "admission_closed",
        "forced_group_cleanup",
        "shutdown_grace_expired",
        "supervisor_exit_code",
        "worker_failures",
        "control_failure",
    ],
)
def test_recovery_refuses_uncertain_cleanup(endpoint: Any, damage: str) -> None:
    """Reject recovery when shutdown evidence does not establish clean closure."""
    paths, summary, path = endpoint
    receipt = json.loads(path.read_text())
    if damage in {"worker_failures", "control_failure"}:
        receipt["decision"][damage] = ["failure"]
        summary["last_endpoint"]["decision"] = receipt["decision"]
    elif damage == "supervisor_exit_code":
        receipt[damage] = -9
    else:
        receipt[damage] = not receipt[damage]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        operator.validate_worker_timeout_recovery(paths, summary, "a" * 64)


@pytest.mark.fast
@pytest.mark.parametrize("persistent", [False, True])
def test_recovery_uses_existing_monitor_without_rewriting_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, persistent: bool
) -> None:
    """Apply the recovery exception without rewriting the saved timeout policy."""
    policy = MorpionContinualLearningPolicy(
        max_elapsed_seconds=1200, worker_max_seconds=600, shutdown_grace_seconds=1
    )
    recovery = {"contract": "unit-recovery", "additional_seconds": 0}
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1606,
        after=1606.25,
        phase="running",
        job_start=1000,
        persistent=persistent,
        policy=policy,
        recovery=recovery,
    )
    assert result["reason"] == "supervisor_exit"
    assert result["native_decision"]["sample"]["longest_worker_seconds"] > 600
    assert result["native_decision"]["sample"]["longest_limited_worker_seconds"] == 0
    assert result["policy"]["worker_max_seconds"] == 600
    assert result["worker_timeout_recovery"] == recovery
    assert (
        json.loads(
            next((tmp_path / "resource_monitor").glob("recovery_*.json")).read_text()
        )
        == recovery
    )


@pytest.mark.fast
def test_recovery_keeps_cumulative_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop recovery at the original cumulative time limit."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1600,
        after=1600,
        phase="running",
        job_start=1000,
        consumed=300,
        policy=MorpionContinualLearningPolicy(
            max_elapsed_seconds=900, worker_max_seconds=600, shutdown_grace_seconds=1
        ),
        recovery={"additional_seconds": 0},
    )
    assert result["reason"] == "maximum_elapsed_time"
    assert result["supervisor_limit_seconds"] == 600


@pytest.mark.fast
def test_recovery_keeps_memory_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retain the memory guard while recovering a watchdog endpoint."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1606,
        after=1606,
        phase="running",
        job_start=1000,
        policy=MorpionContinualLearningPolicy(
            max_elapsed_seconds=1200, worker_max_seconds=600, shutdown_grace_seconds=1
        ),
        recovery={"additional_seconds": 0},
        resource_sample={"group_rss_mb": 9000},
    )
    assert result["reason"] == "maximum_process_group_rss"


@pytest.mark.fast
def test_recovery_keeps_worker_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retain native worker-failure detection during recovery."""
    result = run_sample(
        tmp_path,
        monkeypatch,
        before=1606,
        after=1606,
        phase="stopped",
        job_start=1000,
        policy=MorpionContinualLearningPolicy(
            max_elapsed_seconds=1200, worker_max_seconds=600, shutdown_grace_seconds=1
        ),
        recovery={"additional_seconds": 0},
    )
    assert result["reason"] == "unexpected_persistent_worker_stop"


@pytest.mark.fast
@pytest.mark.parametrize("evicted", [False, True])
def test_operator_recovery_delegates_to_launcher(
    endpoint: Any, monkeypatch: pytest.MonkeyPatch, evicted: bool
) -> None:
    """Keep the explicit recovery command bound to the existing launcher checks."""
    from chipiron.environments.morpion.bootstrap import operator_cli

    module_name = "chipiron.environments.morpion.bootstrap.launcher"
    import_module(module_name)
    if evicted:
        # Import-isolation tests can evict the cache while the package still has
        # its former module attribute. The CLI imports the current cache entry.
        package = import_module(module_name.rpartition(".")[0])
        monkeypatch.setattr(package, "launcher", package.launcher)
        monkeypatch.delitem(sys.modules, module_name)
    launcher = import_module(module_name)

    paths, _, _ = endpoint
    calls = []

    def execute(
        selected: MorpionBootstrapPaths, expected: str, *, dry_run: bool = False
    ) -> int:
        calls.append((selected.work_dir, expected, dry_run))
        return 7

    monkeypatch.setattr(launcher, "execute_worker_timeout_recovery", execute)
    result = operator_cli.main([
        "recover-worker-timeout",
        "--work-dir",
        str(paths.work_dir),
        "--expect-close",
        "a" * 64,
        "--dry-run",
    ])
    assert result == 7
    assert calls == [(paths.work_dir, "a" * 64, True)]


@pytest.mark.fast
def test_operator_exposes_explicit_recovery() -> None:
    """Expose the predecessor-bound recovery action through the public CLI."""
    args = build_parser().parse_args([
        "recover-worker-timeout",
        "--work-dir",
        "/saved/run",
        "--expect-close",
        "a" * 64,
        "--dry-run",
    ])
    assert args.dry_run and args.expect_close == "a" * 64


@pytest.mark.fast
def test_recovery_cannot_grant_time(tmp_path: Path) -> None:
    """Reject adding time through the watchdog recovery action."""
    from chipiron.environments.morpion.bootstrap.managed_sessions import (
        AdditionalTimeRequest,
    )

    with pytest.raises(ValueError, match="cannot also grant"):
        operator.run_monitored_continual_experiment(
            MorpionBootstrapPaths.from_work_dir(tmp_path),
            tmp_path / "unused",
            additional_time=AdditionalTimeRequest(3600, "unexpected", None),
            recover_worker_timeout="a" * 64,
        )


@pytest.mark.fast
@pytest.mark.parametrize("stale", [False, True])
def test_public_monitor_rechecks_recovery_under_ownership(
    endpoint: Any, monkeypatch: pytest.MonkeyPatch, stale: bool
) -> None:
    """The public entry retains source guards and rejects a raced predecessor."""
    import sys
    from contextlib import nullcontext
    from platform import python_version
    from types import SimpleNamespace

    from chipiron.environments.morpion.bootstrap import (
        execution_profile,
        generation_publication_io,
        managed_sessions,
    )
    from chipiron.environments.morpion.bootstrap.derived import cli

    paths, summary, _ = endpoint
    scientific_config = paths.bootstrap_config_path.read_bytes()
    state_bytes = paths.run_state_path.read_bytes()
    recovery = operator.validate_worker_timeout_recovery(paths, summary, "a" * 64)
    policy = MorpionContinualLearningPolicy(worker_max_seconds=600)
    config = SimpleNamespace(metadata={"continual_learning": policy.to_metadata()})
    state = SimpleNamespace(
        metadata={
            "continual_learning": {"schema_version": 1},
            managed_sessions.KEY: {"authorized_seconds": 43200},
        }
    )
    script = paths.work_dir / "supervisor.sh"
    script.write_text("# unused test supervisor\n")
    producer = {
        "python_version": python_version(),
        "torch_version": str(operator.torch.__version__),
        "revision": "same-source",
        **{
            name + "_source_sha256": "same-source"
            for name in ("anemone", "coral", "atomheart", "valanga", "parsley")
        },
    }
    monkeypatch.setattr(sys, "prefix", "/")
    monkeypatch.setattr(
        execution_profile, "require_workspace_profile", lambda *a, **k: None
    )
    monkeypatch.setattr(
        operator,
        "plan_worker_timeout_recovery",
        lambda *a: {"worker_timeout_recovery": recovery},
    )
    monkeypatch.setattr(operator, "load_bootstrap_config", lambda *a: config)
    monkeypatch.setattr(operator, "load_bootstrap_run_state", lambda *a: state)
    monkeypatch.setattr(
        operator,
        "publication_records",
        lambda *a: [{"scientific_identity": {"producer": {"identity": producer}}}],
    )
    monkeypatch.setattr(cli, "package_fingerprint", lambda *a: "same-source")
    monkeypatch.setattr(managed_sessions, "validate", lambda *a: summary)
    calls: list[str] = []

    def inspect(*args: Any) -> dict[str, Any]:
        calls.append("inspect")
        if stale and calls.count("inspect") == 2:
            paths.run_state_path.write_text('{"changed": true}')
        return summary

    monkeypatch.setattr(managed_sessions, "inspect", inspect)
    monkeypatch.setattr(
        managed_sessions,
        "recover_close_owned",
        lambda *a: calls.append("finalize-accounting"),
    )
    monkeypatch.setattr(
        generation_publication_io,
        "growth_receipt_ownership",
        lambda *a, **k: nullcontext(),
    )

    def no_grant(*args: Any) -> None:
        pytest.fail("Recovery must not request or rewrite a time grant")

    monkeypatch.setattr(managed_sessions, "admit_additional_time_owned", no_grant)

    def monitored(*args: Any, **kwargs: Any) -> Any:
        calls.append("monitor")
        assert args[2].to_metadata() == policy.to_metadata()
        assert kwargs["managed_ceiling"] == 43200
        assert kwargs["recovery"] == recovery
        return state

    monkeypatch.setattr(operator, "_run_monitored", monitored)
    if stale:
        with pytest.raises(ValueError, match="predecessor changed"):
            operator.run_monitored_continual_experiment(
                paths, script, recover_worker_timeout="a" * 64
            )
        assert "monitor" not in calls
    else:
        assert (
            operator.run_monitored_continual_experiment(
                paths, script, recover_worker_timeout="a" * 64
            )
            is state
        )
        assert calls == ["inspect", "finalize-accounting", "inspect", "monitor"]
        assert paths.run_state_path.read_bytes() == state_bytes
    assert paths.bootstrap_config_path.read_bytes() == scientific_config
