"""Cached native accounting never becomes implicit recovery permission."""

import json
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap.dashboard import recovery_evidence
from chipiron.environments.morpion.bootstrap.dashboard.performance_evidence import (
    EvidenceReader,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


def _write(root: Path, name: str, value: dict[str, Any]) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, ...]:
    """Supply named metadata and count native validation boundaries."""
    managed = {
        "active": {"id": "launch-123", "sha256": "sealed"},
        "authorized_seconds": 36000,
    }
    state = {"metadata": {"managed_sessions_v1": managed}}
    config = {"metadata": {"managed_sessions_v1": "fixture"}}
    for name, value in {
        "run_state.json": state,
        "bootstrap_config.json": config,
        "pipeline/live_checkpoint_v1/live.json": {"phase": "FAILED"},
        "resource_monitor/usage.json": {"elapsed_seconds": 32944.303433814996},
        "resource_monitor/decision_123.json": {"reason": "persistent_worker_failed"},
        "resource_monitor/session_123.json": {
            "budget_elapsed_seconds": 32944.303433814996
        },
        "resource_monitor/managed_v1/objects/launch-123/record.json": {
            "native_session": "123"
        },
    }.items():
        _write(tmp_path, name, value)
    calls = {"validate": 0, "native": 0}

    def validate(*_args: Any) -> dict[str, Any]:
        calls["validate"] += 1
        return managed

    def native(*_args: Any) -> dict[str, Any]:
        calls["native"] += 1
        return {"data": managed, "close": {"consumed_seconds": 32944.303433814996}}

    monkeypatch.setattr(recovery_evidence, "bootstrap_config_from_dict", lambda x: x)
    monkeypatch.setattr(recovery_evidence, "_run_state_from_dict", lambda x: x)
    monkeypatch.setattr(recovery_evidence.managed_sessions, "validate", validate)
    monkeypatch.setattr(
        recovery_evidence.managed_sessions, "failed_live_endpoint", native
    )
    return EvidenceReader(tmp_path, []), config, calls


def test_unchanged_credit_revalidates_seals_without_repeating_process_scan(
    evidence: tuple[Any, ...],
) -> None:
    """Reuse a proven endpoint only after independently checking sealed references."""
    reader, config, calls = evidence
    first = recovery_evidence.load_recovery_credit(reader, config)
    second = recovery_evidence.load_recovery_credit(reader, config, previous=first)
    assert first["status"] == second["status"] == "authenticated"
    assert second["remaining_cap_seconds"] == 3055
    assert second["remaining_seconds"] == pytest.approx(3055.6965661850045)
    assert second["reused"] is True
    assert calls == {"validate": 2, "native": 1}
    assert "not recovery or launch permission" in second["reason"]


@pytest.mark.parametrize(
    "name",
    [
        "pipeline/live_checkpoint_v1/live.json",
        "resource_monitor/usage.json",
        "resource_monitor/decision_123.json",
        "resource_monitor/session_123.json",
        "resource_monitor/managed_v1/objects/launch-123/record.json",
    ],
)
def test_changed_named_evidence_requires_fresh_native_proof(
    evidence: tuple[Any, ...], name: str
) -> None:
    """Even a byte-only receipt change invalidates the process-proof cache."""
    reader, config, calls = evidence
    first = recovery_evidence.load_recovery_credit(reader, config)
    path = reader.root / name
    path.write_bytes(path.read_bytes() + b"\n")
    second = recovery_evidence.load_recovery_credit(reader, config, previous=first)
    assert second["status"] == "authenticated"
    assert second["reused"] is False
    assert first["evidence_key"] != second["evidence_key"]
    assert calls == {"validate": 2, "native": 2}


@pytest.mark.parametrize(
    "refusal",
    ["sealed", "native", "root_changed", "config_changed", "missing", "during_proof"],
)
def test_refusal_withholds_credit_instead_of_zero(
    evidence: tuple[Any, ...], monkeypatch: pytest.MonkeyPatch, refusal: str
) -> None:
    """Uncertainty and concurrent root replacement never become zero remaining time."""
    reader, config, _calls = evidence
    first = recovery_evidence.load_recovery_credit(reader, config)

    def refuse(*_args: Any) -> None:
        message = "Uncertain native evidence"
        raise ValueError(message)

    if refusal == "sealed":
        monkeypatch.setattr(recovery_evidence.managed_sessions, "validate", refuse)
    elif refusal == "native":
        monkeypatch.setattr(
            recovery_evidence.managed_sessions, "failed_live_endpoint", refuse
        )
        first = None
    elif refusal in {"root_changed", "config_changed"}:
        _write(
            reader.root,
            "run_state.json" if refusal == "root_changed" else "bootstrap_config.json",
            {"changed": True},
        )
    elif refusal == "missing":
        (reader.root / "resource_monitor/session_123.json").unlink()
    else:
        native = recovery_evidence.managed_sessions.failed_live_endpoint

        def mutate(*args: Any) -> dict[str, Any]:
            value = native(*args)
            _write(reader.root, "run_state.json", {"changed": True})
            return value

        monkeypatch.setattr(
            recovery_evidence.managed_sessions, "failed_live_endpoint", mutate
        )
        first = None
    result = recovery_evidence.load_recovery_credit(reader, config, previous=first)
    assert result["status"] == "unknown"
    assert result["remaining_seconds"] is None
    assert result["remaining_cap_seconds"] is None
    assert result["evidence_key"] is None
