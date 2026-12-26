"""Exact continuity across installed releases and closed previous-boot receipts."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from chipiron.environments.morpion.bootstrap import fork_upgrade, managed_sessions
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    read_object,
)
from chipiron.environments.morpion.bootstrap.prediction_lineage import PredictionOrigin
from chipiron.environments.morpion.bootstrap.prediction_origin_publication import (
    _compact,
)
from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    GrowthPredictionOrigins,
)


@pytest.mark.parametrize("changed", ["host", "pid_namespace", "boot"])
def test_unclosed_scope_never_crosses_machine_or_boot(
    monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    """Only a finalized shutdown may cross a boot, never a host or namespace."""
    identity = managed_sessions._local_identity()
    previous = {**identity, changed: "different"}
    monkeypatch.setattr(managed_sessions, "_local_identity", lambda: identity)
    with pytest.raises(ValueError):
        managed_sessions._same_scope(previous)
    if changed != "boot":
        with pytest.raises(ValueError):
            managed_sessions._same_scope(previous, closed=True)


def test_reboot_does_not_confuse_old_pids_with_current_processes() -> None:
    """Reused process IDs are harmless only when native shutdown was confirmed."""
    identity = managed_sessions._local_identity()
    previous = {**identity, "boot": "00000000-0000-0000-0000-000000000001"}
    receipt = {
        "shutdown_confirmed": True,
        "forced_group_cleanup": False,
        "shutdown_grace_expired": False,
        "supervisor_exit_code": 0,
        "decision": {"worker_failures": [], "control_failure": None},
        "managed_owned_groups": [os.getpgrp()],
    }
    # This very live PID and group must not be interpreted in the old boot.
    managed_sessions._quiescent({"owner": previous}, receipt)
    for field in (
        "shutdown_confirmed",
        "forced_group_cleanup",
        "shutdown_grace_expired",
    ):
        damaged = {**receipt, field: not receipt[field]}
        with pytest.raises(ValueError):
            managed_sessions._quiescent({"owner": previous}, damaged)
    with pytest.raises(ValueError):
        managed_sessions._quiescent({"owner": previous}, receipt, closing=True)


@pytest.mark.parametrize(
    "same_boot, damaged", [(False, False), (True, False), (False, True)]
)
def test_closed_native_clocks_remain_in_their_original_boot(
    monkeypatch: pytest.MonkeyPatch, same_boot: bool, damaged: bool
) -> None:
    """Keep old interval arithmetic; reject future clocks within the same boot."""
    from types import SimpleNamespace

    identity = managed_sessions._local_identity()
    launch = {
        "owner": {
            **identity,
            "boot": identity["boot"]
            if same_boot
            else "00000000-0000-0000-0000-000000000001",
        },
        "started_monotonic_s": 100.0,
        "consumed_seconds": 7.0,
        "enrollment_id": "test",
        "authorized_seconds": 20,
    }
    reference = {"id": "launch-123", "sha256": "bound"}
    link = {"enrollment_id": "test", "authorized_seconds": 20, "launch": reference}
    decision = {
        "monotonic_s": 105.0,
        "budget_elapsed_seconds": 12.0 if not damaged else 13.0,
        "reason": "maximum_elapsed_time",
        "managed_session": link,
        "worker_failures": [],
        "control_failure": None,
    }
    receipt = {
        "decision": decision,
        "budget_elapsed_seconds": 14.0,
        "reason": "maximum_elapsed_time",
        "managed_session": link,
        "shutdown_confirmed": True,
        "forced_group_cleanup": False,
        "shutdown_grace_expired": False,
        "supervisor_exit_code": 0,
    }
    close = {
        "native_session": "123",
        "validated": True,
        "launch": reference,
        "consumed_seconds": 14.0,
        "reason": "maximum_elapsed_time",
        "native_sha256": {"session": "bound", "decision": "bound"},
        "usage": {"managed_session": link},
    }
    reader = SimpleNamespace(
        digest=lambda _: "bound",
        read=lambda p: receipt if p.name.startswith("session_") else decision,
    )
    monkeypatch.setattr(managed_sessions, "_read", lambda *_: launch)
    monkeypatch.setattr(managed_sessions.time, "monotonic", lambda: 10.0)
    paths = SimpleNamespace(work_dir=Path("/synthetic-unit-fixture"))
    if same_boot or damaged:
        with pytest.raises(ValueError):
            managed_sessions._native(paths, close, reader)
    else:
        assert managed_sessions._native(paths, close, reader) == (receipt, decision)


@pytest.mark.parametrize(
    "damage", [None, "version", "api", "codec", "dependency", "extra"]
)
@pytest.mark.parametrize("recorded_version", ["0.6.0", "0.7.0", "0.8.0", "0.9.0"])
def test_upgrade_decoder_contract_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
    damage: str | None,
    recorded_version: str,
) -> None:
    """A version transition never authorizes an unknown decoder or dependency."""
    from chipiron.environments.morpion.bootstrap import sharded_training_v2

    current: dict[str, Any] = {
        "identity": {"revision": "a" * 64},
        "packages": {"algorhino-anemone": "0.9.0", "atomheart": "0.3.2"},
        "api_sha256": {"decoder": "b" * 64},
        "state_ref_contract": "fixed-codec",
    }
    old = copy.deepcopy(current)
    old["packages"]["algorhino-anemone"] = recorded_version
    if damage == "version":
        old["packages"]["algorhino-anemone"] = "0.5.0"
    elif damage == "api":
        old["api_sha256"]["decoder"] = "c" * 64
    elif damage == "codec":
        old["state_ref_contract"] = "unknown"
    elif damage == "dependency":
        old["packages"]["atomheart"] = "0.4.0"
    elif damage == "extra":
        old["invented_contract"] = True
    monkeypatch.setattr(sharded_training_v2, "_producer", lambda _: current)
    if damage is None:
        fork_upgrade.compatible_producer(old)
    else:
        with pytest.raises(ValueError, match="Unsupported upgrade"):
            fork_upgrade.compatible_producer(old)


def test_imported_birth_is_not_relabelled_as_local_genesis() -> None:
    """Retain the original generation-63 event in explicit local assignments."""
    origin = PredictionOrigin(
        kind="growth_birth",
        evaluator_sha256="a" * 64,
        producer_sha256="b" * 64,
        config_sha256="c" * 64,
        numeric_recipe_sha256="d" * 64,
        evidence_sha256="e" * 64,
    )
    tracker = GrowthPredictionOrigins(
        generation=1,
        creation={"7": 1},
        current={"7": origin},
        evidence={origin.evidence_sha256: {"generation": 63}},
        imported_origins=frozenset({origin.evidence_sha256}),
    )
    lineage = _compact(tracker, "0" * 64)
    assert lineage.default is None and lineage.births == ()
    assert lineage.overrides == (("7", 0),) and lineage.origins == (origin,)
    lineage.validate(
        checkpoint_sha256="0" * 64,
        creation_generations=tracker.creation,
        estimate_node_ids=frozenset({"7"}),
        qualified_origins=frozenset({origin}),
    )


def _command(
    command: list[str], cwd: Path, *, expected: int = 0
) -> subprocess.CompletedProcess[str]:
    """Execute a bounded fixture process with only the test helpers on PYTHONPATH."""
    env = {**os.environ, "PYTHONPATH": str(cwd), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        command, cwd=cwd, env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == expected, result.stdout + result.stderr
    return result


@pytest.mark.integration
def test_installed_060_to_070_enforces_dependency_boundary(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> None:
    """Keep supported recovery intact; explicitly refuse the unsupported Coral pair."""
    from importlib.metadata import version

    import coral

    from chipiron.environments.morpion.bootstrap import training_publication as training
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.derived.cli import package_fingerprint
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        artifact_digest,
        publication_records,
        validate_capsule,
    )
    from chipiron.environments.morpion.bootstrap.run_state import (
        load_bootstrap_run_state,
    )
    from chipiron.environments.morpion.bootstrap.sharded_training_v2 import _producer
    from tests.environments.test_morpion_fork import hashes, script
    from tests.environments.test_morpion_fork_contracts import invoke

    baseline = os.environ.get("MORPION_UPGRADE_BASELINE_PYTHON")
    if baseline is None:
        pytest.skip(
            "Cross-release acceptance requires the retained Anemone 0.6 runtime"
        )
    repository = Path(__file__).resolve().parents[2]
    parent, child = tmp_path / "parent", tmp_path / "child"
    before_signature, after_signature = (
        tmp_path / "before.json",
        tmp_path / "after.json",
    )
    _command(
        [
            baseline,
            "-B",
            "-m",
            "tests.environments.upgrade_workload",
            "parent",
            str(parent),
            str(before_signature),
        ],
        repository,
    )
    state = load_bootstrap_run_state(parent / "run_state.json")
    head = publication_records(state.metadata)[-1]
    recorded = validate_capsule(parent, head)["scientific_identity"]["producer"]
    current = _producer(recorded["identity"])
    assert recorded["packages"]["algorhino-anemone"] == "0.6.0"
    assert current["packages"]["algorhino-anemone"] == "0.9.0"
    before = hashes(parent)
    command = [
        sys.executable,
        "-B",
        "-m",
        "chipiron.environments.morpion.bootstrap.operator_cli",
        "fork",
        "--from",
        str(parent),
        "--to",
        str(child),
        "--max-elapsed-seconds",
        "300",
        "--max-tree-nodes",
        "10000",
        "--upgrade-code",
    ]
    # The native producer binds Coral source bytes, not its distribution version.
    # The unchanged baseline interpreter reports version + fingerprint separately.
    source_coral = read_object(before_signature)["coral_runtime"]
    target_coral = {
        "version": version("algorhino-coral"),
        "source_sha256": package_fingerprint(Path(coral.__file__).parent),
    }
    assert source_coral["source_sha256"] == recorded["identity"]["coral_source_sha256"]
    boundary = {
        "source_producer": recorded,
        "target_packages": current["packages"],
        "source_coral_runtime": source_coral,
        "target_coral_runtime": target_coral,
    }
    if source_coral != target_coral:
        assert (source_coral["version"], target_coral["version"]) == ("0.2.0", "0.2.1")
        # Refuse this precise dependency difference, not another broken contract.
        assert {k: v for k, v in recorded.items() if k != "packages"} == {
            k: v for k, v in current.items() if k != "packages"
        }
        permitted = {"algorhino-anemone"}
        assert {
            k: v for k, v in recorded["packages"].items() if k not in permitted
        } == {k: v for k, v in current["packages"].items() if k not in permitted}
        assert (
            recorded["identity"]["coral_source_sha256"] != target_coral["source_sha256"]
        )
        refusal = "Installed coral source differs."
        for arguments in ([*command, "--dry-run"], command):
            result = _command(arguments, repository, expected=2)
            assert result.stderr.strip() == refusal
            assert not child.exists() and hashes(parent) == before
            assert not tuple(tmp_path.glob(".child.fork-*"))
        outcome = "unsupported_coral_020_to_021_refused"
        request.node.user_properties.append(("coral_acceptance", outcome))
        (tmp_path / "coral-acceptance.json").write_text(
            json.dumps(
                {
                    **boundary,
                    "outcome": outcome,
                    "parent_unchanged": True,
                    "accepted_child": False,
                },
                indent=2,
            )
            + "\n"
        )
        return
    preview = json.loads(_command([*command, "--dry-run"], repository).stdout)
    assert not child.exists() and hashes(parent) == before
    _command([*command, "--expect-plan", preview["plan_sha256"]], repository)
    _command(
        [
            sys.executable,
            "-B",
            "-m",
            "tests.environments.upgrade_workload",
            "inspect",
            str(child),
            str(after_signature),
        ],
        repository,
    )
    before_state = read_object(before_signature)
    # Anemone 0.6 has no allocation RNG; 0.7 serializes its absence as null.
    # Add only that known default to the old signature, then compare everything.
    assert "allocation_rng_state" not in before_state["search"][1]
    before_state["search"][1]["allocation_rng_state"] = None
    assert before_state == read_object(after_signature)
    assert hashes(parent) == before
    origin = read_object(child / "genesis/fork/origin.json")
    assert len(origin["candidate_seeds"]) == 2
    assert (
        preview["parent"]["parents"][origin["incumbent"]["name"]]["generation"]
        > origin["incumbent"]["generation"]
    )
    for name, seed in origin["candidate_seeds"].items():
        assert seed is not None
        original = parent / preview["parent"]["parents"][name]["model"]["path"]
        assert artifact_digest(original) == artifact_digest(
            child / seed["model"]["path"]
        )
    # No later read/training may depend on the original experiment's location.
    parent.rename(tmp_path / "retained-parent")
    invoke(child, script(child, "child"))
    advanced = load_bootstrap_run_state(child / "run_state.json")
    accepted = [
        r for r in publication_records(advanced.metadata) if training.ACCEPTED in r
    ]
    assert len(accepted) == 2 and advanced.generation > 1
    proposal = training._proposal(
        MorpionBootstrapPaths.from_work_dir(child), accepted[0][training.ACCEPTED]
    )
    assert all(
        p["kind"] == "fork_seed" for p in proposal["admission"]["parents"].values()
    )
    for name, model in proposal["models"].items():
        continued = read_object(child / model["path"] / "morpion_manifest.json")[
            "metadata"
        ]["continuation"]
        initial = read_object(
            child
            / origin["candidate_seeds"][name]["model"]["path"]
            / "morpion_manifest.json"
        )["metadata"]["continuation"]
        assert (
            continued["loaded_previous_weights"] and continued["optimizer_state_loaded"]
        )
        assert continued["starting_weights_sha256"] == initial["final_weights_sha256"]
        assert (
            continued["starting_optimizer_step_count"]
            == initial["final_optimizer_step_count"]
        )
    assert hashes(tmp_path / "retained-parent") == before
    # A subsequent upgrade has a bounded, independently retained ancestry too.
    grandchild = tmp_path / "grandchild"
    again = [
        sys.executable,
        "-B",
        "-m",
        "chipiron.environments.morpion.bootstrap.operator_cli",
        "fork",
        "--from",
        str(child),
        "--to",
        str(grandchild),
        "--max-elapsed-seconds",
        "300",
        "--max-tree-nodes",
        "12000",
        "--upgrade-code",
    ]
    next_plan = json.loads(_command([*again, "--dry-run"], repository).stdout)
    _command([*again, "--expect-plan", next_plan["plan_sha256"]], repository)
    _command(
        [
            sys.executable,
            "-B",
            "-m",
            "tests.environments.upgrade_workload",
            "inspect",
            str(child),
            str(before_signature),
        ],
        repository,
    )
    _command(
        [
            sys.executable,
            "-B",
            "-m",
            "tests.environments.upgrade_workload",
            "inspect",
            str(grandchild),
            str(after_signature),
        ],
        repository,
    )
    assert read_object(before_signature) == read_object(after_signature)
    ref = read_object(grandchild / "bootstrap_config.json")["metadata"][
        "fork_origin_v1"
    ]
    proof = grandchild / "genesis/fork/evidence/run_state.json"
    proof.write_bytes(proof.read_bytes() + b" ")
    with pytest.raises(ValueError, match="authority changed"):
        fork_upgrade.imported_source(grandchild, ref)
    outcome = "same_coral_anemone_060_to_070_preserved"
    request.node.user_properties.append(("coral_acceptance", outcome))
    (tmp_path / "coral-acceptance.json").write_text(
        json.dumps(
            {
                **boundary,
                "outcome": outcome,
                "parent_unchanged": True,
                "accepted_child": True,
            },
            indent=2,
        )
        + "\n"
    )
