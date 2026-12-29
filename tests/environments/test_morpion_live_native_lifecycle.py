"""Installed native four-worker live acceptance; intentionally owner-run and bounded.

Uses the existing operator CLI and cluster script, not a fixture supervisor. The
actual learned candidate must win its actual common-population comparison before
this witness pauses; no inference, loss, activation or process identity is mocked.
"""

import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    live_recovery,
    live_state,
    managed_sessions,
)
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import (
    MorpionBootstrapRolloutConfig,
    MorpionBootstrapSearchConfig,
    load_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.continual_operator import (
    prepare_continual_experiment,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import Policy
from chipiron.environments.morpion.bootstrap.continuous_publication import (
    KEY as CONTINUOUS_KEY,
)
from chipiron.environments.morpion.bootstrap.evaluator_config import (
    MorpionEvaluatorsConfig,
    MorpionEvaluatorSpec,
)
from chipiron.environments.morpion.bootstrap.execution_profile import (
    bootstrap_execution,
)
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.test_morpion_representative_sampling import (
    policy as sampling_policy,
)

MODULE = "chipiron.environments.morpion.bootstrap.operator_cli"
TOTAL_SECONDS = 120
# This includes draining four workers plus constructing and syncing the full cut.
# Ten seconds expires under two-core contention; keep the original total credit.
CHECKPOINT_RESERVE_SECONDS = 30


def _completed_termination(value: dict[str, Any]) -> bool:
    """Recognize a complete cut, never a transient or merely requested pause."""
    barrier = value.get("barrier")
    return (
        value["phase"] == "PAUSED"
        and value.get("failure") is None
        and isinstance(barrier, dict)
        and barrier["reason"] == "termination"
        and barrier["requested"]
        <= value.get("last_cut_completed", float("-inf"))
        < barrier["deadline"]
        and set(value["workers"]) == live_state.ROLES
        and all(
            worker["parked"] == barrier["id"] and worker["job"] is None
            for worker in value["workers"].values()
        )
    )


def _resumed(value: dict[str, Any], first_incarnation: str) -> bool:
    """Observe resume even when its short remaining credit closes between polls."""
    return value["incarnation"] != first_incarnation and (
        value["phase"] == "RUNNING" or _completed_termination(value)
    )


@pytest.mark.parametrize(
    "boundary",
    [
        "complete",
        "running",
        "old-incarnation",
        "failed",
        "no-barrier",
        "pause-request",
        "unfinished",
        "late",
        "missing-role",
        "unparked",
        "active-job",
    ],
)
def test_resume_observation_requires_new_running_or_complete_cut(boundary: str) -> None:
    """Do not mistake stale, incomplete or expired checkpoint evidence for resume."""
    value: dict[str, Any] = {
        "incarnation": "second",
        "phase": "PAUSED",
        "barrier": {
            "id": "cut",
            "reason": "termination",
            "requested": 10,
            "deadline": 20,
        },
        "last_cut_completed": 15,
        "workers": {role: {"parked": "cut", "job": None} for role in live_state.ROLES},
    }
    worker = value["workers"]["growth"]
    match boundary:
        case "running":
            value["phase"] = "RUNNING"
        case "old-incarnation":
            value["incarnation"] = "first"
        case "failed":
            value["failure"] = "checkpoint failed"
        case "no-barrier":
            value["barrier"] = None
        case "pause-request":
            value["barrier"]["reason"] = "pause"
        case "unfinished":
            value.pop("last_cut_completed")
        case "late":
            value["last_cut_completed"] = 20
        case "missing-role":
            value["workers"].pop("growth")
        case "unparked":
            worker["parked"] = "another-cut"
        case "active-job":
            worker["job"] = "still-active"
    assert _resumed(value, "first") is (boundary in {"complete", "running"})


def _command(paths: MorpionBootstrapPaths, action: str) -> list[str]:
    """Use exactly the installed public command from a fresh process."""
    return [
        sys.executable,
        "-I",
        "-B",
        "-m",
        MODULE,
        action,
        "--work-dir",
        str(paths.work_dir),
    ]


def _initialize(
    root: Path,
    *,
    backend: str = "python",
    total_seconds: int = TOTAL_SECONDS,
    checkpoint_reserve_seconds: int = CHECKPOINT_RESERVE_SECONDS,
) -> MorpionBootstrapPaths:
    """Prepare genuine tiny native science once; routine launch needs no activation."""
    policy = MorpionContinualLearningPolicy(
        automatic_activation=True,
        max_elapsed_seconds=total_seconds,
        max_tree_nodes=100_000,
        min_available_ram_mb=1,
        min_free_disk_mb=1,
        max_workspace_mb=2048,
        max_scratch_mb=256,
        shutdown_grace_seconds=30,
    )
    args = MorpionBootstrapArgs(
        work_dir=root,
        training_device="cpu",
        execution_profile="strict_math",
        torch_intra_op_threads=1,
        torch_inter_op_threads=1,
        continual_learning=policy,
        runtime_checkpoint_format="native-v1" if backend == "rust" else "json-zst",
        learning_schedule=Policy(),
        live_checkpoint_seconds=120,
        live_checkpoint_reserve_seconds=checkpoint_reserve_seconds,
        queued_reevaluation=True,
        reevaluation_blend_alpha=0.1,
        max_growth_steps_per_cycle=2,
        max_rows=128,
        training_max_rows=None,
        dataset_sampling_policy=sampling_policy(),
        validation_fraction=0.25,
        validation_seed=17,
        value_supervision_policy="D",
        dataset_confidence_policy="selected_value_v2",
        dataset_target_source="effective",
        use_backed_up_value=None,
        search=MorpionBootstrapSearchConfig(
            backend=backend,
            rollout=MorpionBootstrapRolloutConfig(
                enabled=True,
                allocation_count=1,
                allocation_random_seed=29,
                random_seed=19,
                evidence_mode="value_only",
            ),
        ),
        evaluators_config=MorpionEvaluatorsConfig(
            evaluators={
                name: MorpionEvaluatorSpec(name, "linear", None, 3, 4, rate)
                for name, rate in (("linear_a", 0.01), ("linear_b", 0.03))
            }
        ),
    )
    with bootstrap_execution(args, process_start=True):
        if backend == "rust":
            import torch

            from chipiron.environments.morpion.bootstrap.evaluator_family import (
                canonical_value_v1_morpion_evaluator_family_config,
            )
            from chipiron.environments.morpion.players.evaluators.neural_networks import (
                build_morpion_regressor,
                morpion_evaluator_v1_model_args,
                save_morpion_model_bundle,
            )
            from tests.environments.test_morpion_live_runtime import _prepare

            # A zero incumbent can legitimately beat a tiny learned candidate.
            # Use an explicit poor seed so this witness can require real promotion;
            # never mock the common-population comparison or relax its decision.
            model_args = morpion_evaluator_v1_model_args()
            model = build_morpion_regressor(model_args)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                list(model.parameters())[-1].fill_(-100.0)
            seed = root.with_name(root.name + "-transformer-seed")
            save_morpion_model_bundle(model, seed, model_args=model_args)
            _prepare(
                root,
                backend=backend,
                seconds=total_seconds,
                checkpoint_reserve_seconds=checkpoint_reserve_seconds,
                nodes=100_000,
                workspace_mb=2048,
                growth_steps=2,
                evaluators_config=canonical_value_v1_morpion_evaluator_family_config(
                    preserve_legacy_subsets=True
                ),
                seed_model=seed,
            )
        else:
            prepare_continual_experiment(
                args, policy, managed_sessions=True, model_only_activation=True
            )
    return MorpionBootstrapPaths.from_work_dir(root)


def _progress_observation(
    root: dict[str, Any], elapsed: float, diagnostics: dict[str, Any]
) -> bool:
    """Retain bounded evidence from the same atomic read as the acceptance gate."""
    state = root["state"]
    metadata = state["metadata"]
    sources = metadata.get(live_state.KEY, {}).get("sources", [])
    continuous = metadata.get(CONTINUOUS_KEY, {})
    counts = {
        key: sum(key in record for record in sources)
        for key in ("accepted_dataset", "accepted_training")
    }
    cursor = metadata[TRANSACTION_KEY]["accepted_cursor"]
    predicates = {
        "running": root["phase"] == "RUNNING",
        "accepted_dataset": counts["accepted_dataset"] > 0,
        "accepted_training": counts["accepted_training"] > 0,
        "accepted_cursor": cursor is not None,
        "incumbent_promoted": continuous.get("incumbent_epoch", 0) > 0,
    }
    first_seen = diagnostics.setdefault("first_observed_seconds", {})
    for name, passed in predicates.items():
        if passed:
            first_seen.setdefault(name, elapsed)
    diagnostics["last_observation"] = {
        "elapsed_seconds": elapsed,
        "generation": state["generation"],
        "predicates": predicates,
        "accepted_reference_counts": counts,
        "accepted_cursor": cursor,
        "continuous": continuous,
        # References identify comparison/disposition evidence without opening it.
        # Preserve only three source records and three disposition refs per record.
        "recent_sources": [
            {
                key: value[-3:] if key == "continuous_dispositions" else value
                for key, value in record.items()
                if key
                in {
                    "source",
                    "generation",
                    "publication_id",
                    "accepted_dataset",
                    "accepted_training",
                    "continuous_dispositions",
                }
            }
            for record in sources[-3:]
        ],
    }
    return all(predicates.values())


def _read_live_root(paths: MorpionBootstrapPaths) -> dict[str, Any] | None:
    """Observe an atomic advisory snapshot; this reader grants no write authority."""
    path = live_state.root_path(paths)
    if not path.exists():
        return None
    root: dict[str, Any] = json.loads(path.read_text())
    return root


def _live_progress(
    root: dict[str, Any] | None, diagnostics: dict[str, Any], elapsed: float
) -> dict[str, Any] | None:
    """Evaluate exactly the captured snapshot retained for failure diagnostics."""
    if root is None:
        return None
    assert root["phase"] != "FAILED", root.get("failure")
    if _progress_observation(root, elapsed, diagnostics):
        return root
    return None


@pytest.mark.parametrize(
    "missing",
    [
        None,
        "running",
        "accepted_dataset",
        "accepted_training",
        "accepted_cursor",
        "incumbent_promoted",
    ],
)
def test_progress_diagnostics_preserve_every_acceptance_condition(
    missing: str | None,
) -> None:
    """Diagnostics must identify a missing stage without turning it into progress."""
    source: dict[str, Any] = {"accepted_dataset": {}, "accepted_training": {}}
    if missing is not None:
        source.pop(missing, None)
    root = {
        "phase": "PAUSED" if missing == "running" else "RUNNING",
        "state": {
            "generation": 7,
            "metadata": {
                live_state.KEY: {"sources": [source]},
                TRANSACTION_KEY: {
                    "accepted_cursor": None if missing == "accepted_cursor" else {}
                },
                CONTINUOUS_KEY: {
                    "incumbent_epoch": 0 if missing == "incumbent_promoted" else 1
                },
            },
        },
    }
    before = json.dumps(root)
    diagnostics: dict[str, Any] = {}
    assert _progress_observation(root, 2.0, diagnostics) == (missing is None)
    predicates = diagnostics["last_observation"]["predicates"]
    assert {name for name, passed in predicates.items() if not passed} == (
        {missing} if missing is not None else set()
    )
    assert _progress_observation(root, 3.0, diagnostics) == (missing is None)
    assert set(diagnostics["first_observed_seconds"].values()) == {2.0}
    assert json.dumps(root) == before


def test_progress_diagnostics_bound_history_and_preserve_slot_references() -> None:
    """Keep first observed milestones and last references, never a polling history."""
    root = {
        "phase": "RUNNING",
        "state": {
            "generation": 7,
            "metadata": {
                live_state.KEY: {
                    "sources": [
                        {
                            "generation": index,
                            "accepted_dataset": {},
                            "continuous_dispositions": list(range(20)),
                        }
                        for index in range(10)
                    ]
                },
                TRANSACTION_KEY: {"accepted_cursor": None},
                CONTINUOUS_KEY: {"incumbent_epoch": 0, "cohort": {"sha256": "a"}},
            },
        },
    }
    diagnostics: dict[str, Any] = {}
    for elapsed in range(100):
        assert not _progress_observation(root, elapsed, diagnostics)
    assert set(diagnostics) == {"first_observed_seconds", "last_observation"}
    assert diagnostics["first_observed_seconds"] == {
        "running": 0,
        "accepted_dataset": 0,
    }
    last = diagnostics["last_observation"]
    assert last["elapsed_seconds"] == 99
    assert last["accepted_reference_counts"] == {
        "accepted_dataset": 10,
        "accepted_training": 0,
    }
    assert [record["generation"] for record in last["recent_sources"]] == [7, 8, 9]
    assert all(
        record["continuous_dispositions"] == [17, 18, 19]
        for record in last["recent_sources"]
    )
    assert last["continuous"]["cohort"] == {"sha256": "a"}


def _summary(paths: MorpionBootstrapPaths) -> dict[str, Any]:
    state = load_bootstrap_run_state(paths.run_state_path)
    result = managed_sessions.inspect(
        paths, load_bootstrap_config(paths.bootstrap_config_path), state
    )
    assert result is not None
    return result


def _failure_context(
    paths: MorpionBootstrapPaths, log_path: Path, value: dict[str, Any] | None
) -> str:
    """Keep the tested snapshot unchanged; log tails are read separately at failure."""
    files = [log_path, *sorted((paths.work_dir / "logs").glob("*.log"))]
    files.extend(sorted((paths.work_dir / "resource_monitor").glob("session_*.log")))
    files.extend(sorted((paths.pipeline_dir / "worker_processes").glob("*.json")))
    summary = "No live root"
    if value is not None:
        metadata = value["state"]["metadata"]
        sources = metadata.get(live_state.KEY, {}).get("sources", [])
        continuous = metadata.get(CONTINUOUS_KEY, {})
        transaction = metadata.get(TRANSACTION_KEY, {})
        summary = json.dumps({
            "phase": value.get("phase"),
            "failure": value.get("failure"),
            "barrier": value.get("barrier"),
            "deadline": value.get("deadline"),
            "last_cut_completed": value.get("last_cut_completed"),
            "workers": value.get("workers"),
            "generation": value["state"]["generation"],
            "revision": value.get("revision"),
            "incarnation": value.get("incarnation"),
            "progress_requirements": {
                "running": value.get("phase") == "RUNNING",
                "accepted_dataset": any("accepted_dataset" in r for r in sources),
                "accepted_training": any("accepted_training" in r for r in sources),
                "accepted_reevaluation": transaction.get("accepted_cursor") is not None,
                "promoted_incumbent": continuous.get("incumbent_epoch", 0) > 0,
            },
            "accepted_cursor": transaction.get("accepted_cursor"),
            "source_count": len(sources),
            "recent_sources": sources[-8:],
            "continuous": continuous,
        })
    return (
        summary
        + "\n"
        + "\n".join(
            f"{path}:\n{path.read_text()[-5000:]}" for path in files if path.is_file()
        )
    )


@pytest.mark.parametrize(
    "missing",
    [
        "none",
        "running",
        "accepted_dataset",
        "accepted_training",
        "accepted_reevaluation",
        "promoted_incumbent",
    ],
)
def test_progress_failure_context_identifies_unmet_requirement(
    tmp_path: Path, missing: str
) -> None:
    """Retain the missing admission milestone without loosening the progress gate."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    sources = [
        {"source": {"generation": 7}, "accepted_dataset": {}, "accepted_training": {}}
    ]
    continuous = {"incumbent_epoch": 1}
    transaction = {"accepted_cursor": {"last_patch_id": "accepted-patch"}}
    value = {
        "phase": "RUNNING",
        "state": {
            "generation": 7,
            "metadata": {
                live_state.KEY: {"sources": sources},
                CONTINUOUS_KEY: continuous,
                TRANSACTION_KEY: transaction,
            },
        },
    }
    match missing:
        case "running":
            value["phase"] = "SAVING"
        case "accepted_dataset" | "accepted_training":
            sources[0].pop(missing)
        case "accepted_reevaluation":
            transaction["accepted_cursor"] = None
        case "promoted_incumbent":
            continuous["incumbent_epoch"] = 0
    root = live_state.root_path(paths)
    root.parent.mkdir(parents=True, exist_ok=True)
    root.write_text(json.dumps(value))
    snapshot = _read_live_root(paths)
    assert (_live_progress(snapshot, {}, 0.0) is not None) is (missing == "none")
    # The producer may advance immediately after the final failed observation.
    # Diagnostics must not replace that observation with the now-successful root.
    current = json.loads(root.read_text())
    current["phase"] = "RUNNING"
    current["state"]["generation"] = 8
    current_metadata = current["state"]["metadata"]
    current_metadata[live_state.KEY]["sources"][0].update(
        accepted_dataset={}, accepted_training={}
    )
    current_metadata[TRANSACTION_KEY]["accepted_cursor"] = {
        "last_patch_id": "new-patch"
    }
    current_metadata[CONTINUOUS_KEY]["incumbent_epoch"] = 2
    root.write_text(json.dumps(current))
    assert _live_progress(_read_live_root(paths), {}, 0.0) is not None
    summary = json.loads(
        _failure_context(paths, tmp_path / "absent.log", snapshot).splitlines()[0]
    )
    assert summary["generation"] == 7
    assert {
        key for key, passed in summary["progress_requirements"].items() if not passed
    } == (set() if missing == "none" else {missing})
    assert summary["recent_sources"] == sources
    assert summary["continuous"] == continuous
    assert summary["accepted_cursor"] == transaction["accepted_cursor"]


def test_missing_observation_is_not_replaced_by_a_later_root(tmp_path: Path) -> None:
    """An absent final observation stays absent even if a root appears afterward."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    snapshot = _read_live_root(paths)
    assert snapshot is None and _live_progress(snapshot, {}, 0.0) is None
    root = live_state.root_path(paths)
    root.parent.mkdir(parents=True, exist_ok=True)
    root.write_text('{"later": "must not be read"}')
    assert (
        _failure_context(paths, tmp_path / "absent.log", snapshot).splitlines()[0]
        == "No live root"
    )


def _retained_growth_history(paths: MorpionBootstrapPaths) -> list[dict[str, Any]]:
    """Require installed accepted observations to reach the actual Overview curve."""
    from chipiron.environments.morpion.bootstrap.dashboard.pages.overview import (
        tree_rows,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.performance_evidence import (
        EvidenceReader,
    )
    from chipiron.environments.morpion.bootstrap.dashboard.view_model import (
        load_dashboard_snapshot,
    )
    from chipiron.environments.morpion.bootstrap.graph_history import load_graph_history

    reader = EvidenceReader(paths.work_dir, [])
    rows = load_graph_history(reader)
    assert rows and not reader.warnings
    assert all(row["observed_utc"] and row["monotonic_s"] >= 0 for row in rows)
    assert all(row["charged_elapsed_s"] is not None for row in rows)
    assert all(row["active_elapsed_s"] is None for row in rows)
    snapshot = replace(load_dashboard_snapshot(paths.work_dir), time_mode="Wall time")
    plotted = [row for row in tree_rows(snapshot) if row.get("history_segment")]
    assert len(plotted) == len(rows)
    assert {row["nodes"] for row in plotted} == {row["nodes"] for row in rows}
    return rows


def test_installed_live_four_worker_start_pause_resume_clean_termination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    backend: str = "python",
    total_seconds: int = TOTAL_SECONDS,
    progress_timeout_seconds: int = 60,
    checkpoint_reserve_seconds: int = CHECKPOINT_RESERVE_SECONDS,
) -> None:
    """Real accepted Growth, Ready, cohort, rolling patch and promotion survive pause."""
    for key in (
        "MORPION_RESOURCE_MONITOR_PID",
        "MORPION_RESOURCE_MONITOR_START_TICKS",
        "MORPION_RESOURCE_MONITOR_SESSION",
        "CHIPIRON_SHARED_PREPARATION_REUSE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
    monkeypatch.setenv("CHIPIRON_CANDIDATE_WORKERS", "1")
    paths = _initialize(
        tmp_path / "native-live",
        backend=backend,
        total_seconds=total_seconds,
        checkpoint_reserve_seconds=checkpoint_reserve_seconds,
    )
    assert load_bootstrap_config(paths.bootstrap_config_path).search.backend == backend
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_GRAPH_HISTORY_MAX_BYTES", str(1024 * 1024))
    monkeypatch.setenv("CHIPIRON_BOOTSTRAP_TRACE_DIR", str(paths.work_dir))
    script = (
        Path(__file__).resolve().parents[2] / "scripts/launch_morpion_gnome_cluster.sh"
    )
    assert script.is_file()
    command = [*_command(paths, "start"), "--cluster-script", str(script)]
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    log_path = tmp_path / "native-live.log"
    first = None
    second = None
    with log_path.open("w") as log:
        try:
            first = subprocess.Popen(
                command, env=environment, stdout=log, stderr=subprocess.STDOUT
            )
            # Four real independently polling workers must finish comparison and
            # activation, then leave credit for a second cold process incarnation.
            started = time.monotonic()
            end = started + progress_timeout_seconds
            diagnostics: dict[str, Any] = {}
            observed = None
            last_observed = None
            while time.monotonic() < end and first.poll() is None:
                last_observed = _read_live_root(paths)
                observed = _live_progress(
                    last_observed, diagnostics, time.monotonic() - started
                )
                if observed is not None:
                    break
                time.sleep(0.1)
            assert observed is not None, (
                json.dumps({
                    **diagnostics,
                    "deadline_seconds": progress_timeout_seconds,
                    "elapsed_seconds": time.monotonic() - started,
                    "parent_returncode": first.poll(),
                })
                + "\n"
                + _failure_context(paths, log_path, last_observed)
            )
            identities = {
                role: worker["identity"] for role, worker in observed["workers"].items()
            }
            assert set(identities) == live_state.ROLES
            assert len({identity["pid"] for identity in identities.values()}) == 4
            for identity in identities.values():
                assert Path(f"/proc/{identity['pid']}").exists()
            status = subprocess.run(
                _command(paths, "status"),
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert status.returncode == 0 and status.stdout, (
                status.stdout + status.stderr
            )
            paused = subprocess.run(
                _command(paths, "pause"),
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert paused.returncode == 0, paused.stdout + paused.stderr
            assert json.loads(paused.stdout)["status"] == "pause-requested"
            assert first.wait(timeout=60) == 0, _failure_context(
                paths, log_path, _read_live_root(paths)
            )
            summary = _summary(paths)
            assert summary["status"] == "paused"
            assert (
                0
                < summary["consumed_seconds"]
                < summary["authorized_seconds"]
                == total_seconds
            )
            assert not summary["grants"]
            assert (
                total_seconds - summary["consumed_seconds"] > checkpoint_reserve_seconds
            )
            first_incarnation = observed["incarnation"]
            saved = load_bootstrap_run_state(paths.run_state_path)
            assert saved.metadata[TRANSACTION_KEY]["accepted_cursor"] is not None
            accepted_generation = saved.generation
            if backend == "rust":
                assert saved.latest_runtime_checkpoint_path is not None
                checkpoint = paths.work_dir / saved.latest_runtime_checkpoint_path
                assert (checkpoint / "graph.native").is_file()
                assert (checkpoint / "owner.json").is_file()
            assert saved.metadata[live_state.KEY]["closure"]
            first_history = _retained_growth_history(paths)
            assert {row["kind"] for row in first_history} == {
                "restored",
                "live",
                "checkpoint",
            }
            assert len({row["nodes"] for row in first_history}) > 1
            assert any(
                row["kind"] == "checkpoint"
                and row["checkpoint_path"] == saved.latest_runtime_checkpoint_path
                for row in first_history
            )
            journal = (
                paths.work_dir / "pipeline/performance/runtime/graph-history.jsonl"
            )
            original_history = journal.read_bytes()
            second = subprocess.Popen(
                command, env=environment, stdout=log, stderr=subprocess.STDOUT
            )
            end = time.monotonic() + 45
            resumed = None
            last_observed = None
            while time.monotonic() < end:
                exited = second.poll() is not None
                last_observed = _read_live_root(paths)
                if last_observed is not None and _resumed(
                    last_observed, first_incarnation
                ):
                    resumed = last_observed
                    break
                if exited:
                    break
                time.sleep(0.1)
            assert resumed is not None, _failure_context(paths, log_path, last_observed)
            assert resumed["state"]["generation"] >= accepted_generation
            assert (
                resumed["deadline"] - time.monotonic()
                <= total_seconds - summary["consumed_seconds"]
            )
            assert second.wait(timeout=total_seconds + 60) == 0, _failure_context(
                paths, log_path, _read_live_root(paths)
            )
            final_root = json.loads(live_state.root_path(paths).read_text())
            assert final_root["incarnation"] == resumed["incarnation"]
            assert _completed_termination(final_root), _failure_context(
                paths, log_path, final_root
            )
            fresh_identities = {
                (worker["identity"]["pid"], worker["identity"]["start_ticks"])
                for worker in final_root["workers"].values()
            }
            assert len(fresh_identities) == 4
            assert fresh_identities.isdisjoint(
                (identity["pid"], identity["start_ticks"])
                for identity in identities.values()
            )
            durable = load_bootstrap_run_state(paths.run_state_path)
            cut = live_state.scientific_state(final_root)
            # Native close updates only the independently checked credit chain.
            assert durable == replace(
                cut,
                metadata={
                    **cut.metadata,
                    managed_sessions.KEY: durable.metadata[managed_sessions.KEY],
                },
            )
            assert (
                durable.metadata[live_state.KEY]["incarnation"]
                == resumed["incarnation"]
            )
            assert durable.generation >= resumed["state"]["generation"]
            assert (
                durable.latest_runtime_checkpoint_path
                != saved.latest_runtime_checkpoint_path
            )
            # The real child already restored and validated native science. Here
            # independently authenticate the bytes selected by its final cut.
            live_recovery.validate_recovery_closure(
                paths, durable, validate_scientific=lambda _state: None
            )
            assert journal.read_bytes().startswith(original_history)
            retained = _retained_growth_history(paths)
            assert {first_incarnation, resumed["incarnation"]} <= {
                row["incarnation"] for row in retained
            }
            assert any(
                row["kind"] == "checkpoint"
                and row["checkpoint_path"] == durable.latest_runtime_checkpoint_path
                for row in retained
            )
            final = _summary(paths)
            assert final["status"] == "clean-time-ended"
            assert final["active"] is None and len(final["sessions"]) == 2
            assert final["authorized_seconds"] == total_seconds and not final["grants"]
            assert max(0, total_seconds - final["consumed_seconds"]) < 1
            endpoint = final["last_endpoint"]
            assert endpoint["reason"] in managed_sessions.TIME_ENDS
            if endpoint["reason"] == "maximum_elapsed_time":
                assert endpoint["decision"]["budget_elapsed_seconds"] >= total_seconds
            else:
                assert isinstance(endpoint["decision"]["supervisor_shutdown"], dict)
        finally:
            # Reap only these disposable test-owned CLI process trees. Ordinary
            # monitor signal handling remains responsible for its four children.
            for process in (first, second):
                if process is not None and process.poll() is None:
                    process.terminate()
                    process.wait(timeout=60)
