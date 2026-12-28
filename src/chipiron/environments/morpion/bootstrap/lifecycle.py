"""Normal current-continual entrypoint, without new scientific authority.

Preview reads bounded metadata and file presence, never tensors or tree payloads.
Native restore/admission still verify payload bytes. Execution rechecks under the
existing Growth owner, then delegates to the unmodified native monitor owner.
"""

import argparse
import fcntl
import json
import math
import os
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.lifecycle import RunMode, select_action

from .bootstrap_args import MorpionBootstrapArgs
from .bootstrap_paths import MorpionBootstrapPaths
from .config import bootstrap_config_from_dict, bootstrap_config_sha256
from .derived.provenance import inside
from .generation_publication_io import publication_records, require
from .learning_policy import policy_from_metadata, validate_continual_context
from .learning_schedule import schedule_from_metadata
from .lifecycle_metadata import Metadata
from .lifecycle_metadata import entries as _entries
from .lifecycle_metadata import source_identity as _source_identity
from .run_state import _run_state_from_dict

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

MODULE = "chipiron.environments.morpion.bootstrap.lifecycle"
LAUNCHER = "chipiron.environments.morpion.bootstrap.launcher"


def _clock(value: object) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            result = float(value)
        except OverflowError:
            result = float("inf")
    else:
        result = float("inf")
    require(
        math.isfinite(result) and result >= 0,
        "Invalid or uncertain cumulative budget clock.",
    )
    return result


@contextmanager
def _existing_lock(path: Path) -> Iterator[None]:
    """Read-only nonblocking probe, never create/unlink an owner inode."""
    require(
        path.is_file() and not path.is_symlink(), "Missing existing ownership lock."
    )
    with path.open("rb") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _recipe(
    root: Path, tokens: Sequence[str], saved: MorpionBootstrapArgs | None
) -> Any:
    """Reuse canonical parsing; compare only explicitly supplied scientific options."""
    from .launcher import build_launcher_argument_parser, launcher_args_from_cli

    parser = build_launcher_argument_parser()
    options = parser._option_string_actions  # pylint: disable=protected-access
    plain = {f.name for f in fields(MorpionBootstrapArgs)} - {
        "work_dir",
        "pipeline_mode",
        "diagnostic_stop_after_growth",
        "training_evaluator_names",
        "growth_save_and_exit",
        "growth_skip_training_export",
    }
    from .learning_policy import MorpionContinualLearningPolicy

    policy_fields = {f.name for f in fields(MorpionContinualLearningPolicy)}
    special = {
        "evaluator_family",
        "growth_lookahead_cycles",
        "ready_growth_max_cycles",
        "continuous_pipeline_policy",
    }
    search = {
        "rollout_after_opening": "enabled",
        "rollout_max_extra_steps": "max_extra_steps",
        "rollout_action_selector_kind": "action_selector_kind",
        "rollout_random_seed": "random_seed",
        "rollout_stop_on_existing_node": "stop_on_existing_node",
        "rollout_allocation_count": "allocation_count",
        "rollout_allocation_random_seed": "allocation_random_seed",
        "rollout_evidence_mode": "evidence_mode",
    }
    explicit = set()
    for token in tokens:
        if token.startswith("--"):
            action = options.get(token.split("=", 1)[0])
            require(
                action is not None,
                "Unsupported start option; grants/resets/imports are follow-ups.",
            )
            assert action is not None
            require(
                action.dest in plain | policy_fields | special | search.keys(),
                "Option is not a start recipe setting.",
            )
            explicit.add(action.dest)
    parsed = launcher_args_from_cli([
        "--scientific",
        "--scientific-operation",
        "prepare-continuous",
        "--work-dir",
        str(root),
        *tokens,
    ])
    if saved is None:
        require(
            not explicit.intersection({
                "tree_branch_limit",
                "save_after_seconds",
                "runtime_checkpoint_format",
                "training_export_mode",
                "evaluator_update_policy",
                "candidate_checkpoint_load_headroom_factor",
                "candidate_checkpoint_load_min_headroom_mb",
                "skip_evaluator_diagnostics",
            }),
            "These settings are fixed by continual preparation; omit them from normal start.",
        )
    if saved is not None:
        for name in explicit:
            if name in policy_fields:
                assert saved.continual_learning is not None
                expected, actual = (
                    getattr(saved.continual_learning, name),
                    getattr(parsed.continual_policy, name),
                )
            elif name in search:
                expected, actual = (
                    getattr(saved.search.rollout, search[name]),
                    getattr(parsed.bootstrap_args.search.rollout, search[name]),
                )
            elif name in {
                "growth_lookahead_cycles",
                "ready_growth_max_cycles",
                "continuous_pipeline_policy",
            }:
                expected, actual = (
                    saved.learning_schedule,
                    parsed.bootstrap_args.learning_schedule,
                )
            elif name == "evaluator_family":
                expected, actual = (
                    saved.resolved_evaluators_config(),
                    parsed.bootstrap_args.resolved_evaluators_config(),
                )
            else:
                expected, actual = (
                    getattr(saved, name),
                    getattr(parsed.bootstrap_args, name),
                )
            require(
                actual == expected, f"Explicit recipe conflicts with persisted {name}."
            )
    return parsed


def _usage(
    root: Path, metadata: Metadata, generation: int
) -> tuple[float, dict[str, Any] | None]:
    monitor = root / "resource_monitor"
    if not monitor.exists():
        require(generation == 1, "Missing usage for an already advanced workspace.")
        return 0.0, None
    names = _entries(monitor)
    usage = metadata.read(monitor / "usage.json")
    consumed = _clock(usage.get("elapsed_seconds"))
    identifier = usage.get("session")
    require(
        isinstance(identifier, str) and identifier.isdecimal(),
        "Unknown monitor session identity.",
    )
    # Native sidecars share a session ID. Any incomplete newer attempt (including
    # a decision persisted before ACK/cleanup) makes cumulative usage uncertain.
    sessions = {
        p.stem.removeprefix("session_")
        for p in names
        if p.name.startswith("session_")
        and p.suffix == ".json"
        and p.stem.removeprefix("session_").isdecimal()
    }
    observed_sessions = {
        p.name.removeprefix("session_").split(".", 1)[0]
        for p in names
        if p.name.startswith("session_")
    }
    decisions = {
        p.stem.removeprefix("decision_")
        for p in names
        if p.name.startswith("decision_") and p.suffix == ".json"
    }
    require(
        bool(sessions)
        and sessions == observed_sessions == decisions
        and identifier == max(sessions, key=int),
        "Incomplete or conflicting monitor sessions.",
    )
    receipt = metadata.read(monitor / f"session_{identifier}.json")
    decision = metadata.read(monitor / f"decision_{identifier}.json")
    require(
        _clock(decision.get("monotonic_s")) <= time.monotonic(),
        "Future/uncertain decision clock; recovery required.",
    )
    require(
        receipt.get("decision") == decision
        and receipt.get("reason") == usage.get("reason") == decision.get("reason"),
        "Conflicting decision/session/usage evidence.",
    )
    require(
        _clock(decision.get("budget_elapsed_seconds"))
        <= consumed
        == _clock(receipt.get("budget_elapsed_seconds")),
        "Conflicting cumulative clocks.",
    )
    require(
        receipt.get("shutdown_confirmed") is True
        and receipt.get("forced_group_cleanup") is False
        and receipt.get("shutdown_grace_expired") is False
        and isinstance(receipt.get("supervisor_exit_code"), int)
        and not isinstance(receipt.get("supervisor_exit_code"), bool)
        and receipt["supervisor_exit_code"] in {0, 143}
        and decision.get("worker_failures") == []
        and decision.get("control_failure") is None,
        "Prior failed/uncertain worker shutdown requires explicit recovery.",
    )
    processes = receipt.get("environment_owned_processes")
    require(isinstance(processes, dict), "Missing prior child quiescence evidence.")
    assert isinstance(processes, dict)
    for pid, ticks in processes.items():
        require(
            str(pid).isdecimal() and isinstance(ticks, str) and ticks.isdecimal(),
            "Invalid prior child identity.",
        )
        path = Path(f"/proc/{pid}/stat")
        if path.exists():
            observed = path.read_text(encoding="utf-8").rsplit(") ", 1)[1].split()
            require(observed[19] != ticks, "Prior owned child remains; resume refused.")
    require(
        receipt.get("reason")
        in {
            "supervisor_exit",
            "supervisor_deadline",
            "maximum_elapsed_time",
            "maximum_tree_nodes",
            "operator_SIGINT",
            "operator_SIGTERM",
        },
        "Prior failed/resource endpoint requires explicit recovery.",
    )
    return consumed, {
        "session": identifier,
        "reason": receipt["reason"],
        "decision": decision,
        "cleanup_elapsed_seconds": consumed,
    }


def _references(
    root: Path, state: Any, metadata: Metadata, *, require_dataset_rows: bool = True
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from .live_state import KEY as LIVE_KEY
    from .worker_result_io import scientific_records

    records = scientific_records(state)
    if state.metadata.get(LIVE_KEY, {}).get("mode") == "live":
        records = [
            {**record, "generation": record["source"]["generation"]}
            for record in records
        ]
    require(len(records) <= 1024, "Oversized accepted-result preview.")
    parents: dict[str, Any] = {}
    datasets = []
    for record in records:
        for kind, namespace in [
            ("accepted_dataset", "dataset_publications_v1"),
            ("accepted_training", "training_publications_v1"),
        ]:
            if kind not in record:
                continue
            ref = record[kind]
            proposal_path = inside(
                root, f"{namespace}/objects/{ref['attempt_id']}/proposal.json"
            )
            require(
                metadata.digest(proposal_path) == ref["descriptor_sha256"],
                "Accepted proposal identity differs.",
            )
            proposal = metadata.read(proposal_path)
            from .worker_result_io import workspace_epoch

            admission = proposal["admission"]
            require(
                admission["identity"] == workspace_epoch(state)
                and admission["generation"] == record["generation"]
                and admission["attempt_id"] == ref["attempt_id"],
                "Accepted result belongs to another source/workspace.",
            )
            if kind == "accepted_dataset":
                manifest = proposal["manifest"]
                require(
                    not require_dataset_rows
                    or inside(root, manifest["rows_path"]).is_file(),
                    "Accepted Dataset rows are missing.",
                )
                datasets.append({
                    "generation": record["generation"],
                    "reference": ref,
                    "source": proposal["admission"]["source"],
                })
            else:
                for name, model in proposal["models"].items():
                    parents[name] = {
                        "generation": record["generation"],
                        "accepted_training": ref,
                        "model": model,
                    }
    from .fork_origin import seeds

    for name, seed in seeds(
        MorpionBootstrapPaths.from_work_dir(root), state, verify=False
    ).items():
        if name not in parents:
            parents[name] = seed
    require(len(parents) <= 128, "Candidate preview bound exceeded.")
    for parent in parents.values():
        if parent is None:
            continue
        for filename in [
            "param.pt",
            "optimizer.pt",
            "morpion_manifest.json",
            "morpion_regressor_args.json",
        ]:
            require(
                inside(root, parent["model"]["path"] + "/" + filename).is_file(),
                "Accepted candidate weights/Adam dependency missing.",
            )
    return parents, datasets


def _live_head_preview(
    root: Path, state: Any, metadata: Metadata
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Preview the complete selected cut without loading graph/tensor payloads."""
    from .continuous_contract import Ref, Source
    from .live_recovery import ORIGINS
    from .live_source import CONTRACT, record_at
    from .live_state import KEY

    record = record_at(state, state.generation)
    source = Source.from_metadata(record["source"])
    ref = Ref.from_metadata(record["descriptor"])
    path = inside(root, ref.path)
    require(
        metadata.digest(path) == ref.sha256 == source.descriptor_sha256,
        "Live source descriptor changed.",
    )
    descriptor = metadata.read(path)
    require(
        descriptor["contract"] == CONTRACT
        and descriptor["id"] == source.publication_id
        and descriptor["generation"] == source.generation == state.generation
        and descriptor["cycle"] == source.cycle == state.cycle_index + 1
        and descriptor["bootstrap_config_hash"]
        == state.metadata["bootstrap_config_hash"],
        "Live recovery source differs from its logical head.",
    )
    closure = [Ref.from_metadata(item) for item in state.metadata[KEY]["closure"]]
    require(0 < len(closure) <= 16384, "Live recovery preview closure bound exceeded.")
    for dependency in closure:
        require(
            inside(root, dependency.path).is_file(), "Live recovery dependency missing."
        )
    checkpoint = inside(root, state.latest_runtime_checkpoint_path)
    require(
        checkpoint.is_dir()
        and str((checkpoint.parent / ORIGINS).relative_to(root))
        in {ref.path for ref in closure},
        "Live recovery checkpoint/origin binding missing.",
    )
    donor_ref = Ref.from_metadata(descriptor["inputs"]["model_bundle"])
    donor_path = inside(root, donor_ref.path)
    require(
        metadata.digest(donor_path) == donor_ref.sha256, "Live model binding changed."
    )
    donor = metadata.read(donor_path)
    model = descriptor["model"]
    require(
        inside(root, donor["path"]).is_dir()
        and donor["sha256"] == model["sha256"] == descriptor["producer"]["evaluator"],
        "Live incumbent differs from the accepted donor.",
    )
    return (
        {
            "id": source.publication_id,
            "generation": source.generation,
            "descriptor_sha256": ref.sha256,
        },
        model,
        descriptor["producer"],
    )


def plan_start(
    work_dir: Path,
    mode: RunMode = "auto",
    recipe: Sequence[str] = (),
    cluster_script: Path | None = None,
    *,
    additional_seconds: int | None = None,
    request_id: str | None = None,
    expected_predecessor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify without mutation; native validators still verify payloads at use."""
    root = work_dir.expanduser().absolute()
    require(
        not any(p.is_symlink() for p in (root, *root.parents)),
        "Symlinked workspace refused.",
    )
    root = root.resolve()
    require(
        not any(
            (p / "LAUNCH_READY.json").exists() or (p / "evidence/binding.json").exists()
            for p in (root, root.parent)
        ),
        "Sealed experiment: use its own launcher; never enroll/resume it here.",
    )
    empty = not root.exists() or (root.is_dir() and not _entries(root))
    committed = (root / "run_state.json").is_file() and (
        root / "bootstrap_config.json"
    ).is_file()
    action = select_action(mode, empty=empty, committed=committed)
    require(
        additional_seconds is not None or request_id is None,
        "--request-id requires --add-time.",
    )
    metadata = Metadata()
    renewal = None
    duplicate = False
    managed_summary = None
    if action == "create":
        require(
            additional_seconds is None,
            "Additional time requires an existing managed run.",
        )
        require(
            not root.with_name(root.name + "-inputs").exists(),
            "Partial preparation inputs already exist; recover explicitly.",
        )
        parsed = _recipe(root, recipe, None)
        policy = parsed.continual_policy
        require(
            policy.training_policy == "continue_from_previous_accepted_weights"
            and policy.optimizer_state_policy == "continue_adam",
            "Normal start requires full accepted weights+Adam continuation.",
        )
        from .execution_policy import validate_supported

        validate_supported(parsed.bootstrap_args)
        status: dict[str, Any] = {
            "action": action,
            "work_dir": str(root),
            "head": None,
            "candidate_parents": {},
            "accepted_datasets": [],
            "consumed_seconds": 0.0,
            "remaining_seconds": policy.max_elapsed_seconds,
            "last_endpoint": None,
            "profile": parsed.bootstrap_args.execution_profile,
            "payload_validation": "native preparation/restore/admission",
        }
    else:
        paths = MorpionBootstrapPaths.from_work_dir(root)
        require(
            not paths.launcher_pid_path.exists(),
            "Live/stale launcher registration requires explicit recovery.",
        )
        with ExitStack() as stack:
            if (root / "resource_monitor/owner.lock").exists():
                stack.enter_context(
                    _existing_lock(root / "resource_monitor/owner.lock")
                )
            stack.enter_context(
                _existing_lock(paths.pipeline_dir / ".growth_patch_consumer.lock")
            )
            config = bootstrap_config_from_dict(
                metadata.read(paths.bootstrap_config_path)
            )
            state = _run_state_from_dict(metadata.read(paths.run_state_path))
            policy = policy_from_metadata(config.metadata)
            require(
                policy is not None
                and policy.training_policy == "continue_from_previous_accepted_weights"
                and policy.optimizer_state_policy == "continue_adam",
                "Legacy/unsupported continuation policy; explicit migration required.",
            )
            assert policy is not None
            validate_continual_context(
                paths, state, policy, schedule_from_metadata(config.metadata)
            )
            require(
                state.metadata.get("durable_training") == {"schema_version": 1}
                and state.metadata.get("fenced_dataset") == {"schema_version": 1},
                "Unsupported accepted-result protocol.",
            )
            records = publication_records(state.metadata)
            require(
                bool(records)
                and len(records) <= 1024
                and records[-1].get("publication_version") == 3,
                "Current closed publication protocol required.",
            )
            from .live_state import KEY as LIVE_KEY

            if "sources" in state.metadata.get(LIVE_KEY, {}):
                head, active, producer = _live_head_preview(root, state, metadata)
            else:
                head = records[-1]
                require(
                    (
                        state.generation,
                        state.latest_runtime_checkpoint_path,
                        state.latest_tree_snapshot_path,
                    )
                    == (
                        head["generation"],
                        head["checkpoint_path"],
                        head["tree_snapshot_path"],
                    ),
                    "Run state differs from committed head.",
                )
                descriptor_path = inside(root, head["descriptor_path"])
                require(
                    metadata.digest(descriptor_path) == head["descriptor_sha256"],
                    "Committed descriptor changed.",
                )
                descriptor = metadata.read(descriptor_path)
                require(
                    descriptor["id"] == head["id"]
                    and descriptor["scientific_identity"]
                    == head["scientific_identity"],
                    "Committed head identity differs.",
                )
                require(
                    len(descriptor["files"]) <= 4096,
                    "Head dependency preview bound exceeded.",
                )
                for entry in descriptor["files"]:
                    require(
                        inside(descriptor_path.parent, entry["path"]).is_file(),
                        "Committed head dependency missing.",
                    )
                from .generation_publication_io import _active_evaluator_pin  # pylint: disable=protected-access

                active = _active_evaluator_pin(descriptor)
                require(
                    inside(root, str(state.latest_runtime_checkpoint_path)).is_dir(),
                    "Committed runtime checkpoint missing.",
                )
                producer = head["scientific_identity"]["producer"]["identity"]
            from .live_continuation_origin import effective_producer

            _source_identity(effective_producer(paths, state, producer), metadata)
            from .execution_policy import (
                KEY,
            )
            from .execution_policy import (
                policy_from_metadata as profile_from_metadata,
            )

            require(
                profile_from_metadata(config.metadata)
                == profile_from_metadata(state.metadata),
                "Execution profile differs from genesis.",
            )
            from .launcher import _scientific_args  # pylint: disable=protected-access

            saved = _scientific_args(MorpionBootstrapArgs(work_dir=root), config)
            _recipe(root, recipe, saved)
            parents, datasets = _references(root, state, metadata)
            names = list(config.evaluators.evaluators)
            require(
                len(names) <= 128 and set(parents) <= set(names),
                "Accepted candidate catalog differs or exceeds preview bound.",
            )
            from . import managed_sessions as managed

            managed_summary = managed.inspect(paths, config, state, metadata)
            if managed_summary is None:
                consumed, endpoint = _usage(root, metadata, state.generation)
                ceiling = policy.max_elapsed_seconds
            else:
                consumed, endpoint = (
                    managed_summary["consumed_seconds"],
                    managed_summary["last_endpoint"],
                )
                ceiling = managed_summary["authorized_seconds"]
            if additional_seconds is not None:
                require(
                    not recipe, "Renewal uses the persisted recipe; omit recipe flags."
                )
                renewal, duplicate = managed.plan_additional_time(
                    paths, managed_summary, additional_seconds, request_id
                )
                require(
                    expected_predecessor is None
                    or renewal.predecessor == expected_predecessor,
                    "Additional-time predecessor changed; preview again.",
                )
                if not duplicate:
                    ceiling += additional_seconds
            termination = state.metadata.get("experiment_termination")
            stop = termination or (
                "maximum_tree_nodes"
                if state.tree_size_at_last_save >= policy.max_tree_nodes
                else None
            )
            if (
                endpoint
                and (
                    managed_summary is None
                    or endpoint["reason"] not in managed.TIME_ENDS
                )
                and endpoint["reason"]
                in {
                    "operator_SIGINT",
                    "operator_SIGTERM",
                    "maximum_elapsed_time",
                    "maximum_tree_nodes",
                }
            ):
                stop = stop or endpoint["reason"]
            if (
                managed_summary is not None
                and managed_summary["status"] == "blocked/uncertain"
            ):
                stop = (
                    stop
                    or "Managed launch has uncertain completion; explicit recovery required."
                )
            if (
                managed_summary is not None
                and managed_summary["status"] == "accounting-finalization-required"
            ):
                stop = None
            if ceiling - consumed < 1 and not (
                managed_summary is not None
                and managed_summary["status"] == "accounting-finalization-required"
            ):
                stop = (
                    stop
                    or "native budget exhausted (less than one complete second remains)"
                )
            if duplicate and renewal is not None and managed_summary is not None:
                latest = managed.latest_request(paths, managed_summary, metadata)
                if latest[
                    "request_id"
                ] != renewal.request_id or managed.request_has_closed_successor(
                    managed_summary, latest
                ):
                    stop = "Additional-time request already completed; no work is launched for a later grant."
            status = {
                "action": select_action(
                    mode, empty=False, committed=True, terminal=stop is not None
                ),
                "work_dir": str(root),
                "head": {
                    "id": head["id"],
                    "generation": head["generation"],
                    "descriptor_sha256": head["descriptor_sha256"],
                },
                "configuration_sha256": bootstrap_config_sha256(config),
                "build": producer,
                "profile": config.metadata.get(KEY),
                "active_evaluator": active,
                "candidate_parents": {name: parents.get(name) for name in names},
                "accepted_datasets": datasets,
                "consumed_seconds": consumed,
                "remaining_seconds": max(0.0, ceiling - consumed),
                "managed_session": managed_summary,
                "last_endpoint": endpoint,
                "termination": termination,
                "no_work_reason": stop,
                "payload_validation": "metadata/presence preview only; native restore/admission verifies payload bytes",
            }
    if renewal is not None:
        status["additional_time"] = {
            "seconds": renewal.seconds,
            "request_id": renewal.request_id,
            "predecessor": renewal.predecessor,
            "already_admitted": duplicate,
        }
    monitor_script = root / "resource_monitor/supervisor.json"
    recorded = metadata.read(monitor_script) if monitor_script.exists() else None
    script = cluster_script or (Path(recorded["path"]) if recorded else None)
    require(
        script is not None,
        "First start requires --cluster-script; no supervisor is guessed.",
    )
    assert script is not None
    script = script.absolute()
    digest = metadata.digest(script)
    require(
        recorded is None
        or recorded == {"path": str(script.resolve()), "sha256": digest},
        "Supervisor changed from the recorded identity.",
    )
    status["supervisor"] = {"path": str(script), "sha256": digest}
    return status


def execute_start(
    work_dir: Path,
    mode: RunMode,
    recipe: Sequence[str],
    cluster_script: Path | None,
    *,
    additional_seconds: int | None = None,
    request_id: str | None = None,
    expected_predecessor: dict[str, Any] | None = None,
) -> int:
    """Fresh process only; reuse preparation then exec before configuring threads again."""
    plan = plan_start(
        work_dir,
        mode,
        recipe,
        cluster_script,
        additional_seconds=additional_seconds,
        request_id=request_id,
        expected_predecessor=expected_predecessor,
    )
    print(json.dumps(plan, indent=2), flush=True)
    if plan["action"] == "no-work":
        return 0
    root = Path(plan["work_dir"])
    script = Path(plan["supervisor"]["path"])
    if plan["action"] == "create":
        from .continual_operator import prepare_continual_experiment
        from .execution_profile import launcher_execution

        parsed = _recipe(root, recipe, None)
        from .learning_policy import MorpionContinualLearningPolicy

        with launcher_execution(parsed, process_start=True) as configured:
            assert isinstance(
                configured.continual_policy, MorpionContinualLearningPolicy
            )
            prepare_continual_experiment(
                configured.bootstrap_args,
                configured.continual_policy,
                managed_sessions=True,
            )
        # Preserve the exact parser input as evidence; saved effective configuration
        # remains the sole scientific authority on resume. Never reread the recipe file.
        from .derived.provenance import atomic_json

        atomic_json(
            root.with_name(root.name + "-inputs") / "recipe_argv.json",
            {"argv": list(recipe)},
        )
        command = [
            sys.executable,
            "-I",
            "-B",
            "-m",
            MODULE,
            "--work-dir",
            str(root),
            "--mode",
            "resume",
            "--cluster-script",
            str(script),
        ]
        return os.execv(sys.executable, command)
    from .continual_operator import run_monitored_continual_experiment
    from .execution_profile import launcher_execution
    from .launcher import launcher_args_from_cli

    args = launcher_args_from_cli([
        "--scientific",
        "--scientific-operation",
        "run-continuous",
        "--work-dir",
        str(root),
        "--cluster-script",
        str(script),
    ])
    # plan_start re-observes under the existing owners; native monitor/admission
    # reacquire and validate their own authority. No preview lease crosses launch.
    with launcher_execution(args, process_start=True):
        checked = plan_start(
            root,
            "resume",
            recipe,
            script,
            additional_seconds=additional_seconds,
            request_id=request_id,
            expected_predecessor=expected_predecessor,
        )
        if checked["action"] == "no-work":
            return 0
        from .managed_sessions import AdditionalTimeRequest

        grant = checked.get("additional_time")
        request = (
            None
            if grant is None
            else AdditionalTimeRequest(
                grant["seconds"], grant["request_id"], grant["predecessor"]
            )
        )
        run_monitored_continual_experiment(
            MorpionBootstrapPaths.from_work_dir(root), script, additional_time=request
        )
    return 0


def main() -> int:
    """Run the internal process entry without prepared-script dispatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["auto", "resume", "fresh"], default="auto")
    parser.add_argument("--cluster-script", type=Path)
    from .managed_sessions import positive_seconds

    parser.add_argument("--add-time", type=positive_seconds)
    parser.add_argument("--request-id")
    parser.add_argument("--managed-predecessor-json")
    parser.add_argument("recipe", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    recipe = args.recipe[1:] if args.recipe[:1] == ["--"] else args.recipe
    try:
        return execute_start(
            args.work_dir,
            args.mode,
            recipe,
            args.cluster_script,
            additional_seconds=args.add_time,
            request_id=args.request_id,
            expected_predecessor=json.loads(args.managed_predecessor_json)
            if args.managed_predecessor_json
            else None,
        )
    except (ValueError, TypeError, OSError, KeyError) as exc:
        print(f"Start refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
