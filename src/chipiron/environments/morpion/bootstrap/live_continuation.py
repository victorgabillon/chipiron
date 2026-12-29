"""Prepare one independently owned continuation of a failed complete live cut.

This copies authenticated native state, never runs genesis or replays post-cut
work. The ordinary operator and native cold restore remain the only execution
path. Failed originals and receipts are read-only; a deterministic sibling
prevents allocating the same remaining credit to multiple descendants.
"""

import math
import shutil
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import managed_sessions
from .bootstrap_paths import MorpionBootstrapPaths
from .config import bootstrap_config_sha256, load_bootstrap_config
from .continuous_contract import Source
from .derived.provenance import atomic_json, inside
from .fork import PreparationBudget, _copy, _stage_owner
from .fork_upgrade import compatible_producer
from .generation_publication_io import (
    capsule_lease,
    file_digest,
    growth_receipt_ownership,
    object_digest,
    publication_records,
    publish_directory_if_absent,
    read_committed_descriptor,
    read_object,
    require,
    sync_artifact,
)
from .learning_policy import policy_from_metadata
from .lifecycle import _existing_lock
from .lifecycle_metadata import Metadata, regular_files, source_identity
from .live_continuation_origin import (
    CONTRACT,
    KEY,
    MANAGED,
    checkpoint_reserve,
    read_origin,
    validate_reserve,
)
from .live_source import read_source, record_at
from .record_archive import NAMESPACE, read_record_witness
from .run_state import load_bootstrap_run_state, save_bootstrap_run_state
from .worker_result_io import check_declared_closure, scientific_identity

if TYPE_CHECKING:
    from collections.abc import Iterator


def _prepared_equivalence(
    paths: MorpionBootstrapPaths, state: Any, budget: PreparationBudget
) -> dict[str, list[str]]:
    """Replay only retained consumer preparation when its code fence changed.

    Preserve the original Ready and every original byte. Reuse the native builder
    once and require exact tensor and split bytes before accepting a new runtime.
    """
    from tempfile import TemporaryDirectory

    from chipiron.environments.morpion.players.evaluators.neural_networks.training.shared_preparation import (
        _Budget,
        _Recipe,
        _verify,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.shared_preparation_builder import (
        build_shared_bundle,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.state_split_cache_identity import (
        semantic_fingerprint,
    )

    from .prepared_dataset_storage import directory, entries

    proofs = {}
    current = semantic_fingerprint()
    for key in entries(state):
        root = directory(paths, key)
        entry = root / ".rows.jsonl.shared-preparation-v1/entry"
        if not entry.exists():
            continue
        limits = replace(
            _Budget.configured(),
            scratch_bytes=budget.plan["preparation_limits"]["scratch_mb"] * 2**20,
            headroom_bytes=budget.plan["preparation_limits"]["free_mb"] * 2**20,
        )
        complete = _verify(entry, limits)
        identity = complete["identity"]
        if identity["semantics"] == current:
            continue
        raw = identity["recipe"]
        recipe = _Recipe(
            float.fromhex(raw["fraction"]),
            raw["seed"],
            raw["max_rows"],
            raw["entity_max_tokens"],
        )
        require(recipe.identity() == raw, "Prepared scientific recipe changed.")
        require(
            file_digest(root / "rows.jsonl") == identity["source"],
            "Prepared rows changed.",
        )
        budget.check()
        with TemporaryDirectory(
            prefix="input-equivalence-", dir=paths.work_dir
        ) as temporary:
            rebuilt = Path(temporary)
            build_shared_bundle(root / "rows.jsonl", rebuilt, recipe, limits, 128)
            budget.check()
            for name in ("flat.pt", "relational.pt", "split.json"):
                require(
                    file_digest(rebuilt / name) == complete["files"][name]["sha256"],
                    "Corrected software changed prepared scientific inputs.",
                )
        proofs[file_digest(entry / "complete.json")] = [identity["semantics"], current]
    return proofs


@contextmanager
def _capture(
    parent: Path, seconds: int, reserve_seconds: int | None = None
) -> Iterator[tuple[dict[str, Any], Any, Any]]:
    root = parent.expanduser().resolve()
    paths = MorpionBootstrapPaths.from_work_dir(root)
    require(
        isinstance(seconds, int)
        and not isinstance(seconds, bool)
        and 0 < seconds <= 43200,
        "Invalid continuation credit.",
    )
    with (
        _existing_lock(root / "resource_monitor/owner.lock"),
        growth_receipt_ownership(paths, create=False),
        ExitStack() as pins,
    ):
        config = load_bootstrap_config(paths.bootstrap_config_path)
        state = load_bootstrap_run_state(paths.run_state_path)
        require(
            state.metadata.get("live_checkpoint_v1", {}).get("closure")
            and state.metadata.get("experiment_termination") is None
            and not paths.control_path.exists(),
            "A complete nonterminal live cut without mutable control overrides is required.",
        )
        endpoint = managed_sessions.failed_live_endpoint(paths, config, state)
        data, close = endpoint["data"], endpoint["close"]
        remaining = math.floor(data["authorized_seconds"] - close["consumed_seconds"])
        require(seconds <= remaining, "Continuation would renew consumed credit.")
        for record in publication_records(state.metadata):
            pins.enter_context(
                capsule_lease(
                    root, record["id"], version=3, create=False, nonblocking=True
                )
            )
        check_declared_closure(paths, state)
        require(state.latest_runtime_checkpoint_path is not None, "Missing native cut.")
        assert state.latest_runtime_checkpoint_path is not None
        sidecar = read_object(
            inside(root, state.latest_runtime_checkpoint_path).parent
            / "prediction_origins.json"
        )
        require(
            sidecar["contract"] == "native_live_cut_v1"
            and sidecar["scientific_sha256"] == scientific_identity(state)
            and sidecar["origins"]["next_generation"] == state.generation + 1,
            "Native checkpoint differs from its accepted scientific state.",
        )
        selected = record_at(state, state.generation)
        producer = read_source(paths, state, Source.from_metadata(selected["source"]))[
            "producer"
        ]
        from .live_continuation_origin import effective_producer

        # A previous explicit descendant may itself need a later bug correction.
        producer = effective_producer(paths, state, producer)
        compatible_producer(
            read_committed_descriptor(root, publication_records(state.metadata)[-1])[
                "scientific_identity"
            ]["producer"]
        )
        target_producer = {
            **producer,
            **source_identity(
                producer, Metadata(), changed_packages=frozenset({"chipiron"})
            ),
        }
        root_hash = file_digest(paths.run_state_path)
        token = object_digest({
            "enrollment": data["enrollment_id"],
            "launch": data["active"],
            "root": root_hash,
        })[:16]
        target = root.with_name(f"{root.name}-continued-{token}")
        credit = {
            "authorized_seconds": data["authorized_seconds"],
            "parent_consumed_seconds": close["consumed_seconds"],
            "charged_seconds": data["authorized_seconds"] - seconds,
            "remaining_seconds": seconds,
        }
        request = {
            "parent": str(root),
            "parent_root_sha256": root_hash,
            "launch": data["active"],
            "endpoint": close,
            "target": str(target),
            "credit": credit,
            "source_producer": producer,
            "target_producer": target_producer,
        }
        prior_reserve = checkpoint_reserve(
            paths, state, config.runtime.live_checkpoint_reserve_seconds
        )
        selected_reserve = prior_reserve if reserve_seconds is None else reserve_seconds
        if (
            reserve_seconds is not None
            or prior_reserve != config.runtime.live_checkpoint_reserve_seconds
        ):
            validate_reserve(
                prior_reserve,
                selected_reserve,
                config.runtime.live_checkpoint_seconds,
                seconds,
            )
            request["checkpoint_reserve"] = {
                "before": prior_reserve,
                "after": selected_reserve,
            }
        refs = {
            item["path"]: item
            for item in state.metadata["live_checkpoint_v1"]["closure"]
        }
        from .prepared_dataset_storage import entries, ready_descriptor

        # Older cuts omitted these small descriptors from their file inventory,
        # but their exact Ref is authenticated by the selected checkpoint state.
        # Preserve the original bytes; never regenerate a Ready or import a newer one.
        for prepared in entries(state).values():
            if prepared.get("ready") is not None:
                ready_descriptor(paths, prepared)
                ref = prepared["ready"]
                require(
                    refs.get(ref["path"], ref) == ref,
                    "Checkpoint Ready identity differs.",
                )
                refs[ref["path"]] = ref
        evidence_names = [
            "run_state.json",
            "bootstrap_config.json",
            "resource_monitor/usage.json",
        ]
        identifier = endpoint["launch"]["native_session"]
        evidence_names.extend(
            f"resource_monitor/{kind}_{identifier}.json"
            for kind in ("session", "decision")
        )
        evidence_names.extend(
            paths.relative_to_work_dir(path)
            for path in regular_files(root / "resource_monitor/managed_v1/objects")
        )
        from .continuous_publication import reference

        evidence = {
            name: reference(paths, inside(root, name)).to_metadata()
            for name in evidence_names
        }
        records = {}
        for path in sorted((root / NAMESPACE).glob("*.json")):
            value = read_object(path)
            read_record_witness(path, run_id=value["record"]["run_id"])
            records[paths.relative_to_work_dir(path)] = reference(
                paths, path
            ).to_metadata()
        refs.update(records)
        total = sum(ref["bytes"] for ref in refs.values()) + sum(
            ref["bytes"] for ref in evidence.values()
        )
        policy = policy_from_metadata(config.metadata)
        assert policy is not None
        native_sizes: dict[str, int] = {}
        for name, ref in refs.items():
            if "/.rows.jsonl.shared-preparation-v1/entry/" in name:
                native_root = name.split("/.rows.jsonl.shared-preparation-v1/")[0]
                native_sizes[native_root] = (
                    native_sizes.get(native_root, 0) + ref["bytes"]
                )
        temporary = 3 * max(native_sizes.values(), default=0) + 32 * 2**20
        require(
            temporary <= policy.max_scratch_mb * 2**20,
            "Native input equivalence exceeds inherited scratch allowance.",
        )
        output = total + temporary + 8 * 2**20
        require(
            output < policy.max_workspace_mb * 2**20,
            "Continuation exceeds inherited workspace allowance.",
        )
        plan = {
            "action": "continue-live",
            "request": request,
            "request_sha256": object_digest(request),
            "target": str(target),
            "token": token,
            "files": refs,
            "evidence": evidence,
            "config_hash": bootstrap_config_sha256(config),
            "estimated_source_read_bytes": 4 * total + 64 * 2**20,
            "reserved_output_bytes": output,
            "temporary_preparation_bytes": temporary,
            "preparation_limits": {
                "seconds": min(policy.job_budget_seconds, 1800),
                "rss_mb": policy.max_group_rss_mb,
                "workspace_mb": policy.max_workspace_mb,
                "scratch_mb": policy.max_scratch_mb,
                "free_mb": policy.min_free_disk_mb,
                "available_ram_mb": policy.min_available_ram_mb,
            },
        }
        yield plan, config, state
        require(
            file_digest(paths.run_state_path) == root_hash,
            "Parent cut changed during continuation.",
        )
        require(
            managed_sessions.failed_live_endpoint(paths, config, state) == endpoint,
            "Parent endpoint changed during continuation.",
        )


def continue_live(
    parent: Path,
    seconds: int,
    *,
    dry_run: bool = False,
    checkpoint_reserve_seconds: int | None = None,
) -> dict[str, Any]:
    """Prepare, or acknowledge, the sole independently owned failed-cut descendant."""
    with _capture(parent, seconds, checkpoint_reserve_seconds) as (plan, config, state):
        target = Path(plan["target"])
        require(not target.is_symlink(), "Symlinked continuation destination.")
        if target.exists():
            paths = MorpionBootstrapPaths.from_work_dir(target)
            existing_origin = read_origin(
                paths, load_bootstrap_run_state(paths.run_state_path)
            )
            require(
                existing_origin is not None
                and existing_origin["request_sha256"] == plan["request_sha256"],
                "Conflicting or incomplete existing continuation.",
            )
            return {
                "action": "existing-continuation",
                "target": str(target),
                "allocated_seconds": seconds,
            }
        if dry_run:
            return {k: v for k, v in plan.items() if k not in {"files", "evidence"}}
        require(
            shutil.disk_usage(target.parent).free - plan["reserved_output_bytes"]
            >= plan["preparation_limits"]["free_mb"] * 2**20,
            "Insufficient free space for independent continuation and inherited floor.",
        )
        stage = target.with_name(f".{target.name}.fork-live")
        require(
            not stage.exists(),
            "An incomplete continuation requires explicit recovery; no duplicate attempt.",
        )
        stage.mkdir()
        (stage / "resource_monitor").mkdir()
        (stage / "resource_monitor/owner.lock").touch(exist_ok=False)
        budget = PreparationBudget(plan, stage)
        with _stage_owner(stage):
            budget.check()
            from chipiron.environments.morpion.players.evaluators.neural_networks.training.shared_preparation import (
                _ownership,
            )

            from .prepared_dataset_storage import directory, entries

            stage_paths = MorpionBootstrapPaths.from_work_dir(stage)
            for key in entries(state):
                native = (
                    directory(stage_paths, key) / ".rows.jsonl.shared-preparation-v1"
                )
                native.parent.mkdir(parents=True, exist_ok=True)
                with _ownership(native):
                    pass
            root = parent.expanduser().resolve()
            for name, ref in plan["files"].items():
                _copy(inside(root, name), stage / name, budget)
                require(
                    file_digest(stage / name) == ref["sha256"],
                    "Copied cut dependency differs.",
                )
            evidence = []
            prefix = f"genesis/live-continuation/{plan['token']}"
            for name, ref in plan["evidence"].items():
                destination = stage / prefix / "parent" / name
                _copy(inside(root, name), destination, budget)
                require(
                    file_digest(destination) == ref["sha256"],
                    "Copied failure evidence differs.",
                )
                evidence.append({
                    "path": destination.relative_to(stage).as_posix(),
                    "sha256": ref["sha256"],
                })
            enrollment = managed_sessions.capability(target)
            origin: dict[str, Any] = {
                "contract": CONTRACT,
                "request": plan["request"],
                "request_sha256": plan["request_sha256"],
                "target": str(target),
                "config_hash": plan["config_hash"],
                "parent_capability": config.metadata[MANAGED],
                "enrollment": enrollment,
                "source_producer": plan["request"]["source_producer"],
                "target_producer": plan["request"]["target_producer"],
                "credit": plan["request"]["credit"],
                "evidence": evidence,
                "prepared_inputs": _prepared_equivalence(stage_paths, state, budget),
            }
            origin_path = stage / prefix / "origin.json"
            atomic_json(origin_path, origin)
            ref = {
                "path": origin_path.relative_to(stage).as_posix(),
                "sha256": file_digest(origin_path),
            }
            data = {
                **state.metadata[MANAGED],
                **enrollment,
                "authorized_seconds": origin["credit"]["authorized_seconds"],
                "consumed_seconds": origin["credit"]["charged_seconds"],
                "grants": [],
                "sessions": [],
                "active": None,
                KEY: ref,
            }
            from .continuous_publication import reference

            stage_paths = MorpionBootstrapPaths.from_work_dir(stage)
            stage_paths.ensure_directories()
            with growth_receipt_ownership(stage_paths):
                pass
            closure = dict(plan["files"])
            for item in [ref, *evidence]:
                added = reference(stage_paths, stage / item["path"])
                closure[added.path] = added.to_metadata()
            proposed = replace(
                state,
                metadata={
                    **state.metadata,
                    MANAGED: data,
                    "live_checkpoint_v1": {
                        **state.metadata["live_checkpoint_v1"],
                        "closure": [closure[name] for name in sorted(closure)],
                    },
                },
            )
            require(
                scientific_identity(proposed) == scientific_identity(state),
                "Continuation changed scientific state.",
            )
            save_bootstrap_run_state(proposed, stage / "run_state.json", durable=True)
            atomic_json(
                stage / "resource_monitor/usage.json",
                {"elapsed_seconds": data["consumed_seconds"], KEY: ref},
            )
            budget.check()
            check_declared_closure(MorpionBootstrapPaths.from_work_dir(stage), proposed)
            # Recheck original root/endpoint and all copied identities before visibility.
            require(
                file_digest(root / "run_state.json")
                == plan["request"]["parent_root_sha256"],
                "Parent root changed before publication.",
            )
            require(
                managed_sessions.failed_live_endpoint(
                    MorpionBootstrapPaths.from_work_dir(root), config, state
                )["close"]
                == plan["request"]["endpoint"],
                "Failure endpoint changed before publication.",
            )
            sync_artifact(stage, stage.parent)
            publish_directory_if_absent(stage, target, target.parent)
        paths = MorpionBootstrapPaths.from_work_dir(target)
        managed_sessions.inspect(paths, config, proposed)
        return {
            "action": "prepared-continuation",
            "target": str(target),
            "remaining_seconds": seconds,
            "request_sha256": plan["request_sha256"],
        }
