"""Owner-run, read-only native checkpoint review before a source upgrade.

Run with the ORIGINAL installed scientific Python and -I -B. This script never
enables the queue, settles jobs, changes an installed package or launches work.
It uses the original native validators to establish what must survive migration.
"""

import argparse
import importlib.metadata
import json
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any


def write(path: Path, value: Any) -> None:
    """Write new review evidence, exclusively outside the scientific workspace."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def review(root: Path, evidence: Path) -> dict[str, Any]:
    """Verify saved tree, models, optimizer states and outstanding work read-only."""
    import torch

    import chipiron
    from chipiron.environments.morpion.bootstrap import continuous_publication
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
        observe_pending_patch,
        receipt_ledger,
    )
    from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
    from chipiron.environments.morpion.bootstrap.continuous_contract import (
        JobRecord,
    )
    from chipiron.environments.morpion.bootstrap.continuous_lifecycle import (
        dead,
        remaining,
    )
    from chipiron.environments.morpion.bootstrap.derived.provenance import inside
    from chipiron.environments.morpion.bootstrap.execution_profile import (
        bootstrap_execution,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        committed_evaluator,
        file_digest,
        publication_records,
        require,
        validate_capsule,
    )
    from chipiron.environments.morpion.bootstrap.launcher import _scientific_args
    from chipiron.environments.morpion.bootstrap.lifecycle import (
        _existing_lock,
        plan_start,
    )
    from chipiron.environments.morpion.bootstrap.managed_sessions import inspect
    from chipiron.environments.morpion.bootstrap.model_activation import _runner
    from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
        transaction_state,
        validate_proposal,
    )
    from chipiron.environments.morpion.bootstrap.run_state import (
        load_bootstrap_run_state,
    )
    from chipiron.environments.morpion.bootstrap.training_publication import (
        _proposal,
        _validate_continuation,
        latest_candidate_parents,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
        load_morpion_model_bundle,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
        optimizer_step_count,
    )

    require(
        Path(chipiron.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
        "Use the original installed scientific environment, without a source overlay.",
    )
    paths = MorpionBootstrapPaths.from_work_dir(root)
    # This authenticates original code/dependencies, recipe, receipt history and
    # candidate references. A clean user interrupt can still return no-work.
    preview = plan_start(root, "resume", [], None)
    write(evidence / "native-preview.json", preview)
    with ExitStack() as owners:
        owners.enter_context(_existing_lock(root / "resource_monitor/owner.lock"))
        owners.enter_context(
            _existing_lock(paths.pipeline_dir / ".growth_patch_consumer.lock")
        )
        config = load_bootstrap_config(paths.bootstrap_config_path)
        state = load_bootstrap_run_state(paths.run_state_path)
        require(
            "reevaluation_queue_v1" not in state.metadata,
            "Queue already enabled; review its upgrade receipt instead.",
        )
        summary = inspect(paths, config, state)
        require(
            summary is not None
            and summary["active"] is None
            and bool(summary["sessions"]),
            "Review requires a positively closed native session.",
        )
        write(evidence / "managed-session.json", summary)
        controls = [
            paths.run_state_path,
            paths.bootstrap_config_path,
            root / "resource_monitor/usage.json",
            root / "resource_monitor/supervisor.json",
        ]
        pending = paths.pipeline_reevaluation_patch_path
        if pending.exists():
            controls.append(pending)
        before = {str(p.relative_to(root)): file_digest(p) for p in controls}
        write(evidence / "controls-before.json", before)
        try:
            args = _scientific_args(MorpionBootstrapArgs(work_dir=root), config)
            with bootstrap_execution(args, process_start=True):
                records = publication_records(state.metadata)
                head = records[-1]
                print(
                    "Verifying saved checkpoint and prediction provenance.", flush=True
                )
                validate_capsule(root, head)
                ledger = receipt_ledger(state)
                active, _ = committed_evaluator(root, state)
                runner, effective = _runner(paths, state)
                try:
                    require(
                        state.latest_runtime_checkpoint_path is not None,
                        "Missing committed checkpoint.",
                    )
                    with torch.random.fork_rng(devices=[]):
                        runner.load_or_create(
                            inside(root, state.latest_runtime_checkpoint_path),
                            inside(root, active["path"]),
                            effective,
                            reevaluate_tree=False,
                        )
                    runner.validate_model_refresh_certificates()
                    size = runner.current_tree_size()
                    require(
                        size == state.tree_size_at_last_save, "Saved tree size differs."
                    )
                finally:
                    runner.discard_uncommitted_runtime()

                print("Verifying accepted weights and Adam states.", flush=True)
                parents = latest_candidate_parents(
                    paths, state, list(config.evaluators.evaluators)
                )
                require(
                    all(p is not None for p in parents.values()),
                    "Missing learned parent.",
                )
                models = {}
                for name, parent in parents.items():
                    proposal = _proposal(paths, parent["accepted_training"])
                    _validate_continuation(
                        paths, proposal["admission"], name, parent["model"]
                    )
                    bundle = inside(root, parent["model"]["path"])
                    with torch.random.fork_rng(devices=[]):
                        model, _, manifest = load_morpion_model_bundle(bundle)
                    # Exercise Adam's own loader without taking a training step.
                    optimizer = torch.optim.Adam(model.parameters())
                    optimizer.load_state_dict(
                        torch.load(
                            bundle / "optimizer.pt",
                            map_location="cpu",
                            weights_only=True,
                        )
                    )
                    steps = optimizer_step_count(optimizer)
                    require(
                        steps
                        == manifest.metadata["continuation"][
                            "final_optimizer_step_count"
                        ],
                        "Loaded Adam counter differs from the accepted bundle.",
                    )
                    models[name] = {
                        **parent,
                        "optimizer_sha256": file_digest(bundle / "optimizer.pt"),
                        "optimizer_steps": steps,
                        "continuation": manifest.metadata["continuation"],
                    }
                    del optimizer, model
                write(evidence / "accepted-models.json", models)

                transaction = transaction_state(state)
                write(evidence / "accepted-reevaluation.json", transaction)
                pending_record = None
                if pending.exists():
                    observed = observe_pending_patch(pending)
                    require(observed is not None, "Pending proposal disappeared.")
                    patch = observed.patch
                    accepted = ledger.get(patch.patch_id)
                    require(
                        accepted is None
                        or accepted.content_sha256 == observed.content_sha256,
                        "Retained proposal conflicts with its durable receipt.",
                    )
                    envelope = validate_proposal(
                        state,
                        patch,
                        work_dir=root,
                        duplicate_cursor_digest=None
                        if accepted is None
                        else accepted.accepted_cursor_sha256,
                    )
                    pending_record = {
                        "sha256": file_digest(pending),
                        "patch_id": patch.patch_id,
                        "rows": len(patch.rows),
                        "already_receipted": accepted is not None,
                        "envelope": envelope,
                    }
                write(evidence / "pending-reevaluation.json", pending_record)

                jobs = []
                if continuous_publication.enabled(state):
                    frame = continuous_publication.load_frame(paths, state)
                    for record in continuous_publication.slot_records(
                        paths, frame
                    ).values():
                        if not isinstance(record, JobRecord):
                            continue
                        dead(
                            paths, record
                        )  # positive identity check; no process action
                        budget = continuous_publication.read_record(
                            paths, record.payload.budget, frame.context
                        )
                        try:
                            remaining(paths, record)
                            refusal = None
                        except ValueError as exc:
                            refusal = str(exc)
                        jobs.append({
                            "id": record.payload.id,
                            "stage": record.payload.stage,
                            "status": record.payload.status,
                            "original_clock": continuous_publication.read_ref(
                                paths, budget.payload.clock_evidence
                            ),
                            "resume_refusal": refusal,
                        })
                write(evidence / "interrupted-jobs.json", jobs)
                return {
                    "contract": "queue_source_upgrade_readonly_review_v1",
                    "work_dir": str(root),
                    "head": head,
                    "tree_nodes": size,
                    "active_model": active,
                    "candidate_count": len(models),
                    "previous_close": summary["sessions"][-1],
                    "authorized_seconds": summary["authorized_seconds"],
                    "consumed_seconds": summary["consumed_seconds"],
                    "remaining_seconds": summary["authorized_seconds"]
                    - summary["consumed_seconds"],
                    "native_preview_action": preview["action"],
                    "native_preview_reason": preview.get("no_work_reason"),
                    "interrupted_jobs": jobs,
                    "queue_enabled": False,
                    "migration_applied": False,
                    "launch_ready": False,
                    "next_gate": "Review source transition, interrupted-job disposition and integrated qualification.",
                }
        finally:
            after = {str(p.relative_to(root)): file_digest(p) for p in controls}
            write(evidence / "controls-after.json", after)
            require(
                before == after, "Scientific controls changed during read-only review."
            )


def main() -> int:
    """Check review resources and save evidence outside the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    root, evidence = args.work_dir.resolve(), args.evidence.resolve()
    if (
        evidence.is_relative_to(root)
        or not evidence.is_dir()
        or any(evidence.iterdir())
    ):
        message = "Pass an empty evidence directory outside the experiment."
        raise ValueError(message)
    # Reader scratch belongs to the wrapper's sibling directory, not this folder.
    source = Path(__file__).resolve().parents[1]
    free = shutil.disk_usage(root).free
    if free < 24 * 1024**3 or shutil.disk_usage(evidence).free < 4 * 1024**3:
        message = "Need 4 GiB review scratch plus the experiment's 20 GiB free-space floor; no deletion."
        raise ValueError(message)
    write(
        evidence / "source.json",
        {
            "checkout": str(source),
            "git_identity": subprocess.check_output(
                ["git", "rev-parse", "HEAD", "HEAD^{tree}"], cwd=source, text=True
            ).splitlines(),
            "python": sys.executable,
            "version": sys.version,
            "packages": {
                name: importlib.metadata.version(name)
                for name in (
                    "chipiron",
                    "torch",
                    "algorhino-anemone",
                    "atomheart",
                    "valanga",
                )
            },
            "free_disk_bytes": shutil.disk_usage(root).free,
        },
    )
    started = time.monotonic()
    try:
        result = review(root, evidence)
    except Exception as exc:
        write(
            evidence / "failure.json", {"type": type(exc).__name__, "message": str(exc)}
        )
        raise
    result["review_elapsed_seconds"] = time.monotonic() - started
    write(evidence / "REVIEW.json", result)
    print(
        f"Read-only checkpoint review completed: {evidence / 'REVIEW.json'}", flush=True
    )
    print("No migration or scientific continuation started.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
