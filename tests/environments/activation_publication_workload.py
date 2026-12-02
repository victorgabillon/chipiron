"""Spawned publishers synchronized inside real evaluator work, never fake values."""

import json
import os
import time
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    committed_evaluator,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.model_activation import activate_model
from chipiron.environments.morpion.bootstrap.pipeline.stages import (
    run_pipeline_training_stage,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    load_reevaluation_patch,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
)
from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
    MorpionRegressorMasterEvaluator,
)
from chipiron.learning.torch_runtime import (
    configure_torch_process_threads,
    torch_execution_profile,
    torch_execution_profile_info,
)
from tests.environments.growth_publication_workload import cold_restore
from tests.environments.morpion_fenced_dataset_helpers import run_dataset

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.learning.torch_runtime import TorchExecutionProfileInfo


def worker(
    args: Any,
    evidence: Path,
    stage: str,
    entered: Any,
    release: Any,
    profile: TorchExecutionProfileInfo,
) -> None:
    """Use isolated process groups, with test-only barriers inside actual computation."""
    os.setsid()
    with (evidence / (stage + ".log")).open("w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        configure_torch_process_threads(
            intra_op=profile.intra_op_threads, inter_op=profile.inter_op_threads
        )
        with torch_execution_profile(profile.effective):
            actual = torch_execution_profile_info()
            (evidence / (stage + "-profile-receipt.json")).write_text(
                json.dumps({
                    "pid": os.getpid(),
                    "expected": profile.to_metadata(),
                    "actual": actual.to_metadata(),
                })
            )
            assert actual == profile, (
                "Spawned worker changed the fixture's Torch profile"
            )
            _run(args, evidence, stage, entered, release)


def _run(args: Any, evidence: Path, stage: str, entered: Any, release: Any) -> None:
    """Run one bounded test stage against the shared synthetic workspace."""
    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    if stage == "cold":
        cold_restore(args, evidence)
        return
    if stage == "reevaluation":
        from tests.environments.test_morpion_model_activation_edges import propose

        assert propose(args).patch_written
        (evidence / "late-proposal.json").write_bytes(
            paths.pipeline_reevaluation_patch_path.read_bytes()
        )
        return
    if stage in {"dataset", "training"}:
        generation = load_bootstrap_run_state(paths.run_state_path).generation
        run_dataset(args, generation=generation)
        if stage == "training":
            result = run_pipeline_training_stage(args, generation=generation)
            assert result.training_status == "done"
        state = load_bootstrap_run_state(paths.run_state_path)
        record = next(
            r
            for r in publication_records(state.metadata)
            if r["generation"] == generation
        )
        assert "accepted_dataset" in record
        (evidence / "worker-acceptance-receipt.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "at_ns": time.monotonic_ns(),
                    "source_generation": generation,
                    "dataset": record["accepted_dataset"],
                    "training": record.get("accepted_training"),
                    "ready": record.get("continuous_ready"),
                    "evaluator": committed_evaluator(paths.work_dir, state)[0],
                },
                indent=2,
            )
        )
        return
    request = json.loads((evidence / "request.json").read_text())
    real_refresh = AnemoneMorpionSearchRunner.refresh_model_estimates
    real_switch = AnemoneMorpionSearchRunner.switch_model_evaluator
    real_batch = MorpionRegressorMasterEvaluator.evaluate_batch_items
    armed = False
    paused = False
    refreshes = []

    def pause() -> None:
        nonlocal paused
        if paused:
            return
        paused = True
        (evidence / "private-work-receipt.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "at_ns": time.monotonic_ns(),
                    "stage": stage,
                    "authority": json.loads(paths.run_state_path.read_text()),
                },
                indent=2,
            )
        )
        entered.set()
        assert release.wait(120), "Publisher did not complete during private activation"

    def batch(*a: Any, **kw: Any) -> Any:
        result = real_batch(*a, **kw)
        if armed:
            pause()  # Real candidate inference finished; full refresh is still on the stack.
        return result

    def refresh(*a: Any, **kw: Any) -> Any:
        nonlocal armed
        armed = True
        try:
            result = real_refresh(*a, **kw)
            assert paused, "No real model inference observed"
            state = load_bootstrap_run_state(paths.run_state_path)
            pending = (
                load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
                if paths.pipeline_reevaluation_patch_path.exists()
                else None
            )
            refreshes.append({
                "at_ns": time.monotonic_ns(),
                "pid": os.getpid(),
                "generation": state.generation,
                "pending_patch_id": None if pending is None else pending.patch_id,
                "receipts": list(receipt_ledger(state)),
            })
            (evidence / "refresh-finished-receipt.json").write_text(
                json.dumps({**refreshes[-1], "refreshes": refreshes})
            )
            return result
        finally:
            armed = False

    def switch(*a: Any, **kw: Any) -> Any:
        result = real_switch(*a, **kw)
        pause()
        return result

    with (
        patch.object(MorpionRegressorMasterEvaluator, "evaluate_batch_items", batch),
        patch.object(AnemoneMorpionSearchRunner, "refresh_model_estimates", refresh),
        patch.object(AnemoneMorpionSearchRunner, "switch_model_evaluator", switch),
    ):
        if stage == "continuous":
            from chipiron.environments.morpion.bootstrap.promotion import (
                activate_at_boundary,
            )

            activate_at_boundary(paths)
        else:
            activate_model(paths, request)
    (evidence / "activation-finished-receipt.json").write_text(
        json.dumps({"at_ns": time.monotonic_ns(), "pid": os.getpid()})
    )
