"""Finite real work under the installed native monitor, for entrypoint regression only."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from anemone.checkpoints import (
    build_search_checkpoint_payload,
    checkpoint_payload_to_jsonable,
    serialize_value,
)
from valanga.evaluations import Certainty

from chipiron.environments.morpion.bootstrap import promotion
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.continuous_contract import Policy
from chipiron.environments.morpion.bootstrap.execution_profile import launcher_execution
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    committed_evaluator,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    _scientific_args,
    launcher_args_from_cli,
    run_morpion_bootstrap_experiment,
)
from chipiron.environments.morpion.bootstrap.learning_schedule import (
    schedule_from_metadata,
)
from chipiron.environments.morpion.bootstrap.model_activation import (
    _runner,
    activation_completion,
)
from chipiron.environments.morpion.bootstrap.pipeline.stages import (
    run_pipeline_training_stage,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    transaction_state,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from tests.environments.morpion_fenced_dataset_helpers import run_dataset
from tests.environments.test_morpion_growth_activation_boundary import preparation_job
from tests.environments.test_morpion_prediction_origin_writes import tracked
from tests.environments.test_morpion_rolling_reevaluation import accepted, propose


def cold(
    paths: MorpionBootstrapPaths, *, include_payload: bool = True
) -> dict[str, Any]:
    """Restore native evidence; serialize the whole graph only for full comparisons."""
    state = load_bootstrap_run_state(paths.run_state_path)
    model, bundle = committed_evaluator(paths.work_dir, state)
    runner, effective = _runner(paths, state)
    try:
        runner.load_or_create(
            paths.work_dir / state.latest_runtime_checkpoint_path, bundle, effective
        )
        runner.validate_model_refresh_certificates()
        terminal = {}
        for node in runner.iter_profile_nodes():
            if node.state.is_game_over():
                value = node.tree_evaluation.direct_value
                assert value is not None and value.certainty == Certainty.TERMINAL
                terminal[str(node.id)] = checkpoint_payload_to_jsonable(
                    serialize_value(value)
                )
        tracker = runner.prediction_origins()
        origins = (
            None
            if tracker is None
            else {key: asdict(value) for key, value in tracker.current.items()}
        )
        if tracker is not None:
            evidence = tracked(paths)
            assert tracker.current == evidence.current_origins
            assert not (set(terminal) & set(tracker.current))
        observation = {
            "generation": state.generation,
            "nodes": state.tree_size_at_last_save,
            "model": model,
            "origins": origins,
            "terminal": terminal,
        }
        if include_payload:
            observation["payload"] = checkpoint_payload_to_jsonable(
                build_search_checkpoint_payload(
                    runner._runtime, state_codec=runner._state_codec
                )
            )
        return observation
    finally:
        runner.discard_uncommitted_runtime()


def run(root: Path) -> None:
    """Use public Growth dispatch and genuine Dataset/Training/promotion transactions."""
    paths = MorpionBootstrapPaths.from_work_dir(root)
    config = load_bootstrap_config(paths.bootstrap_config_path)
    schedule = schedule_from_metadata(config.metadata)
    assert isinstance(schedule, Policy)
    progressive = schedule.activation == "owned_cold_model_only_v1"
    parsed = launcher_args_from_cli([
        "--scientific",
        "--work-dir",
        str(root),
        "--pipeline-stage",
        "growth",
        "--max-cycles",
        "1",
        "--quiet-worker-startup",
    ])
    observations: dict[str, Any] = {"mode": schedule.activation, "rounds": []}
    with launcher_execution(parsed, process_start=True) as configured:
        args = _scientific_args(configured.bootstrap_args, config)
        assert (
            len(config.evaluators.evaluators) == 9
            if config.dataset.value_supervision_policy is None
            else len(config.evaluators.evaluators) == 1
        )
        initial = load_bootstrap_run_state(paths.run_state_path)
        initial_model = committed_evaluator(root, initial)[0]
        # A finite bounded fixture: comparisons must really promote, never force a winner.
        for _ in range(3):
            with preparation_job(paths, "growth"):
                run_morpion_bootstrap_experiment(parsed)
            state = load_bootstrap_run_state(paths.run_state_path)
            with preparation_job(paths, "dataset"):
                if config.dataset.value_supervision_policy is not None:
                    from chipiron.environments.morpion.bootstrap.prepared_dataset import (
                        reconcile,
                    )

                    reconcile(paths, args)
                run_dataset(args, generation=state.generation)
            with preparation_job(paths, "training"):
                assert (
                    run_pipeline_training_stage(
                        args, generation=state.generation
                    ).training_status
                    == "done"
                )
            with preparation_job(paths, "training"):
                promotion.service(paths, args, ttl_seconds=120, owner=None)
            before = load_bootstrap_run_state(paths.run_state_path)
            old = cold(paths, include_payload=False)
            with preparation_job(paths, "growth"):
                run_morpion_bootstrap_experiment(parsed)
            switched = load_bootstrap_run_state(paths.run_state_path)
            model = committed_evaluator(root, switched)[0]
            observations["rounds"].append({
                "source": state.generation,
                "generation": switched.generation,
                "model": model,
            })
            if model != initial_model:
                break
        else:
            message = "Finite real fixture did not earn a promotion"
            raise AssertionError(message)
        assert switched.generation == before.generation + 1
        assert switched.tree_size_at_last_save == before.tree_size_at_last_save
        completion = activation_completion(
            paths, switched, publication_records(switched.metadata)[-1]
        )
        if progressive:
            assert completion["mode"] == schedule.activation
            assert "refresh" not in completion
            assert cold(paths, include_payload=False)["origins"] == old["origins"]
        else:
            assert "refresh" in completion
        with preparation_job(paths, "growth"):
            run_morpion_bootstrap_experiment(parsed)
        grown = load_bootstrap_run_state(paths.run_state_path)
        assert grown.tree_size_at_last_save > switched.tree_size_at_last_save
        assert committed_evaluator(root, grown)[0] == model
        observations["switch"] = {
            "generation": switched.generation,
            "nodes": switched.tree_size_at_last_save,
            "model": model,
        }
        observations["grown"] = {
            "generation": grown.generation,
            "nodes": grown.tree_size_at_last_save,
        }
        if progressive:
            assert model is not None and initial_model is not None
            origins = tracked(paths)
            old_a = [
                key
                for key, origin in origins.current_origins.items()
                if key in old["origins"]
                and origin.evaluator_sha256 == initial_model["sha256"]
            ]
            new_b = [
                key
                for key, origin in origins.current_origins.items()
                if key not in old["origins"]
                and origin.kind == "growth_birth"
                and origin.evaluator_sha256 == model["sha256"]
            ]
            assert old_a and new_b
            observations["mixed_origins"] = {
                "old_a": len(old_a),
                "new_b": len(new_b),
                "initial_model": initial_model,
            }
            transaction = transaction_state(grown)
            assert transaction is not None
            # No proposal has been accepted yet; genesis has an explicit null cursor.
            assert transaction["accepted_cursor"] is None
            receipts = receipt_ledger(grown)
            assert not receipts
            with preparation_job(paths, "reevaluation"):
                assert propose(args, 100000).patch_written
            with preparation_job(paths, "growth"):
                run_morpion_bootstrap_experiment(parsed)
            final = load_bootstrap_run_state(paths.run_state_path)
            cursor = accepted(paths)
            ledger = receipt_ledger(final)
            assert len(ledger) == len(receipts) + 1
            receipt = ledger[cursor["last_patch_id"]]
            assert receipt.model_sha256 == model["sha256"]
            assert receipt.rows_applied > 0
            reevaluated_old = [
                key
                for key, origin in tracked(paths).current_origins.items()
                if key in old["origins"]
                and origin.kind
                == (
                    "ema_patch_v1"
                    if config.runtime.reevaluation_blend_alpha < 1
                    else "accepted_patch"
                )
                and origin.evaluator_sha256 == model["sha256"]
            ]
            assert reevaluated_old
            observations["accepted_cursor"] = cursor
            observations["reevaluation"] = {
                "patch_id": receipt.patch_id,
                "rows_applied": receipt.rows_applied,
                "pre_activation_nodes_updated": len(reevaluated_old),
            }
        restored = cold(paths)
        assert restored["terminal"], (
            "The fixture must exercise terminal values, not an empty assertion"
        )
        assert all(
            restored["terminal"][key] == value for key, value in old["terminal"].items()
        )
        observations["cold"] = restored
        (root.parent / "entry-observations.json").write_text(
            json.dumps(observations, sort_keys=True)
        )


def resume(root: Path) -> None:
    """Resume the same run through a second real monitored Growth invocation."""
    paths = MorpionBootstrapPaths.from_work_dir(root)
    expected = json.loads((root.parent / "entry-observations.json").read_text())
    parsed = launcher_args_from_cli([
        "--scientific",
        "--work-dir",
        str(root),
        "--pipeline-stage",
        "growth",
        "--max-cycles",
        "1",
        "--quiet-worker-startup",
    ])
    with launcher_execution(parsed, process_start=True):
        before = cold(paths)
        assert before == expected["cold"]
        config = load_bootstrap_config(paths.bootstrap_config_path)
        schedule = schedule_from_metadata(config.metadata)
        assert isinstance(schedule, Policy)
        assert schedule.activation == expected["mode"]
        with preparation_job(paths, "growth"):
            run_morpion_bootstrap_experiment(parsed)
        after = cold(paths)
        assert after["generation"] == before["generation"] + 1
        assert after["nodes"] > before["nodes"]
        assert after["model"] == before["model"]
        assert all(
            after["terminal"][key] == value for key, value in before["terminal"].items()
        )
        if before["origins"] is not None:
            assert all(
                after["origins"][key] == value
                for key, value in before["origins"].items()
            )
            assert any(
                key not in before["origins"]
                and origin["evaluator_sha256"] == before["model"]["sha256"]
                for key, origin in after["origins"].items()
            )
        (root.parent / "resume-observations.json").write_text(
            json.dumps(after, sort_keys=True)
        )


def main() -> None:
    """Entry for a short validation supervisor or a separate cold reader."""
    root = Path(sys.argv[2])
    operation = sys.argv[1]
    if operation == "session":
        # Both invocations keep the exact supervisor bytes recorded at creation.
        complete = root.parent / "entry-observations.json"
        operation = "resume" if complete.is_file() else "run"
    if operation == "run":
        run(root)
    elif operation == "resume":
        resume(root)
    else:
        paths = MorpionBootstrapPaths.from_work_dir(root)
        parsed = launcher_args_from_cli([
            "--scientific",
            "--work-dir",
            str(root),
            "--scientific-operation",
            "inspect",
        ])
        from chipiron.environments.morpion.bootstrap.execution_profile import (
            bootstrap_execution,
        )

        args = _scientific_args(
            parsed.bootstrap_args, load_bootstrap_config(paths.bootstrap_config_path)
        )
        with bootstrap_execution(args, process_start=True):
            Path(sys.argv[3]).write_text(json.dumps(cold(paths), sort_keys=True))


if __name__ == "__main__":
    main()
