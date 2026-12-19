"""Finite integrated native lifecycle; invoked only by external entrypoint tests."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from chipiron.environments.morpion.bootstrap import promotion
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    receipt_ledger,
)
from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
from chipiron.environments.morpion.bootstrap.execution_profile import launcher_execution
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    committed_evaluator,
    publication_records,
    read_object,
)
from chipiron.environments.morpion.bootstrap.launcher import (
    _scientific_args,
    launcher_args_from_cli,
    run_morpion_bootstrap_experiment,
)
from chipiron.environments.morpion.bootstrap.pipeline.stages import (
    run_pipeline_training_stage,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    load_pipeline_training_status_file,
    load_reevaluation_patch,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.learning.value_supervision import (
    objective_name,
    supervision_metadata,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
    load_morpion_model_bundle,
)
from tests.environments import progressive_default_workload as original
from tests.environments.morpion_fenced_dataset_helpers import run_dataset
from tests.environments.test_morpion_growth_activation_boundary import preparation_job
from tests.environments.test_morpion_prediction_origin_writes import grow, tracked
from tests.environments.test_morpion_rolling_reevaluation import accepted, propose
from tests.environments.test_morpion_tracked_ema import cold as direct_cold


def training_evidence(paths: MorpionBootstrapPaths) -> list[dict[str, Any]]:
    """Verify accepted candidate-specific Adam and actual D validation metrics."""
    config = load_bootstrap_config(paths.bootstrap_config_path)
    results = []
    previous = None
    for path in sorted(paths.pipeline_dir.glob("generation_*/training_status.json")):
        status = load_pipeline_training_status_file(path)
        if status.status != "done":
            continue
        for name, result in status.evaluator_results.items():
            assert result.loss_name == objective_name(supervision_metadata("D"))
            assert result.num_validation_samples > 0
            bundle = Path(result.model_bundle_path)
            if not bundle.is_absolute():
                bundle = paths.work_dir / bundle
            _, _, manifest = load_morpion_model_bundle(bundle)
            continuation = manifest.metadata["continuation"]
            if previous is not None:
                assert continuation["loaded_previous_weights"]
                assert continuation["optimizer_state_loaded"]
                assert (
                    continuation["starting_weights_sha256"]
                    == previous["final_weights_sha256"]
                )
                assert (
                    continuation["starting_optimizer_step_count"]
                    == previous["final_optimizer_step_count"]
                )
            assert continuation["optimizer_steps"] > 0
            previous = continuation
            results.append(
                dict(
                    generation=status.generation,
                    name=name,
                    loss_name=result.loss_name,
                    validation_loss=result.validation_loss,
                    continuation=continuation,
                )
            )
    assert results and set(config.evaluators.evaluators) == {r["name"] for r in results}
    return results


def extend(root: Path) -> None:
    """Update an already averaged node with a second genuinely promoted model."""
    paths = MorpionBootstrapPaths.from_work_dir(root)
    config = load_bootstrap_config(paths.bootstrap_config_path)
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
    observations = json.loads((root.parent / "entry-observations.json").read_text())
    with launcher_execution(parsed, process_start=True) as active:
        args = _scientific_args(active.bootstrap_args, config)
        if config.runtime.reevaluation_blend_alpha < 1:
            first = committed_evaluator(
                root, load_bootstrap_run_state(paths.run_state_path)
            )[0]
            for _ in range(3):
                state = load_bootstrap_run_state(paths.run_state_path)
                with preparation_job(paths, "dataset"):
                    from chipiron.environments.morpion.bootstrap.prepared_dataset import (
                        reconcile,
                    )

                    reconcile(paths, args)
                    assert (
                        run_dataset(args, generation=state.generation).dataset_status
                        == "done"
                    )
                with preparation_job(paths, "training"):
                    assert (
                        run_pipeline_training_stage(
                            args, generation=state.generation
                        ).training_status
                        == "done"
                    )
                with preparation_job(paths, "training"):
                    promotion.service(paths, args, ttl_seconds=120, owner=None)
                with preparation_job(paths, "growth"):
                    run_morpion_bootstrap_experiment(parsed)
                model = committed_evaluator(
                    root, load_bootstrap_run_state(paths.run_state_path)
                )[0]
                if model != first:
                    break
            else:
                message = "Second bounded D comparison did not earn a promotion"
                raise AssertionError(message)
            before, _ = direct_cold(paths)
            prior = tracked(paths).current_origins
            with preparation_job(paths, "reevaluation"):
                assert propose(args, 100000).patch_written
            packet = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
            with preparation_job(paths, "growth"):
                run_morpion_bootstrap_experiment(parsed)
            after, events = direct_cold(paths)
            current = tracked(paths).current_origins
            common = [
                key
                for key, origin in current.items()
                if key in prior
                and prior[key].kind == "ema_patch_v1"
                and origin.kind == "ema_patch_v1"
                and origin != prior[key]
            ]
            assert common, (
                "Exercise the same node under two distinct accepted evaluators"
            )
            predictions = {r.node_id: r.direct_value for r in packet.rows}
            for key in common:
                assert prior[key].evaluator_sha256 != current[key].evaluator_sha256
                expected = 0.9 * before[key].score + 0.1 * predictions[key]
                assert after[key].score == expected
                entry = events[current[key].evidence_sha256]["blend"]["updates"][key]
                assert (
                    entry["previous"] == before[key].score
                    and entry["value"] == expected
                )
            assert direct_cold(paths) == (after, events)
            observations["second_blend"] = dict(
                nodes=common,
                model=model,
                patch=packet.patch_id,
                origins={k: asdict(current[k]) for k in common},
            )
            # A fresh cursor pass of the SAME inference model must only acknowledge.
            previous = direct_cold(paths)
            previous_origins = dict(tracked(paths).current_origins)
            previous_cursor = accepted(paths)
            with preparation_job(paths, "reevaluation"):
                assert propose(args, 100000).patch_written
            duplicate = load_reevaluation_patch(paths.pipeline_reevaluation_patch_path)
            with preparation_job(paths, "growth"):
                # Consumption happens inside a Growth cycle, not at startup.
                final = grow(args, paths)
            receipt = receipt_ledger(final)[duplicate.patch_id]
            head = publication_records(final.metadata)[-1]
            evidence = read_object(
                (root / head["descriptor_path"]).parent / "prediction_evidence.json"
            )
            accepted_patch = evidence["accepted_patch"]
            assert accepted_patch["receipt"] == asdict(receipt)
            disposition = accepted_patch["disposition"]
            # The historical receipt count includes certified reuse. Only
            # neural applications would give this model additional EMA weight.
            assert not disposition["applied"]
            assert disposition["repeated"]
            assert not disposition["missing"] and not disposition["protected"]
            assert receipt.rows_applied == len(disposition["certified_reuse"])
            assert not paths.pipeline_reevaluation_patch_path.exists()
            duplicate_values, duplicate_events = direct_cold(paths)
            duplicate_origins = tracked(paths).current_origins
            # Ordinary Growth can add nodes and birth evidence. It must not
            # change any previous direct value, observation origin or evidence.
            assert all(duplicate_values[k] == v for k, v in previous[0].items())
            assert all(duplicate_events[k] == v for k, v in previous[1].items())
            assert all(duplicate_origins[k] == v for k, v in previous_origins.items())
            cursor = accepted(paths)
            assert cursor["last_patch_id"] == duplicate.patch_id
            assert (
                cursor["completed_full_pass_count"]
                == previous_cursor["completed_full_pass_count"] + 1
            )
            assert direct_cold(paths) == (duplicate_values, duplicate_events)
            observations["duplicate_observation"] = dict(
                patch=duplicate.patch_id,
                rows_applied=receipt.rows_applied,
                ema_rows_applied=len(disposition["applied"]),
                certified_rows_reused=len(disposition["certified_reuse"]),
                repeated_predictions=len(disposition["repeated"]),
                previous_nodes_verified=len(previous[0]),
                completed_full_pass_count=cursor["completed_full_pass_count"],
            )
        observations["training"] = training_evidence(paths)
        observations["cold"] = original.cold(paths)
        (root.parent / "entry-observations.json").write_text(
            json.dumps(observations, sort_keys=True)
        )


def main() -> None:
    """Reuse the established start/resume/cold fixture without changing production scheduling."""
    root = Path(sys.argv[2])
    if (
        sys.argv[1] == "session"
        and not (root.parent / "entry-observations.json").exists()
    ):
        original.run(root)
        extend(root)
    else:
        original.main()


if __name__ == "__main__":
    main()
