"""One owner-run, bounded native selective-Growth diagnostic; no training."""

import json
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter


def main(output: Path) -> None:
    """Measure one fresh three-cycle trajectory including publication overhead."""
    os.environ["MORPION_LEADERBOARD_PATH"] = str(output / "leaderboard.json")
    import torch

    from chipiron.environments.morpion.bootstrap.action_comparison_publication import (
        iter_committed_action_chunks,
    )
    from chipiron.environments.morpion.bootstrap.action_comparisons import (
        action_comparison_diagnostics,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.config import (
        MorpionBootstrapRolloutConfig,
        MorpionBootstrapSearchConfig,
        bootstrap_config_from_args,
    )
    from chipiron.environments.morpion.bootstrap.generation_publication_io import (
        publication_records,
    )
    from chipiron.environments.morpion.bootstrap.model_activation import _runner
    from chipiron.environments.morpion.bootstrap.pipeline.stages import (
        run_pipeline_growth_stage,
    )
    from chipiron.environments.morpion.bootstrap.run_state import (
        load_bootstrap_run_state,
    )
    from chipiron.environments.morpion.bootstrap.scientific_publication_initialization import (
        initialize_scientific_experiment,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks import (
        MorpionRegressorArgs,
        build_morpion_regressor,
        save_morpion_model_bundle,
    )

    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(1)
    torch.manual_seed(101)
    seed = output / "seed-model"
    model_args = MorpionRegressorArgs(model_kind="linear")
    model = build_morpion_regressor(model_args)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    save_morpion_model_bundle(model, seed, model_args=model_args)
    args = MorpionBootstrapArgs(
        work_dir=output / "workspace",
        pipeline_mode="artifact_pipeline",
        training_export_mode="sharded",
        runtime_checkpoint_format="sharded",
        tree_branch_limit=12000,
        max_growth_steps_per_cycle=1,
        save_after_seconds=0.0,
        save_after_tree_growth_factor=1.0,
        dataset_confidence_policy="selected_value_v2",
        dataset_target_source="effective",
        use_backed_up_value=None,
        training_device="cpu",
        skip_evaluator_diagnostics=True,
        search=MorpionBootstrapSearchConfig(
            rollout=MorpionBootstrapRolloutConfig(
                enabled=True,
                max_extra_steps=128,
                random_seed=11,
                stop_on_existing_node=False,
                allocation_count=2,
                allocation_random_seed=29,
            )
        ),
    )
    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    started = perf_counter()
    state = initialize_scientific_experiment(
        args,
        bootstrap_config_from_args(args),
        seed_model=seed,
        initial_nodes=1,
        model_only_activation=False,
    )
    genesis_seconds = perf_counter() - started
    cycles = []
    growth_started = perf_counter()
    for _ in range(3):
        cycle_started = perf_counter()
        previous_generation = state.generation
        previous_cycle = state.cycle_index
        runner, _effective = _runner(paths, state)
        runner.set_unique_node_budget(4000)
        producer = publication_records(state.metadata)[-1]["scientific_identity"][
            "producer"
        ]["identity"]
        try:
            run_pipeline_growth_stage(
                args,
                runner,
                max_cycles=1,
                checkpoint_bound_receipts=True,
                durable_generation_publication=True,
                scientific_v2_producer=producer,
                closed_scientific_snapshot=True,
            )
        finally:
            runner.discard_uncommitted_runtime()
        state = load_bootstrap_run_state(paths.run_state_path)
        cycles.append({
            "generation": state.generation,
            "publication_advanced": state.generation == previous_generation + 1,
            "growth_cycle_advanced": state.cycle_index == previous_cycle + 1,
            "wall_seconds": perf_counter() - cycle_started,
            "tree": state.metadata.get("tree"),
        })
    growth_wall_seconds = perf_counter() - growth_started
    pipeline_wall_seconds = perf_counter() - started
    reader_started = perf_counter()
    chunks = tuple(iter_committed_action_chunks(paths.work_dir, state))
    parents = {parent.anchor_id: parent for chunk in chunks for parent in chunk.parents}
    merged = replace(
        chunks[0],
        parents=tuple(parents.values()),
        observations=tuple(row for chunk in chunks for row in chunk.observations),
    )
    metrics = action_comparison_diagnostics(merged)
    usable = metrics["usable_comparisons"]
    cycle_metrics = [
        cycle["tree"].get("action_comparison_metrics", {}) for cycle in cycles
    ]
    accepted_steps = sum(metrics["linoo_selections"] for metrics in cycle_metrics)
    collection_seconds = sum(
        metrics["attempted_collection_seconds"] for metrics in cycle_metrics
    )
    actual_bytes = sum(len(chunk.to_bytes()) for chunk in chunks)
    completed = accepted_steps > 0 and all(
        cycle["publication_advanced"] and cycle["growth_cycle_advanced"]
        for cycle in cycles
    )
    metrics.update({
        "trajectory_count": 1,
        "maximum_growth_cycles": 3,
        "linoo_selections": accepted_steps,
        "usable_comparisons_per_selection": usable / accepted_steps
        if accepted_steps
        else None,
        "usable_comparisons_per_hour": usable * 3600 / pipeline_wall_seconds,
        "usable_comparisons_per_growth_stage_hour": usable * 3600 / growth_wall_seconds,
        "pipeline_wall_seconds": pipeline_wall_seconds,
        "growth_stages_wall_seconds": growth_wall_seconds,
        "genesis_seconds": genesis_seconds,
        "authentication_reader_seconds": perf_counter() - reader_started,
        "attempted_collection_seconds": collection_seconds,
        "collection_fraction_of_pipeline": collection_seconds / pipeline_wall_seconds,
        "added_evidence_bytes": actual_bytes,
        "added_bytes_per_observation": actual_bytes / len(merged.observations)
        if merged.observations
        else None,
        "cycles": cycles,
        "denominator": "Complete fresh genesis and three ordinary Growth-stage wall times, including rejected/replayed effort, collection, checkpoint and publication; excludes seed creation and final reader audit.",
        "status": "PASS" if completed else "INCOMPLETE",
        "native_growth_completed": completed,
        "interpretation": "Small diagnostic sample only; observed rate is not a long-run forecast.",
    })
    (output / "DIAGNOSTIC.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    )
    if not completed:
        message = (
            "Three native Growth publications with accepted selections are required."
        )
        raise RuntimeError(message)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
