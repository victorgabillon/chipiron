"""Fresh real neural/checkpoint/Dataset/Training fixtures for explicit activation."""

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from chipiron.environments.morpion.bootstrap import (
    MorpionBootstrapPaths,
    MorpionPipelineActiveModel,
    save_pipeline_active_model,
)
from chipiron.environments.morpion.bootstrap.config import (
    MorpionBootstrapRolloutConfig,
    MorpionBootstrapSearchConfig,
    bootstrap_config_from_args,
    bootstrap_config_sha256,
    bootstrap_config_to_dict,
)
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
from chipiron.environments.morpion.bootstrap.evaluator_config import (
    MorpionEvaluatorsConfig,
    MorpionEvaluatorSpec,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
)
from chipiron.environments.morpion.bootstrap.pipeline.stages import (
    run_pipeline_training_stage,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
)
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
    AnemoneMorpionSearchRunnerArgs,
    default_search_args,
)
from chipiron.environments.morpion.bootstrap.scientific_publication_initialization import (
    initialize_scientific_v2_publication,
)
from tests.environments.morpion_durable_v2_helpers import scientific_args
from tests.environments.morpion_fenced_dataset_helpers import run_dataset
from tests.environments.test_morpion_anemone_runner import _make_model_bundle

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.learning.target_policy import TargetSource


def setup_activation(
    root: Path,
    *,
    count: int = 4,
    layout: str = "sharded",
    seed_score: float | None = None,
    branch_limit: int = 100000,
    encoding: str | None = None,
    target_source: TargetSource | None = None,
    prediction_origin_tracking: bool = False,
    rolling_reevaluation: bool = False,
    model_only_activation: bool = False,
    blend_alpha: float = 1.0,
    queued_reevaluation: bool = False,
    rollout: MorpionBootstrapRolloutConfig | None = None,
) -> Any:
    """No historical inputs or fake checkpoints; train a tiny accepted candidate."""
    if model_only_activation or blend_alpha != 1:
        prediction_origin_tracking = True
        rolling_reevaluation = True
        target_source = target_source or "effective"
    args = replace(
        scientific_args(root),
        runtime_checkpoint_format=layout,
        tree_branch_limit=branch_limit,
        max_growth_steps_per_cycle=1,
        save_after_seconds=0.0,
        dataset_confidence_policy="selected_value_v2",
        require_exact_or_terminal=False,
        use_backed_up_value=False if target_source is None else None,
        dataset_target_source=target_source,
        skip_evaluator_diagnostics=True,
        training_device="cpu",
        queued_reevaluation=queued_reevaluation,
        search=MorpionBootstrapSearchConfig(
            rollout=rollout or MorpionBootstrapRolloutConfig()
        ),
        training_row_chunk_size=16,
        max_rows=8,
        validation_fraction=0.5,
        evaluators_config=MorpionEvaluatorsConfig(
            evaluators={
                "linear": MorpionEvaluatorSpec(
                    name="linear",
                    model_type="linear",
                    hidden_sizes=None,
                    num_epochs=1,
                    batch_size=4,
                    learning_rate=0.001,
                ),
            }
        ),
    )
    if prediction_origin_tracking:
        args = replace(args, reevaluation_blend_alpha=blend_alpha)
    paths = MorpionBootstrapPaths.from_work_dir(root)
    paths.ensure_directories()
    config = bootstrap_config_from_args(args)
    atomic_json(paths.bootstrap_config_path, bootstrap_config_to_dict(config))
    bundle = _make_model_bundle(root / "seed")
    if seed_score is not None:
        import torch

        from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
            load_morpion_model_bundle,
            save_morpion_model_bundle,
        )

        model, model_args, _ = load_morpion_model_bundle(bundle)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            list(model.parameters())[-1].fill_(seed_score)
        save_morpion_model_bundle(model, bundle, model_args=model_args)
    save_pipeline_active_model(
        MorpionPipelineActiveModel(
            generation=1,
            evaluator_name="seed",
            model_bundle_path="seed",
            updated_at_utc="now",
            source="external_seed",
            source_generation=1,
        ),
        paths.pipeline_active_model_path,
    )
    runner = AnemoneMorpionSearchRunner(
        AnemoneMorpionSearchRunnerArgs(
            search_args=default_search_args(rollout=args.search.rollout),
            random_seed=4,
            prediction_origin_tracking=prediction_origin_tracking,
            runtime_checkpoint_format=layout,
        )
    )
    from chipiron.environments.morpion.bootstrap.control import (
        MorpionBootstrapEffectiveRuntimeConfig,
    )

    runner.load_or_create(
        None,
        bundle,
        MorpionBootstrapEffectiveRuntimeConfig(
            branch_limit, args.reevaluation_blend_alpha
        ),
    )
    producer = {
        "revision": "atomic-activation-synthetic",
        "objective": "maximum_total_moves",
        "evaluator": artifact_digest(bundle),
        "config_sha256": bootstrap_config_sha256(config),
    }
    action_policy = runner.action_comparison_policy()
    if action_policy is not None:
        runner.configure_action_comparisons(
            run_id="selective-activation-fixture",
            source_identity={**producer, "initial_search_seed": "4"},
            generation=1,
        )
    while runner.current_tree_size() < count:
        runner.grow(1)
    checkpoint = root / (
        "source-checkpoint" if layout == "sharded" else "source.json.zst"
    )
    runner.save_checkpoint(checkpoint)
    science = runner.export_closed_scientific_snapshot(
        root / "source-science", generation=1, producer=producer, encoding=encoding
    )
    state = replace(
        initialize_bootstrap_run_state(),
        generation=1,
        last_save_unix_s=1e9,
        tree_size_at_last_save=runner.current_tree_size(),
        latest_runtime_checkpoint_path=paths.relative_to_work_dir(checkpoint),
        latest_tree_snapshot_path=paths.relative_to_work_dir(science),
        metadata={
            "bootstrap_config_hash": bootstrap_config_sha256(config),
            "bootstrap_effective_runtime": {
                "tree_branch_limit": branch_limit,
                "reevaluation_blend_alpha": args.reevaluation_blend_alpha,
            },
        },
    )
    action_data = runner.action_comparison_chunk()
    if not prediction_origin_tracking:
        runner.discard_uncommitted_runtime()
    state = initialize_scientific_v2_publication(
        paths,
        state,
        producer=producer,
        closed_scientific_snapshot=True,
        atomic_reevaluation=True,
        growth_scoring=True,
        fenced_dataset=True,
        durable_training=True,
        model_activation=True,
        prediction_origin_runner=runner if prediction_origin_tracking else None,
        rolling_reevaluation=rolling_reevaluation,
        model_only_activation=model_only_activation,
        action_comparison_data=action_data,
        action_comparison_policy=action_policy,
    )
    runner.discard_uncommitted_runtime()
    run_dataset(args)
    run_pipeline_training_stage(args, generation=1)
    return args, paths, state
