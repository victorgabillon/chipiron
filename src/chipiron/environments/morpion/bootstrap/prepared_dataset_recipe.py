"""Resolve Dataset preparation from the same parent-independent candidate arguments."""

import os
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .candidate_preparation import PreparationRecipe, preparation_recipe

if TYPE_CHECKING:
    from pathlib import Path

    from .bootstrap_args import MorpionBootstrapArgs


OPTIONS = (
    "min_depth",
    "min_visit_count",
    "max_rows",
    "use_backed_up_value",
    "require_exact_or_terminal",
    "dataset_family_target_policy",
    "dataset_family_prediction_blend",
    "dataset_confidence_policy",
)


def dataset_options(args: MorpionBootstrapArgs) -> dict[str, Any]:
    """One exact extraction recipe for admission and source-owned live inputs."""
    options = {key: getattr(args, key) for key in OPTIONS}
    if args.dataset_target_source is not None:
        options["dataset_target_source"] = args.dataset_target_source
    if args.value_supervision_policy is not None:
        options["value_supervision_policy"] = args.value_supervision_policy
    if args.dataset_sampling_policy is not None:
        options.update(
            dataset_sampling_policy=args.dataset_sampling_policy,
            validation_fraction=args.validation_fraction,
            validation_seed=args.validation_seed,
        )
    return options


def dataset_recipe(args: MorpionBootstrapArgs, rows: Path) -> PreparationRecipe | None:
    """Resolve future Training inputs without constructing a continuation/parent."""
    if os.environ.get("CHIPIRON_SHARED_PREPARATION", "0") == "0":
        return None
    from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
        MorpionStreamingTrainingArgs,
    )

    from .candidate_resources import _integer
    from .cycle_training import (
        morpion_training_args_from_evaluator_spec,
        restrict_evaluators_config,
    )

    evaluators = restrict_evaluators_config(
        args.resolved_evaluators_config(), args.training_evaluator_names
    )
    streams = [
        MorpionStreamingTrainingArgs(
            training_args=replace(
                morpion_training_args_from_evaluator_spec(
                    spec=spec,
                    dataset_file=rows,
                    output_dir=rows.parent / "unused",
                    shuffle=args.shuffle,
                    validation_fraction=args.validation_fraction,
                    validation_seed=args.validation_seed,
                    device=args.training_device,
                ),
                stable_validation_split=args.continual_learning is not None,
            ),
            max_rows=args.training_max_rows,
            row_chunk_size=args.training_row_chunk_size,
        )
        for spec in evaluators.evaluators.values()
    ]
    return preparation_recipe(streams, serial=_integer("WORKERS", 1) == 1)
