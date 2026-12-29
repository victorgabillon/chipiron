"""Explicit optional search selection; scientific ownership stays in Bootstrap."""

import sys
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from .generation_publication_io import require
from .native_identity import native_extension, native_producer_fields
from .pipeline_config import SCIENTIFIC_SEARCH_SEED

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
        MorpionRegressorMasterEvaluator,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
        MorpionRegressor,
    )

    from .bootstrap_args import MorpionBootstrapArgs
    from .config import MorpionBootstrapConfig
    from .runtime.runner import AnemoneMorpionSearchRunnerArgs


__all__ = [
    "construct_search_runner",
    "native_extension",
    "native_producer_fields",
    "validate_native_model",
    "validate_search_backend",
]


def validate_search_backend(
    args: MorpionBootstrapArgs, config: MorpionBootstrapConfig | None = None
) -> None:
    """Reject unsupported native recipes before creating or mutating a workspace."""
    search = args.search if config is None else config.search
    if search.backend == "python":
        require(
            args.runtime_checkpoint_format != "native-v1",
            "native-v1 checkpoints require Rust search.",
        )
        return
    require(search.backend == "rust", "Unknown search backend.")
    require(
        args.runtime_checkpoint_format == "native-v1",
        "Rust search requires explicit runtime_checkpoint_format=native-v1.",
    )
    if config is not None:
        require(
            config.pipeline_mode == "artifact_pipeline"
            and config.training_export_mode == "sharded"
            and config.evaluator_update_policy == "future_only",
            "Rust application search requires the scientific artifact pipeline, closed exports and future-only model binding.",
        )
        require(
            all(
                1 <= spec.entity_max_tokens <= 1536
                for spec in config.evaluators.evaluators.values()
            ),
            "Native evaluator token bounds must be in [1,1536].",
        )
        from .record_status import (
            MORPION_BOOTSTRAP_INITIAL_PATTERN,
            MORPION_BOOTSTRAP_INITIAL_POINT_COUNT,
        )

        require(
            config.experiment.variant in {"5T", "5D"}
            and config.experiment.initial_pattern == MORPION_BOOTSTRAP_INITIAL_PATTERN
            and config.experiment.initial_point_count
            == MORPION_BOOTSTRAP_INITIAL_POINT_COUNT,
            "Native runner supports the standard rooted Morpion cross only.",
        )
    rollout = search.rollout
    require(
        (not rollout.enabled and rollout.evidence_mode is None)
        or (
            rollout.enabled
            and rollout.evidence_mode == "value_only"
            and rollout.allocation_count == 1
            and rollout.max_extra_steps is None
            and rollout.action_selector_kind == "random_legal_prefer_openable"
            and not rollout.stop_on_existing_node
        ),
        "Rust search supports one-ply all-child opening or the explicit value-only one-path natural rollout policy.",
    )
    require(
        not rollout.enabled
        or (
            # Canonical wire integers exclude bool and every int subclass.
            type(rollout.random_seed) is int  # pylint: disable=unidiomatic-typecheck
            and type(rollout.allocation_random_seed) is int  # pylint: disable=unidiomatic-typecheck
            and 0 <= rollout.random_seed < 2**64
            and 0 <= rollout.allocation_random_seed < 2**64
            and len({
                SCIENTIFIC_SEARCH_SEED,
                rollout.random_seed,
                rollout.allocation_random_seed,
            })
            == 3
        ),
        "Native search requires unsigned, distinct selection/allocation/continuation seed identities.",
    )
    require(
        args.growth_state_eviction_policy == "none",
        "Rust application search does not support Python state eviction.",
    )
    require(
        not args.growth_memory_profile and not args.growth_memory_profile_recursive,
        "Recursive Python graph inspection is not supported by Rust search.",
    )
    require(
        args.continual_learning is None
        or (args.continual_learning.max_tree_nodes <= 100_000),
        "Rust search capacity is at most 100000 nodes; choose an explicit compatible bound.",
    )
    from .runtime.native_search import Extension

    # Verify loadability before workspace creation; this creates no graph/model.
    extension = Extension(native_extension())
    require(
        getattr(extension.module, "BOOTSTRAP_CONTRACT", None) == 2
        and hasattr(getattr(extension.module, "MorpionSearch", None), "direct_page")
        and getattr(extension.module, "PYTHON_ABI", None)
        == f"{sys.version_info.major}.{sys.version_info.minor}",
        "Optional native bridge does not support this Bootstrap contract; rebuild the selected bridge.",
    )
    extension.close()


def construct_search_runner(
    config: MorpionBootstrapConfig, args: AnemoneMorpionSearchRunnerArgs
) -> Any:
    """Construct one graph owner through the existing canonical factory seam."""
    if config.search.backend == "python":
        from .runtime.runner import AnemoneMorpionSearchRunner

        return AnemoneMorpionSearchRunner(args)
    from .learning_policy import policy_from_metadata
    from .runtime.native_runner import NativeMorpionSearchRunner
    from .runtime.native_search import NativeRecipe

    policy = policy_from_metadata(config.metadata)
    maximum = (
        args.max_tree_nodes
        or (None if policy is None else policy.max_tree_nodes)
        or 10_000
    )
    require(maximum <= 100_000, "Native graph capacity exceeds 100000 nodes.")
    return NativeMorpionSearchRunner(
        replace(args, prediction_origin_tracking=True),
        extension=native_extension(),
        recipe=NativeRecipe(
            variant=config.experiment.variant,
            opening="selective_natural"
            if config.search.rollout.enabled
            else "all_children",
            max_nodes=maximum,
        ),
    )


def validate_native_model(bundle: Path) -> None:
    """Check the existing model/schema before creating a native experiment."""
    import torch

    from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
        load_morpion_evaluator_from_model_bundle,
    )

    with torch.random.fork_rng(devices=[]):
        evaluator = cast(
            "MorpionRegressorMasterEvaluator",
            load_morpion_evaluator_from_model_bundle(bundle),
        )
    regressor = cast("MorpionRegressor", evaluator.regressor)
    # The bundle loader and typed cast establish the opaque Torch object.
    maximum = regressor.args.entity_max_tokens  # pylint: disable=no-member
    require(
        # Preserve the exact wire-integer contract, not isinstance's subclasses.
        type(maximum) is int  # pylint: disable=unidiomatic-typecheck
        and 1 <= maximum <= 1536,
        "Native model entity capacity must be in [1,1536].",
    )
