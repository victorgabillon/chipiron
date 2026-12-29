"""Growth-budget helpers for Morpion artifact-pipeline stages."""

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from chipiron.bootstrap.observation import observed

if TYPE_CHECKING:
    from collections.abc import Callable

    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.control import (
        MorpionBootstrapEffectiveRuntimeConfig,
    )
    from chipiron.environments.morpion.bootstrap.run_state import (
        MorpionBootstrapRunState,
    )
    from chipiron.environments.morpion.bootstrap.runtime.runner import (
        AnemoneMorpionSearchRunner,
    )

LOGGER = logging.getLogger(__name__)


def apply_effective_runtime_config_if_supported(
    runner: object,
    runtime_config: MorpionBootstrapEffectiveRuntimeConfig,
) -> None:
    """Patch the live runner runtime when it exposes the optional hook."""
    apply_config = getattr(runner, "apply_effective_runtime_config", None)
    if callable(apply_config):
        apply_config(runtime_config)


def missing_branch_count_for_additional_budget_error() -> RuntimeError:
    """Return the stable error for unresolved additional branch budgets."""
    return RuntimeError(
        "Cannot apply --growth-additional-branch-budget because the runner "
        "does not expose a current branch count after restore."
    )


def growth_budget_runtime_config(
    *,
    args: MorpionBootstrapArgs,
    runner: object,
    current_branch_count: int | None,
    effective_runtime_config: MorpionBootstrapEffectiveRuntimeConfig,
) -> tuple[MorpionBootstrapEffectiveRuntimeConfig, dict[str, object]]:
    """Resolve the effective branch-limit budget for one growth cycle."""
    if args.growth_additional_branch_budget is None:
        LOGGER.info(
            "[growth-budget] mode=absolute effective_branch_limit=%s",
            effective_runtime_config.tree_branch_limit,
        )
        return (
            effective_runtime_config,
            {
                "growth_budget_mode": "absolute",
                "branch_count_before_growth": current_branch_count,
                "growth_additional_branch_budget": None,
                "effective_branch_limit": effective_runtime_config.tree_branch_limit,
            },
        )
    if current_branch_count is None:
        raise missing_branch_count_for_additional_budget_error()
    effective_branch_limit = current_branch_count + args.growth_additional_branch_budget
    resolved_runtime_config = replace(
        effective_runtime_config,
        tree_branch_limit=effective_branch_limit,
    )
    apply_effective_runtime_config_if_supported(runner, resolved_runtime_config)
    LOGGER.info(
        "[growth-budget] mode=additional current_branches=%s additional=%s effective_branch_limit=%s",
        current_branch_count,
        args.growth_additional_branch_budget,
        effective_branch_limit,
    )
    return (
        resolved_runtime_config,
        {
            "growth_budget_mode": "additional",
            "branch_count_before_growth": current_branch_count,
            "growth_additional_branch_budget": args.growth_additional_branch_budget,
            "effective_branch_limit": effective_branch_limit,
        },
    )


def growth_batch_feedback(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    min_available_ram_mb: int | None,
    *,
    read_current: Callable[[], MorpionBootstrapRunState] | None = None,
) -> Callable[[], str | None]:
    """Observe hints only; the existing owned acceptance still validates everything.

    Compare against post-apply inputs so our own unacknowledged patch does not
    shorten every batch. Atomic arrivals can only request a coherent early yield;
    they never authorize applying a patch or switching a model here.
    """
    from chipiron.environments.morpion.bootstrap.learning_schedule import wait_reason
    from chipiron.environments.morpion.bootstrap.pipeline_memory import (
        has_min_available_ram,
    )
    from chipiron.environments.morpion.bootstrap.reevaluation_queue import directory
    from chipiron.environments.morpion.bootstrap.run_state import (
        load_bootstrap_run_state,
    )

    def proposals() -> tuple[object, ...]:
        try:
            stat = paths.pipeline_reevaluation_patch_path.stat()
            pending = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            pending = None
        return (pending, *sorted(p.name for p in directory(paths).glob("*.json")))

    initial_proposals = proposals()
    initial_wait = wait_reason(state, paths)

    def feedback() -> str | None:
        if not has_min_available_ram(min_available_ram_mb):
            return "batch_low_available_ram"
        if proposals() != initial_proposals:
            return "batch_reevaluation_arrived"
        latest = (
            load_bootstrap_run_state(paths.run_state_path)
            if read_current is None
            else read_current()
        )
        if latest.generation != state.generation:
            return "batch_source_changed"
        reason = wait_reason(latest, paths)
        return (
            "batch_learning_ready"
            if reason is not None and reason != initial_wait
            else None
        )

    return feedback


@observed("growth.search")
def grow_runtime_batch(
    runner: AnemoneMorpionSearchRunner,
    args: MorpionBootstrapArgs,
    feedback: Callable[[], str | None],
) -> None:
    """Use the same native bounded selection loop for durable and live owners."""
    runner.configure_growth_batch(
        args.growth_batch_new_nodes, args.growth_batch_seconds, feedback
    )
    try:
        runner.grow(args.max_growth_steps_per_cycle)
    finally:
        runner.configure_growth_batch(None, None)
