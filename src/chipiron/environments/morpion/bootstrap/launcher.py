"""Canonical human/operator launcher for one persistent Morpion bootstrap run."""
# pylint: disable=too-many-lines

import argparse
import json
import logging
import os
import shlex
import sys
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal, cast

from .bootstrap_args import MorpionBootstrapArgs
from .bootstrap_loop import (
    MorpionBootstrapPaths,
    run_morpion_bootstrap_loop,
)
from .config import (
    DEFAULT_MORPION_TREE_BRANCH_LIMIT,
    MorpionBootstrapConfig,
    MorpionBootstrapRolloutConfig,
    MorpionBootstrapSearchConfig,
    bootstrap_config_from_args,
    load_bootstrap_config,
    preserve_generated_batch_sizes,
    preserve_legacy_generated_epochs,
    preserve_saved_generated_epochs,
    save_bootstrap_config,
    validate_bootstrap_config_change,
    validate_explicit_epoch_requests,
    validate_stage_bootstrap_config_compatibility,
)
from .control import (
    MorpionBootstrapControl,
    effective_runtime_config_from_config_and_control,
    load_bootstrap_control,
)
from .evaluator_family import (
    CANONICAL_LINEAR_MLP_ENTITY_TRANSFORMER_SMALL_MORPION_EVALUATOR_FAMILY_PRESET,
    CANONICAL_MORPION_EVALUATOR_FAMILY_PRESET,
)
from .history import MorpionBootstrapLatestStatus, load_latest_bootstrap_status
from .pipeline.stages import (
    run_pipeline_dataset_stage,
    run_pipeline_growth_stage,
    run_pipeline_training_stage,
)
from .pipeline_config import (
    DEFAULT_MORPION_EVALUATOR_UPDATE_POLICY,
    DEFAULT_MORPION_PIPELINE_MODE,
    DEFAULT_MORPION_TRAINING_EXPORT_MODE,
    MorpionPipelineStage,
)
from .pipeline_orchestrator import (
    MorpionPipelineOrchestratorResult,
    MorpionPipelineWorkerResult,
    run_morpion_artifact_pipeline_once,
    run_next_pipeline_dataset_stage_once,
    run_next_pipeline_training_stage_once,
)
from .process_control import (
    mark_current_launcher_process_stopped,
    register_current_launcher_process,
)
from .reevaluation_worker import (
    MorpionReevaluationWorkerResult,
    run_morpion_reevaluation_worker_once,
)
from .run_state import MorpionBootstrapRunState, load_bootstrap_run_state
from .runtime.rollout_resources import GrowthFinalizationDeadlineError
from .runtime.runner import (
    AnemoneMorpionSearchRunnerArgs,
    default_search_args,
)
from .runtime.runtime_control import apply_runtime_control_to_runner_args
from .runtime_performance import WorkerObservation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .pipeline_artifacts import MorpionPipelineGenerationManifest
    from .pv_family_targets import PvFamilyTargetPolicy


type CheckpointLoggerSetter = Callable[[int], None]

LOGGER = logging.getLogger(__name__)


ROLLOUT_CONFIG_FIELDS = {
    "rollout_after_opening": "enabled",
    "rollout_max_extra_steps": "max_extra_steps",
    "rollout_action_selector_kind": "action_selector_kind",
    "rollout_random_seed": "random_seed",
    "rollout_stop_on_existing_node": "stop_on_existing_node",
    "rollout_allocation_count": "allocation_count",
    "rollout_allocation_random_seed": "allocation_random_seed",
    "rollout_evidence_mode": "evidence_mode",
}


def _non_loop_stage_requires_artifact_pipeline_error() -> ValueError:
    """Build the canonical launcher mode mismatch error."""
    return ValueError("artifact_pipeline mode required for non-loop stages")


def _rollout_max_extra_steps_parse_error() -> argparse.ArgumentTypeError:
    """Return the stable rollout max-extra-steps parse error."""
    return argparse.ArgumentTypeError("expected 'none' or a non-negative integer")


def _positive_int_parse_error() -> argparse.ArgumentTypeError:
    """Return the stable positive-integer parse error."""
    return argparse.ArgumentTypeError("expected a positive integer")


def _recursive_profile_events_parse_error() -> argparse.ArgumentTypeError:
    """Return the stable recursive-profile event-filter parse error."""
    return argparse.ArgumentTypeError("expected at least one event name")


def _parse_optional_non_negative_int(raw: str) -> int | None:
    """Parse a non-negative integer or an explicit unbounded sentinel."""
    if raw.lower() in {"none", "null", "unbounded"}:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise _rollout_max_extra_steps_parse_error() from exc
    if value < 0:
        raise _rollout_max_extra_steps_parse_error()
    return value


def _parse_positive_int(raw: str) -> int:
    """Parse one positive integer CLI value."""
    try:
        value = int(raw)
    except ValueError as exc:
        raise _positive_int_parse_error() from exc
    if value <= 0:
        raise _positive_int_parse_error()
    return value


def _parse_optional_positive_int(raw: str) -> int | None:
    """Parse a positive integer or an explicit unbounded sentinel."""
    value = _parse_optional_non_negative_int(raw)
    if value is not None and value <= 0:
        raise _rollout_max_extra_steps_parse_error()
    return value


def _recursive_profile_max_depth_parse_error() -> argparse.ArgumentTypeError:
    """Return the stable recursive-profile depth-cap parse error."""
    return argparse.ArgumentTypeError("expected 'none' or a non-negative integer")


def _parse_optional_recursive_profile_max_depth(raw: str) -> int | None:
    """Parse a non-negative recursive-profile depth cap or explicit none."""
    if raw.lower() in {"none", "null", "unbounded"}:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise _recursive_profile_max_depth_parse_error() from exc
    if value < 0:
        raise _recursive_profile_max_depth_parse_error()
    return value


def _parse_recursive_profile_events(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated recursive-profile event allowlist."""
    events = tuple(event.strip() for event in raw.split(",") if event.strip())
    if not events:
        raise _recursive_profile_events_parse_error()
    return events


def _parse_training_evaluator_names(raw: str | None) -> tuple[str, ...] | None:
    """Parse an optional comma-separated evaluator-name subset."""
    if raw is None:
        return None
    names = tuple(name.strip() for name in raw.split(",") if name.strip())
    return names or None


@dataclass(frozen=True, slots=True)
class MorpionBootstrapLauncherArgs:
    """Launcher-only options for the canonical Morpion operator entrypoint."""

    bootstrap_args: MorpionBootstrapArgs
    max_cycles: int | None = None
    pipeline_stage: MorpionPipelineStage = "loop"
    pipeline_generation: int | None = None
    reevaluation_max_nodes_per_patch: int = 10_000
    scientific: bool = False
    scientific_operation: str | None = None
    scientific_config: Path | None = None
    seed_model: Path | None = None
    activation_request: Path | None = None
    initial_nodes: int = 100
    reader_cache_dir: Path | None = None
    continual_policy: object | None = None
    cluster_script: Path | None = None
    dataset_streaming_sharded_reader: bool = False
    reevaluation_streaming_sharded_reader: bool = False
    verbose_checkpoint_logs: bool = False
    training_export_mode_explicit: bool = False
    search_backend_explicit: bool = False
    rollout_config_explicit: bool = False
    min_available_ram_mb_explicit: bool = False
    tree_branch_limit_explicit: bool = False
    candidate_checkpoint_load_headroom_explicit: bool = False
    allow_evaluator_catalog_extension: bool = False
    open_dashboard: bool = False
    print_startup_summary: bool = True
    print_dashboard_hint: bool = True
    quiet_worker_startup: bool = False
    persistent_worker: bool = False
    live_checkpoint_explicit: bool = False
    worker_poll_seconds: int = 5
    worker_max_jobs: int | None = None

    @property
    def work_dir(self) -> Path:
        """Return the resolved launcher work directory."""
        return MorpionBootstrapPaths.from_work_dir(
            self.bootstrap_args.work_dir
        ).work_dir


@dataclass(frozen=True, slots=True)
class _LauncherStartupStatus:
    """Resolved startup information used by the canonical launcher."""

    paths: MorpionBootstrapPaths
    run_mode: str
    resolved_bootstrap_args: MorpionBootstrapArgs
    bootstrap_config: MorpionBootstrapConfig
    control: MorpionBootstrapControl
    run_state: MorpionBootstrapRunState | None
    latest_status: MorpionBootstrapLatestStatus | None
    resolved_evaluator_family_preset: str | None
    evaluator_family_source: Literal[
        "explicit",
        "launcher_default",
        "explicit_config",
        "legacy_default",
    ]
    resolved_evaluator_names: tuple[str, ...]
    config_exists: bool
    control_exists: bool
    run_state_exists: bool
    history_exists: bool
    latest_status_exists: bool


def run_morpion_bootstrap_experiment(
    launcher_args: MorpionBootstrapLauncherArgs,
) -> (
    MorpionBootstrapRunState
    | MorpionPipelineGenerationManifest
    | MorpionPipelineOrchestratorResult
    | MorpionPipelineWorkerResult
    | MorpionReevaluationWorkerResult
):
    """Run one persistent Morpion bootstrap experiment end to end.

    This launcher is the canonical human/operator entrypoint for one real
    Morpion bootstrap experiment backed by the Anemone search runner.
    """
    if (
        launcher_args.bootstrap_args.learning_schedule is not None
        and not launcher_args.scientific
    ):
        from .generation_publication_io import require

        require(False, "Bounded learning requires the scientific launcher.")
    from .execution_profile import launcher_execution

    with launcher_execution(launcher_args) as configured:
        return _run_morpion_bootstrap_experiment(configured)


def _run_morpion_bootstrap_experiment(
    launcher_args: MorpionBootstrapLauncherArgs,
) -> (
    MorpionBootstrapRunState
    | MorpionPipelineGenerationManifest
    | MorpionPipelineOrchestratorResult
    | MorpionPipelineWorkerResult
    | MorpionReevaluationWorkerResult
):
    """Execute while the public caller owns the complete model lifetime."""
    if launcher_args.scientific:
        os.environ["MORPION_LEADERBOARD_PATH"] = str(
            launcher_args.work_dir / "leaderboard.jsonl"
        )
    if launcher_args.scientific_operation is not None:
        return _scientific_operation(launcher_args)
    if launcher_args.scientific:
        from .generation_publication_io import require

        require(
            launcher_args.pipeline_stage != "loop",
            "Scientific workers require an explicit pipeline stage.",
        )
        paths = MorpionBootstrapPaths.from_work_dir(launcher_args.work_dir)
        require(
            paths.run_state_path.is_file(),
            "Scientific run requires explicit initialization; restore never falls back to fresh search.",
        )
    if not launcher_args.quiet_worker_startup:
        LOGGER.info("[launcher] startup_start work_dir=%s", str(launcher_args.work_dir))
    startup_status = _collect_launcher_startup_status(launcher_args)
    if not launcher_args.quiet_worker_startup:
        LOGGER.info(
            "[launcher] startup_done mode=%s evaluators=%s max_cycles=%s",
            startup_status.run_mode,
            len(startup_status.resolved_evaluator_names),
            (
                "none"
                if launcher_args.max_cycles is None
                else str(launcher_args.max_cycles)
            ),
        )
    if launcher_args.print_startup_summary:
        print(
            _render_launcher_startup_summary(
                startup_status,
                dashboard_requested=launcher_args.open_dashboard,
            )
        )
    if launcher_args.print_dashboard_hint:
        if launcher_args.print_startup_summary:
            print()
        print(
            _render_dashboard_hint(
                startup_status.paths.work_dir,
                requested_open=launcher_args.open_dashboard,
            )
        )

    if startup_status.resolved_bootstrap_args.pipeline_mode == "single_process":
        if launcher_args.pipeline_stage != "loop":
            raise _non_loop_stage_requires_artifact_pipeline_error()
        runner = _build_launcher_runner(startup_status)
        LOGGER.info("[launcher] runner_ready")
        return run_morpion_bootstrap_loop(
            startup_status.resolved_bootstrap_args,
            runner,
            max_cycles=_growth_effective_max_cycles(launcher_args),
        )

    if launcher_args.pipeline_stage == "loop":
        runner = _build_launcher_runner(startup_status)
        LOGGER.info("[launcher] runner_ready")
        return run_morpion_artifact_pipeline_once(
            startup_status.resolved_bootstrap_args,
            runner,
            max_growth_cycles=cast(
                "int",
                _growth_effective_max_cycles(launcher_args, default=1),
            ),
        )
    if launcher_args.scientific:
        from .generation_publication_io import (
            PUBLICATION_KEY,
            committed_evaluator,
            publication_records,
            require,
        )

        state = load_bootstrap_run_state(startup_status.paths.run_state_path)
        committed_evaluator(startup_status.paths.work_dir, state)
        require(
            state.metadata.get(PUBLICATION_KEY, {}).get("evaluator_contract") == 1,
            "Scientific launcher requires the complete activation protocol.",
        )
        if launcher_args.pipeline_stage == "growth":
            from .accepted_growth_runtime import active_growth_runtime

            cache = active_growth_runtime()
            accepted_runner = (
                None if cache is None else cache.select(startup_status.paths)
            )
            runner = accepted_runner or _build_launcher_runner(startup_status)
            producer = publication_records(state.metadata)[-1]["scientific_identity"][
                "producer"
            ]["identity"]
            return run_pipeline_growth_stage(
                startup_status.resolved_bootstrap_args,
                runner,
                max_cycles=cast(
                    "int", _growth_effective_max_cycles(launcher_args, default=1)
                ),
                checkpoint_bound_receipts=True,
                durable_generation_publication=True,
                scientific_v2_producer=producer,
                closed_scientific_snapshot=True,
            )
    if launcher_args.pipeline_stage == "reevaluation":
        if launcher_args.scientific:
            return run_morpion_reevaluation_worker_once(
                startup_status.resolved_bootstrap_args,
                max_nodes_per_patch=launcher_args.reevaluation_max_nodes_per_patch,
                use_streaming_sharded_reader=True,
                allow_scientific_v2=True,
                reader_cache_dir=launcher_args.reader_cache_dir,
            )
        if launcher_args.reevaluation_streaming_sharded_reader:
            return run_morpion_reevaluation_worker_once(
                startup_status.resolved_bootstrap_args,
                max_nodes_per_patch=launcher_args.reevaluation_max_nodes_per_patch,
                use_streaming_sharded_reader=True,
            )
        return run_morpion_reevaluation_worker_once(
            startup_status.resolved_bootstrap_args,
            max_nodes_per_patch=launcher_args.reevaluation_max_nodes_per_patch,
        )
    if launcher_args.pipeline_stage == "dataset_worker":
        if launcher_args.scientific:
            return run_next_pipeline_dataset_stage_once(
                startup_status.resolved_bootstrap_args,
                use_streaming_sharded_reader=True,
                allow_scientific_v2=True,
                reader_cache_dir=launcher_args.reader_cache_dir,
            )
        if launcher_args.dataset_streaming_sharded_reader:
            return run_next_pipeline_dataset_stage_once(
                startup_status.resolved_bootstrap_args,
                use_streaming_sharded_reader=True,
            )
        return run_next_pipeline_dataset_stage_once(
            startup_status.resolved_bootstrap_args
        )
    if launcher_args.pipeline_stage == "training_worker":
        return run_next_pipeline_training_stage_once(
            startup_status.resolved_bootstrap_args
        )
    if launcher_args.pipeline_stage == "dataset":
        if launcher_args.scientific:
            assert launcher_args.pipeline_generation is not None
            return run_pipeline_dataset_stage(
                startup_status.resolved_bootstrap_args,
                generation=launcher_args.pipeline_generation,
                use_streaming_sharded_reader=True,
                allow_scientific_v2=True,
                reader_cache_dir=launcher_args.reader_cache_dir,
            )
        if launcher_args.dataset_streaming_sharded_reader:
            assert launcher_args.pipeline_generation is not None
            return run_pipeline_dataset_stage(
                startup_status.resolved_bootstrap_args,
                generation=launcher_args.pipeline_generation,
                use_streaming_sharded_reader=True,
            )
        assert launcher_args.pipeline_generation is not None
        return run_pipeline_dataset_stage(
            startup_status.resolved_bootstrap_args,
            generation=launcher_args.pipeline_generation,
        )
    if launcher_args.pipeline_stage == "training":
        assert launcher_args.pipeline_generation is not None
        return run_pipeline_training_stage(
            startup_status.resolved_bootstrap_args,
            generation=launcher_args.pipeline_generation,
        )

    runner = _build_launcher_runner(startup_status)
    LOGGER.info("[launcher] runner_ready")
    return run_pipeline_growth_stage(
        startup_status.resolved_bootstrap_args,
        runner,
        max_cycles=cast("int", _growth_effective_max_cycles(launcher_args, default=1)),
    )


def _scientific_args(
    args: MorpionBootstrapArgs, config: MorpionBootstrapConfig
) -> MorpionBootstrapArgs:
    """Use the explicit persisted experiment configuration, preserving stage limits."""
    from .execution_profile import args_with_policy

    if (
        args.dataset_target_source is not None
        and args.dataset_target_source != config.dataset.target_source
    ):
        raise ValueError(  # noqa: TRY003
            "Dataset target policy changed on resume; start a new experiment."
        )
    if (
        args.value_supervision_policy is not None
        and args.value_supervision_policy != config.dataset.value_supervision_policy
    ):
        raise ValueError("Value supervision changed on resume; start a new experiment.")  # noqa: TRY003
    if (
        args.dataset_sampling_policy is not None
        and args.dataset_sampling_policy != config.dataset.dataset_sampling_policy
    ):
        raise ValueError("Dataset sampling changed on resume; start a new experiment.")  # noqa: TRY003
    validate_explicit_epoch_requests(args, config)
    args = args_with_policy(args, config)
    from dataclasses import asdict

    from chipiron.environments.morpion.learning.target_confidence import (
        validate_confidence_policy,
    )

    from .generation_publication_io import require
    from .learning_policy import policy_from_metadata

    require(
        config.pipeline_mode == "artifact_pipeline"
        and config.runtime.runtime_checkpoint_format
        == ("native-v1" if config.search.backend == "rust" else "sharded")
        and config.training_export_mode == "sharded"
        and not config.runtime.growth_skip_training_export,
        "Scientific experiment requires backend-compatible checkpoints and closed exports.",
    )
    require(
        not config.search.rollout.enabled
        or config.search.rollout.max_extra_steps is not None
        or (
            config.search.rollout.evidence_mode == "value_only"
            and args.continual_learning is not None
        ),
        "Scientific activation requires bounded rollout.",
    )
    validate_confidence_policy("selected_value_v2", config.dataset.family_target_policy)
    from .learning_schedule import schedule_from_metadata

    schedule = schedule_from_metadata(config.metadata)
    require(
        args.learning_schedule is None or args.learning_schedule == schedule,
        "Learning schedule changed on resume.",
    )
    policy = policy_from_metadata(config.metadata)
    training_settings = (
        config.metadata.get("continual_training_settings", {})
        if policy is not None
        else {}
    )
    require(
        isinstance(training_settings, dict)
        and (
            policy is None
            or set(training_settings)
            == {
                "shuffle",
                "training_max_rows",
                "training_row_chunk_size",
                "skip_evaluator_diagnostics",
                "evaluator_diagnostics_max_rows",
            }
        ),
        "Incomplete persisted continual training settings.",
    )
    assert isinstance(training_settings, dict)
    return replace(
        _bootstrap_args_with_persisted_config(args, persisted_config=config),
        **asdict(config.runtime),
        dataset_confidence_policy="selected_value_v2",
        validation_fraction=config.validation_fraction,
        validation_seed=config.validation_seed,
        training_device=config.training_device,
        continual_learning=policy,
        learning_schedule=schedule,
        **training_settings,
    )


def execute_worker_timeout_recovery(
    paths: MorpionBootstrapPaths, expected_close: str, *, dry_run: bool = False
) -> int:
    """Use ordinary numerical setup and the native monitor for explicit recovery."""
    import shutil

    from .continual_operator import (
        plan_worker_timeout_recovery,
        run_monitored_continual_experiment,
    )
    from .execution_profile import bootstrap_execution
    from .generation_publication_io import require
    from .learning_policy import policy_from_metadata

    plan = plan_worker_timeout_recovery(paths, expected_close)
    policy = policy_from_metadata(
        load_bootstrap_config(paths.bootstrap_config_path).metadata
    )
    assert policy is not None
    # Conservatively reserve the entire workspace cap again, plus scratch and
    # free-space floor; no old data or environment is removed to meet admission.
    required = (
        policy.max_workspace_mb + policy.max_scratch_mb + policy.min_free_disk_mb
    ) * 2**20
    free = shutil.disk_usage(paths.work_dir).free
    plan["disk_preflight"] = {"free_bytes": free, "required_bytes": required}
    print(json.dumps(plan, indent=2), flush=True)
    require(
        free >= required,
        "Insufficient disk for retained workspace, scratch and free-space floor.",
    )
    if dry_run:
        return 0
    args = _scientific_args(
        MorpionBootstrapArgs(work_dir=paths.work_dir),
        load_bootstrap_config(paths.bootstrap_config_path),
    )
    with bootstrap_execution(args, process_start=True):
        run_monitored_continual_experiment(
            paths,
            Path(plan["supervisor"]["path"]),
            recover_worker_timeout=expected_close,
        )
    return 0


def _parsed_continual_policy(parsed: argparse.Namespace) -> object:
    """Resolve the small policy dataclass only for explicit fresh preparation."""
    from dataclasses import fields

    from .learning_policy import MorpionContinualLearningPolicy

    return MorpionContinualLearningPolicy(**{
        field.name: getattr(parsed, field.name)
        if getattr(parsed, field.name) is not None
        else getattr(MorpionContinualLearningPolicy(), field.name)
        for field in fields(MorpionContinualLearningPolicy)
    })


def _scientific_operation(
    args: MorpionBootstrapLauncherArgs,
) -> MorpionBootstrapRunState:
    """Expose existing genesis/activation authority without another coordinator."""
    from .generation_publication_io import (
        PUBLICATION_KEY,
        committed_evaluator,
        publication_records,
        require,
    )
    from .model_activation import activate_model, prepare_model_activation_request

    require(args.scientific, "Scientific operations require --scientific.")
    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    if args.scientific_operation in {"prepare-continuous", "run-continuous"}:
        from .continual_operator import (
            prepare_continual_experiment,
            run_monitored_continual_experiment,
        )
        from .learning_policy import MorpionContinualLearningPolicy

        if args.scientific_operation == "prepare-continuous":
            require(
                isinstance(args.continual_policy, MorpionContinualLearningPolicy),
                "Explicit continual policy required.",
            )
            assert isinstance(args.continual_policy, MorpionContinualLearningPolicy)
            return prepare_continual_experiment(
                args.bootstrap_args, args.continual_policy
            )
        require(
            args.cluster_script is not None, "run-continuous requires --cluster-script."
        )
        assert args.cluster_script is not None
        from .learning_schedule import schedule_from_metadata

        persisted = schedule_from_metadata(
            load_bootstrap_config(paths.bootstrap_config_path).metadata
        )
        require(
            args.bootstrap_args.learning_schedule is None
            or args.bootstrap_args.learning_schedule == persisted,
            "Learning schedule changed on resume.",
        )
        return run_monitored_continual_experiment(paths, args.cluster_script)
    if args.scientific_operation == "initialize":
        from .scientific_publication_initialization import (
            initialize_scientific_experiment,
        )

        require(
            args.scientific_config is not None and args.seed_model is not None,
            "Initialization requires --scientific-config and --seed-model.",
        )
        assert args.scientific_config is not None and args.seed_model is not None
        config = load_bootstrap_config(args.scientific_config)
        return initialize_scientific_experiment(
            _scientific_args(args.bootstrap_args, config),
            config,
            seed_model=args.seed_model,
            initial_nodes=args.initial_nodes,
        )
    if args.scientific_operation == "prepare-activation":
        require(
            args.pipeline_generation is not None
            and args.activation_request is not None,
            "Preparation requires --pipeline-generation and --activation-request.",
        )
        assert (
            args.pipeline_generation is not None and args.activation_request is not None
        )
        request = prepare_model_activation_request(
            paths, training_generation=args.pipeline_generation
        )
        # A request is an explicit operator input, never overwritten or automatically submitted.
        with args.activation_request.open("x") as handle:
            json.dump(request, handle, indent=2)
            handle.write("\n")
    elif args.scientific_operation == "activate":
        require(
            args.activation_request is not None,
            "Activation requires --activation-request.",
        )
        assert args.activation_request is not None
        activate_model(paths, json.loads(args.activation_request.read_text()))
    state = load_bootstrap_run_state(paths.run_state_path)
    from .managed_sessions import status_summary

    model, _ = committed_evaluator(paths.work_dir, state)
    print(
        json.dumps(
            {
                "workspace": str(paths.work_dir),
                "generation": state.generation,
                "unique_nodes": state.tree_size_at_last_save,
                "experiment_termination": state.metadata.get("experiment_termination"),
                "managed_session": status_summary(paths),
                "completed_learning_rounds": sum(
                    "accepted_training" in r
                    for r in publication_records(state.metadata)
                ),
                "head": state.metadata[PUBLICATION_KEY]["head_id"],
                "model": model,
                "publications": publication_records(state.metadata),
                "reevaluation": state.metadata.get("atomic_reevaluation"),
                "pending_patch": paths.pipeline_reevaluation_patch_path.exists(),
            },
            indent=2,
        )
    )
    return state


def _growth_effective_max_cycles(
    launcher_args: MorpionBootstrapLauncherArgs,
    *,
    default: int | None = None,
) -> int | None:
    """Return the launch cycle bound after grow-save-exit normalization."""
    if launcher_args.bootstrap_args.growth_save_and_exit:
        return 1
    if launcher_args.max_cycles is None:
        return default
    return launcher_args.max_cycles


def _resolve_launcher_bootstrap_args(
    launcher_args: MorpionBootstrapLauncherArgs,
) -> MorpionBootstrapArgs:
    """Apply launcher-only default evaluator selection to bootstrap args."""
    bootstrap_args = launcher_args.bootstrap_args
    if bootstrap_args.evaluators_config is not None:
        return bootstrap_args
    if bootstrap_args.evaluator_family_preset is not None:
        return bootstrap_args
    return replace(
        bootstrap_args,
        evaluator_family_preset=CANONICAL_MORPION_EVALUATOR_FAMILY_PRESET,
    )


def _launcher_evaluator_family_source(
    bootstrap_args: MorpionBootstrapArgs,
    resolved_bootstrap_args: MorpionBootstrapArgs,
) -> Literal[
    "explicit",
    "launcher_default",
    "explicit_config",
    "legacy_default",
]:
    """Classify how the launcher resolved the effective evaluator selection path."""
    if bootstrap_args.evaluators_config is not None:
        return "explicit_config"
    if bootstrap_args.evaluator_family_preset is not None:
        return "explicit"
    if resolved_bootstrap_args.evaluator_family_preset is not None:
        return "launcher_default"
    return "legacy_default"


def _collect_launcher_startup_status(
    launcher_args: MorpionBootstrapLauncherArgs,
) -> _LauncherStartupStatus:
    """Resolve the operator-facing bootstrap status before entering the loop."""
    resolved_bootstrap_args = _resolve_launcher_bootstrap_args(launcher_args)
    requested_bootstrap_args = resolved_bootstrap_args
    resolved_evaluator_family_source = _launcher_evaluator_family_source(
        launcher_args.bootstrap_args,
        resolved_bootstrap_args,
    )
    paths = MorpionBootstrapPaths.from_work_dir(resolved_bootstrap_args.work_dir)
    config_exists = paths.bootstrap_config_path.is_file()
    control_exists = paths.control_path.is_file()
    run_state_exists = paths.run_state_path.is_file()
    history_exists = paths.history_jsonl_path.is_file()
    latest_status_exists = paths.latest_status_path.is_file()

    if config_exists:
        bootstrap_config = load_bootstrap_config(paths.bootstrap_config_path)
        if launcher_args.search_backend_explicit:
            validate_bootstrap_config_change(
                bootstrap_config,
                replace(
                    bootstrap_config,
                    search=replace(
                        bootstrap_config.search,
                        backend=requested_bootstrap_args.search.backend,
                    ),
                ),
            )
        else:
            requested_bootstrap_args = replace(
                requested_bootstrap_args,
                search=replace(
                    requested_bootstrap_args.search,
                    backend=bootstrap_config.search.backend,
                ),
            )
        if launcher_args.rollout_config_explicit:
            validate_bootstrap_config_change(
                bootstrap_config,
                replace(bootstrap_config, search=requested_bootstrap_args.search),
            )
        if launcher_args.scientific:
            if launcher_args.live_checkpoint_explicit:
                from .generation_publication_io import require

                require(
                    requested_bootstrap_args.live_checkpoint_seconds
                    == bootstrap_config.runtime.live_checkpoint_seconds
                    and requested_bootstrap_args.live_checkpoint_reserve_seconds
                    == bootstrap_config.runtime.live_checkpoint_reserve_seconds,
                    "Live checkpoint mode is fresh-only; ordinary resume preserves the saved recipe.",
                )
            validate_explicit_epoch_requests(
                launcher_args.bootstrap_args, bootstrap_config
            )
            resolved_bootstrap_args = _scientific_args(
                requested_bootstrap_args, bootstrap_config
            )
            requested_bootstrap_args = resolved_bootstrap_args
        if not launcher_args.training_export_mode_explicit:
            requested_bootstrap_args = replace(
                requested_bootstrap_args,
                training_export_mode=bootstrap_config.training_export_mode,
            )
        if not launcher_args.rollout_config_explicit:
            requested_bootstrap_args = replace(
                requested_bootstrap_args,
                search=bootstrap_config.search,
            )
        if not launcher_args.min_available_ram_mb_explicit:
            requested_bootstrap_args = replace(
                requested_bootstrap_args,
                min_available_ram_mb=bootstrap_config.runtime.min_available_ram_mb,
            )
        if not launcher_args.tree_branch_limit_explicit:
            requested_bootstrap_args = replace(
                requested_bootstrap_args,
                tree_branch_limit=bootstrap_config.runtime.tree_branch_limit,
            )
        if not launcher_args.candidate_checkpoint_load_headroom_explicit:
            requested_bootstrap_args = replace(
                requested_bootstrap_args,
                candidate_checkpoint_load_headroom_factor=(
                    bootstrap_config.runtime.candidate_checkpoint_load_headroom_factor
                ),
                candidate_checkpoint_load_min_headroom_mb=(
                    bootstrap_config.runtime.candidate_checkpoint_load_min_headroom_mb
                ),
            )
        requested_config = bootstrap_config_from_args(requested_bootstrap_args)
        if requested_bootstrap_args.uses_generated_epoch_defaults:
            requested_config = preserve_saved_generated_epochs(
                requested_config, bootstrap_config
            )
        requested_config = preserve_generated_batch_sizes(
            requested_bootstrap_args, requested_config, bootstrap_config
        )
        bootstrap_config = _adopt_growth_rollout_config_if_requested(
            persisted_config=bootstrap_config,
            requested_config=requested_config,
            stage=launcher_args.pipeline_stage,
            rollout_config_explicit=launcher_args.rollout_config_explicit,
            config_path=paths.bootstrap_config_path,
        )
        bootstrap_config = _adopt_evaluator_catalog_extension_if_allowed(
            persisted_config=bootstrap_config,
            requested_config=requested_config,
            allow_extension=launcher_args.allow_evaluator_catalog_extension,
            config_path=paths.bootstrap_config_path,
        )
        validate_stage_bootstrap_config_compatibility(
            stage=launcher_args.pipeline_stage,
            persisted_config=bootstrap_config,
            requested_config=requested_config,
        )
        resolved_bootstrap_args = _bootstrap_args_with_persisted_config(
            requested_bootstrap_args,
            persisted_config=bootstrap_config,
        )
    else:
        bootstrap_config = bootstrap_config_from_args(requested_bootstrap_args)
        if run_state_exists or history_exists or latest_status_exists:
            if requested_bootstrap_args.uses_generated_epoch_defaults:
                bootstrap_config = preserve_legacy_generated_epochs(bootstrap_config)
            bootstrap_config = preserve_generated_batch_sizes(
                requested_bootstrap_args, bootstrap_config
            )
            resolved_bootstrap_args = replace(
                resolved_bootstrap_args,
                evaluators_config=bootstrap_config.evaluators,
                evaluator_family_preset=None,
            )
        save_bootstrap_config(bootstrap_config, paths.bootstrap_config_path)

    control = load_bootstrap_control(paths.control_path)
    run_state = (
        load_bootstrap_run_state(paths.run_state_path) if run_state_exists else None
    )
    latest_status = (
        load_latest_bootstrap_status(paths.latest_status_path)
        if latest_status_exists
        else None
    )

    return _LauncherStartupStatus(
        paths=paths,
        run_mode=_resolve_run_mode(
            config_exists=config_exists,
            control_exists=control_exists,
            run_state_exists=run_state_exists,
            history_exists=history_exists,
            latest_status_exists=latest_status_exists,
        ),
        resolved_bootstrap_args=resolved_bootstrap_args,
        bootstrap_config=bootstrap_config,
        control=control,
        run_state=run_state,
        latest_status=latest_status,
        resolved_evaluator_family_preset=resolved_bootstrap_args.evaluator_family_preset,
        evaluator_family_source=resolved_evaluator_family_source,
        resolved_evaluator_names=tuple(sorted(bootstrap_config.evaluators.evaluators)),
        config_exists=config_exists,
        control_exists=control_exists,
        run_state_exists=run_state_exists,
        history_exists=history_exists,
        latest_status_exists=latest_status_exists,
    )


def _adopt_evaluator_catalog_extension_if_allowed(
    *,
    persisted_config: MorpionBootstrapConfig,
    requested_config: MorpionBootstrapConfig,
    allow_extension: bool,
    config_path: Path,
) -> MorpionBootstrapConfig:
    """Persist append-only evaluator catalog additions when explicitly allowed."""
    additions = _append_only_evaluator_catalog_additions(
        persisted_config=persisted_config,
        requested_config=requested_config,
    )
    if additions is None or not additions:
        return persisted_config
    if not allow_extension:
        raise _evaluator_catalog_extension_requires_opt_in_error(additions)

    adopted_config = replace(persisted_config, evaluators=requested_config.evaluators)
    LOGGER.info(
        "[runtime-reconfig] evaluator family extended with new evaluator(s): %s",
        ", ".join(additions),
    )
    save_bootstrap_config(adopted_config, config_path)
    return adopted_config


def _evaluator_catalog_extension_requires_opt_in_error(
    additions: tuple[str, ...],
) -> ValueError:
    """Return the explicit opt-in error for append-only catalog extensions."""
    return ValueError(
        "Evaluator catalog changes on an existing Morpion run are append-only "
        "but require explicit opt-in. Re-run with "
        "--allow-evaluator-catalog-extension or set "
        "MORPION_ALLOW_EVALUATOR_CATALOG_EXTENSION=1 in the GNOME launcher. "
        f"New evaluator(s): {', '.join(additions)}."
    )


def _append_only_evaluator_catalog_additions(
    *,
    persisted_config: MorpionBootstrapConfig,
    requested_config: MorpionBootstrapConfig,
) -> tuple[str, ...] | None:
    """Return added evaluator names if the evaluator diff is append-only."""
    persisted_evaluators = persisted_config.evaluators.evaluators
    requested_evaluators = requested_config.evaluators.evaluators
    persisted_names = set(persisted_evaluators)
    requested_names = set(requested_evaluators)
    if not persisted_names < requested_names:
        return None
    for name in persisted_names:
        if persisted_evaluators[name] != requested_evaluators[name]:
            return None
    return tuple(name for name in sorted(requested_names - persisted_names))


def _stage_can_adopt_growth_rollout_config(stage: MorpionPipelineStage) -> bool:
    """Return whether one launcher stage performs growth expansion work."""
    return stage in {"growth", "loop"}


def _adopt_growth_rollout_config_if_requested(
    *,
    persisted_config: MorpionBootstrapConfig,
    requested_config: MorpionBootstrapConfig,
    stage: MorpionPipelineStage,
    rollout_config_explicit: bool,
    config_path: Path,
) -> MorpionBootstrapConfig:
    """Persist requested rollout config changes for growth-capable stages."""
    if not rollout_config_explicit:
        return persisted_config
    if not _stage_can_adopt_growth_rollout_config(stage):
        return persisted_config
    if persisted_config.search.rollout == requested_config.search.rollout:
        return persisted_config

    adopted_config = replace(persisted_config, search=requested_config.search)
    validate_bootstrap_config_change(persisted_config, adopted_config)
    LOGGER.info(
        "[config] adopting growth rollout config changes: %s",
        "; ".join(
            _rollout_config_change_fragments(
                previous=persisted_config,
                current=adopted_config,
            )
        ),
    )
    save_bootstrap_config(adopted_config, config_path)
    return adopted_config


def _rollout_config_change_fragments(
    *,
    previous: MorpionBootstrapConfig,
    current: MorpionBootstrapConfig,
) -> tuple[str, ...]:
    """Return stable log fragments for changed rollout config fields."""
    previous_rollout = previous.search.rollout
    current_rollout = current.search.rollout
    fields = (
        ("enabled", "search.rollout.enabled"),
        ("max_extra_steps", "search.rollout.max_extra_steps"),
        ("action_selector_kind", "search.rollout.action_selector_kind"),
        ("random_seed", "search.rollout.random_seed"),
        ("stop_on_existing_node", "search.rollout.stop_on_existing_node"),
        ("allocation_count", "search.rollout.allocation_count"),
        ("allocation_random_seed", "search.rollout.allocation_random_seed"),
        ("evidence_mode", "search.rollout.evidence_mode"),
    )
    return tuple(
        f"{config_field}: {getattr(previous_rollout, attr)!r} -> {getattr(current_rollout, attr)!r}"
        for attr, config_field in fields
        if getattr(previous_rollout, attr) != getattr(current_rollout, attr)
    )


def _bootstrap_args_with_persisted_config(
    args: MorpionBootstrapArgs,
    *,
    persisted_config: MorpionBootstrapConfig,
) -> MorpionBootstrapArgs:
    """Apply the persisted bootstrap config to one stage's runtime args."""
    from .reevaluation_queue import configured_policy

    queued = configured_policy(persisted_config.metadata) is not None
    if args.queued_reevaluation and not queued:
        message = (
            "Queued reevaluation requires fresh preparation; resume cannot enable it."
        )
        raise ValueError(message)
    return replace(
        args,
        queued_reevaluation=queued,
        save_after_tree_growth_factor=persisted_config.runtime.save_after_tree_growth_factor,
        save_after_seconds=persisted_config.runtime.save_after_seconds,
        growth_batch_new_nodes=persisted_config.runtime.growth_batch_new_nodes,
        growth_batch_seconds=persisted_config.runtime.growth_batch_seconds,
        require_exact_or_terminal=persisted_config.dataset.require_exact_or_terminal,
        min_depth=persisted_config.dataset.min_depth,
        min_visit_count=persisted_config.dataset.min_visit_count,
        max_rows=persisted_config.dataset.max_rows,
        use_backed_up_value=persisted_config.dataset.use_backed_up_value,
        dataset_target_source=persisted_config.dataset.target_source,
        value_supervision_policy=persisted_config.dataset.value_supervision_policy,
        dataset_sampling_policy=persisted_config.dataset.dataset_sampling_policy,
        dataset_confidence_policy="selected_value_v2"
        if (
            persisted_config.dataset.value_supervision_policy is not None
            or persisted_config.dataset.dataset_sampling_policy is not None
        )
        else args.dataset_confidence_policy,
        dataset_family_target_policy=persisted_config.dataset.family_target_policy,
        dataset_family_prediction_blend=persisted_config.dataset.family_prediction_blend,
        evaluator_update_policy=persisted_config.evaluator_update_policy,
        pipeline_mode=persisted_config.pipeline_mode,
        training_export_mode=persisted_config.training_export_mode,
        runtime_checkpoint_format=persisted_config.runtime.runtime_checkpoint_format,
        live_checkpoint_seconds=persisted_config.runtime.live_checkpoint_seconds,
        live_checkpoint_reserve_seconds=persisted_config.runtime.live_checkpoint_reserve_seconds,
        growth_state_eviction_policy=(
            persisted_config.runtime.growth_state_eviction_policy
        ),
        growth_state_eviction_recent_window=(
            persisted_config.runtime.growth_state_eviction_recent_window
        ),
        growth_state_rematerialization_cache_size=(
            persisted_config.runtime.growth_state_rematerialization_cache_size
        ),
        growth_state_eviction_scan_interval_steps=(
            persisted_config.runtime.growth_state_eviction_scan_interval_steps
        ),
        growth_state_eviction_scan_node_limit=(
            persisted_config.runtime.growth_state_eviction_scan_node_limit
        ),
        growth_state_eviction_payload_mode=(
            persisted_config.runtime.growth_state_eviction_payload_mode
        ),
        growth_state_eviction_delta_chain_max_depth=(
            persisted_config.runtime.growth_state_eviction_delta_chain_max_depth
        ),
        search=persisted_config.search,
        evaluators_config=persisted_config.evaluators,
        evaluator_family_preset=None,
    )


def _build_launcher_runner(
    startup_status: _LauncherStartupStatus,
    *,
    prediction_origin_tracking: bool = False,
) -> Any:
    """Construct the canonical real Anemone runner for the experiment."""
    return build_search_runner(
        startup_status.resolved_bootstrap_args,
        startup_status.bootstrap_config,
        startup_status.control,
        prediction_origin_tracking=prediction_origin_tracking,
    )


def build_search_runner(
    args: MorpionBootstrapArgs,
    config: MorpionBootstrapConfig,
    control: MorpionBootstrapControl,
    *,
    prediction_origin_tracking: bool = False,
) -> Any:
    """Construct the canonical real Anemone runner for the experiment."""
    effective_runtime_config = effective_runtime_config_from_config_and_control(
        config,
        control,
    )
    if control.runtime.tree_branch_limit is None:
        effective_runtime_config = replace(
            effective_runtime_config,
            tree_branch_limit=args.tree_branch_limit,
        )
    runner_args = apply_runtime_control_to_runner_args(
        AnemoneMorpionSearchRunnerArgs(
            prediction_origin_tracking=prediction_origin_tracking,
            search_args=default_search_args(rollout=config.search.rollout),
            rollout_evidence_mode=config.search.rollout.evidence_mode,
            restore_memory_profile=(args.growth_memory_profile),
            restore_memory_profile_recursive=(args.growth_memory_profile_recursive),
            restore_memory_profile_recursive_max_objects=(
                args.growth_memory_profile_recursive_max_objects
            ),
            restore_memory_profile_recursive_max_depth=(
                args.growth_memory_profile_recursive_max_depth
            ),
            runtime_checkpoint_format=(args.runtime_checkpoint_format),
            growth_state_eviction_policy=(args.growth_state_eviction_policy),
            growth_state_eviction_recent_window=(
                args.growth_state_eviction_recent_window
            ),
            growth_state_rematerialization_cache_size=(
                args.growth_state_rematerialization_cache_size
            ),
            growth_state_eviction_scan_interval_steps=(
                args.growth_state_eviction_scan_interval_steps
            ),
            growth_state_eviction_scan_node_limit=(
                args.growth_state_eviction_scan_node_limit
            ),
            growth_state_eviction_payload_mode=(
                args.growth_state_eviction_payload_mode
            ),
            growth_state_eviction_delta_chain_max_depth=(
                args.growth_state_eviction_delta_chain_max_depth
            ),
        ),
        effective_runtime_config,
    )
    from .backend_selection import construct_search_runner, validate_search_backend

    validate_search_backend(args, config)
    return construct_search_runner(config, runner_args)


def _configure_anemone_checkpoint_logging(*, verbose_checkpoint_logs: bool) -> None:
    """Set checkpoint-internals verbosity for normal versus debug launcher runs."""
    checkpoint_logger_level_setter = _load_checkpoint_logger_level_setter()
    if checkpoint_logger_level_setter is None:
        LOGGER.warning(
            "[launcher] checkpoint_log_config_skipped reason=missing_anemone_setter"
        )
        return
    checkpoint_logger_level_setter(
        logging.DEBUG if verbose_checkpoint_logs else logging.INFO
    )


def _load_checkpoint_logger_level_setter() -> CheckpointLoggerSetter | None:
    """Resolve the optional Anemone checkpoint logger setter lazily."""
    try:
        from anemone.utils.logger import (  # pylint: disable=import-outside-toplevel
            set_checkpoint_logger_level,
        )
    except ImportError:
        return None
    return cast("CheckpointLoggerSetter", set_checkpoint_logger_level)


def _render_launcher_startup_summary(
    startup_status: _LauncherStartupStatus,
    *,
    dashboard_requested: bool,
) -> str:
    """Render the operator-facing launcher summary without printing."""
    effective_runtime_config = effective_runtime_config_from_config_and_control(
        startup_status.bootstrap_config,
        startup_status.control,
    )
    baseline_tree_branch_limit = (
        startup_status.bootstrap_config.runtime.tree_branch_limit
    )
    control_tree_branch_limit = startup_status.control.runtime.tree_branch_limit
    evaluators = ", ".join(startup_status.resolved_evaluator_names)
    control_fragment = (
        "none" if control_tree_branch_limit is None else str(control_tree_branch_limit)
    )
    resolved_tree_branch_limit = (
        startup_status.resolved_bootstrap_args.tree_branch_limit
        if control_tree_branch_limit is None
        else effective_runtime_config.tree_branch_limit
    )
    latest_runtime_checkpoint_path = _latest_runtime_checkpoint_path(startup_status)
    latest_training_artifact_path = _latest_training_artifact_path(startup_status)
    return "\n".join((
        "=== Morpion Bootstrap Launcher ===",
        f"work dir: {startup_status.paths.work_dir}",
        f"mode: {startup_status.run_mode}",
        f"bootstrap config: {_render_config_state(startup_status.config_exists)}",
        f"control file: {_render_presence(startup_status.control_exists)}",
        f"run state: {_render_presence(startup_status.run_state_exists)}",
        f"history: {_render_presence(startup_status.history_exists)}",
        f"latest status: {_render_presence(startup_status.latest_status_exists)}",
        f"latest generation: {_render_optional_int(_latest_generation(startup_status))}",
        f"latest cycle: {_render_optional_int(_latest_cycle_index(startup_status))}",
        (
            "training export mode: "
            f"{startup_status.bootstrap_config.training_export_mode} "
            f"({_render_training_export_mode_note(startup_status.bootstrap_config.training_export_mode)})"
        ),
        (
            "runtime checkpoint format: "
            f"{startup_status.resolved_bootstrap_args.runtime_checkpoint_format} "
            f"({_render_runtime_checkpoint_format_note(startup_status.resolved_bootstrap_args.runtime_checkpoint_format)})"
        ),
        (
            "growth state eviction policy: "
            f"{startup_status.resolved_bootstrap_args.growth_state_eviction_policy}"
        ),
        (
            "growth state eviction recent window: "
            f"{startup_status.resolved_bootstrap_args.growth_state_eviction_recent_window}"
        ),
        (
            "growth state rematerialization cache size: "
            f"{startup_status.resolved_bootstrap_args.growth_state_rematerialization_cache_size}"
        ),
        (
            "growth state eviction scan: interval="
            f"{startup_status.resolved_bootstrap_args.growth_state_eviction_scan_interval_steps} "
            "node_limit="
            f"{startup_status.resolved_bootstrap_args.growth_state_eviction_scan_node_limit}"
        ),
        (
            "growth state eviction payload mode: "
            f"{startup_status.resolved_bootstrap_args.growth_state_eviction_payload_mode}"
        ),
        (
            "growth state eviction delta chain max depth: "
            f"{startup_status.resolved_bootstrap_args.growth_state_eviction_delta_chain_max_depth}"
        ),
        f"latest runtime checkpoint: {_render_optional_text(latest_runtime_checkpoint_path)}",
        f"latest training artifact: {_render_optional_text(latest_training_artifact_path)}",
        f"evaluator family preset: {_render_evaluator_family_line(startup_status)}",
        f"configured evaluators: {evaluators}",
        f"forced evaluator control: {_render_optional_text(startup_status.control.force_evaluator)}",
        (
            "tree_branch_limit: "
            f"{resolved_tree_branch_limit} "
            f"(baseline {baseline_tree_branch_limit}, control override {control_fragment})"
        ),
        (
            "rollout: "
            f"enabled={startup_status.bootstrap_config.search.rollout.enabled} "
            f"max_extra_steps={startup_status.bootstrap_config.search.rollout.max_extra_steps} "
            f"action_selector_kind={startup_status.bootstrap_config.search.rollout.action_selector_kind} "
            f"random_seed={startup_status.bootstrap_config.search.rollout.random_seed} "
            f"stop_on_existing_node={startup_status.bootstrap_config.search.rollout.stop_on_existing_node} "
            f"allocation_count={startup_status.bootstrap_config.search.rollout.allocation_count} "
            f"allocation_random_seed={startup_status.bootstrap_config.search.rollout.allocation_random_seed}"
        ),
        (
            "dashboard: "
            f"{'requested via separate process hint' if dashboard_requested else 'available via separate process'}"
        ),
        "paths:",
        f"  config: {startup_status.paths.bootstrap_config_path}",
        f"  control: {startup_status.paths.control_path}",
        f"  run state: {startup_status.paths.run_state_path}",
        f"  history: {startup_status.paths.history_jsonl_path}",
        f"  latest status: {startup_status.paths.latest_status_path}",
        f"  runtime checkpoints: {startup_status.paths.runtime_checkpoint_dir}",
        f"  tree snapshots: {startup_status.paths.tree_snapshot_dir}",
        f"  sharded tree snapshots: {startup_status.paths.sharded_tree_snapshot_dir}",
        f"  rows: {startup_status.paths.rows_dir}",
        f"  models: {startup_status.paths.model_dir}",
    ))


def _render_training_export_mode_note(training_export_mode: str) -> str:
    """Return one short operator-facing note for the current export mode."""
    if training_export_mode == "sharded":
        return "default"
    if training_export_mode == "both":
        return "compatibility/debug"
    return "legacy compatibility/debug"


def _render_runtime_checkpoint_format_note(runtime_checkpoint_format: str) -> str:
    """Return one short operator-facing note for the runtime checkpoint format."""
    if runtime_checkpoint_format == "native-v1":
        return "optional native graph; explicit Rust backend"
    if runtime_checkpoint_format == "sharded":
        return "experimental opt-in"
    return "default; legacy .json checkpoints still load"


def _latest_runtime_checkpoint_path(
    startup_status: _LauncherStartupStatus,
) -> str | None:
    """Return the newest known runtime checkpoint path from persisted state."""
    latest_event = (
        startup_status.latest_status.latest_event
        if startup_status.latest_status
        else None
    )
    latest_event_path = (
        None if latest_event is None else latest_event.artifacts.runtime_checkpoint_path
    )
    if latest_event_path is not None:
        return latest_event_path
    run_state = startup_status.run_state
    return None if run_state is None else run_state.latest_runtime_checkpoint_path


def _latest_training_artifact_path(
    startup_status: _LauncherStartupStatus,
) -> str | None:
    """Return the newest known flat export or sharded generation manifest path."""
    latest_event = (
        startup_status.latest_status.latest_event
        if startup_status.latest_status
        else None
    )
    latest_event_path = (
        None if latest_event is None else latest_event.artifacts.tree_snapshot_path
    )
    if latest_event_path is not None:
        return latest_event_path
    run_state = startup_status.run_state
    return None if run_state is None else run_state.latest_tree_snapshot_path


def _render_dashboard_hint(work_dir: Path, *, requested_open: bool) -> str:
    """Render the exact dashboard command for the current work directory."""
    command = f"chipiron-bootstrap dashboard --work-dir {shlex.quote(str(work_dir))}"
    heading = (
        "Dashboard requested: start it in a separate terminal for this work dir."
        if requested_open
        else "Dashboard available for this work dir."
    )
    return "\n".join((heading, f"command: {command}"))


def build_launcher_argument_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the canonical bootstrap launcher."""
    parser = argparse.ArgumentParser(
        description=(
            "Canonical human/operator launcher for one persistent Morpion "
            "bootstrap experiment. By default, launcher-driven runs use the "
            "canonical 8-model Morpion evaluator family."
        )
    )
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--persistent-worker", action="store_true")
    parser.add_argument("--worker-poll-seconds", type=_parse_positive_int, default=5)
    parser.add_argument("--worker-max-jobs", type=_parse_positive_int, default=None)
    parser.add_argument(
        "--execution-profile", choices=["existing", "strict_math"], default=None
    )
    parser.add_argument(
        "--torch-intra-op-threads", type=_parse_positive_int, default=None
    )
    parser.add_argument(
        "--torch-inter-op-threads", type=_parse_positive_int, default=None
    )
    parser.add_argument(
        "--scientific",
        action="store_true",
        help="Explicit closed scientific experiment protocol; never automatic activation.",
    )
    parser.add_argument(
        "--scientific-operation",
        choices=[
            "initialize",
            "inspect",
            "prepare-activation",
            "activate",
            "prepare-continuous",
            "run-continuous",
        ],
    )
    parser.add_argument(
        "--scientific-config",
        type=Path,
        help="Existing bootstrap configuration for fresh scientific initialization.",
    )
    parser.add_argument(
        "--seed-model",
        type=Path,
        help="Complete initial model bundle; copied into the new workspace.",
    )
    parser.add_argument("--activation-request", type=Path)
    parser.add_argument("--initial-nodes", type=_parse_positive_int, default=100)
    from .continual_operator import add_continual_arguments

    add_continual_arguments(parser, optional_positive_int=_parse_optional_positive_int)
    parser.add_argument(
        "--training-device",
        type=str,
        default="auto",
        help="Torch training device; scoped transformer CPU threads require explicit cpu.",
    )
    parser.add_argument(
        "--reader-cache-dir",
        type=Path,
        help="Caller-owned cache; never grants shared-cache deletion authority.",
    )
    parser.add_argument(
        "--evaluator-family",
        type=str,
        default=None,
        help=(
            "Evaluator-family preset to use. If omitted, the launcher defaults "
            "to the canonical 8-model Morpion family unless explicit "
            "evaluators_config is supplied programmatically. Available presets "
            f"include {CANONICAL_MORPION_EVALUATOR_FAMILY_PRESET!r} and "
            f"{CANONICAL_LINEAR_MLP_ENTITY_TRANSFORMER_SMALL_MORPION_EVALUATOR_FAMILY_PRESET!r}."
        ),
    )
    parser.add_argument(
        "--allow-evaluator-catalog-extension",
        action="store_true",
        default=False,
        help=(
            "Allow an existing bootstrap_config.json to adopt append-only "
            "evaluator additions when all existing evaluator specs are unchanged."
        ),
    )
    parser.add_argument("--max-cycles", type=int, default=None)
    parser.add_argument(
        "--open-dashboard",
        "--dashboard",
        dest="open_dashboard",
        action="store_true",
    )
    parser.add_argument(
        "--no-print-startup-summary",
        dest="print_startup_summary",
        action="store_false",
    )
    parser.add_argument(
        "--no-print-dashboard-hint",
        dest="print_dashboard_hint",
        action="store_false",
    )
    parser.add_argument(
        "--quiet-worker-startup",
        action="store_true",
        default=False,
        help=(
            "Suppress repeated launcher startup logs, summary, and dashboard "
            "hint for supervised one-shot worker loops."
        ),
    )
    parser.set_defaults(
        print_startup_summary=True,
        print_dashboard_hint=True,
    )
    parser.add_argument("--max-growth-steps-per-cycle", type=int, default=1000)
    parser.add_argument("--growth-batch-new-nodes", type=int, default=None)
    parser.add_argument("--growth-batch-seconds", type=float, default=None)
    parser.add_argument("--save-after-seconds", type=float, default=3600.0)
    parser.add_argument("--live-checkpoint-seconds", type=int, default=None)
    parser.add_argument("--live-checkpoint-reserve-seconds", type=int, default=300)
    parser.add_argument(
        "--save-after-tree-growth-factor",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--require-exact-or-terminal",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--min-depth", type=int, default=None)
    parser.add_argument("--min-visit-count", type=int, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--dataset-sampling-policy", type=json.loads, default=None)
    parser.add_argument("--value-supervision-policy", choices=("A", "D"), default=None)
    parser.add_argument(
        "--dataset-target-source",
        choices=("effective", "tree", "direct"),
        default=None,
        help="Exact Anemone value slot for a scientific experiment; no fallback. New scientific preparation defaults to effective.",
    )
    parser.add_argument(
        "--use-backed-up-value",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--dataset-family-target-policy",
        choices=(
            "none",
            "pv_mean_prediction",
            "pv_min_prediction",
            "pv_blend_mean_prediction",
            "pv_blend_min_prediction",
            "pv_exact_then_mean_prediction",
            "pv_exact_then_min_prediction",
            "pv_exact_then_blend_mean_prediction",
            "pv_exact_then_blend_min_prediction",
        ),
        default="none",
    )
    parser.add_argument(
        "--dataset-family-prediction-blend",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--evaluator-update-policy",
        choices=["future_only", "reevaluate_all", "reevaluate_frontier"],
        default=DEFAULT_MORPION_EVALUATOR_UPDATE_POLICY,
        help=(
            "How restored trees should use a newly selected evaluator. "
            "'future_only' keeps existing node values and uses the evaluator only for future expansions. "
            "'reevaluate_all' reevaluates existing nodes when supported. "
            "'reevaluate_frontier' is reserved for future partial reevaluation."
        ),
    )
    parser.add_argument(
        "--pipeline-mode",
        choices=["single_process", "artifact_pipeline"],
        default=DEFAULT_MORPION_PIPELINE_MODE,
        help=(
            "Bootstrap execution mode. 'single_process' is the current in-process loop. "
            "'artifact_pipeline' enables the Phase 3 file-driven stage entrypoints."
        ),
    )
    parser.add_argument(
        "--training-export-mode",
        choices=["flat", "sharded", "both"],
        default=DEFAULT_MORPION_TRAINING_EXPORT_MODE,
        help=(
            "Training export artifact format. 'sharded' is the normal/default mode. "
            "'flat' preserves the legacy single-file compatibility export, and 'both' "
            "writes sharded artifacts alongside a flat compatibility/debug export."
        ),
    )
    parser.add_argument(
        "--runtime-checkpoint-format",
        choices=["json-zst", "sharded", "native-v1"],
        default="json-zst",
        help=(
            "Runtime checkpoint format. 'json-zst' is the default monolithic path; "
            "'sharded' enables the experimental generic Anemone sharded runtime checkpoint."
        ),
    )
    parser.add_argument(
        "--pipeline-stage",
        choices=[
            "loop",
            "growth",
            "dataset",
            "dataset_worker",
            "training",
            "training_worker",
            "reevaluation",
        ],
        default="loop",
        help=(
            "Pipeline dispatch target. 'loop' preserves the current launcher behavior. "
            "Artifact-pipeline mode also supports 'growth', 'dataset', "
            "'dataset_worker', 'training', 'training_worker', and 'reevaluation'."
        ),
    )
    parser.add_argument(
        "--pipeline-generation",
        type=int,
        default=None,
        help="Generation index required by the dataset and training pipeline stages.",
    )
    parser.add_argument(
        "--training-evaluator-names",
        type=str,
        default=None,
        help="Comma-separated evaluator names to train in the pipeline training stage.",
    )
    parser.add_argument(
        "--training-max-rows",
        type=_parse_optional_non_negative_int,
        default=None,
        help="Maximum rows to use during pipeline training; default uses all rows.",
    )
    parser.add_argument(
        "--training-row-chunk-size",
        type=int,
        default=8192,
        help="Rows per chunk for streaming JSONL pipeline training.",
    )
    parser.add_argument(
        "--skip-evaluator-diagnostics",
        action="store_true",
        help="Skip evaluator diagnostics during pipeline training.",
    )
    parser.add_argument(
        "--evaluator-diagnostics-max-rows",
        type=_parse_optional_non_negative_int,
        default=60,
        help=(
            "Maximum rows used for evaluator diagnostics. Use 'none' to allow "
            "full diagnostics where supported."
        ),
    )
    parser.add_argument(
        "--growth-memory-profile",
        action="store_true",
        help="Log opt-in shallow memory attribution for growth runtimes.",
    )
    parser.add_argument(
        "--growth-memory-profile-top-n",
        type=int,
        default=20,
        help="Number of GC type and runner attribute entries in growth profiles.",
    )
    parser.add_argument(
        "--growth-memory-profile-sample-nodes",
        type=int,
        default=2000,
        help="Maximum live tree nodes to sample for growth memory profiles.",
    )
    parser.add_argument(
        "--growth-memory-profile-recursive",
        action="store_true",
        help="Log opt-in recursive owned-memory attribution for growth runtimes.",
    )
    parser.add_argument(
        "--growth-memory-profile-recursive-max-objects",
        type=_parse_optional_positive_int,
        default=None,
        help="Optional object-visit cap for recursive growth memory profiles.",
    )
    parser.add_argument(
        "--growth-memory-profile-recursive-max-depth",
        type=_parse_optional_recursive_profile_max_depth,
        default=None,
        help=(
            "Optional recursive traversal depth cap for growth memory profiles. "
            "Use 'none' to disable the depth cap."
        ),
    )
    parser.add_argument(
        "--growth-memory-profile-recursive-context-node-cap",
        type=_parse_optional_positive_int,
        default=None,
        help=("Optional profile-node cap for recursive context building diagnostics."),
    )
    parser.add_argument(
        "--growth-memory-profile-recursive-events",
        type=_parse_recursive_profile_events,
        default=("after_checkpoint_load",),
        help=(
            "Comma-separated growth events for recursive profiles. Defaults to "
            "after_checkpoint_load."
        ),
    )
    parser.add_argument(
        "--growth-memory-profile-recursive-complete-map",
        action="store_true",
        help=(
            "Allow uncapped recursive complete-map profiles when the recursive "
            "max object cap is 'none'."
        ),
    )
    parser.add_argument(
        "--diagnostic-stop-after-growth",
        action="store_true",
        help=(
            "Diagnostic growth-stage mode: run tree growth and after-growth "
            "profiling, then skip checkpoint/tree/export artifacts."
        ),
    )
    parser.add_argument(
        "--growth-additional-branch-budget",
        type=_parse_positive_int,
        default=None,
        help=(
            "Grow by this many additional branches from the branch count observed "
            "after checkpoint restore, instead of requiring a manually calculated "
            "absolute --tree-branch-limit."
        ),
    )
    parser.add_argument(
        "--growth-save-and-exit",
        action="store_true",
        help=(
            "Run one growth cycle, force a checkpoint save when possible, then "
            "exit cleanly."
        ),
    )
    parser.add_argument(
        "--growth-skip-training-export",
        action="store_true",
        help=(
            "Skip training tree export after growth while still saving the runtime "
            "checkpoint."
        ),
    )
    parser.add_argument(
        "--growth-state-eviction-policy",
        choices=("none", "cold_expanded", "frontier_cold"),
        default="none",
        help=(
            "Experimental opt-in growth-time state eviction policy. "
            "'cold_expanded' batch-evicts expanded materialized states that were "
            "not selected recently; 'frontier_cold' also evicts cold frontier "
            "materialized states."
        ),
    )
    parser.add_argument(
        "--growth-state-eviction-recent-window",
        type=int,
        default=1000,
        help=(
            "Number of recent selected nodes protected from experimental "
            "growth-time state eviction."
        ),
    )
    parser.add_argument(
        "--growth-state-rematerialization-cache-size",
        type=int,
        default=10000,
        help=("Maximum decoded states retained by the live compact-state resolver."),
    )
    parser.add_argument(
        "--growth-state-eviction-scan-interval-steps",
        type=int,
        default=100,
        help="Growth steps between bounded cold-state eviction scans.",
    )
    parser.add_argument(
        "--growth-state-eviction-scan-node-limit",
        type=int,
        default=5000,
        help="Maximum nodes inspected during one cold-state eviction scan.",
    )
    parser.add_argument(
        "--growth-state-eviction-payload-mode",
        choices=("anchor", "delta_when_safe"),
        default="anchor",
        help=(
            "Payload kind used by growth-time state eviction. 'anchor' preserves "
            "the C4 behavior; 'delta_when_safe' stores bounded parent-delta "
            "payloads when an unambiguous checkpoint-backed parent is available."
        ),
    )
    parser.add_argument(
        "--growth-state-eviction-delta-chain-max-depth",
        type=int,
        default=32,
        help=(
            "Maximum live parent-delta links from an evicted state to the nearest "
            "anchor before falling back to an anchor payload."
        ),
    )
    parser.add_argument(
        "--candidate-checkpoint-load-headroom-factor",
        type=float,
        default=60.0,
        help=(
            "Multiplier applied to compressed candidate-checkpoint size when "
            "forecasting pre-load RAM headroom."
        ),
    )
    parser.add_argument(
        "--candidate-checkpoint-load-min-headroom-mb",
        type=int,
        default=512,
        help="Minimum estimated RAM headroom for candidate checkpoint load.",
    )
    parser.add_argument(
        "--dataset-streaming-sharded-reader",
        action="store_true",
        help="Opt in to bounded Dataset extraction for supported sharded JSONL exports.",
    )
    parser.add_argument(
        "--reevaluation-streaming-sharded-reader",
        action="store_true",
        help="Opt in to bounded indexed sharded Reevaluation (legacy formats/evaluators fall back).",
    )
    parser.add_argument(
        "--reevaluation-max-nodes-per-patch",
        type=int,
        default=10_000,
        help="Maximum nodes to include in one reevaluation patch.",
    )
    parser.add_argument(
        "--verbose-checkpoint-logs",
        action="store_true",
        help=(
            "Enable detailed Anemone checkpoint restore/build internals such as "
            "restore phases and delta-candidate rejection logs."
        ),
    )
    parser.add_argument(
        "--memory-diagnostics",
        action="store_true",
        help="Log lightweight process memory diagnostics at bootstrap cycle phases.",
    )
    parser.add_argument(
        "--memory-diagnostics-gc-growth",
        action="store_true",
        help="Also log aggregate Python GC object counts by type.",
    )
    parser.add_argument(
        "--memory-diagnostics-tracemalloc",
        action="store_true",
        help="Also log tracemalloc allocation diffs between memory checkpoints.",
    )
    parser.add_argument(
        "--memory-diagnostics-torch-tensors",
        action="store_true",
        help="Also log aggregate live torch.Tensor counts and storage bytes.",
    )
    parser.add_argument(
        "--memory-diagnostics-referrers",
        action="store_true",
        help="Also log bounded referrer chains for selected live GC object types.",
    )
    parser.add_argument(
        "--memory-diagnostics-referrer-type-pattern",
        action="append",
        default=[],
        help=(
            "Fully qualified type name, substring, or glob for referrer diagnostics. "
            "May be passed multiple times."
        ),
    )
    parser.add_argument(
        "--memory-diagnostics-referrer-max-objects-per-type",
        type=int,
        default=2,
        help="Number of matching objects to inspect per type for referrer diagnostics.",
    )
    parser.add_argument(
        "--memory-diagnostics-referrer-max-depth",
        type=int,
        default=2,
        help="Maximum recursive referrer depth to log.",
    )
    parser.add_argument(
        "--memory-diagnostics-top-n",
        type=int,
        default=20,
        help="Number of GC/tracemalloc entries to log per memory checkpoint.",
    )
    parser.add_argument(
        "--min-available-ram-mb",
        type=_parse_optional_non_negative_int,
        default=None,
        help=(
            "Minimum available RAM in MiB required before heavy artifact-pipeline "
            "loads; none or 0 disables the guard."
        ),
    )
    parser.add_argument(
        "--tree-branch-limit",
        type=int,
        default=DEFAULT_MORPION_TREE_BRANCH_LIMIT,
    )
    # Presence belongs to argparse; ordinary rollout defaults belong to the
    # domain dataclass. Other option groups retain their existing defaults.
    parser.add_argument(
        "--search-backend", choices=("python", "rust"), default=argparse.SUPPRESS
    )
    rollout = parser.add_argument_group("Rollout", argument_default=argparse.SUPPRESS)
    rollout.add_argument(
        "--rollout-after-opening",
        action="store_true",
        help="Enable Anemone rollout expansion after each selected opening.",
    )
    rollout.add_argument(
        "--rollout-max-extra-steps",
        type=_parse_optional_non_negative_int,
        help="'none' for unbounded-until-stop rollout, or a non-negative integer.",
    )
    rollout.add_argument(
        "--rollout-action-selector-kind",
        choices=[
            "first_openable",
            "random_openable",
            "no_rollout",
            "first_legal_prefer_openable",
            "random_legal_prefer_openable",
        ],
    )
    rollout.add_argument(
        "--rollout-evidence-mode",
        choices=["value_only"],
        help="Explicit compact value-only outcomes; managed resources required.",
    )
    rollout.add_argument("--rollout-random-seed", type=int)
    rollout.add_argument(
        "--rollout-allocation-count",
        type=int,
        help="Opt into uniform selective rollouts with this many distinct actions per parent (recipe: 2).",
    )
    rollout.add_argument(
        "--rollout-allocation-random-seed",
        type=int,
        help="Required selective-allocation seed, distinct from search and continuation seeds.",
    )
    rollout.add_argument(
        "--rollout-stop-on-existing-node",
        action="store_true",
    )
    parser.add_argument(
        "--reevaluation-blend-alpha",
        type=float,
        default=1.0,
        help=(
            "Blend new reevaluation direct values with existing live values. "
            "1.0 replaces values exactly (default). Scientific EMA uses 0 < alpha < 1, "
            "fixed at creation, and skips repeated observations of the same model."
        ),
    )
    parser.add_argument(
        "--queued-reevaluation",
        action="store_true",
        help="Fresh scientific runs: compute bounded rolling chunks ahead of Growth; persist the policy at genesis.",
    )
    return parser


def _validate_pipeline_stage_cli(
    *,
    parser: argparse.ArgumentParser,
    pipeline_mode: str,
    pipeline_stage: str,
    pipeline_generation: int | None,
    growth_additional_branch_budget: int | None,
    growth_save_and_exit: bool,
    diagnostic_stop_after_growth: bool,
    tree_branch_limit_explicit: bool,
) -> None:
    """Validate CLI stage selection against the chosen pipeline mode."""
    if pipeline_mode == "single_process" and pipeline_stage != "loop":
        parser.error(
            "--pipeline-stage is only valid with 'loop' when --pipeline-mode is single_process."
        )
    if pipeline_generation is not None and pipeline_stage not in {
        "dataset",
        "training",
    }:
        parser.error(
            "--pipeline-generation is only valid with --pipeline-stage dataset or training."
        )
    if (
        pipeline_mode == "artifact_pipeline"
        and pipeline_stage in {"dataset", "training"}
        and pipeline_generation is None
    ):
        parser.error(
            "--pipeline-generation is required for --pipeline-stage dataset and training."
        )
    if growth_additional_branch_budget is not None and tree_branch_limit_explicit:
        parser.error(
            "--growth-additional-branch-budget conflicts with explicit "
            "--tree-branch-limit; choose one branch budget mode."
        )
    if growth_save_and_exit and diagnostic_stop_after_growth:
        parser.error(
            "--growth-save-and-exit conflicts with --diagnostic-stop-after-growth "
            "because diagnostic stop skips checkpoint/export artifacts."
        )


def launcher_args_from_cli(
    argv: Sequence[str] | None = None,
) -> MorpionBootstrapLauncherArgs:
    """Parse CLI arguments into the canonical launcher dataclass."""
    argv_list = list(argv) if argv is not None else sys.argv[1:]
    training_export_mode_explicit = False
    training_export_mode_explicit = any(
        argument == "--training-export-mode"
        or argument.startswith("--training-export-mode=")
        for argument in argv_list
    )
    min_available_ram_mb_explicit = any(
        argument == "--min-available-ram-mb"
        or argument.startswith("--min-available-ram-mb=")
        for argument in argv_list
    )
    tree_branch_limit_explicit = any(
        argument == "--tree-branch-limit" or argument.startswith("--tree-branch-limit=")
        for argument in argv_list
    )
    candidate_checkpoint_load_headroom_explicit = any(
        argument == "--candidate-checkpoint-load-headroom-factor"
        or argument == "--candidate-checkpoint-load-min-headroom-mb"
        or argument.startswith((
            "--candidate-checkpoint-load-headroom-factor=",
            "--candidate-checkpoint-load-min-headroom-mb=",
        ))
        for argument in argv_list
    )
    recursive_max_depth_explicit = any(
        argument == "--growth-memory-profile-recursive-max-depth"
        or argument.startswith("--growth-memory-profile-recursive-max-depth=")
        for argument in argv_list
    )
    parser = build_launcher_argument_parser()
    parsed = parser.parse_args(argv_list)
    search_backend = getattr(parsed, "search_backend", "python")
    search_backend_explicit = hasattr(parsed, "search_backend")
    rollout_inputs = {
        field: vars(parsed)[destination]
        for destination, field in ROLLOUT_CONFIG_FIELDS.items()
        if destination in vars(parsed)
    }
    rollout_config_explicit = bool(rollout_inputs)
    if parsed.queued_reevaluation and not parsed.scientific:
        parser.error("--queued-reevaluation requires --scientific")
    legacy_target_explicit = any(
        a.split("=", 1)[0] in ("--use-backed-up-value", "--no-use-backed-up-value")
        for a in argv_list
    )
    if parsed.dataset_target_source is not None:
        if not parsed.scientific or legacy_target_explicit:
            parser.error(
                "--dataset-target-source requires --scientific and excludes --[no-]use-backed-up-value"
            )
    elif (
        parsed.scientific_operation == "prepare-continuous"
        and not legacy_target_explicit
    ):
        parsed.dataset_target_source = "effective"
    if parsed.dataset_target_source is not None:
        parsed.use_backed_up_value = None
    quiet_worker_startup = (
        parsed.quiet_worker_startup
        or os.environ.get("MORPION_SUPERVISED_WORKER") == "1"
    )
    if parsed.scientific:
        parsed.pipeline_mode = "artifact_pipeline"
    if parsed.scientific_operation == "prepare-continuous":
        if not any(
            a.split("=", 1)[0]
            in {"--automatic-activation", "--no-automatic-activation"}
            for a in argv_list
        ):
            parsed.automatic_activation = True
        if not any(a.startswith("--max-growth-steps-per-cycle") for a in argv_list):
            parsed.max_growth_steps_per_cycle = 32
        if not rollout_config_explicit:
            rollout_inputs.update(enabled=True, max_extra_steps=2)
    if parsed.scientific_operation is None:
        _validate_pipeline_stage_cli(
            parser=parser,
            pipeline_mode=parsed.pipeline_mode,
            pipeline_stage=parsed.pipeline_stage,
            pipeline_generation=parsed.pipeline_generation,
            growth_additional_branch_budget=parsed.growth_additional_branch_budget,
            growth_save_and_exit=parsed.growth_save_and_exit,
            diagnostic_stop_after_growth=parsed.diagnostic_stop_after_growth,
            tree_branch_limit_explicit=tree_branch_limit_explicit,
        )
    from .continuous_contract import Policy
    from .generation_publication_io import read_object
    from .learning_schedule import BoundedGrowthWindow, ReadyBoundedGrowthWindow

    bootstrap_args = MorpionBootstrapArgs(
        learning_schedule=Policy.from_metadata(
            read_object(parsed.continuous_pipeline_policy)
        )
        if parsed.continuous_pipeline_policy is not None
        else ReadyBoundedGrowthWindow(parsed.ready_growth_max_cycles)
        if parsed.ready_growth_max_cycles is not None
        else BoundedGrowthWindow(parsed.growth_lookahead_cycles)
        if parsed.growth_lookahead_cycles is not None
        else Policy()
        if parsed.scientific_operation == "prepare-continuous"
        and parsed.automatic_activation
        else None,
        work_dir=parsed.work_dir,
        execution_profile=parsed.execution_profile,
        torch_intra_op_threads=parsed.torch_intra_op_threads,
        torch_inter_op_threads=parsed.torch_inter_op_threads,
        evaluator_family_preset=parsed.evaluator_family,
        training_device=parsed.training_device,
        max_growth_steps_per_cycle=parsed.max_growth_steps_per_cycle,
        growth_batch_new_nodes=parsed.growth_batch_new_nodes,
        growth_batch_seconds=parsed.growth_batch_seconds,
        live_checkpoint_seconds=parsed.live_checkpoint_seconds,
        live_checkpoint_reserve_seconds=parsed.live_checkpoint_reserve_seconds,
        save_after_seconds=parsed.save_after_seconds,
        save_after_tree_growth_factor=parsed.save_after_tree_growth_factor,
        require_exact_or_terminal=parsed.require_exact_or_terminal,
        min_depth=parsed.min_depth,
        min_visit_count=parsed.min_visit_count,
        max_rows=parsed.max_rows,
        use_backed_up_value=parsed.use_backed_up_value,
        dataset_target_source=parsed.dataset_target_source,
        value_supervision_policy=parsed.value_supervision_policy,
        dataset_sampling_policy=parsed.dataset_sampling_policy,
        dataset_confidence_policy="selected_value_v2"
        if parsed.dataset_target_source is not None
        else "legacy_v1",
        evaluator_update_policy=parsed.evaluator_update_policy,
        pipeline_mode=parsed.pipeline_mode,
        training_export_mode=parsed.training_export_mode,
        runtime_checkpoint_format=(
            "native-v1"
            if search_backend == "rust"
            and not any(
                token.split("=", 1)[0] == "--runtime-checkpoint-format"
                for token in argv_list
            )
            else parsed.runtime_checkpoint_format
        ),
        training_evaluator_names=_parse_training_evaluator_names(
            parsed.training_evaluator_names
        ),
        training_max_rows=parsed.training_max_rows,
        training_row_chunk_size=parsed.training_row_chunk_size,
        skip_evaluator_diagnostics=parsed.skip_evaluator_diagnostics,
        evaluator_diagnostics_max_rows=parsed.evaluator_diagnostics_max_rows,
        growth_memory_profile=parsed.growth_memory_profile,
        growth_memory_profile_top_n=parsed.growth_memory_profile_top_n,
        growth_memory_profile_sample_nodes=parsed.growth_memory_profile_sample_nodes,
        growth_memory_profile_recursive=parsed.growth_memory_profile_recursive,
        growth_memory_profile_recursive_max_objects=(
            parsed.growth_memory_profile_recursive_max_objects
        ),
        growth_memory_profile_recursive_max_depth=(
            parsed.growth_memory_profile_recursive_max_depth
        ),
        growth_memory_profile_recursive_max_depth_explicit=(
            recursive_max_depth_explicit
        ),
        growth_memory_profile_recursive_context_node_cap=(
            parsed.growth_memory_profile_recursive_context_node_cap
        ),
        growth_memory_profile_recursive_events=(
            parsed.growth_memory_profile_recursive_events
        ),
        growth_memory_profile_recursive_complete_map=(
            parsed.growth_memory_profile_recursive_complete_map
        ),
        diagnostic_stop_after_growth=parsed.diagnostic_stop_after_growth,
        growth_additional_branch_budget=parsed.growth_additional_branch_budget,
        growth_save_and_exit=parsed.growth_save_and_exit,
        growth_skip_training_export=parsed.growth_skip_training_export,
        growth_state_eviction_policy=parsed.growth_state_eviction_policy,
        growth_state_eviction_recent_window=(
            parsed.growth_state_eviction_recent_window
        ),
        growth_state_rematerialization_cache_size=(
            parsed.growth_state_rematerialization_cache_size
        ),
        growth_state_eviction_scan_interval_steps=(
            parsed.growth_state_eviction_scan_interval_steps
        ),
        growth_state_eviction_scan_node_limit=(
            parsed.growth_state_eviction_scan_node_limit
        ),
        growth_state_eviction_payload_mode=parsed.growth_state_eviction_payload_mode,
        growth_state_eviction_delta_chain_max_depth=(
            parsed.growth_state_eviction_delta_chain_max_depth
        ),
        candidate_checkpoint_load_headroom_factor=(
            parsed.candidate_checkpoint_load_headroom_factor
        ),
        candidate_checkpoint_load_min_headroom_mb=(
            parsed.candidate_checkpoint_load_min_headroom_mb
        ),
        dataset_family_target_policy=cast(
            "PvFamilyTargetPolicy",
            parsed.dataset_family_target_policy,
        ),
        dataset_family_prediction_blend=parsed.dataset_family_prediction_blend,
        memory_diagnostics=parsed.memory_diagnostics,
        memory_diagnostics_gc_growth=parsed.memory_diagnostics_gc_growth,
        memory_diagnostics_tracemalloc=parsed.memory_diagnostics_tracemalloc,
        memory_diagnostics_torch_tensors=parsed.memory_diagnostics_torch_tensors,
        memory_diagnostics_referrers=parsed.memory_diagnostics_referrers,
        memory_diagnostics_referrer_type_patterns=tuple(
            parsed.memory_diagnostics_referrer_type_pattern
        ),
        memory_diagnostics_referrer_max_objects_per_type=(
            parsed.memory_diagnostics_referrer_max_objects_per_type
        ),
        memory_diagnostics_referrer_max_depth=(
            parsed.memory_diagnostics_referrer_max_depth
        ),
        memory_diagnostics_top_n=parsed.memory_diagnostics_top_n,
        min_available_ram_mb=parsed.min_available_ram_mb,
        tree_branch_limit=parsed.tree_branch_limit,
        reevaluation_blend_alpha=parsed.reevaluation_blend_alpha,
        queued_reevaluation=parsed.queued_reevaluation,
        search=MorpionBootstrapSearchConfig(
            backend=search_backend,
            rollout=MorpionBootstrapRolloutConfig(**rollout_inputs),
        ),
    )
    return MorpionBootstrapLauncherArgs(
        bootstrap_args=bootstrap_args,
        continual_policy=_parsed_continual_policy(parsed)
        if parsed.scientific_operation == "prepare-continuous"
        else None,
        cluster_script=parsed.cluster_script,
        scientific=parsed.scientific,
        scientific_operation=parsed.scientific_operation,
        scientific_config=parsed.scientific_config,
        seed_model=parsed.seed_model,
        activation_request=parsed.activation_request,
        initial_nodes=parsed.initial_nodes,
        reader_cache_dir=parsed.reader_cache_dir,
        max_cycles=parsed.max_cycles,
        pipeline_stage=cast("MorpionPipelineStage", parsed.pipeline_stage),
        pipeline_generation=parsed.pipeline_generation,
        reevaluation_max_nodes_per_patch=parsed.reevaluation_max_nodes_per_patch,
        dataset_streaming_sharded_reader=parsed.dataset_streaming_sharded_reader,
        reevaluation_streaming_sharded_reader=parsed.reevaluation_streaming_sharded_reader,
        verbose_checkpoint_logs=parsed.verbose_checkpoint_logs,
        training_export_mode_explicit=training_export_mode_explicit,
        search_backend_explicit=search_backend_explicit,
        rollout_config_explicit=rollout_config_explicit,
        min_available_ram_mb_explicit=min_available_ram_mb_explicit,
        tree_branch_limit_explicit=tree_branch_limit_explicit,
        candidate_checkpoint_load_headroom_explicit=(
            candidate_checkpoint_load_headroom_explicit
        ),
        allow_evaluator_catalog_extension=parsed.allow_evaluator_catalog_extension,
        open_dashboard=parsed.open_dashboard,
        print_startup_summary=(
            False if quiet_worker_startup else parsed.print_startup_summary
        ),
        print_dashboard_hint=False
        if quiet_worker_startup
        else parsed.print_dashboard_hint,
        quiet_worker_startup=quiet_worker_startup,
        persistent_worker=parsed.persistent_worker,
        live_checkpoint_explicit=any(
            argument.startswith((
                "--live-checkpoint-seconds",
                "--live-checkpoint-reserve-seconds",
            ))
            for argument in argv_list
        ),
        worker_poll_seconds=parsed.worker_poll_seconds,
        worker_max_jobs=parsed.worker_max_jobs,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the canonical Morpion bootstrap launcher CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    launcher_args = launcher_args_from_cli(argv)
    from .execution_profile import launcher_execution
    from .pipeline_memory import managed_temporary_directory

    managed_temporary_directory()

    with launcher_execution(launcher_args, process_start=True) as configured:
        if configured.persistent_worker:
            from .persistent_worker import run_persistent_worker

            return run_persistent_worker(configured)
        return _run_launcher_cli(configured)


def _run_launcher_cli(
    launcher_args: MorpionBootstrapLauncherArgs, *, _job_id: int | None = None
) -> int:
    """Register/execute/finish under the already established process policy."""
    from .continuous_resources import require_reader_disk_headroom
    from .pipeline_memory import (
        managed_temporary_directory,
        reader_cache_directory,
        reader_cache_scope,
    )

    managed_temporary_directory()
    require_reader_disk_headroom()
    if launcher_args.reader_cache_dir is not None:
        reader_cache_directory(launcher_args.reader_cache_dir)
    _configure_anemone_checkpoint_logging(
        verbose_checkpoint_logs=launcher_args.verbose_checkpoint_logs
    )
    paths = MorpionBootstrapPaths.from_work_dir(launcher_args.bootstrap_args.work_dir)
    if launcher_args.scientific_operation == "inspect":
        run_morpion_bootstrap_experiment(launcher_args)
        return 0
    if launcher_args.scientific_operation == "prepare-continuous":
        from .generation_publication_io import require

        require(
            not paths.work_dir.exists(),
            "Prepare into a new workspace; existing runs are read-only inputs.",
        )
    paths.ensure_directories()
    if _job_id is None:
        register_current_launcher_process(paths)
    # Preparation must see an empty scientific workspace. Observation files are
    # not inputs and must not cause its fresh-workspace check to reject the CLI.
    observation = (
        None
        if launcher_args.scientific_operation == "prepare-continuous"
        else WorkerObservation(
            paths.work_dir, launcher_args.pipeline_stage, job_id=_job_id
        )
    )
    exit_code = 0
    try:
        # A single CLI call owns its readers. The supervisor passes its explicit
        # source scope when repeated calls should reuse an index instead.
        with (
            TemporaryDirectory(
                prefix="morpion-reader-", dir=managed_temporary_directory()
            )
            if launcher_args.scientific and launcher_args.reader_cache_dir is None
            else nullcontext(None)
        ) as directory:
            if directory is not None:
                launcher_args = replace(launcher_args, reader_cache_dir=Path(directory))
                LOGGER.info("[reader-cache] private invocation scope=%s", directory)
            with reader_cache_scope(launcher_args.reader_cache_dir):
                run_morpion_bootstrap_experiment(launcher_args)
    except GrowthFinalizationDeadlineError:
        if not launcher_args.scientific or launcher_args.pipeline_stage != "growth":
            exit_code = 1
            raise
        # Both deadline guards precede the sole authoritative replacement.
        # Preserve its refusal; the native monitor still decides run closure.
        LOGGER.info("[growth] original deadline expired; private attempt not committed")
        return 0
    except BaseException:
        exit_code = 1
        raise
    else:
        return exit_code
    finally:
        if observation is not None:
            observation.finish(exit_code)
        if _job_id is None:
            mark_current_launcher_process_stopped(paths, exit_code=exit_code)


def _resolve_run_mode(
    *,
    config_exists: bool,
    control_exists: bool,
    run_state_exists: bool,
    history_exists: bool,
    latest_status_exists: bool,
) -> str:
    """Classify the work directory as fresh, resume, or partial."""
    if run_state_exists:
        return "resume"
    if any((config_exists, control_exists, history_exists, latest_status_exists)):
        return "partial artifacts"
    return "fresh run"


def _latest_generation(startup_status: _LauncherStartupStatus) -> int | None:
    """Return the latest known generation for summary rendering."""
    if startup_status.run_state is not None:
        return startup_status.run_state.generation
    if startup_status.latest_status is not None:
        return startup_status.latest_status.latest_generation
    return None


def _latest_cycle_index(startup_status: _LauncherStartupStatus) -> int | None:
    """Return the latest known cycle index for summary rendering."""
    if startup_status.run_state is not None:
        return startup_status.run_state.cycle_index
    if startup_status.latest_status is not None:
        return startup_status.latest_status.latest_cycle_index
    return None


def _render_config_state(config_exists: bool) -> str:
    """Render whether the persisted config already exists."""
    if config_exists:
        return "present"
    return "absent; will be written from launcher args"


def _render_presence(is_present: bool) -> str:
    """Render a stable presence/absence marker."""
    return "present" if is_present else "absent"


def _render_optional_text(value: str | None) -> str:
    """Render optional text consistently in launcher output."""
    return "none" if value is None else value


def _render_evaluator_family_line(startup_status: _LauncherStartupStatus) -> str:
    """Render one explicit evaluator-family provenance line for operators."""
    source = startup_status.evaluator_family_source
    preset = startup_status.resolved_evaluator_family_preset
    if source == "explicit_config":
        return "none (explicit evaluators_config)"
    if source == "explicit" and preset is not None:
        return f"{preset} (explicit)"
    if source == "launcher_default" and preset is not None:
        return f"{preset} (launcher default)"
    if source == "legacy_default":
        return "none (legacy default)"
    return _render_optional_text(preset)


def _render_optional_int(value: int | None) -> str:
    """Render optional integers consistently in launcher output."""
    return "n/a" if value is None else str(value)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "MorpionBootstrapLauncherArgs",
    "build_launcher_argument_parser",
    "launcher_args_from_cli",
    "main",
    "run_morpion_bootstrap_experiment",
]
