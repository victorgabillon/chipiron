"""Training helpers shared by Morpion bootstrap workflows."""

import logging
import math
import time
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, cast

from chipiron.environments.morpion.learning import (
    MorpionSupervisedRows,
    MorpionSupervisedRowsSource,
    iter_morpion_supervised_rows_from_path,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
    MorpionStreamingTrainingArgs,
    MorpionTrainingArgs,
    UnsupportedMorpionDiagnosticInputFormatError,
    train_morpion_regressor,
    train_morpion_regressor_streaming,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    MorpionTrainingContinuation,
    candidate_training_seed,
)
from chipiron.learning.selection import best_validation_candidate
from chipiron.learning.training_timing import bootstrap_training_timing_options

from .bootstrap_errors import (
    MissingBootstrapSelectedEvaluatorError,
    NoSelectableMorpionEvaluatorError,
    UnknownForcedMorpionEvaluatorError,
)
from .bootstrap_memory import log_after_cycle_gc
from .evaluator_config import MorpionEvaluatorsConfig
from .evaluator_diagnostics import (
    append_evaluator_training_diagnostics_history,
    build_evaluator_training_diagnostics,
    diagnostics_path,
    load_previous_evaluator_for_diagnostics,
    save_evaluator_training_diagnostics,
)
from .history import MorpionEvaluatorMetrics
from .performance import StageMeasurement, persist_stage_measurement
from .pipeline_artifacts import MorpionPipelineEvaluatorTrainingResult
from .pipeline_memory import log_pipeline_memory
from .training_logging import (
    log_training_evaluator_done,
    log_training_evaluator_failed,
    log_training_evaluator_start,
    log_training_progress,
    should_log_training_progress,
    training_chunk_count,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
        MorpionRegressor,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.shared_preparation import (
        _PreparedInputs,
    )

    from .bootstrap_args import MorpionBootstrapArgs
    from .bootstrap_paths import MorpionBootstrapPaths
    from .control import MorpionBootstrapControl
    from .evaluator_config import MorpionEvaluatorSpec
    from .profiling.memory_diagnostics import MemoryDiagnostics
    from .run_state import MorpionBootstrapRunState

LOGGER = logging.getLogger(__name__)
DEFAULT_STREAMING_DIAGNOSTIC_ROWS = 60
DIAGNOSTIC_SAMPLE_POLICY = "first_n"


class InvalidTrainingMetricError(TypeError):
    """Raised when persisted training metrics have the wrong value shape."""

    @classmethod
    def expected_numeric(cls, key: str) -> InvalidTrainingMetricError:
        """Build the canonical numeric-metric error."""
        return cls(f"Training metric {key!r} must be numeric.")

    @classmethod
    def expected_optional_numeric(cls, key: str) -> InvalidTrainingMetricError:
        """Build the canonical optional-numeric-metric error."""
        return cls(f"Training metric {key!r} must be numeric or None.")

    @classmethod
    def expected_optional_string(cls, key: str) -> InvalidTrainingMetricError:
        """Build the canonical optional-string-metric error."""
        return cls(f"Training metric {key!r} must be a string or None.")


@dataclass(frozen=True, slots=True)
class BootstrapTrainingResult:
    """Metrics and selected evaluator produced by bootstrap model training."""

    generation: int
    evaluator_metrics: dict[str, MorpionEvaluatorMetrics]
    evaluator_results: dict[str, MorpionPipelineEvaluatorTrainingResult]
    model_bundle_paths: dict[str, str]
    selected_evaluator_name: str
    selection_policy: str
    training_duration_s: float


def resolve_previous_model_bundle_path(
    *,
    paths: MorpionBootstrapPaths,
    run_state: MorpionBootstrapRunState,
    evaluator_name: str,
) -> Path | None:
    """Return the previous evaluator bundle path when one exists."""
    if run_state.latest_model_bundle_paths is None:
        return None
    relative_path = run_state.latest_model_bundle_paths.get(evaluator_name)
    if relative_path is None:
        return None
    return paths.resolve_work_dir_path(relative_path)


def morpion_training_args_from_evaluator_spec(
    *,
    spec: MorpionEvaluatorSpec,
    dataset_file: str | Path,
    output_dir: str | Path,
    shuffle: bool,
    validation_fraction: float,
    validation_seed: int,
    device: str,
    continuation: MorpionTrainingContinuation | None = None,
) -> MorpionTrainingArgs:
    """Build training args for one evaluator spec."""
    return MorpionTrainingArgs(
        dataset_file=dataset_file,
        output_dir=output_dir,
        batch_size=spec.batch_size,
        num_epochs=spec.num_epochs,
        learning_rate=spec.learning_rate,
        shuffle=shuffle,
        model_kind=spec.model_type,
        feature_subset_name=spec.feature_subset_name,
        feature_names=spec.feature_names,
        hidden_sizes=spec.hidden_sizes,
        legacy_graph_tokens=spec.legacy_graph_tokens,
        entity_max_tokens=spec.entity_max_tokens,
        entity_input_feature_dim=spec.entity_input_feature_dim,
        entity_d_model=spec.entity_d_model,
        entity_n_head=spec.entity_n_head,
        entity_n_layer=spec.entity_n_layer,
        entity_dim_feedforward=spec.entity_dim_feedforward,
        entity_dropout_ratio=spec.entity_dropout_ratio,
        entity_pooling=spec.entity_pooling,
        entity_output_tanh=spec.entity_output_tanh,
        entity_use_validity_feature=spec.entity_use_validity_feature,
        entity_relation_schema=spec.entity_relation_schema,
        entity_relation_type_count=spec.entity_relation_type_count,
        relation_bias_scale=spec.relation_bias_scale,
        validation_fraction=validation_fraction,
        validation_seed=validation_seed,
        device=device,
        continuation=continuation,
        stable_validation_split=continuation is not None,
    )


def _candidate_continuation(
    args: MorpionBootstrapArgs,
    run_state: MorpionBootstrapRunState,
    generation: int,
    name: str,
) -> MorpionTrainingContinuation | None:
    """Use only parents captured by durable admission, independently of diagnostics."""
    if args.continual_learning is None:
        return None
    parents = run_state.metadata.get("candidate_training_parents")
    from .generation_publication_io import require

    require(
        isinstance(parents, dict) and name in parents,
        "Continual training requires captured accepted candidate parents.",
    )
    assert isinstance(parents, dict)
    parent = parents[name]
    path = (run_state.latest_model_bundle_paths or {}).get(name)
    require(
        (parent is None) == (path is None),
        "Accepted parent path is missing or ambiguous.",
    )
    seed = candidate_training_seed(
        args.continual_learning.seed,
        name,
        generation,
        paired_initial=args.value_supervision_policy is not None and parent is None,
    )
    return MorpionTrainingContinuation(
        candidate_name=name,
        seed=seed,
        parent_bundle=path,
        parent_bundle_sha256=None if parent is None else parent["model"]["sha256"],
        parent_weights_sha256=None if parent is None else parent["weights_sha256"],
        optimizer_state_policy=args.continual_learning.optimizer_state_policy,
        training_policy=args.continual_learning.training_policy,
    )


def persist_evaluator_training_diagnostics(
    *,
    paths: MorpionBootstrapPaths,
    generation: int,
    evaluator_name: str,
    rows: MorpionSupervisedRows,
    created_at: str,
    spec: MorpionEvaluatorSpec,
    model_before: MorpionRegressor | None,
    model_after: MorpionRegressor,
    training_metrics: Mapping[str, object] | None = None,
) -> None:
    """Persist evaluator diagnostics without changing bootstrap semantics."""
    try:
        diagnostics = build_evaluator_training_diagnostics(
            generation=generation,
            evaluator_name=evaluator_name,
            rows=rows,
            created_at=created_at,
            feature_subset_name=spec.feature_subset_name,
            feature_names=spec.feature_names,
            model_before=model_before,
            model_after=model_after,
            training_metrics=training_metrics,
        )
        output_path = diagnostics_path(paths.work_dir, generation, evaluator_name)
        save_evaluator_training_diagnostics(diagnostics, output_path)
        append_evaluator_training_diagnostics_history(diagnostics, paths.work_dir)
        LOGGER.info(
            "[diagnostics] saved generation=%s evaluator=%s path=%s examples=%s worst=%s",
            generation,
            evaluator_name,
            output_path,
            len(diagnostics.representative_examples),
            len(diagnostics.worst_examples),
        )
    except UnsupportedMorpionDiagnosticInputFormatError:
        LOGGER.warning(
            "[diagnostics] skipped generation=%s evaluator=%s reason=%s",
            generation,
            evaluator_name,
            UnsupportedMorpionDiagnosticInputFormatError.reason,
        )
    except Exception:  # pylint: disable=broad-exception-caught
        LOGGER.exception(
            "[diagnostics] save_failed generation=%s evaluator=%s",
            generation,
            evaluator_name,
        )


def select_active_evaluator_name(
    evaluator_metrics: Mapping[str, MorpionEvaluatorMetrics],
    *,
    validation_only: bool = False,
) -> str:
    """Select the active evaluator using validation loss, falling back to final loss."""
    selectable_losses: list[tuple[str, float]] = []
    for evaluator_name, metrics in evaluator_metrics.items():
        selection_loss = (
            metrics.validation_loss if validation_only else _selection_loss(metrics)
        )
        if validation_only and (
            selection_loss is None
            or not math.isfinite(selection_loss)
            or not metrics.num_validation_samples
        ):
            raise NoSelectableMorpionEvaluatorError
        if selection_loss is not None:
            selectable_losses.append((evaluator_name, selection_loss))
    if not selectable_losses:
        raise NoSelectableMorpionEvaluatorError
    if validation_only:
        return best_validation_candidate(dict(selectable_losses))
    return min(selectable_losses, key=lambda item: (item[1],))[0]


def _required_metric_float(value: float | None, *, key: str) -> float:
    """Return one required numeric metric value or raise."""
    if value is None:
        raise InvalidTrainingMetricError.expected_numeric(key)
    return value


def _selection_loss(metrics: MorpionEvaluatorMetrics) -> float | None:
    """Return the finite loss used for evaluator selection."""
    if metrics.validation_loss is not None and math.isfinite(metrics.validation_loss):
        return metrics.validation_loss
    if metrics.final_loss is not None and math.isfinite(metrics.final_loss):
        return metrics.final_loss
    return None


def _has_validation_loss(
    evaluator_metrics: Mapping[str, MorpionEvaluatorMetrics],
) -> bool:
    """Return whether any evaluator reports a finite validation loss."""
    return any(
        metrics.validation_loss is not None and math.isfinite(metrics.validation_loss)
        for metrics in evaluator_metrics.values()
    )


def _metric_float(metrics: Mapping[str, object], key: str) -> float:
    value = metrics[key]
    if not isinstance(value, bool) and isinstance(value, int | float):
        return float(value)
    raise InvalidTrainingMetricError.expected_numeric(key)


def _metric_optional_float(metrics: Mapping[str, object], key: str) -> float | None:
    value = metrics.get(key)
    if value is None:
        return None
    if not isinstance(value, bool) and isinstance(value, int | float):
        return float(value)
    raise InvalidTrainingMetricError.expected_optional_numeric(key)


def _metric_int(
    metrics: Mapping[str, object],
    key: str,
    *,
    default: int | None = None,
) -> int:
    if key not in metrics:
        if default is None:
            raise KeyError(key)
        return default
    return int(_metric_float(metrics, key))


def _metric_optional_str(metrics: Mapping[str, object], key: str) -> str | None:
    value = metrics.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        return value
    raise InvalidTrainingMetricError.expected_optional_string(key)


def select_or_force_active_evaluator_name(
    *,
    evaluator_metrics: Mapping[str, MorpionEvaluatorMetrics],
    force_evaluator: str | None,
    validation_only: bool = False,
) -> str:
    """Return the forced evaluator when present, else the default auto-selection."""
    if force_evaluator is not None:
        if force_evaluator not in evaluator_metrics:
            raise UnknownForcedMorpionEvaluatorError(force_evaluator)
        return force_evaluator
    return select_active_evaluator_name(
        evaluator_metrics, validation_only=validation_only
    )


def restrict_evaluators_config(
    config: MorpionEvaluatorsConfig,
    evaluator_names: tuple[str, ...] | None,
) -> MorpionEvaluatorsConfig:
    """Return a config restricted to requested evaluator names, if any."""
    if not evaluator_names:
        return config
    missing_names = tuple(
        evaluator_name
        for evaluator_name in evaluator_names
        if evaluator_name not in config.evaluators
    )
    if missing_names:
        raise ValueError(
            "Unknown requested training evaluator names: " + ", ".join(missing_names)
        )
    return MorpionEvaluatorsConfig(
        evaluators={
            evaluator_name: config.evaluators[evaluator_name]
            for evaluator_name in evaluator_names
        }
    )


def diagnostic_rows_from_materialized_rows(
    rows: MorpionSupervisedRows,
    *,
    max_rows: int | None,
    source_format: str,
) -> MorpionSupervisedRows:
    """Return the bounded diagnostics view for materialized supervised rows."""
    if max_rows is None:
        return rows
    sample_rows = rows.rows[:max_rows]
    return replace(
        rows,
        rows=sample_rows,
        metadata={
            **rows.metadata,
            "diagnostic_sample_policy": DIAGNOSTIC_SAMPLE_POLICY,
            "diagnostic_sample_rows": len(sample_rows),
            "diagnostic_sample_max_rows": max_rows,
            "diagnostic_source_format": source_format,
        },
    )


def diagnostic_rows_from_streaming_rows(
    *,
    rows_path: Path,
    rows_source: MorpionSupervisedRowsSource,
    max_rows: int | None,
) -> MorpionSupervisedRows:
    """Return a bounded diagnostics sample from a streaming rows artifact."""
    effective_max_rows = (
        DEFAULT_STREAMING_DIAGNOSTIC_ROWS if max_rows is None else max_rows
    )
    sample_rows = tuple(
        iter_morpion_supervised_rows_from_path(
            rows_path,
            max_rows=effective_max_rows,
        )
    )
    return MorpionSupervisedRows(
        rows=sample_rows,
        metadata={
            **rows_source.metadata,
            "diagnostic_sample_policy": DIAGNOSTIC_SAMPLE_POLICY,
            "diagnostic_sample_rows": len(sample_rows),
            "diagnostic_sample_max_rows": effective_max_rows,
            "diagnostic_source_format": rows_source.format_kind,
        },
    )


def _log_diagnostic_sample(
    *,
    generation: int,
    evaluator_name: str,
    rows: MorpionSupervisedRows,
) -> None:
    if rows.metadata.get("diagnostic_sample_policy") != DIAGNOSTIC_SAMPLE_POLICY:
        return
    LOGGER.info(
        "[diagnostics] sampled generation=%s evaluator=%s rows=%s max_rows=%s "
        "policy=%s source_format=%s",
        generation,
        evaluator_name,
        rows.metadata.get("diagnostic_sample_rows", len(rows.rows)),
        rows.metadata.get("diagnostic_sample_max_rows"),
        rows.metadata.get("diagnostic_sample_policy"),
        rows.metadata.get("diagnostic_source_format"),
    )


def train_and_select_evaluators(
    *,
    args: MorpionBootstrapArgs,
    paths: MorpionBootstrapPaths,
    run_state: MorpionBootstrapRunState,
    rows: MorpionSupervisedRows,
    rows_path: Path,
    generation: int,
    timestamp_utc: str,
    resolved_evaluators_config: MorpionEvaluatorsConfig,
    resolved_control: MorpionBootstrapControl,
    memory: MemoryDiagnostics,
) -> BootstrapTrainingResult:
    """Train configured evaluators and select the active evaluator for search."""
    if (
        args.continual_learning is not None
        and args.continual_learning.transformer_cpu_threads is not None
    ):
        message = (
            "Transformer CPU threads require the continual streaming Training path."
        )
        raise ValueError(message)
    evaluator_metrics: dict[str, MorpionEvaluatorMetrics] = {}
    evaluator_results: dict[str, MorpionPipelineEvaluatorTrainingResult] = {}
    model_bundle_paths: dict[str, str] = {}
    training_started_at = time.perf_counter()
    memory.log("before_training")
    log_pipeline_memory(
        stage="training",
        generation=generation,
        event="start",
        rows_path=rows_path,
    )
    LOGGER.info(
        "[train] start evaluators=%s rows=%s",
        len(resolved_evaluators_config.evaluators),
        len(rows.rows),
    )
    evaluator_names = tuple(resolved_evaluators_config.evaluators)
    evaluator_count = len(evaluator_names)
    row_count = len(rows.rows)
    chunk_count = training_chunk_count(row_count=row_count, chunk_size=None)
    diagnostic_rows = None
    if not args.skip_evaluator_diagnostics:
        diagnostic_rows = diagnostic_rows_from_materialized_rows(
            rows,
            max_rows=args.evaluator_diagnostics_max_rows,
            source_format="json",
        )
    for evaluator_index, (evaluator_name, spec) in enumerate(
        resolved_evaluators_config.evaluators.items(),
        start=1,
    ):
        model_bundle_path = paths.model_bundle_path_for_generation(
            generation, evaluator_name
        )
        model_bundle_relative_path = paths.relative_to_work_dir(model_bundle_path)
        previous_model = None
        if not args.skip_evaluator_diagnostics:
            previous_model = load_previous_evaluator_for_diagnostics(
                resolve_previous_model_bundle_path(
                    paths=paths,
                    run_state=run_state,
                    evaluator_name=evaluator_name,
                )
            )
        LOGGER.info("[train] evaluator_start name=%s", evaluator_name)
        log_training_evaluator_start(
            generation=generation,
            evaluator_name=evaluator_name,
            evaluator_index=evaluator_index,
            evaluator_count=evaluator_count,
            row_count=row_count,
            chunk_count=chunk_count,
        )
        log_pipeline_memory(
            stage="training",
            generation=generation,
            event="before_evaluator",
            evaluator=evaluator_name,
        )
        evaluator_measurement = StageMeasurement(cuda_device=args.training_device)
        evaluator_started_at = time.perf_counter()
        try:
            trained_model, metrics = train_morpion_regressor(
                morpion_training_args_from_evaluator_spec(
                    spec=spec,
                    dataset_file=rows_path,
                    output_dir=model_bundle_path,
                    shuffle=args.shuffle,
                    validation_fraction=args.validation_fraction,
                    validation_seed=args.validation_seed,
                    device=args.training_device,
                    continuation=_candidate_continuation(
                        args, run_state, generation, evaluator_name
                    ),
                ),
                **bootstrap_training_timing_options(),
            )
        except Exception as exc:
            log_training_evaluator_failed(
                generation=generation,
                evaluator_name=evaluator_name,
                evaluator_index=evaluator_index,
                evaluator_count=evaluator_count,
                elapsed_s=time.perf_counter() - evaluator_started_at,
                error=exc,
            )
            raise
        evaluator_observation = evaluator_measurement.finish()
        evaluator_observation["training_timing_mode"] = metrics.get(
            "timing_mode", "legacy/unrecorded"
        )
        memory.log("after_model_save")
        evaluator_elapsed_s = time.perf_counter() - evaluator_started_at
        learning_rate = _metric_optional_float(metrics, "learning_rate")
        evaluator_metrics[evaluator_name] = MorpionEvaluatorMetrics(
            final_loss=_metric_float(metrics, "final_loss"),
            train_loss=_metric_optional_float(metrics, "train_loss"),
            validation_loss=_metric_optional_float(metrics, "validation_loss"),
            train_mae=_metric_optional_float(metrics, "train_mae"),
            validation_mae=_metric_optional_float(metrics, "validation_mae"),
            num_epochs=_metric_int(metrics, "num_epochs"),
            num_samples=_metric_int(metrics, "num_samples"),
            num_train_samples=_metric_int(
                metrics,
                "num_train_samples",
                default=_metric_int(metrics, "num_samples"),
            ),
            num_validation_samples=_metric_int(
                metrics,
                "num_validation_samples",
                default=0,
            ),
            batch_size=_metric_int(metrics, "batch_size", default=spec.batch_size),
            learning_rate=(
                learning_rate if learning_rate is not None else spec.learning_rate
            ),
            loss_name=_metric_optional_str(metrics, "loss_name") or "mse",
        )
        model_bundle_paths[evaluator_name] = model_bundle_relative_path
        evaluator_results[evaluator_name] = MorpionPipelineEvaluatorTrainingResult(
            final_loss=_required_metric_float(
                evaluator_metrics[evaluator_name].final_loss,
                key="final_loss",
            ),
            train_loss=evaluator_metrics[evaluator_name].train_loss,
            validation_loss=evaluator_metrics[evaluator_name].validation_loss,
            train_mae=evaluator_metrics[evaluator_name].train_mae,
            validation_mae=evaluator_metrics[evaluator_name].validation_mae,
            num_train_samples=evaluator_metrics[evaluator_name].num_train_samples,
            num_validation_samples=(
                evaluator_metrics[evaluator_name].num_validation_samples
            ),
            num_epochs=evaluator_metrics[evaluator_name].num_epochs,
            batch_size=evaluator_metrics[evaluator_name].batch_size,
            learning_rate=evaluator_metrics[evaluator_name].learning_rate,
            loss_name=evaluator_metrics[evaluator_name].loss_name,
            elapsed_s=evaluator_elapsed_s,
            model_bundle_path=model_bundle_paths[evaluator_name],
            performance=evaluator_observation,
        )
        LOGGER.info(
            "[train] evaluator_done name=%s train_loss=%s "
            "validation_loss=%s final_loss=%s elapsed=%.3fs",
            evaluator_name,
            evaluator_metrics[evaluator_name].train_loss,
            evaluator_metrics[evaluator_name].validation_loss,
            evaluator_metrics[evaluator_name].final_loss,
            evaluator_elapsed_s,
        )
        persist_stage_measurement(
            paths.work_dir,
            generation,
            "evaluator",
            {
                **evaluator_observation,
                "evaluator_name": evaluator_name,
                "metrics": {
                    key: metrics.get(key)
                    for key in (
                        "train_loss",
                        "validation_loss",
                        "train_mae",
                        "validation_mae",
                        "num_epochs",
                        "num_train_samples",
                        "num_validation_samples",
                        "final_loss",
                    )
                },
            },
        )
        log_training_evaluator_done(
            generation=generation,
            evaluator_name=evaluator_name,
            evaluator_index=evaluator_index,
            evaluator_count=evaluator_count,
            elapsed_s=evaluator_elapsed_s,
            row_count=row_count,
            output=model_bundle_relative_path,
            metrics=metrics,
        )
        log_pipeline_memory(
            stage="training",
            generation=generation,
            event="after_evaluator",
            evaluator=evaluator_name,
            final_loss=evaluator_metrics[evaluator_name].final_loss,
            validation_loss=evaluator_metrics[evaluator_name].validation_loss,
        )
        if args.skip_evaluator_diagnostics:
            LOGGER.info(
                "[diagnostics] skipped generation=%s evaluator=%s reason=skip_evaluator_diagnostics",
                generation,
                evaluator_name,
            )
        else:
            assert diagnostic_rows is not None
            _log_diagnostic_sample(
                generation=generation,
                evaluator_name=evaluator_name,
                rows=diagnostic_rows,
            )
            persist_evaluator_training_diagnostics(
                paths=paths,
                generation=generation,
                evaluator_name=evaluator_name,
                rows=diagnostic_rows,
                created_at=timestamp_utc,
                spec=spec,
                model_before=previous_model,
                model_after=trained_model,
                training_metrics=metrics,
            )
            memory.log("after_diagnostics")
        del previous_model
        del trained_model
        log_after_cycle_gc(memory, tag=f"after_evaluator:{evaluator_name}")

    LOGGER.info("[train] selection_start evaluators=%s", len(evaluator_metrics))
    selection_started_at = time.perf_counter()
    selected_evaluator_name: str | None = None
    selection_policy = (
        "forced_evaluator"
        if resolved_control.force_evaluator is not None
        else (
            "lowest_validation_loss"
            if _has_validation_loss(evaluator_metrics)
            else "lowest_final_loss"
        )
    )
    try:
        selected_evaluator_name = cast(
            "str | None",
            select_or_force_active_evaluator_name(
                evaluator_metrics=evaluator_metrics,
                force_evaluator=resolved_control.force_evaluator,
                validation_only=args.continual_learning is not None,
            ),
        )
    finally:
        LOGGER.info(
            "[train] selection_done elapsed=%.3fs selected=%s policy=%s",
            time.perf_counter() - selection_started_at,
            selected_evaluator_name,
            selection_policy,
        )
    if selected_evaluator_name is None:
        raise MissingBootstrapSelectedEvaluatorError

    training_duration_s = time.perf_counter() - training_started_at
    memory.log("after_training")
    log_pipeline_memory(
        stage="training",
        generation=generation,
        event="done",
        selected=selected_evaluator_name,
    )
    LOGGER.info("[train] done elapsed=%.3fs", training_duration_s)
    return BootstrapTrainingResult(
        generation=generation,
        evaluator_metrics=evaluator_metrics,
        evaluator_results=evaluator_results,
        model_bundle_paths=model_bundle_paths,
        selected_evaluator_name=selected_evaluator_name,
        selection_policy=selection_policy,
        training_duration_s=training_duration_s,
    )


def train_and_select_evaluators_streaming(
    *,
    args: MorpionBootstrapArgs,
    paths: MorpionBootstrapPaths,
    run_state: MorpionBootstrapRunState,
    rows_path: Path,
    rows_source: MorpionSupervisedRowsSource,
    generation: int,
    timestamp_utc: str,
    resolved_evaluators_config: MorpionEvaluatorsConfig,
    resolved_control: MorpionBootstrapControl,
    memory: MemoryDiagnostics,
    max_rows: int | None,
    chunk_size: int,
    prepared_inputs: _PreparedInputs | None = None,
) -> BootstrapTrainingResult:
    """Train configured evaluators from JSONL chunks and select the active one."""
    evaluator_metrics: dict[str, MorpionEvaluatorMetrics] = {}
    evaluator_results: dict[str, MorpionPipelineEvaluatorTrainingResult] = {}
    model_bundle_paths: dict[str, str] = {}
    training_started_at = time.perf_counter()
    memory.log("before_training_streaming")
    log_pipeline_memory(
        stage="training",
        generation=generation,
        event="start_streaming",
        rows_path=rows_path,
        row_count=rows_source.row_count,
        chunk_size=chunk_size,
    )
    LOGGER.info(
        "[train-stream] start evaluators=%s rows=%s chunk_size=%s max_rows=%s",
        len(resolved_evaluators_config.evaluators),
        rows_source.row_count,
        chunk_size,
        max_rows,
    )
    evaluator_names = tuple(resolved_evaluators_config.evaluators)
    evaluator_count = len(evaluator_names)
    row_count = (
        None
        if rows_source.row_count is None
        else min(rows_source.row_count, max_rows)
        if max_rows is not None
        else rows_source.row_count
    )
    chunk_count = training_chunk_count(row_count=row_count, chunk_size=chunk_size)
    diagnostic_rows: MorpionSupervisedRows | None = None
    if not args.skip_evaluator_diagnostics:
        diagnostic_rows = diagnostic_rows_from_streaming_rows(
            rows_path=rows_path,
            rows_source=rows_source,
            max_rows=args.evaluator_diagnostics_max_rows,
        )
    from .candidate_executor import execute_candidates
    from .candidate_job import CandidateJob, run_candidate
    from .candidate_preparation import prepare_candidate_inputs
    from .candidate_resources import resolve_candidate_plan

    jobs = {
        name: CandidateJob(
            name,
            MorpionStreamingTrainingArgs(
                training_args=morpion_training_args_from_evaluator_spec(
                    spec=spec,
                    dataset_file=rows_path,
                    output_dir=paths.model_bundle_path_for_generation(generation, name),
                    shuffle=args.shuffle,
                    validation_fraction=args.validation_fraction,
                    validation_seed=args.validation_seed,
                    device=args.training_device,
                    continuation=_candidate_continuation(
                        args, run_state, generation, name
                    ),
                ),
                row_chunk_size=chunk_size,
                max_rows=max_rows,
                **bootstrap_training_timing_options(),
            ),
            cpu_threads=args.continual_learning.transformer_cpu_threads
            if args.continual_learning is not None and name == "transformer_v1"
            else None,
        )
        for name, spec in resolved_evaluators_config.evaluators.items()
    }
    plan = resolve_candidate_plan(
        evaluator_count, args.continual_learning, args.training_device
    )
    parallel_results = None
    if plan is None:
        import torch

        LOGGER.info(
            "[train-stream] candidate_execution=inline workers=1 torch_threads=%s",
            torch.get_num_threads(),
        )
    if plan is not None:
        LOGGER.info("[train-stream] candidate_execution=%s", plan)
        parallel_results = execute_candidates(
            list(jobs.values()), plan, paths.work_dir / "candidate_execution"
        )

    with prepare_candidate_inputs(
        list(jobs.values()), serial=plan is None, borrowed=prepared_inputs
    ) as prepared:
        for evaluator_index, (evaluator_name, spec) in enumerate(
            resolved_evaluators_config.evaluators.items(),
            start=1,
        ):
            model_bundle_path = paths.model_bundle_path_for_generation(
                generation, evaluator_name
            )
            model_bundle_relative_path = paths.relative_to_work_dir(model_bundle_path)
            previous_model = None
            if not args.skip_evaluator_diagnostics:
                previous_model = load_previous_evaluator_for_diagnostics(
                    resolve_previous_model_bundle_path(
                        paths=paths,
                        run_state=run_state,
                        evaluator_name=evaluator_name,
                    )
                )
            LOGGER.info("[train-stream] evaluator_start name=%s", evaluator_name)
            log_training_evaluator_start(
                generation=generation,
                evaluator_name=evaluator_name,
                evaluator_index=evaluator_index,
                evaluator_count=evaluator_count,
                row_count=row_count,
                chunk_count=chunk_count,
            )
            log_pipeline_memory(
                stage="training",
                generation=generation,
                event="before_evaluator_streaming",
                evaluator=evaluator_name,
            )
            evaluator_measurement = StageMeasurement(cuda_device=args.training_device)
            evaluator_started_at = time.perf_counter()

            def _log_progress(
                chunk_index: int,
                rows_seen: int,
                epoch_index: int,
                epoch_count: int,
                evaluator_name: str = evaluator_name,
                evaluator_started_at: float = evaluator_started_at,
            ) -> None:
                if not should_log_training_progress(
                    chunk_index=chunk_index,
                    chunk_count=chunk_count,
                ):
                    return
                log_training_progress(
                    generation=generation,
                    evaluator_name=evaluator_name,
                    chunk_index=chunk_index,
                    chunk_count=chunk_count,
                    rows_seen=rows_seen,
                    row_count=row_count,
                    elapsed_s=time.perf_counter() - evaluator_started_at,
                    epoch_index=epoch_index,
                    epoch_count=epoch_count,
                )

            try:
                if parallel_results is None:
                    job = jobs[evaluator_name]
                    trained_model, metrics = run_candidate(
                        replace(
                            job,
                            training=replace(
                                job.training, progress_callback=_log_progress
                            ),
                        ),
                        trainer=(
                            train_morpion_regressor_streaming
                            if prepared is None
                            else partial(
                                train_morpion_regressor_streaming, _prepared=prepared
                            )
                        ),
                    )
                else:
                    from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
                        load_morpion_model_bundle,
                    )

                    trained_model, _, _ = load_morpion_model_bundle(model_bundle_path)
                    metrics = parallel_results[evaluator_name]["metrics"]

            except Exception as exc:
                log_training_evaluator_failed(
                    generation=generation,
                    evaluator_name=evaluator_name,
                    evaluator_index=evaluator_index,
                    evaluator_count=evaluator_count,
                    elapsed_s=time.perf_counter() - evaluator_started_at,
                    error=exc,
                )
                raise
            evaluator_observation = (
                evaluator_measurement.finish()
                if parallel_results is None
                else parallel_results[evaluator_name]["performance"]
            )
            evaluator_observation["training_timing_mode"] = metrics.get(
                "timing_mode", "legacy/unrecorded"
            )
            memory.log("after_model_save")
            evaluator_elapsed_s = (
                time.perf_counter() - evaluator_started_at
                if parallel_results is None
                else float(cast("float", evaluator_observation["elapsed_s"]))
            )
            learning_rate = _metric_optional_float(metrics, "learning_rate")
            evaluator_metrics[evaluator_name] = MorpionEvaluatorMetrics(
                final_loss=_metric_float(metrics, "final_loss"),
                train_loss=_metric_optional_float(metrics, "train_loss"),
                validation_loss=_metric_optional_float(metrics, "validation_loss"),
                train_mae=_metric_optional_float(metrics, "train_mae"),
                validation_mae=_metric_optional_float(metrics, "validation_mae"),
                num_epochs=_metric_int(metrics, "num_epochs"),
                num_samples=_metric_int(metrics, "num_samples"),
                num_train_samples=_metric_int(
                    metrics,
                    "num_train_samples",
                    default=_metric_int(metrics, "num_samples"),
                ),
                num_validation_samples=_metric_int(
                    metrics,
                    "num_validation_samples",
                    default=0,
                ),
                batch_size=_metric_int(metrics, "batch_size", default=spec.batch_size),
                learning_rate=(
                    learning_rate if learning_rate is not None else spec.learning_rate
                ),
                loss_name=_metric_optional_str(metrics, "loss_name") or "mse",
            )
            model_bundle_paths[evaluator_name] = model_bundle_relative_path
            evaluator_results[evaluator_name] = MorpionPipelineEvaluatorTrainingResult(
                final_loss=_required_metric_float(
                    evaluator_metrics[evaluator_name].final_loss,
                    key="final_loss",
                ),
                train_loss=evaluator_metrics[evaluator_name].train_loss,
                validation_loss=evaluator_metrics[evaluator_name].validation_loss,
                train_mae=evaluator_metrics[evaluator_name].train_mae,
                validation_mae=evaluator_metrics[evaluator_name].validation_mae,
                num_train_samples=evaluator_metrics[evaluator_name].num_train_samples,
                num_validation_samples=(
                    evaluator_metrics[evaluator_name].num_validation_samples
                ),
                num_epochs=evaluator_metrics[evaluator_name].num_epochs,
                batch_size=evaluator_metrics[evaluator_name].batch_size,
                learning_rate=evaluator_metrics[evaluator_name].learning_rate,
                loss_name=evaluator_metrics[evaluator_name].loss_name,
                elapsed_s=evaluator_elapsed_s,
                model_bundle_path=model_bundle_paths[evaluator_name],
                performance=evaluator_observation,
            )
            LOGGER.info(
                "[train-stream] evaluator_done name=%s train_loss=%s "
                "validation_loss=%s final_loss=%s elapsed=%.3fs",
                evaluator_name,
                evaluator_metrics[evaluator_name].train_loss,
                evaluator_metrics[evaluator_name].validation_loss,
                evaluator_metrics[evaluator_name].final_loss,
                evaluator_elapsed_s,
            )
            persist_stage_measurement(
                paths.work_dir,
                generation,
                "evaluator",
                {
                    **evaluator_observation,
                    "evaluator_name": evaluator_name,
                    "metrics": {
                        key: metrics.get(key)
                        for key in (
                            "train_loss",
                            "validation_loss",
                            "train_mae",
                            "validation_mae",
                            "num_epochs",
                            "num_train_samples",
                            "num_validation_samples",
                            "final_loss",
                        )
                    },
                },
            )
            log_training_evaluator_done(
                generation=generation,
                evaluator_name=evaluator_name,
                evaluator_index=evaluator_index,
                evaluator_count=evaluator_count,
                elapsed_s=evaluator_elapsed_s,
                row_count=row_count,
                output=model_bundle_relative_path,
                metrics=metrics,
            )
            log_pipeline_memory(
                stage="training",
                generation=generation,
                event="after_evaluator_streaming",
                evaluator=evaluator_name,
                final_loss=evaluator_metrics[evaluator_name].final_loss,
                validation_loss=evaluator_metrics[evaluator_name].validation_loss,
            )
            if args.skip_evaluator_diagnostics:
                LOGGER.info(
                    "[diagnostics] skipped generation=%s evaluator=%s reason=skip_evaluator_diagnostics",
                    generation,
                    evaluator_name,
                )
            elif diagnostic_rows is not None:
                _log_diagnostic_sample(
                    generation=generation,
                    evaluator_name=evaluator_name,
                    rows=diagnostic_rows,
                )
                persist_evaluator_training_diagnostics(
                    paths=paths,
                    generation=generation,
                    evaluator_name=evaluator_name,
                    rows=diagnostic_rows,
                    created_at=timestamp_utc,
                    spec=spec,
                    model_before=previous_model,
                    model_after=trained_model,
                    training_metrics=metrics,
                )
                memory.log("after_diagnostics")
            del previous_model
            del trained_model
            log_after_cycle_gc(memory, tag=f"after_evaluator:{evaluator_name}")

    LOGGER.info("[train-stream] selection_start evaluators=%s", len(evaluator_metrics))
    selection_started_at = time.perf_counter()
    selected_evaluator_name: str | None = None
    selection_policy = (
        "forced_evaluator"
        if resolved_control.force_evaluator is not None
        else (
            "lowest_validation_loss"
            if _has_validation_loss(evaluator_metrics)
            else "lowest_final_loss"
        )
    )
    try:
        selected_evaluator_name = cast(
            "str | None",
            select_or_force_active_evaluator_name(
                evaluator_metrics=evaluator_metrics,
                force_evaluator=resolved_control.force_evaluator,
                validation_only=args.continual_learning is not None,
            ),
        )
    finally:
        LOGGER.info(
            "[train-stream] selection_done elapsed=%.3fs selected=%s policy=%s",
            time.perf_counter() - selection_started_at,
            selected_evaluator_name,
            selection_policy,
        )
    if selected_evaluator_name is None:
        raise MissingBootstrapSelectedEvaluatorError

    training_duration_s = time.perf_counter() - training_started_at
    memory.log("after_training_streaming")
    log_pipeline_memory(
        stage="training",
        generation=generation,
        event="done_streaming",
        selected=selected_evaluator_name,
    )
    LOGGER.info("[train-stream] done elapsed=%.3fs", training_duration_s)
    return BootstrapTrainingResult(
        generation=generation,
        evaluator_metrics=evaluator_metrics,
        evaluator_results=evaluator_results,
        model_bundle_paths=model_bundle_paths,
        selected_evaluator_name=selected_evaluator_name,
        selection_policy=selection_policy,
        training_duration_s=training_duration_s,
    )


__all__ = [
    "BootstrapTrainingResult",
    "MorpionStreamingTrainingArgs",
    "MorpionTrainingArgs",
    "diagnostic_rows_from_materialized_rows",
    "diagnostic_rows_from_streaming_rows",
    "morpion_training_args_from_evaluator_spec",
    "persist_evaluator_training_diagnostics",
    "resolve_previous_model_bundle_path",
    "restrict_evaluators_config",
    "select_active_evaluator_name",
    "select_or_force_active_evaluator_name",
    "train_and_select_evaluators",
    "train_and_select_evaluators_streaming",
    "train_morpion_regressor",
    "train_morpion_regressor_streaming",
]
