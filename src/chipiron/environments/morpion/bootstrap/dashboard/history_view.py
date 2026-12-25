"""Dashboard-ready read-only history views for Morpion bootstrap runs."""
# pylint: disable=too-many-lines

import logging
import shutil
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, cast

from anemone.training_export import load_training_tree_snapshot
from anemone.training_export.serialization import MalformedNodesFieldError

from chipiron.displays.morpion_svg_adapter import MorpionSvgAdapter
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.history import (
    MorpionBootstrapEvent,
    MorpionBootstrapFrontierStatus,
    MorpionBootstrapLatestStatus,
    MorpionBootstrapTreeStatus,
    MorpionEvaluatorMetrics,
    load_bootstrap_history,
    load_latest_bootstrap_status,
)
from chipiron.environments.morpion.bootstrap.linoo_selection_table import (
    LinooSelectionTable,
    load_linoo_selection_table,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionPipelineDatasetStatusArtifact,
    load_pipeline_dataset_status_file,
    load_pipeline_training_status_file,
)
from chipiron.environments.morpion.bootstrap.record_status import (
    MORPION_BOOTSTRAP_VARIANT,
    MorpionBootstrapRecordStatus,
    MorpionCertifiedRecordCandidate,
    current_frontier_score,
    current_record_score,
    select_best_certified_record_candidate_from_training_tree_snapshot,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    MorpionBootstrapRunState,
    load_bootstrap_run_state,
)
from chipiron.environments.morpion.bootstrap.sharded_training_export import (
    load_morpion_sharded_training_tree_snapshot,
)
from chipiron.environments.morpion.bootstrap.sharded_training_reader import (
    ShardedTrainingGenerationView,
    _source_kind,
)
from chipiron.environments.morpion.bootstrap.sharded_training_v2_contract import (
    CLOSED_KIND,
    KIND,
)
from chipiron.environments.morpion.bootstrap.streaming_dataset import (
    IndexedDatasetSource,
)
from chipiron.environments.morpion.learning import (
    InvalidMorpionStateRefPayloadError,
    decode_morpion_state_ref_payload,
)
from chipiron.environments.morpion.morpion_display import (
    MorpionDisplayPayload,
    MorpionNumberedPointReplayError,
    build_morpion_display_payload,
)
from chipiron.environments.morpion.types import MorpionDynamics

if TYPE_CHECKING:
    from collections.abc import Sequence

    from anemone.training_export import TrainingTreeSnapshot
    from atomheart.games.morpion.state import MorpionState as AtomMorpionState

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MorpionBootstrapRunView:
    """Loaded bootstrap artifacts for one Morpion work directory."""

    work_dir: Path
    run_state: MorpionBootstrapRunState | None
    latest_status: MorpionBootstrapLatestStatus
    history: tuple[MorpionBootstrapEvent, ...]


@dataclass(frozen=True, slots=True)
class _ResolvedTreeSnapshotReference:
    """Resolved latest tree snapshot path and optional fallback status message."""

    snapshot_path: Path | None
    snapshot_source: str | None
    status_message: str | None = None


@dataclass(frozen=True, slots=True)
class MorpionBootstrapRunSummary:
    """High-level summary of one Morpion bootstrap run."""

    num_cycles: int
    num_train_cycles: int
    num_no_train_cycles: int
    latest_cycle_index: int | None
    latest_generation: int | None
    latest_active_evaluator_name: str | None
    latest_tree_num_nodes: int | None
    latest_record_score: int | None
    latest_record_total_points: int | None
    latest_frontier_score: int | None
    latest_frontier_total_points: int | None
    latest_frontier_source: str | None
    latest_timestamp_utc: str | None


@dataclass(frozen=True, slots=True)
class IntTimeSeriesPoint:
    """One integer time-series point keyed by bootstrap cycle."""

    cycle_index: int
    generation: int
    timestamp_utc: str
    value: int


@dataclass(frozen=True, slots=True)
class OptionalIntTimeSeriesPoint:
    """One optional integer time-series point keyed by bootstrap cycle."""

    cycle_index: int
    generation: int
    timestamp_utc: str
    value: int | None


@dataclass(frozen=True, slots=True)
class OptionalFloatTimeSeriesPoint:
    """One optional float time-series point keyed by bootstrap cycle."""

    cycle_index: int
    generation: int
    timestamp_utc: str
    value: float | None


@dataclass(frozen=True, slots=True)
class ActiveEvaluatorTimeSeriesPoint:
    """One time-series point describing the active evaluator for a cycle."""

    cycle_index: int
    generation: int
    timestamp_utc: str
    active_evaluator_name: str | None


@dataclass(frozen=True, slots=True)
class TrainingTriggeredTimeSeriesPoint:
    """One time-series point describing whether training ran for a cycle."""

    cycle_index: int
    generation: int
    timestamp_utc: str
    triggered: bool


@dataclass(frozen=True, slots=True)
class EvaluatorSelectionSummary:
    """Summary of how the active evaluator changed over time."""

    latest_active_evaluator_name: str | None
    num_switches: int
    active_counts: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class MorpionRecordProgressSummary:
    """Summary of canonical Morpion record progression across history."""

    latest_score: int | None
    best_score: int | None
    first_cycle_reaching_best: int | None
    latest_total_points: int | None
    best_total_points: int | None


@dataclass(frozen=True, slots=True)
class TreeDepthDistributionRow:
    """One compact row describing the saved tree shape at one depth."""

    depth: int
    num_nodes: int
    cumulative_nodes: int


@dataclass(frozen=True, slots=True)
class MorpionTreeNodeClassificationSummary:
    """Compact exact and terminal classification summary for one saved tree."""

    total_nodes: int
    exact_nodes: int
    terminal_nodes: int
    exact_terminal_nodes: int
    non_exact_non_terminal_nodes: int
    unknown_classification_nodes: int = 0


@dataclass(frozen=True, slots=True)
class DiskUsageRow:
    """One dashboard-friendly disk-usage breakdown row."""

    label: str
    num_bytes: int | None


@dataclass(frozen=True, slots=True)
class DiskUsageSummary:
    """Disk-usage summary for one Morpion bootstrap work directory."""

    run_dir_num_bytes: int | None
    device_free_num_bytes: int | None
    device_used_num_bytes: int | None
    device_total_num_bytes: int | None
    run_dir_pct_of_device_total: float | None
    breakdown_rows: tuple[DiskUsageRow, ...]


@dataclass(frozen=True, slots=True)
class MorpionBootstrapDashboardData:
    """Bundled summaries and time series for future dashboard consumption."""

    run_summary: MorpionBootstrapRunSummary
    disk_usage_summary: DiskUsageSummary
    latest_tree_snapshot_status_message: str | None
    latest_tree_status: MorpionBootstrapTreeStatus | None
    latest_tree_node_classification_summary: MorpionTreeNodeClassificationSummary | None
    latest_certified_record_status: MorpionBootstrapRecordStatus | None
    latest_frontier_status: MorpionBootstrapFrontierStatus | None
    evaluator_selection_summary: EvaluatorSelectionSummary
    record_progress_summary: MorpionRecordProgressSummary
    tree_num_nodes: tuple[IntTimeSeriesPoint, ...]
    canonical_record_score: tuple[OptionalIntTimeSeriesPoint, ...]
    certified_record_score: tuple[OptionalIntTimeSeriesPoint, ...]
    record_total_points: tuple[OptionalIntTimeSeriesPoint, ...]
    dataset_num_rows: tuple[OptionalIntTimeSeriesPoint, ...]
    evaluator_loss_by_name: Mapping[str, tuple[OptionalFloatTimeSeriesPoint, ...]]
    active_evaluator: tuple[ActiveEvaluatorTimeSeriesPoint, ...]
    latest_tree_depth_distribution: tuple[TreeDepthDistributionRow, ...]
    latest_linoo_selection_table: LinooSelectionTable | None


@dataclass(frozen=True, slots=True)
class MorpionBootstrapCertifiedRecordBoardView:
    """Dashboard-ready rendering of the current strict certified Morpion record."""

    variant: str
    moves_since_start: int
    total_points: int
    is_exact: bool
    is_terminal: bool
    source: str
    board_svg: str
    board_text: str | None
    state_ref_payload: object = None
    display_payload: MorpionDisplayPayload | None = None
    snapshot_path: str | None = None
    snapshot_generation: int | None = None


@dataclass(frozen=True, slots=True)
class MorpionBootstrapTreeStatistics:
    """Requested saved-tree summaries, without global history or resource scans."""

    snapshot_path: Path | None
    status_message: str | None
    tree_status: MorpionBootstrapTreeStatus | None
    depth_distribution: tuple[TreeDepthDistributionRow, ...]
    classification: MorpionTreeNodeClassificationSummary | None
    linoo: LinooSelectionTable | None
    error_message: str | None


def _load_current_tree_run_view(work_dir: str | Path) -> MorpionBootstrapRunView:
    """Read current pointers and status, excluding the historical event stream."""
    paths = MorpionBootstrapPaths.from_work_dir(work_dir)
    return MorpionBootstrapRunView(
        work_dir=paths.work_dir,
        run_state=(
            load_bootstrap_run_state(paths.run_state_path)
            if paths.run_state_path.is_file()
            else None
        ),
        latest_status=load_latest_bootstrap_status(paths.latest_status_path),
        history=(),
    )


def saved_tree_statistics_identity(work_dir: str | Path) -> tuple[tuple[str, int], ...]:
    """Stat only current summary inputs; never decode a tree or read history."""
    paths = MorpionBootstrapPaths.from_work_dir(work_dir)
    resolved = _resolve_latest_tree_snapshot_reference(
        _load_current_tree_run_view(work_dir)
    )
    inputs = [
        paths.run_state_path,
        paths.latest_status_path,
        paths.latest_linoo_selection_table_path,
    ]
    if resolved.snapshot_path is not None:
        inputs.append(resolved.snapshot_path)
    return tuple(
        (str(path.resolve()), path.stat().st_mtime_ns if path.exists() else 0)
        for path in inputs
    )


def load_saved_tree_statistics(work_dir: str | Path) -> MorpionBootstrapTreeStatistics:
    """Explicit inspection through the authenticated reader, with bounded memory."""
    run_view = _load_current_tree_run_view(work_dir)
    resolved = _resolve_latest_tree_snapshot_reference(run_view)
    error_message = None
    tree_status: MorpionBootstrapTreeStatus | None = None
    classification: MorpionTreeNodeClassificationSummary | None = None
    try:
        with ExitStack() as resources:
            snapshot: object | None
            if resolved.snapshot_path is not None and _source_kind(
                resolved.snapshot_path
            ) in (CLOSED_KIND, KIND):
                cache = resources.enter_context(
                    TemporaryDirectory(prefix="morpion-tree-statistics-")
                )
                view = resources.enter_context(
                    ShardedTrainingGenerationView(
                        resolved.snapshot_path,
                        cache_dir=cache,
                        allow_scientific_v2=True,
                        allow_closed_snapshot=True,
                    )
                )
                snapshot = IndexedDatasetSource(view)
            else:
                snapshot = _load_resolved_training_tree_snapshot(resolved)
            if resolved.snapshot_path is not None and snapshot is None:
                error_message = f"Saved tree snapshot unavailable, unsupported or corrupt: {resolved.snapshot_path}"
            tree_status = (
                _snapshot_tree_status(snapshot)
                if snapshot is not None
                else _latest_tree_status(run_view, load_snapshot_if_missing=False)
            )
            classification = summarize_tree_node_classification(snapshot)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        error_message = f"Saved tree statistics unavailable: {exc}"
        tree_status = None
        classification = None
    return MorpionBootstrapTreeStatistics(
        snapshot_path=resolved.snapshot_path,
        status_message=resolved.status_message,
        tree_status=tree_status,
        depth_distribution=_tree_depth_distribution_rows_from_counts(
            {} if tree_status is None else tree_status.depth_node_counts
        ),
        classification=classification,
        linoo=load_latest_linoo_selection_table_for_dashboard(work_dir),
        error_message=error_message,
    )


def load_morpion_bootstrap_run_view(
    work_dir: str | Path,
) -> MorpionBootstrapRunView:
    """Load the persisted bootstrap artifacts for one work directory."""
    paths = MorpionBootstrapPaths.from_work_dir(work_dir)
    run_state = (
        load_bootstrap_run_state(paths.run_state_path)
        if paths.run_state_path.exists()
        else None
    )
    return MorpionBootstrapRunView(
        work_dir=paths.work_dir,
        run_state=run_state,
        latest_status=load_latest_bootstrap_status(paths.latest_status_path),
        history=load_bootstrap_history(paths.history_jsonl_path),
    )


def load_latest_linoo_selection_table_for_dashboard(
    work_dir: str | Path,
) -> LinooSelectionTable | None:
    """Load the latest Linoo selection table artifact when present."""
    paths = MorpionBootstrapPaths.from_work_dir(work_dir)
    return load_linoo_selection_table(paths.latest_linoo_selection_table_path)


def _dataset_status_artifacts(
    paths: MorpionBootstrapPaths,
) -> tuple[MorpionPipelineDatasetStatusArtifact, ...]:
    """Return readable dataset-status artifacts sorted by generation."""
    statuses: list[MorpionPipelineDatasetStatusArtifact] = []
    for status_path in sorted(
        paths.pipeline_dir.glob("generation_*/dataset_status.json")
    ):
        try:
            statuses.append(load_pipeline_dataset_status_file(status_path))
        except Exception:  # pylint: disable=broad-exception-caught
            LOGGER.warning(
                "Skipping unreadable dataset status artifact: %s",
                status_path,
                exc_info=True,
            )
    return tuple(statuses)


def _dataset_statuses_with_record(
    dataset_statuses: Sequence[MorpionPipelineDatasetStatusArtifact],
) -> tuple[MorpionPipelineDatasetStatusArtifact, ...]:
    """Return dataset-status artifacts that contain a certified record status."""
    return tuple(
        status for status in dataset_statuses if status.record_status is not None
    )


def _latest_dataset_record_status(
    dataset_statuses: Sequence[MorpionPipelineDatasetStatusArtifact],
) -> MorpionBootstrapRecordStatus | None:
    """Return the latest non-null certified record status from dataset artifacts."""
    for status in reversed(dataset_statuses):
        if status.record_status is not None:
            return status.record_status
    return None


def _latest_dataset_frontier_status(
    dataset_statuses: Sequence[MorpionPipelineDatasetStatusArtifact],
) -> MorpionBootstrapFrontierStatus | None:
    """Return the latest non-null frontier status from dataset artifacts."""
    for status in reversed(dataset_statuses):
        if status.frontier_status is not None:
            return status.frontier_status
    return None


def summarize_bootstrap_run(
    run_view: MorpionBootstrapRunView,
) -> MorpionBootstrapRunSummary:
    """Summarize the latest known bootstrap run state for dashboard display."""
    history = run_view.history
    latest_event = _latest_known_event(run_view)

    num_cycles = len(history)
    num_train_cycles = sum(1 for event in history if event.training.triggered)
    latest_record_status = _latest_certified_record_status(run_view)
    latest_frontier_status = _latest_frontier_status(run_view)

    return MorpionBootstrapRunSummary(
        num_cycles=num_cycles,
        num_train_cycles=num_train_cycles,
        num_no_train_cycles=num_cycles - num_train_cycles,
        latest_cycle_index=_latest_cycle_index(run_view),
        latest_generation=_latest_generation(run_view),
        latest_active_evaluator_name=_latest_active_evaluator_name(run_view),
        latest_tree_num_nodes=_latest_tree_num_nodes(run_view),
        latest_record_score=None
        if latest_record_status is None
        else current_record_score(latest_record_status),
        latest_record_total_points=None
        if latest_record_status is None
        else latest_record_status.current_best_total_points,
        latest_frontier_score=None
        if latest_frontier_status is None
        else current_frontier_score(latest_frontier_status),
        latest_frontier_total_points=None
        if latest_frontier_status is None
        else latest_frontier_status.current_best_total_points,
        latest_frontier_source=None
        if latest_frontier_status is None
        else latest_frontier_status.current_best_source,
        latest_timestamp_utc=None
        if latest_event is None
        else latest_event.timestamp_utc,
    )


def tree_num_nodes_series(
    history: Sequence[MorpionBootstrapEvent],
) -> tuple[IntTimeSeriesPoint, ...]:
    """Return tree-size time series points for every bootstrap cycle."""
    return tuple(
        IntTimeSeriesPoint(
            cycle_index=event.cycle_index,
            generation=event.generation,
            timestamp_utc=event.timestamp_utc,
            value=event.tree.num_nodes,
        )
        for event in history
    )


def canonical_record_score_series(
    history: Sequence[MorpionBootstrapEvent],
) -> tuple[OptionalIntTimeSeriesPoint, ...]:
    """Return canonical Morpion record-score points keyed by cycle."""
    return tuple(
        OptionalIntTimeSeriesPoint(
            cycle_index=event.cycle_index,
            generation=event.generation,
            timestamp_utc=event.timestamp_utc,
            value=current_record_score(event.record),
        )
        for event in history
    )


def certified_record_score_series(
    history: Sequence[MorpionBootstrapEvent],
) -> tuple[OptionalIntTimeSeriesPoint, ...]:
    """Return the strict certified-record series keyed by cycle."""
    return canonical_record_score_series(history)


def certified_record_best_so_far_series(
    history: Sequence[MorpionBootstrapEvent],
) -> tuple[OptionalIntTimeSeriesPoint, ...]:
    """Return best-so-far certified record points keyed by event timestamp."""
    best_score: int | None = None
    points: list[OptionalIntTimeSeriesPoint] = []
    for event in history:
        current_score = current_record_score(event.record)
        if current_score is not None and (
            best_score is None or current_score > best_score
        ):
            best_score = current_score
        points.append(
            OptionalIntTimeSeriesPoint(
                cycle_index=event.cycle_index,
                generation=event.generation,
                timestamp_utc=event.timestamp_utc,
                value=best_score,
            )
        )
    return tuple(points)


def _dataset_status_certified_record_best_so_far_series(
    dataset_statuses: Sequence[MorpionPipelineDatasetStatusArtifact],
) -> tuple[OptionalIntTimeSeriesPoint, ...]:
    """Return best-so-far certified record points keyed by dataset artifact."""
    best_score: int | None = None
    points: list[OptionalIntTimeSeriesPoint] = []
    for status in dataset_statuses:
        current_score = (
            None
            if status.record_status is None
            else current_record_score(status.record_status)
        )
        if current_score is not None and (
            best_score is None or current_score > best_score
        ):
            best_score = current_score
        points.append(
            OptionalIntTimeSeriesPoint(
                cycle_index=status.generation,
                generation=status.generation,
                timestamp_utc=status.updated_at_utc,
                value=best_score,
            )
        )
    return tuple(points)


def record_total_points_series(
    history: Sequence[MorpionBootstrapEvent],
) -> tuple[OptionalIntTimeSeriesPoint, ...]:
    """Return total occupied points derived from recorded Morpion status."""
    return tuple(
        OptionalIntTimeSeriesPoint(
            cycle_index=event.cycle_index,
            generation=event.generation,
            timestamp_utc=event.timestamp_utc,
            value=event.record.current_best_total_points,
        )
        for event in history
    )


def _dataset_status_record_total_points_series(
    dataset_statuses: Sequence[MorpionPipelineDatasetStatusArtifact],
) -> tuple[OptionalIntTimeSeriesPoint, ...]:
    """Return total occupied points derived from dataset-status artifacts."""
    return tuple(
        OptionalIntTimeSeriesPoint(
            cycle_index=status.generation,
            generation=status.generation,
            timestamp_utc=status.updated_at_utc,
            value=None
            if status.record_status is None
            else status.record_status.current_best_total_points,
        )
        for status in dataset_statuses
    )


def dataset_num_rows_series(
    history: Sequence[MorpionBootstrapEvent],
) -> tuple[OptionalIntTimeSeriesPoint, ...]:
    """Return dataset-row counts by bootstrap cycle."""
    return tuple(
        OptionalIntTimeSeriesPoint(
            cycle_index=event.cycle_index,
            generation=event.generation,
            timestamp_utc=event.timestamp_utc,
            value=event.dataset.num_rows,
        )
        for event in history
    )


def _dataset_status_dataset_num_rows_series(
    dataset_statuses: Sequence[MorpionPipelineDatasetStatusArtifact],
) -> tuple[OptionalIntTimeSeriesPoint, ...]:
    """Return dataset-row counts derived from dataset-status artifact metadata."""
    points: list[OptionalIntTimeSeriesPoint] = []
    for status in dataset_statuses:
        raw_dataset_rows = status.metadata.get("dataset_rows")
        dataset_rows: int | None
        if isinstance(raw_dataset_rows, bool):
            dataset_rows = None
        elif isinstance(raw_dataset_rows, int):
            dataset_rows = raw_dataset_rows
        elif isinstance(raw_dataset_rows, float) and raw_dataset_rows.is_integer():
            dataset_rows = int(raw_dataset_rows)
        else:
            dataset_rows = None
        points.append(
            OptionalIntTimeSeriesPoint(
                cycle_index=status.generation,
                generation=status.generation,
                timestamp_utc=status.updated_at_utc,
                value=dataset_rows,
            )
        )
    return tuple(points)


def training_triggered_series(
    history: Sequence[MorpionBootstrapEvent],
) -> tuple[TrainingTriggeredTimeSeriesPoint, ...]:
    """Return whether each cycle triggered export/training."""
    return tuple(
        TrainingTriggeredTimeSeriesPoint(
            cycle_index=event.cycle_index,
            generation=event.generation,
            timestamp_utc=event.timestamp_utc,
            triggered=event.training.triggered,
        )
        for event in history
    )


def evaluator_loss_series_by_name(
    history: Sequence[MorpionBootstrapEvent],
) -> Mapping[str, tuple[OptionalFloatTimeSeriesPoint, ...]]:
    """Return sparse evaluator-loss series keyed by evaluator name."""
    series_by_name: dict[str, list[OptionalFloatTimeSeriesPoint]] = {}
    for event in history:
        for evaluator_name, metrics in event.evaluators.items():
            series_by_name.setdefault(evaluator_name, []).append(
                _evaluator_loss_point(event, metrics)
            )
    return {
        evaluator_name: tuple(points)
        for evaluator_name, points in series_by_name.items()
    }


def active_evaluator_series(
    history: Sequence[MorpionBootstrapEvent],
) -> tuple[ActiveEvaluatorTimeSeriesPoint, ...]:
    """Return the active evaluator recorded for each cycle."""
    return tuple(
        ActiveEvaluatorTimeSeriesPoint(
            cycle_index=event.cycle_index,
            generation=event.generation,
            timestamp_utc=event.timestamp_utc,
            active_evaluator_name=_active_evaluator_name_from_event(event),
        )
        for event in history
    )


def summarize_evaluator_selection(
    history: Sequence[MorpionBootstrapEvent],
) -> EvaluatorSelectionSummary:
    """Summarize active-evaluator usage and switching across history."""
    active_names = [
        point.active_evaluator_name
        for point in active_evaluator_series(history)
        if point.active_evaluator_name is not None
    ]
    active_counts: dict[str, int] = {}
    for active_name in active_names:
        active_counts[active_name] = active_counts.get(active_name, 0) + 1

    num_switches = 0
    previous_name: str | None = None
    for active_name in active_names:
        if previous_name is not None and active_name != previous_name:
            num_switches += 1
        previous_name = active_name

    return EvaluatorSelectionSummary(
        latest_active_evaluator_name=None if not active_names else active_names[-1],
        num_switches=num_switches,
        active_counts=active_counts,
    )


def summarize_record_progress(
    score_series: Sequence[OptionalIntTimeSeriesPoint],
    total_points_series: Sequence[OptionalIntTimeSeriesPoint],
) -> MorpionRecordProgressSummary:
    """Summarize canonical Morpion record progression across time series."""
    latest_score = None if not score_series else score_series[-1].value
    best_score = max(
        (point.value for point in score_series if point.value is not None),
        default=None,
    )
    if best_score is None:
        first_cycle_reaching_best = None
    else:
        first_cycle_reaching_best = next(
            point.cycle_index for point in score_series if point.value == best_score
        )

    latest_total_points = (
        None if not total_points_series else total_points_series[-1].value
    )
    best_total_points = max(
        (point.value for point in total_points_series if point.value is not None),
        default=None,
    )

    return MorpionRecordProgressSummary(
        latest_score=latest_score,
        best_score=best_score,
        first_cycle_reaching_best=first_cycle_reaching_best,
        latest_total_points=latest_total_points,
        best_total_points=best_total_points,
    )


def build_morpion_bootstrap_dashboard_data(
    work_dir: str | Path,
) -> MorpionBootstrapDashboardData:
    """Load one bootstrap run and build the dashboard-ready data payload."""
    paths = MorpionBootstrapPaths.from_work_dir(work_dir)
    run_view = load_morpion_bootstrap_run_view(work_dir)
    history = run_view.history
    dataset_statuses = _dataset_status_artifacts(paths)
    record_dataset_statuses = _dataset_statuses_with_record(dataset_statuses)
    resolved_tree_snapshot = _resolve_latest_tree_snapshot_reference(run_view)
    latest_snapshot = _load_resolved_training_tree_snapshot(resolved_tree_snapshot)
    certified_record_score = (
        _dataset_status_certified_record_best_so_far_series(record_dataset_statuses)
        if record_dataset_statuses
        else certified_record_best_so_far_series(history)
    )
    record_total_points = (
        _dataset_status_record_total_points_series(record_dataset_statuses)
        if record_dataset_statuses
        else record_total_points_series(history)
    )
    artifact_dataset_num_rows = _dataset_status_dataset_num_rows_series(
        dataset_statuses
    )
    return MorpionBootstrapDashboardData(
        run_summary=summarize_bootstrap_run(run_view),
        disk_usage_summary=build_disk_usage_summary(run_view.work_dir),
        latest_tree_snapshot_status_message=resolved_tree_snapshot.status_message,
        latest_tree_status=_latest_tree_status(
            run_view, latest_snapshot=latest_snapshot
        ),
        latest_tree_node_classification_summary=summarize_tree_node_classification(
            latest_snapshot
        ),
        latest_certified_record_status=_latest_certified_record_status(run_view),
        latest_frontier_status=_latest_frontier_status(run_view),
        evaluator_selection_summary=summarize_evaluator_selection(history),
        record_progress_summary=summarize_record_progress(
            certified_record_score,
            record_total_points,
        ),
        tree_num_nodes=tree_num_nodes_series(history),
        canonical_record_score=canonical_record_score_series(history),
        certified_record_score=certified_record_score,
        record_total_points=record_total_points,
        dataset_num_rows=artifact_dataset_num_rows
        if any(point.value is not None for point in artifact_dataset_num_rows)
        else dataset_num_rows_series(history),
        evaluator_loss_by_name=_evaluator_loss_series_by_name_from_training_status(
            paths
        ),
        active_evaluator=active_evaluator_series(history),
        latest_tree_depth_distribution=latest_tree_depth_distribution(
            run_view,
            latest_snapshot=latest_snapshot,
        ),
        latest_linoo_selection_table=load_latest_linoo_selection_table_for_dashboard(
            work_dir
        ),
    )


def summarize_tree_node_classification(
    snapshot: object | None,
) -> MorpionTreeNodeClassificationSummary | None:
    """Return exact and terminal node counts for one latest tree snapshot."""
    if snapshot is None:
        return None
    snapshot_nodes = getattr(snapshot, "nodes", None)
    if snapshot_nodes is None:
        return None

    total_nodes = 0
    exact_nodes = 0
    terminal_nodes = 0
    exact_terminal_nodes = 0
    non_exact_non_terminal_nodes = 0
    unknown_classification_nodes = 0
    for node in snapshot_nodes:
        total_nodes += 1
        is_exact = _optional_node_flag(node, "is_exact")
        is_terminal = _optional_node_flag(node, "is_terminal")
        if is_exact is True:
            exact_nodes += 1
        if is_terminal is True:
            terminal_nodes += 1
        if is_exact is True and is_terminal is True:
            exact_terminal_nodes += 1
        elif is_exact is False and is_terminal is False:
            non_exact_non_terminal_nodes += 1
        elif is_exact is None or is_terminal is None:
            unknown_classification_nodes += 1

    return MorpionTreeNodeClassificationSummary(
        total_nodes=total_nodes,
        exact_nodes=exact_nodes,
        terminal_nodes=terminal_nodes,
        exact_terminal_nodes=exact_terminal_nodes,
        non_exact_non_terminal_nodes=non_exact_non_terminal_nodes,
        unknown_classification_nodes=unknown_classification_nodes,
    )


def _optional_node_flag(node: object, attribute_name: str) -> bool | None:
    """Return one node boolean flag when present, else ``None``."""
    value = getattr(node, attribute_name, None)
    return value if isinstance(value, bool) else None


def _load_resolved_training_tree_snapshot(
    resolved_snapshot: _ResolvedTreeSnapshotReference,
) -> TrainingTreeSnapshot | None:
    """Load the latest resolved training tree snapshot once for dashboard use."""
    snapshot_path = resolved_snapshot.snapshot_path
    if snapshot_path is None:
        return None
    if _is_sharded_training_tree_snapshot_path(snapshot_path):
        return _load_sharded_training_tree_snapshot_for_dashboard(snapshot_path)
    try:
        return load_training_tree_snapshot(snapshot_path)
    except OSError:
        LOGGER.exception(
            "[dashboard] latest_tree_snapshot_load_failed path=%s",
            str(snapshot_path),
        )
        return None
    except MalformedNodesFieldError:
        sharded_snapshot = _load_sharded_training_tree_snapshot_for_dashboard(
            snapshot_path
        )
        if sharded_snapshot is not None:
            return sharded_snapshot
        LOGGER.exception(
            "[dashboard] latest_tree_snapshot_load_failed flat_and_sharded path=%s",
            str(snapshot_path),
        )
        return None


def _is_sharded_training_tree_snapshot_path(snapshot_path: Path) -> bool:
    """Return whether one snapshot reference points at a sharded export."""
    return "tree_exports_sharded" in snapshot_path.parts


def _load_sharded_training_tree_snapshot_for_dashboard(
    snapshot_path: Path,
) -> TrainingTreeSnapshot | None:
    """Load one sharded training tree snapshot without crashing dashboard views."""
    try:
        return load_morpion_sharded_training_tree_snapshot(snapshot_path)
    except OSError:
        LOGGER.exception(
            "[dashboard] sharded_tree_snapshot_load_failed path=%s",
            str(snapshot_path),
        )
        return None
    except Exception:  # pylint: disable=broad-exception-caught
        LOGGER.exception(
            "[dashboard] sharded_tree_snapshot_load_failed malformed path=%s",
            str(snapshot_path),
        )
        return None


def _evaluator_loss_series_by_name_from_training_status(
    paths: MorpionBootstrapPaths,
) -> Mapping[str, tuple[OptionalFloatTimeSeriesPoint, ...]]:
    """Return evaluator loss series keyed by evaluator name from training artifacts."""
    series_by_name: dict[str, list[OptionalFloatTimeSeriesPoint]] = {}
    for status_path in sorted(
        paths.pipeline_dir.glob("generation_*/training_status.json")
    ):
        try:
            status = load_pipeline_training_status_file(status_path)
        except Exception:  # pylint: disable=broad-exception-caught
            LOGGER.warning(
                "Skipping unreadable training status artifact: %s",
                status_path,
                exc_info=True,
            )
            continue
        for evaluator_name, result in status.evaluator_results.items():
            loss_value = (
                result.validation_loss
                if result.validation_loss is not None
                else result.final_loss
            )
            series_by_name.setdefault(evaluator_name, []).append(
                OptionalFloatTimeSeriesPoint(
                    cycle_index=status.generation,
                    generation=status.generation,
                    timestamp_utc=status.updated_at_utc,
                    value=loss_value,
                )
            )
    return {
        evaluator_name: tuple(points)
        for evaluator_name, points in series_by_name.items()
    }


@lru_cache(maxsize=1)
def _record_index_cache(
    snapshot_path: Path, modified_ns: int
) -> TemporaryDirectory[str]:
    """Retain at most one disposable index; never retain its reader or pin."""
    _ = snapshot_path, modified_ns
    return TemporaryDirectory(prefix="morpion-record-board-")


def _best_indexed_record_candidate(
    view: ShardedTrainingGenerationView,
) -> MorpionCertifiedRecordCandidate | None:
    """Rank validated compact references cheaply; decode only the winning state.

    Scientific readers enforce the compact reference contract and canonicality
    before exposing nodes. Move count is the saved sequence length, independent
    of tree depth or evaluator scores. Keep the first equal candidate, matching
    the existing selector's export-order tie break.
    """
    best_node_id = None
    best_moves = -1
    variants: dict[int, str] = {}
    for node in view.iter_nodes_in_export_order():
        if not node.is_terminal or not node.is_exact or node.state_ref_payload is None:
            continue
        variant, moves = cast("tuple[int, Sequence[object]]", node.state_ref_payload)
        if variant not in variants:
            variants[variant] = decode_morpion_state_ref_payload((
                variant,
                (),
            )).variant.value
        if variants[variant] == MORPION_BOOTSTRAP_VARIANT and len(moves) > best_moves:
            best_node_id, best_moves = node.node_id, len(moves)
    if best_node_id is None:
        return None
    return select_best_certified_record_candidate_from_training_tree_snapshot(
        IndexedDatasetSource(view, node_ids=(best_node_id,))
    )


def build_current_certified_record_board_view(
    work_dir: str | Path,
    *,
    timings: dict[str, object] | None = None,
) -> MorpionBootstrapCertifiedRecordBoardView | None:
    """Build the current strict certified-record board view for the dashboard."""
    started = perf_counter()
    run_view = load_morpion_bootstrap_run_view(work_dir)
    resolved_snapshot = _resolve_latest_tree_snapshot_reference(run_view)
    snapshot_path = resolved_snapshot.snapshot_path
    if timings is not None:
        timings["source_resolution_seconds"] = perf_counter() - started
    if snapshot_path is None:
        return None

    source_generation = None
    reader_started = perf_counter()
    if _source_kind(snapshot_path) in (CLOSED_KIND, KIND):
        # A local strong reference keeps an evicted cache alive until this reader
        # closes. Every open still authenticates source bytes and index integrity.
        cache = _record_index_cache(snapshot_path, snapshot_path.stat().st_mtime_ns)
        with ShardedTrainingGenerationView(
            snapshot_path,
            cache_dir=cache.name,
            allow_scientific_v2=True,
            allow_closed_snapshot=True,
        ) as view:
            source_generation = view.generation
            if timings is not None:
                timings["reader_open_seconds"] = perf_counter() - reader_started
                timings["reader"] = view.initialization_observation
            selection_started = perf_counter()
            candidate = _best_indexed_record_candidate(view)
            if timings is not None:
                timings["winner_selection_seconds"] = perf_counter() - selection_started
    else:
        snapshot = _load_resolved_training_tree_snapshot(resolved_snapshot)
        if snapshot is None:
            return None
        candidate = select_best_certified_record_candidate_from_training_tree_snapshot(
            snapshot
        )
    if candidate is None:
        return None

    try:
        reconstruction_started = perf_counter()
        state_ref_payload = candidate.state_ref_payload
        atom_state = decode_morpion_state_ref_payload(state_ref_payload)
        display_state_ref_payload = cast(
            "Mapping[str, object] | None", state_ref_payload
        )
        board = _certified_record_board_view_from_atom_state(
            atom_state=atom_state,
            state_ref_payload=display_state_ref_payload,
            is_exact=True,
            is_terminal=True,
            source="certified_terminal_leaf",
        )
        if timings is not None:
            timings["board_preparation_seconds"] = (
                perf_counter() - reconstruction_started
            )
            timings["total_seconds"] = perf_counter() - started
    except (
        InvalidMorpionStateRefPayloadError,
        MorpionNumberedPointReplayError,
        ValueError,
        TypeError,
    ):
        LOGGER.exception(
            "[dashboard] certified_record_board_reconstruction_failed path=%s node_id=%s",
            str(snapshot_path),
            candidate.node_id,
        )
        return None
    else:
        return replace(
            board,
            snapshot_path=str(snapshot_path),
            snapshot_generation=source_generation,
        )


def format_num_bytes(num_bytes: int | None) -> str:
    """Format a byte count into one compact human-readable size string."""
    if num_bytes is None:
        return "unknown"
    if num_bytes < 1024:
        return f"{num_bytes} B"
    units = ("KB", "MB", "GB", "TB", "PB")
    value = float(num_bytes)
    for unit in units:
        value /= 1024.0
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.1f} {unit}"
    return f"{value:.1f} PB"


def build_certified_record_replay_svg(
    board: MorpionBootstrapCertifiedRecordBoardView, move_index: int
) -> str:
    """Render a saved move prefix, without rereading the tree or changing the record.

    The checkpoint's replay order is used, which is not necessarily the original
    search chronology. Intermediate positions are not certified terminal records.
    """
    if not 0 <= move_index <= board.moves_since_start:
        message = "Replay move index is outside the saved record."
        raise ValueError(message)
    if move_index == board.moves_since_start:
        return board.board_svg
    if board.display_payload is None:
        message = "Saved record has no replay display payload."
        raise ValueError(message)
    payload = board.state_ref_payload
    if isinstance(payload, Mapping):
        moves = cast("Sequence[object]", payload["played_moves"])
        prefix: object = {**payload, "played_moves": moves[:move_index]}
    else:
        variant, moves = cast("tuple[object, Sequence[object]]", payload)
        prefix = (variant, moves[:move_index])
    state = decode_morpion_state_ref_payload(prefix)
    # Reuse the authenticated record's numbering. Do not replay every prefix to
    # rebuild labels or enumerate previews for moves outside the saved solution.
    frame = replace(
        board.display_payload,
        moves=move_index,
        point_count=len(state.points),
        points=tuple(sorted(state.points)),
        segments=tuple(sorted(state.used_unit_segments)),
        numbered_added_points=board.display_payload.numbered_added_points[:move_index],
        unique_legal_moves=(),
        all_legal_moves=(),
        is_terminal=False,  # A strict prefix still has the next saved legal move.
    )
    return _record_board_svg(frame, state_tag=move_index)


def _record_board_svg(payload: MorpionDisplayPayload, *, state_tag: object) -> str:
    """Use the shared SVG renderer for both the final board and replay frames."""
    svg_adapter = MorpionSvgAdapter()
    position = svg_adapter.position_from_update(
        state_tag=state_tag, adapter_payload=payload
    )
    return svg_adapter.render_svg(position, 720, margin=8).svg_bytes.decode("utf-8")


def _certified_record_board_view_from_atom_state(
    *,
    atom_state: AtomMorpionState,
    state_ref_payload: Mapping[str, object] | None,
    is_exact: bool,
    is_terminal: bool,
    source: str,
) -> MorpionBootstrapCertifiedRecordBoardView:
    """Render one decoded certified Morpion state through the shared SVG pipeline."""
    dynamics = MorpionDynamics()
    state = dynamics.wrap_atomheart_state(atom_state)
    payload = build_morpion_display_payload(
        state=state,
        dynamics=dynamics,
        state_ref_payload=state_ref_payload,
    )
    return MorpionBootstrapCertifiedRecordBoardView(
        variant=state.variant.value,
        moves_since_start=state.moves,
        total_points=len(state.points),
        is_exact=is_exact,
        is_terminal=is_terminal,
        source=source,
        board_svg=_record_board_svg(payload, state_tag=state.tag),
        board_text=state.pprint(),
        state_ref_payload=state_ref_payload,
        display_payload=payload,
    )


def recursive_path_num_bytes(path: Path) -> int | None:
    """Return the recursive size of one path, treating missing paths as zero."""
    if not path.exists():
        return 0
    try:
        if path.is_file():
            return path.stat().st_size
        if not path.is_dir():
            return 0
        total = 0
        for child in path.rglob("*"):
            if child.is_file():
                total += child.stat().st_size
    except OSError:
        return None
    return total


def filesystem_usage_for_path(path: Path) -> tuple[int, int, int] | None:
    """Return ``(free, used, total)`` for the device containing ``path``."""
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        usage = shutil.disk_usage(target)
    except OSError:
        return None
    return (usage.free, usage.used, usage.total)


def build_disk_usage_summary(work_dir: str | Path) -> DiskUsageSummary:
    """Build one operator-friendly disk-usage summary for the bootstrap dashboard."""
    paths = MorpionBootstrapPaths.from_work_dir(work_dir)
    run_dir_num_bytes = recursive_path_num_bytes(paths.work_dir)
    device_usage = filesystem_usage_for_path(paths.work_dir)
    if device_usage is None:
        device_free_num_bytes = None
        device_used_num_bytes = None
        device_total_num_bytes = None
        run_dir_pct_of_device_total = None
    else:
        device_free_num_bytes, device_used_num_bytes, device_total_num_bytes = (
            device_usage
        )
        run_dir_pct_of_device_total = (
            None
            if run_dir_num_bytes is None or device_total_num_bytes <= 0
            else (run_dir_num_bytes / device_total_num_bytes) * 100.0
        )

    breakdown_candidates = (
        DiskUsageRow("models", recursive_path_num_bytes(paths.model_dir)),
        DiskUsageRow("rows", recursive_path_num_bytes(paths.rows_dir)),
        DiskUsageRow(
            "search_checkpoints",
            recursive_path_num_bytes(paths.runtime_checkpoint_dir),
        ),
        DiskUsageRow("tree_exports", recursive_path_num_bytes(paths.tree_snapshot_dir)),
        DiskUsageRow(
            "history_logs_status",
            _combined_file_group_num_bytes((
                paths.history_jsonl_path,
                paths.latest_status_path,
                paths.run_state_path,
                paths.bootstrap_config_path,
                paths.control_path,
                paths.launcher_pid_path,
                paths.launcher_process_state_path,
                paths.launcher_stdout_log_path,
                paths.launcher_stderr_log_path,
            )),
        ),
    )
    breakdown_rows = tuple(
        sorted(
            breakdown_candidates,
            key=lambda row: (
                row.num_bytes is None,
                0 if row.num_bytes is None else -row.num_bytes,
                row.label,
            ),
        )
    )
    return DiskUsageSummary(
        run_dir_num_bytes=run_dir_num_bytes,
        device_free_num_bytes=device_free_num_bytes,
        device_used_num_bytes=device_used_num_bytes,
        device_total_num_bytes=device_total_num_bytes,
        run_dir_pct_of_device_total=run_dir_pct_of_device_total,
        breakdown_rows=breakdown_rows,
    )


def _combined_file_group_num_bytes(paths: Sequence[Path]) -> int | None:
    """Return the summed size for one group of file paths, missing files as zero."""
    total = 0
    for path in paths:
        num_bytes = recursive_path_num_bytes(path)
        if num_bytes is None:
            return None
        total += num_bytes
    return total


def _latest_known_event(
    run_view: MorpionBootstrapRunView,
) -> MorpionBootstrapEvent | None:
    """Return the latest available event from history or latest-status fallback."""
    if run_view.history:
        return run_view.history[-1]
    return run_view.latest_status.latest_event


def _newer_saved_state(
    run_view: MorpionBootstrapRunView,
) -> MorpionBootstrapRunState | None:
    """Select saved publications newer than the last completed cycle summary."""
    state = run_view.run_state
    event = _latest_known_event(run_view)
    return (
        state
        if state is not None
        and event is not None
        and state.generation > event.generation
        else None
    )


def _latest_cycle_index(run_view: MorpionBootstrapRunView) -> int | None:
    """Return the latest known cycle index for one run view."""
    if (state := _newer_saved_state(run_view)) is not None:
        return state.cycle_index
    latest_event = _latest_known_event(run_view)
    if latest_event is not None:
        return latest_event.cycle_index
    if run_view.latest_status.latest_cycle_index is not None:
        return run_view.latest_status.latest_cycle_index
    if run_view.run_state is not None:
        return run_view.run_state.cycle_index
    return None


def _latest_generation(run_view: MorpionBootstrapRunView) -> int | None:
    """Return the latest known generation for one run view."""
    if (state := _newer_saved_state(run_view)) is not None:
        return state.generation
    latest_event = _latest_known_event(run_view)
    if latest_event is not None:
        return latest_event.generation
    if run_view.latest_status.latest_generation is not None:
        return run_view.latest_status.latest_generation
    if run_view.run_state is not None:
        return run_view.run_state.generation
    return None


def _latest_tree_num_nodes(run_view: MorpionBootstrapRunView) -> int | None:
    """Return the latest known tree size for one run view."""
    if (state := _newer_saved_state(run_view)) is not None:
        return state.tree_size_at_last_save
    latest_event = _latest_known_event(run_view)
    if latest_event is not None:
        return latest_event.tree.num_nodes
    resolved_snapshot = _resolve_latest_tree_snapshot_reference(run_view)
    if resolved_snapshot.snapshot_path is not None:
        snapshot = _load_resolved_training_tree_snapshot(resolved_snapshot)
        if snapshot is not None:
            return len(getattr(snapshot, "nodes", ()))
    if run_view.run_state is not None:
        return run_view.run_state.tree_size_at_last_save
    return None


def _latest_tree_status(
    run_view: MorpionBootstrapRunView,
    *,
    latest_snapshot: object | None = None,
    load_snapshot_if_missing: bool = True,
) -> MorpionBootstrapTreeStatus | None:
    """Return the latest known tree-structure status for one run view."""
    latest_event = _latest_known_event(run_view)
    if latest_event is not None:
        return latest_event.tree
    snapshot = latest_snapshot
    if snapshot is None and load_snapshot_if_missing:
        resolved_snapshot = _resolve_latest_tree_snapshot_reference(run_view)
        snapshot = _load_resolved_training_tree_snapshot(resolved_snapshot)
    if snapshot is not None:
        return _snapshot_tree_status(snapshot)
    if run_view.run_state is not None:
        return MorpionBootstrapTreeStatus(
            num_nodes=run_view.run_state.tree_size_at_last_save
        )
    return None


def _snapshot_tree_status(snapshot: object) -> MorpionBootstrapTreeStatus:
    """Summarize one repeatable node stream without retaining every node."""
    depth_counts: dict[int, int] = {}
    count = 0
    for node in getattr(snapshot, "nodes", ()):
        count += 1
        depth = getattr(node, "depth", None)
        if isinstance(depth, int):
            depth_counts[depth] = depth_counts.get(depth, 0) + 1
    return MorpionBootstrapTreeStatus(
        num_nodes=count,
        min_depth_present=None if not depth_counts else min(depth_counts),
        max_depth_present=None if not depth_counts else max(depth_counts),
        depth_node_counts=depth_counts,
    )


def latest_tree_depth_distribution(
    run_view: MorpionBootstrapRunView,
    *,
    latest_snapshot: object | None = None,
    load_snapshot_if_missing: bool = True,
) -> tuple[TreeDepthDistributionRow, ...]:
    """Return the latest persisted tree depth distribution for the dashboard."""
    latest_tree_status = _latest_tree_status(
        run_view,
        latest_snapshot=latest_snapshot,
        load_snapshot_if_missing=load_snapshot_if_missing,
    )
    if latest_tree_status is not None and latest_tree_status.depth_node_counts:
        return _tree_depth_distribution_rows_from_counts(
            latest_tree_status.depth_node_counts
        )

    snapshot = latest_snapshot
    if snapshot is None and load_snapshot_if_missing:
        resolved_snapshot = _resolve_latest_tree_snapshot_reference(run_view)
        snapshot = _load_resolved_training_tree_snapshot(resolved_snapshot)
    if snapshot is None:
        return ()
    depth_counts: dict[int, int] = {}
    for node in getattr(snapshot, "nodes", ()):
        depth = getattr(node, "depth", None)
        if not isinstance(depth, int):
            continue
        depth_counts[depth] = depth_counts.get(depth, 0) + 1
    return _tree_depth_distribution_rows_from_counts(depth_counts)


def _latest_certified_record_status(
    run_view: MorpionBootstrapRunView,
) -> MorpionBootstrapRecordStatus | None:
    """Return the latest known certified record status for one run view."""
    paths = MorpionBootstrapPaths.from_work_dir(run_view.work_dir)
    dataset_statuses = _dataset_status_artifacts(paths)
    latest_dataset_record = _latest_dataset_record_status(dataset_statuses)
    if latest_dataset_record is not None:
        return latest_dataset_record
    latest_event = _latest_known_event(run_view)
    if latest_event is not None:
        return latest_event.record
    if run_view.run_state is not None:
        return run_view.run_state.latest_record_status
    return None


def _latest_frontier_status(
    run_view: MorpionBootstrapRunView,
) -> MorpionBootstrapFrontierStatus | None:
    """Return the latest known frontier/debug status for one run view."""
    paths = MorpionBootstrapPaths.from_work_dir(run_view.work_dir)
    dataset_statuses = _dataset_status_artifacts(paths)
    latest_dataset_frontier = _latest_dataset_frontier_status(dataset_statuses)
    if latest_dataset_frontier is not None:
        return latest_dataset_frontier
    latest_event = _latest_known_event(run_view)
    if latest_event is not None:
        return latest_event.frontier
    if run_view.run_state is not None:
        return run_view.run_state.latest_frontier_status
    return None


def _resolve_latest_tree_snapshot_reference(
    run_view: MorpionBootstrapRunView,
) -> _ResolvedTreeSnapshotReference:
    """Resolve the latest usable tree snapshot path for one run view."""
    latest_event = _latest_known_event(run_view)
    persisted_path = None
    if latest_event is not None:
        persisted_path = latest_event.artifacts.tree_snapshot_path
    if (state := _newer_saved_state(run_view)) is not None:
        persisted_path = state.latest_tree_snapshot_path
    if persisted_path is None and run_view.run_state is not None:
        persisted_path = run_view.run_state.latest_tree_snapshot_path
    paths = MorpionBootstrapPaths.from_work_dir(run_view.work_dir)
    if persisted_path is not None:
        resolved_path = paths.resolve_work_dir_path(persisted_path)
        if resolved_path is not None and resolved_path.is_file():
            return _ResolvedTreeSnapshotReference(
                snapshot_path=resolved_path,
                snapshot_source="metadata",
            )
        latest_on_disk = _latest_tree_snapshot_generation_json_path(paths)
        if latest_on_disk is not None:
            status_message = (
                "Tree snapshot metadata points to a missing file; using the newest "
                "tree export discovered on disk instead."
            )
            LOGGER.warning(
                "[dashboard] latest_tree_snapshot_missing metadata_path=%s fallback_path=%s",
                persisted_path,
                str(latest_on_disk),
            )
            return _ResolvedTreeSnapshotReference(
                snapshot_path=latest_on_disk,
                snapshot_source="tree_snapshot_dir",
                status_message=status_message,
            )
        return _ResolvedTreeSnapshotReference(
            snapshot_path=None,
            snapshot_source=None,
            status_message=(
                "Tree snapshot metadata points to a missing file, and no fallback "
                "tree export exists on disk."
            ),
        )
    latest_on_disk = _latest_tree_snapshot_generation_json_path(paths)
    if latest_on_disk is None:
        return _ResolvedTreeSnapshotReference(
            snapshot_path=None,
            snapshot_source=None,
        )
    return _ResolvedTreeSnapshotReference(
        snapshot_path=latest_on_disk,
        snapshot_source="tree_snapshot_dir",
        status_message="Using the latest tree export discovered on disk.",
    )


def _latest_generation_json_path(directory: Path) -> Path | None:
    """Return the newest ``generation_*.json`` file from one directory."""
    candidates = sorted(directory.glob("generation_*.json"))
    return None if not candidates else candidates[-1]


def _latest_tree_snapshot_generation_json_path(
    paths: MorpionBootstrapPaths,
) -> Path | None:
    """Return the newest flat or sharded tree generation JSON file."""
    candidates = [
        path
        for path in (
            _latest_generation_json_path(paths.tree_snapshot_dir),
            _latest_generation_json_path(paths.sharded_tree_snapshot_dir),
        )
        if path is not None
    ]
    return (
        None if not candidates else sorted(candidates, key=lambda path: path.name)[-1]
    )


def _tree_depth_distribution_rows_from_counts(
    depth_counts: Mapping[int, int],
) -> tuple[TreeDepthDistributionRow, ...]:
    """Return one cumulative depth-distribution table from node counts."""
    cumulative_nodes = 0
    rows: list[TreeDepthDistributionRow] = []
    for depth in sorted(depth_counts):
        cumulative_nodes += depth_counts[depth]
        rows.append(
            TreeDepthDistributionRow(
                depth=depth,
                num_nodes=depth_counts[depth],
                cumulative_nodes=cumulative_nodes,
            )
        )
    return tuple(rows)


def _latest_active_evaluator_name(run_view: MorpionBootstrapRunView) -> str | None:
    """Return the latest known active evaluator name for one run view."""
    latest_event = _latest_known_event(run_view)
    if latest_event is not None:
        active_name = _active_evaluator_name_from_event(latest_event)
        if active_name is not None:
            return active_name
    if run_view.run_state is not None:
        return run_view.run_state.active_evaluator_name
    return None


def _active_evaluator_name_from_event(
    event: MorpionBootstrapEvent,
) -> str | None:
    """Extract the active evaluator name from event metadata when present."""
    raw_value = event.metadata.get("active_evaluator_name")
    return raw_value if isinstance(raw_value, str) else None


def _evaluator_loss_point(
    event: MorpionBootstrapEvent,
    metrics: MorpionEvaluatorMetrics,
) -> OptionalFloatTimeSeriesPoint:
    """Build one evaluator-loss point from one event and metrics payload."""
    return OptionalFloatTimeSeriesPoint(
        cycle_index=event.cycle_index,
        generation=event.generation,
        timestamp_utc=event.timestamp_utc,
        value=metrics.final_loss,
    )


__all__ = [
    "ActiveEvaluatorTimeSeriesPoint",
    "DiskUsageRow",
    "DiskUsageSummary",
    "EvaluatorSelectionSummary",
    "IntTimeSeriesPoint",
    "MorpionBootstrapDashboardData",
    "MorpionBootstrapRunSummary",
    "MorpionBootstrapRunView",
    "MorpionRecordProgressSummary",
    "MorpionTreeNodeClassificationSummary",
    "OptionalFloatTimeSeriesPoint",
    "OptionalIntTimeSeriesPoint",
    "TrainingTriggeredTimeSeriesPoint",
    "TreeDepthDistributionRow",
    "active_evaluator_series",
    "build_disk_usage_summary",
    "build_morpion_bootstrap_dashboard_data",
    "canonical_record_score_series",
    "certified_record_best_so_far_series",
    "certified_record_score_series",
    "dataset_num_rows_series",
    "evaluator_loss_series_by_name",
    "filesystem_usage_for_path",
    "format_num_bytes",
    "latest_tree_depth_distribution",
    "load_latest_linoo_selection_table_for_dashboard",
    "load_morpion_bootstrap_run_view",
    "record_total_points_series",
    "recursive_path_num_bytes",
    "summarize_bootstrap_run",
    "summarize_evaluator_selection",
    "summarize_record_progress",
    "summarize_tree_node_classification",
    "training_triggered_series",
    "tree_num_nodes_series",
]
