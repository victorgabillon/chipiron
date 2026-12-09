"""Sequential file-driven orchestrator for the Morpion artifact pipeline."""

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from .bootstrap_paths import MorpionBootstrapPaths
from .pipeline.cursors import MorpionTrainingLowerBound, training_lower_bound_details
from .pipeline.stages import (
    require_artifact_pipeline_mode,
    run_pipeline_dataset_stage,
    run_pipeline_growth_stage,
    run_pipeline_training_stage,
)
from .pipeline.training_recovery import (
    DEFAULT_STALE_GRACE_SECONDS,
    StaleTrainingState,
    inspect_training_state_for_recovery,
    recover_stale_training_state,
)
from .pipeline.training_selection import (
    manifest_has_auto_recovery,
    started_cursor_generation_is_safely_reclaimable,
    training_completed_cursor_generation,
)
from .pipeline_artifacts import (
    MissingMorpionPipelineArtifactError,
    MorpionPipelineGenerationManifest,
    MorpionPipelineStageClaim,
    MorpionPipelineStageName,
    load_pipeline_manifest,
    load_pipeline_stage_claim,
)
from .pipeline_claims import (
    load_active_pipeline_stage_claim,
    pipeline_stage_claim_is_expired,
)
from .run_state import MorpionBootstrapRunState
from .runtime_performance import observe_wait
from .training_logging import log_training_cycle_idle

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from .bootstrap_args import MorpionBootstrapArgs
    from .search_runner_protocol import MorpionSearchRunner

LOGGER = logging.getLogger(__name__)

_GENERATION_DIR_RE = re.compile(r"^generation_(\d{6})$")


def _negative_max_growth_cycles_error() -> ValueError:
    """Build the stable invalid growth-cycle count error."""
    return ValueError("max_growth_cycles must be >= 0")


@dataclass(frozen=True, slots=True)
class MorpionPipelineOrchestratorResult:
    """Summary of one sequential artifact-pipeline orchestration pass."""

    growth_run_state: MorpionBootstrapRunState | None
    dataset_generations: tuple[int, ...]
    training_generations: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MorpionPipelineWorkerResult:
    """Summary of one autonomous one-shot artifact-pipeline worker pass."""

    stage: MorpionPipelineStageName
    generation: int | None
    ran_stage: bool
    reason: str | None


@dataclass(frozen=True, slots=True)
class _LatestDatasetSummary:
    generation: int | None
    manifest_path: str | None
    created_at_utc: str | None
    rows: int | str | None
    rows_path: str | None


@dataclass(frozen=True, slots=True)
class _DatasetSelectionDiagnostics:
    latest_tree_generation: int | None
    pending_generations: tuple[int, ...]
    claimable_generations: tuple[int, ...]
    selected_generation: int | None
    selected_manifest: MorpionPipelineGenerationManifest | None


def list_pipeline_manifest_generations(paths: MorpionBootstrapPaths) -> tuple[int, ...]:
    """Return sorted generations that have a valid generation dir and manifest."""
    if not paths.pipeline_dir.is_dir():
        return ()

    generations: list[int] = []
    for child in paths.pipeline_dir.iterdir():
        if not child.is_dir():
            continue
        match = _GENERATION_DIR_RE.fullmatch(child.name)
        if match is None:
            continue
        manifest_path = child / "manifest.json"
        if manifest_path.is_file():
            generations.append(int(match.group(1)))
    return tuple(sorted(generations))


def _list_pipeline_generation_directories(
    paths: MorpionBootstrapPaths,
) -> tuple[int, ...]:
    """Return sorted generation directories whether or not a manifest exists."""
    if not paths.pipeline_dir.is_dir():
        return ()
    generations: list[int] = []
    for child in paths.pipeline_dir.iterdir():
        if not child.is_dir():
            continue
        match = _GENERATION_DIR_RE.fullmatch(child.name)
        if match is None:
            continue
        generations.append(int(match.group(1)))
    return tuple(sorted(generations))


def _timestamp_now_utc() -> str:
    """Return the current UTC timestamp as ISO-8601 with timezone."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _render_generation_list(generations: tuple[int, ...]) -> str:
    """Render a stable generation list for worker logs."""
    if not generations:
        return "none"
    return ",".join(str(generation) for generation in generations)


def _bool_env(name: str, *, default: bool) -> bool:
    """Return one boolean environment flag."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _int_env(name: str, *, default: int) -> int:
    """Return one integer environment knob with a safe fallback."""
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        LOGGER.warning(
            "[pipeline] invalid_env_int name=%s value=%s default=%s",
            name,
            value,
            default,
        )
        return default


def _training_recovery_now(now_unix_s: float | None) -> datetime:
    """Return the UTC timestamp used for stale-claim recovery."""
    if now_unix_s is None:
        return datetime.now(UTC)
    return datetime.fromtimestamp(now_unix_s, tz=UTC)


def _tolerant_status_updated_at(path: Path) -> str | None:
    """Load one stage-status updated timestamp without failing on old payloads."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # pylint: disable=broad-exception-caught
        return None
    if not isinstance(payload, dict):
        return None
    payload_mapping = cast("dict[str, object]", payload)
    updated_at_utc = payload_mapping.get("updated_at_utc")
    return updated_at_utc if isinstance(updated_at_utc, str) else None


def _render_optional_log_value(value: object | None) -> str:
    """Render one optional log field as a stable string."""
    if value is None:
        return "none"
    return str(value)


def _training_lower_bound(paths: MorpionBootstrapPaths) -> MorpionTrainingLowerBound:
    """Return the monotonic lower bound for pipeline training selection."""
    return training_lower_bound_details(paths)


def _training_selection_lower_bound_generation(
    paths: MorpionBootstrapPaths,
    manifests: Mapping[int, MorpionPipelineGenerationManifest],
    lower_bound: MorpionTrainingLowerBound,
    *,
    now_unix_s: float | None,
) -> int:
    """Return the effective lower bound for selecting a claimable generation."""
    from .continuous_publication import enabled as continuous_enabled
    from .run_state import load_bootstrap_run_state

    if paths.run_state_path.exists() and continuous_enabled(
        load_bootstrap_run_state(paths.run_state_path)
    ):
        return lower_bound.cursor_completed_generation or 0
    if started_cursor_generation_is_safely_reclaimable(
        paths,
        manifests,
        lower_bound,
        now_unix_s=now_unix_s,
        stale_grace_seconds=_int_env(
            "MORPION_TRAINING_CLAIM_STALE_GRACE_SECONDS",
            default=DEFAULT_STALE_GRACE_SECONDS,
        ),
    ):
        generation = lower_bound.cursor_started_generation
        assert generation is not None
        manifest = manifests[generation]
        LOGGER.info(
            "[pipeline] training_started_cursor_generation_reclaimable generation=%s cursor_started=%s cursor_completed=%s manifest_training_status=%s dataset_status=%s auto_recovery=%s",
            generation,
            lower_bound.cursor_started_generation,
            _render_optional_log_value(lower_bound.cursor_completed_generation),
            manifest.training_status,
            manifest.dataset_status,
            str(manifest_has_auto_recovery(manifest)).lower(),
        )
        return training_completed_cursor_generation(lower_bound)
    return lower_bound.generation


def _log_stale_training_skip(
    *,
    generation: int,
    manifest: MorpionPipelineGenerationManifest,
    lower_bound: MorpionTrainingLowerBound,
) -> None:
    """Log that one training candidate is stale under monotonic selection."""
    LOGGER.info(
        "[pipeline] training_skip generation=%s reason=stale_generation lower_bound_generation=%s manifest_training_status=%s dataset_status=%s active_generation=%s active_model_source_generation=%s local_training_lower_bound=%s source=%s cursor_started=%s cursor_completed=%s",
        generation,
        lower_bound.generation,
        manifest.training_status,
        manifest.dataset_status,
        _render_optional_log_value(lower_bound.active_model_generation),
        _render_optional_log_value(lower_bound.active_model_source_generation),
        lower_bound.generation,
        lower_bound.active_model_source,
        _render_optional_log_value(lower_bound.cursor_started_generation),
        _render_optional_log_value(lower_bound.cursor_completed_generation),
    )


def _tolerant_dataset_rows(manifest: MorpionPipelineGenerationManifest) -> int | str:
    """Return one tolerant dataset row-count hint for logs."""
    rows = manifest.metadata.get("dataset_rows")
    if isinstance(rows, int):
        return rows
    rows = manifest.metadata.get("num_rows")
    if isinstance(rows, int):
        return rows
    return "unknown"


def _latest_dataset_summary(
    paths: MorpionBootstrapPaths,
    manifests: Mapping[int, MorpionPipelineGenerationManifest],
) -> _LatestDatasetSummary:
    """Return a tolerant summary of the latest completed dataset artifact."""
    completed_generations = tuple(
        generation
        for generation, manifest in sorted(manifests.items())
        if manifest.dataset_status == "done"
    )
    if not completed_generations:
        return _LatestDatasetSummary(
            generation=None,
            manifest_path=None,
            created_at_utc=None,
            rows=None,
            rows_path=None,
        )

    generation = completed_generations[-1]
    manifest = manifests[generation]
    manifest_path = paths.pipeline_manifest_path_for_generation(generation)
    rows_path = (
        None
        if manifest.rows_path is None
        else paths.resolve_work_dir_path(manifest.rows_path)
    )
    status_updated_at = _tolerant_status_updated_at(
        paths.pipeline_dataset_status_path_for_generation(generation)
    )
    created_at_utc = status_updated_at
    if created_at_utc is None:
        metadata_created_at = manifest.metadata.get("dataset_completed_at_utc")
        created_at_utc = (
            metadata_created_at
            if isinstance(metadata_created_at, str)
            else manifest.created_at_utc
        )

    return _LatestDatasetSummary(
        generation=generation,
        manifest_path=str(manifest_path),
        created_at_utc=created_at_utc,
        rows=_tolerant_dataset_rows(manifest),
        rows_path=None if rows_path is None else str(rows_path),
    )


def _load_dataset_claim_for_diagnostics(
    claim_path: Path,
) -> MorpionPipelineStageClaim | None:
    """Load one dataset claim for diagnostics without raising on absence."""
    try:
        return load_pipeline_stage_claim(claim_path)
    except MissingMorpionPipelineArtifactError:
        return None


def _build_dataset_selection_diagnostics(
    paths: MorpionBootstrapPaths,
    manifests: Mapping[int, MorpionPipelineGenerationManifest],
    *,
    now_unix_s: float | None = None,
) -> _DatasetSelectionDiagnostics:
    """Scan dataset candidates and emit stable skip diagnostics."""
    generation_directories = set(_list_pipeline_generation_directories(paths))
    manifest_generations = set(manifests)
    for generation in sorted(generation_directories - manifest_generations):
        LOGGER.info(
            "[pipeline] dataset_skip generation=%s reason=missing_generation_manifest manifest=%s",
            generation,
            paths.pipeline_manifest_path_for_generation(generation),
        )

    latest_tree_generation = max(
        (
            generation
            for generation, manifest in manifests.items()
            if manifest.tree_snapshot_path is not None
        ),
        default=None,
    )
    pending_generations: list[int] = []
    claimable_generations: list[int] = []

    for generation in sorted(manifests):
        manifest = manifests[generation]
        manifest_path = paths.pipeline_manifest_path_for_generation(generation)
        if manifest.dataset_status == "done":
            LOGGER.info(
                "[pipeline] dataset_skip generation=%s reason=dataset_already_exists manifest=%s rows_path=%s",
                generation,
                manifest_path,
                _render_optional_log_value(manifest.rows_path),
            )
            continue
        if manifest.tree_snapshot_path is None:
            LOGGER.info(
                "[pipeline] dataset_skip generation=%s reason=no_tree_snapshots_available manifest=%s",
                generation,
                manifest_path,
            )
            continue
        if manifest.dataset_status not in {"not_started", "failed"}:
            LOGGER.info(
                "[pipeline] dataset_skip generation=%s reason=dataset_status_%s manifest=%s",
                generation,
                manifest.dataset_status,
                manifest_path,
            )
            continue

        pending_generations.append(generation)
        claim_path = paths.pipeline_dataset_claim_path_for_generation(generation)
        claim = _load_dataset_claim_for_diagnostics(claim_path)
        if claim is None:
            claimable_generations.append(generation)
            continue

        if pipeline_stage_claim_is_expired(claim, now_unix_s=now_unix_s):
            LOGGER.info(
                "[pipeline] dataset_skip generation=%s reason=claim_expired_taking_over claim_path=%s owner=%s expires_at=%s",
                generation,
                claim_path,
                _render_optional_log_value(claim.owner),
                claim.expires_at_utc,
            )
            claimable_generations.append(generation)
            continue

        LOGGER.info(
            "[pipeline] dataset_skip generation=%s reason=active_claim_exists claim_path=%s owner=%s expires_at=%s",
            generation,
            claim_path,
            _render_optional_log_value(claim.owner),
            claim.expires_at_utc,
        )

    selected_generation = claimable_generations[-1] if claimable_generations else None
    selected_manifest = (
        manifests[selected_generation] if selected_generation is not None else None
    )

    return _DatasetSelectionDiagnostics(
        latest_tree_generation=latest_tree_generation,
        pending_generations=tuple(pending_generations),
        claimable_generations=tuple(claimable_generations),
        selected_generation=selected_generation,
        selected_manifest=selected_manifest,
    )


def load_available_pipeline_manifests(
    paths: MorpionBootstrapPaths,
) -> dict[int, MorpionPipelineGenerationManifest]:
    """Load advisory eligibility metadata; selected operations verify their own closure.

    This is not an archive audit. Malformed manifests still fail decoding; capsule
    integrity is checked under a lifetime pin after the existing selection rules.
    """
    from .dataset_publication import enabled, project_dataset
    from .generation_publication_io import publication_records
    from .run_state import load_bootstrap_run_state

    state = (
        load_bootstrap_run_state(paths.run_state_path)
        if paths.run_state_path.exists()
        else None
    )
    manifests = {
        generation: load_pipeline_manifest(
            paths.pipeline_manifest_path_for_generation(generation)
        )
        for generation in list_pipeline_manifest_generations(paths)
    }
    if state is not None and enabled(state):
        from .training_publication import enabled as training_enabled
        from .training_publication import project_training

        training = training_enabled(state)
        for record in publication_records(state.metadata):
            generation = record["generation"]
            if "retired_payload_v1" in record:
                manifests.pop(generation, None)
                continue
            if generation not in manifests and "accepted_dataset" not in record:
                # Growth commits run_state before publishing its advisory manifest.
                # An overlapping poll must defer undiscoverable pending work; the
                # writer (or its recovery) publishes the projection. Accepted work
                # still projects from its immutable evidence below, and selected
                # consumers retain their ordinary pin/closure validation.
                continue
            manifest = project_dataset(
                paths, state, generation, manifests.get(generation), record=record
            )
            manifests[generation] = (
                project_training(paths, state, manifest, record=record)
                if training
                else manifest
            )
    return manifests


def _recover_stale_training_states(
    paths: MorpionBootstrapPaths,
    manifests: Mapping[int, MorpionPipelineGenerationManifest],
    *,
    now_unix_s: float | None,
) -> tuple[StaleTrainingState, ...]:
    """Recover safely stale training state before selection."""
    from .run_state import load_bootstrap_run_state
    from .training_publication import enabled as training_enabled

    if paths.run_state_path.exists() and training_enabled(
        load_bootstrap_run_state(paths.run_state_path)
    ):
        return ()  # Claims can expire; legacy recovery must not unlink a replacement.
    auto_recover = _bool_env("MORPION_TRAINING_AUTO_RECOVER_STALE_CLAIMS", default=True)
    stale_grace_seconds = _int_env(
        "MORPION_TRAINING_CLAIM_STALE_GRACE_SECONDS",
        default=DEFAULT_STALE_GRACE_SECONDS,
    )
    now_utc = _training_recovery_now(now_unix_s)
    stale_states: list[StaleTrainingState] = []
    for generation, manifest in sorted(manifests.items()):
        if manifest.dataset_status != "done" or manifest.training_status == "done":
            continue
        state = inspect_training_state_for_recovery(
            paths.pipeline_generation_dir_for_generation(generation),
            now_utc=now_utc,
            stale_grace_seconds=stale_grace_seconds,
        )
        if not state.is_stale:
            continue
        stale_states.append(state)
        LOGGER.warning(
            "[pipeline] training_stale_state_detected generation=%s reason=%s claim_expired=%s status_file_status=%s manifest_training_status=%s",
            generation,
            state.reason,
            str(state.claim_expired).lower(),
            _render_optional_log_value(state.status_file_status),
            _render_optional_log_value(state.manifest_training_status),
        )
        if not auto_recover:
            LOGGER.warning(
                "[pipeline] training_stale_state_recovery_disabled generation=%s reason=%s",
                generation,
                state.reason,
            )
            continue
        recovered = recover_stale_training_state(
            paths.pipeline_generation_dir_for_generation(generation),
            state,
        )
        if recovered:
            LOGGER.warning(
                "[pipeline] training_stale_state_recovered generation=%s backup_dir=%s",
                generation,
                _latest_stale_training_backup_dir(
                    paths.pipeline_generation_dir_for_generation(generation)
                ),
            )
    return tuple(stale_states)


def _latest_stale_training_backup_dir(generation_dir: Path) -> str:
    """Return the latest stale-training backup directory name for logs."""
    backups = sorted(generation_dir.glob("stale_training_backup_*"))
    return backups[-1].name if backups else "unknown"


def dataset_stage_is_pending(manifest: MorpionPipelineGenerationManifest) -> bool:
    """Return whether one manifest is ready for dataset extraction."""
    return manifest.tree_snapshot_path is not None and manifest.dataset_status in {
        "not_started",
        "failed",
    }


def training_stage_is_pending(manifest: MorpionPipelineGenerationManifest) -> bool:
    """Return whether one manifest is ready for model training."""
    return (
        manifest.rows_path is not None
        and manifest.dataset_status == "done"
        and manifest.training_status in {"not_started", "failed"}
    )


def select_next_dataset_generation(
    manifests: Mapping[int, MorpionPipelineGenerationManifest],
) -> int | None:
    """Return the latest generation whose dataset stage is pending."""
    for generation in sorted(manifests, reverse=True):
        if dataset_stage_is_pending(manifests[generation]):
            return generation
    return None


def select_next_training_generation(
    manifests: Mapping[int, MorpionPipelineGenerationManifest],
    *,
    lower_bound_generation: int = -1,
) -> int | None:
    """Return the latest generation whose training stage is pending."""
    for generation in sorted(manifests, reverse=True):
        if generation <= lower_bound_generation:
            continue
        if training_stage_is_pending(manifests[generation]):
            return generation
    return None


def select_next_claimable_dataset_generation(
    paths: MorpionBootstrapPaths,
    manifests: Mapping[int, MorpionPipelineGenerationManifest],
    *,
    now_unix_s: float | None = None,
) -> int | None:
    """Return the latest pending dataset generation without an active claim."""
    for generation in sorted(manifests, reverse=True):
        if not dataset_stage_is_pending(manifests[generation]):
            continue
        claim = load_active_pipeline_stage_claim(
            paths.pipeline_dataset_claim_path_for_generation(generation),
            now_unix_s=now_unix_s,
        )
        if claim is None:
            return generation
    return None


def select_next_claimable_training_generation(
    paths: MorpionBootstrapPaths,
    manifests: Mapping[int, MorpionPipelineGenerationManifest],
    *,
    lower_bound_generation: int = -1,
    now_unix_s: float | None = None,
) -> int | None:
    """Return the latest pending training generation without an active claim."""
    for generation in sorted(manifests, reverse=True):
        if generation <= lower_bound_generation:
            continue
        if not training_stage_is_pending(manifests[generation]):
            continue
        claim = load_active_pipeline_stage_claim(
            paths.pipeline_training_claim_path_for_generation(generation),
            now_unix_s=now_unix_s,
        )
        if claim is None:
            return generation
    return None


def run_next_pipeline_dataset_stage_once(
    args: MorpionBootstrapArgs,
    *,
    claim_ttl_seconds: float = 3600.0,
    claim_owner: str | None = None,
    use_streaming_sharded_reader: bool = False,
    reader_cache_dir: str | Path | None = None,
    allow_scientific_v2: bool = False,
    now_unix_s: float | None = None,
) -> MorpionPipelineWorkerResult:
    """Run the latest claimable pending dataset generation once, if any."""
    from .execution_profile import require_args_profile

    require_args_profile(args, stage="dataset_worker")
    invocation_started_at = time.perf_counter()
    require_artifact_pipeline_mode(args)
    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    paths.ensure_directories()
    LOGGER.info(
        "[pipeline] dataset_worker_start work_dir=%s now=%s",
        paths.work_dir,
        _timestamp_now_utc(),
    )
    from .prepared_dataset import reconcile

    if paths.run_state_path.exists():
        from .continuous_publication import reconcile_freshness
        from .generation_publication_io import GrowthOwnershipBlockingIOError

        try:
            reconcile_freshness(paths)
        except GrowthOwnershipBlockingIOError:
            # Admission never acquired the lease. Re-enter through the ordinary
            # persistent poll; do not bypass reconciliation or select stale work.
            observe_wait(paths.work_dir, "dataset", "ownership_contended", None)
            LOGGER.info("[pipeline] dataset_worker_idle reason=ownership_contended")
            return MorpionPipelineWorkerResult(
                stage="dataset",
                generation=None,
                ran_stage=False,
                reason="ownership_contended",
            )
        reconcile(paths, args)
    manifests = load_available_pipeline_manifests(paths)
    latest_dataset = _latest_dataset_summary(paths, manifests)
    if args.continual_learning is not None:
        manifests = {
            g: m
            for g, m in manifests.items()
            if g > 1 and g % args.continual_learning.dataset_every_generations == 0
        }
    from .learning_schedule import selected_source, window
    from .run_state import load_bootstrap_run_state

    if paths.run_state_path.exists():
        scheduling_state = load_bootstrap_run_state(paths.run_state_path)
        from .continuous_publication import dispatch_generation
        from .continuous_publication import enabled as continuous_enabled

        if continuous_enabled(scheduling_state):
            from .continuous_lifecycle import prepare_dispatch

            if not prepare_dispatch(paths, training=False):
                observe_wait(paths.work_dir, "dataset", "ownership_contended", None)
                return MorpionPipelineWorkerResult(
                    stage="dataset",
                    generation=None,
                    ran_stage=False,
                    reason="ownership_contended",
                )
            source = dispatch_generation(paths, scheduling_state, training=False)
            manifests = {
                g: m
                for g, m in load_available_pipeline_manifests(paths).items()
                if g == source
            }
        elif window(scheduling_state) is not None:
            source = selected_source(scheduling_state)
            manifests = {
                g: m
                for g, m in load_available_pipeline_manifests(paths).items()
                if g == source
            }
    LOGGER.info(
        "[pipeline] dataset_status latest_dataset_generation=%s latest_dataset_manifest=%s latest_dataset_created_at=%s latest_dataset_rows=%s",
        _render_optional_log_value(latest_dataset.generation),
        _render_optional_log_value(latest_dataset.manifest_path),
        _render_optional_log_value(latest_dataset.created_at_utc),
        _render_optional_log_value(latest_dataset.rows),
    )
    diagnostics = _build_dataset_selection_diagnostics(
        paths,
        manifests,
        now_unix_s=now_unix_s,
    )
    LOGGER.info(
        "[pipeline] dataset_selection_start latest_tree_generation=%s pending_generations=%s claimable_generations=%s",
        _render_optional_log_value(diagnostics.latest_tree_generation),
        _render_generation_list(diagnostics.pending_generations),
        _render_generation_list(diagnostics.claimable_generations),
    )
    generation = diagnostics.selected_generation
    observe_wait(
        paths.work_dir,
        "dataset",
        ("claim_contention" if diagnostics.pending_generations else "no_input")
        if generation is None
        else None,
        generation if generation is not None else diagnostics.latest_tree_generation,
    )
    if generation is None:
        LOGGER.info(
            "[pipeline] dataset_worker_idle reason=no_claimable_generation latest_tree_generation=%s latest_dataset_generation=%s",
            _render_optional_log_value(diagnostics.latest_tree_generation),
            _render_optional_log_value(latest_dataset.generation),
        )
        LOGGER.info(
            "[pipeline] dataset_worker_done action=idle generation=none elapsed=%.3fs",
            time.perf_counter() - invocation_started_at,
        )
        return MorpionPipelineWorkerResult(
            stage="dataset",
            generation=None,
            ran_stage=False,
            reason="no_pending_work",
        )

    assert diagnostics.selected_manifest is not None
    LOGGER.info(
        "[pipeline] dataset_selection_done selected_generation=%s reason=latest_claimable tree_export=%s manifest=%s",
        generation,
        _render_optional_log_value(diagnostics.selected_manifest.tree_snapshot_path),
        paths.pipeline_manifest_path_for_generation(generation),
    )

    from .continuous_resources import AdmissionDeferredError
    from .dataset_publication import DatasetAdmissionContendedError

    try:
        if use_streaming_sharded_reader:
            run_pipeline_dataset_stage(
                args,
                generation=generation,
                claim_ttl_seconds=claim_ttl_seconds,
                claim_owner=claim_owner,
                use_streaming_sharded_reader=True,
                reader_cache_dir=reader_cache_dir,
                **({"allow_scientific_v2": True} if allow_scientific_v2 else {}),
            )
        else:
            run_pipeline_dataset_stage(
                args,
                generation=generation,
                claim_ttl_seconds=claim_ttl_seconds,
                claim_owner=claim_owner,
            )
    except DatasetAdmissionContendedError:
        # Selection raced a publisher. The source pin has unwound; the next
        # persistent poll must reconcile and select again from current state.
        observe_wait(paths.work_dir, "dataset", "ownership_contended", generation)
        LOGGER.info("[pipeline] dataset_worker_idle reason=ownership_contended")
        return MorpionPipelineWorkerResult(
            stage="dataset",
            generation=None,
            ran_stage=False,
            reason="ownership_contended",
        )
    except AdmissionDeferredError as exc:
        LOGGER.info("[pipeline] Dataset admission deferred: %s", exc)
        return MorpionPipelineWorkerResult(
            stage="dataset",
            generation=generation,
            ran_stage=False,
            reason="resource_backpressure",
        )
    except Exception:  # pylint: disable=broad-exception-caught
        LOGGER.exception(
            "[pipeline] dataset_worker_done action=error generation=%s elapsed=%.3fs",
            generation,
            time.perf_counter() - invocation_started_at,
        )
        raise

    LOGGER.info(
        "[pipeline] dataset_worker_done action=exported generation=%s elapsed=%.3fs",
        generation,
        time.perf_counter() - invocation_started_at,
    )
    return MorpionPipelineWorkerResult(
        stage="dataset",
        generation=generation,
        ran_stage=True,
        reason=None,
    )


def run_next_pipeline_training_stage_once(
    args: MorpionBootstrapArgs,
    *,
    claim_ttl_seconds: float = 3600.0,
    claim_owner: str | None = None,
    now_unix_s: float | None = None,
) -> MorpionPipelineWorkerResult:
    """Run the latest claimable pending training generation once, if any."""
    from .execution_profile import require_args_profile

    require_args_profile(args, stage="training_worker")
    require_artifact_pipeline_mode(args)
    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    paths.ensure_directories()
    from .continuous_publication import enabled as continuous_enabled
    from .run_state import load_bootstrap_run_state

    if paths.run_state_path.exists() and continuous_enabled(
        load_bootstrap_run_state(paths.run_state_path)
    ):
        from .promotion import PromotionAdmissionContendedError, service

        try:
            compared = service(
                paths, args, ttl_seconds=claim_ttl_seconds, owner=claim_owner
            )
        except PromotionAdmissionContendedError:
            # Return to the existing persistent poll; reload authority next time.
            observe_wait(paths.work_dir, "training", "ownership_contended", None)
            LOGGER.info("[pipeline] training_worker_idle reason=ownership_contended")
            return MorpionPipelineWorkerResult(
                stage="training",
                generation=None,
                ran_stage=False,
                reason="ownership_contended",
            )
        if compared is not None:
            return MorpionPipelineWorkerResult(
                stage="training", generation=compared, ran_stage=True, reason=None
            )
    manifests = load_available_pipeline_manifests(paths)
    stale_states = _recover_stale_training_states(
        paths,
        manifests,
        now_unix_s=now_unix_s,
    )
    if stale_states and _bool_env(
        "MORPION_TRAINING_AUTO_RECOVER_STALE_CLAIMS",
        default=True,
    ):
        manifests = load_available_pipeline_manifests(paths)
    if args.continual_learning is not None:
        manifests = {
            g: m
            for g, m in manifests.items()
            if g > 1 and g % args.continual_learning.training_every_generations == 0
        }
    from .learning_schedule import selected_source, window

    if paths.run_state_path.exists():
        scheduling_state = load_bootstrap_run_state(paths.run_state_path)
        from .continuous_publication import dispatch_generation

        if continuous_enabled(scheduling_state):
            from .continuous_lifecycle import prepare_dispatch

            if not prepare_dispatch(paths, training=True):
                observe_wait(paths.work_dir, "training", "ownership_contended", None)
                return MorpionPipelineWorkerResult(
                    stage="training",
                    generation=None,
                    ran_stage=False,
                    reason="ownership_contended",
                )
            source = dispatch_generation(paths, scheduling_state, training=True)
            manifests = {
                g: m
                for g, m in load_available_pipeline_manifests(paths).items()
                if g == source
            }
        elif window(scheduling_state) is not None:
            source = selected_source(scheduling_state)
            manifests = {
                g: m
                for g, m in load_available_pipeline_manifests(paths).items()
                if g == source
            }
    lower_bound = _training_lower_bound(paths)
    selection_lower_bound_generation = _training_selection_lower_bound_generation(
        paths,
        manifests,
        lower_bound,
        now_unix_s=now_unix_s,
    )
    for generation in sorted(manifests):
        if generation <= selection_lower_bound_generation and training_stage_is_pending(
            manifests[generation]
        ):
            _log_stale_training_skip(
                generation=generation,
                manifest=manifests[generation],
                lower_bound=lower_bound,
            )
    pending_generations = tuple(
        generation
        for generation in sorted(manifests)
        if generation > selection_lower_bound_generation
        and training_stage_is_pending(manifests[generation])
    )
    claimable_generations = tuple(
        generation
        for generation in sorted(manifests)
        if generation > selection_lower_bound_generation
        and training_stage_is_pending(manifests[generation])
        and load_active_pipeline_stage_claim(
            paths.pipeline_training_claim_path_for_generation(generation),
            now_unix_s=now_unix_s,
        )
        is None
    )
    LOGGER.info(
        "[pipeline] training_selection_start pending_generations=%s claimable_generations=%s",
        _render_generation_list(pending_generations),
        _render_generation_list(claimable_generations),
    )
    selected_generation = select_next_claimable_training_generation(
        paths,
        manifests,
        lower_bound_generation=selection_lower_bound_generation,
        now_unix_s=now_unix_s,
    )
    observe_wait(
        paths.work_dir,
        "training",
        ("claim_contention" if pending_generations else "no_input")
        if selected_generation is None
        else None,
        selected_generation,
    )
    if selected_generation is None:
        log_training_cycle_idle(
            reason="no_claimable_generation",
            pending_generations=pending_generations,
            claimable_generations=claimable_generations,
            local_lower_bound=lower_bound.generation,
            active_model_source_generation=lower_bound.active_model_source_generation,
        )
        LOGGER.info("[pipeline] training_worker_idle reason=no_claimable_generation")
        return MorpionPipelineWorkerResult(
            stage="training",
            generation=None,
            ran_stage=False,
            reason="no_pending_work",
        )
    generation = selected_generation

    LOGGER.info(
        "[pipeline] training_selection_done selected_generation=%s reason=latest_claimable manifest=%s",
        generation,
        paths.pipeline_manifest_path_for_generation(generation),
    )

    from .training_publication import TrainingAdmissionContendedError

    try:
        run_pipeline_training_stage(
            args,
            generation=generation,
            claim_ttl_seconds=claim_ttl_seconds,
            claim_owner=claim_owner,
        )
    except TrainingAdmissionContendedError:
        # Selection raced a publisher. The source pin has unwound; the next
        # persistent poll must select again from the current durable Ready.
        observe_wait(paths.work_dir, "training", "ownership_contended", generation)
        LOGGER.info("[pipeline] training_worker_idle reason=ownership_contended")
        return MorpionPipelineWorkerResult(
            stage="training",
            generation=None,
            ran_stage=False,
            reason="ownership_contended",
        )
    return MorpionPipelineWorkerResult(
        stage="training",
        generation=generation,
        ran_stage=True,
        reason=None,
    )


def run_morpion_artifact_pipeline_once(
    args: MorpionBootstrapArgs,
    runner: MorpionSearchRunner,
    *,
    max_growth_cycles: int = 1,
) -> MorpionPipelineOrchestratorResult:
    """Run growth, dataset, and training stages sequentially via artifacts."""
    from .execution_profile import require_args_profile

    require_args_profile(args, stage="orchestrator")
    require_artifact_pipeline_mode(args)
    if max_growth_cycles < 0:
        raise _negative_max_growth_cycles_error()
    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    paths.ensure_directories()

    existing_generations = list_pipeline_manifest_generations(paths)
    LOGGER.info(
        "[pipeline] orchestrator_start max_growth_cycles=%s existing_generations=%s",
        max_growth_cycles,
        existing_generations,
    )

    growth_run_state: MorpionBootstrapRunState | None = None
    if max_growth_cycles > 0:
        growth_run_state = run_pipeline_growth_stage(
            args,
            runner,
            max_cycles=max_growth_cycles,
        )
    else:
        LOGGER.info(
            "[pipeline] orchestrator_growth_skipped reason=max_growth_cycles_zero"
        )

    manifests = load_available_pipeline_manifests(paths)

    dataset_generations: list[int] = []
    for generation in sorted(manifests):
        manifest = manifests[generation]
        if not dataset_stage_is_pending(manifest):
            continue
        LOGGER.info(
            "[pipeline] orchestrator_dataset_dispatch generation=%s", generation
        )
        run_pipeline_dataset_stage(args, generation=generation)
        dataset_generations.append(generation)

    manifests = load_available_pipeline_manifests(paths)

    training_generations: list[int] = []
    stale_states = _recover_stale_training_states(
        paths,
        manifests,
        now_unix_s=None,
    )
    if stale_states and _bool_env(
        "MORPION_TRAINING_AUTO_RECOVER_STALE_CLAIMS",
        default=True,
    ):
        manifests = load_available_pipeline_manifests(paths)
    lower_bound = _training_lower_bound(paths)
    selection_lower_bound_generation = _training_selection_lower_bound_generation(
        paths,
        manifests,
        lower_bound,
        now_unix_s=None,
    )
    for generation in sorted(manifests):
        if generation <= selection_lower_bound_generation and training_stage_is_pending(
            manifests[generation]
        ):
            _log_stale_training_skip(
                generation=generation,
                manifest=manifests[generation],
                lower_bound=lower_bound,
            )

    training_generation = select_next_training_generation(
        manifests,
        lower_bound_generation=selection_lower_bound_generation,
    )
    if training_generation is not None:
        LOGGER.info(
            "[pipeline] orchestrator_training_dispatch generation=%s",
            training_generation,
        )
        run_pipeline_training_stage(args, generation=training_generation)
        training_generations.append(training_generation)

    LOGGER.info(
        "[pipeline] orchestrator_done dataset_generations=%s training_generations=%s",
        tuple(dataset_generations),
        tuple(training_generations),
    )
    return MorpionPipelineOrchestratorResult(
        growth_run_state=growth_run_state,
        dataset_generations=tuple(dataset_generations),
        training_generations=tuple(training_generations),
    )


__all__ = [
    "MorpionPipelineOrchestratorResult",
    "MorpionPipelineWorkerResult",
    "dataset_stage_is_pending",
    "list_pipeline_manifest_generations",
    "load_available_pipeline_manifests",
    "run_morpion_artifact_pipeline_once",
    "run_next_pipeline_dataset_stage_once",
    "run_next_pipeline_training_stage_once",
    "select_next_claimable_dataset_generation",
    "select_next_claimable_training_generation",
    "select_next_dataset_generation",
    "select_next_training_generation",
    "training_stage_is_pending",
]
