"""Producer-only reevaluation worker for bounded Morpion patch artifacts."""

import json
import logging
import math
import time
import uuid
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

from anemone.node_evaluation.direct import scale_nonterminal_score
from anemone.training_export import (
    TrainingNodeSnapshot,
    TrainingTreeSnapshot,
    load_training_tree_snapshot,
)
from anemone.training_export.serialization import MalformedNodesFieldError
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec

from chipiron.environments.morpion.bootstrap.performance_trace import observed_job
from chipiron.environments.morpion.types import MorpionDynamics, MorpionState

from .bootstrap_paths import MorpionBootstrapPaths
from .cycle_timing import timestamp_utc_from_unix_s
from .generation_publication_io import (
    GrowthOwnershipBlockingIOError,
    growth_receipt_ownership,
    locate_capsule,
    require,
    validate_manifest_publication,
)
from .performance import StageMeasurement, persist_stage_measurement
from .pipeline.manifests import pinned_generation_manifest
from .pipeline_artifacts import (
    MissingMorpionPipelineArtifactError,
    MorpionPipelineActiveModel,
    MorpionReevaluationCursor,
    MorpionReevaluationPatch,
    MorpionReevaluationPatchRow,
    load_pipeline_active_model,
    load_reevaluation_cursor,
    save_reevaluation_cursor,
)
from .pipeline_memory import log_available_ram_guard, log_pipeline_memory
from .pipeline_orchestrator import load_available_pipeline_manifests
from .reevaluation_activation import (
    ReevaluationModelActivatedError,
    raise_for_committed_activation,
)
from .reevaluation_publication import publish_reevaluation_patch_if_absent
from .reevaluation_transaction import (
    GROWTH_NUMERIC_POLICY,
    RAW_NUMERIC_POLICY,
    complete_cursor,
    proposal_patch,
    source_identity,
    transaction_state,
    validate_proposal,
)
from .run_state import load_bootstrap_run_state
from .runtime.runner import load_morpion_evaluator_from_model_bundle
from .sharded_training_export import load_morpion_sharded_training_tree_snapshot
from .sharded_training_reader import (
    ShardedTrainingGenerationView,
    is_scientific_generation_manifest,
    is_sharded_generation_manifest,
    require_scientific_opt_in,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .bootstrap_args import MorpionBootstrapArgs
    from .run_state import MorpionBootstrapRunState


LOGGER = logging.getLogger(__name__)
REEVALUATION_IDLE_HEARTBEAT_SECONDS = 60.0
_REEVALUATION_CYCLE_SEPARATOR = "=" * 70


def _negative_max_nodes_per_patch_error() -> ValueError:
    """Build the stable invalid max-nodes-per-patch error."""
    return ValueError("max_nodes_per_patch must be >= 0")


def _reevaluation_bundle_missing_error(
    path: object,
) -> MissingMorpionPipelineArtifactError:
    """Build the stable missing-active-model-bundle error."""
    return MissingMorpionPipelineArtifactError(
        f"Morpion reevaluation active-model bundle does not exist: {path}"
    )


def _non_finite_direct_value_error(node_id: str) -> ValueError:
    """Build the stable non-finite evaluator-value error."""
    return ValueError(
        f"Morpion reevaluation evaluator returned a non-finite value for node {node_id!r}"
    )


def _finite_direct_value(raw_value: object, *, node_id: str) -> float:
    """Coerce one evaluator output to a finite patch-row scalar."""
    if isinstance(raw_value, bool) or not isinstance(raw_value, int | float | str):
        raise _non_finite_direct_value_error(node_id)
    try:
        direct_value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise _non_finite_direct_value_error(node_id) from exc
    if not math.isfinite(direct_value):
        raise _non_finite_direct_value_error(node_id)
    return direct_value


def _extract_score(raw_evaluation: object, *, node_id: str) -> float:
    """Extract one scalar score from the evaluator's return value."""
    if hasattr(raw_evaluation, "score"):
        return _finite_direct_value(
            cast("Any", raw_evaluation).score,
            node_id=node_id,
        )
    return _finite_direct_value(raw_evaluation, node_id=node_id)


def _required_terminal_value(value: object | None, *, node_id: str) -> float:
    """Return one already-persisted terminal value for reevaluation."""
    if value is None:
        raise _non_finite_direct_value_error(node_id)
    return _finite_direct_value(value, node_id=node_id)


def _save_reevaluation_patch_exclusive(
    patch: MorpionReevaluationPatch,
    path: Path,
) -> bool:
    """Publish a complete durable patch, preserving create-only producer races."""
    return publish_reevaluation_patch_if_absent(patch, path)


def _metric_value(value: object | None) -> str:
    """Render one optional reevaluation log field as a stable string."""
    if value is None:
        return "none"
    return str(value)


def _log_field_value(value: object) -> str:
    """Render one structured human-log field value."""
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def _format_log_fields(**fields: object | None) -> str:
    """Return compact key=value fields, omitting absent values."""
    return " ".join(
        f"{key}={_log_field_value(value)}"
        for key, value in fields.items()
        if value is not None
    )


def _reevaluation_worker_state_path(paths: MorpionBootstrapPaths) -> Path:
    """Return the cross-process idle-log suppression state path."""
    return paths.work_dir / "logs" / "reevaluation_worker_state.json"


def _read_reevaluation_worker_state(path: Path) -> dict[str, object]:
    """Load idle-log suppression state, treating corrupt state as absent."""
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def _write_reevaluation_worker_state(
    path: Path,
    state: dict[str, object],
) -> None:
    """Persist idle-log suppression state for the next one-shot worker pass."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary_path.replace(path)


def _relative_to_work_dir(
    paths: MorpionBootstrapPaths, path: Path | None
) -> str | None:
    """Render one path relative to the work dir when possible."""
    if path is None:
        return None
    return paths.relative_to_work_dir(path)


def _idle_signature(
    *,
    status: str,
    reason: str,
    active_model: MorpionPipelineActiveModel | None,
    latest_generation: int | None,
    pending_patch_path: str | None,
) -> dict[str, object]:
    """Build the state-change identity for idle reevaluation summaries."""
    return {
        "status": status,
        "reason": reason,
        "active_model_generation": (
            None if active_model is None else active_model.generation
        ),
        "active_model_evaluator": (
            None if active_model is None else active_model.evaluator_name
        ),
        "latest_generation": latest_generation,
        "pending_patch_path": pending_patch_path,
    }


def _maybe_log_reevaluation_idle(
    *,
    paths: MorpionBootstrapPaths,
    status: str,
    reason: str,
    active_model: MorpionPipelineActiveModel | None,
    latest_generation: int | None,
    pending_patch_path: str | None = None,
    action: str | None = None,
    next_check_s: int | None = None,
    now_unix_s: float | None = None,
) -> None:
    """Log idle/blocking status only on state changes or periodic heartbeats."""
    resolved_now_unix_s = time.time() if now_unix_s is None else now_unix_s
    state_path = _reevaluation_worker_state_path(paths)
    state = _read_reevaluation_worker_state(state_path)
    signature = _idle_signature(
        status=status,
        reason=reason,
        active_model=active_model,
        latest_generation=latest_generation,
        pending_patch_path=pending_patch_path,
    )
    previous_signature = state.get("last_idle_signature")
    signature_changed = previous_signature != signature
    previous_checks = state.get("checks")
    checks = int(previous_checks) + 1 if isinstance(previous_checks, int) else 1
    idle_since_unix_s = state.get("idle_since_unix_s")
    if signature_changed or not isinstance(idle_since_unix_s, int | float):
        idle_since_unix_s = resolved_now_unix_s
        checks = 1
    last_logged_unix_s_object = state.get("last_logged_unix_s")
    last_logged_unix_s = (
        float(last_logged_unix_s_object)
        if isinstance(last_logged_unix_s_object, int | float)
        else None
    )
    should_log = signature_changed or last_logged_unix_s is None
    if not should_log and last_logged_unix_s is not None:
        should_log = (
            resolved_now_unix_s - last_logged_unix_s
            >= REEVALUATION_IDLE_HEARTBEAT_SECONDS
        )

    if should_log and signature_changed:
        LOGGER.info(
            "[reevaluation-cycle] %s",
            _format_log_fields(
                status=status,
                reason=reason,
                active_model=(
                    None if active_model is None else active_model.evaluator_name
                ),
                source_generation=(
                    None if active_model is None else active_model.generation
                ),
                latest_generation=latest_generation,
                pending_patch=pending_patch_path,
                action=action,
                next_check_s=next_check_s,
            ),
        )
    elif should_log:
        LOGGER.info(
            "[reevaluation-watch] %s",
            _format_log_fields(
                status="IDLE",
                reason=reason,
                active_model=(
                    None if active_model is None else active_model.evaluator_name
                ),
                source_generation=(
                    None if active_model is None else active_model.generation
                ),
                latest_generation=latest_generation,
                pending_patch=pending_patch_path,
                idle_for=f"{int(resolved_now_unix_s - float(idle_since_unix_s))}s",
                checks=checks,
            ),
        )

    state["last_idle_signature"] = signature
    state["idle_since_unix_s"] = idle_since_unix_s
    state["checks"] = checks
    state["updated_unix_s"] = resolved_now_unix_s
    if should_log:
        state["last_logged_unix_s"] = resolved_now_unix_s
    _write_reevaluation_worker_state(state_path, state)


def _record_reevaluation_action(
    paths: MorpionBootstrapPaths,
    *,
    status: str,
    now_unix_s: float | None = None,
) -> None:
    """Clear idle suppression after real reevaluation action."""
    resolved_now_unix_s = time.time() if now_unix_s is None else now_unix_s
    _write_reevaluation_worker_state(
        _reevaluation_worker_state_path(paths),
        {
            "last_action_status": status,
            "last_idle_signature": None,
            "updated_unix_s": resolved_now_unix_s,
        },
    )


def _log_reevaluation_start_block(
    *,
    active_model: MorpionPipelineActiveModel,
    tree_generation: int,
    snapshot_path: str,
    max_nodes_per_patch: int,
    selected_rows: int,
    total_rows: int,
) -> None:
    """Emit the high-visibility operator log block for real reevaluation work."""
    LOGGER.info(_REEVALUATION_CYCLE_SEPARATOR)
    LOGGER.info(
        "[reevaluation-cycle] %s",
        _format_log_fields(
            generation=active_model.generation,
            evaluator=active_model.evaluator_name,
            status="STARTED",
            latest_tree_generation=tree_generation,
            rows=selected_rows,
            total_rows=total_rows,
            max_nodes=max_nodes_per_patch,
            target="tree_snapshot_nodes",
        ),
    )
    LOGGER.info("[reevaluation-cycle] checkpoint=%s", snapshot_path)
    LOGGER.info(_REEVALUATION_CYCLE_SEPARATOR)


@dataclass(frozen=True, slots=True)
class MorpionReevaluationWorkerResult:
    """Summary of one reevaluation-worker pass."""

    patch_written: bool
    reason: str | None
    patch_id: str | None
    num_rows: int
    evaluator_generation: int | None
    evaluator_name: str | None
    start_cursor: str | None
    end_cursor: str | None
    completed_full_pass_count: int | None
    tree_generation: int | None = None
    pending_patch_path: str | None = None
    model_bundle_path: str | None = None


class MorpionNodeReevaluationEvaluator(Protocol):
    """Adapter protocol for producing reevaluation patch rows from a snapshot."""

    def evaluate_patch_rows(
        self,
        snapshot: TrainingTreeSnapshot,
        node_ids: Sequence[str],
    ) -> tuple[MorpionReevaluationPatchRow, ...]:
        """Return reevaluation rows for the selected snapshot node ids."""
        ...


@runtime_checkable
class MorpionWindowNodeReevaluationEvaluator(Protocol):
    """Explicit opt-in contract: evaluate only this ordered window of nodes."""

    def evaluate_node_window(
        self,
        nodes: Sequence[TrainingNodeSnapshot],
    ) -> tuple[MorpionReevaluationPatchRow, ...]:
        """Return rows in window order without requiring a complete snapshot."""
        ...


@lru_cache(maxsize=1)
def _queued_loaded_evaluator(sealed_path: Path) -> object:
    """Reuse only a model pin authenticated afresh at every native admission."""
    return load_morpion_evaluator_from_model_bundle(sealed_path)


@dataclass(slots=True)
class MorpionActiveModelNodeReevaluationEvaluator:
    """Reevaluation adapter backed by the currently selected active model bundle."""

    model_bundle_path: Path
    numeric_policy: str = RAW_NUMERIC_POLICY
    _dynamics: MorpionDynamics = field(
        default_factory=MorpionDynamics,
        init=False,
        repr=False,
    )
    _state_codec: MorpionStateCheckpointCodec = field(
        default_factory=MorpionStateCheckpointCodec,
        init=False,
        repr=False,
    )
    _evaluator: object | None = field(default=None, init=False, repr=False)
    sealed_model_bundle_path: Path | None = None
    reuse_loaded_model: bool = False
    prediction_cache: Any = None
    observation_identity: str | None = None
    last_inference_s: float = field(default=0.0, init=False)
    last_model_load_s: float = field(default=0.0, init=False)

    def _load_snapshot_state(self, payload: object) -> MorpionState:
        """Decode one training-snapshot state payload for model evaluation."""
        atomheart_state = self._state_codec.load_state_ref(payload)
        return self._dynamics.wrap_atomheart_state(atomheart_state)

    def resolved_evaluator(self) -> object:
        """Load and memoize the active-model evaluator bundle."""
        if self._evaluator is None:
            self._evaluator = (
                _queued_loaded_evaluator(self.sealed_model_bundle_path)
                if self.reuse_loaded_model and self.sealed_model_bundle_path is not None
                else load_morpion_evaluator_from_model_bundle(
                    self.sealed_model_bundle_path or self.model_bundle_path
                )
            )
        return self._evaluator

    def can_recompute_predictions(self) -> bool:
        """Permit disposable memoization only for verified native CPU inference."""
        from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
            MorpionRegressorMasterEvaluator,
        )
        from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
            MORPION_MANIFEST_FILE_NAME,
        )
        from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
            MorpionRegressor,
        )
        from chipiron.learning.torch_runtime import (
            TORCH_EXECUTION_PROFILE_KEY,
            module_device,
            torch_execution_profile_metadata,
            validate_torch_execution_profile,
        )

        from .generation_publication_io import read_object

        evaluator = self.resolved_evaluator()
        profile = torch_execution_profile_metadata().get(TORCH_EXECUTION_PROFILE_KEY)
        if not (
            isinstance(evaluator, MorpionRegressorMasterEvaluator)
            and isinstance(evaluator.regressor, MorpionRegressor)
            and not evaluator.regressor.training
            and module_device(evaluator.regressor).type == "cpu"
            and isinstance(profile, dict)
            and profile["effective"] == "strict_math"
            and profile["deterministic"] is True
            and profile["warn_only"] is False
            and profile["intra_op_threads"] == profile["inter_op_threads"] == 1
        ):
            return False
        bundle = self.sealed_model_bundle_path or self.model_bundle_path
        validate_torch_execution_profile(
            read_object(bundle / MORPION_MANIFEST_FILE_NAME)["metadata"]
        )
        return True

    def evaluate_patch_rows(
        self,
        snapshot: TrainingTreeSnapshot,
        node_ids: Sequence[str],
    ) -> tuple[MorpionReevaluationPatchRow, ...]:
        """Evaluate one bounded snapshot node set with the active model bundle."""
        nodes_by_id = {node.node_id: node for node in snapshot.nodes}
        return self.evaluate_node_window(
            tuple(nodes_by_id[node_id] for node_id in node_ids)
        )

    def evaluate_node_window(
        self,
        nodes: Sequence[TrainingNodeSnapshot],
    ) -> tuple[MorpionReevaluationPatchRow, ...]:
        """Evaluate selected nodes with the same codec and value semantics."""
        require(
            self.numeric_policy in (RAW_NUMERIC_POLICY, GROWTH_NUMERIC_POLICY),
            "Unsupported Reevaluation numeric policy.",
        )
        load_started = time.perf_counter()
        evaluator = self.resolved_evaluator()
        self.last_model_load_s = time.perf_counter() - load_started
        self.last_inference_s = 0.0
        rows: list[MorpionReevaluationPatchRow] = []
        for node in nodes:
            node_id = node.node_id
            if node.is_terminal:
                direct_value = _required_terminal_value(
                    node.backed_up_value_scalar
                    if node.backed_up_value_scalar is not None
                    else node.direct_value_scalar,
                    node_id=node_id,
                )
                source = "terminal_existing_value"
            else:
                cached = None
                input_digest = None
                if self.prediction_cache is not None:
                    input_digest = self.prediction_cache.input_digest(
                        node.state_ref_payload, node.depth
                    )
                    cached = self.prediction_cache.get(
                        self.observation_identity, node_id, input_digest
                    )
                if cached is None:
                    state = self._load_snapshot_state(node.state_ref_payload)
                    inference_started = time.perf_counter()
                    raw_evaluation = cast("Any", evaluator).evaluate(state)
                    self.last_inference_s += time.perf_counter() - inference_started
                    direct_value = _extract_score(raw_evaluation, node_id=node_id)
                    if self.numeric_policy == GROWTH_NUMERIC_POLICY:
                        direct_value = scale_nonterminal_score(direct_value, node.depth)
                    if self.prediction_cache is not None:
                        self.prediction_cache.put(
                            self.observation_identity,
                            node_id,
                            input_digest,
                            direct_value,
                        )
                else:
                    direct_value = cached
                source = "active_model_reevaluation"
            rows.append(
                MorpionReevaluationPatchRow(
                    node_id=node_id,
                    direct_value=direct_value,
                    backed_up_value=None,
                    # A proof of the effective/tree value does not certify a
                    # new neural prediction. Only the preserved terminal score
                    # is authoritative in this built-in model adapter.
                    is_exact=node.is_terminal,
                    is_terminal=node.is_terminal,
                    metadata={
                        "model_bundle_path": str(self.model_bundle_path),
                        "source": source,
                        **(
                            {
                                "numeric_policy": self.numeric_policy,
                                "tree_depth": node.depth,
                            }
                            if self.numeric_policy == GROWTH_NUMERIC_POLICY
                            else {}
                        ),
                    },
                )
            )
        return tuple(rows)


def build_active_model_reevaluation_evaluator(
    *,
    paths: MorpionBootstrapPaths,
    active_model: MorpionPipelineActiveModel,
    captured_state: MorpionBootstrapRunState | None = None,
) -> MorpionActiveModelNodeReevaluationEvaluator:
    """Resolve one active-model bundle path into the default reevaluation adapter."""
    model_bundle_path = paths.resolve_work_dir_path(active_model.model_bundle_path)
    sealed_path = None
    live = (
        captured_state is not None
        and captured_state.metadata.get("live_checkpoint_v1", {}).get("mode") == "live"
    )
    if live or paths.run_state_path.exists():
        from .generation_publication_io import (
            PUBLICATION_KEY,
            committed_evaluator,
        )

        state = (
            captured_state if live else load_bootstrap_run_state(paths.run_state_path)
        )
        assert state is not None
        if live or "evaluator_contract" in state.metadata.get(PUBLICATION_KEY, {}):
            model, sealed_path = committed_evaluator(paths.work_dir, state)
            if model is not None and (
                model["generation"],
                model["name"],
                model["path"],
            ) != (
                active_model.generation,
                active_model.evaluator_name,
                active_model.model_bundle_path,
            ):
                raise_for_committed_activation(
                    paths, captured_state, state, boundary="model_load"
                )
            require(
                model is not None
                and (model["generation"], model["name"], model["path"])
                == (
                    active_model.generation,
                    active_model.evaluator_name,
                    active_model.model_bundle_path,
                ),
                "Reevaluation model differs from its committed binding.",
            )
    if model_bundle_path is None or (
        sealed_path is None and not model_bundle_path.is_dir()
    ):
        missing_path = (
            active_model.model_bundle_path
            if model_bundle_path is None
            else model_bundle_path
        )
        raise _reevaluation_bundle_missing_error(missing_path)
    return MorpionActiveModelNodeReevaluationEvaluator(
        model_bundle_path=model_bundle_path,
        sealed_model_bundle_path=sealed_path,
    )


def cursor_matches_active_model(
    cursor: MorpionReevaluationCursor,
    *,
    active_model: MorpionPipelineActiveModel,
) -> bool:
    """Return whether one persisted cursor belongs to the active evaluator."""
    return (
        cursor.evaluator_generation == active_model.generation
        and cursor.evaluator_name == active_model.evaluator_name
        and cursor.model_bundle_path == active_model.model_bundle_path
    )


def resolve_latest_reevaluation_tree_snapshot(
    paths: MorpionBootstrapPaths,
) -> tuple[int, Path] | None:
    """Return the newest manifest generation that still has a usable tree snapshot."""
    manifests = load_available_pipeline_manifests(paths)
    for generation in sorted(manifests, reverse=True):
        manifest = manifests[generation]
        if manifest.tree_snapshot_path is None:
            continue
        snapshot_path = paths.resolve_work_dir_path(manifest.tree_snapshot_path)
        if snapshot_path is None:
            continue
        if not snapshot_path.is_file() and locate_capsule(snapshot_path) is None:
            continue  # Preserve legacy missing-file eligibility.
        require(
            manifest.generation == generation, "Selected discovery generation mismatch."
        )
        validate_manifest_publication(paths.work_dir, manifest)
        return generation, snapshot_path
    return None


def load_reevaluation_training_tree_snapshot(
    snapshot_path: Path,
) -> TrainingTreeSnapshot:
    """Load a flat or Morpion sharded training tree snapshot for reevaluation."""
    if _is_sharded_training_tree_snapshot_path(snapshot_path):
        return load_morpion_sharded_training_tree_snapshot(snapshot_path)
    try:
        return load_training_tree_snapshot(snapshot_path)
    except MalformedNodesFieldError:
        return load_morpion_sharded_training_tree_snapshot(snapshot_path)


def _is_sharded_training_tree_snapshot_path(snapshot_path: Path) -> bool:
    """Return whether one snapshot reference points at a sharded export."""
    return "tree_exports_sharded" in snapshot_path.parts


def select_reevaluation_node_window(
    node_ids: Sequence[str],
    *,
    start_cursor: str | None,
    max_nodes: int,
) -> tuple[tuple[str, ...], str | None, bool]:
    """Select one deterministic bounded reevaluation window from sorted node ids."""
    ordered_node_ids = tuple(node_ids)
    if not ordered_node_ids or max_nodes <= 0:
        return (), None, False

    try:
        start_index = (
            0 if start_cursor is None else ordered_node_ids.index(start_cursor)
        )
    except ValueError:
        start_index = 0

    if max_nodes >= len(ordered_node_ids):
        selected = ordered_node_ids[start_index:] + ordered_node_ids[:start_index]
        return selected, ordered_node_ids[0], True

    selected_node_ids: list[str] = []
    next_index = start_index
    completed_full_pass = False
    while len(selected_node_ids) < max_nodes:
        selected_node_ids.append(ordered_node_ids[next_index])
        next_index += 1
        if next_index == len(ordered_node_ids):
            next_index = 0
            completed_full_pass = True

    return (
        tuple(selected_node_ids),
        ordered_node_ids[next_index],
        completed_full_pass,
    )


def snapshot_values_to_patch_rows(
    snapshot: TrainingTreeSnapshot,
    node_ids: Sequence[str],
) -> tuple[MorpionReevaluationPatchRow, ...]:
    """Build reevaluation rows from the values already stored in one snapshot."""
    nodes_by_id = {node.node_id: node for node in snapshot.nodes}
    return node_values_to_patch_rows(
        tuple(nodes_by_id[node_id] for node_id in node_ids)
    )


def node_values_to_patch_rows(
    nodes: Sequence[TrainingNodeSnapshot],
) -> tuple[MorpionReevaluationPatchRow, ...]:
    """Apply snapshot-value fallback to an ordered bounded node window."""
    rows: list[MorpionReevaluationPatchRow] = []
    for node in nodes:
        node_id = node.node_id
        backed_up_value = (
            None
            if node.backed_up_value_scalar is None
            else float(node.backed_up_value_scalar)
        )
        if node.direct_value_scalar is not None:
            direct_value = float(node.direct_value_scalar)
        elif backed_up_value is not None:
            direct_value = backed_up_value
        else:
            direct_value = 0.0
        rows.append(
            MorpionReevaluationPatchRow(
                node_id=node_id,
                direct_value=direct_value,
                backed_up_value=backed_up_value,
                is_exact=node.is_exact,
                is_terminal=node.is_terminal,
                metadata={"source": "snapshot_existing_values"},
            )
        )
    return tuple(rows)


@observed_job("reevaluation")
def run_morpion_reevaluation_worker_once(
    args: MorpionBootstrapArgs,
    *,
    evaluator: MorpionNodeReevaluationEvaluator
    | MorpionWindowNodeReevaluationEvaluator
    | None = None,
    max_nodes_per_patch: int = 10_000,
    now_unix_s: float | None = None,
    patch_id: str | None = None,
    use_snapshot_value_fallback: bool = False,
    use_streaming_sharded_reader: bool = False,
    reader_cache_dir: str | Path | None = None,
    allow_scientific_v2: bool = False,
) -> MorpionReevaluationWorkerResult:
    """Run one job; a verified concurrent activation discards only unpublished work."""
    from .managed_sessions import require_managed_execution

    require_managed_execution(MorpionBootstrapPaths.from_work_dir(args.work_dir))
    measurement = StageMeasurement()
    from . import reevaluation_queue as queue

    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    state = (
        load_bootstrap_run_state(paths.run_state_path)
        if paths.run_state_path.exists()
        else None
    )
    queued = state is not None and queue.policy(state) is not None
    from .reevaluation_reader_source import active_reader_session

    session = active_reader_session()
    if session is not None:
        session.produced = False
    try:
        with queue.producer_ownership(paths, enabled=queued):
            result = _run_morpion_reevaluation_worker_once(
                args,
                evaluator=evaluator,
                max_nodes_per_patch=max_nodes_per_patch,
                now_unix_s=now_unix_s,
                patch_id=patch_id,
                use_snapshot_value_fallback=use_snapshot_value_fallback,
                use_streaming_sharded_reader=use_streaming_sharded_reader,
                reader_cache_dir=reader_cache_dir,
                allow_scientific_v2=allow_scientific_v2,
            )
            if session is not None:
                session.produced = result.patch_written
            return result
    except ReevaluationModelActivatedError as changed:
        # The implementation's ExitStacks released source pins and Growth ownership.
        # No proposal/cursor was published; the next ordinary job rereads authority.
        paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
        LOGGER.info(
            "[reevaluation-cycle] status=DISCARDED reason=model_activated boundary=%s old_model=%s",
            changed.boundary,
            changed.model["name"],
        )
        persist_stage_measurement(
            paths.work_dir,
            changed.generation,
            "reevaluation.discarded",
            measurement.finish(
                reason="model_activated",
                boundary=changed.boundary,
                evaluator_name=changed.model["name"],
                patch_written=False,
            ),
        )
        return MorpionReevaluationWorkerResult(
            patch_written=False,
            reason="model_activated",
            patch_id=None,
            num_rows=0,
            evaluator_generation=changed.model["generation"],
            evaluator_name=changed.model["name"],
            start_cursor=None,
            end_cursor=None,
            completed_full_pass_count=None,
            tree_generation=changed.generation,
            model_bundle_path=changed.model["path"],
        )


def _run_morpion_reevaluation_worker_once(
    args: MorpionBootstrapArgs,
    *,
    evaluator: MorpionNodeReevaluationEvaluator
    | MorpionWindowNodeReevaluationEvaluator
    | None = None,
    max_nodes_per_patch: int = 10_000,
    now_unix_s: float | None = None,
    patch_id: str | None = None,
    use_snapshot_value_fallback: bool = False,
    use_streaming_sharded_reader: bool = False,
    reader_cache_dir: str | Path | None = None,
    allow_scientific_v2: bool = False,
) -> MorpionReevaluationWorkerResult:
    """Propose one bounded batch; atomic-mode continuation advances only at Growth commit."""
    from . import reevaluation_queue as queue
    from .execution_profile import require_args_profile

    queue_plan = None
    require_args_profile(args, stage="reevaluation")
    if max_nodes_per_patch < 0:
        raise _negative_max_nodes_per_patch_error()

    paths = MorpionBootstrapPaths.from_work_dir(args.work_dir)
    paths.ensure_directories()
    log_pipeline_memory(
        stage="reevaluation",
        event="start",
        max_nodes=max_nodes_per_patch,
    )

    if max_nodes_per_patch == 0:
        _maybe_log_reevaluation_idle(
            paths=paths,
            status="NO_WORK",
            reason="max_nodes_per_patch_zero",
            active_model=None,
            latest_generation=None,
            next_check_s=5,
            now_unix_s=now_unix_s,
        )
        log_pipeline_memory(
            stage="reevaluation",
            event="done",
            rows=0,
            reason="max_nodes_per_patch_zero",
        )
        return MorpionReevaluationWorkerResult(
            patch_written=False,
            reason="max_nodes_per_patch_zero",
            patch_id=None,
            num_rows=0,
            evaluator_generation=None,
            evaluator_name=None,
            start_cursor=None,
            end_cursor=None,
            completed_full_pass_count=None,
        )

    try:
        from .generation_publication_io import PUBLICATION_KEY

        authority = (
            load_bootstrap_run_state(paths.run_state_path)
            if paths.run_state_path.exists()
            else None
        )
        if authority is not None and "evaluator_contract" in authority.metadata.get(
            PUBLICATION_KEY, {}
        ):
            from .generation_publication_io import active_model_projection

            require(
                not use_snapshot_value_fallback
                and evaluator is None
                and use_streaming_sharded_reader
                and allow_scientific_v2,
                "Activation workspaces require built-in neural Reevaluation; saved-value fallback is disabled.",
            )
            active_model = active_model_projection(paths, authority)
        else:
            active_model = load_pipeline_active_model(paths.pipeline_active_model_path)
    except MissingMorpionPipelineArtifactError:
        _maybe_log_reevaluation_idle(
            paths=paths,
            status="IDLE",
            reason="missing_active_model",
            active_model=None,
            latest_generation=None,
            next_check_s=5,
            now_unix_s=now_unix_s,
        )
        log_pipeline_memory(
            stage="reevaluation",
            event="done",
            rows=0,
            reason="missing_active_model",
        )
        return MorpionReevaluationWorkerResult(
            patch_written=False,
            reason="missing_active_model",
            patch_id=None,
            num_rows=0,
            evaluator_generation=None,
            evaluator_name=None,
            start_cursor=None,
            end_cursor=None,
            completed_full_pass_count=None,
        )

    LOGGER.debug(
        "[reevaluation] active_model generation=%s evaluator=%s bundle=%s",
        active_model.generation,
        active_model.evaluator_name,
        active_model.model_bundle_path,
    )

    if authority is not None and queue.policy(authority) is not None:
        with ExitStack() as planning_stack:
            try:
                # No inference has begun: yield immediately to Growth and let
                # the persistent worker's ordinary idle poll reread authority.
                planning_stack.enter_context(growth_receipt_ownership(paths))
            except GrowthOwnershipBlockingIOError:
                _maybe_log_reevaluation_idle(
                    paths=paths,
                    status="BLOCKED",
                    reason="ownership_contended",
                    active_model=active_model,
                    latest_generation=authority.generation,
                    action="waiting_for_growth_before_queue_planning",
                    now_unix_s=now_unix_s,
                )
                return MorpionReevaluationWorkerResult(
                    patch_written=False,
                    reason="ownership_contended",
                    patch_id=None,
                    num_rows=0,
                    evaluator_generation=active_model.generation,
                    evaluator_name=active_model.evaluator_name,
                    start_cursor=None,
                    end_cursor=None,
                    completed_full_pass_count=None,
                    model_bundle_path=active_model.model_bundle_path,
                )
            # Only acquisition is deferred. Planning and lease-release failures
            # must escape; treating them as contention could hide damaged state.
            current_authority = load_bootstrap_run_state(paths.run_state_path)
            queue_plan = queue.plan(paths, current_authority)
        settings = queue.policy(current_authority)
        assert settings is not None
        max_nodes_per_patch = min(max_nodes_per_patch, settings["chunk_rows"])
        if queue_plan.reason is not None:
            return MorpionReevaluationWorkerResult(
                patch_written=False,
                reason=queue_plan.reason,
                patch_id=None,
                num_rows=0,
                evaluator_generation=active_model.generation,
                evaluator_name=active_model.evaluator_name,
                start_cursor=None,
                end_cursor=None,
                completed_full_pass_count=None,
            )

    if queue_plan is None and paths.pipeline_reevaluation_patch_path.exists():
        pending_patch_path = _relative_to_work_dir(
            paths,
            paths.pipeline_reevaluation_patch_path,
        )
        _maybe_log_reevaluation_idle(
            paths=paths,
            status="BLOCKED",
            reason="pending_patch_exists",
            active_model=active_model,
            latest_generation=None,
            pending_patch_path=pending_patch_path,
            action="waiting_for_growth_to_consume_patch",
            next_check_s=5,
            now_unix_s=now_unix_s,
        )
        log_pipeline_memory(
            stage="reevaluation",
            generation=active_model.generation,
            event="done",
            rows=0,
            reason="pending_patch_exists",
        )
        return MorpionReevaluationWorkerResult(
            patch_written=False,
            reason="pending_patch_exists",
            patch_id=None,
            num_rows=0,
            evaluator_generation=active_model.generation,
            evaluator_name=active_model.evaluator_name,
            start_cursor=None,
            end_cursor=None,
            completed_full_pass_count=None,
            pending_patch_path=pending_patch_path,
            model_bundle_path=active_model.model_bundle_path,
        )

    latest_snapshot = resolve_latest_reevaluation_tree_snapshot(paths)
    if authority is not None:
        from .generation_publication_io import publication_records
        from .reevaluation_transaction import rolling_source_generation

        frozen = rolling_source_generation(
            authority
            if queue_plan is None
            else queue.virtual_state(authority, queue_plan)
        )
        if frozen is not None:
            record = next(
                r
                for r in publication_records(authority.metadata)
                if r["generation"] == frozen
            )
            latest_snapshot = (frozen, paths.work_dir / record["tree_snapshot_path"])
    if latest_snapshot is None:
        _maybe_log_reevaluation_idle(
            paths=paths,
            status="IDLE",
            reason="missing_tree_snapshot",
            active_model=active_model,
            latest_generation=None,
            next_check_s=5,
            now_unix_s=now_unix_s,
        )
        log_pipeline_memory(
            stage="reevaluation",
            generation=active_model.generation,
            event="done",
            rows=0,
            reason="missing_tree_snapshot",
        )
        return MorpionReevaluationWorkerResult(
            patch_written=False,
            reason="missing_tree_snapshot",
            patch_id=None,
            num_rows=0,
            evaluator_generation=active_model.generation,
            evaluator_name=active_model.evaluator_name,
            start_cursor=None,
            end_cursor=None,
            completed_full_pass_count=None,
            model_bundle_path=active_model.model_bundle_path,
        )
    tree_generation, snapshot_path = latest_snapshot
    snapshot_log_path = _relative_to_work_dir(paths, snapshot_path)

    if not log_available_ram_guard(
        stage="reevaluation",
        generation=tree_generation,
        action="snapshot_load",
        required_mb=args.min_available_ram_mb,
    ):
        _maybe_log_reevaluation_idle(
            paths=paths,
            status="IDLE",
            reason="low_available_ram",
            active_model=active_model,
            latest_generation=tree_generation,
            next_check_s=5,
            now_unix_s=now_unix_s,
        )
        log_pipeline_memory(
            stage="reevaluation",
            generation=tree_generation,
            event="done",
            rows=0,
            reason="low_available_ram",
        )
        return MorpionReevaluationWorkerResult(
            patch_written=False,
            reason="low_available_ram",
            patch_id=None,
            num_rows=0,
            evaluator_generation=active_model.generation,
            evaluator_name=active_model.evaluator_name,
            start_cursor=None,
            end_cursor=None,
            completed_full_pass_count=None,
            tree_generation=tree_generation,
            model_bundle_path=active_model.model_bundle_path,
        )

    log_pipeline_memory(
        stage="reevaluation",
        generation=tree_generation,
        event="before_snapshot_load",
        tree_snapshot_path=snapshot_path,
    )
    with ExitStack() as reader_stack:
        manifest = reader_stack.enter_context(
            pinned_generation_manifest(paths=paths, generation=tree_generation)
        )
        require(
            paths.resolve_work_dir_path(manifest.tree_snapshot_path) == snapshot_path,
            "Reevaluation source changed after selection.",
        )
        from .checkpoint_patch_receipts import (
            RECEIPTS_METADATA_KEY,
            current_model_identity,
            receipt_ledger,
        )
        from .generation_publication_io import committed_scientific_source

        captured_state = (
            load_bootstrap_run_state(paths.run_state_path)
            if paths.run_state_path.exists()
            else None
        )
        captured = None if captured_state is None else transaction_state(captured_state)
        if (
            captured_state is not None
            and RECEIPTS_METADATA_KEY in captured_state.metadata
        ):
            receipt_ledger(captured_state)
        captured_model = None
        captured_source = None
        if captured is not None:
            assert captured_state is not None
            captured_source = source_identity(captured_state, tree_generation)
            if "evaluator_contract" in captured_state.metadata.get(PUBLICATION_KEY, {}):
                from .generation_publication_io import committed_evaluator

                captured_model, _ = committed_evaluator(paths.work_dir, captured_state)
                assert captured_model is not None
            else:
                captured_model = current_model_identity(paths)
            if (
                captured_model["generation"],
                captured_model["name"],
                captured_model["path"],
            ) != (
                active_model.generation,
                active_model.evaluator_name,
                active_model.model_bundle_path,
            ):
                raise_for_committed_activation(
                    paths, authority, captured_state, boundary="admission"
                )
            require(
                (
                    captured_model["generation"],
                    captured_model["name"],
                    captured_model["path"],
                )
                == (
                    active_model.generation,
                    active_model.evaluator_name,
                    active_model.model_bundle_path,
                ),
                "Active model changed before proposal admission.",
            )
        if queue_plan is not None:
            captured = queue_plan.transaction
        numeric_policy = (
            RAW_NUMERIC_POLICY
            if captured is None
            else captured.get("numeric_policy", RAW_NUMERIC_POLICY)
        )
        if numeric_policy == GROWTH_NUMERIC_POLICY:
            from .generation_publication_io import committed_evaluator

            assert captured_state is not None
            model, _ = committed_evaluator(paths.work_dir, captured_state)
            require(
                captured_model == model,
                "Scaled proposals require the committed Growth model.",
            )
            require(
                evaluator is None,
                "Scaled proposals require the built-in model adapter or saved-value fallback.",
            )
        committed_source = committed_scientific_source(snapshot_path)
        stage_measurement = StageMeasurement()
        reader_initialization = StageMeasurement()
        view = None
        snapshot = None
        fallback_reason = None
        reader_mode = "legacy_full_snapshot"
        if use_streaming_sharded_reader:
            if is_scientific_generation_manifest(snapshot_path):
                require_scientific_opt_in(
                    allow_scientific_v2
                    and (
                        evaluator is None
                        or isinstance(evaluator, MorpionWindowNodeReevaluationEvaluator)
                    )
                )
            if evaluator is not None and not isinstance(
                evaluator, MorpionWindowNodeReevaluationEvaluator
            ):
                fallback_reason = "custom_evaluator_requires_complete_snapshot"
            elif not (
                captured_state is not None
                and captured_state.metadata.get(PUBLICATION_KEY, {}).get(
                    "evaluator_contract"
                )
                == 1
            ) and not is_sharded_generation_manifest(snapshot_path):
                fallback_reason = "legacy_flat_snapshot"
            else:
                from .reevaluation_reader_source import reevaluation_reader

                closed = bool(
                    captured_state is not None
                    and captured_state.metadata.get(PUBLICATION_KEY, {}).get(
                        "evaluator_contract"
                    )
                    == 1
                )
                view = reader_stack.enter_context(
                    reevaluation_reader(
                        snapshot_path,
                        cache_dir=reader_cache_dir,
                        allow_scientific_v2=allow_scientific_v2,
                        allow_closed_snapshot=closed,
                    )
                    if queue_plan is not None
                    else ShardedTrainingGenerationView(
                        snapshot_path,
                        cache_dir=reader_cache_dir,
                        allow_scientific_v2=allow_scientific_v2,
                        **({"allow_closed_snapshot": True} if closed else {}),
                    )
                )
                reader_mode = "sharded_indexed"
        else:
            fallback_reason = "streaming_not_requested"
        if view is None:
            snapshot = load_reevaluation_training_tree_snapshot(snapshot_path)
            sorted_node_ids = tuple(sorted(node.node_id for node in snapshot.nodes))
            total_node_count = len(sorted_node_ids)
        else:
            sorted_node_ids = ()
            total_node_count = view.node_count()
        reader_observation = reader_initialization.finish(
            reader_mode=reader_mode,
            fallback_reason=fallback_reason,
            source_generation=tree_generation,
            source_node_count=total_node_count,
            index=None if view is None else view.initialization_observation,
        )
        LOGGER.info("[reevaluation-reader] %s", json.dumps(reader_observation))
        log_pipeline_memory(
            stage="reevaluation",
            generation=tree_generation,
            event="after_snapshot_load",
            node_count=total_node_count,
            reader_mode=reader_mode,
            fallback_reason=fallback_reason,
        )
        if not total_node_count:
            _maybe_log_reevaluation_idle(
                paths=paths,
                status="NO_WORK",
                reason="empty_tree_snapshot",
                active_model=active_model,
                latest_generation=tree_generation,
                next_check_s=5,
                now_unix_s=now_unix_s,
            )
            log_pipeline_memory(
                stage="reevaluation",
                generation=tree_generation,
                event="done",
                rows=0,
                reason="empty_tree_snapshot",
            )
            return MorpionReevaluationWorkerResult(
                patch_written=False,
                reason="empty_tree_snapshot",
                patch_id=None,
                num_rows=0,
                evaluator_generation=active_model.generation,
                evaluator_name=active_model.evaluator_name,
                start_cursor=None,
                end_cursor=None,
                completed_full_pass_count=None,
                tree_generation=tree_generation,
                model_bundle_path=active_model.model_bundle_path,
            )

        if captured is not None:
            persisted_cursor = (
                None
                if captured["accepted_cursor"] is None
                else complete_cursor(captured["accepted_cursor"])
            )
        else:
            try:
                persisted_cursor = load_reevaluation_cursor(
                    paths.pipeline_reevaluation_cursor_path
                )
            except MissingMorpionPipelineArtifactError:
                persisted_cursor = None

        rolling = captured is not None and captured["schema_version"] == 3
        if persisted_cursor is None or (
            not rolling
            and not cursor_matches_active_model(
                persisted_cursor,
                active_model=active_model,
            )
        ):
            start_cursor = None
            completed_full_pass_count = 0
        else:
            start_cursor = persisted_cursor.next_node_cursor
            completed_full_pass_count = persisted_cursor.completed_full_pass_count

        selection_measurement = StageMeasurement()
        if rolling:
            require(
                view is not None,
                "Rolling traversal requires the indexed scientific reader.",
            )
            assert view is not None
            selected_node_ids, next_node_cursor, completed_full_pass = (
                view.select_finite_node_window(start_cursor, max_nodes_per_patch)
            )
        elif view is None:
            selected_node_ids, next_node_cursor, completed_full_pass = (
                select_reevaluation_node_window(
                    sorted_node_ids,
                    start_cursor=start_cursor,
                    max_nodes=max_nodes_per_patch,
                )
            )
        else:
            selected_node_ids, next_node_cursor, completed_full_pass = (
                view.select_sorted_node_window(
                    start_cursor,
                    max_nodes_per_patch,
                )
            )
        selection_observation = selection_measurement.finish(
            selected_window_size=len(selected_node_ids)
        )
        reconstruction_measurement = StageMeasurement()
        selected_nodes = () if view is None else view.load_nodes(selected_node_ids)
        reconstruction_observation = reconstruction_measurement.finish()
        selected_start_cursor = selected_node_ids[0] if selected_node_ids else None
        selected_end_cursor = selected_node_ids[-1] if selected_node_ids else None
        _record_reevaluation_action(paths, status="STARTED", now_unix_s=now_unix_s)
        _log_reevaluation_start_block(
            active_model=active_model,
            tree_generation=tree_generation,
            snapshot_path=snapshot_log_path or str(snapshot_path),
            max_nodes_per_patch=max_nodes_per_patch,
            selected_rows=len(selected_node_ids),
            total_rows=total_node_count,
        )

        log_pipeline_memory(
            stage="reevaluation",
            generation=tree_generation,
            event="before_patch_rows_build",
            rows=len(selected_node_ids),
        )
        inference_measurement = StageMeasurement(cuda_device="auto")
        active_model_evaluator = None
        patch_rows_start_unix_s = time.time()
        if evaluator is not None:
            if isinstance(evaluator, MorpionWindowNodeReevaluationEvaluator):
                if snapshot is not None:
                    nodes_by_id = {node.node_id: node for node in snapshot.nodes}
                    selected_nodes = tuple(
                        nodes_by_id[node_id] for node_id in selected_node_ids
                    )
                patch_rows = tuple(evaluator.evaluate_node_window(selected_nodes))
            else:
                assert snapshot is not None
                patch_rows = tuple(
                    evaluator.evaluate_patch_rows(snapshot, selected_node_ids)
                )
        elif use_snapshot_value_fallback:
            patch_rows = (
                node_values_to_patch_rows(selected_nodes)
                if view is not None
                else snapshot_values_to_patch_rows(
                    cast("TrainingTreeSnapshot", snapshot), selected_node_ids
                )
            )
        else:
            active_model_evaluator = build_active_model_reevaluation_evaluator(
                paths=paths,
                active_model=active_model,
                captured_state=captured_state,
            )
            active_model_evaluator.numeric_policy = numeric_policy
            if queue_plan is not None:
                from .prediction_ema import inference_identity
                from .reevaluation_prediction_cache import PredictionCache

                assert captured_state is not None
                settings = queue.policy(captured_state)
                assert settings is not None
                active_model_evaluator.reuse_loaded_model = True
                loaded = active_model_evaluator.resolved_evaluator()
                model_path = active_model_evaluator.sealed_model_bundle_path
                assert model_path is not None
                active_model_evaluator.observation_identity = (
                    inference_identity(loaded, model_path) + ":" + numeric_policy
                )
                cache = PredictionCache(
                    paths.pipeline_dir / "reevaluation_predictions.sqlite3",
                    max_bytes=settings["prediction_cache_bytes"],
                )
                # Commit before publication, not at the outer reader-stack exit.
                with cache.batch(
                    observation=active_model_evaluator.observation_identity,
                    allow_recompute=active_model_evaluator.can_recompute_predictions(),
                ):
                    active_model_evaluator.prediction_cache = cache
                    patch_rows = active_model_evaluator.evaluate_node_window(
                        selected_nodes
                    )
                active_model_evaluator.prediction_cache = None
            elif view is not None:
                patch_rows = active_model_evaluator.evaluate_node_window(selected_nodes)
            else:
                assert snapshot is not None
                patch_rows = active_model_evaluator.evaluate_patch_rows(
                    snapshot, selected_node_ids
                )
        log_pipeline_memory(
            stage="reevaluation",
            generation=tree_generation,
            event="after_patch_rows_build",
            rows=len(patch_rows),
        )
        inference_observation = inference_measurement.finish()
        patch_rows_elapsed_s = max(time.time() - patch_rows_start_unix_s, 0.0)
        rows_per_s = (
            len(patch_rows) / patch_rows_elapsed_s
            if patch_rows_elapsed_s > 0.0
            else 0.0
        )
        LOGGER.info(
            "[reevaluation-progress] %s",
            _format_log_fields(
                generation=active_model.generation,
                evaluator=active_model.evaluator_name,
                rows=f"{len(patch_rows)}/{len(selected_node_ids)}",
                percent=100.0 if selected_node_ids else 0.0,
                elapsed=f"{patch_rows_elapsed_s:.1f}s",
                rows_per_s=f"{rows_per_s:.1f}",
            ),
        )

        if queue_plan is None and paths.pipeline_reevaluation_patch_path.exists():
            pending_patch_path = _relative_to_work_dir(
                paths,
                paths.pipeline_reevaluation_patch_path,
            )
            LOGGER.info(
                "[reevaluation-cycle] %s",
                _format_log_fields(
                    status="BLOCKED",
                    reason="pending_patch_exists",
                    active_model=active_model.evaluator_name,
                    source_generation=active_model.generation,
                    latest_generation=tree_generation,
                    pending_patch=pending_patch_path,
                    action="waiting_for_growth_to_consume_patch",
                ),
            )
            log_pipeline_memory(
                stage="reevaluation",
                generation=tree_generation,
                event="done",
                rows=0,
                reason="pending_patch_exists",
            )
            return MorpionReevaluationWorkerResult(
                patch_written=False,
                reason="pending_patch_exists",
                patch_id=None,
                num_rows=0,
                evaluator_generation=active_model.generation,
                evaluator_name=active_model.evaluator_name,
                start_cursor=None,
                end_cursor=None,
                completed_full_pass_count=None,
                tree_generation=tree_generation,
                pending_patch_path=pending_patch_path,
                model_bundle_path=active_model.model_bundle_path,
            )

        resolved_now_unix_s = time.time() if now_unix_s is None else now_unix_s
        timestamp_utc = timestamp_utc_from_unix_s(resolved_now_unix_s)
        resolved_patch_id = str(uuid.uuid4()) if patch_id is None else patch_id
        patch_write_started = time.perf_counter()
        patch = MorpionReevaluationPatch(
            patch_id=resolved_patch_id,
            created_at_utc=timestamp_utc,
            evaluator_generation=active_model.generation,
            evaluator_name=active_model.evaluator_name,
            model_bundle_path=active_model.model_bundle_path,
            rows=patch_rows,
            tree_generation=tree_generation,
            start_cursor=selected_start_cursor,
            end_cursor=selected_end_cursor,
            metadata={
                "completed_full_pass": completed_full_pass,
                "max_nodes_per_patch": max_nodes_per_patch,
                "next_node_cursor": next_node_cursor,
                "source": "reevaluation_worker",
            },
        )
        if committed_source is not None:
            patch = replace(
                patch,
                metadata={**patch.metadata, "scientific_publication": committed_source},
            )
        next_completed_full_pass_count = completed_full_pass_count + int(
            completed_full_pass
        )
        next_cursor = MorpionReevaluationCursor(
            evaluator_generation=active_model.generation,
            evaluator_name=active_model.evaluator_name,
            model_bundle_path=active_model.model_bundle_path,
            next_node_cursor=next_node_cursor,
            updated_at_utc=timestamp_utc,
            tree_generation=tree_generation,
            completed_full_pass_count=next_completed_full_pass_count,
            last_patch_id=patch.patch_id,
            metadata={
                "source": "reevaluation_worker",
                **({"rolling_source": captured_source} if rolling else {}),
            },
        )
        if captured is not None:
            assert captured_source is not None and captured_model is not None
            patch = proposal_patch(
                patch, captured, captured_source, captured_model, next_cursor
            )
        if view is not None and view.format_version == 2:
            view.validate_source_identity()
        validate_manifest_publication(paths.work_dir, manifest)
        publication_state = None
        publication_wait_started = time.perf_counter()
        publication_acquired = publication_wait_started
        with ExitStack() as publication_stack:
            if captured is not None:
                # Inference stays outside ownership. Recheck the captured proposal
                # and publish under the same lease used by Growth commits.
                try:
                    publication_stack.enter_context(
                        growth_receipt_ownership(paths, wait=True)
                    )
                except GrowthOwnershipBlockingIOError:
                    # Only pre-ownership contention can discard this job. No
                    # proposal/cursor is visible; ExitStacks release source pins
                    # before the next ordinary job rereads model/source authority.
                    LOGGER.info(
                        "[reevaluation-cycle] status=DISCARDED reason=ownership_contended"
                    )
                    persist_stage_measurement(
                        paths.work_dir,
                        tree_generation,
                        "reevaluation.discarded",
                        stage_measurement.finish(
                            reason="ownership_contended",
                            evaluator_name=active_model.evaluator_name,
                            model_generation=active_model.generation,
                            rows_computed=len(patch.rows),
                            patch_written=False,
                            inference_window=inference_observation,
                        ),
                    )
                    return MorpionReevaluationWorkerResult(
                        patch_written=False,
                        reason="ownership_contended",
                        patch_id=None,
                        num_rows=0,
                        evaluator_generation=active_model.generation,
                        evaluator_name=active_model.evaluator_name,
                        start_cursor=None,
                        end_cursor=None,
                        completed_full_pass_count=None,
                        tree_generation=tree_generation,
                        model_bundle_path=active_model.model_bundle_path,
                    )
                publication_acquired = time.perf_counter()
                publication_state = load_bootstrap_run_state(paths.run_state_path)
                if queue_plan is None:
                    validate_proposal(publication_state, patch, work_dir=paths.work_dir)
                # Queue publication validates its latest speculative tail below,
                # under this same lease. Do not rebuild its reader twice here.
                publication_model = current_model_identity(paths)
                if publication_model != captured_model:
                    raise_for_committed_activation(
                        paths, captured_state, publication_state, boundary="publication"
                    )
                require(
                    publication_model == captured_model,
                    "Model changed during proposal computation.",
                )
                if "evaluator_contract" in publication_state.metadata.get(
                    PUBLICATION_KEY, {}
                ):
                    from .generation_publication_io import sync_artifact

                    # Adopt an observed post-replace head before publishing work
                    # derived from it, including after the previous owner died.
                    sync_artifact(paths.run_state_path, paths.work_dir)
            if queue_plan is None:
                published = _save_reevaluation_patch_exclusive(
                    patch, paths.pipeline_reevaluation_patch_path
                )
            else:
                assert publication_state is not None
                published = queue.publish(paths, publication_state, patch, reader=view)
        publication_finished = time.perf_counter()
        if not published:
            pending_patch_path = _relative_to_work_dir(
                paths,
                paths.pipeline_reevaluation_patch_path,
            )
            LOGGER.info(
                "[reevaluation-cycle] %s",
                _format_log_fields(
                    status="BLOCKED",
                    reason="pending_patch_exists",
                    active_model=active_model.evaluator_name,
                    source_generation=active_model.generation,
                    latest_generation=tree_generation,
                    pending_patch=pending_patch_path,
                    action="waiting_for_growth_to_consume_patch",
                ),
            )
            log_pipeline_memory(
                stage="reevaluation",
                generation=tree_generation,
                event="done",
                rows=0,
                reason="pending_patch_exists",
            )
            return MorpionReevaluationWorkerResult(
                patch_written=False,
                reason="pending_patch_exists",
                patch_id=None,
                num_rows=0,
                evaluator_generation=active_model.generation,
                evaluator_name=active_model.evaluator_name,
                start_cursor=None,
                end_cursor=None,
                completed_full_pass_count=None,
                tree_generation=tree_generation,
                pending_patch_path=pending_patch_path,
                model_bundle_path=active_model.model_bundle_path,
            )

        patch_build_write_s = time.perf_counter() - patch_write_started
        LOGGER.info(
            "[reevaluation-patch] create_done patch_id=%s rows=%s direct_updates=%s tree_generation=%s start_cursor=%s end_cursor=%s",
            patch.patch_id,
            len(patch.rows),
            len(patch.rows),
            _metric_value(patch.tree_generation),
            _metric_value(patch.start_cursor),
            _metric_value(patch.end_cursor),
        )
        patch_output_path = _relative_to_work_dir(
            paths,
            (
                paths.pipeline_reevaluation_patch_path
                if queue_plan is None
                else queue.directory(paths) / f"{patch.patch_id}.json"
            ),
        )
        LOGGER.info(
            "[reevaluation-patch] %s",
            _format_log_fields(
                status="WRITTEN",
                generation=patch.evaluator_generation,
                evaluator=patch.evaluator_name,
                rows=len(patch.rows),
                output=patch_output_path,
                patch_id=patch.patch_id,
            ),
        )
        LOGGER.info(
            "[reevaluation-cycle] %s",
            _format_log_fields(
                generation=patch.evaluator_generation,
                evaluator=patch.evaluator_name,
                status="PATCH_WRITTEN",
                rows=len(patch.rows),
                output=patch_output_path,
                latest_tree_generation=tree_generation,
            ),
        )
        _record_reevaluation_action(
            paths,
            status="PATCH_WRITTEN",
            now_unix_s=now_unix_s,
        )

        cursor_measurement = StageMeasurement()
        if captured is None:
            save_reevaluation_cursor(
                next_cursor, paths.pipeline_reevaluation_cursor_path
            )
        cursor_observation = cursor_measurement.finish()
        log_pipeline_memory(
            stage="reevaluation",
            generation=tree_generation,
            event="done",
            rows=len(patch.rows),
            reader_mode=reader_mode,
        )

        persist_stage_measurement(
            paths.work_dir,
            tree_generation,
            "reevaluation",
            stage_measurement.finish(
                model_generation=active_model.generation,
                evaluator_name=active_model.evaluator_name,
                patch_id=patch.patch_id,
                rows_requested=len(selected_node_ids),
                rows_reevaluated=len(patch.rows),
                node_count=total_node_count,
                reader_mode=reader_mode,
                reader_fallback_reason=fallback_reason,
                reader_initialization=reader_observation,
                sorted_id_selection=selection_observation,
                selected_node_reconstruction=reconstruction_observation,
                cursor_publication=cursor_observation,
                nodes_per_s=rows_per_s,
                inference_window=inference_observation,
                model_inference_s=getattr(
                    active_model_evaluator or evaluator, "last_inference_s", None
                ),
                model_load_s=getattr(
                    active_model_evaluator or evaluator, "last_model_load_s", None
                ),
                patch_rows_build_s=patch_rows_elapsed_s,
                patch_build_write_s=patch_build_write_s,
                publication_lock_wait_s=publication_acquired - publication_wait_started,
                publication_lock_held_s=publication_finished - publication_acquired,
                start_cursor=selected_start_cursor,
                end_cursor=selected_end_cursor,
                next_node_cursor=next_node_cursor,
                completed_full_pass_count=next_completed_full_pass_count,
            ),
        )
        return MorpionReevaluationWorkerResult(
            patch_written=True,
            reason=None,
            patch_id=patch.patch_id,
            num_rows=len(patch.rows),
            evaluator_generation=patch.evaluator_generation,
            evaluator_name=patch.evaluator_name,
            start_cursor=patch.start_cursor,
            end_cursor=patch.end_cursor,
            completed_full_pass_count=next_completed_full_pass_count,
            tree_generation=tree_generation,
            pending_patch_path=patch_output_path,
            model_bundle_path=patch.model_bundle_path,
        )


__all__ = [
    "MorpionActiveModelNodeReevaluationEvaluator",
    "MorpionNodeReevaluationEvaluator",
    "MorpionReevaluationWorkerResult",
    "MorpionWindowNodeReevaluationEvaluator",
    "build_active_model_reevaluation_evaluator",
    "cursor_matches_active_model",
    "resolve_latest_reevaluation_tree_snapshot",
    "run_morpion_reevaluation_worker_once",
    "select_reevaluation_node_window",
    "snapshot_values_to_patch_rows",
]


@observed_job("reevaluation")
def run_live_reevaluation(
    args: MorpionBootstrapArgs,
    paths: MorpionBootstrapPaths,
    incarnation: str,
    identity: dict[str, Any],
    *,
    max_nodes_per_patch: int = 10_000,
) -> bool:
    """Produce one existing rolling queue packet from accepted compact live input.

    This publishes a proposal only. Growth remains the sole owner of native
    application, EMA, accepted cursor advancement and exact-byte acknowledgement.
    Producer ownership precedes publication ownership as in the ordinary worker.
    """
    from . import live_state
    from . import reevaluation_queue as queue
    from .continuous_contract import Source
    from .execution_profile import require_args_profile
    from .generation_publication_io import artifact_digest, committed_evaluator
    from .live_source import read_source, record_at
    from .prediction_ema import inference_identity
    from .reevaluation_prediction_cache import PredictionCache
    from .reevaluation_reader_source import LIVE_INPUT, live_node_window
    from .reevaluation_transaction import rolling_source_generation

    require(max_nodes_per_patch > 0, "Live Reevaluation requires positive capacity.")
    # The existing lock also fences activation; never invert it with Growth.
    with queue.producer_ownership(paths, enabled=True):
        with growth_receipt_ownership(paths, admission=True):
            root = live_state.read_owned(paths, incarnation)
            worker = root["workers"]["reevaluation"]
            require(
                worker["identity"] == identity, "Reevaluation worker identity changed."
            )
            require(
                worker["job"] is None, "Reevaluation worker already has a live job."
            )
            if root["phase"] != "RUNNING":
                return False
            state = live_state.scientific_state(root)
            require_args_profile(args, stage="reevaluation", state=state)
            from chipiron.bootstrap.observation import count, event

            from .continuous_contract import Comparison
            from .promotion import verified

            # Comparison publication and this check share publication ownership.
            # Producer ownership spans the entire admitted batch: earlier work
            # finishes; a later job cannot refill the old-model drain indefinitely.
            promotion = verified(paths, state)
            if promotion is not None:
                comparison = promotion[1].payload
                assert isinstance(comparison, Comparison)
                if comparison.decision == "promote":
                    count("promotion.reevaluation_admission_closed")
                    event(
                        "promotion.reevaluation_wait",
                        reservation=comparison.reservation_id,
                        generation=state.generation,
                        cycle=state.cycle_index,
                    )
                    return False
            settings = queue.policy(state)
            require(
                settings is not None,
                "Live Reevaluation requires recorded rolling queue.",
            )
            assert settings is not None
            current = queue.plan(paths, state)
            if current.reason is not None:
                return False
            captured_state = queue.virtual_state(state, current)
            captured = transaction_state(captured_state)
            assert captured is not None
            require(
                captured["schema_version"] == 3,
                "Live Reevaluation requires rolling traversal.",
            )
            frozen = rolling_source_generation(captured_state)
            previous = (
                None
                if captured["accepted_cursor"] is None
                else complete_cursor(captured["accepted_cursor"])
            )
            if previous is not None:
                require(
                    previous.tree_generation is not None,
                    "Missing accepted live cursor generation.",
                )
                assert previous.tree_generation is not None
            generation = frozen
            if generation is None:
                for record in reversed(
                    state.metadata[live_state.KEY].get("sources", [])
                ):
                    candidate = Source.from_metadata(record["source"])
                    if (
                        previous is not None
                        and previous.tree_generation is not None
                        and candidate.generation <= previous.tree_generation
                    ):
                        break
                    read_source(paths, state, candidate)
                    generation = candidate.generation
                    break
            if generation is None:
                return False
            from .live_source import input_reference

            selected_source = Source.from_metadata(
                record_at(state, generation)["source"]
            )
            if input_reference(paths, state, selected_source, LIVE_INPUT) is None:
                require(
                    frozen is None,
                    "Frozen Reevaluation source lost its accepted input.",
                )
                live_state.request_input_owned(
                    paths,
                    incarnation,
                    "reevaluation",
                    identity,
                    selected_source,
                    LIVE_INPUT,
                )
                return False
            if not log_available_ram_guard(
                stage="reevaluation",
                generation=generation,
                action="live_node_window",
                required_mb=args.min_available_ram_mb,
            ):
                return False
            model, physical_model = committed_evaluator(paths.work_dir, state)
            require(
                model is not None and physical_model is not None,
                "Missing live active model.",
            )
            assert model is not None and physical_model is not None
            source = source_identity(state, generation, require_payload=True)
            start = (
                None
                if frozen is None or previous is None
                else previous.next_node_cursor
            )
            maximum = min(max_nodes_per_patch, settings["chunk_rows"])
            job_id = uuid.uuid4().hex
            root = live_state.admit_owned(
                paths, incarnation, "reevaluation", identity, job_id
            )
            deadline = live_state.acceptance_deadline(root)
        # Authentication and streamed finite selection retain only this window.
        nodes, continuation, finished = live_node_window(
            paths, captured_state, generation, start, maximum
        )
        require(bool(nodes), "Live Reevaluation inventory is empty.")
        require(
            artifact_digest(physical_model) == model["sha256"],
            "Live Reevaluation model bytes changed.",
        )
        evaluator = MorpionActiveModelNodeReevaluationEvaluator(
            model_bundle_path=paths.work_dir / model["path"],
            sealed_model_bundle_path=physical_model,
            numeric_policy=GROWTH_NUMERIC_POLICY,
            reuse_loaded_model=True,
        )
        loaded = evaluator.resolved_evaluator()
        evaluator.observation_identity = (
            inference_identity(loaded, physical_model) + ":" + GROWTH_NUMERIC_POLICY
        )
        cache = PredictionCache(
            paths.pipeline_dir / "reevaluation_predictions.sqlite3",
            max_bytes=settings["prediction_cache_bytes"],
        )
        with cache.batch(
            observation=evaluator.observation_identity,
            allow_recompute=evaluator.can_recompute_predictions(),
        ):
            evaluator.prediction_cache = cache
            rows = evaluator.evaluate_node_window(nodes)
        evaluator.prediction_cache = None
        timestamp = timestamp_utc_from_unix_s(time.time())
        patch = MorpionReevaluationPatch(
            patch_id=uuid.uuid4().hex,
            created_at_utc=timestamp,
            evaluator_generation=model["generation"],
            evaluator_name=model["name"],
            model_bundle_path=model["path"],
            rows=rows,
            tree_generation=generation,
            start_cursor=nodes[0].node_id,
            end_cursor=nodes[-1].node_id,
            metadata={
                "completed_full_pass": finished,
                "max_nodes_per_patch": maximum,
                "next_node_cursor": continuation,
                "source": "reevaluation_worker",
            },
        )
        cursor = MorpionReevaluationCursor(
            evaluator_generation=model["generation"],
            evaluator_name=model["name"],
            model_bundle_path=model["path"],
            next_node_cursor=continuation,
            updated_at_utc=timestamp,
            tree_generation=generation,
            completed_full_pass_count=(
                0 if previous is None else previous.completed_full_pass_count
            )
            + int(finished),
            last_patch_id=patch.patch_id,
            metadata={"source": "reevaluation_worker", "rolling_source": source},
        )
        patch = proposal_patch(patch, captured, source, model, cursor)
        with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
            root = live_state.read_owned(paths, incarnation)
            require(
                time.monotonic() < live_state.acceptance_deadline(root),
                "Live Reevaluation publication allowance exhausted.",
            )
            state = live_state.scientific_state(root)
            current_model, physical = committed_evaluator(paths.work_dir, state)
            require(
                current_model == model
                and physical == physical_model
                and artifact_digest(physical_model) == model["sha256"],
                "Live active model changed during Reevaluation.",
            )
            published = queue.publish(paths, state, patch)
            live_state.finish_job_owned(
                paths, incarnation, "reevaluation", identity, job_id
            )
        return published
