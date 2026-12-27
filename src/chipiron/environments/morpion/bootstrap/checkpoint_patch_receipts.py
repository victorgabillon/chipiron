"""Opt-in checkpoint-bound patch consumption; run state is the only commit record.

One Growth owner serializes restore, commit and acknowledgement. The
create-only producer may run independently. Atomic protocol receipts bind the
accepted cursor to this commit; legacy receipts retain their old cursor barrier.
"""

import hashlib
import json
import os
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .accepted_growth_runtime import active_growth_runtime
from .cycle_timing import timestamp_utc_from_unix_s
from .derived.provenance import PROVENANCE_NAME, atomic_json, inside, sync_checkpoint
from .generation_publication import DurableGenerationPublication
from .generation_publication_io import (
    PUBLICATION_KEY,
    artifact_stat_identity,
    committed_evaluator,
    publication_records,
    require_growth_source,
)
from .generation_publication_io import (
    growth_receipt_ownership as _growth_receipt_ownership,
)
from .pipeline_artifacts import (
    DISCOVERY_METADATA_KEY,
    MissingMorpionPipelineArtifactError,
    MorpionPipelineGenerationManifest,
    MorpionReevaluationPatch,
    load_pipeline_active_model,
    load_pipeline_manifest,
    load_reevaluation_cursor,
    pipeline_manifest_to_dict,
    reevaluation_patch_from_dict,
)
from .reevaluation_patch_consumer import (
    MorpionReevaluationPatchConsumptionResult,
    apply_pending_reevaluation_patch_to_runner,
)
from .reevaluation_transaction import (
    TRANSACTION_KEY,
    cursor_digest,
    transaction_state,
    validate_proposal,
)
from .run_state import load_bootstrap_run_state, save_bootstrap_run_state
from .runtime_capabilities import (
    ActivationDrainRuntime,
    CheckpointWriter,
    ClosedScientificExportRuntime,
    ReevaluationPatchRuntime,
    RuntimeDiscard,
    ScientificTrainingExportRuntime,
    supports_runtime_capability,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from contextlib import AbstractContextManager

    from .bootstrap_args import MorpionBootstrapArgs
    from .bootstrap_paths import MorpionBootstrapPaths
    from .control import MorpionBootstrapEffectiveRuntimeConfig
    from .ordinary_growth import OrdinaryGrowthUpdate
    from .run_state import MorpionBootstrapRunState
    from .runtime.runner import AnemoneMorpionSearchRunner

RECEIPTS_METADATA_KEY = "checkpoint_bound_reevaluation_v1"


class CheckpointPatchReceiptError(ValueError):
    """Ambiguous identity or unsupported activation must preserve the mailbox."""

    @classmethod
    def malformed_fields(cls) -> CheckpointPatchReceiptError:
        """Return a schema error preserving the original parsing exception."""
        return cls("Malformed checkpoint receipt fields.")


def _require(condition: bool, message: str) -> None:
    """Fail closed rather than inferring missing transaction evidence."""
    if not condition:
        raise CheckpointPatchReceiptError(message)


def sync_directory(path: Path) -> None:
    """Persist a namespace operation on the supported local POSIX filesystem."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def growth_receipt_ownership(
    paths: MorpionBootstrapPaths,
) -> AbstractContextManager[None]:
    """Preserve PR #79's public ownership API and the same stable lock inode."""
    return _growth_receipt_ownership(paths)


def artifact_sha256(path: Path) -> str:
    """Hash exact file bytes or a sorted directory inventory without loading states."""
    _require(not path.is_symlink(), f"Symlinked transaction artifact: {path}")
    if path.is_file():
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    _require(path.is_dir(), f"Missing transaction artifact: {path}")
    entries = sorted(path.rglob("*"))
    _require(
        not any(p.is_symlink() for p in entries), f"Symlinked artifact tree: {path}"
    )
    files = [p for p in entries if p.is_file()]
    _require(bool(files), f"Empty transaction artifact: {path}")
    inventory = [
        [p.relative_to(path).as_posix(), p.stat().st_size, artifact_sha256(p)]
        for p in files
    ]
    return hashlib.sha256(
        json.dumps(inventory, separators=(",", ":")).encode()
    ).hexdigest()


def current_model_identity(paths: MorpionBootstrapPaths) -> dict[str, Any]:
    """Share the exact bundle and active-model identity between producer and consumer."""
    if paths.run_state_path.exists():
        state = load_bootstrap_run_state(paths.run_state_path)
        if "evaluator_contract" in state.metadata.get(PUBLICATION_KEY, {}):
            model, _ = committed_evaluator(paths.work_dir, state)
            _require(model is not None, "Missing committed active model.")
            assert model is not None
            return model
    active = load_pipeline_active_model(paths.pipeline_active_model_path)
    bundle = inside(paths.work_dir, active.model_bundle_path)
    return {
        "generation": active.generation,
        "name": active.evaluator_name,
        "path": active.model_bundle_path,
        "sha256": artifact_sha256(bundle),
        "source": active.source,
        "source_generation": active.source_generation,
        "local_trained_generation": active.local_trained_generation,
    }


@dataclass(frozen=True)
class PendingPatch:
    """The exact validated bytes observed once, before any runtime mutation."""

    patch: MorpionReevaluationPatch
    content_sha256: str


def observe_pending_patch(path: Path) -> PendingPatch | None:
    """Read one immutable publication, rejecting an in-place mutation during capture."""
    try:
        with path.open("rb") as handle:
            before = os.fstat(handle.fileno())
            contents = handle.read()
            after = os.fstat(handle.fileno())
    except FileNotFoundError:
        return None
    _require(
        (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        == (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
        "Pending patch changed during observation.",
    )
    return PendingPatch(
        reevaluation_patch_from_dict(json.loads(contents)),
        hashlib.sha256(contents).hexdigest(),
    )


@dataclass(frozen=True)
class CheckpointPatchReceipt:
    """Application evidence stored inside the same run-state checkpoint commit."""

    patch_id: str
    content_sha256: str
    tree_generation: int
    evaluator_generation: int
    evaluator_name: str
    model_bundle_path: str
    model_sha256: str
    checkpoint_path: str
    checkpoint_sha256: str
    committed_generation: int
    rows_requested: int
    rows_applied: int
    blend_alpha: float
    accepted_cursor_sha256: str | None = None

    def __post_init__(self) -> None:
        """Validate recovery evidence instead of accepting default scientific values."""
        for value in [self.content_sha256, self.model_sha256, self.checkpoint_sha256]:
            _require(
                isinstance(value, str)
                and len(value) == 64
                and all(c in "0123456789abcdef" for c in value),
                "Malformed receipt content identity.",
            )
        if self.accepted_cursor_sha256 is not None:
            _require(
                isinstance(self.accepted_cursor_sha256, str)
                and len(self.accepted_cursor_sha256) == 64
                and all(c in "0123456789abcdef" for c in self.accepted_cursor_sha256),
                "Malformed receipt cursor identity.",
            )
        for count in [
            self.tree_generation,
            self.evaluator_generation,
            self.committed_generation,
            self.rows_requested,
            self.rows_applied,
        ]:
            _require(
                isinstance(count, int) and not isinstance(count, bool) and count >= 0,
                "Malformed receipt count/generation.",
            )
        _require(
            self.rows_applied <= self.rows_requested,
            "Invalid receipt application count.",
        )
        _require(
            self.tree_generation < self.committed_generation,
            "Invalid receipt source generation.",
        )
        _require(
            all(
                isinstance(v, str) and bool(v)
                for v in [
                    self.patch_id,
                    self.evaluator_name,
                    self.model_bundle_path,
                    self.checkpoint_path,
                ]
            ),
            "Malformed receipt identity.",
        )
        _require(
            isinstance(self.blend_alpha, (int, float))
            and not isinstance(self.blend_alpha, bool)
            and 0 <= self.blend_alpha <= 1,
            "Malformed receipt blend alpha.",
        )


def receipt_ledger(
    state: MorpionBootstrapRunState,
) -> dict[str, CheckpointPatchReceipt]:
    """Parse the cumulative receipt ledger carried by the committed checkpoint head."""
    data = state.metadata.get(RECEIPTS_METADATA_KEY)
    _require(
        isinstance(data, dict)
        and isinstance(data.get("schema_version"), int)
        and not isinstance(data["schema_version"], bool)
        and data["schema_version"] in (1, 2),
        "Missing or unsupported checkpoint receipt protocol.",
    )
    assert isinstance(data, dict)
    transaction = transaction_state(state)
    _require(
        (data["schema_version"] == 2) == (transaction is not None),
        "Receipt/cursor protocol mismatch.",
    )
    raw_receipts = data.get("receipts")
    _require(isinstance(raw_receipts, list), "Malformed receipt ledger.")
    assert isinstance(raw_receipts, list)
    ledger: dict[str, CheckpointPatchReceipt] = {}
    for value in raw_receipts:
        _require(isinstance(value, dict), "Malformed checkpoint receipt.")
        try:
            receipt = CheckpointPatchReceipt(**value)
        except TypeError as exc:
            raise CheckpointPatchReceiptError.malformed_fields() from exc
        _require(receipt.patch_id not in ledger, "Duplicate receipt ID in run state.")
        _require(
            receipt.committed_generation <= state.generation,
            "Receipt is ahead of checkpoint.",
        )
        _require(
            (receipt.accepted_cursor_sha256 is not None) == (transaction is not None),
            "Missing or unexpected committed cursor evidence.",
        )
        ledger[receipt.patch_id] = receipt
    if transaction is not None:
        cursor = transaction["accepted_cursor"]
        _require(
            (cursor is None) == (not ledger),
            "Committed receipts require an accepted cursor.",
        )
        if ledger:
            latest = max(ledger.values(), key=lambda r: r.committed_generation)
            _require(
                cursor["last_patch_id"] == latest.patch_id
                and cursor_digest(cursor) == latest.accepted_cursor_sha256,
                "Accepted cursor differs from the latest committed receipt.",
            )
    return ledger


def _discovery_metadata(state: MorpionBootstrapRunState) -> dict[str, object]:
    """Project one committed reference, retaining diagnostics but no history ledgers."""
    metadata = dict(state.metadata)
    metadata.pop(
        TRANSACTION_KEY, None
    )  # Continuation is authoritative only in run_state.
    metadata.pop("fenced_dataset", None)
    metadata.pop("durable_training", None)
    metadata.pop("continuous_pipeline_v1", None)
    publication = metadata.pop(PUBLICATION_KEY, None)
    receipts = metadata.pop(RECEIPTS_METADATA_KEY)
    metadata[DISCOVERY_METADATA_KEY] = {
        "schema_version": 2,
        "generation": state.generation,
        "publication": None
        if publication is None
        else {
            k: v
            for k, v in publication["generations"][-1].items()
            if k
            not in {
                "accepted_dataset",
                "accepted_training",
                "continuous_admissions",
                "continuous_dispositions",
                "continuous_ready",
                "continuous_consumed",
                "continuous_retirement",
            }
        },
        "checkpoint": {
            "path": state.latest_runtime_checkpoint_path,
            "sha256": receipts["checkpoint_sha256"],
        }
        if publication is None
        else None,
    }
    return metadata


class GrowthPatchReceiptSession:
    """One locked Growth owner; immutable checkpoints and run-state receipts only."""

    def __init__(
        self,
        paths: MorpionBootstrapPaths,
        runner: object,
        *,
        durable_generation_publication: bool = False,
        scientific_v2_producer: Mapping[str, str] | None = None,
        closed_scientific_snapshot: bool = False,
    ) -> None:
        """Create volatile transaction context; this is never a recovery authority."""
        _require(
            scientific_v2_producer is None or durable_generation_publication,
            "Scientific v2 requires durable publication.",
        )
        self.paths = paths
        self.runner = runner
        self.pending: PendingPatch | None = None
        self.model: dict[str, Any] | None = None
        self.runtime_model: dict[str, Any] | None = None
        self.applied_count: int | None = None
        self.blend_alpha = 1.0
        self.attempt_id = uuid.uuid4().hex
        self.publication = (
            DurableGenerationPublication(
                paths,
                scientific_v2_producer=scientific_v2_producer,
                closed_scientific_snapshot=closed_scientific_snapshot,
            )
            if durable_generation_publication
            else None
        )
        self.frozen_model_path: Path | None = None
        self._prepared_metadata: dict[str, Any] | None = None
        self._prepared_result: MorpionBootstrapRunState | None = None
        self._prepared_artifacts: dict[Path, dict[str, tuple[int, ...]]] = {}
        self._retained_drain: MorpionBootstrapRunState | None = None
        self._runtime_cache = (
            active_growth_runtime() if closed_scientific_snapshot else None
        )

    def begin_cycle(self, model_bundle_path: str | Path | None) -> bool:
        """Admit an accepted graph or require cold restore; reset attempt state only."""
        retained = False
        if self._runtime_cache is None:
            self.discard_runtime()
        else:
            assert self.publication is not None and self.publication.state is not None
            retained = self._runtime_cache.begin(
                self.paths,
                cast("AnemoneMorpionSearchRunner", self.runner),
                self.publication.state,
            )
        self._begin_cycle(model_bundle_path)
        return retained

    def continue_activation_drain(self, state: MorpionBootstrapRunState) -> bool:
        """Consume exactly the successful drain retained by this session, once."""
        if self._retained_drain is None:
            return False
        from .continuous_publication import validate_growth_authority
        from .ordinary_growth import validate_worker_progress

        latest = load_bootstrap_run_state(self.paths.run_state_path)
        # Dataset/Training may advance their metadata while the same graph stays
        # owned. Reuse the normal source rules instead of rejecting valid workers.
        validate_worker_progress(self.paths, state, latest)
        validate_growth_authority(self.paths, state, latest)
        _require(
            state == self._retained_drain
            and self.publication is not None
            and self.publication.state == state
            and self.current_model() == self.runtime_model,
            "Retained drain no longer matches the accepted head or evaluator.",
        )
        self._retained_drain = None
        self._begin_cycle(None)
        return True

    def _begin_cycle(self, model_bundle_path: str | Path | None) -> None:
        """Reset attempt-local receipts without changing a retained native graph."""
        self.pending = None
        self._prepared_metadata = None
        self._prepared_result = None
        self._prepared_artifacts.clear()
        self.model = None
        self.applied_count = None
        self.attempt_id = uuid.uuid4().hex
        if self.publication is not None and self.publication.version in (2, 3):
            self.runtime_model, _ = committed_evaluator(
                self.paths.work_dir,
                self.publication.state
                if self.publication.state is not None
                else load_bootstrap_run_state(self.paths.run_state_path),
            )
        else:
            self.runtime_model = (
                self.current_model() if model_bundle_path is not None else None
            )
            _require(
                (
                    self.runtime_model is None
                    and not self.paths.pipeline_active_model_path.exists()
                )
                or (
                    self.runtime_model is not None
                    and model_bundle_path is not None
                    and Path(model_bundle_path)
                    == inside(self.paths.work_dir, self.runtime_model["path"])
                ),
                "Selected runtime model differs from the active model identity.",
            )
        if self.publication is not None:
            self.frozen_model_path = self.publication.begin_cycle(self.runtime_model)

    def runtime_model_path(self, original: str | Path | None) -> str | Path | None:
        """Load frozen model bytes in publication mode; preserve original logical provenance."""
        return self.frozen_model_path if self.publication is not None else original

    def discard_runtime(self) -> None:
        """Do not retain partial or uncommitted values across restore boundaries."""
        self._retained_drain = None
        if (
            self._runtime_cache is not None
            and self._runtime_cache.runner is self.runner
        ):
            self._runtime_cache.close()
        runner = self.runner
        if not supports_runtime_capability(runner, RuntimeDiscard):
            message = "Receipt mode requires a cold-runtime discard hook."
            raise CheckpointPatchReceiptError(message)
        runner.discard_uncommitted_runtime()

    def finish_runtime(self, *, failed: bool) -> None:
        """Leave only positively accepted RAM alive when a job releases its leases."""
        if (
            failed
            or self._runtime_cache is None
            or self._runtime_cache.runner is not self.runner
            or self._runtime_cache.state is None
        ):
            self.discard_runtime()

    def sync_artifact(self, path: Path) -> None:
        """Sync payload and every new ancestor entry through the existing run root."""
        sync_checkpoint(path)
        parent = path.parent
        while parent != self.paths.work_dir:
            _require(
                parent.is_relative_to(self.paths.work_dir),
                "External transaction artifact.",
            )
            sync_directory(parent)
            parent = parent.parent
        sync_directory(self.paths.work_dir)

    def validate_state(self, state: MorpionBootstrapRunState) -> Path:
        """Never fall back to an older checkpoint while retaining newer receipts."""
        ledger = receipt_ledger(state)
        data = state.metadata[RECEIPTS_METADATA_KEY]
        _require(
            data.get("generation") == state.generation, "Run-state generation mismatch."
        )
        _require(
            data.get("checkpoint_path") == state.latest_runtime_checkpoint_path,
            "Run-state checkpoint identity mismatch.",
        )
        _require(
            isinstance(state.latest_runtime_checkpoint_path, str),
            "Missing committed checkpoint.",
        )
        assert state.latest_runtime_checkpoint_path is not None
        checkpoint = inside(self.paths.work_dir, state.latest_runtime_checkpoint_path)
        _require(
            artifact_sha256(checkpoint) == data.get("checkpoint_sha256"),
            "Committed checkpoint is missing, corrupt or changed.",
        )
        for receipt in ledger.values():
            if receipt.committed_generation == state.generation:
                _require(
                    (receipt.checkpoint_path, receipt.checkpoint_sha256)
                    == (
                        state.latest_runtime_checkpoint_path,
                        data["checkpoint_sha256"],
                    ),
                    "Head receipt does not identify the committed checkpoint.",
                )
        if self.publication is not None and PUBLICATION_KEY in state.metadata:
            self.publication.validate_state(state)
        return checkpoint

    def validate_options(self, args: MorpionBootstrapArgs) -> None:
        """Reject unsupported modes before modifying any configuration or baseline."""
        if self.publication is not None and self.publication.version in (2, 3):
            _require(
                args.training_export_mode == "sharded"
                and not args.growth_skip_training_export,
                "Scientific v2 publication requires a sharded export at every saved Growth generation.",
            )
            _require(
                supports_runtime_capability(
                    self.runner,
                    ClosedScientificExportRuntime
                    if self.publication.version == 3
                    else ScientificTrainingExportRuntime,
                ),
                "Runner has no explicit scientific v2 export adapter.",
            )
        _require(
            not (self.paths.work_dir / PROVENANCE_NAME).exists(),
            "Ordinary receipt activation cannot modify a derived workspace.",
        )
        _require(
            args.evaluator_update_policy == "future_only",
            "Receipt recovery requires future_only; restore reevaluation is not supported.",
        )
        _require(
            self.publication is not None
            or args.growth_skip_training_export
            or args.training_export_mode == "flat",
            "Activation blocked: additive sharded exports need independent immutable publication.",
        )
        _require(
            supports_runtime_capability(self.runner, CheckpointWriter),
            "Receipt mode requires checkpoint creation.",
        )
        _require(
            supports_runtime_capability(self.runner, RuntimeDiscard),
            "Receipt mode requires a cold-runtime discard hook.",
        )
        _require(
            supports_runtime_capability(self.runner, ReevaluationPatchRuntime),
            "Receipt mode requires reevaluation patch application.",
        )

    def validate_publication_version(self, state: MorpionBootstrapRunState) -> None:
        """Reject downgrade or implicit initialization before changing config or receipts."""
        data = state.metadata.get(PUBLICATION_KEY)
        expected = self.publication.version if self.publication is not None else None
        if data is not None:
            _require(
                isinstance(data, dict) and data.get("schema_version") == expected,
                "Explicit matching publication version required; downgrade refused.",
            )
        elif expected in (2, 3):
            _require(
                False,
                "Scientific v2 requires explicit initialization in a new isolated workspace.",
            )

    def export_scientific(self, generation: int) -> Path:
        """Invoke the v2 writer only in the selected private capsule attempt."""
        assert self.publication is not None and self.publication.producer is not None
        if self.publication.version == 3:
            from .generation_publication_io import private_generation_validation

            closed_runner = self.runner
            if not supports_runtime_capability(
                closed_runner, ClosedScientificExportRuntime
            ):
                message = "Runner has no scientific v2 export adapter."
                raise CheckpointPatchReceiptError(message)
            assert (
                self.publication.staging is not None
                and self.publication.state is not None
            )
            assert self.publication.state.latest_tree_snapshot_path is not None
            with private_generation_validation(self.publication.staging):
                result = closed_runner.export_closed_scientific_snapshot(
                    self.publication.staging / "scientific_snapshot",
                    generation=generation,
                    producer=self.publication.producer,
                    committed_source=inside(
                        self.paths.work_dir,
                        self.publication.state.latest_tree_snapshot_path,
                    ),
                    _validation_result=self.publication.closed_validation,
                    **(
                        {
                            "previous_producer": self.publication.activation[
                                "previous_producer"
                            ]
                        }
                        if self.publication.activation is not None
                        else {}
                    ),
                )
                _require(
                    isinstance(result, str | Path),
                    "Closed export adapter returned no path.",
                )
                assert isinstance(result, str | Path)
                return Path(result)
        scientific_runner = self.runner
        if not supports_runtime_capability(
            scientific_runner, ScientificTrainingExportRuntime
        ):
            message = "Runner has no scientific v2 export adapter."
            raise CheckpointPatchReceiptError(message)
        paths = self.export_paths(sharded=True)
        result = scientific_runner.export_scientific_training_snapshot(
            paths.sharded_tree_snapshot_dir,
            generation=generation,
            producer=self.publication.producer,
        )
        _require(
            isinstance(result, str | Path),
            "Scientific export adapter returned no path.",
        )
        assert isinstance(result, str | Path)
        return Path(result)

    def prepare(
        self, state: MorpionBootstrapRunState, args: MorpionBootstrapArgs
    ) -> MorpionBootstrapRunState:
        """Adopt only a quiescent explicit baseline; leave production activation gated."""
        self.validate_options(args)
        self.validate_publication_version(state)
        if (
            self._runtime_cache is None
            or self._runtime_cache.runner is not self.runner
            or self._runtime_cache.state is None
        ):
            self.discard_runtime()
        if RECEIPTS_METADATA_KEY not in state.metadata:
            _require(
                observe_pending_patch(self.paths.pipeline_reevaluation_patch_path)
                is None,
                "Activation requires a quiescent baseline without a legacy pending patch.",
            )
            _require(
                state.generation > 0
                and isinstance(state.latest_runtime_checkpoint_path, str),
                "Activation requires an existing committed checkpoint and run state.",
            )
            assert state.latest_runtime_checkpoint_path is not None
            checkpoint = inside(
                self.paths.work_dir, state.latest_runtime_checkpoint_path
            )
            self.sync_artifact(checkpoint)
            if state.latest_tree_snapshot_path is not None:
                self.sync_artifact(
                    inside(self.paths.work_dir, state.latest_tree_snapshot_path)
                )
            for manifest_path in self.paths.pipeline_dir.glob(
                "generation_*/manifest.json"
            ):
                _require(
                    load_pipeline_manifest(manifest_path).generation
                    <= state.generation,
                    "Activation found a generation ahead of the baseline; reconcile it first.",
                )
            metadata = dict(state.metadata)
            metadata[RECEIPTS_METADATA_KEY] = {
                "schema_version": 1,
                "generation": state.generation,
                "checkpoint_path": state.latest_runtime_checkpoint_path,
                "checkpoint_sha256": artifact_sha256(checkpoint),
                "receipts": [],
            }
            state = replace(state, metadata=metadata)
            save_bootstrap_run_state(state, self.paths.run_state_path, durable=True)
        checkpoint = self.validate_state(state)
        self.sync_artifact(checkpoint)
        if self.publication is not None:
            state = self.publication.prepare(state)
        # Adopt a complete state observed after an interrupted replace/fsync.
        self.sync_artifact(self.paths.run_state_path)
        self.publish_manifest(state)
        self.acknowledge_pending(state)
        if self.publication is not None:
            self.publication.prune_uncommitted(state)
        return state

    def current_model(self) -> dict[str, Any]:
        """Bind model identity to exact bundle bytes, not a mutable directory name."""
        return current_model_identity(self.paths)

    def apply(
        self,
        state: MorpionBootstrapRunState,
        runtime_config: MorpionBootstrapEffectiveRuntimeConfig,
    ) -> MorpionReevaluationPatchConsumptionResult:
        """Apply one captured identity once to this restored runtime, retaining the file."""
        from .reevaluation_queue import promote

        promote(self.paths, state)
        pending = observe_pending_patch(self.paths.pipeline_reevaluation_patch_path)
        if pending is None:
            return MorpionReevaluationPatchConsumptionResult(
                False, False, None, 0, "missing_patch"
            )
        existing = receipt_ledger(state).get(pending.patch.patch_id)
        transaction = transaction_state(state)
        _require(
            transaction is not None or TRANSACTION_KEY not in pending.patch.metadata,
            "Atomic proposal cannot enter a legacy consumer.",
        )
        if existing is not None:
            _require(
                existing.content_sha256 == pending.content_sha256,
                "Conflicting reused patch ID.",
            )
            if transaction is not None:
                validate_proposal(
                    state,
                    pending.patch,
                    duplicate_cursor_digest=existing.accepted_cursor_sha256,
                )
            self.acknowledge_pending(state)
            return MorpionReevaluationPatchConsumptionResult(
                True, False, existing.patch_id, 0, "already_committed"
            )
        _require(
            self.pending is None, "Patch already provisionally applied to this runtime."
        )
        # Atomic visibility precedes the producer's directory durability barrier.
        # Preserve replay input even if that producer dies before confirming it.
        self.sync_artifact(self.paths.pipeline_reevaluation_patch_path)
        _require(
            observe_pending_patch(self.paths.pipeline_reevaluation_patch_path)
            == pending,
            "Pending patch changed before durable application capture.",
        )
        patch = pending.patch
        _require(
            patch.tree_generation is not None
            and 0 <= patch.tree_generation <= state.generation,
            "Patch source generation is missing or ahead of committed Growth.",
        )
        if self.publication is not None and self.publication.version in (2, 3):
            from .generation_publication_io import (
                committed_scientific_source,
            )

            matching = [
                r
                for r in publication_records(state.metadata)
                if r["generation"] == patch.tree_generation
            ]
            _require(len(matching) == 1, "Patch has no committed scientific source.")
            source = inside(self.paths.work_dir, matching[0]["tree_snapshot_path"])
            _require(
                patch.metadata.get("scientific_publication")
                == committed_scientific_source(source),
                "Patch scientific publication identity mismatch.",
            )
        model = self.current_model()
        _require(
            model == self.runtime_model, "Active model changed since runtime restore."
        )
        _require(
            (patch.evaluator_generation, patch.evaluator_name, patch.model_bundle_path)
            == (model["generation"], model["name"], model["path"]),
            "Patch model/generation does not match the selected evaluator.",
        )
        if transaction is not None:
            envelope = validate_proposal(state, patch, work_dir=self.paths.work_dir)
            _require(
                envelope["model"] == model, "Proposal exact model identity mismatch."
            )
        self.pending, self.model = pending, model
        self.blend_alpha = runtime_config.reevaluation_blend_alpha
        try:
            result = apply_pending_reevaluation_patch_to_runner(
                paths=self.paths,
                runner=self.runner,
                delete_after_apply=False,
                patch_snapshot=patch,
            )
            _require(
                result.num_rows <= len(patch.rows), "Invalid runner application count."
            )
            self.applied_count = result.num_rows
        except BaseException:
            self.discard_runtime()
            raise
        return result

    def checkpoint_path(self, generation: int, checkpoint_format: str) -> Path:
        """Keep generation basename/codec format and never overwrite another attempt."""
        if self.publication is not None:
            return self.publication.checkpoint_path(generation, checkpoint_format)
        canonical = self.paths.runtime_checkpoint_path_for_generation_with_format(
            generation, checkpoint_format
        )
        return canonical.parent / "receipt_attempts" / self.attempt_id / canonical.name

    def export_paths(self, *, sharded: bool = False) -> MorpionBootstrapPaths:
        """Flat exports remain immutable across interrupted same-generation retries."""
        if self.publication is not None:
            return self.publication.export_paths(sharded=sharded)
        return replace(
            self.paths,
            tree_snapshot_dir=(
                self.paths.tree_snapshot_dir / "receipt_attempts" / self.attempt_id
            ),
        )

    def prepare_growth(self, update: OrdinaryGrowthUpdate) -> None:
        """Hash, sync and seal the private result while workers can publish."""
        if update.result.generation != update.source.generation:
            self._prepare_checkpoint(update.source, update.result)

    def prepare_activation(
        self, previous: MorpionBootstrapRunState, state: MorpionBootstrapRunState
    ) -> None:
        """Prepare a private drain/cutover; acceptance still revalidates ownership."""
        _require(
            state.cycle_index == previous.cycle_index
            and state.generation == previous.generation + 1,
            "Activation preparation must be one publication without Growth.",
        )
        self._prepare_checkpoint(previous, state)

    def _prepare_checkpoint(
        self, previous: MorpionBootstrapRunState, state: MorpionBootstrapRunState
    ) -> None:
        """One payload/receipt preparation for ordinary Growth and activation."""
        _require(self._prepared_metadata is None, "Checkpoint already prepared.")
        assert state.latest_runtime_checkpoint_path is not None
        checkpoint = inside(self.paths.work_dir, state.latest_runtime_checkpoint_path)
        self.sync_artifact(checkpoint)
        if state.latest_tree_snapshot_path is not None:
            self.sync_artifact(
                inside(self.paths.work_dir, state.latest_tree_snapshot_path)
            )
        checkpoint_hash = artifact_sha256(checkpoint)
        receipt_checkpoint_path = state.latest_runtime_checkpoint_path
        if self.publication is not None:
            from .generation_publication_io import capsule_path

            assert (
                self.publication.staging is not None
                and self.publication.identifier is not None
            )
            final = capsule_path(
                self.paths.work_dir,
                self.publication.identifier,
                self.publication.version,
            )
            receipt_checkpoint_path = self.paths.relative_to_work_dir(
                final / checkpoint.relative_to(self.publication.staging)
            )
        ledger = receipt_ledger(previous)
        receipt = None
        transaction = transaction_state(previous)
        if self.pending is not None:
            _require(
                self.applied_count is not None and self.model is not None,
                "Patch application did not complete.",
            )
            assert self.applied_count is not None and self.model is not None
            _require(
                self.current_model() == self.model,
                "Active model changed before checkpoint commit.",
            )
            self.sync_artifact(inside(self.paths.work_dir, self.model["path"]))
            _require(
                observe_pending_patch(self.paths.pipeline_reevaluation_patch_path)
                == self.pending,
                "Pending patch changed before checkpoint commit.",
            )
            patch = self.pending.patch
            assert patch.tree_generation is not None
            if transaction is not None:
                envelope = validate_proposal(
                    previous, patch, work_dir=self.paths.work_dir
                )
                transaction = {
                    **transaction,
                    "accepted_cursor": envelope["next_cursor"],
                }
            receipt = CheckpointPatchReceipt(
                patch.patch_id,
                self.pending.content_sha256,
                patch.tree_generation,
                patch.evaluator_generation,
                patch.evaluator_name,
                patch.model_bundle_path,
                self.model["sha256"],
                receipt_checkpoint_path,
                checkpoint_hash,
                state.generation,
                len(patch.rows),
                self.applied_count,
                self.blend_alpha,
                None
                if transaction is None
                else cursor_digest(transaction["accepted_cursor"]),
            )
            ledger[receipt.patch_id] = receipt
        if self.publication is not None:
            from .action_comparison_publication import (
                configure_growth_collection,
                stage_action_chunk,
            )
            from .runtime_capabilities import (
                ActionComparisonRuntime,
                PredictionOriginRuntime,
                RolloutOutcomeRuntime,
            )

            # Bind this attempt even when no new patch was applied. A cold
            # post-drain cutover inherits sealed origins, not a second receipt.
            self.publication.prediction_pending = self.pending
            self.publication.prediction_receipt = receipt
            if supports_runtime_capability(self.runner, RolloutOutcomeRuntime):
                policy = self.runner.rollout_outcome_policy()
                if policy is not None:
                    from .rollout_outcomes import stage_outcomes

                    self.runner.require_rollout_finalization_time()
                    outcomes = self.runner.rollout_outcome_batch()
                    if outcomes is None:
                        _require(
                            state.cycle_index == previous.cycle_index,
                            "Growth lacks its native outcome context.",
                        )
                        configure_growth_collection(
                            self.runner, self.publication, previous, for_growth=False
                        )
                        outcomes = self.runner.rollout_outcome_batch()
                    assert outcomes is not None and self.publication.staging is not None
                    outcomes["accepted_patch_sha256"] = (
                        None if receipt is None else receipt.content_sha256
                    )
                    self.publication.rollout_outcomes = stage_outcomes(
                        self.publication.staging,
                        outcomes,
                        generation=state.generation,
                        parent=publication_records(previous.metadata)[-1][
                            "descriptor_sha256"
                        ],
                    )
            if supports_runtime_capability(self.runner, ActionComparisonRuntime):
                policy = self.runner.action_comparison_policy()
                if policy is not None:
                    data = self.runner.action_comparison_chunk()
                    if data is None:
                        _require(
                            state.cycle_index == previous.cycle_index,
                            "Selective Growth lacks its native evidence context.",
                        )
                        configure_growth_collection(
                            self.runner, self.publication, previous
                        )
                        data = self.runner.action_comparison_chunk()
                    assert data is not None and self.publication.staging is not None
                    self.publication.action_comparisons = stage_action_chunk(
                        self.publication.staging,
                        data,
                        generation=state.generation,
                        policy=policy,
                        parent_descriptor_sha256=publication_records(previous.metadata)[
                            -1
                        ]["descriptor_sha256"],
                    )
            if supports_runtime_capability(self.runner, PredictionOriginRuntime):
                tracking = self.runner.prediction_origins()
                self.publication.prediction_origins = tracking
                if tracking is not None and self.pending is not None:
                    tracking.patch_bytes[self.pending.content_sha256] = (
                        self.paths.pipeline_reevaluation_patch_path.read_bytes()
                    )
            self.publication.prepare_capsule(state, previous=previous)
        metadata: dict[str, Any] = {}
        if transaction is not None:
            metadata[TRANSACTION_KEY] = transaction
        metadata[RECEIPTS_METADATA_KEY] = {
            "schema_version": 2 if transaction is not None else 1,
            "generation": state.generation,
            "checkpoint_path": receipt_checkpoint_path,
            "checkpoint_sha256": checkpoint_hash,
            "receipts": [
                {
                    k: v
                    for k, v in asdict(r).items()
                    if k != "accepted_cursor_sha256" or v is not None
                }
                for r in ledger.values()
            ],
        }
        self._prepared_metadata = metadata
        self._prepared_result = state
        if self.publication is None:
            self._prepared_artifacts = {
                inside(self.paths.work_dir, path): artifact_stat_identity(
                    inside(self.paths.work_dir, path)
                )
                for path in (
                    state.latest_runtime_checkpoint_path,
                    state.latest_tree_snapshot_path,
                )
                if path is not None
            }

    def commit_growth(self, update: OrdinaryGrowthUpdate) -> MorpionBootstrapRunState:
        """Accept only ordinary Growth effects against the latest owned authority."""
        from .config import bootstrap_config_sha256, load_bootstrap_config
        from .continuous_publication import validate_growth_authority
        from .learning_schedule import on_no_publication, wait_reason
        from .managed_sessions import require_managed_execution
        from .prepared_dataset_storage import context, entries
        from .worker_result_io import publication_record

        latest = load_bootstrap_run_state(self.paths.run_state_path)
        state = update.apply(self.paths, latest)
        _require(
            self.publication is None or self.publication.activation is None,
            "Activation cannot use ordinary Growth acceptance.",
        )
        require_growth_source(
            bootstrap_config_sha256(
                load_bootstrap_config(self.paths.bootstrap_config_path)
            )
            == update.config_hash,
            "Growth configuration changed during computation.",
        )
        require_managed_execution(self.paths, latest)
        if (
            latest.metadata.get(PUBLICATION_KEY, {}).get("evaluator_contract")
            and state.cycle_index > latest.cycle_index
        ):
            model, _ = committed_evaluator(self.paths.work_dir, latest)
            _require(
                model is not None and state.active_evaluator_name == model["name"],
                "Ordinary Growth changed its committed evaluator.",
            )
        validate_growth_authority(self.paths, update.source, latest)
        captured_inputs = entries(update.source)
        for key, prepared in entries(latest).items():
            record = publication_record(latest, prepared["generation"])
            _require(
                prepared["context"] == context(self.paths, latest)
                and record.get("accepted_dataset") == prepared["accepted"]
                and prepared["source"]
                == {
                    k: record[k]
                    for k in ("id", "descriptor_sha256", "scientific_identity")
                },
                "Prepared input belongs to another Growth source or context.",
            )
            if key in captured_inputs:
                _require(
                    all(
                        prepared[field] == captured_inputs[key][field]
                        for field in (
                            "accepted",
                            "source",
                            "context",
                            "recipe",
                            "generation",
                            "deadline",
                            "utc_deadline",
                        )
                    ),
                    "Preparation changed its original scientific input or allowance.",
                )
        require_growth_source(
            wait_reason(latest, self.paths) is None,
            "Growth would cross the current learning or admission gate.",
        )
        if (
            state.cycle_index > latest.cycle_index
            and state.generation == latest.generation
        ):
            state = on_no_publication(latest, state)
        try:
            accepted = self._commit_owned(
                latest, state, retain_runtime=self._runtime_cache is not None
            )
            if (
                self._runtime_cache is not None
                and accepted.generation != latest.generation
            ):
                self._runtime_cache.accept(
                    self.paths,
                    cast("AnemoneMorpionSearchRunner", self.runner),
                    accepted,
                    accepted.metadata[RECEIPTS_METADATA_KEY]["checkpoint_sha256"],
                )
        except BaseException:
            self.discard_runtime()
            raise
        return accepted

    def commit_activation(
        self,
        previous: MorpionBootstrapRunState,
        state: MorpionBootstrapRunState,
        *,
        retain_pending: bool = False,
    ) -> MorpionBootstrapRunState:
        """Commit a pre-switch patch drain or cutover; neither is ordinary Growth."""
        _require(
            state.cycle_index == previous.cycle_index,
            "Activation cannot advance an ordinary Growth cycle.",
        )
        _require(
            not retain_pending
            or (
                self.pending is not None
                and self.publication is not None
                and self.publication.activation is None
            ),
            "Only an applied pre-switch drain may retain its pending proposal.",
        )
        runner = self.runner
        warm = retain_pending and supports_runtime_capability(
            runner, ActivationDrainRuntime
        )
        try:
            accepted = self._commit_owned(
                previous,
                state,
                retain_pending=retain_pending,
                retain_runtime=warm or self._runtime_cache is not None,
            )
            if warm:
                assert supports_runtime_capability(runner, ActivationDrainRuntime)
                runner.accept_activation_drain(
                    accepted.generation,
                    accepted.metadata[RECEIPTS_METADATA_KEY]["checkpoint_sha256"],
                )
                self._retained_drain = accepted
            elif self._runtime_cache is not None:
                self._runtime_cache.accept(
                    self.paths,
                    cast("AnemoneMorpionSearchRunner", runner),
                    accepted,
                    accepted.metadata[RECEIPTS_METADATA_KEY]["checkpoint_sha256"],
                )
        except BaseException:
            self.discard_runtime()
            raise
        return accepted

    def _commit_owned(
        self,
        previous: MorpionBootstrapRunState,
        state: MorpionBootstrapRunState,
        *,
        retain_pending: bool = False,
        retain_runtime: bool = False,
    ) -> MorpionBootstrapRunState:
        """Sync dependencies, then commit checkpoint and receipt in one run-state replace."""
        persisted = load_bootstrap_run_state(self.paths.run_state_path)
        _require(
            persisted == previous
            and state.metadata.get(TRANSACTION_KEY)
            == previous.metadata.get(TRANSACTION_KEY),
            "Run state changed outside the Growth ownership lock.",
        )
        self.validate_state(previous)
        if state.generation == previous.generation:
            # RAM/diagnostic refusal: no receipt for provisional effects on the old head.
            _require(
                state.latest_runtime_checkpoint_path
                == previous.latest_runtime_checkpoint_path,
                "No-save cycle changed its checkpoint pointer.",
            )
            _require(
                load_bootstrap_run_state(self.paths.run_state_path) == previous,
                "Run state changed outside the Growth ownership lock.",
            )
            save_bootstrap_run_state(state, self.paths.run_state_path, durable=True)
            self.discard_runtime()
            if self.publication is not None:
                self.publication.committed(state)
                self.publication.prune_uncommitted(state)
            return state
        _require(
            state.generation == previous.generation + 1, "Non-sequential Growth commit."
        )
        _require(
            not self.paths.pipeline_manifest_path_for_generation(
                state.generation
            ).exists(),
            "Uncommitted generation already has a discovery manifest; reconcile it first.",
        )
        _require(
            isinstance(state.latest_runtime_checkpoint_path, str),
            "No resulting checkpoint.",
        )
        if self._prepared_metadata is None:
            self._prepare_checkpoint(previous, state)
        assert self._prepared_metadata is not None and self._prepared_result is not None
        _require(
            (
                state.generation,
                state.cycle_index,
                state.latest_runtime_checkpoint_path,
                state.latest_tree_snapshot_path,
            )
            == (
                self._prepared_result.generation,
                self._prepared_result.cycle_index,
                self._prepared_result.latest_runtime_checkpoint_path,
                self._prepared_result.latest_tree_snapshot_path,
            ),
            "Prepared checkpoint differs from the accepted Growth result.",
        )
        if self.pending is not None:
            _require(
                self.current_model() == self.model
                and observe_pending_patch(self.paths.pipeline_reevaluation_patch_path)
                == self.pending,
                "Pending patch or evaluator changed before checkpoint commit.",
            )
        for path, identity in self._prepared_artifacts.items():
            _require(
                artifact_stat_identity(path) == identity,
                "Prepared checkpoint or export changed after validation.",
            )
        if self.publication is not None:
            state = self.publication.publish(state, previous=previous)
            if self.pending is not None:
                _require(
                    self.current_model() == self.model,
                    "Active model changed during checkpoint publication.",
                )
                _require(
                    observe_pending_patch(self.paths.pipeline_reevaluation_patch_path)
                    == self.pending,
                    "Pending patch changed during checkpoint publication.",
                )
        metadata = {**state.metadata, **self._prepared_metadata}
        _require(
            metadata[RECEIPTS_METADATA_KEY]["checkpoint_path"]
            == state.latest_runtime_checkpoint_path,
            "Publication relocated checkpoint differently from its prepared receipt.",
        )
        state = replace(state, metadata=metadata)
        receipt_ledger(
            state
        )  # Validate cursor/receipt coherence before the sole commit.
        _require(
            load_bootstrap_run_state(self.paths.run_state_path) == previous,
            "Run state changed outside the Growth ownership lock.",
        )
        from .runtime_capabilities import RolloutOutcomeRuntime

        if supports_runtime_capability(self.runner, RolloutOutcomeRuntime):
            self.runner.require_rollout_finalization_time()
        # This durable replacement, not checkpoint creation, is the commit point.
        save_bootstrap_run_state(state, self.paths.run_state_path, durable=True)
        if self.publication is not None:
            self.publication.committed(state)
        self.publish_manifest(state)
        # A pre-switch drain keeps its already-receipted mailbox occupied until
        # cutover. Create-only producers cannot replace it while the new model
        # is computed privately. Recovery can acknowledge these exact bytes.
        if not retain_pending:
            self.acknowledge_pending(state)
        if not retain_runtime:
            self.discard_runtime()
        if self.publication is not None:
            self.publication.prune_uncommitted(state)
        return state

    def publish_manifest(self, state: MorpionBootstrapRunState) -> None:
        """Repair a missing discovery projection after the authoritative state commit."""
        if "evaluator_contract" in state.metadata.get(PUBLICATION_KEY, {}):
            from .generation_publication_io import active_model_projection
            from .pipeline_artifacts import save_pipeline_active_model

            save_pipeline_active_model(
                active_model_projection(self.paths, state),
                self.paths.pipeline_active_model_path,
            )
        if state.latest_tree_snapshot_path is None:
            return
        path = self.paths.pipeline_manifest_path_for_generation(state.generation)
        if path.exists():
            existing = load_pipeline_manifest(path)
            _require(
                (
                    existing.generation,
                    existing.runtime_checkpoint_path,
                    existing.tree_snapshot_path,
                )
                == (
                    state.generation,
                    state.latest_runtime_checkpoint_path,
                    state.latest_tree_snapshot_path,
                ),
                "Existing generation manifest conflicts with committed run state.",
            )
            if DISCOVERY_METADATA_KEY in existing.metadata:
                projection = existing.metadata[DISCOVERY_METADATA_KEY]
                assert isinstance(projection, dict)  # Validated by the manifest type.
                # Receipt-only discovery can predate same-generation capsule adoption.
                expected = _discovery_metadata(state)[DISCOVERY_METADATA_KEY]
                assert isinstance(expected, dict)
                if projection["publication"] is None:
                    expected = {
                        **expected,
                        "publication": None,
                        "checkpoint": {
                            "path": state.latest_runtime_checkpoint_path,
                            "sha256": state.metadata[RECEIPTS_METADATA_KEY][
                                "checkpoint_sha256"
                            ],
                        },
                    }
                _require(
                    projection == expected,
                    "Existing discovery projection conflicts with committed run state.",
                )
            return
        _require(
            state.last_save_unix_s is not None,
            "Missing committed generation timestamp.",
        )
        assert state.last_save_unix_s is not None
        manifest = MorpionPipelineGenerationManifest(
            generation=state.generation,
            created_at_utc=timestamp_utc_from_unix_s(state.last_save_unix_s),
            runtime_checkpoint_path=state.latest_runtime_checkpoint_path,
            tree_snapshot_path=state.latest_tree_snapshot_path,
            metadata=_discovery_metadata(state),
        )
        atomic_json(path, pipeline_manifest_to_dict(manifest))
        self.sync_artifact(path)

    def acknowledge_pending(self, state: MorpionBootstrapRunState) -> bool:
        """Acknowledge exact committed bytes with validated continuation evidence."""
        persisted = load_bootstrap_run_state(self.paths.run_state_path)
        _require(
            persisted.metadata.get(RECEIPTS_METADATA_KEY)
            == state.metadata.get(RECEIPTS_METADATA_KEY)
            and persisted.metadata.get(TRANSACTION_KEY)
            == state.metadata.get(TRANSACTION_KEY),
            "Run state changed outside the Growth ownership lock.",
        )
        self.validate_state(persisted)
        self.sync_artifact(self.paths.run_state_path)
        pending = observe_pending_patch(self.paths.pipeline_reevaluation_patch_path)
        if pending is None:
            sync_directory(self.paths.pipeline_dir)
            return False
        receipt = receipt_ledger(persisted).get(pending.patch.patch_id)
        if receipt is None:
            return False
        _require(
            receipt.content_sha256 == pending.content_sha256,
            "Conflicting reused patch ID.",
        )
        _require(
            artifact_sha256(
                self.publication.model_pin(
                    persisted, receipt.model_bundle_path, receipt.model_sha256
                )
                if self.publication is not None
                else inside(self.paths.work_dir, receipt.model_bundle_path)
            )
            == receipt.model_sha256,
            "Committed patch model content changed.",
        )
        transaction = transaction_state(persisted)
        if transaction is not None:
            envelope = validate_proposal(
                persisted,
                pending.patch,
                duplicate_cursor_digest=receipt.accepted_cursor_sha256,
            )
            _require(
                envelope["model"]["sha256"] == receipt.model_sha256,
                "Committed proposal model mismatch.",
            )
        else:
            try:
                cursor = load_reevaluation_cursor(
                    self.paths.pipeline_reevaluation_cursor_path
                )
            except MissingMorpionPipelineArtifactError:
                return False
            if (
                cursor.last_patch_id,
                cursor.tree_generation,
                cursor.evaluator_generation,
                cursor.evaluator_name,
                cursor.model_bundle_path,
            ) != (
                receipt.patch_id,
                receipt.tree_generation,
                receipt.evaluator_generation,
                receipt.evaluator_name,
                receipt.model_bundle_path,
            ):
                return False
            self.sync_artifact(self.paths.pipeline_reevaluation_cursor_path)
            _require(
                load_reevaluation_cursor(self.paths.pipeline_reevaluation_cursor_path)
                == cursor,
                "Producer cursor changed during acknowledgement.",
            )
        # No other consumer can unlink under this lease; create-only producers
        # cannot replace this entry between the identity check and unlink.
        _require(
            observe_pending_patch(self.paths.pipeline_reevaluation_patch_path)
            == pending,
            "Pending patch changed during acknowledgement.",
        )
        from .reevaluation_queue import acknowledge

        acknowledge(self.paths, pending.patch)
        self.paths.pipeline_reevaluation_patch_path.unlink()
        sync_directory(self.paths.pipeline_dir)
        return True
