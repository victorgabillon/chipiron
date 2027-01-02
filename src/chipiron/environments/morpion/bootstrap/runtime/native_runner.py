"""One native Morpion graph behind the existing application-owned live runner.

This owner supplies observations and native snapshot bytes. It never advances an
accepted scientific generation or implements a second publication/recovery loop.
The initial ordinary profile is Linoo with complete all-child expansion.
"""

import copy
import json
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from anemone.value_updates import NodeValueUpdateResult
from valanga.evaluations import Certainty

from chipiron.environments.morpion.bootstrap.config import validate_growth_batch
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    assert_artifact_writable,
    read_object,
    require,
)
from chipiron.environments.morpion.bootstrap.history import MorpionBootstrapTreeStatus
from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    DirectObservation,
    GrowthPredictionOrigins,
)

from .native_search import NativePeer, NativeRecipe
from .observations import NativeObservations, state_from_geometry, values
from .reevaluation_patching import protects_model_prediction
from .runner import AnemoneMorpionSearchRunnerArgs, default_search_args
from .runtime_control import runtime_config_from_search_args
from .selective_rollouts import selective_policy

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from chipiron.environments.morpion.bootstrap.control import (
        MorpionBootstrapEffectiveRuntimeConfig,
    )
    from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
        MorpionReevaluationPatch,
    )
    from chipiron.environments.morpion.bootstrap.prediction_lineage import (
        PatchDisposition,
    )
    from chipiron.environments.morpion.bootstrap.rollout_outcomes import RolloutOutcomes

    from .rollout_resources import RolloutResources

_CONTRACT = "chipiron-native-morpion-owner-1"
# Exact wire integer guards intentionally reject bool and every int subclass.


class NativeMorpionSearchRunner:
    """Retain a single optional native owner under ordinary live application policy."""

    def __init__(
        self,
        args: AnemoneMorpionSearchRunnerArgs,
        *,
        extension: Path,
        recipe: NativeRecipe,
        draws: dict[str, Any] | None = None,
    ) -> None:
        """Refuse unsupported semantics before loading a model or constructing a graph."""
        policy = selective_policy(args)
        selective = policy is not None
        defaults = default_search_args()
        expected = replace(
            defaults,
            stopping_criterion=args.search_args.stopping_criterion,
            opening_expansion=args.search_args.opening_expansion
            if selective
            else defaults.opening_expansion,
        )
        rollout = args.search_args.opening_expansion.rollout
        require(
            recipe.opening == ("selective_natural" if selective else "all_children")
            and args.search_args == expected
            and (
                (not selective and args.rollout_evidence_mode is None)
                or (
                    args.rollout_evidence_mode == "value_only"
                    and rollout.max_extra_steps is None
                    and rollout.allocation is not None
                    and rollout.allocation.count == 1
                )
            )
            and args.rollout_allocator is None
            and args.rollout_action_selector is None,
            "Native runner requires default Linoo with either one-ply opening or one uniformly allocated natural value-only continuation.",
        )
        require(
            args.prediction_origin_tracking
            and args.runtime_checkpoint_format == "native-v1"
            and args.growth_state_eviction_policy == "none"
            and not args.restore_memory_profile
            and not args.restore_memory_profile_recursive,
            "Native runner requires tracked origins/native-v1 checkpoints and does not support Python eviction or recursive memory profiling.",
        )
        require(
            recipe.variant in {"5T", "5D"}
            and type(recipe.max_nodes) is int  # pylint: disable=unidiomatic-typecheck
            and 1 <= recipe.max_nodes <= 100000
            and args.max_tree_nodes in (None, recipe.max_nodes)
            and type(args.random_seed) is int  # pylint: disable=unidiomatic-typecheck
            and 0 <= args.random_seed < 2**64,
            "Invalid native variant, capacity or unsigned seed.",
        )
        self._args, self.extension, self.recipe = args, Path(extension), recipe
        if selective:
            assert rollout.allocation is not None
        self._selective_policy = policy
        self._rollout_outcomes: RolloutOutcomes | None = None
        self._rng_seeds = (
            {
                "selection": args.random_seed,
                "allocation": None
                if rollout.allocation is None
                else rollout.allocation.random_seed,
                "continuation": rollout.random_seed,
            }
            if selective and draws is None
            else None
        )
        require(
            self._rng_seeds is None
            or all(
                type(value) is int and 0 <= value < 2**64  # pylint: disable=unidiomatic-typecheck
                for value in self._rng_seeds.values()
            ),
            "Native rollout seeds must be unsigned integers.",
        )
        require(
            not selective
            or (
                args.random_seed != rollout.random_seed
                and rollout.allocation is not None
                and args.random_seed != rollout.allocation.random_seed
            ),
            "Selection, allocation and continuation require distinct seed identities.",
        )
        self._draws = draws
        self._rng_profile = (
            "typed-tapes-v1"
            if draws is not None
            else "native-seeded-streams-v1"
            if selective
            else "native-seeded-v1"
        )
        self._rng_seed = None if draws is not None else args.random_seed
        self._runtime: NativePeer | None = None
        self._prediction_origins: GrowthPredictionOrigins | None = None
        self._last_applied_runtime_config = runtime_config_from_search_args(
            args.search_args
        )
        self._rollout_resources: RolloutResources | None = None
        self._birth_callback: Callable[[str, Any], None] | None = None
        self._growth_batch_feedback: Callable[[], str | None] | None = None
        self._growth_batch_new_nodes: int | None = None
        self._growth_batch_seconds: float | None = None
        self._latest_checkpoint_metrics: dict[str, object] | None = None
        self._latest_training_export_stats: dict[str, Any] | None = None
        self._last_reevaluation_patch_apply_metrics: dict[str, object] | None = None
        self.last_growth_steps = 0
        self.last_growth_stop_reason: str | None = None
        self.last_node_budget_stop_reason: str | None = None
        self.last_growth_expansion_seconds = 0.0

    def _require_runtime(self) -> NativePeer:
        require(self._runtime is not None, "Native runner has no live graph.")
        assert self._runtime is not None
        return self._runtime

    def scientific_runtime(self) -> NativePeer:
        """Return the stable owner of the actual graph, without granting authority."""
        return self._require_runtime()

    def observations(self, *, selective: bool = False) -> NativeObservations:
        """Capture the existing detached, source-fenced scientific projection."""
        return NativeObservations(
            self._require_runtime().transport.search, selective=selective
        )

    def prediction_origins(self) -> GrowthPredictionOrigins | None:
        """Audit actual native revisions before exposing the current observation scope."""
        if self._prediction_origins is not None:
            rows, epoch = self._require_runtime().direct_observations()
            self._prediction_origins.audit_direct(rows, epoch=epoch)
        return self._prediction_origins

    def apply_effective_runtime_config(
        self, runtime_config: MorpionBootstrapEffectiveRuntimeConfig
    ) -> None:
        """Apply the existing branch threshold and immutable observed EMA setting."""
        require(runtime_config.tree_branch_limit > 0, "Invalid branch threshold.")
        require(
            0 < runtime_config.reevaluation_blend_alpha <= 1,
            "Tracked native reevaluation requires positive EMA alpha.",
        )
        if self._prediction_origins is not None:
            self._prediction_origins.require_blend_config(
                runtime_config.reevaluation_blend_alpha
            )
        self._last_applied_runtime_config = runtime_config

    def current_runtime_config(self) -> MorpionBootstrapEffectiveRuntimeConfig:
        """Return current application controls, independently of graph persistence."""
        return self._last_applied_runtime_config

    def set_unique_node_budget(self, maximum: int) -> None:
        """Set native capacity before construction; never silently resize a live graph."""
        require(
            type(maximum) is int and 1 <= maximum <= 100000,  # pylint: disable=unidiomatic-typecheck
            "Unsupported native node capacity.",
        )
        require(
            self._runtime is None or maximum == self.recipe.max_nodes,
            "Changing native capacity requires a new search recipe.",
        )
        self.recipe = replace(self.recipe, max_nodes=maximum)
        self._args = replace(self._args, max_tree_nodes=maximum)

    def load_or_create(
        self,
        tree_snapshot_path: str | Path | None,
        model_bundle_path: str | Path | None,
        effective_runtime_config: MorpionBootstrapEffectiveRuntimeConfig | None = None,
        *,
        reevaluate_tree: bool = False,
    ) -> None:
        """Create tracked genesis, or restore an externally authenticated capsule."""
        require(
            model_bundle_path is not None and not reevaluate_tree,
            "Native load requires a model and does not perform implicit reevaluation.",
        )
        assert model_bundle_path is not None
        effective = effective_runtime_config or self._last_applied_runtime_config
        self.discard_uncommitted_runtime()
        self.apply_effective_runtime_config(effective)
        bundle = Path(model_bundle_path)
        try:
            if tree_snapshot_path is None:
                self._rng_seed = (
                    None if self._draws is not None else self._args.random_seed
                )
                self._runtime = NativePeer(
                    self.extension,
                    self.recipe,
                    self._draws
                    if self._draws is not None or self._rng_seeds is None
                    else {"seeds": self._rng_seeds},
                    bundle,
                    native_features=True,
                    seed=self._args.random_seed
                    if self._draws is None and self._rng_seeds is None
                    else None,
                    geometry_fallback=True,
                )
                tracker = GrowthPredictionOrigins(
                    ema_alpha=effective.reevaluation_blend_alpha
                    if effective.reevaluation_blend_alpha < 1
                    else None
                )
                tracker.bind_model(bundle, self._runtime.evaluator)
                rows, epoch = self._runtime.direct_observations()
                tracker.bind_direct_observations(rows, epoch=epoch)
                self._prediction_origins = tracker
            else:
                from chipiron.environments.morpion.bootstrap.prediction_origin_publication import (
                    restore_prediction_origins,
                )

                checkpoint = Path(tree_snapshot_path)
                restored_tracker = restore_prediction_origins(checkpoint)
                require(
                    restored_tracker is not None,
                    "Native restore requires authenticated capsule origins.",
                )
                assert restored_tracker is not None
                self._runtime = self._restore_owner(checkpoint, bundle)
                restored_tracker.bind_model(bundle, self._runtime.evaluator)
                restored_tracker.attach(self._runtime)
                self._bind_restored_origins(
                    restored_tracker, bundle, artifact_digest(checkpoint)
                )
        except BaseException:
            self.discard_uncommitted_runtime()
            raise

    def _checkpoint_identity(self, bundle: Path) -> dict[str, Any]:
        return {
            "contract": _CONTRACT,
            "recipe": asdict(self.recipe),
            "native_features": True,
            "extension_sha256": artifact_digest(self.extension),
            "bundle_sha256": artifact_digest(bundle),
            "rng_profile": self._rng_profile,
            "seed": self._rng_seed,
            **(
                {"selective_policy": self._selective_policy, "seeds": self._rng_seeds}
                if self._selective_policy is not None
                else {}
            ),
        }

    def _restore_owner(self, checkpoint: Path, bundle: Path) -> NativePeer:
        recorded = read_object(checkpoint / "owner.json")
        seed = recorded.get("seed")
        require(
            recorded.get("rng_profile") == self._rng_profile
            and (
                (self._rng_profile == "typed-tapes-v1" and seed is None)
                or (
                    self._rng_profile
                    in {"native-seeded-v1", "native-seeded-streams-v1"}
                    and type(seed) is int  # pylint: disable=unidiomatic-typecheck
                    and 0 <= seed < 2**64
                )
            ),
            "Native checkpoint RNG profile or recorded seed differs.",
        )
        expected = self._checkpoint_identity(bundle)
        if self._rng_seeds is not None:
            seeds = recorded.get("seeds")
            require(
                isinstance(seeds, dict)
                and seeds == {**self._rng_seeds, "selection": seed},
                "Native checkpoint rollout streams differ from the saved policy.",
            )
            expected["seeds"] = seeds
        require(
            recorded == {**expected, "seed": seed},
            "Native checkpoint backend, model or recipe differs.",
        )
        self._rng_seed = seed
        if self._rng_seeds is not None:
            self._rng_seeds = recorded["seeds"]
        return NativePeer.from_snapshot(
            self.extension,
            (checkpoint / "graph.native").read_bytes(),
            bundle,
            native_features=True,
            geometry_fallback=True,
        )

    def _bind_restored_origins(
        self, tracker: GrowthPredictionOrigins, bundle: Path, checkpoint_sha256: str
    ) -> None:
        peer = self._require_runtime()
        require(
            tracker.parent_checkpoint == checkpoint_sha256
            and tracker.model_sha256 == artifact_digest(bundle),
            "Restored origin authority differs from the native cut/model.",
        )
        tracker.require_blend_config(
            self._last_applied_runtime_config.reevaluation_blend_alpha
        )
        inference = tracker.inference_sha256
        tracker.bind_model(bundle, peer.evaluator)
        require(
            inference == tracker.inference_sha256,
            "Restored inference identity differs.",
        )
        rows, epoch = peer.direct_observations()
        if tracker.direct_epoch is None:
            tracker.attach(peer)
        elif tracker.direct_epoch != epoch:
            tracker.bind_direct_observations(rows, epoch=epoch, restored=True)
        tracker.audit_direct(rows, epoch=epoch)
        self._prediction_origins = tracker

    def load_live_checkpoint(
        self,
        checkpoint: Path,
        model: Path,
        effective: MorpionBootstrapEffectiveRuntimeConfig,
        *,
        checkpoint_sha256: str,
        model_sha256: str,
        restore_origins: Callable[[Any], GrowthPredictionOrigins],
    ) -> None:
        """Reconstruct only the complete cut selected by the existing recovery owner."""
        require(
            self._runtime is None
            and artifact_digest(checkpoint) == checkpoint_sha256
            and artifact_digest(model) == model_sha256,
            "Live native restore requires exact complete-cut inputs and an empty owner.",
        )
        self.apply_effective_runtime_config(effective)
        try:
            self._runtime = self._restore_owner(checkpoint, model)
            tracker = restore_origins(self._runtime)
            self._bind_restored_origins(tracker, model, checkpoint_sha256)
        except BaseException:
            self.discard_uncommitted_runtime()
            raise

    def configure_growth_batch(
        self,
        new_nodes: int | None,
        seconds: float | None,
        feedback: Callable[[], str | None] | None = None,
    ) -> None:
        """Retain soft targets between complete native steps, never truncate a batch."""
        validate_growth_batch(new_nodes, seconds)
        self._growth_batch_new_nodes, self._growth_batch_seconds = new_nodes, seconds
        self._growth_batch_feedback = feedback

    def _births(self, start: int) -> None:
        peer = self._require_runtime()
        tracker = self._prediction_origins
        assert tracker is not None
        engine = peer.transport.search
        fence = json.loads(engine.source())
        for offset in range(start, fence["nodes"], 128):
            page = json.loads(
                engine.observation_page(
                    fence["epoch"],
                    fence["revision"],
                    offset,
                    128,
                    include_state=self._birth_callback is not None,
                    physical_frame=self._birth_callback is not None,
                    include_edges=False,
                )
            )
            for row in page["nodes"]:
                key = str(row["id"])
                tracker.observe_direct(
                    DirectObservation(
                        key,
                        row["depth"],
                        values(row).direct_value,
                        row["terminal"],
                        row["prediction_revision"],
                    ),
                    epoch=fence["epoch"],
                )
                if self._birth_callback is not None:
                    board = row["physical_state"]
                    self._birth_callback(
                        key,
                        state_from_geometry(
                            board["variant"], board["points"], board["lines"]
                        ),
                    )
        require(
            json.loads(engine.source()) == fence,
            "Native births changed during observation.",
        )

    def grow(self, max_growth_steps: int) -> None:
        """Advance atomic complete expansions and observe each birth before the next."""
        require(
            type(max_growth_steps) is int and max_growth_steps >= 0,  # pylint: disable=unidiomatic-typecheck
            "Invalid native growth step bound.",
        )
        peer = self._require_runtime()
        if self._selective_policy is not None:
            require(
                self._rollout_resources is not None
                and self._rollout_outcomes is not None,
                "Value-only Growth requires managed resources and committed outcome context.",
            )
        tracker = self.prediction_origins()
        require(tracker is not None, "Native Growth requires actual tracked origins.")
        assert tracker is not None
        initial = self.current_tree_size()
        self.last_growth_steps, self.last_growth_expansion_seconds = 0, 0.0
        self.last_node_budget_stop_reason = None
        self.last_growth_stop_reason = "max_steps_reached"
        for _ in range(max_growth_steps):
            reason = (
                None
                if self._growth_batch_feedback is None
                else self._growth_batch_feedback()
            )
            if reason is None and self._rollout_resources is not None:
                reason = self._rollout_resources.stop_reason()
            if reason is not None:
                self.last_growth_stop_reason = reason
                break
            before = self.current_tree_size()
            if before >= self.recipe.max_nodes:
                self.last_growth_stop_reason = self.last_node_budget_stop_reason = (
                    "maximum_unique_nodes"
                )
                break
            before_edges = self.current_tree_branch_count()
            if before_edges >= self._last_applied_runtime_config.tree_branch_limit:
                self.last_growth_stop_reason = "tree_branch_limit"
                break
            engine = peer.transport.search
            fence = json.loads(engine.source())
            root = json.loads(
                engine.observation_nodes(
                    fence["epoch"],
                    fence["revision"],
                    [fence["root"]],
                    include_edges=False,
                )
            )["nodes"][0]
            effective = values(root).effective_value
            if effective is not None and effective.certainty != Certainty.ESTIMATE:
                self.last_growth_stop_reason = "exact_solution_found"
                break
            started = time.perf_counter()
            try:
                with (
                    self._rollout_resources.cooperative_signals()
                    if self._rollout_resources is not None
                    else nullcontext()
                ):
                    report = peer.grow(
                        resource_stop=None
                        if self._rollout_resources is None
                        else self._rollout_resources.stop_reason,
                        max_new_nodes=self.recipe.max_nodes - before,
                        max_edges=self._last_applied_runtime_config.tree_branch_limit
                        - before_edges,
                    )
                self._births(before)
            except ValueError as exc:
                if str(exc) not in {"InitialBatchRefused", "InitialResourceRefused"}:
                    tracker.valid = False
                    raise
                require(
                    self.current_tree_size() == before,
                    "Refused native expansion mutated the graph.",
                )
                if str(exc) == "InitialResourceRefused":
                    self.last_growth_stop_reason = (
                        self._rollout_resources.stop_reason()
                        if self._rollout_resources is not None
                        else "resource_interrupted"
                    )
                    break
                self.last_growth_stop_reason = self.last_node_budget_stop_reason = (
                    "next_complete_expansion_exceeds_unique_node_budget"
                    if self.recipe.max_nodes - before <= 4096
                    else "native_complete_batch_capacity"
                )
                break
            except BaseException:
                tracker.valid = False
                raise
            self.last_growth_expansion_seconds += time.perf_counter() - started
            if report["new_nodes"] == 0 and report["edges"] == before_edges:
                self.last_growth_stop_reason = "no_eligible_opening"
                break
            if self._rollout_outcomes is not None:
                self._rollout_outcomes.capture_native(report["scientific"], tracker)
            self.last_growth_steps += 1
            if (
                self._growth_batch_new_nodes is not None
                and self.current_tree_size() - initial >= self._growth_batch_new_nodes
            ):
                self.last_growth_stop_reason = "batch_new_nodes"
                break
            if (
                self._growth_batch_seconds is not None
                and self.last_growth_expansion_seconds >= self._growth_batch_seconds
            ):
                self.last_growth_stop_reason = "batch_expansion_seconds"
                break

    @contextmanager
    def observe_state_creation(
        self, callback: Callable[[str, Any], None]
    ) -> Iterator[None]:
        """Report detached births after one atomic expansion, before its next operation."""
        require(self._birth_callback is None, "Native birth observer already bound.")
        self._birth_callback = callback
        try:
            yield
        finally:
            self._birth_callback = None

    def validate_model_refresh_certificates(self) -> None:
        """Verify native terminal facts in their physical frames before switching."""
        rows, _epoch = self._require_runtime().direct_observations()
        self._validate_certificates(rows)

    def _validate_certificates(self, rows: Mapping[str, DirectObservation]) -> None:
        """Reuse actual direct receipts; only terminal facts require geometry."""
        from chipiron.environments.morpion.players.evaluators.morpion_state_evaluator import (
            MorpionStateEvaluator,
        )
        from chipiron.environments.morpion.types import MorpionState

        engine = self._require_runtime().transport.search
        fence = json.loads(engine.source())
        evaluator = MorpionStateEvaluator()
        terminal_ids = []
        for key, row in rows.items():
            direct = row.direct_value
            require(
                direct is None or direct.certainty != Certainty.FORCED,
                "Unadmitted external direct forced certificate.",
            )
            if row.terminal or (
                direct is not None and direct.certainty == Certainty.TERMINAL
            ):
                terminal_ids.append(int(key))
        for start in range(0, len(terminal_ids), 128):
            page = json.loads(
                engine.observation_nodes(
                    fence["epoch"],
                    fence["revision"],
                    terminal_ids[start : start + 128],
                    include_state=True,
                    physical_frame=True,
                    include_edges=False,
                )
            )
            for record in page["nodes"]:
                physical = record["physical_state"]
                direct = rows[str(record["id"])].direct_value
                from atomheart.games.morpion.dynamics import MorpionDynamics

                board = state_from_geometry(
                    physical["variant"], physical["points"], physical["lines"]
                )
                state = MorpionState.from_atomheart_state(
                    board, is_terminal=MorpionDynamics().is_terminal_state(board)
                )
                require(
                    state.is_game_over() and direct == evaluator.evaluate(state),
                    "Terminal certificate disagrees with the physical state.",
                )
        require(
            json.loads(engine.source()) == fence, "Native certificate source changed."
        )

    def switch_model_evaluator(self, model_bundle_path: Path) -> None:
        """Bind future predictions without rewriting any existing value or origin."""
        tracker = self._prediction_origins
        require(tracker is not None, "Model-only activation requires actual origins.")
        assert tracker is not None
        peer = self._require_runtime()
        rows, epoch = peer.direct_observations()
        tracker.audit_direct(rows, epoch=epoch)
        self._validate_certificates(rows)
        del rows
        with torch.random.fork_rng(devices=[]):
            peer.activate(model_bundle_path, change_inputs=True)
            tracker.bind_model(model_bundle_path, peer.evaluator)
        self.prediction_origins()

    def apply_reevaluation_patch(self, patch: MorpionReevaluationPatch) -> int:
        """Reuse actual protection, EMA planning and post-write receipt validation."""
        peer = self._require_runtime()
        # preflight_patch audits this same complete inventory before mutation.
        tracker = self._prediction_origins
        require(tracker is not None, "Native patch requires tracked origins.")
        assert tracker is not None
        before, epoch = peer.direct_observations()
        proposed = tuple(row.node_id for row in patch.rows if row.node_id in before)
        engine = peer.transport.search
        fence = json.loads(engine.source())
        slots: dict[str, dict[str, Any]] = {}
        for start in range(0, len(proposed), 4096):
            page = json.loads(
                engine.observation_nodes(
                    fence["epoch"],
                    fence["revision"],
                    [int(key) for key in proposed[start : start + 4096]],
                    include_edges=False,
                )
            )
            slots.update((str(row["id"]), row) for row in page["nodes"])
        require(json.loads(engine.source()) == fence, "Native patch source changed.")
        protected = tuple(
            row.node_id
            for row in patch.rows
            if row.node_id in slots
            and row.metadata.get("source") == "active_model_reevaluation"
            and row.is_exact is False
            and row.is_terminal is not True
            and protects_model_prediction(
                values(slots[row.node_id]).direct_value,
                values(slots[row.node_id]).tree_value,
                slots[row.node_id]["opening_complete"],
            )
        )
        alpha = self._last_applied_runtime_config.reevaluation_blend_alpha
        tracker.preflight_patch(
            None, patch, alpha, protected, observations=before, epoch=epoch
        )
        skipped = set(protected) | set(tracker.repeated)
        admitted = [
            row
            for row in patch.rows
            if row.node_id in before and row.node_id not in skipped
        ]
        updates = [
            row
            for row in admitted
            if row.metadata.get("source") == "active_model_reevaluation"
        ]
        missing = tuple(row.node_id for row in patch.rows if row.node_id not in before)
        del before, slots  # No predecessor inventory needs to survive the write.
        tracker.valid = False
        operands = [
            row.direct_value
            if tracker.blend_evidence is None
            else tracker.blend_evidence["updates"][row.node_id]["value"]
            for row in updates
        ]
        for start in range(0, len(updates), 4096):
            peer.patch(
                [int(row.node_id) for row in updates[start : start + 4096]],
                operands[start : start + 4096],
            )
        after, after_epoch = peer.direct_observations()
        require(after_epoch == epoch, "Native graph epoch changed during patch.")
        result = NodeValueUpdateResult(
            requested_count=len(patch.rows),
            applied_count=len(admitted),
            missing_node_ids=missing,
            skipped_node_ids=(),
        )
        tracker.apply_patch(
            None, patch, protected, result, observations=after, epoch=epoch
        )
        tracker.valid = True
        self._last_reevaluation_patch_apply_metrics = {
            "patch_id": patch.patch_id,
            "applied": result.applied_count,
            "missing": len(missing),
            "repeated_observations": len(tracker.repeated),
            "recomputed": None,
            "selector_invalidated": None,
            "skipped_exact_node_ids": protected,
        }
        return result.applied_count

    def last_prediction_patch_disposition(self) -> PatchDisposition | None:
        """Expose the actual pending disposition, without accepting it."""
        return (
            None
            if self._prediction_origins is None
            else self._prediction_origins.disposition
        )

    @property
    def last_reevaluation_patch_apply_metrics(self) -> dict[str, object] | None:
        """Return observed application counts; do not invent native backup counts."""
        return (
            None
            if self._last_reevaluation_patch_apply_metrics is None
            else dict(self._last_reevaluation_patch_apply_metrics)
        )

    def export_closed_scientific_snapshot(
        self,
        destination: str | Path,
        *,
        generation: int,
        producer: Mapping[str, str],
        committed_source: Path | None = None,
        _validation_result: dict[str, Any] | None = None,
        previous_producer: Mapping[str, str] | None = None,
        encoding: str | None = None,
    ) -> Path:
        """Use the existing closed writer over source-fenced detached observations."""
        from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
            save_closed_scientific_snapshot,
        )

        population = self.observations()
        path, stats = save_closed_scientific_snapshot(
            nodes=(),
            root_node_id=population.root_node_id,
            destination=Path(destination),
            generation=generation,
            producer=producer,
            committed_source=committed_source,
            _validation_result=_validation_result,
            previous_producer=previous_producer,
            encoding=encoding,
            observations=population,
        )
        self._latest_training_export_stats = stats
        return path

    def latest_training_export_stats(self) -> dict[str, Any] | None:
        """Return the existing closed writer's actual statistics."""
        return (
            None
            if self._latest_training_export_stats is None
            else dict(self._latest_training_export_stats)
        )

    def save_checkpoint(self, output_path: str | Path) -> None:
        """Write native graph bytes into the existing owner's complete cut closure."""
        output = Path(output_path)
        assert_artifact_writable(output)
        tracker = self.prediction_origins()
        require(tracker is not None, "Native checkpoint requires tracked origins.")
        assert tracker is not None
        peer = self._require_runtime()
        started = time.perf_counter()
        graph = peer.transport.call("snapshot")
        graph_bytes = len(graph)
        output.mkdir()
        (output / "graph.native").write_bytes(graph)
        del graph  # Release the transport buffer before the complete origin audit.
        (output / "owner.json").write_text(
            json.dumps(
                self._checkpoint_identity(peer.bundle), sort_keys=True, allow_nan=False
            )
        )
        tracker.checkpoint(peer, output)
        self._latest_checkpoint_metrics = {
            "path": str(output),
            "bytes": graph_bytes,
            "total_s": time.perf_counter() - started,
            "node_count": self.current_tree_size(),
            "runtime_checkpoint_format": "native-v1",
        }

    def latest_checkpoint_metrics(self) -> dict[str, object] | None:
        """Expose checkpoint costs without claiming publication or durability."""
        return (
            None
            if self._latest_checkpoint_metrics is None
            else dict(self._latest_checkpoint_metrics)
        )

    def current_tree_size(self) -> int:
        """Read the native graph's own count without detached population allocation."""
        return int(self._require_runtime().transport.call("metrics")["nodes"])

    def current_tree_branch_count(self) -> int:
        """Read actual native edges, including parallel edges."""
        return int(self._require_runtime().transport.call("metrics")["edges"])

    def current_tree_status(self) -> MorpionBootstrapTreeStatus:
        """Provide detached monitoring totals without reconstructing game states."""
        source = self.observations()
        depths: Counter[int] = Counter()
        expanded = 0
        for row in source.records(source.ids, states=False):
            depths[row["depth"]] += 1
            expanded += int(row["opening_complete"] and not row["terminal"])
        return MorpionBootstrapTreeStatus(
            num_nodes=len(source),
            num_expanded_nodes=expanded,
            min_depth_present=min(depths, default=None),
            max_depth_present=max(depths, default=None),
            depth_node_counts=dict(depths),
        )

    def rollout_outcome_policy(self) -> dict[str, Any] | None:
        """Expose the same immutable scientific policy as the Python runner."""
        return copy.deepcopy(self._selective_policy)

    def rollout_outcome_batch(self) -> dict[str, Any] | None:
        """Return compact outcomes under the existing application commit authority."""
        return (
            None
            if self._rollout_outcomes is None
            else self._rollout_outcomes.snapshot()
        )

    def action_comparison_policy(self) -> None:
        """Actor/action-comparison profiles are rejected at construction."""
        return

    def action_comparison_chunk(self) -> None:
        """No actor payload exists for the admitted all-child profile."""
        return

    def action_comparison_metrics(self) -> dict[str, object]:
        """No actor collection has occurred."""
        return {}

    def configure_action_comparisons(self, **_context: Any) -> None:
        """Match the absent-policy no-op used by the existing application caller."""

    def configure_rollout_outcomes(
        self, *, run_id: str, source_identity: Any, generation: int
    ) -> None:
        """Bind one private attempt using the existing scalar outcome collector."""
        from chipiron.environments.morpion.bootstrap.rollout_outcomes import (
            RolloutOutcomes,
        )

        require(
            self._selective_policy is not None and self._rollout_outcomes is None,
            "Outcome context missing or already bound.",
        )
        assert self._selective_policy is not None
        tracker = self._prediction_origins
        self._rollout_outcomes = RolloutOutcomes(
            run_id=run_id,
            source_identity=source_identity,
            generation=generation,
            policy=self._selective_policy,
            root_moves=0,
            active_model_sha256=None if tracker is None else tracker.model_sha256,
        )

    def bind_rollout_resources(self, resources: RolloutResources) -> None:
        """Use original managed limits between bounded complete native steps."""
        self._rollout_resources = resources

    def require_rollout_finalization_time(self) -> None:
        """Delegate finalization permission to the existing managed resource owner."""
        if self._rollout_resources is not None:
            self._rollout_resources.require_finalization_time()

    def accept_activation_drain(
        self,
        generation: int,
        checkpoint_sha256: str,
        *,
        model_bundle_path: Path | None = None,
    ) -> None:
        """Retain RAM only after the external owner accepts this actual checkpoint."""
        peer = self._require_runtime()
        tracker = self.prediction_origins()
        require(tracker is not None, "Missing native origin observations.")
        assert tracker is not None
        if model_bundle_path is not None:
            require(
                artifact_digest(model_bundle_path) == tracker.model_sha256,
                "Accepted model differs from live native evaluator.",
            )
        tracker.accept_checkpoint(generation, checkpoint_sha256)
        if model_bundle_path is not None:
            peer.bundle = model_bundle_path
        self.finish_accepted_job()

    def finish_accepted_job(self) -> None:
        """Release transient callbacks/resources only after external acceptance."""
        self._require_runtime()
        self._birth_callback = None
        self._growth_batch_feedback = None
        self._rollout_resources = None
        self._rollout_outcomes = None
        self._last_reevaluation_patch_apply_metrics = None

    def discard_uncommitted_runtime(self) -> None:
        """Drop the sole graph after failure; never silently fall back to another."""
        if self._runtime is not None:
            self._runtime.transport.close()
        self._runtime = None
        self._prediction_origins = None
        self._birth_callback = None
        self._growth_batch_feedback = None
        self._rollout_resources = None
        self._rollout_outcomes = None
        self._last_reevaluation_patch_apply_metrics = None
