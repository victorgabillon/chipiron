"""Current direct origins observed at Growth's existing native write boundary.

This is volatile transaction state, never an acceptance ledger. Only the existing
capsule and run-state commit authenticate its sealed form. No per-node history.
"""

# Receipt/count primitives reject bool-as-int and coercing subclasses.
# pylint: disable=unidiomatic-typecheck
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

from valanga.evaluations import Certainty, Value

from chipiron.bootstrap.observation import observed as observe_phase

from .generation_publication_io import artifact_digest, object_digest, require
from .pipeline_artifacts import MorpionReevaluationPatch
from .prediction_lineage import PatchDisposition, PredictionOrigin
from .reevaluation_transaction import GROWTH_NUMERIC_POLICY

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class DirectObservation:
    """Detached direct slot; revision counts successful native estimate stores.

    Terminal births have revision zero. Every estimate store, including an equal
    score, advances the node's revision. This record owns no search state.
    """

    node_id: str
    depth: int
    direct_value: Value | None
    terminal: bool
    revision: int

    def __post_init__(self) -> None:
        """Reject malformed receipts before they can qualify a write."""
        require(
            isinstance(self.node_id, str) and bool(self.node_id), "Missing node ID."
        )
        require(type(self.depth) is int and self.depth >= 0, "Invalid node depth.")
        require(type(self.revision) is int and self.revision >= 0, "Invalid revision.")
        require(type(self.terminal) is bool, "Invalid terminal observation.")
        require(
            self.direct_value is None or isinstance(self.direct_value, Value),
            "Invalid direct value observation.",
        )


def _direct(node: Any) -> Value | None:
    return (
        node.direct_value
        if isinstance(node, DirectObservation)
        else node.tree_evaluation.direct_value
    )


class _OriginAuditMap(dict[str, Any]):
    """Existing private origin storage with supported-write invalidation.

    Admission detaches old dictionary aliases. Deliberate base-dict/private memory
    bypass is outside this opt-in contract, as for the strict public-ID owner.
    """

    def __init__(
        self, source: Mapping[str, Any], changed: Callable[[str], None]
    ) -> None:
        """Detach prior aliases once at cold ownership admission."""
        super().__init__(source)
        self._changed = changed

    def __setitem__(self, key: str, value: Any) -> None:
        """Invalidate before replacing a stored entry."""
        self._changed(key)
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        """Invalidate before deleting a stored entry."""
        self._changed(key)
        super().__delitem__(key)

    def clear(self) -> None:
        """Invalidate every removed entry before clearing storage."""
        for key in self:
            self._changed(key)
        super().clear()

    def pop(self, key: str, *default: Any) -> Any:
        """Notify a supported removal, preserving dict refusal semantics."""
        self._changed(key)
        return super().pop(key, *default)

    def popitem(self) -> tuple[str, Any]:
        """Notify the actual last key before removal."""
        if not self:
            return super().popitem()
        key = next(reversed(self))
        self._changed(key)
        return super().popitem()

    def setdefault(self, key: str, default: Any = None) -> Any:
        """Route new defaults through the observed assignment."""
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args: Any, **kwargs: Any) -> None:
        """Observe each updated key without retaining update history."""
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def __or__(self, other: Any) -> Any:
        """Keep detached union results compatible with dictionary typing."""
        return super().__or__(other)

    def __ior__(self, other: Any) -> Any:
        """Preserve observed mutation for in-place dictionary union."""
        self.update(other)
        return self


@dataclass
class GrowthPredictionOrigins:
    """One private runner's last writes and inherited, authenticated current map."""

    generation: int = 1
    ema_alpha: float | None = None
    parent_checkpoint: str | None = None
    live_source: dict[str, Any] | None = None
    live_bindings: dict[str, dict[str, Any]] = field(default_factory=dict)
    live_applications: dict[str, dict[str, Any]] = field(default_factory=dict)
    creation: dict[str, int] = field(default_factory=dict)
    current: dict[str, PredictionOrigin] = field(default_factory=dict)
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    patch_bytes: dict[str, bytes] = field(default_factory=dict)
    writes: dict[str, tuple[str, str]] = field(default_factory=dict)
    scope_nodes: set[str] = field(default_factory=set)
    expected_values: dict[str, object] = field(default_factory=dict)
    model_sha256: str | None = None
    inference_sha256: str | None = None
    operation: str = "growth_birth"
    disposition: PatchDisposition | None = None
    patch: MorpionReevaluationPatch | None = None
    blend_evidence: dict[str, Any] | None = None
    repeated: tuple[str, ...] = ()
    blend_sha256: str | None = None
    revision: int = 0
    saved: tuple[str, int] | None = None
    valid: bool = True
    allowed_evaluator: object | None = None
    direct_epoch: str | None = None
    direct_revisions: dict[str, int] = field(default_factory=dict)
    prepared_direct_patch: tuple[str, tuple[str, ...]] | None = None
    imported_origins: frozenset[str] = frozenset()
    imported_source: dict[str, Any] | None = None
    source_values: dict[str, Any] = field(default_factory=dict)

    _owned_runtime: Any = field(default=None, init=False, repr=False, compare=False)
    _owned_registry: Any = field(default=None, init=False, repr=False, compare=False)
    _owned_valid: bool = field(default=False, init=False, repr=False, compare=False)
    _owned_shadow: bool = field(default=True, init=False, repr=False, compare=False)
    _owned_dirty: set[str] = field(
        default_factory=set, init=False, repr=False, compare=False
    )
    _owned_dirty_limit: int = field(default=0, init=False, repr=False, compare=False)
    mutation_revision: int = field(default=0, init=False)

    def __setattr__(self, name: str, value: object) -> None:
        """Revoke incremental authority when an observed container is replaced."""
        if (
            name in {"expected_values", "current", "writes"}
            and getattr(self, "_owned_runtime", None) is not None
        ):
            object.__setattr__(self, "_owned_valid", False)
            self.mutation_revision += 1
        if (
            name in {"model_sha256", "inference_sha256", "allowed_evaluator"}
            and getattr(self, "_owned_runtime", None) is not None
        ):
            self.mutation_revision += 1
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        """Revoke proof when supported code removes an observed container."""
        if (
            name in {"expected_values", "current", "writes"}
            and self._owned_runtime is not None
        ):
            self._owned_valid = False
            self.mutation_revision += 1
        object.__delattr__(self, name)

    def _origin_changed(self, key: str) -> None:
        self.mutation_revision += 1
        if len(self._owned_dirty) >= self._owned_dirty_limit:
            self._owned_valid = False
            self._owned_dirty.clear()
        if self._owned_valid:
            self._owned_dirty.add(key)

    def _observe_owned_node(self, node: Any, present: bool) -> None:
        key = str(node.id)
        if present:
            self._require_owned_evaluation(node)
            if node.tree_evaluation.direct_value_observer_owner is None:
                node.tree_evaluation.bind_direct_value_observer(
                    self, lambda: self._origin_changed(key)
                )
        self._origin_changed(key)

    def _require_owned_evaluation(self, node: Any) -> None:
        from anemone.node_evaluation.tree.adversarial.node_adversarial_evaluation import (
            NodeAdversarialEvaluation,
        )
        from anemone.node_evaluation.tree.adversarial.node_minmax_evaluation import (
            NodeMinmaxEvaluation,
        )
        from anemone.node_evaluation.tree.node_tree_evaluation import NodeTreeEvaluation
        from anemone.node_evaluation.tree.single_agent.node_max_evaluation import (
            NodeMaxEvaluation,
        )
        from anemone.node_evaluation.tree.single_agent.node_single_agent_evaluation import (
            NodeSingleAgentEvaluation,
        )
        from anemone.nodes.algorithm_node.algorithm_node import AlgorithmNode

        require(
            type(node) is AlgorithmNode
            and type(node.tree_evaluation)
            in (
                NodeTreeEvaluation,
                NodeMaxEvaluation,
                NodeSingleAgentEvaluation,
                NodeMinmaxEvaluation,
                NodeAdversarialEvaluation,
            ),
            "Incremental origins require concrete owned evaluations.",
        )
        require(
            callable(getattr(node.tree_evaluation, "bind_direct_value_observer", None)),
            "Anemone direct ownership capability is unavailable.",
        )
        observer_owner = getattr(
            node.tree_evaluation, "direct_value_observer_owner", None
        )
        require(
            observer_owner is None or observer_owner is self,
            "Direct value observation is already bound.",
        )

    def enable_owned_audit(
        self, runtime: Any, *, shadow: bool = True, max_dirty: int = 4096
    ) -> None:
        """Opt in after independent full validation; shadow retains the full oracle.

        Only direct provenance is covered. Physical state, topology, backed values
        and eligibility still require their existing independent validation.
        """
        require(self._owned_runtime is None, "Origin ownership is already bound.")
        require(type(max_dirty) is int and max_dirty > 0, "Invalid dirty-origin bound.")
        registry = runtime.tree.descendants
        require(registry.strict_public_ids, "Incremental origins require strict IDs.")
        self.audit(runtime)
        nodes = runtime._nodes_by_public_id()  # pylint: disable=protected-access
        for node in nodes.values():
            self._require_owned_evaluation(node)
        self._owned_dirty_limit = max_dirty
        try:
            for node in nodes.values():
                self._observe_owned_node(node, True)
            registry.bind_membership_observer(self._observe_owned_node)
            self.expected_values = _OriginAuditMap(
                self.expected_values, self._origin_changed
            )
            self.current = _OriginAuditMap(self.current, self._origin_changed)
            self.writes = _OriginAuditMap(self.writes, self._origin_changed)
        except BaseException:
            registry.invalidate_public_node_lookup()
            raise
        self._owned_registry = registry
        self._owned_runtime = runtime
        self._owned_shadow = shadow
        self._owned_dirty.clear()
        self._owned_valid = True

    def audit_owned(self, runtime: Any) -> None:
        """Validate dirty direct origins, with optional independent complete oracle.

        Unsupported/replaced owners, lost bounded hints and map replacement retain
        complete audits. Dirty observations are never cleared after partial failure.
        """
        if (
            not self._owned_valid
            or runtime is not self._owned_runtime
            or runtime.tree.descendants is not self._owned_registry
        ):
            self.audit(runtime)
            return
        require(self.valid, "Prediction-origin transaction was invalidated.")
        require(
            self.blend_evidence is None
            or object_digest(self.blend_evidence) == self.blend_sha256,
            "EMA application evidence changed.",
        )
        nodes = runtime._nodes_by_public_id()  # pylint: disable=protected-access
        require(
            len(self.expected_values) == len(nodes), "Unobserved node birth or removal."
        )
        try:
            for key in self._owned_dirty:
                node = nodes.get(key)
                require(
                    (node is not None) == (key in self.expected_values),
                    "Unobserved node birth or removal.",
                )
                if node is not None:
                    value = node.tree_evaluation.direct_value
                    require(
                        value is self.expected_values[key],
                        "Direct value changed outside observed Growth writes.",
                    )
                    if value is not None and value.certainty == Certainty.ESTIMATE:
                        require(
                            key in self.current or key in self.writes,
                            "Direct estimate has no actual write origin.",
                        )
            if self._owned_shadow:
                self.audit(runtime)
        except BaseException:
            self._owned_valid = False
            raise
        self._owned_dirty.clear()

    def accept_checkpoint(self, generation: int, checkpoint_sha256: str) -> None:
        """Start the next owned observation scope after the sealed state committed.

        The receipt session verifies authority; sealing has already assigned every
        write its authenticated origin. Keep those origins and native Value objects,
        while dropping the previous attempt's patch so it cannot be applied twice.
        """
        require(
            self.valid
            and self.generation == generation
            and self.saved == (checkpoint_sha256, self.revision),
            "Retained observations differ from the accepted checkpoint.",
        )
        self.generation = generation + 1
        self.parent_checkpoint = checkpoint_sha256
        self.finish_accepted_observations()

    def finish_accepted_observations(self, *, prune: bool = True) -> None:
        """Clear one authenticated observation scope without rebasing a checkpoint.

        The caller must finalize observed origins and authenticate acceptance first.
        Native values, current origins and actual checkpoint identity stay intact.
        """
        # A cold reader retains only current event evidence. Warm jobs must not
        # accumulate superseded writes/patch payloads over the worker lifetime.
        # Historical evidence remains in the immutable accepted capsules.
        if prune:
            needed = {origin.evidence_sha256 for origin in self.current.values()}
            self.evidence = {sha: self.evidence[sha] for sha in needed}
            patches = {
                event["application" if "application" in event else "receipt"][
                    "content_sha256"
                ]
                for event in self.evidence.values()
                if event["kind"] in {"accepted_patch", "ema_patch_v1"}
            }
            patches.update(self.live_applications)
            self.patch_bytes = {sha: self.patch_bytes[sha] for sha in patches}
        self.writes.clear()
        self.scope_nodes.clear()
        self.patch = None
        self.disposition = None
        self.blend_evidence = None
        self.blend_sha256 = None
        self.repeated = ()
        self.saved = None
        self.prepared_direct_patch = None
        self.operation = "growth_birth"
        self.live_source = None

    def require_blend_config(self, alpha: float) -> None:
        """EMA is fixed at genesis; old tracked runs are not silently migrated."""
        require(
            alpha == (1.0 if self.ema_alpha is None else self.ema_alpha),
            "Tracked EMA coefficient differs from immutable genesis configuration.",
        )

    def bind_model(self, model: Path, evaluator: object) -> None:
        """Bind the actual loaded bytes; a requested evaluator is never an origin."""
        self.model_sha256 = artifact_digest(model)
        if self.ema_alpha is not None:
            from .prediction_ema import inference_identity

            self.inference_sha256 = inference_identity(evaluator, model)

    def observe(self, node: Any, value: Any) -> None:
        """Record a successful native direct store, including an equal score."""
        require(self.valid, "Prediction-origin transaction was invalidated.")
        self._record(str(node.id), value)

    def _record(self, key: str, value: Value | None) -> None:
        """Share scientific write policy between Python and detached receipts."""
        self.revision += 1
        self.expected_values[key] = value
        self.scope_nodes.add(key)
        if value is not None and value.certainty == Certainty.ESTIMATE:
            require(self.model_sha256 is not None, "Neural write has no loaded model.")
            assert self.model_sha256 is not None
            require(
                self.operation == "full_refresh" or key not in self.creation,
                "Uninstrumented rewrite of an existing direct estimate during Growth.",
            )
            self.writes[key] = (self.operation, self.model_sha256)
        else:
            self.current.pop(key, None)
            self.writes.pop(key, None)

    def _observations(
        self, observations: Mapping[str, DirectObservation], epoch: str | None
    ) -> None:
        require(
            isinstance(epoch, str) and bool(epoch) and epoch == self.direct_epoch,
            "Stale native graph epoch.",
        )
        require(
            all(key == row.node_id for key, row in observations.items()),
            "Native observation IDs differ.",
        )

    def bind_direct_observations(
        self,
        observations: Mapping[str, DirectObservation],
        *,
        epoch: str,
        restored: bool = False,
    ) -> None:
        """Bind fresh genesis or an externally authenticated complete cold snapshot.

        Restoration does not grant acceptance: the caller must first authenticate
        the saved values, creation/current origin maps and evidence. A new public
        epoch is mandatory; native per-node revisions survive restoration.
        """
        require(isinstance(epoch, str) and bool(epoch), "Invalid native graph epoch.")
        require(epoch != self.direct_epoch, "Restoration needs a fresh graph epoch.")
        require(self.valid and self.patch is None, "Unsettled prediction observations.")
        require(
            all(key == row.node_id for key, row in observations.items()),
            "Native observation IDs differ.",
        )
        if restored:
            require(
                self.direct_epoch is not None
                and set(self.direct_revisions) == set(observations),
                "Restored native token inventory is missing.",
            )
            require(
                set(observations) == set(self.creation) == set(self.expected_values)
                and all(
                    row.direct_value == self.expected_values[key]
                    for key, row in observations.items()
                ),
                "Restored direct inventory or values differ.",
            )
            require(
                {
                    key
                    for key, row in observations.items()
                    if row.direct_value is not None
                    and row.direct_value.certainty == Certainty.ESTIMATE
                }
                == set(self.current),
                "Restored direct origin coverage differs.",
            )
            require(not self.writes, "Unaccepted writes cannot be rebound.")
            require(
                self.direct_revisions
                == {key: row.revision for key, row in observations.items()},
                "Restored native revisions differ.",
            )
            self.direct_epoch = epoch
            self.direct_revisions = {
                key: row.revision for key, row in observations.items()
            }
            self.expected_values = {
                key: row.direct_value for key, row in observations.items()
            }
        else:
            require(
                len(observations) == 1
                and not self.expected_values
                and not self.direct_revisions
                and not self.creation
                and not self.current,
                "Not a fresh native root birth.",
            )
            self.direct_epoch = epoch
            self.operation = "genesis"
            self.observe_direct(next(iter(observations.values())), epoch=epoch)

    def observe_direct(self, row: DirectObservation, *, epoch: str) -> None:
        """Record an actual native birth/refresh receipt, including equal scores."""
        self._observations({row.node_id: row}, epoch)
        require(self.valid, "Prediction-origin transaction was invalidated.")
        expected = self.direct_revisions.get(row.node_id, 0)
        if (
            row.direct_value is not None
            and row.direct_value.certainty == Certainty.ESTIMATE
        ):
            expected += 1
        require(row.revision == expected, "Unobserved native direct write.")
        require(
            row.node_id not in self.direct_revisions
            or (
                row.direct_value is not None
                and row.direct_value.certainty == Certainty.ESTIMATE
            ),
            "Repeated native birth requires an explicit patch receipt.",
        )
        self._record(row.node_id, row.direct_value)
        self.direct_revisions[row.node_id] = row.revision

    def audit_direct(
        self, observations: Mapping[str, DirectObservation], *, epoch: str
    ) -> None:
        """Check complete owned inventory, including writes that kept the same value."""
        self._observations(observations, epoch)
        require(self.valid, "Prediction-origin transaction was invalidated.")
        require(
            self.blend_evidence is None
            or object_digest(self.blend_evidence) == self.blend_sha256,
            "EMA application evidence changed.",
        )
        require(
            set(observations)
            == set(self.expected_values)
            == set(self.direct_revisions),
            "Unobserved node birth or removal.",
        )
        for key, row in observations.items():
            self._owned_direct(key, row)
            if (
                row.direct_value is not None
                and row.direct_value.certainty == Certainty.ESTIMATE
            ):
                require(
                    key in self.current or key in self.writes,
                    "Direct estimate has no actual write origin.",
                )

    def _owned_direct(self, key: str, node: Any) -> Value | None:
        value = _direct(node)
        owned = (
            node.revision == self.direct_revisions.get(key)
            and value == self.expected_values.get(key)
            if isinstance(node, DirectObservation)
            else value is self.expected_values.get(key)
        )
        require(owned, "EMA predecessor changed outside owned writes.")
        return value

    def attach(
        self, runtime: Any, *, fresh: bool = False, rollback: bool = False
    ) -> None:
        """Observe the existing native store; never replace its scoring or propagation.

        Fresh construction evaluates exactly its newly created root before returning.
        That one birth is qualified by the constructor, not an imported local stamp.
        Subsequent writes are observed at the native store itself.
        """
        direct = getattr(runtime, "direct_observations", None)
        if callable(direct):
            observations, epoch = cast(
                "Callable[[], tuple[Mapping[str, DirectObservation], str]]", direct
            )()
            if fresh:
                self.bind_direct_observations(observations, epoch=epoch)
            else:
                require(
                    set(observations) == set(self.creation),
                    "Restored origin inventory differs.",
                )
                require(
                    {
                        key
                        for key, row in observations.items()
                        if row.direct_value is not None
                        and row.direct_value.certainty == Certainty.ESTIMATE
                    }
                    == set(self.current),
                    "Restored direct origin coverage differs.",
                )
                require(
                    not self.expected_values
                    or all(
                        row.direct_value == self.expected_values.get(key)
                        for key, row in observations.items()
                    ),
                    "Restored direct values differ from accepted observations.",
                )
                require(
                    not self.source_values
                    or all(
                        row.direct_value is None
                        or self.source_values.get(key) == row.direct_value.score
                        for key, row in observations.items()
                    ),
                    "Restored direct values differ from authenticated source.",
                )
                require(
                    not self.direct_revisions
                    or self.direct_revisions
                    == {key: row.revision for key, row in observations.items()},
                    "Restored direct write revisions differ.",
                )
                self.expected_values = {
                    key: row.direct_value for key, row in observations.items()
                }
                self.direct_revisions = {
                    key: row.revision for key, row in observations.items()
                }
                self.direct_epoch = epoch
            return
        nodes = runtime._nodes_by_public_id()  # pylint: disable=protected-access
        if fresh:
            require(len(nodes) == 1 and not self.creation, "Not a fresh root birth.")
            root = runtime.tree.root_node
            require(
                root.tree_evaluation.direct_evaluation_version is not None,
                "Fresh native root was not evaluated.",
            )
            self.operation = "genesis"
            self.observe(root, root.tree_evaluation.direct_value)
        elif rollback:
            require(
                set(nodes) == set(self.expected_values)
                and all(
                    node.tree_evaluation.direct_value == self.expected_values[key]
                    for key, node in nodes.items()
                ),
                "Native rollback differs from saved prediction observations.",
            )
            # Deserialization creates new immutable Value objects. This is the
            # existing checkpoint rollback, not a new prediction or origin.
            self.expected_values = {
                key: node.tree_evaluation.direct_value for key, node in nodes.items()
            }
        else:
            require(
                set(nodes) == set(self.creation), "Restored origin inventory differs."
            )
            estimates = {
                key
                for key, node in nodes.items()
                if node.tree_evaluation.direct_value is not None
                and node.tree_evaluation.direct_value.certainty == Certainty.ESTIMATE
            }
            require(
                estimates == set(self.current),
                "Restored direct origin coverage differs.",
            )
            self.expected_values = {
                key: node.tree_evaluation.direct_value for key, node in nodes.items()
            }
        evaluator = runtime.tree_manager.node_evaluator
        self.allowed_evaluator = evaluator.master_state_value_evaluator
        original = evaluator._store_direct_value  # pylint: disable=protected-access

        def store(*, node: Any, value: Any) -> None:
            require(
                evaluator.master_state_value_evaluator is self.allowed_evaluator,
                "Evaluator changed outside the owned model binding.",
            )
            try:
                original(node=node, value=value)
                self.observe(node, value)
            except BaseException:
                self.valid = False
                raise

        evaluator._store_direct_value = store  # pylint: disable=protected-access

    def apply_patch(
        self,
        runtime: Any,
        patch: MorpionReevaluationPatch,
        protected: tuple[str, ...],
        result: Any,
        nodes: Mapping[str, Any] | None = None,
        *,
        observations: Mapping[str, DirectObservation] | None = None,
        epoch: str | None = None,
    ) -> None:
        """Partition native applied/missing results, preserving certificate semantics."""
        require(
            self.patch is None, "Only one pending patch belongs to a Growth commit."
        )
        require(
            not result.skipped_node_ids, "Unqualified native skipped prediction IDs."
        )
        if observations is not None:
            require(nodes is None, "Ambiguous native observation source.")
            self._check_direct_patch(patch, protected, result, observations, epoch)
            nodes = observations
        missing = set(result.missing_node_ids)
        skipped = set(protected) | set(self.repeated)
        if nodes is None:
            nodes = cast(
                "dict[str, Any]",
                runtime._nodes_by_public_id(),  # pylint: disable=protected-access
            )
        applied: list[str] = []
        reused: list[str] = []
        for row in patch.rows:
            if row.node_id in missing or row.node_id in skipped:
                continue
            node = nodes[row.node_id]
            value = _direct(node)
            if row.metadata.get("source") == "active_model_reevaluation":
                require(
                    value is not None and value.certainty == Certainty.ESTIMATE,
                    "Native prediction did not produce a direct estimate.",
                )
                assert value is not None
                applied.append(row.node_id)
                # External model generations are not Anemone's local counter.
                if not isinstance(node, DirectObservation):
                    node.tree_evaluation.direct_evaluation_version = None
                # The accepted receipt supplies the patch model at sealing, never
                # the evaluator currently loaded by Growth.
                if self.blend_evidence is not None:
                    require(
                        value.score
                        == self.blend_evidence["updates"][row.node_id]["value"],
                        "Native EMA write differs from the planned arithmetic.",
                    )
                self.writes[row.node_id] = (
                    "accepted_patch" if self.blend_evidence is None else "ema_patch_v1",
                    "",
                )
            else:
                require(
                    value is not None and value.certainty == Certainty.TERMINAL,
                    "Certified reuse did not preserve a terminal value.",
                )
                reused.append(row.node_id)
                self.current.pop(row.node_id, None)
                self.writes.pop(row.node_id, None)
            self.expected_values[row.node_id] = value
            if isinstance(node, DirectObservation):
                self.direct_revisions[row.node_id] = node.revision
            self.scope_nodes.add(row.node_id)
            self.revision += 1
        disposition = PatchDisposition(
            tuple(applied),
            protected,
            tuple(result.missing_node_ids),
            tuple(reused),
            self.repeated,
        )
        disposition.validate(tuple(row.node_id for row in patch.rows))
        require(
            result.applied_count == len(applied) + len(reused),
            "Native applied count differs from observed IDs.",
        )
        self.disposition, self.patch = disposition, patch
        self.prepared_direct_patch = None

    def _check_direct_patch(
        self,
        patch: MorpionReevaluationPatch,
        protected: tuple[str, ...],
        result: Any,
        observations: Mapping[str, DirectObservation],
        epoch: str | None,
    ) -> None:
        """Validate complete post-write receipts before recording any patch effects."""
        self._observations(observations, epoch)
        require(
            self.blend_evidence is None
            or object_digest(self.blend_evidence) == self.blend_sha256,
            "EMA application evidence changed.",
        )
        require(
            self.prepared_direct_patch == (object_digest(asdict(patch)), protected),
            "Native patch has no matching preflight.",
        )
        require(
            set(observations) == set(self.expected_values), "Patch inventory changed."
        )
        skipped = set(protected) | set(self.repeated) | set(result.missing_node_ids)
        rows = {row.node_id: row for row in patch.rows if row.node_id not in skipped}
        require(set(rows) <= set(observations), "Applied native node is absent.")
        require(
            set(result.missing_node_ids)
            == {row.node_id for row in patch.rows if row.node_id not in observations},
            "Native missing disposition differs.",
        )
        require(result.applied_count == len(rows), "Native applied count differs.")
        PatchDisposition(
            tuple(
                key
                for key, row in rows.items()
                if row.metadata.get("source") == "active_model_reevaluation"
            ),
            protected,
            tuple(result.missing_node_ids),
            tuple(
                key
                for key, row in rows.items()
                if row.metadata.get("source") == "terminal_existing_value"
            ),
            self.repeated,
        ).validate(tuple(row.node_id for row in patch.rows))
        for key, observed in observations.items():
            row = rows.get(key)
            if row is None:
                self._owned_direct(key, observed)
                continue
            model = row.metadata.get("source") == "active_model_reevaluation"
            expected = self.direct_revisions[key] + int(model)
            value = observed.direct_value
            score = (
                self.blend_evidence["updates"][key]["value"]
                if model and self.blend_evidence is not None
                else row.direct_value
            )
            require(
                observed.revision == expected
                and value is not None
                and value.score == score
                and value.certainty
                == (Certainty.ESTIMATE if model else Certainty.TERMINAL),
                "Native direct receipt differs from the planned write.",
            )

    def preflight_patch(
        self,
        runtime: Any,
        patch: MorpionReevaluationPatch,
        blend: float,
        protected: tuple[str, ...] = (),
        nodes: Mapping[str, Any] | None = None,
        *,
        observations: Mapping[str, DirectObservation] | None = None,
        epoch: str | None = None,
    ) -> None:
        """Reject unsupported writes before any native mutation."""
        require(
            self.patch is None and self.valid,
            "Invalid or already applied prediction transaction.",
        )
        self.require_blend_config(blend)
        require(
            len({row.node_id for row in patch.rows}) == len(patch.rows),
            "Duplicate prediction patch IDs.",
        )
        if observations is not None:
            require(
                nodes is None and epoch is not None,
                "Ambiguous native observation source.",
            )
            assert epoch is not None
            self.audit_direct(observations, epoch=epoch)
            nodes = observations
        if nodes is None:
            nodes = cast(
                "dict[str, Any]",
                runtime._nodes_by_public_id(),  # pylint: disable=protected-access
            )
        for row in patch.rows:
            if (
                row.metadata.get("source") == "terminal_existing_value"
                and row.node_id in nodes
            ):
                node = nodes[row.node_id]
                value = _direct(node)
                terminal = (
                    node.terminal
                    if isinstance(node, DirectObservation)
                    else node.state.is_game_over()
                )
                require(
                    terminal
                    and value is not None
                    and value.certainty == Certainty.TERMINAL
                    and value.score == row.direct_value,
                    "Fabricated certified-value reuse.",
                )
            model = row.metadata.get("source") == "active_model_reevaluation"
            terminal = row.metadata.get("source") == "terminal_existing_value"
            require(
                row.backed_up_value is None
                and (
                    (model and row.is_exact is False and row.is_terminal is False)
                    or (terminal and row.is_exact is True and row.is_terminal is True)
                ),
                "Unqualified direct prediction source.",
            )
            if model:
                require(
                    row.metadata.get("numeric_policy") == GROWTH_NUMERIC_POLICY,
                    "Prediction patch requires the existing Growth numeric recipe.",
                )

        if blend < 1:
            self._plan_blend(nodes, patch, blend, protected)
        if observations is not None:
            self.prepared_direct_patch = (object_digest(asdict(patch)), protected)

    def _plan_blend(
        self,
        nodes: Mapping[str, Any],
        patch: MorpionReevaluationPatch,
        alpha: float,
        protected: tuple[str, ...],
    ) -> None:
        """Capture committed operands and suppress repeated model observations."""
        from .prediction_ema import (
            CONTRACT,
            ORIGIN_KIND,
            blend_value,
            observation,
            predecessor,
        )
        from .reevaluation_transaction import TRANSACTION_KEY

        require(
            self.parent_checkpoint is not None,
            "EMA requires committed tracked genesis.",
        )
        assert self.parent_checkpoint is not None
        envelope = patch.metadata.get(TRANSACTION_KEY)
        require(
            isinstance(envelope, dict), "EMA proposal lacks its admitted transaction."
        )
        assert isinstance(envelope, dict)
        model = envelope.get("model")
        require(isinstance(model, dict), "EMA proposal lacks its accepted model.")
        assert isinstance(model, dict)
        require(
            model.get("sha256") == self.model_sha256
            and model.get("generation") == patch.evaluator_generation,
            "EMA proposal does not identify the loaded accepted evaluator.",
        )
        assert self.model_sha256 is not None
        require(
            self.inference_sha256 is not None, "EMA has no loaded inference identity."
        )
        assert self.inference_sha256 is not None
        models = {self.model_sha256: self.inference_sha256}
        identity = observation(self.inference_sha256, self.native_recipe())
        predecessors: dict[str, Any] = {}
        updates: dict[str, Any] = {}
        repeated: dict[str, Any] = {}
        for row in patch.rows:
            key = row.node_id
            if (
                key not in nodes
                or key in protected
                or row.metadata.get("source") != "active_model_reevaluation"
            ):
                continue
            node = nodes[key]
            value = self._owned_direct(key, node)
            depth = (
                node.depth if isinstance(node, DirectObservation) else node.tree_depth
            )
            require(
                row.metadata.get("tree_depth") == depth,
                "EMA prediction uses another depth convention.",
            )
            origin = self.current.get(key)
            require(
                (origin is not None) == (value is not None),
                "EMA predecessor has no authenticated origin.",
            )
            previous = None if value is None else value.score
            count = 0 if origin is None else 1
            previous_observation = None
            if origin is not None:
                prior = self.evidence[origin.evidence_sha256]
                inference = prior["inference_sha256"]
                require(
                    models.setdefault(origin.evaluator_sha256, inference) == inference,
                    "Same authenticated model has different inference identities.",
                )
                previous_observation = observation(
                    inference, origin.numeric_recipe_sha256
                )
                if origin.kind == ORIGIN_KIND:
                    count = self.evidence[origin.evidence_sha256]["blend"]["updates"][
                        key
                    ]["observations"]
            origin_sha = None if origin is None else object_digest(asdict(origin))
            if origin is not None:
                assert origin_sha is not None
                predecessors[origin_sha] = asdict(origin)
            commitment = predecessor(
                key,
                self.parent_checkpoint,
                origin,
                previous,
                count,
                live_source=self.live_source,
            )
            if previous_observation == identity:
                repeated[key] = {
                    "predecessor": commitment,
                    "previous_origin": origin_sha,
                    "observation": identity,
                    "value": previous,
                    "observations": count,
                }
            else:
                updates[key] = {
                    "predecessor": commitment,
                    "previous_origin": origin_sha,
                    "previous": previous,
                    "prediction": row.direct_value,
                    "value": blend_value(previous, row.direct_value, alpha),
                    "observations": count + 1,
                }
        self.repeated = tuple(repeated)
        self.blend_evidence = {
            "contract": CONTRACT,
            "parent_checkpoint": self.parent_checkpoint,
            "models": models,
            "predecessors": predecessors,
            "updates": updates,
            "repeated": repeated,
            **(
                {"live_source": self.live_source}
                if self.live_source is not None
                else {}
            ),
        }

        self.blend_sha256 = object_digest(self.blend_evidence)

    def checkpoint(self, runtime: Any, path: Path) -> None:
        """Bind the observation revision to the exact successfully written checkpoint."""
        self.audit(runtime)
        self.saved = (artifact_digest(path), self.revision)

    @observe_phase("origins.audit")
    def audit(self, runtime: Any) -> None:
        """Refuse unobserved mutations rather than authenticating a proposed map."""
        require(self.valid, "Prediction-origin transaction was invalidated.")
        require(
            self.blend_evidence is None
            or object_digest(self.blend_evidence) == self.blend_sha256,
            "EMA application evidence changed.",
        )
        direct = getattr(runtime, "direct_observations", None)
        if callable(direct):
            observations, epoch = cast(
                "Callable[[], tuple[Mapping[str, DirectObservation], str]]", direct
            )()
            self.audit_direct(observations, epoch=epoch)
            return
        nodes = runtime._nodes_by_public_id()  # pylint: disable=protected-access
        require(
            set(self.expected_values) == set(nodes), "Unobserved node birth or removal."
        )
        for key, node in nodes.items():
            require(
                node.tree_evaluation.direct_value is self.expected_values[key],
                "Direct value changed outside observed Growth writes.",
            )
            if node.tree_evaluation.direct_value is not None and (
                node.tree_evaluation.direct_value.certainty == Certainty.ESTIMATE
            ):
                require(
                    key in self.current or key in self.writes,
                    "Direct estimate has no actual write origin.",
                )

    def native_recipe(self) -> str:
        """Hash the existing numerical rule independently of evaluator identity."""
        return object_digest({"numeric_policy": GROWTH_NUMERIC_POLICY})

    def fork(self) -> GrowthPredictionOrigins:
        """Snapshot volatile maps for the existing native node-budget rollback."""
        return replace(
            self,
            creation=dict(self.creation),
            current=dict(self.current),
            evidence=dict(self.evidence),
            patch_bytes=dict(self.patch_bytes),
            live_bindings=dict(self.live_bindings),
            live_applications=dict(self.live_applications),
            writes=dict(self.writes),
            scope_nodes=set(self.scope_nodes),
            expected_values=dict(self.expected_values),
            direct_revisions=dict(self.direct_revisions),
            live_source=None
            if self.live_source is None
            else {**self.live_source, "source": dict(self.live_source["source"])},
            blend_evidence=None
            if self.blend_evidence is None
            else dict(self.blend_evidence),
        )
