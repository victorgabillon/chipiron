"""Immutable, replayable observations from native selective Growth reports.

This module owns evidence and deterministic consumption, never publication or a
learning objective. A chunk is authoritative only when its digest is bound by the
existing committed Growth publication. Parent anchors are self-contained and
interned per chunk; continuation witnesses contain full moves and D4 orientation
changes, not copies of boards or search values.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, cast

from atomheart.games.morpion import MorpionStateCheckpointCodec
from atomheart.games.morpion.dynamics import transform_action_rooted
from dacite import Config, from_dict

from chipiron.environments.morpion.learning.state_identity import (
    canonical_key,
    is_validation_identity,
)
from chipiron.environments.morpion.symmetry import transform_morpion_state
from chipiron.environments.morpion.types import (
    MorpionAction,
    MorpionDynamics,
    MorpionState,
)

if TYPE_CHECKING:
    from anemone.rollouts.report import RolloutExpansionReport, RolloutPathReport

CONTRACT = "morpion_action_comparisons_v1"
KEY = "action_comparisons"
CHUNK_PATH = "action_comparisons/observations.json"
# Dacite needs runtime generic aliases when decoding nested immutable tuples.
Identity = tuple[tuple[str, str], ...]
StateRef = tuple[int, tuple[int, ...]]
ActionTuple = tuple[int, int, int, int]
_STOP_REASONS = frozenset({
    "action_selector_stop",
    "max_extra_steps",
    "terminal",
    "no_legal_actions",
    "existing_node",
    "branch_budget_exhausted",
})


class ActionComparisonError(ValueError):
    """Native evidence, replay, or immutable identity is inconsistent."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ActionComparisonError(message)


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _digest(value: object) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _integer(value: object, *, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _identity(value: Mapping[str, str]) -> Identity:
    _require(
        bool(value)
        and all(
            isinstance(k, str) and k and isinstance(v, str) and v
            for k, v in value.items()
        ),
        "Missing evidence identity",
    )
    return tuple(sorted(value.items()))


def _policy(value: Mapping[str, str]) -> Identity:
    _require(
        {"allocation", "continuation", "continuation_snapshot"} <= value.keys(),
        "Missing allocation or continuation policy snapshot identity",
    )
    return _identity(value)


def _action(value: object) -> MorpionAction:
    _require(
        isinstance(value, tuple | list) and len(value) == 4,
        "Full Morpion action required",
    )
    action = tuple(cast("tuple[int, int, int, int]", value))
    _require(
        all(_integer(x, minimum=-(2**31)) for x in action)
        and 0 <= action[0] < 4
        and 0 <= action[3] < 5,
        "Invalid full Morpion action",
    )
    return cast("MorpionAction", action)


def _same_position(left: MorpionState, right: MorpionState) -> bool:
    return (
        left.variant == right.variant
        and left.moves == right.moves
        and left.points == right.points
        and left.used_unit_segments == right.used_unit_segments
        and left.dir_usage_entries == right.dir_usage_entries
        and left.played_moves == right.played_moves
    )


def _orientation(left: MorpionState, right: MorpionState) -> int:
    for symmetry in range(8):
        if _same_position(transform_morpion_state(left, symmetry), right):
            return symmetry
    message = "Native child does not match the legally replayed action under rooted D4"
    raise ActionComparisonError(message)


def _canonical_transform(state: MorpionState) -> int:
    return min(
        range(8),
        key=lambda symmetry: transform_morpion_state(state, symmetry).played_moves,
    )


@dataclass(frozen=True, slots=True)
class EvidenceNode:
    """Only the live structural fields the collector needs; no search values."""

    state: MorpionState
    depth: int
    children: Mapping[MorpionAction, str]


@dataclass(frozen=True, slots=True)
class ParentEvidence:
    """Interned compact legal replay anchor in its original native orientation."""

    anchor_id: str
    state_ref: StateRef
    canonical_parent_id: str
    canonical_transform: int
    legal_actions: tuple[ActionTuple, ...]

    def state(self, *, canonical: bool = False) -> MorpionState:
        """Reconstruct without historical trees, models or evaluator datasets."""
        state = MorpionDynamics().wrap_atomheart_state(
            MorpionStateCheckpointCodec().load_anchor_ref(self.state_ref)
        )
        return (
            transform_morpion_state(state, self.canonical_transform)
            if canonical
            else state
        )


@dataclass(frozen=True, slots=True)
class InitialChildEvidence:
    """One actual initial edge, including unallocated actions and transpositions."""

    action: ActionTuple
    child_node_id: str
    child_symmetry: int


@dataclass(frozen=True, slots=True)
class ContinuationEdgeEvidence:
    """A complete move in the parent's native orientation and actual child frame."""

    parent_node_id: str
    action: ActionTuple
    child_node_id: str
    child_symmetry: int
    materialized: bool
    created_node: bool


@dataclass(frozen=True, slots=True)
class ActionOutcome:
    """An achieved endpoint captured before subsequent Growth can change values."""

    initial_action: ActionTuple
    initial_child_id: str
    continuation_edges: tuple[ContinuationEdgeEvidence, ...]
    endpoint_node_id: str
    endpoint_depth: int
    endpoint_moves: int
    endpoint_legal_action_count: int
    endpoint_branch_count: int
    stop_reason: str
    reported_terminal: bool | None
    completed: bool
    continuation_executed: bool

    @property
    def terminal_return(self) -> int | None:
        """Absolute played moves excluding the Greek cross; never add one."""
        return self.endpoint_moves if self.completed else None


@dataclass(frozen=True, slots=True)
class ActionObservation:
    """One allocation event; repeated parent/action observations remain distinct."""

    observation_id: str
    generation: int
    step: int
    allocation_index: int
    execution_identity: Identity
    policy_identity: Identity
    parent_node_id: str
    parent_depth: int
    parent_anchor_id: str
    candidate_actions: tuple[ActionTuple, ...]
    selected_actions: tuple[ActionTuple, ...]
    requested_initial_count: int
    initial_budget_exhausted: bool
    initial_children: tuple[InitialChildEvidence, ...]
    outcomes: tuple[ActionOutcome, ...]

    @property
    def status(self) -> str:
        """Keep interrupted and single-action events explicit in the raw corpus."""
        if self.initial_budget_exhausted:
            return "initial_budget_exhausted"
        if len(self.selected_actions) < 2:
            return "insufficient_actions"
        if len(self.outcomes) != len(self.selected_actions) or not all(
            o.completed for o in self.outcomes
        ):
            return "incomplete"
        return "complete"


@dataclass(frozen=True, slots=True)
class ActionComparisonChunk:
    """One immutable incremental chunk, authenticated by its publication digest."""

    contract: str
    run_id: str
    source_identity: Identity
    parents: tuple[ParentEvidence, ...]
    observations: tuple[ActionObservation, ...]

    def to_bytes(self) -> bytes:
        """Produce canonical bytes for staging outside publication ownership."""
        return _json_bytes(asdict(self)) + b"\n"

    @property
    def sha256(self) -> str:
        """Digest the exact serialized chunk, including its terminating newline."""
        return hashlib.sha256(self.to_bytes()).hexdigest()


@dataclass(frozen=True, slots=True)
class CollectorSnapshot:
    """Cheap immutable references for unique-node rollback and safe-prefix replay."""

    parents: tuple[ParentEvidence, ...]
    observations: tuple[ActionObservation, ...]
    captured_steps: tuple[tuple[int, int], ...]
    collection_seconds: float


def _event_id(run_id: str, source: Identity, observation: ActionObservation) -> str:
    return _digest({
        "contract": CONTRACT,
        "run_id": run_id,
        "source_identity": source,
        "generation": observation.generation,
        "step": observation.step,
        "allocation_index": observation.allocation_index,
        "execution_identity": observation.execution_identity,
        "policy_identity": observation.policy_identity,
    })


class ActionComparisonCollector:
    """Collect only accepted native Growth steps; publication remains the owner's job."""

    def __init__(
        self,
        *,
        run_id: str,
        source_identity: Mapping[str, str],
        policy_identity: Mapping[str, str],
    ) -> None:
        """Bind a scientific run/source and explicit fixed continuation snapshot."""
        _require(
            isinstance(run_id, str) and bool(run_id), "Missing scientific run identity"
        )
        self.run_id = run_id
        self.source_identity = _identity(source_identity)
        self.policy_identity = _policy(policy_identity)
        self._parents: dict[str, ParentEvidence] = {}
        self._observations: dict[str, ActionObservation] = {}
        self._captured_steps: set[tuple[int, int]] = set()
        self.collection_seconds = 0.0

    def snapshot(self) -> CollectorSnapshot:
        """Save pending evidence alongside the runner's budget checkpoint."""
        return CollectorSnapshot(
            tuple(self._parents.values()),
            tuple(self._observations.values()),
            tuple(sorted(self._captured_steps)),
            self.collection_seconds,
        )

    def restore(self, snapshot: CollectorSnapshot) -> None:
        """Discard rejected steps before the runner replays its accepted prefix."""
        self._parents = {p.anchor_id: p for p in snapshot.parents}
        self._observations = {o.observation_id: o for o in snapshot.observations}
        self._captured_steps = set(snapshot.captured_steps)
        self.collection_seconds = snapshot.collection_seconds

    def fork(self) -> ActionComparisonCollector:
        """Clone pending immutable records for a private Growth attempt."""
        result = ActionComparisonCollector(
            run_id=self.run_id,
            source_identity=dict(self.source_identity),
            policy_identity=dict(self.policy_identity),
        )
        result.restore(self.snapshot())
        return result

    def pending_chunk(self) -> ActionComparisonChunk:
        """Return this pending increment, never the entire historical corpus."""
        return ActionComparisonChunk(
            CONTRACT,
            self.run_id,
            self.source_identity,
            tuple(sorted(self._parents.values(), key=lambda p: p.anchor_id)),
            tuple(self._observations.values()),
        )

    def serialize_pending(self) -> bytes:
        """Seal-ready bytes; this does not acknowledge or publish evidence."""
        return self.pending_chunk().to_bytes()

    def acknowledge_pending(self) -> None:
        """Clear only after authority commits; no-save Growth keeps pending rows."""
        self._parents.clear()
        self._observations.clear()
        self._captured_steps.clear()
        self.collection_seconds = 0.0

    def capture(
        self,
        report: RolloutExpansionReport,
        *,
        generation: int,
        step: int,
        resolve_node: Callable[[str], EvidenceNode],
        execution_identity: Mapping[str, str],
        policy_identity: Mapping[str, str] | None = None,
    ) -> tuple[ActionObservation, ...]:
        """Validate complete native reports before mutating pending evidence.

        ``step`` is the persisted native execution ordinal, not a local loop index.
        ``execution_identity`` binds config, source checkpoint and run epoch. The
        resolver must read the live accepted tree before another Growth mutation.
        The caller captures after node-budget admission and rolls back snapshots
        whenever its native checkpoint rolls back.
        """
        started = perf_counter()
        _require(_integer(generation) and _integer(step), "Invalid observation ordinal")
        execution = _identity(execution_identity)
        policy = (
            self.policy_identity
            if policy_identity is None
            else _policy(policy_identity)
        )
        parents: dict[str, ParentEvidence] = {}
        observations = []
        paths_by_allocation: dict[int, list[RolloutPathReport]] = {}
        for path in report.path_reports:
            _require(
                _integer(path.allocation_index)
                and cast("int", path.allocation_index) < len(report.allocation_reports),
                "Path missing native allocation identity",
            )
            paths_by_allocation.setdefault(
                cast("int", path.allocation_index), []
            ).append(path)
        dynamics = MorpionDynamics()
        codec = MorpionStateCheckpointCodec()
        for index, allocation in enumerate(report.allocation_reports):
            parent_id = allocation.parent_node_id
            _require(
                isinstance(parent_id, str) and bool(parent_id),
                "Allocation missing parent node",
            )
            parent_id = cast("str", parent_id)
            node = resolve_node(parent_id)
            ref = cast(
                "StateRef", codec.dump_anchor_ref(node.state.to_atomheart_state())
            )
            anchor_id = _digest(ref)
            parent = self._parents.get(anchor_id) or parents.get(anchor_id)
            if parent is None:
                parent = ParentEvidence(
                    anchor_id,
                    ref,
                    canonical_key(ref),
                    _canonical_transform(node.state),
                    tuple(dynamics.all_legal_actions(node.state)),
                )
                parents[anchor_id] = parent
            candidates = tuple(_action(a) for a in allocation.candidate_actions)
            selected = tuple(_action(a) for a in allocation.selected_actions)
            _require(
                len(set(candidates)) == len(candidates)
                and len(set(selected)) == len(selected)
                and set(selected) <= set(candidates),
                "Duplicate or unallocated initial actions",
            )
            _require(
                set(candidates) <= set(dynamics.legal_actions(node.state).get_all()),
                "Initial branch is not a native symmetry-reduced legal action",
            )
            initials = []
            for action in candidates:
                _require(action in node.children, "Actual initial child is missing")
                child_id = node.children[action]
                child = resolve_node(child_id)
                _require(child.depth == node.depth + 1, "Initial child depth mismatch")
                symmetry = _orientation(
                    dynamics.step(node.state, action).next_state, child.state
                )
                initials.append(InitialChildEvidence(action, child_id, symmetry))
            paths = paths_by_allocation.get(index, [])
            _require(
                tuple(_action(p.initial_action) for p in paths) == selected,
                "Selected action/path inventories disagree",
            )
            outcomes = tuple(
                _capture_outcome(path, parent_id, node, resolve_node, dynamics)
                for path in paths
            )
            observation = ActionObservation(
                "",
                generation,
                step,
                index,
                execution,
                policy,
                parent_id,
                node.depth,
                anchor_id,
                candidates,
                selected,
                allocation.requested_initial_count,
                allocation.initial_budget_exhausted,
                tuple(initials),
                outcomes,
            )
            observation = _with_event_id(self.run_id, self.source_identity, observation)
            _validate_observation(
                self.run_id, self.source_identity, parent, observation, replay=False
            )
            existing = self._observations.get(observation.observation_id)
            _require(
                existing is None or existing == observation,
                "Conflicting replay of one allocation event",
            )
            observations.append(observation)
        _require(
            sum(len(o.candidate_actions) for o in observations)
            == report.initial_edge_count,
            "Initial opening count differs from native report",
        )
        _require(
            sum(len(o.outcomes) for o in observations) == report.path_count,
            "Path count differs from native report",
        )
        if (generation, step) in self._captured_steps:
            previous = tuple(
                o
                for o in self._observations.values()
                if (o.generation, o.step) == (generation, step)
            )
            _require(
                previous == tuple(observations),
                "Replayed Growth step changed its allocation inventory",
            )
        self._parents.update(parents)
        self._observations.update((o.observation_id, o) for o in observations)
        self._captured_steps.add((generation, step))
        self.collection_seconds += perf_counter() - started
        return tuple(observations)

    def diagnostics(self, *, growth_seconds: float = 0.0) -> dict[str, Any]:
        """Describe pending accepted evidence, including ties and truncation."""
        result = action_comparison_diagnostics(
            self.pending_chunk(), growth_seconds=growth_seconds
        )
        result["linoo_selections"] = len(self._captured_steps)
        result["collection_seconds"] = self.collection_seconds
        result["collection_fraction_of_growth"] = (
            self.collection_seconds / growth_seconds if growth_seconds > 0 else None
        )
        result["usable_comparisons_per_selection"] = (
            result["usable_comparisons"] / len(self._captured_steps)
            if self._captured_steps
            else None
        )
        return result


def _with_event_id(
    run_id: str, source: Identity, observation: ActionObservation
) -> ActionObservation:
    return replace(observation, observation_id=_event_id(run_id, source, observation))


def _capture_outcome(
    path: RolloutPathReport,
    parent_id: str,
    parent: EvidenceNode,
    resolve_node: Callable[[str], EvidenceNode],
    dynamics: MorpionDynamics,
) -> ActionOutcome:
    action = _action(path.initial_action)
    child_id = parent.children[action]
    _require(
        path.parent_node_id == parent_id
        and path.start_node_id == child_id
        and path.start_depth == parent.depth + 1,
        "Native path initial identity mismatch",
    )
    current_id = child_id
    edges = []
    for edge in path.continuation_edges:
        _require(
            edge.parent_node_id == current_id and isinstance(edge.child_node_id, str),
            "Broken native continuation chain",
        )
        current = resolve_node(current_id)
        action_key = _action(edge.action)
        _require(
            current.children.get(action_key) == edge.child_node_id,
            "Continuation edge differs from actual native tree",
        )
        successor = resolve_node(cast("str", edge.child_node_id))
        _require(successor.depth == current.depth + 1, "Continuation depth mismatch")
        symmetry = _orientation(
            dynamics.step(current.state, action_key).next_state, successor.state
        )
        edges.append(
            ContinuationEdgeEvidence(
                current_id,
                action_key,
                cast("str", edge.child_node_id),
                symmetry,
                edge.materialized,
                edge.created_node,
            )
        )
        current_id = cast("str", edge.child_node_id)
    endpoint = resolve_node(current_id)
    raw_count = len(dynamics.all_legal_actions(endpoint.state))
    branch_count = dynamics.legal_action_count(endpoint.state)
    _require(
        path.end_node_id == current_id and path.end_depth == endpoint.depth,
        "Native endpoint identity mismatch",
    )
    _require(
        path.end_legal_action_count is None
        or path.end_legal_action_count == branch_count,
        "Native endpoint legal count mismatch",
    )
    _require(
        path.extra_edge_count == sum(e.materialized for e in edges)
        and path.traversal_count == sum(not e.materialized for e in edges)
        and path.initial_edge_count == 1
        and path.total_edge_count == 1 + path.extra_edge_count,
        "Native edge counters mismatch",
    )
    _require(
        path.continuation_executed is bool(edges),
        "Native continuation execution flag mismatch",
    )
    _require(
        path.end_is_terminal is not True or raw_count == 0,
        "Reported terminal endpoint has legal actions",
    )
    completed = (
        raw_count == 0
        and path.end_is_terminal is True
        and path.stop_reason == "terminal"
    )
    return ActionOutcome(
        action,
        child_id,
        tuple(edges),
        current_id,
        endpoint.depth,
        endpoint.state.moves,
        raw_count,
        branch_count,
        str(path.stop_reason),
        path.end_is_terminal,
        completed,
        bool(edges),
    )


def _validate_identity(value: Identity) -> None:
    _require(
        value == _identity(dict(value)) and len(value) == len(dict(value)),
        "Noncanonical identity fields",
    )


def _validate_parent(parent: ParentEvidence) -> MorpionState:
    _require(
        parent.anchor_id == _digest(parent.state_ref)
        and parent.canonical_parent_id == canonical_key(parent.state_ref),
        "Parent anchor identity mismatch",
    )
    for action in parent.legal_actions:
        _action(action)
    state = parent.state()
    _require(
        parent.canonical_transform == _canonical_transform(state),
        "Invalid canonical orientation",
    )
    _require(
        parent.legal_actions == tuple(MorpionDynamics().all_legal_actions(state)),
        "Parent legal MOVE-token inventory mismatch",
    )
    return state


def _step(
    state: MorpionState, action: MorpionAction, symmetry: int, dynamics: MorpionDynamics
) -> MorpionState:
    _require(_integer(symmetry) and symmetry < 8, "Invalid child orientation")
    return transform_morpion_state(
        dynamics.step(state, _action(action)).next_state, symmetry
    )


def _validate_observation(
    run_id: str,
    source: Identity,
    parent: ParentEvidence,
    observation: ActionObservation,
    *,
    replay: bool,
) -> None:
    _require(
        observation.observation_id == _event_id(run_id, source, observation),
        "Allocation event identity mismatch",
    )
    _validate_identity(observation.execution_identity)
    _validate_identity(observation.policy_identity)
    _policy(dict(observation.policy_identity))
    _require(
        all(
            _integer(v)
            for v in (
                observation.generation,
                observation.step,
                observation.allocation_index,
                observation.parent_depth,
                observation.requested_initial_count,
            )
        ),
        "Invalid observation integer",
    )
    _require(
        observation.parent_anchor_id == parent.anchor_id
        and bool(observation.parent_node_id),
        "Missing observation parent",
    )
    candidates, selected = observation.candidate_actions, observation.selected_actions
    for action in (*candidates, *selected):
        _action(action)
    _require(
        len(candidates) == len(set(candidates))
        and len(selected) == len(set(selected))
        and set(selected) <= set(candidates),
        "Duplicate or unallocated initial actions",
    )
    _require(
        observation.requested_initial_count >= len(candidates)
        and observation.initial_budget_exhausted
        == (observation.requested_initial_count > len(candidates)),
        "Initial budget status mismatch",
    )
    _require(
        tuple(c.action for c in observation.initial_children) == candidates
        and tuple(o.initial_action for o in observation.outcomes) == selected,
        "Initial child or outcome inventory mismatch",
    )
    state = parent.state() if replay else None
    dynamics = MorpionDynamics()
    initials = {c.action: c for c in observation.initial_children}
    if state is not None:
        _require(
            set(candidates) <= set(dynamics.legal_actions(state).get_all()),
            "Candidate is not a native legal branch",
        )
        for initial in initials.values():
            _require(bool(initial.child_node_id), "Initial child identity required")
            _step(state, initial.action, initial.child_symmetry, dynamics)
    for outcome in observation.outcomes:
        initial = initials[outcome.initial_action]
        _require(
            initial.child_node_id == outcome.initial_child_id
            and outcome.stop_reason in _STOP_REASONS,
            "Invalid outcome start or stop",
        )
        _require(
            all(
                _integer(v)
                for v in (
                    outcome.endpoint_depth,
                    outcome.endpoint_moves,
                    outcome.endpoint_legal_action_count,
                    outcome.endpoint_branch_count,
                )
            ),
            "Invalid endpoint count",
        )
        _require(
            outcome.endpoint_depth
            == observation.parent_depth + 1 + len(outcome.continuation_edges)
            and outcome.continuation_executed == bool(outcome.continuation_edges),
            "Endpoint depth/continuation mismatch",
        )
        _require(
            outcome.completed
            == (
                outcome.endpoint_legal_action_count == 0
                and outcome.reported_terminal is True
                and outcome.stop_reason == "terminal"
            ),
            "Completion status mismatch",
        )
        _require(
            outcome.reported_terminal is not True
            or outcome.endpoint_legal_action_count == 0,
            "False terminal claim",
        )
        current_id = initial.child_node_id
        current = (
            _step(state, initial.action, initial.child_symmetry, dynamics)
            if state is not None
            else None
        )
        for edge in outcome.continuation_edges:
            _require(
                edge.parent_node_id == current_id and bool(edge.child_node_id),
                "Broken retained continuation chain",
            )
            _require(
                not edge.created_node or edge.materialized,
                "Traversal cannot create a node",
            )
            current_id = edge.child_node_id
            if current is not None:
                current = _step(current, edge.action, edge.child_symmetry, dynamics)
        _require(
            outcome.endpoint_node_id == current_id,
            "Retained endpoint identity mismatch",
        )
        if current is not None:
            _require(
                current.moves == outcome.endpoint_moves
                and len(dynamics.all_legal_actions(current))
                == outcome.endpoint_legal_action_count
                and dynamics.legal_action_count(current)
                == outcome.endpoint_branch_count,
                "Endpoint return or legal count fails replay",
            )


def read_action_comparison_chunk(
    data: bytes, *, expected_sha256: str
) -> ActionComparisonChunk:
    """Authenticate committed bytes and legally replay every retained outcome.

    The caller obtains ``expected_sha256`` from an authenticated committed Growth
    manifest, not from an uncommitted file alongside the chunk. This establishes
    both provenance binding and self-contained reconstruction after retirement.
    """
    _require(
        hashlib.sha256(data).hexdigest() == expected_sha256,
        "Action evidence digest mismatch",
    )
    chunk = from_dict(
        ActionComparisonChunk,
        json.loads(data),
        # Dacite must see a tuple before decoding this heterogeneous pair;
        # casting afterward treats both JSON elements as the first field's type.
        # Its hook-key annotation omits the generic aliases it accepts at runtime.
        config=Config(
            type_hooks={cast("type[Any]", StateRef): tuple}, cast=[tuple], strict=True
        ),
    )
    _require(
        chunk.contract == CONTRACT and bool(chunk.run_id),
        "Unsupported action evidence contract",
    )
    _validate_identity(chunk.source_identity)
    parents = {p.anchor_id: p for p in chunk.parents}
    _require(len(parents) == len(chunk.parents), "Duplicate parent anchors")
    for parent in chunk.parents:
        _validate_parent(parent)
    observations = {o.observation_id: o for o in chunk.observations}
    _require(len(observations) == len(chunk.observations), "Duplicate allocation event")
    _require(
        set(parents) == {o.parent_anchor_id for o in chunk.observations},
        "Missing or unused parent anchors",
    )
    for observation in chunk.observations:
        _validate_observation(
            chunk.run_id,
            chunk.source_identity,
            parents[observation.parent_anchor_id],
            observation,
            replay=True,
        )
    _require(data == chunk.to_bytes(), "Noncanonical action evidence encoding")
    return chunk


@dataclass(frozen=True, slots=True)
class ActionComparisonPair:
    """Minimal P3/P4 input: one event, one parent and two raw terminal returns."""

    observation: ActionObservation
    parent: ParentEvidence
    action_a: MorpionAction
    action_b: MorpionAction
    return_a: int
    return_b: int

    @property
    def pair_id(self) -> str:
        """Sampling identity distinguishes legitimate repeated observations."""
        return _digest([self.observation.observation_id, self.action_a, self.action_b])

    @property
    def canonical_actions(self) -> tuple[MorpionAction, MorpionAction]:
        """Transform full MOVE tokens with the exact canonical parent frame."""
        symmetry = self.parent.canonical_transform
        return transform_action_rooted(
            self.action_a, symmetry
        ), transform_action_rooted(self.action_b, symmetry)


def iter_action_pairs(
    chunks: Iterable[ActionComparisonChunk],
) -> Iterator[ActionComparisonPair]:
    """Yield completed same-event pairs, retaining ties and rejecting duplicate IDs.

    Pass chunks returned by the authenticated reader. Any interrupted allocation
    event is excluded from this first training contract, even if a subset finished.
    Counts above two yield all distinct pairs only when every outcome completed.
    """
    seen: set[str] = set()
    for chunk in chunks:
        parents = {p.anchor_id: p for p in chunk.parents}
        for observation in chunk.observations:
            _require(
                observation.observation_id not in seen,
                "Allocation event repeated across committed chunks",
            )
            seen.add(observation.observation_id)
            if observation.status != "complete":
                continue
            for a, b in combinations(observation.outcomes, 2):
                yield ActionComparisonPair(
                    observation,
                    parents[observation.parent_anchor_id],
                    a.initial_action,
                    b.initial_action,
                    a.endpoint_moves,
                    b.endpoint_moves,
                )


def sample_action_pairs(
    chunks: Iterable[ActionComparisonChunk],
    *,
    partition: Literal["train", "validation"],
    validation_fraction: float,
    split_seed: int,
    sample_seed: int,
    limit: int | None = None,
) -> tuple[ActionComparisonPair, ...]:
    """Stable parent-group split and event sampling, independent of neural layout."""
    _require(
        partition in {"train", "validation"} and 0 <= validation_fraction <= 1,
        "Invalid action dataset partition",
    )
    _require(limit is None or _integer(limit), "Invalid action sample limit")
    pairs = [
        pair
        for pair in iter_action_pairs(chunks)
        if is_validation_identity(
            pair.parent.canonical_parent_id,
            fraction=validation_fraction,
            seed=split_seed,
        )
        == (partition == "validation")
    ]
    pairs.sort(
        key=lambda pair: (
            _digest(["action_sample_v1", sample_seed, pair.pair_id]),
            pair.pair_id,
        )
    )
    return tuple(pairs if limit is None else pairs[:limit])


def action_comparison_diagnostics(
    chunk: ActionComparisonChunk, *, growth_seconds: float = 0.0
) -> dict[str, Any]:
    """Return raw counts with no evaluator quota or reinterpretation of returns."""
    observations = chunk.observations
    outcomes = [
        outcome for observation in observations for outcome in observation.outcomes
    ]
    pairs = tuple(iter_action_pairs((chunk,)))
    depth: dict[int, list[int]] = {}
    for observation in observations:
        counts = depth.setdefault(observation.parent_depth, [0, 0])
        counts[0] += sum(o.completed for o in observation.outcomes)
        counts[1] += len(observation.outcomes)
    gaps = [abs(p.return_a - p.return_b) for p in pairs]
    serialized_bytes = len(chunk.to_bytes())
    parents = {parent.anchor_id: parent for parent in chunk.parents}
    selected_actions = {
        (
            parents[o.parent_anchor_id].canonical_parent_id,
            transform_action_rooted(
                action, parents[o.parent_anchor_id].canonical_transform
            ),
        )
        for o in observations
        for action in o.selected_actions
    }
    candidate_actions = {
        (
            parents[o.parent_anchor_id].canonical_parent_id,
            transform_action_rooted(
                action, parents[o.parent_anchor_id].canonical_transform
            ),
        )
        for o in observations
        for action in o.candidate_actions
    }
    return {
        "observations": len(observations),
        "initial_actions_opened": sum(len(o.candidate_actions) for o in observations),
        "allocated_continuations": len(outcomes),
        "completed_terminal_continuations": sum(o.completed for o in outcomes),
        "complete_observations": sum(o.status == "complete" for o in observations),
        "usable_comparisons": len(pairs),
        "usable_comparisons_per_hour": len(pairs) * 3600 / growth_seconds
        if growth_seconds > 0
        else None,
        "tied_return_fraction": sum(g == 0 for g in gaps) / len(gaps) if gaps else None,
        "absolute_return_gap_counts": dict(sorted(Counter(gaps).items())),
        "interruptions_by_reason": dict(
            Counter(o.stop_reason for o in outcomes if not o.completed)
        ),
        "initial_budget_interruptions": sum(
            o.initial_budget_exhausted for o in observations
        ),
        "completion_by_initial_child_depth": {
            str(d + 1): {
                "completed": c,
                "allocated": n,
                "fraction": c / n if n else None,
            }
            for d, (c, n) in sorted(depth.items())
        },
        "unique_parents": len({p.canonical_parent_id for p in chunk.parents}),
        "completion_by_parent_depth": {
            str(d): {"completed": c, "allocated": n, "fraction": c / n if n else None}
            for d, (c, n) in sorted(depth.items())
        },
        "unique_selected_parent_actions": len(selected_actions),
        "unique_candidate_parent_actions": len(candidate_actions),
        "unique_usable_parent_actions": len({
            (p.parent.canonical_parent_id, a)
            for p in pairs
            for a in p.canonical_actions
        }),
        "serialized_bytes": serialized_bytes,
        "bytes_per_observation": len(chunk.to_bytes()) / len(observations)
        if observations
        else None,
        "growth_seconds": growth_seconds,
    }
