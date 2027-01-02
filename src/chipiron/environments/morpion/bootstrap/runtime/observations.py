"""Source-fenced observations over the one graph owned by a search runner.

Dataset sampling, descendant labels and acceptance remain with their existing
application owners. These projections retain no second graph or decoded states.
"""

import json
import struct
import uuid
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

from anemone.node_evaluation.common.value_candidate import ValueCandidateSource
from anemone.node_evaluation.common.value_snapshot import (
    NodeTargetSource,
    NodeValueSnapshot,
)
from anemone.training_export import TrainingNodeSnapshot
from atomheart.games.morpion.checkpoints import (
    _VARIANT_TO_COMPACT_CODE,
    MorpionStateCheckpointCodec,
    _decode_move_code,
    _encode_move_code,
    _ordered_played_moves,
)
from atomheart.games.morpion.state import MorpionState, Variant, initial_state, norm_seg
from valanga.evaluations import Certainty, Value

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    object_digest,
    require,
)
from chipiron.environments.morpion.bootstrap.sharded_training_v2 import (
    _snapshot_dict,
    _value_contract,
    observed_value_contract,
)
from chipiron.environments.morpion.learning.state_identity import canonical_moves_key
from chipiron.environments.morpion.learning.value_supervision import (
    state_reference_digest,
)
from chipiron.environments.morpion.players.evaluators.morpion_state_evaluator import (
    _terminal_over_event,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
        GrowthPredictionOrigins,
    )

_CODEC = MorpionStateCheckpointCodec()
_ROOT_POINTS = initial_state().points
_SOURCES = {
    "none": ValueCandidateSource.NONE,
    "direct": ValueCandidateSource.DIRECT_SELF,
    "tree": ValueCandidateSource.TREE_CHILD,
}


def state_from_geometry(
    variant: str, points: list[Any], lines: list[Any]
) -> MorpionState:
    """Rebuild Atomheart usage fields from complete lines in the supplied frame."""
    usage: dict[tuple[tuple[int, int], int], int] = {}
    segments: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    moves = cast(
        "frozenset[tuple[int, int, int, int]]", frozenset(tuple(line) for line in lines)
    )
    directions = ((1, 0), (0, 1), (1, 1), (1, -1))
    for x, y, xx, yy in moves:
        delta = ((xx - x) // 4, (yy - y) // 4)
        direction = directions.index(delta)
        line_points = [(x + i * delta[0], y + i * delta[1]) for i in range(5)]
        for index, point in enumerate(line_points):
            usage[point, direction] = usage.get((point, direction), 0) | (
                1 if index in (0, 4) else 2
            )
        segments.update(norm_seg(a, b) for a, b in pairwise(line_points))
    return MorpionState(
        points=cast(
            "frozenset[tuple[int, int]]", frozenset(tuple(point) for point in points)
        ),
        used_unit_segments=frozenset(segments),
        dir_usage=usage,
        played_moves=moves,
        moves=len(moves),
        variant=Variant(variant),
    )


def _reevaluation_snapshot(
    key: str,
    depth: int,
    state_ref: object,
    *,
    terminal: bool,
    terminal_value: float | None,
) -> TrainingNodeSnapshot:
    """Supply only the fields persisted by the existing live inference reader."""
    return TrainingNodeSnapshot(
        node_id=key,
        parent_ids=(),
        child_ids=(),
        depth=depth,
        state_ref_payload=state_ref,
        direct_value_scalar=terminal_value,
        tree_value_scalar=None,
        effective_value_scalar=None,
        effective_value_source="live_reevaluation_input",
        target_value_scalar=None,
        is_terminal=terminal,
        is_exact=terminal,
        backed_up_value_scalar=terminal_value,
    )


def values(row: dict[str, Any]) -> NodeValueSnapshot:
    """Translate observed Morpion evidence, without deriving proofs from scores."""

    def value(slot: str) -> Value | None:
        raw = row[slot]
        if raw is None:
            return None
        certainty = Certainty[raw["certainty"].upper()]
        return Value(
            raw["score"],
            certainty,
            over_event=None
            if certainty == Certainty.ESTIMATE
            else _terminal_over_event(),
        )

    return NodeValueSnapshot(
        value("direct"),
        value("tree"),
        value("effective"),
        _SOURCES[row["effective_source"]],
    )


def _snapshot(
    row: dict[str, Any], state_ref: object, slots: NodeValueSnapshot
) -> TrainingNodeSnapshot:
    """Keep Python's scalar and adjacency contract independently of anchor encoding."""
    direct, tree, effective = (
        slots.direct_value,
        slots.tree_value,
        slots.effective_value,
    )
    event = None if effective is None else effective.over_event
    return TrainingNodeSnapshot(
        node_id=str(row["id"]),
        parent_ids=tuple(sorted({str(edge["parent"]) for edge in row["incoming"]})),
        child_ids=tuple(sorted(str(edge["child"]) for edge in row["outgoing"])),
        depth=row["depth"],
        state_ref_payload=state_ref,
        direct_value_scalar=None if direct is None else direct.score,
        tree_value_scalar=None if tree is None else tree.score,
        effective_value_scalar=None if effective is None else effective.score,
        effective_value_source=slots.effective_value_source.value,
        target_value_scalar=None if tree is None else tree.score,
        is_terminal=row["terminal"],
        is_exact=effective is not None and effective.certainty != Certainty.ESTIMATE,
        backed_up_value_scalar=None if tree is None else tree.score,
        over_event_label=None if event is None else str(event),
        metadata={
            "search_observation_v1": {
                "edges": tuple(
                    (tuple(edge["action"]), str(edge["child"]))
                    for edge in row["outgoing"]
                ),
                "complete": row["complete"],
                "direct_certainty": None
                if direct is None
                else direct.certainty.name.lower(),
                "tree_certainty": None if tree is None else tree.certainty.name.lower(),
                "effective_certainty": None
                if effective is None
                else effective.certainty.name.lower(),
                "direct_generation": row["evaluator_generation"],
            }
        },
    )


def snapshot(row: dict[str, Any]) -> TrainingNodeSnapshot:
    """Keep the existing complete physical-frame snapshot and deterministic anchor."""
    board = row["physical_state"]
    state = state_from_geometry(board["variant"], board["points"], board["lines"])
    return _snapshot(row, _CODEC.dump_state_ref(state), values(row))


@dataclass(frozen=True, slots=True)
class PopulationFacts:
    """Fenced reached-state facts, without inventing or retaining a replay anchor."""

    played_moves: int
    canonical_identity: str
    physical_sha256: str
    anchor_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class ObservationBatch:
    """Immutable selected rows from one owned scope, not an accepted Dataset.

    Each JSON row contains the unchanged snapshot, full value contract and physical
    facts. Source bytes identify a volatile scope; they grant no recovery authority.
    """

    source: bytes
    rows: tuple[bytes, ...]


def _project(
    source: NativeObservations | PythonObservations,
    ids: tuple[str, ...],
    max_bytes: int,
) -> ObservationBatch:
    require(len(ids) <= 4096, "Selected observation exceeds requested count limit")
    require(
        isinstance(max_bytes, int)
        and not isinstance(max_bytes, bool)
        and max_bytes > 0,
        "Invalid selected observation byte limit",
    )
    rows = []
    total = len(source.projection_source)
    require(total <= max_bytes, "Selected observation exceeds requested byte limit")
    for item in source.selected(ids):
        row = json.dumps(
            {
                "snapshot": _snapshot_dict(item),
                "contract": source.contract(item.node_id),
                "facts": asdict(source.reference_facts(item.node_id)),
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        total += len(row)
        require(total <= max_bytes, "Selected observation exceeds requested byte limit")
        rows.append(row)
    source.validate()
    return ObservationBatch(source.projection_source, tuple(rows))


def _population_state(
    row: dict[str, Any],
) -> tuple[MorpionState, PopulationFacts]:
    """Check every transported geometry; native dynamics owns reached-state validity.

    Complete-population analysis needs physical move counts and canonical identity,
    not a Python replay of each known-valid native history. Selected output still
    uses the independent historical codec and its exact deterministic anchor.
    """
    board = row["physical_state"]
    require(
        all(
            len(point) == 2
            and all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in point
            )
            for point in board["points"]
        )
        and all(
            len(line) == 4
            and all(
                isinstance(value, int) and not isinstance(value, bool) for value in line
            )
            for line in board["lines"]
        ),
        "Malformed native physical geometry",
    )
    state = state_from_geometry(board["variant"], board["points"], board["lines"])
    require(
        len(state.points) == len(board["points"])
        and state.moves == len(board["lines"])
        and len(state.points) == len(_ROOT_POINTS) + state.moves
        and state.points >= _ROOT_POINTS,
        "Native physical geometry inventory changed",
    )
    reached_points = set(_ROOT_POINTS)
    usage: dict[tuple[tuple[int, int], int], int] = {}
    directions = ((1, 0), (0, 1), (1, 1), (1, -1))
    for move in state.played_moves:
        require(
            _decode_move_code(_encode_move_code(move)) == move,
            "Native played line is not a canonical compact move",
        )
        x, y, xx, yy = move
        dx, dy = (xx - x) // 4, (yy - y) // 4
        direction = directions.index((dx, dy))
        for index in range(5):
            point = (x + index * dx, y + index * dy)
            reached_points.add(point)
            key = point, direction
            endpoint = index in (0, 4)
            prior = usage.get(key, 0)
            require(
                not prior
                or (state.variant == Variant.TOUCHING_5T and endpoint and prior == 1),
                "Native physical lines violate directional constraints",
            )
            usage[key] = prior | (1 if endpoint else 2)
    require(
        len(reached_points) == len(state.points)
        and reached_points.issubset(state.points),
        "Native physical points differ from lines",
    )
    return state, _reference_facts(state)


def _reference_facts(state: MorpionState) -> PopulationFacts:
    """Share identity and physical binding after the backend's state validation."""
    return PopulationFacts(
        played_moves=state.moves,
        canonical_identity=canonical_moves_key(state.variant.value, state.played_moves),
        # Both callers first validate points and usage against these complete
        # lines and the standard root. Rehashing the derivable point inventory
        # would add work without strengthening this physical-frame association.
        physical_sha256=object_digest({
            "variant": state.variant.value,
            "lines": sorted(state.played_moves),
        }),
    )


def _validate_python_history(state: MorpionState) -> None:
    """Preserve the historical codec's refusals, including excluded nodes.

    Geometry alone cannot certify a history or the stored usage fields. Reuse the
    codec's algorithm, including compact-coordinate validation, without constructing,
    decoding or hashing a population anchor. Only a runtime-owned proof of the
    complete physical content can replace this check on a later observation.
    """
    _ = _VARIANT_TO_COMPACT_CODE[state.variant]
    for move in _ordered_played_moves(state):
        _encode_move_code(move)


def _integer_tuple(value: object, size: int) -> bool:
    """Admit only the concrete coordinate representation used by the codec."""
    # Subclasses and bool coordinates must not borrow a concrete integer proof.
    # pylint: disable=unidiomatic-typecheck
    return (
        type(value) is tuple
        and len(value) == size
        and all(type(coordinate) is int for coordinate in value)
    )


def _python_physical_guard(state: MorpionState) -> str | None:
    """Bind every physical field, without equating bool/float/subclass values.

    This is cache eligibility, never a substitute validator. Unknown or malformed
    representations use the original full validator, including its exact failures.
    No state or geometry is retained with the resulting digest.
    """
    # Exact types are the proof-eligibility contract, not general validation.
    # pylint: disable=unidiomatic-typecheck
    if not (
        type(state) is MorpionState
        and type(state.variant) is Variant
        and type(state.moves) is int
        and type(state.points) is frozenset
        and all(_integer_tuple(point, 2) for point in state.points)
        and type(state.used_unit_segments) is frozenset
        and all(
            type(segment) is tuple
            and len(segment) == 2
            and all(_integer_tuple(point, 2) for point in segment)
            for segment in state.used_unit_segments
        )
        and type(state.played_moves) is frozenset
        and all(_integer_tuple(move, 4) for move in state.played_moves)
        and type(state.dir_usage) is dict
        and all(
            type(key) is tuple
            and len(key) == 2
            and _integer_tuple(key[0], 2)
            and type(key[1]) is int
            and type(value) is int
            for key, value in state.dir_usage.items()
        )
    ):
        return None
    try:
        return object_digest([
            state.variant.value,
            state.moves,
            sorted(state.points),
            sorted(state.used_unit_segments),
            sorted(state.dir_usage.items()),
            sorted(state.played_moves),
        ])
    except ValueError, TypeError, OverflowError:
        # For example, an unencodable huge integer must reach the codec's refusal.
        return None


class _PythonPopulationProofs:
    """Ephemeral physical facts, with at most one proof per captured live node ID.

    Guard and validation require the caller's existing exclusive tree ownership.
    """

    def __init__(self) -> None:
        self._entries: dict[str, tuple[str, PopulationFacts]] = {}
        self._contract: tuple[object, ...] = ()

    def clear(self) -> None:
        """Drop all trust when the owning runtime is discarded or replaced."""
        self._entries.clear()

    def retain(self, node_ids: tuple[str, ...]) -> None:
        """Retire removed nodes once per fenced capture, never accumulate history."""
        live = set(node_ids)
        for key in self._entries.keys() - live:
            del self._entries[key]

    def validated_population_facts(
        self, key: str, state: MorpionState
    ) -> PopulationFacts:
        """Validate complete cold content, or reuse its one current physical proof."""
        contract = (
            _validate_python_history,
            _ordered_played_moves,
            _encode_move_code,
            _reference_facts,
            tuple(
                (type(variant), variant, type(code), code)
                for variant, code in _VARIANT_TO_COMPACT_CODE.items()
            ),
        )
        if contract != self._contract:
            self.clear()
            self._contract = contract
        guard = _python_physical_guard(state)
        prior = self._entries.get(key)
        if guard is not None and prior is not None and prior[0] == guard:
            return prior[1]
        self._entries.pop(key, None)
        _validate_python_history(state)
        facts = _reference_facts(state)
        if guard is not None:
            self._entries[key] = guard, facts
        return facts


class NativeObservations:
    """Sized, source-fenced projection consumed by compact_dataset_stream.

    Retain only the export-order IDs and one current DTO/value contract. Geometry
    exists only in bounded windows and in the selected output cohort. The engine
    remains the sole owner of topology, values, evidence and direct-write tokens.
    """

    def __init__(
        self, search: Any, *, window: int = 128, selective: bool = False
    ) -> None:
        """Capture stable export-order IDs under an engine-issued source fence."""
        require(
            isinstance(window, int)
            and not isinstance(window, bool)
            and 0 < window <= 4096,
            "Observation window must be between 1 and 4096",
        )
        self.search, self.window = search, window
        self.fence = json.loads(search.source())
        self.root_node_id = str(self.fence["root"])
        self.metadata: dict[str, Any] = {}
        self.projection_source = json.dumps(self.fence, sort_keys=True).encode()
        self._ids: tuple[str, ...] | None = None
        self.nodes = self
        self._current: tuple[str, dict[str, Any]] | None = None
        self._current_facts: tuple[str, PopulationFacts] | None = None
        if not selective:
            _ = self.ids
        self.validate()

    @property
    def ids(self) -> tuple[str, ...]:
        """Materialize complete export order only for a complete-population caller."""
        self.validate()
        if self._ids is not None:
            return self._ids
        order: list[tuple[int, int]] = []
        # Ordering needs only depth and creation ID, not JSON values/adjacency.
        layout = struct.Struct("<IIdBBQ")
        for start in range(0, self.fence["nodes"], 4096):
            data = self.search.direct_page(
                self.fence["epoch"], self.fence["revision"], start, 4096
            )
            require(
                len(data) == min(4096, self.fence["nodes"] - start) * layout.size,
                "Incomplete native order inventory",
            )
            for expected, row in enumerate(layout.iter_unpack(data), start):
                require(row[0] == expected, "Invalid native creation order")
                order.append((row[1], row[0]))
        ids = tuple(str(key) for _, key in sorted(order))
        require(len(ids) == self.fence["nodes"], "Incomplete observation population")
        self.validate()
        self._ids = ids
        return ids

    def project(
        self, ids: tuple[str, ...], *, max_bytes: int = 1024 * 1024
    ) -> ObservationBatch:
        """Detach a bounded selected response with the shared scientific exporter."""
        return _project(self, ids, max_bytes)

    def validate(self) -> None:
        """Refuse mutation, evaluator replacement and restoration of the source."""
        require(
            json.loads(self.search.source()) == self.fence,
            "Native observation source changed",
        )

    def __len__(self) -> int:
        """Return the complete fenced population count."""
        return int(self.fence["nodes"])

    def records(
        self, ids: tuple[str, ...], *, states: bool = True, edges: bool | None = None
    ) -> Iterator[dict[str, Any]]:
        """Read bounded requested IDs in caller order, never the entire graph export."""
        self.validate()
        for start in range(0, len(ids), self.window):
            page = json.loads(
                self.search.observation_nodes(
                    self.fence["epoch"],
                    self.fence["revision"],
                    [int(key) for key in ids[start : start + self.window]],
                    states,
                    states,
                    include_edges=states if edges is None else edges,
                )
            )
            yield from page["nodes"]
        self.validate()

    def reevaluation(self, ids: tuple[str, ...]) -> Iterator[TrainingNodeSnapshot]:
        """Read physical states in caller order without exporting any adjacency."""
        for row in self.records(ids, states=True, edges=False):
            board = row["physical_state"]
            state = state_from_geometry(
                board["variant"], board["points"], board["lines"]
            )
            terminal_value = None
            if row["terminal"]:
                value = row["tree"] if row["tree"] is not None else row["direct"]
                terminal_value = None if value is None else value["score"]
            yield _reevaluation_snapshot(
                str(row["id"]),
                row["depth"],
                _CODEC.dump_state_ref(state),
                terminal=row["terminal"],
                terminal_value=terminal_value,
            )

    def selected(self, ids: tuple[str, ...]) -> Iterator[TrainingNodeSnapshot]:
        """Load exactly the selected cohort with the same physical-frame contract."""
        for row in self.records(ids):
            state, facts = _population_state(row)
            slots = values(row)
            anchor = _CODEC.dump_state_ref(state)
            item = _snapshot(row, anchor, slots)
            # Python's historical export records terminal births before opening;
            # the native graph structurally knows their empty legal inventory.
            opening = row["opening_complete"] and not row["terminal"]
            self._current = (
                item.node_id,
                observed_value_contract(item, slots, opening),
            )
            self._current_facts = (
                item.node_id,
                replace(facts, anchor_sha256=state_reference_digest(anchor)),
            )
            yield item

    def population_nodes(self) -> Iterator[TrainingNodeSnapshot]:
        """Yield the complete native population without encoding replay histories."""
        for row in self.records(self.ids):
            _, facts = _population_state(row)
            slots = values(row)
            item = _snapshot(row, None, slots)
            opening = row["opening_complete"] and not row["terminal"]
            self._current = item.node_id, observed_value_contract(item, slots, opening)
            self._current_facts = item.node_id, facts
            yield item

    def reference_facts(self, key: str) -> PopulationFacts:
        """Associate only the current fenced DTO, never another graph inventory."""
        self.validate()
        require(
            self._current_facts is not None and self._current_facts[0] == key,
            "Native population reference is not the current observed row",
        )
        assert self._current_facts is not None
        return self._current_facts[1]

    def __iter__(self) -> Iterator[TrainingNodeSnapshot]:
        """Preserve Python depth/creation export order."""
        return self.selected(self.ids)

    def contract(self, key: str) -> dict[str, Any]:
        """Supply the current row's full value payload without a second state read."""
        if self._current is not None and self._current[0] == key:
            self.validate()
            return self._current[1]
        next(self.selected((key,)))
        assert self._current is not None
        return self._current[1]

    def observe(self, *, limit: int) -> tuple[TrainingNodeSnapshot, ...]:
        """Match H's complete-small-population convenience; overflow refuses."""
        require(len(self) <= limit, "Complete observation exceeds requested limit")
        return tuple(self)


class PythonPopulationReader:
    """Opt-in bounded producer requests; no Dataset admission or scheduler authority.

    One immutable pending batch is retried until the caller acknowledges it after
    its own admission. Independent creation/background cursors reserve progress;
    optional hints cannot restart or starve a finite background pass.
    """

    def __init__(self, runner: Any) -> None:
        """Bind the actual current runtime and an already admitted owner cursor."""
        from anemone.trees.descendants import PopulationCursor

        self._runner = runner
        self._runtime = runner.scientific_runtime()
        self._registry = self._runtime.tree.descendants
        self._epoch, self._background_high = self._registry.population_high_water()
        self._new = PopulationCursor(self._registry)
        self._background = PopulationCursor(self._registry)
        self._pending: ObservationBatch | None = None
        self._request: tuple[int, int, tuple[str, ...]] | None = None
        self._pages: Any = None
        self._valid = True

    def _validate(self) -> None:
        require(self._valid, "Population reader interrupted; readmit from zero.")
        require(
            self._runner.scientific_runtime() is self._runtime
            and self._runtime.tree.descendants is self._registry,
            "Population runtime changed; cold readmission required.",
        )
        require(
            self._registry.population_high_water()[0] == self._epoch,
            "Population epoch changed; cold readmission required.",
        )

    def request(
        self, *, limit: int = 96, max_bytes: int = 1048576, hints: tuple[str, ...] = ()
    ) -> ObservationBatch:
        """Return bounded immutable rows plus positions; hints are optional refreshes."""
        # Exact primitive bounds reject bools and coercing custom request types.
        # pylint: disable=unidiomatic-typecheck
        self._validate()
        require(
            type(limit) is int
            and 3 <= limit <= 4096
            and type(max_bytes) is int
            and max_bytes > 0,
            "Invalid Population response bounds.",
        )
        share = limit // 3
        require(
            len(hints) <= limit - 2 * share and all(type(key) is str for key in hints),
            "Population hints exceed their bounded share.",
        )
        request = (limit, max_bytes, hints)
        if self._pending is not None:
            require(
                request == self._request,
                "Pending Population request parameters differ.",
            )
            return self._pending
        try:
            new = self._new.page(limit=share, max_bytes=65536)
            background = self._background.page(
                limit=share, max_bytes=65536, high_water=self._background_high
            )
            lookup = self._registry.public_node_lookup()
            keys = tuple(
                dict.fromkeys(
                    [
                        key
                        for page in (new, background)
                        for _, key in page.entries
                        if key is not None
                    ]
                    + [key for key in hints if key in lookup]
                )
            )
            source = self._runner.observations(selective=True)
            metadata = json.dumps(
                {
                    "observation": json.loads(source.projection_source),
                    "creations": asdict(new),
                    "background": asdict(background),
                    "absent_hints": [key for key in hints if key not in lookup],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            require(
                len(metadata) < max_bytes, "Population response exceeds byte limit."
            )
            projected = source.project(keys, max_bytes=max_bytes - len(metadata))
            self._validate()
            self._pending = ObservationBatch(metadata, projected.rows)
            self._request = request
            self._pages = new, background
        except BaseException:
            self._new.cancel()
            self._background.cancel()
            raise
        return self._pending

    def acknowledge(self, response: ObservationBatch) -> None:
        """Advance only the exact pending immutable response after caller admission."""
        from anemone.trees.descendants import PopulationCursor

        self._validate()
        require(
            self._pending is not None and response == self._pending,
            "Missing, conflicting or stale Population acknowledgement.",
        )
        new, background = self._pages
        try:
            self._new.acknowledge(new)
            self._background.acknowledge(background)
        except BaseException:
            self._valid = False
            raise
        if background.stop == self._background_high:
            self._background = PopulationCursor(self._registry)
            self._background_high = self._registry.population_high_water()[1]
        self._pending = None
        self._request = None
        self._pages = None


class PythonObservations:
    """Project Python's existing inventory with one retained node-ID index.

    Capture requires the runner's ordinary exclusive scientific ownership. The
    runtime and prediction-origin fence detect changes before consumer acceptance;
    they do not grant publication authority or replace the origin audit.
    """

    def __init__(self, runner: Any, *, selective: bool = False) -> None:
        """Capture the existing export order and its application-owned source fence."""
        self.runner = runner
        self._runtime = runner.scientific_runtime()
        self._tree = self._runtime.tree
        tracker: GrowthPredictionOrigins | None = runner.prediction_origins()
        require(
            tracker is not None and tracker.valid,
            "Missing observed Python origins.",
        )
        assert tracker is not None
        self._tracker = tracker
        self._mutation_revision = getattr(self._tracker, "mutation_revision", 0)
        self._revision = self._tracker.revision
        self._generation = self._tracker.generation
        self._evaluator_version = self._runtime.evaluator_version
        self._count: int = runner.current_tree_size()
        self._ids: tuple[str, ...] | None = None
        self._by_id: Mapping[str, Any] = {}
        if selective and callable(getattr(self._runtime, "_nodes_by_public_id", None)):
            self._by_id = self._runtime._nodes_by_public_id()
        else:
            self._capture_inventory()
        require(len(self._by_id) == self._count, "Python observation inventory changed")
        self.root_node_id = str(self._runtime.tree.root_node.id)
        self.projection_source = json.dumps(
            {
                "scope": uuid.uuid4().hex,
                "generation": self._generation,
                "revision": self._revision,
                "evaluator_version": self._evaluator_version,
                "root": self.root_node_id,
                "nodes": self._count,
            },
            sort_keys=True,
        ).encode()
        self.metadata: dict[str, Any] = {}
        self.nodes = self
        self._current: tuple[str, dict[str, Any]] | None = None
        self._current_facts: tuple[str, PopulationFacts] | None = None
        self.validate()
        self._population_proofs: _PythonPopulationProofs | None = None
        if not selective:
            self._prepare_population_proofs()

    def _capture_inventory(self) -> None:
        by_id: dict[str, Any] = {}
        for node in self.runner.iter_scientific_nodes():
            key = str(node.id)
            require(key not in by_id, "Duplicate Python node identity.")
            by_id[key] = node
        self._by_id = by_id
        self._ids = tuple(by_id)

    @property
    def ids(self) -> tuple[str, ...]:
        """Materialize the historical full order; this is explicitly O(N)."""
        self.validate()
        if self._ids is None:
            self._capture_inventory()
            self.validate()
        assert self._ids is not None
        return self._ids

    def _prepare_population_proofs(self) -> None:
        prepare = getattr(self.runner, "_population_proofs_for", None)
        self._population_proofs = cast(
            "_PythonPopulationProofs | None",
            prepare(self.ids) if callable(prepare) else None,
        )

    def project(
        self, ids: tuple[str, ...], *, max_bytes: int = 1024 * 1024
    ) -> ObservationBatch:
        """Detach selected rows within the already audited, exclusively owned scope.

        Opening the scope retains the complete origin audit. Warm queries reuse
        it only while Growth performs no intervening writes. This is not a cache
        across scientific mutations or a complete-population integrity certificate.
        """
        return _project(self, ids, max_bytes)

    def validate(self) -> None:
        """Reject writes, evaluator changes, generation changes and restored graphs."""
        require(
            self.runner.scientific_runtime() is self._runtime
            and self._runtime.tree is self._tree
            and self._tracker.valid
            and getattr(self.runner, "_prediction_origins", self._tracker)
            is self._tracker
            and self._tracker.revision == self._revision
            and getattr(self._tracker, "mutation_revision", 0)
            == self._mutation_revision
            and self._tracker.generation == self._generation
            and self._runtime.evaluator_version == self._evaluator_version
            and self.runner.current_tree_size() == self._count,
            "Python observation source changed",
        )
        descendants = getattr(self._tree, "descendants", None)
        if descendants is not None and getattr(descendants, "strict_public_ids", False):
            # The owner's O(1) validity check also refuses interrupted membership.
            descendants.public_node_lookup()

    def __len__(self) -> int:
        """Return the complete captured population size."""
        return self._count

    def selected(self, ids: tuple[str, ...]) -> Iterator[TrainingNodeSnapshot]:
        """Reuse the existing export and scientific value contract in caller order."""
        self.validate()
        for key in ids:
            self.validate()
            node = self._by_id[key]
            item = self.runner.training_node_snapshot(node)
            self._current = (
                key,
                _value_contract(node, item, NodeTargetSource.TREE_VALUE),
            )
            self._current_facts = (
                key,
                replace(
                    _reference_facts(node.state.to_atomheart_state()),
                    anchor_sha256=state_reference_digest(item.state_ref_payload),
                ),
            )
            yield item
        self.validate()

    def population_nodes(self) -> Iterator[TrainingNodeSnapshot]:
        """Validate all nodes but construct replay anchors only for selected rows."""
        self.validate()
        if self._population_proofs is None:
            self._prepare_population_proofs()
        for key in self.ids:
            self.validate()
            node = self._by_id[key]
            state = node.state.to_atomheart_state()
            if self._population_proofs is None:
                _validate_python_history(state)
                facts = _reference_facts(state)
            else:
                facts = self._population_proofs.validated_population_facts(key, state)
            item = self.runner.training_node_snapshot(node, include_state_ref=False)
            self._current = (
                key,
                _value_contract(node, item, NodeTargetSource.TREE_VALUE),
            )
            self._current_facts = key, facts
            yield item
        self.validate()

    def reference_facts(self, key: str) -> PopulationFacts:
        """Bind only the current fenced row; retain no cross-generation cache."""
        self.validate()
        require(
            self._current_facts is not None and self._current_facts[0] == key,
            "Python population reference is not the current observed row",
        )
        assert self._current_facts is not None
        return self._current_facts[1]

    def __iter__(self) -> Iterator[TrainingNodeSnapshot]:
        """Preserve the runner's depth and creation inventory order."""
        return self.selected(self.ids)

    def contract(self, key: str) -> dict[str, Any]:
        """Reuse the current full-value contract without a second state projection."""
        self.validate()
        if self._current is None or self._current[0] != key:
            next(self.selected((key,)))
        assert self._current is not None
        return self._current[1]

    def reevaluation(self, ids: tuple[str, ...]) -> Iterator[TrainingNodeSnapshot]:
        """Project states and terminal evidence, preserving lexical caller order."""
        self.validate()
        for key in ids:
            self.validate()
            node = self._by_id[key]
            terminal = node.is_over()
            terminal_value = None
            if terminal:
                evaluation = node.tree_evaluation
                value = evaluation.tree_value
                if value is None:
                    value = evaluation.direct_value
                terminal_value = None if value is None else value.score
            yield _reevaluation_snapshot(
                key,
                node.tree_depth,
                _CODEC.dump_state_ref(node.state.to_atomheart_state()),
                terminal=terminal,
                terminal_value=terminal_value,
            )
        self.validate()

    def observe(self, *, limit: int) -> tuple[TrainingNodeSnapshot, ...]:
        """Return a complete small population, refusing an insufficient limit."""
        require(len(self) <= limit, "Complete observation exceeds requested limit")
        return tuple(self)
