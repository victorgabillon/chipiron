"""Source-fenced observations over the one graph owned by a search runner.

Dataset sampling, descendant labels and acceptance remain with their existing
application owners. These projections retain no second graph or scientific state.
"""

import json
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

from anemone.node_evaluation.common.value_candidate import ValueCandidateSource
from anemone.node_evaluation.common.value_snapshot import (
    NodeTargetSource,
    NodeValueSnapshot,
)
from anemone.training_export import TrainingNodeSnapshot
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
from atomheart.games.morpion.state import MorpionState, Variant, norm_seg
from valanga.evaluations import Certainty, Value

from chipiron.environments.morpion.bootstrap.generation_publication_io import require
from chipiron.environments.morpion.bootstrap.sharded_training_v2 import (
    _value_contract,
    observed_value_contract,
)
from chipiron.environments.morpion.players.evaluators.morpion_state_evaluator import (
    _terminal_over_event,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
        GrowthPredictionOrigins,
    )

_CODEC = MorpionStateCheckpointCodec()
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


def snapshot(row: dict[str, Any]) -> TrainingNodeSnapshot:
    """Keep Python's unique parents and sorted child multiplicity, plus edge order."""
    slots = values(row)
    board = row["physical_state"]
    state = state_from_geometry(board["variant"], board["points"], board["lines"])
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
        state_ref_payload=_CODEC.dump_state_ref(state),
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


class NativeObservations:
    """Sized, source-fenced projection consumed by compact_dataset_stream.

    Retain only the export-order IDs and one current DTO/value contract. Geometry
    exists only in bounded windows and in the selected output cohort. The engine
    remains the sole owner of topology, values, evidence and direct-write tokens.
    """

    def __init__(self, search: Any, *, window: int = 128) -> None:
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
        order: list[tuple[int, int]] = []
        for start in range(0, self.fence["nodes"], window):
            page = json.loads(
                search.observation_page(
                    self.fence["epoch"],
                    self.fence["revision"],
                    start,
                    window,
                    include_edges=False,
                )
            )
            order.extend((row["depth"], row["id"]) for row in page["nodes"])
        self.ids = tuple(str(key) for _, key in sorted(order))
        require(
            len(self.ids) == self.fence["nodes"], "Incomplete observation population"
        )
        self.nodes = self
        self._current: tuple[str, dict[str, Any]] | None = None
        self.validate()

    def validate(self) -> None:
        """Refuse mutation, evaluator replacement and restoration of the source."""
        require(
            json.loads(self.search.source()) == self.fence,
            "Native observation source changed",
        )

    def __len__(self) -> int:
        """Return the complete fenced population count."""
        return len(self.ids)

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
            item = snapshot(row)
            # Python's historical export records terminal births before opening;
            # the native graph structurally knows their empty legal inventory.
            opening = row["opening_complete"] and not row["terminal"]
            self._current = (
                item.node_id,
                observed_value_contract(item, values(row), opening),
            )
            yield item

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


class PythonObservations:
    """Project Python's existing inventory with one retained node-ID index.

    Capture requires the runner's ordinary exclusive scientific ownership. The
    runtime and prediction-origin fence detect changes before consumer acceptance;
    they do not grant publication authority or replace the origin audit.
    """

    def __init__(self, runner: Any) -> None:
        """Capture the existing export order and its application-owned source fence."""
        self.runner = runner
        self._runtime = runner.scientific_runtime()
        tracker: GrowthPredictionOrigins | None = runner.prediction_origins()
        require(
            tracker is not None and tracker.valid,
            "Missing observed Python origins.",
        )
        assert tracker is not None
        self._tracker = tracker
        self._revision = self._tracker.revision
        self._generation = self._tracker.generation
        self._evaluator_version = self._runtime.evaluator_version
        self._by_id: dict[str, Any] = {}
        for node in runner.iter_scientific_nodes():
            key = str(node.id)
            require(key not in self._by_id, "Duplicate Python node identity.")
            self._by_id[key] = node
        self.ids = tuple(self._by_id)
        self.root_node_id = str(self._runtime.tree.root_node.id)
        self.metadata: dict[str, Any] = {}
        self.nodes = self
        self._current: tuple[str, dict[str, Any]] | None = None
        self.validate()

    def validate(self) -> None:
        """Reject writes, evaluator changes, generation changes and restored graphs."""
        require(
            self.runner.scientific_runtime() is self._runtime
            and self._tracker.valid
            and self._tracker.revision == self._revision
            and self._tracker.generation == self._generation
            and self._runtime.evaluator_version == self._evaluator_version
            and self.runner.current_tree_size() == len(self),
            "Python observation source changed",
        )

    def __len__(self) -> int:
        """Return the complete captured population size."""
        return len(self.ids)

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
            yield item
        self.validate()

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
