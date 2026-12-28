"""Bounded detached observations over one native graph, for existing consumers.

This is an experimental source adapter, not a second graph or acceptance owner.
The compact Dataset implementation still owns population analysis and sampling.
"""

import json
from typing import TYPE_CHECKING, Any

from anemone.node_evaluation.common.value_candidate import ValueCandidateSource
from anemone.node_evaluation.common.value_snapshot import NodeValueSnapshot
from anemone.training_export import TrainingNodeSnapshot
from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec
from examples.native_neural.geometry import state_from_geometry
from valanga.evaluations import Certainty, Value

from chipiron.environments.morpion.bootstrap.generation_publication_io import require
from chipiron.environments.morpion.bootstrap.sharded_training_v2 import (
    observed_value_contract,
)
from chipiron.environments.morpion.players.evaluators.morpion_state_evaluator import (
    _terminal_over_event,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

_CODEC = MorpionStateCheckpointCodec()
_SOURCES = {
    "none": ValueCandidateSource.NONE,
    "direct": ValueCandidateSource.DIRECT_SELF,
    "tree": ValueCandidateSource.TREE_CHILD,
}


def values(row: dict) -> NodeValueSnapshot:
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


def snapshot(row: dict) -> TrainingNodeSnapshot:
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
        order = []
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
        self._current: tuple[str, dict] | None = None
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

    def records(self, ids: tuple[str, ...], *, states: bool = True) -> Iterator[dict]:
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
                    include_edges=states,
                )
            )
            yield from page["nodes"]
        self.validate()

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

    def contract(self, key: str) -> dict:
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
