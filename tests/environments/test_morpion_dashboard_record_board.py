"""Record pictures use authenticated current snapshots, not frontier predictions."""

import json
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from anemone.node_evaluation.common import canonical_value
from valanga import Outcome
from valanga.over_event import OverEvent

from chipiron.environments.morpion.bootstrap import record_status
from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
    save_closed_scientific_snapshot,
)
from chipiron.environments.morpion.bootstrap.dashboard import history_view as history
from chipiron.environments.morpion.bootstrap.scientific_stream import ENCODING
from chipiron.environments.morpion.bootstrap.sharded_training_v2 import (
    save_scientific_training_generation,
)
from tests.environments.test_morpion_sharded_training_v2 import (
    PRODUCER,
    Evaluation,
    nodes_fixture,
)

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.sharded_training_reader import (
        ShardedTrainingGenerationView,
    )
    from chipiron.environments.morpion.learning.tree_to_dataset import (
        TrainingTreeSource,
    )


def source(root: Path, layout: str, *, terminal: bool = True) -> Path:
    """Use legal geometry with declared certainty, not a claim these boards solved."""
    nodes = nodes_fixture()
    if terminal:
        nodes[2].tree_evaluation = Evaluation(
            canonical_value.make_terminal_value(
                score=1, over_event=OverEvent(outcome=Outcome.DRAW)
            ),
            None,
        )
    if layout == "v2":
        return save_scientific_training_generation(
            nodes=nodes,
            root_node_id="0",
            output_dir=root,
            generation=1,
            producer=PRODUCER,
        )[0]
    return save_closed_scientific_snapshot(
        nodes=nodes,
        root_node_id="0",
        destination=root,
        generation=1,
        producer=PRODUCER,
        encoding=ENCODING if layout == "closed-zstd" else None,
    )[0]


def select_source(
    monkeypatch: pytest.MonkeyPatch, path: Path, cache_parent: Path
) -> None:
    """Resolve the synthetic publication; forbid accidental legacy materialization."""
    monkeypatch.setattr(
        history,
        "_resolve_latest_tree_snapshot_reference",
        lambda _: history._ResolvedTreeSnapshotReference(path, "fixture"),
    )

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Current record must not materialize the full legacy snapshot")

    monkeypatch.setattr(history, "_load_resolved_training_tree_snapshot", forbidden)
    monkeypatch.setattr(
        history,
        "TemporaryDirectory",
        partial(history.TemporaryDirectory, dir=cache_parent),
    )


@pytest.mark.parametrize("layout", ["closed", "closed-zstd", "v2"])
def test_current_record_svg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Render numbered points; deeper FORCED and higher estimates cannot win."""
    path = source(tmp_path / "science", layout)
    before = {p: p.read_bytes() for p in path.parent.rglob("*") if p.is_file()}
    select_source(monkeypatch, path, tmp_path)
    board = history.build_current_certified_record_board_view(tmp_path)
    assert board is not None
    assert (board.moves_since_start, board.total_points) == (1, 37)
    assert board.is_terminal and board.is_exact
    assert "<svg" in board.board_svg and ">1</text>" in board.board_svg
    assert ">1</text>" not in history.build_certified_record_replay_svg(board, 0)
    assert before == {p: p.read_bytes() for p in path.parent.rglob("*") if p.is_file()}


def test_no_terminal_is_not_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FORCED exactness alone does not produce a terminal record picture."""
    path = source(tmp_path / "science", "closed-zstd", terminal=False)
    select_source(monkeypatch, path, tmp_path)
    assert history.build_current_certified_record_board_view(tmp_path) is None


def test_record_refuses_changed_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stored record picture does not bypass source authentication."""
    path = source(tmp_path / "science", "closed")
    select_source(monkeypatch, path, tmp_path)
    manifest = json.loads(path.read_text())
    shard = path.parent / manifest["update_shard"]["path"]
    shard.write_bytes(shard.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        history.build_current_certified_record_board_view(tmp_path)


@pytest.mark.parametrize("layout", ["v2", "closed", "closed-zstd"])
def test_requested_statistics_use_authenticated_scientific_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Current scientific exports provide bounded, read-only whole-tree summaries."""
    path = source(tmp_path / "science", layout)
    select_source(monkeypatch, path, tmp_path)
    before = {p: p.read_bytes() for p in path.parent.rglob("*") if p.is_file()}
    statistics = history.load_saved_tree_statistics(tmp_path)
    assert statistics.error_message is None
    assert statistics.snapshot_path == path
    assert statistics.tree_status is not None
    assert statistics.tree_status.num_nodes == 4
    assert statistics.tree_status.depth_node_counts == {0: 1, 1: 2, 2: 1}
    assert statistics.classification is not None
    assert statistics.classification.total_nodes == 4
    assert statistics.classification.exact_nodes == 2
    assert statistics.classification.terminal_nodes == 1
    assert statistics.classification.non_exact_non_terminal_nodes == 2
    assert statistics.classification.unknown_classification_nodes == 0
    assert statistics.depth_distribution[-1].cumulative_nodes == 4
    assert before == {p: p.read_bytes() for p in path.parent.rglob("*") if p.is_file()}
    assert not list(tmp_path.glob("morpion-tree-statistics-*"))


def test_statistics_refuse_changed_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Damage is explicit; never display old cycle counters as authenticated stats."""
    path = source(tmp_path / "science", "closed")
    select_source(monkeypatch, path, tmp_path)
    manifest = json.loads(path.read_text())
    shard = path.parent / manifest["update_shard"]["path"]
    shard.write_bytes(shard.read_bytes() + b"\n")
    statistics = history.load_saved_tree_statistics(tmp_path)
    assert statistics.error_message
    assert statistics.tree_status is None
    assert statistics.classification is None
    assert statistics.depth_distribution == ()
    assert not list(tmp_path.glob("morpion-tree-statistics-*"))


def test_record_reuses_index_but_still_rejects_changed_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated reads reuse indexing; tampered shard bytes never inherit trust."""
    path = source(tmp_path / "science", "closed-zstd")
    select_source(monkeypatch, path, tmp_path)
    original = history.ShardedTrainingGenerationView
    observations: list[tuple[bool, Path]] = []

    def reader(*args: Any, **kwargs: Any) -> ShardedTrainingGenerationView:
        view = original(*args, **kwargs)
        observations.append((view.index_reused, view.index_path))
        return view

    monkeypatch.setattr(history, "ShardedTrainingGenerationView", reader)
    first = history.build_current_certified_record_board_view(tmp_path)
    second = history.build_current_certified_record_board_view(tmp_path)
    assert first == second and first is not None
    assert observations == [(False, observations[0][1]), (True, observations[0][1])]
    manifest = json.loads(path.read_text())
    shard = path.parent / manifest["update_shard"]["path"]
    shard.write_bytes(shard.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        history.build_current_certified_record_board_view(tmp_path)


def test_record_selection_decodes_only_winner_with_identical_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compact lengths preserve score, first-tie and variant rules without replay."""
    from atomheart.games.morpion import MorpionDynamics, Variant, initial_state
    from atomheart.games.morpion.checkpoints import MorpionStateCheckpointCodec

    from tests.environments.morpion_training_snapshot_helpers import (
        make_training_node_snapshot,
    )

    dynamics, codec = MorpionDynamics(), MorpionStateCheckpointCodec()
    state = initial_state()
    nodes = []
    for moves in range(1, 13):
        state = dynamics.step(state, dynamics.all_legal_actions(state)[0]).next_state
        nodes.append(
            make_training_node_snapshot(
                node_id=str(moves),
                parent_ids=(),
                child_ids=(),
                depth=1000 - moves,  # Never rank by depth or backed-up score.
                state_ref_payload=codec.dump_state_ref(state),
                direct_value_scalar=float(1000 - moves),
                backed_up_value_scalar=float(1000 - moves),
                is_terminal=True,
                is_exact=True,
                over_event_label=None,
                visit_count=1,
                metadata={},
            )
        )
    # Equal moves retain the first node; higher ineligible records cannot win.
    later = dynamics.step(state, dynamics.all_legal_actions(state)[0]).next_state
    bigger = codec.dump_state_ref(later)
    alternate = initial_state(Variant("5D"))
    for _ in range(13):
        alternate = dynamics.step(
            alternate, dynamics.all_legal_actions(alternate)[0]
        ).next_state
    nodes.extend([
        replace(nodes[-1], node_id="equal"),
        replace(
            nodes[-1],
            node_id="other-variant",
            state_ref_payload=codec.dump_state_ref(alternate),
        ),
        replace(
            nodes[-1], node_id="forced", is_terminal=False, state_ref_payload=bigger
        ),
        replace(
            nodes[-1], node_id="not-exact", is_exact=False, state_ref_payload=bigger
        ),
    ])
    snapshot = cast("TrainingTreeSource", SimpleNamespace(nodes=tuple(nodes)))
    expected = record_status.select_best_certified_record_candidate_from_training_tree_snapshot(
        snapshot
    )
    loaded: list[tuple[str, ...]] = []

    def load_nodes(ids: tuple[str, ...]) -> tuple[Any, ...]:
        loaded.append(ids)
        return tuple(
            node for identifier in ids for node in nodes if node.node_id == identifier
        )

    view = cast(
        "ShardedTrainingGenerationView",
        SimpleNamespace(
            iter_nodes_in_export_order=lambda: iter(nodes), load_nodes=load_nodes
        ),
    )
    decoded: list[object] = []
    original = record_status.decode_morpion_state_ref_payload

    def decode(payload: object) -> Any:
        decoded.append(payload)
        return original(payload)

    monkeypatch.setattr(record_status, "decode_morpion_state_ref_payload", decode)
    actual = history._best_indexed_record_candidate(view)
    assert actual == expected and actual is not None and actual.node_id == "12"
    assert loaded == [("12",)]
    assert len(decoded) == 1  # Twelve eligible 5T candidates, only one full replay.
