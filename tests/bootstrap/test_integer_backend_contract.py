"""Independent Integer witnesses for the declared Python search schedule.

These expectations come from the two game operations and explicit short paths,
not an oracle passed to learning. Backend IDs may differ; state, row and edge order
may not. A future native fixture must explicitly implement this comparison profile.
Only the real Python backend is exercised here until that consumer is available.
"""

from random import Random
from typing import TYPE_CHECKING, cast

import pytest
from anemone.value_updates import NodeValueUpdate

from chipiron.environments.integer_reduction.bootstrap.learning import batch, exact_rows
from chipiron.environments.integer_reduction.bootstrap.search import (
    IntegerSearch,
    create_search,
)

if TYPE_CHECKING:
    from anemone.training_export import TrainingNodeSnapshot

    from chipiron.bootstrap.search_backend import SearchBackend

type State = tuple[int, int]

FOUR_ORDER: tuple[State, ...] = ((4, 7), (2, 8), (3, 8), (2, 9), (1, 9), (1, 10))
FOUR_EDGES: dict[State, tuple[tuple[str, State], ...]] = {
    (4, 7): (("half", (2, 8)), ("dec1", (3, 8))),
    (2, 8): (("half", (1, 9)), ("dec1", (1, 9))),
    (3, 8): (("dec1", (2, 9)),),
    (2, 9): (("half", (1, 10)), ("dec1", (1, 10))),
    (1, 9): (),
    (1, 10): (),
}
TWELVE_ORDER: tuple[State, ...] = (
    (12, 0),
    (6, 1),
    (11, 1),
    (10, 2),
    (3, 2),
    (5, 2),
    (4, 3),
    (2, 3),
    (5, 3),
    (9, 3),
    (8, 4),
    (4, 4),
    (1, 4),
    (2, 4),
    (3, 4),
)
TWELVE_EDGES: dict[State, tuple[tuple[str, State], ...]] = {
    (12, 0): (("half", (6, 1)), ("dec1", (11, 1))),
    (6, 1): (("half", (3, 2)), ("dec1", (5, 2))),
    (11, 1): (("dec1", (10, 2)),),
    (10, 2): (("half", (5, 3)), ("dec1", (9, 3))),
    (3, 2): (("dec1", (2, 3)),),
    (5, 2): (("dec1", (4, 3)),),
    (4, 3): (("half", (2, 4)), ("dec1", (3, 4))),
    (2, 3): (("half", (1, 4)), ("dec1", (1, 4))),
    (5, 3): (("dec1", (4, 4)),),
    (9, 3): (("dec1", (8, 4)),),
    (8, 4): (),
    (4, 4): (),
    (1, 4): (),
    (2, 4): (),
    (3, 4): (),
}


@pytest.fixture
def offset_backend() -> SearchBackend:
    """Use the real default evaluator at accumulated step seven, depth zero."""
    return IntegerSearch(create_search(root=4, steps=7))


@pytest.fixture
def partial_backend() -> SearchBackend:
    """Use the same weak +20 predictor as the ordinary two-round demonstration."""
    return IntegerSearch.fresh(lambda _: 20.0)


def state(row: TrainingNodeSnapshot) -> State:
    """Normalize only the backend's public state payload, never its row order."""
    assert isinstance(row.state_ref_payload, tuple)
    return cast("State", row.state_ref_payload)


def assert_links(
    rows: tuple[TrainingNodeSnapshot, ...],
    expected: dict[State, tuple[tuple[str, State], ...]],
) -> None:
    """Check independent ordered actions, duplicate edges and unique parent sets."""
    by_id = {row.node_id: state(row) for row in rows}
    assert len(by_id) == len(rows)
    for row in rows:
        edges = expected[state(row)]
        assert tuple(by_id[child] for child in row.child_ids) == tuple(
            child for _, child in edges
        )
        metadata = row.metadata["search_observation_v1"]
        assert tuple((name, by_id[child]) for name, child in metadata["edges"]) == edges
        assert {by_id[parent] for parent in row.parent_ids} == {
            parent
            for parent, links in expected.items()
            if any(child == state(row) for _, child in links)
        }
        assert len(row.parent_ids) == len(set(row.parent_ids))
        assert metadata["complete"] is (state(row)[0] == 1 or bool(edges))


def assert_slots(
    row: TrainingNodeSnapshot,
    *,
    direct: float,
    tree: float | None,
    exact: bool,
) -> None:
    """Keep direct estimates distinct from backed-up proofs and terminal rewards."""
    terminal = state(row)[0] == 1
    assert row.direct_value_scalar == pytest.approx(direct, rel=0, abs=1e-12)
    assert row.tree_value_scalar == tree
    assert row.backed_up_value_scalar == tree
    assert row.target_value_scalar == tree
    assert row.effective_value_scalar == pytest.approx(
        direct if tree is None else tree, rel=0, abs=1e-12
    )
    assert row.effective_value_source == (
        "direct_self" if tree is None else "tree_child"
    )
    assert row.is_terminal is terminal
    assert row.is_exact is exact
    metadata = row.metadata["search_observation_v1"]
    assert metadata["direct_certainty"] == ("terminal" if terminal else "estimate")
    assert metadata["tree_certainty"] == (
        None if tree is None else "forced" if exact else "estimate"
    )
    assert metadata["effective_certainty"] == (
        "terminal" if terminal else "forced" if exact else "estimate"
    )


def test_offset_objective_order_parallel_edges_and_exact_training_rows(
    offset_backend: SearchBackend,
) -> None:
    """4→2→1 costs nine; 4→3→2→1 costs ten at initial offset seven."""
    offset_backend.grow(3)
    rows = offset_backend.observe(limit=20)
    assert tuple(map(state, rows)) == FOUR_ORDER
    assert_links(rows, FOUR_EDGES)
    targets = (-9.0, -9.0, -10.0, -10.0, -9.0, -10.0)
    for row, target in zip(rows, targets, strict=True):
        value, steps = state(row)
        assert row.depth == steps - 7
        assert_slots(
            row,
            direct=-float(steps) if value == 1 else -steps / 0.99999999**row.depth,
            tree=None if value == 1 else target,
            exact=True,
        )
        assert row.metadata["search_observation_v1"]["direct_generation"] == 0
    selected = exact_rows(rows)
    assert tuple((r.value, r.steps) for r in selected) == FOUR_ORDER
    assert tuple(r.node_id for r in selected) == tuple(r.node_id for r in rows)
    assert tuple(r.target for r in selected) == targets
    assert all(r.source == "effective_value" for r in selected)
    tensors = batch(selected)
    assert tensors.input_tensor.tolist() == [list(s) for s in FOUR_ORDER]
    assert tensors.target_tensor.tolist() == [[value] for value in targets]
    assert offset_backend.recommendation(Random(9)) == "half"


def test_partial_observations_proof_membership_and_detached_metadata(
    partial_backend: SearchBackend,
) -> None:
    """Only the proved 3→2→1 chain supplies labels after four depth expansions."""
    partial_backend.grow(4)
    rows = partial_backend.observe(limit=20)
    assert tuple(map(state, rows)) == TWELVE_ORDER
    assert_links(rows, TWELVE_EDGES)
    proved = {(3, 2), (2, 3), (1, 4)}
    frontier_estimate = 20 * (1 / 0.99999999) ** 4
    for row in rows:
        terminal = state(row)[0] == 1
        tree = (
            None
            if not row.child_ids
            else -4.0
            if state(row) in proved
            else frontier_estimate
        )
        assert_slots(
            row,
            direct=-4.0 if terminal else 20 * (1 / 0.99999999) ** row.depth,
            tree=tree,
            exact=state(row) in proved,
        )
    selected = exact_rows(rows)
    assert tuple((r.value, r.steps, r.target, r.terminal) for r in selected) == (
        (3, 2, -4.0, False),
        (2, 3, -4.0, False),
        (1, 4, -4.0, True),
    )
    heldout = (2, 3)
    training = tuple(r for r in selected if (r.value, r.steps) != heldout)
    assert tuple((r.value, r.steps) for r in training) == ((3, 2), (1, 4))
    assert batch(training).target_tensor.tolist() == [[-4.0], [-4.0]]
    before = partial_backend.fingerprint()
    rows[0].metadata["search_observation_v1"]["edges"] = ()
    rows[0].metadata["search_observation_v1"]["direct_certainty"] = "terminal"
    assert partial_backend.fingerprint() == before
    assert_links(partial_backend.observe(limit=20), TWELVE_EDGES)


def test_shared_child_decrease_switch_exact_protection_and_subsequent_growth(
    partial_backend: SearchBackend,
) -> None:
    """A decreased shared estimate reaches both parents and every affected ancestor."""
    partial_backend.grow(5)
    inputs = partial_backend.prediction_inputs(limit=512)
    assert tuple(row.state_ref for row in inputs) == ((2, 5), (3, 5), (4, 5), (7, 5))
    partial_backend.apply(
        tuple(
            NodeValueUpdate(
                row.node_id,
                40.0 if row.state_ref == (2, 5) else -50.0,
                is_exact=False,
                is_terminal=False,
            )
            for row in inputs
        )
    )
    before = partial_backend.observe(limit=32)
    by_state = {state(row): row for row in before}
    by_id = {row.node_id: state(row) for row in before}
    shared = by_state[(2, 5)]
    assert {by_id[parent] for parent in shared.parent_ids} == {(3, 4), (4, 4)}
    generation = partial_backend.generation
    partial_backend.switch(lambda _: -30.0)
    assert partial_backend.generation == generation + 1
    assert partial_backend.observe(limit=32) == before

    decrease = NodeValueUpdate(shared.node_id, -6.0, is_exact=False, is_terminal=False)
    invalid = NodeValueUpdate(
        by_state[(2, 3)].node_id, 100.0, is_exact=False, is_terminal=False
    )
    fingerprint = partial_backend.fingerprint()
    with pytest.raises(ValueError, match="exact-node"):
        partial_backend.apply((decrease, invalid))
    assert partial_backend.fingerprint() == fingerprint
    assert partial_backend.observe(limit=32) == before
    result = partial_backend.apply((decrease,))
    assert result["applied"] == 1
    assert result["ancestors"] is not None and result["ancestors"] >= 2

    expected = {
        (12, 0): -4.0,
        (6, 1): -4.0,
        (11, 1): -6.0,
        (10, 2): -6.0,
        (3, 2): -4.0,
        (5, 2): -5.0,
        (4, 3): -5.0,
        (2, 3): -4.0,
        (5, 3): -6.0,
        (9, 3): -50.0,
        (8, 4): -50.0,
        (4, 4): -6.0,
        (1, 4): -4.0,
        (2, 4): -5.0,
        (3, 4): -6.0,
        (2, 5): -6.0,
        (1, 5): -5.0,
        (3, 5): -50.0,
        (4, 5): -50.0,
        (7, 5): -50.0,
    }
    after = partial_backend.observe(limit=32)
    assert tuple(map(state, after)) == tuple(expected)
    for row in after:
        previous = by_state[state(row)]
        assert previous.direct_value_scalar is not None
        assert_slots(
            row,
            direct=(-6.0 if state(row) == (2, 5) else previous.direct_value_scalar),
            tree=expected[state(row)] if row.child_ids else None,
            exact=previous.is_exact,
        )
        if previous.is_exact:
            assert row == previous
        else:
            assert not row.is_exact  # A numerically good estimate is still not proof.
        if state(row) == (2, 5):
            assert row.direct_value_scalar == -6.0
            assert (
                row.metadata["search_observation_v1"]["direct_generation"]
                == generation + 1
            )
        else:
            assert row.direct_value_scalar == previous.direct_value_scalar
            assert (
                row.metadata["search_observation_v1"]["direct_generation"]
                == (previous.metadata["search_observation_v1"]["direct_generation"])
            )
    assert by_state[(12, 0)].effective_value_scalar == 40.0
    assert {
        row.effective_value_scalar for row in after if state(row) in {(3, 4), (4, 4)}
    } == {-6.0}

    partial_backend.grow()
    continued = partial_backend.observe(limit=32)
    created = tuple(row for row in continued if row.node_id not in by_id)
    assert created and any(not row.is_terminal for row in created)
    for row in created:
        _, steps = state(row)
        assert row.direct_value_scalar == pytest.approx(
            -float(steps) if row.is_terminal else -30 * (1 / 0.99999999) ** row.depth,
            rel=0,
            abs=1e-12,
        )
        assert (
            row.metadata["search_observation_v1"]["direct_generation"] == generation + 1
        )
    assert partial_backend.recommendation(Random(9)) == "half"
