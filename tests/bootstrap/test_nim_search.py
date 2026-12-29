"""Independent fixed-White Nim witnesses through the shared Python adapter."""

from copy import deepcopy
from dataclasses import replace
from random import Random
from typing import TYPE_CHECKING

import pytest
from anemone.progress_monitor.progress_monitor import TreeBranchLimit
from anemone.value_updates import NodeValueUpdate
from atomheart.games.nim import NimDynamics, NimState
from valanga import Color
from valanga.evaluations import Certainty

from chipiron.environments.nim.bootstrap.oracle import (
    exhaustive_oracle,
    optimal_actions,
    oracle_value,
)
from chipiron.environments.nim.bootstrap.search import (
    NimBackend,
    NimCodec,
    NimEvaluator,
    state_ref,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("turn", ["white", "black"])
def test_terminal_signs_identity_and_estimates(turn: str) -> None:
    """Fixed-White terminal proof is independent of the side to move."""
    color = Color.WHITE if turn == "white" else Color.BLACK
    opponent = "black" if turn == "white" else "white"
    terminal = NimBackend(0, turn).fresh(lambda _: 100.0).observe(limit=4)[0]
    assert terminal.is_exact and terminal.is_terminal
    assert terminal.effective_value_scalar == (-1.0 if turn == "white" else 1.0)
    slots = terminal.metadata["search_observation_v1"]
    assert slots["direct_certainty"] == "terminal"
    assert slots["proofs"]["effective"] == {
        "outcome": "win",
        "winner": opponent,
        "termination": "last_stone",
    }
    state = NimState(3, color)
    assert tuple(NimDynamics().legal_actions(state).get_all()) == (1, 2, 3)
    assert state_ref(state) == (3, 1 if turn == "white" else -1)
    assert NimState(3, Color.WHITE).tag != NimState(3, Color.BLACK).tag
    for prediction in (-1.0, 1.0):
        value = NimEvaluator(lambda _, score=prediction: score).evaluate(state)
        assert value.score == prediction
        assert value.certainty is Certainty.ESTIMATE
        assert value.over_event is None


@pytest.mark.parametrize("turn", ["white", "black"])
def test_partial_winning_proof_and_incomplete_loss(turn: str) -> None:
    """One winning child proves a parent; one losing child does not prove a loss."""
    winning = NimBackend(3, turn).fresh(lambda _: 0.0)
    winning._search.stopping_criterion = TreeBranchLimit(1)
    winning.grow()
    root = winning.observe(limit=4)[0]
    slots = root.metadata["search_observation_v1"]
    assert slots["edges"][0][0] == "3"
    assert not slots["complete"]
    assert root.is_exact and not root.is_terminal
    assert slots["tree_certainty"] == "forced"
    assert slots["proofs"]["effective"]["winner"] == turn
    assert root.effective_value_scalar == (1.0 if turn == "white" else -1.0)
    rng = Random(31)
    before_rng = rng.getstate()
    assert winning.recommendation(rng) == "3"
    assert rng.getstate() == before_rng

    losing = NimBackend(4, turn).fresh(lambda _: 0.0)
    losing._search.stopping_criterion = TreeBranchLimit(1)
    losing.grow()
    losing._search.stopping_criterion = TreeBranchLimit(2)
    losing.grow()
    rows = losing.observe(limit=4)
    parent, child = rows[:2]
    assert child.is_exact and not child.is_terminal
    assert not parent.is_exact and not parent.is_terminal
    assert not parent.metadata["search_observation_v1"]["complete"]
    assert parent.metadata["search_observation_v1"]["proofs"]["effective"] is None


@pytest.mark.parametrize("turn", ["white", "black"])
def test_shared_parent_increases_decreases_and_future_evaluator(turn: str) -> None:
    """A shared leaf reaches every parent and the root for either minimax role."""
    sign = 1 if turn == "white" else -1
    search = NimBackend(10, turn).fresh(lambda _: 0.0)
    search.grow(2)
    rows = search.observe(limit=32)
    shared = next(
        row for row in rows if row.depth == 2 and row.state_ref_payload == (6, sign)
    )
    by_id = {row.node_id: row for row in rows}
    assert {by_id[parent].state_ref_payload for parent in shared.parent_ids} == {
        (7, -sign),
        (8, -sign),
        (9, -sign),
    }
    before = search.observe(limit=32)
    generation = search.generation
    search.switch(lambda _: 0.25)
    assert search.generation == generation + 1
    assert search.observe(limit=32) == before
    for raw, backed in ((-7.0, -7.0), (7.0, 0.0), (-4.0, -4.0)):
        score, expected = sign * raw, sign * backed
        result = search.apply((
            NodeValueUpdate(shared.node_id, score, is_exact=False, is_terminal=False),
        ))
        assert result["applied"] == 1
        assert result["ancestors"] is not None and result["ancestors"] >= 4
        current = {row.node_id: row for row in search.observe(limit=32)}
        assert current[rows[0].node_id].effective_value_scalar == expected
        assert {
            current[parent].effective_value_scalar for parent in shared.parent_ids
        } == {expected}
        assert not current[shared.node_id].is_exact
    search.grow()
    new = tuple(row for row in search.observe(limit=64) if row.node_id not in by_id)
    assert new
    for row in new:
        if not row.is_terminal:
            assert row.direct_value_scalar == pytest.approx(
                0.25 * (1 / 0.99999999) ** row.depth, rel=0, abs=1e-12
            )


def test_exhaustive_search_matches_independent_oracle() -> None:
    """Compare both starters and all small roots without feeding oracle into search."""
    oracle = exhaustive_oracle(12)
    assert oracle_value(0, "white") == -1
    assert optimal_actions(4, "white") == (1, 2, 3)
    for (stones, turn), (value, actions) in oracle.items():
        expected_winner = (
            turn if stones % 4 else ("black" if turn == "white" else "white")
        )
        assert value == (1 if expected_winner == "white" else -1)
        search = NimBackend(stones, turn).fresh(lambda _: 0.0)
        search.grow(stones)
        root = search.observe(limit=512)[0]
        assert root.is_exact
        assert root.effective_value_scalar == value
        assert (
            root.metadata["search_observation_v1"]["proofs"]["effective"]["winner"]
            == expected_winner
        )
        if stones:
            assert int(search.recommendation(Random(9))) in actions


def test_codec_cold_continuation_and_proof_protection(tmp_path: Path) -> None:
    """Restore physical identities, structured proofs and the next search step."""
    factory = NimBackend(8)
    search = factory.fresh(lambda _: 0.0)
    search.grow(3)
    before = search.observe(limit=128)
    assert any(row.is_exact for row in before)
    assert not before[0].is_exact
    search.save(tmp_path / "search")
    restored = factory.restore(tmp_path / "search", lambda _: 0.0)
    assert restored.observe(limit=128) == before
    assert restored.fingerprint() == search.fingerprint()
    exact = next(row for row in before if row.is_exact)
    fingerprint = restored.fingerprint()
    with pytest.raises(ValueError, match="exact-node"):
        restored.apply((
            NodeValueUpdate(exact.node_id, 0.0, is_exact=False, is_terminal=False),
        ))
    assert restored.fingerprint() == fingerprint
    search.grow()
    restored.grow()
    assert restored.observe(limit=128) == search.observe(limit=128)
    assert restored.fingerprint() == search.fingerprint()
    duplicates = [
        row for row in restored.observe(limit=128) if row.state_ref_payload == (4, 1)
    ]
    assert {row.depth for row in duplicates} == {2, 4}
    assert len({row.node_id for row in duplicates}) == 2
    with pytest.raises(ValueError, match="root"):
        NimBackend(7).restore(tmp_path / "search", lambda _: 0.0)

    codec = NimCodec()
    with pytest.raises(ValueError, match="edge"):
        codec.load_child_from_delta(
            parent_state=NimState(4, Color.WHITE),
            delta_ref=codec.dump_anchor_ref(NimState(1, Color.WHITE)),
            branch_from_parent=3,
        )
    with pytest.raises(ValueError, match="codec"):
        codec.load_anchor_ref({"codec": "other", "stones": 4, "turn": "white"})
    with pytest.raises(ValueError, match="action"):
        codec.load_child_from_delta(
            parent_state=NimState(4, Color.WHITE),
            delta_ref=codec.dump_anchor_ref(NimState(3, Color.BLACK)),
            branch_from_parent=True,
        )


def test_training_rejects_contradictory_proof_and_ignores_estimated_win() -> None:
    """Number +1 alone cannot enter the proved-target dataset; winner mismatch refuses."""
    from chipiron.environments.nim.bootstrap.learning import exact_rows

    search = NimBackend(3).fresh(lambda _: 1.0)
    estimate = search.observe(limit=4)[0]
    search.grow()
    rows = search.observe(limit=16)
    assert estimate.effective_value_scalar == 1.0 and not estimate.is_exact
    assert exact_rows((estimate, *rows)) == exact_rows(rows)
    proved = rows[0]
    metadata = deepcopy(proved.metadata)
    metadata["search_observation_v1"]["proofs"]["effective"]["winner"] = "black"
    with pytest.raises(ValueError, match="scalar disagree"):
        exact_rows((replace(proved, metadata=metadata),))
