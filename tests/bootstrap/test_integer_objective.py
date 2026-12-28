"""Objective witnesses required of both backends; Rust support remains R-owned."""

from random import Random
from typing import TYPE_CHECKING, cast

import pytest

from chipiron.environments.integer_reduction.bootstrap.evaluation import optimal_steps
from chipiron.environments.integer_reduction.bootstrap.search import (
    IntegerSearch,
    create_search,
)
from chipiron.environments.integer_reduction.players.evaluators.integer_reduction_state_evaluator import (
    IntegerReductionStateEvaluator,
)
from chipiron.environments.integer_reduction.types import (
    IntegerReductionDynamics,
    IntegerReductionState,
)

if TYPE_CHECKING:
    from pathlib import Path


def raw_prediction(payload: object) -> float:
    """Use the existing untrained baseline, never an oracle training label."""
    _, steps = cast("tuple[int, int]", payload)
    return -float(steps)


@pytest.mark.parametrize("offset", [0, 7])
def test_path_rewards_aliases_and_cold_objective(tmp_path: Path, offset: int) -> None:
    """Keep accumulated steps distinct from integer identity and search depth."""
    dynamics = IntegerReductionDynamics()

    def follow(actions: tuple[str, ...]) -> tuple[IntegerReductionState, ...]:
        path = [IntegerReductionState(4, offset)]
        for name in actions:
            state = path[-1]
            action = next(
                a
                for a in dynamics.legal_actions(state).get_all()
                if dynamics.action_name(state, a) == name
            )
            path.append(dynamics.step(state, action).next_state)
        return tuple(path)

    short = follow(("half", "half"))
    long = follow(("dec1", "dec1", "dec1"))
    evaluator = IntegerReductionStateEvaluator()
    assert [s.value for s in short] == [4, 2, 1]
    assert [s.value for s in long] == [4, 3, 2, 1]
    assert evaluator.evaluate(short[-1]).score == -(offset + 2)
    assert evaluator.evaluate(long[-1]).score == -(offset + 3)
    assert short[1].tag != long[2].tag
    assert follow(("half", "dec1"))[-1] == short[-1]

    search = IntegerSearch(create_search(root=4, steps=offset))
    for _ in range(6):
        if search.observe(limit=20)[0].is_exact:
            break
        search.grow()
    rows = search.observe(limit=20)
    root = rows[0]
    assert root.is_exact
    assert root.effective_value_scalar == -(offset + optimal_steps(4))
    by_state = {tuple(row.state_ref_payload): row for row in rows}
    assert by_state[(2, offset + 1)].node_id != by_state[(2, offset + 2)].node_id
    aliases = by_state[(2, offset + 1)].child_ids
    assert len(aliases) == 2 and len(set(aliases)) == 1
    assert all(
        row.effective_value_scalar == -row.state_ref_payload[1]
        for row in rows
        if row.is_terminal
    )
    before = search.fingerprint()
    with pytest.raises(ValueError, match="exceeds bound"):
        search.observe(limit=1)
    assert search.fingerprint() == before
    search.save(tmp_path / "native")
    restored = IntegerSearch.restore(tmp_path / "native", raw_prediction)
    assert restored.fingerprint() == before
    assert restored.observe(limit=20) == rows
    assert (
        search.recommendation(Random(9)) == restored.recommendation(Random(9)) == "half"
    )


def test_ordered_prediction_window_is_bounded_and_detached() -> None:
    """A model sees immutable inputs, and reading cannot mutate the native owner."""
    search = IntegerSearch.fresh(raw_prediction)
    search.grow(2)
    before = search.fingerprint()
    all_inputs = search.prediction_inputs(limit=512)
    assert search.prediction_inputs(limit=1) == all_inputs[:1]
    assert all(isinstance(row.state_ref, tuple) and row.depth > 0 for row in all_inputs)
    with pytest.raises(ValueError, match="prediction bound"):
        search.prediction_inputs(limit=0)
    assert search.fingerprint() == before
