"""Real search labels, with an independent oracle used only for evaluation."""

from dataclasses import replace

import pytest

from chipiron.environments.integer_reduction.bootstrap.search import (
    create_search,
    observations,
)
from chipiron.learning.targets import select_exported_target


def optimal_steps(n: int) -> int:
    """Solve all smaller integers independently of search and training."""
    costs = [0] * (n + 1)
    for value in range(2, n + 1):
        previous = [costs[value - 1]]
        if value % 2 == 0:
            previous.append(costs[value // 2])
        costs[value] = 1 + min(previous)
    return costs[n]


def test_real_partial_search_targets_and_missing_slots() -> None:
    """Terminal and proved labels agree with the oracle; estimates stay distinct."""
    search = create_search()
    for _ in range(4):
        search.step()
    rows = observations(search)
    assert any(row.is_terminal for row in rows)
    assert any(row.is_exact and not row.is_terminal for row in rows)
    assert any(not row.is_exact for row in rows)
    for row in rows:
        n, steps = row.state_ref_payload
        selected = select_exported_target(row, "effective")
        assert selected is not None
        assert selected[1] == "effective_value"
        if row.is_exact:
            assert selected[0] == -(steps + optimal_steps(n))
        if row.is_terminal:
            assert selected[0] == -steps
        else:
            assert row.direct_value_scalar == pytest.approx(
                -steps * (1 / 0.99999999) ** row.depth, abs=1e-14
            )
    leaf = next(row for row in rows if not row.is_exact and not row.child_ids)
    assert select_exported_target(leaf, "tree") is None
    assert select_exported_target(leaf, "direct") == (
        leaf.direct_value_scalar,
        "direct_value",
    )
    with pytest.raises(ValueError, match="Inconsistent"):
        select_exported_target(
            replace(leaf, effective_value_source="none"), "effective"
        )
    with pytest.raises(ValueError, match="provenance"):
        select_exported_target(
            replace(leaf, effective_value_source="unknown"), "effective"
        )
