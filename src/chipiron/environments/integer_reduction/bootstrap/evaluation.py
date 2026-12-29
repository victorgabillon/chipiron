"""Independent exact-oracle diagnostics; never imported by training or selection."""

from copy import deepcopy
from functools import cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chipiron.bootstrap.compact.learning import Evaluator
    from chipiron.bootstrap.search_backend import SearchBackend

    from .cycle import IntegerBootstrap


def optimal_steps(n: int) -> int:
    """Solve the independent Bellman recurrence from 1 upwards."""
    costs = [0] * (n + 1)
    for value in range(2, n + 1):
        choices = [costs[value - 1]]
        if value % 2 == 0:
            choices.append(costs[value // 2])
        costs[value] = 1 + min(choices)
    return costs[n]


def measure(search: SearchBackend, evaluator: Evaluator) -> dict[str, Any]:
    """Compare learned predictions and actual searched bounds with exact values."""
    from chipiron.environments.integer_reduction.types import (
        IntegerReductionDynamics,
        IntegerReductionState,
    )

    rows = search.observe(limit=512)
    by_id = {row.node_id: row for row in rows}

    @cache
    def achieved(node_id: str) -> float | None:
        row = by_id[node_id]
        if row.is_terminal:
            return row.effective_value_scalar
        values = [
            value for child in row.child_ids if (value := achieved(child)) is not None
        ]
        return max(values) if values else None

    measurements = []
    for row in rows:
        assert row.state_ref_payload is not None
        n, steps = row.state_ref_payload
        state = IntegerReductionState(n, steps)
        # Exact terminal handling is reported separately from learned nonterminals.
        prediction = evaluator.predict((state.value, state.steps))
        assert prediction is not None
        truth = -float(steps + optimal_steps(n))
        lower = row.effective_value_scalar if row.is_exact else achieved(row.node_id)
        upper = row.effective_value_scalar if row.is_exact else -float(steps)
        assert upper is not None
        measurements.append({
            "state": [n, steps],
            "prediction": prediction,
            "optimal_value": truth,
            "absolute_error": abs(prediction - truth),
            "exported_direct": row.direct_value_scalar,
            "effective": row.effective_value_scalar,
            "exact": row.is_exact,
            "terminal": row.is_terminal,
            "lower_bound": lower,
            "upper_bound": upper,
            "bound_violation": max(
                0.0, prediction - upper, 0.0 if lower is None else lower - prediction
            ),
        })
    root_ref = rows[0].state_ref_payload
    assert root_ref is not None
    root = IntegerReductionState(*root_ref)
    dynamics = IntegerReductionDynamics()
    action_values = {}
    for action in dynamics.legal_actions(root).get_all():
        child = dynamics.step(root, action).next_state
        action_values[dynamics.action_name(root, action)] = -(
            child.steps + optimal_steps(child.value)
        )
    best = max(action_values.values())
    return {
        "states": measurements,
        "action_values": action_values,
        "optimal_actions": sorted(
            name for name, value in action_values.items() if value == best
        ),
    }


def report(run: IntegerBootstrap) -> dict[str, Any]:
    """Return transparent small-fixture evidence without a general learning claim."""
    from .artifacts import read_json
    from .comparison import comparison_observations
    from .cycle import load_evaluator

    return {
        "comparison_observations": comparison_observations(run),
        "rounds": deepcopy(run.history),
        "candidates": {
            name: read_json(run.root, ref)
            for name, ref in run.parents.items()
            if ref is not None
        },
        "oracle": measure(
            run.search, load_evaluator(run.root, run.incumbent, run.settings)
        ),
        "nodes": len(run.search.observe(limit=512)),
        "accepted_rounds": run.frame.state.last_accepted_round,
        "accepted_updates": len(run.applied),
        "pending_updates": len(run.pending),
    }
