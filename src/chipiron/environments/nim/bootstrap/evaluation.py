"""Independent mathematical diagnostics, outside training and acceptance."""

from copy import deepcopy
from dataclasses import asdict
from random import Random
from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.compact.artifacts import read_json

from .oracle import optimal_actions, oracle_value

if TYPE_CHECKING:
    from chipiron.bootstrap.compact.cycle import Bootstrap


def report(run: Bootstrap) -> dict[str, Any]:
    """Compare actual recommendations and proofs with the independent oracle."""
    rows = run.search.observe(limit=run.settings.observation_limit)
    root = rows[0].state_ref_payload
    assert root is not None
    stones, sign = root
    turn = "white" if sign == 1 else "black"
    rng = Random()
    rng.setstate(run.recommendation_rng.getstate())
    recommendation = run.search.recommendation(rng)
    optimal = [str(action) for action in optimal_actions(stones, turn)]
    return {
        "rounds": deepcopy(run.history),
        "candidates": {
            name: read_json(run.root, ref)
            for name, ref in run.parents.items()
            if ref is not None
        },
        "graph": [asdict(row) for row in rows],
        "oracle": {
            "value": oracle_value(stones, turn),
            "optimal_actions": optimal,
            "recommendation": recommendation,
            "optimal": recommendation in optimal,
            "proved_values_correct": all(
                row.effective_value_scalar
                == oracle_value(
                    row.state_ref_payload[0],
                    "white" if row.state_ref_payload[1] == 1 else "black",
                )
                for row in rows
                if row.is_exact and row.state_ref_payload is not None
            ),
        },
        "nodes": len(rows),
        "accepted_rounds": run.frame.state.last_accepted_round,
        "accepted_updates": len(run.applied),
        "pending_updates": len(run.pending),
    }
