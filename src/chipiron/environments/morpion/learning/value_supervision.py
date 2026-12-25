"""Declared Morpion supervision policies; raw search evidence stays intact."""

import hashlib
import json
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

SUPERVISION_KEY = "value_supervision"
SUPERVISION_CONTRACT = "morpion_reachable_absolute_v1"


def supervision_metadata(policy: str | None) -> dict[str, Any]:
    """Leave historical metadata untouched unless a new policy is explicit."""
    if policy is None:
        return {}
    if policy not in {"A", "D"}:
        raise ValueError("Value supervision must be A, D or omitted.")  # noqa: TRY003
    return {
        SUPERVISION_KEY: {
            "contract": SUPERVISION_CONTRACT,
            "policy": policy,
            "statistical_weight": 0.25,
            "objective_contract": "train_and_select_v2",
        }
    }


def validate_supervision_metadata(metadata: Mapping[str, Any]) -> str | None:
    """Refuse unknown contracts instead of silently consuming them as MSE."""
    value = metadata.get(SUPERVISION_KEY)
    if value is None:
        return None
    if not isinstance(value, dict) or value != supervision_metadata(
        value.get("policy")
    ).get(SUPERVISION_KEY):
        raise ValueError("Invalid declared value supervision.")  # noqa: TRY003
    return str(value["policy"])


def validate_supervision_evidence(
    evidence: Mapping[str, Any], *, node_id: str, target: float, exact: bool
) -> None:
    """Check the row binding and exact precedence without certifying estimates."""
    if (
        evidence.get("node_id") != node_id
        or evidence.get("effective") != target
        or evidence.get("exact") != (target if exact else None)
        or not isinstance(evidence.get("bound_source"), str)
        or not isinstance(evidence.get("state_reference_sha256"), str)
    ):
        raise ValueError("Value-supervision evidence is not bound to this row.")  # noqa: TRY003
    bound = evidence.get("certified_lower")
    invalid_numeric_bound = (
        isinstance(bound, bool)
        or not isinstance(bound, (float, int))
        or not math.isfinite(bound)
        or not math.isfinite(target)
    )
    if invalid_numeric_bound or (exact and bound != target):
        raise ValueError("Invalid certified lower bound or exact evidence.")  # noqa: TRY003


def state_reference_digest(payload: object) -> str:
    """Bind evidence to the exact canonical reference already authenticated upstream."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def objective_name(metadata: Mapping[str, Any]) -> str:
    """Name the objective bound to the current Dataset, independently of model age."""
    return "asymmetric_d" if validate_supervision_metadata(metadata) == "D" else "mse"


SAMPLING_CONTRACT = "canonical_representative_v1"


def validate_sampling_policy(policy: Mapping[str, Any] | None) -> None:
    """Keep the persisted optional policy small and unambiguous."""
    if policy is None:
        return
    if (
        not isinstance(policy, dict)
        or set(policy)
        != {
            "contract",
            "seed",
            "nonterminal_sampling",
            "terminal_sampling",
            "terminal_fraction",
        }
        or policy["contract"] != SAMPLING_CONTRACT
        # This persisted contract requires a native int, rejecting bool and
        # numeric subclasses as before; isinstance would change that boundary.
        or type(policy["seed"]) is not int  # pylint: disable=unidiomatic-typecheck
    ):
        raise ValueError("Invalid representative sampling policy.")  # noqa: TRY003
    fraction = policy["terminal_fraction"]
    if (
        policy["nonterminal_sampling"]
        not in {"uniform_over_distinct_positions", "uniform_over_depths"}
        or policy["terminal_sampling"] != "uniform_over_distinct_terminals"
        or (
            fraction is not None
            and (type(fraction) not in (int, float) or not 0 <= fraction <= 1)
        )
    ):
        raise ValueError("Invalid representative sampling composition.")  # noqa: TRY003
