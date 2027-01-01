"""Principal-variation family target smoothing utilities."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping

PvFamilyTargetPolicy = Literal[
    "none",
    "pv_mean_prediction",
    "pv_min_prediction",
    "pv_blend_mean_prediction",
    "pv_blend_min_prediction",
    "pv_exact_then_mean_prediction",
    "pv_exact_then_min_prediction",
    "pv_exact_then_blend_mean_prediction",
    "pv_exact_then_blend_min_prediction",
]


@dataclass(frozen=True, slots=True)
class PvFamilyTargets:
    """Effective targets and metadata for PV-family target smoothing."""

    effective_targets: dict[str, float]
    representative_by_node: dict[str, str]
    family_size_by_node: dict[str, int]
    family_has_exact_by_node: dict[str, bool]
    family_exact_target_by_node: dict[str, float | None]
    family_target_rule_by_node: dict[str, str]
    family_num_exact_by_node: dict[str, int]
    num_families: int
    mean_family_size: float | None
    max_family_size: int | None


def principal_variation_families_from_selected_child(
    selected_child_by_node: dict[str, str | None],
) -> dict[str, tuple[str, ...]]:
    """Group nodes by the representative reached by following selected children."""
    known_node_ids = set(selected_child_by_node)
    known_node_ids.update(
        child_id for child_id in selected_child_by_node.values() if child_id is not None
    )
    representative_by_node: dict[str, str] = {}
    families: dict[str, list[str]] = {}
    for node_id in sorted(known_node_ids):
        representative = _principal_variation_representative(
            node_id,
            selected_child_by_node,
            representative_by_node,
        )
        families.setdefault(representative, []).append(node_id)
    return {
        representative: tuple(node_ids) for representative, node_ids in families.items()
    }


def family_adjusted_targets(
    *,
    raw_targets: dict[str, float],
    prediction_values: dict[str, float],
    exact_or_terminal_node_ids: set[str],
    selected_child_by_node: dict[str, str | None],
    family_target_policy: PvFamilyTargetPolicy,
    family_prediction_blend: float = 0.25,
) -> PvFamilyTargets:
    """Return effective targets after optional PV-family prediction smoothing."""
    if not 0.0 <= family_prediction_blend <= 1.0:
        raise ValueError("family_prediction_blend must be between 0 and 1.")  # noqa: TRY003
    families = principal_variation_families_from_selected_child(
        selected_child_by_node,
    )
    representative_by_node: dict[str, str] = {}
    family_size_by_node: dict[str, int] = {}
    family_has_exact_by_node: dict[str, bool] = {}
    family_exact_target_by_node: dict[str, float | None] = {}
    family_target_rule_by_node: dict[str, str] = {}
    family_num_exact_by_node: dict[str, int] = {}
    effective_targets: dict[str, float] = {}

    for representative, node_ids in families.items():
        family_size = len(node_ids)
        family_predictions = [
            prediction_values[node_id]
            for node_id in node_ids
            if node_id in prediction_values
        ]
        family_mean = _mean(family_predictions)
        if family_mean is None:
            family_mean = 0.0
        family_min = min(family_predictions, default=0.0)
        exact_node_ids = [
            node_id for node_id in node_ids if node_id in exact_or_terminal_node_ids
        ]
        exact_targets = [raw_targets[node_id] for node_id in exact_node_ids]
        exact_family_target = max(exact_targets, default=None)
        has_exact_family = bool(exact_node_ids)
        exact_family_rule = (
            "pv_exact_family_multi_max"
            if len(set(exact_targets)) > 1
            else "pv_exact_family"
        )
        for node_id in node_ids:
            representative_by_node[node_id] = representative
            family_size_by_node[node_id] = family_size
            family_has_exact_by_node[node_id] = has_exact_family
            family_exact_target_by_node[node_id] = exact_family_target
            family_num_exact_by_node[node_id] = len(exact_node_ids)

            effective_targets[node_id], family_target_rule_by_node[node_id] = (
                family_node_target(
                    raw_targets=raw_targets,
                    node_id=node_id,
                    is_exact=node_id in exact_or_terminal_node_ids,
                    family_mean=family_mean,
                    family_min=family_min,
                    exact_family_target=exact_family_target,
                    exact_family_rule=exact_family_rule,
                    family_target_policy=family_target_policy,
                    family_prediction_blend=family_prediction_blend,
                )
            )

    for node_id, raw_target in raw_targets.items():
        if node_id in effective_targets:
            continue
        effective_targets[node_id] = raw_target
        representative_by_node[node_id] = node_id
        family_size_by_node[node_id] = 1
        family_has_exact_by_node[node_id] = node_id in exact_or_terminal_node_ids
        family_exact_target_by_node[node_id] = (
            raw_target if node_id in exact_or_terminal_node_ids else None
        )
        family_target_rule_by_node[node_id] = (
            "hard_exact_anchor"
            if node_id in exact_or_terminal_node_ids
            else "raw_backup"
        )
        family_num_exact_by_node[node_id] = int(node_id in exact_or_terminal_node_ids)
    family_sizes = [len(node_ids) for node_ids in families.values()]
    return PvFamilyTargets(
        effective_targets=effective_targets,
        representative_by_node=representative_by_node,
        family_size_by_node=family_size_by_node,
        family_has_exact_by_node=family_has_exact_by_node,
        family_exact_target_by_node=family_exact_target_by_node,
        family_target_rule_by_node=family_target_rule_by_node,
        family_num_exact_by_node=family_num_exact_by_node,
        num_families=len(families),
        mean_family_size=_mean([float(size) for size in family_sizes]),
        max_family_size=max(family_sizes, default=None),
    )


def family_node_target(
    *,
    raw_targets: Mapping[str, float],
    node_id: str,
    is_exact: bool,
    family_mean: float,
    family_min: float,
    exact_family_target: float | None,
    exact_family_rule: str,
    family_target_policy: PvFamilyTargetPolicy,
    family_prediction_blend: float,
) -> tuple[float, str]:
    """Apply the scientific policy to one node, independent of map storage."""
    if (
        _uses_exact_family_rule(family_target_policy)
        and exact_family_target is not None
    ):
        effective_target = exact_family_target
        rule = exact_family_rule
    elif is_exact:
        effective_target = raw_targets[node_id]
        rule = "hard_exact_anchor"
    elif family_target_policy == "none":
        effective_target = raw_targets[node_id]
        rule = "raw_backup"
    elif family_target_policy == "pv_mean_prediction":
        effective_target = family_mean
        rule = "pv_mean_prediction"
    elif family_target_policy == "pv_min_prediction":
        effective_target = family_min
        rule = "pv_min_prediction"
    elif family_target_policy == "pv_blend_mean_prediction":
        effective_target = (1.0 - family_prediction_blend) * raw_targets[
            node_id
        ] + family_prediction_blend * family_mean
        rule = "pv_blend_mean_prediction"
    elif family_target_policy == "pv_blend_min_prediction":
        effective_target = (1.0 - family_prediction_blend) * raw_targets[
            node_id
        ] + family_prediction_blend * family_min
        rule = "pv_blend_min_prediction"
    elif family_target_policy == "pv_exact_then_mean_prediction":
        effective_target = family_mean
        rule = "pv_mean_prediction"
    elif family_target_policy == "pv_exact_then_min_prediction":
        effective_target = family_min
        rule = "pv_min_prediction"
    elif family_target_policy == "pv_exact_then_blend_mean_prediction":
        effective_target = (1.0 - family_prediction_blend) * raw_targets[
            node_id
        ] + family_prediction_blend * family_mean
        rule = "pv_blend_mean_prediction"
    elif family_target_policy == "pv_exact_then_blend_min_prediction":
        effective_target = (1.0 - family_prediction_blend) * raw_targets[
            node_id
        ] + family_prediction_blend * family_min
        rule = "pv_blend_min_prediction"
    else:
        raise ValueError(  # noqa: TRY003
            f"Unknown family target policy: {family_target_policy!r}."
        )
    return effective_target, rule


def _principal_variation_representative(
    node_id: str,
    selected_child_by_node: dict[str, str | None],
    representative_by_node: dict[str, str],
) -> str:
    """Resolve one path, reusing only suffixes completed in this grouping call."""
    seen: set[str] = set()
    path: list[str] = []
    current_id = node_id
    while current_id not in representative_by_node:
        if current_id in seen:
            raise ValueError(  # noqa: TRY003
                "Principal-variation family traversal found a cycle."
            )
        seen.add(current_id)
        path.append(current_id)
        next_id = selected_child_by_node.get(current_id)
        if next_id is None:
            representative = current_id
            break
        current_id = next_id
    else:
        representative = representative_by_node[current_id]
    for path_node_id in path:
        representative_by_node[path_node_id] = representative
    return representative


def _uses_exact_family_rule(
    family_target_policy: PvFamilyTargetPolicy,
) -> bool:
    return family_target_policy.startswith("pv_exact_then_")


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


__all__ = [
    "PvFamilyTargetPolicy",
    "PvFamilyTargets",
    "family_adjusted_targets",
    "principal_variation_families_from_selected_child",
]
