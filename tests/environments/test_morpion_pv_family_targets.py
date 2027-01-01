"""PV suffix reuse must preserve the complete ordered scientific output."""

import json
from dataclasses import asdict
from itertools import pairwise
from typing import TYPE_CHECKING, get_args

import pytest

import chipiron.environments.morpion.bootstrap.pv_family_targets as pv
from chipiron.environments.morpion.bootstrap import dataset_family_targets
from tests.environments.test_python_population_sampling import (
    PopulationRunner,
    extract,
    population,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from pytest import MonkeyPatch


class _CountingChildren(dict[str, str | None]):
    """Count traversed selected-child links without measuring wall time."""

    lookups = 0

    def get[T](self, key: str, default: T | None = None, /) -> str | T | None:
        """Record each lookup while retaining dict.get semantics."""
        self.lookups += 1
        return super().get(key, default)


def _legacy_families(
    selected_child_by_node: dict[str, str | None],
) -> dict[str, tuple[str, ...]]:
    """Retain the pre-memoization traversal only as a regression reference."""
    known_node_ids = set(selected_child_by_node)
    known_node_ids.update(
        child_id for child_id in selected_child_by_node.values() if child_id is not None
    )
    families: dict[str, list[str]] = {}
    for node_id in sorted(known_node_ids):
        seen: set[str] = set()
        current_id = node_id
        while True:
            if current_id in seen:
                raise ValueError(  # noqa: TRY003
                    "Principal-variation family traversal found a cycle."
                )
            seen.add(current_id)
            next_id = selected_child_by_node.get(current_id)
            if next_id is None:
                break
            current_id = next_id
        families.setdefault(current_id, []).append(node_id)
    return {
        representative: tuple(node_ids) for representative, node_ids in families.items()
    }


@pytest.mark.parametrize("explicit_terminal", [False, True])
def test_pv_deep_chain_resolves_each_link_once(*, explicit_terminal: bool) -> None:
    """Long chains are iterative, including a terminal absent from the source map."""
    size = 2048
    ids = tuple(f"node-{index:04}" for index in range(size))
    children: dict[str, str | None] = dict(pairwise(ids))
    if explicit_terminal:
        children[ids[-1]] = None
    original = children.copy()
    counted = _CountingChildren(children)
    legacy = _CountingChildren(children)

    actual = pv.principal_variation_families_from_selected_child(counted)
    expected = _legacy_families(legacy)

    assert tuple(actual.items()) == tuple(expected.items()) == ((ids[-1], ids),)
    assert counted.lookups == size
    assert legacy.lookups == size * (size + 1) // 2
    assert counted == children == original


def test_pv_transposed_suffix_reuses_links_and_keeps_family_order() -> None:
    """Different prefixes share a resolved tail without reordering family members."""
    suffix = tuple(f"s-{index:03}" for index in range(96))
    children: dict[str, str | None] = dict(pairwise(suffix))
    children[suffix[-1]] = "missing-terminal"
    children.update({f"a-{index:03}": suffix[index % 32] for index in range(80)})
    children.update({"z-alone": None, "b-alone": None})
    counted = _CountingChildren(children)
    legacy = _CountingChildren(children)
    known_count = len(children) + 1

    actual = pv.principal_variation_families_from_selected_child(counted)

    assert tuple(actual.items()) == tuple(_legacy_families(legacy).items())
    assert tuple(actual) == ("missing-terminal", "b-alone", "z-alone")
    assert counted.lookups == known_count
    assert legacy.lookups > 16 * known_count

    # Memoization is local to one grouping; a later source has its own suffixes.
    counted[suffix[-1]] = "different-terminal"
    counted.lookups = 0
    updated = pv.principal_variation_families_from_selected_child(counted)
    assert tuple(updated.items()) == tuple(_legacy_families(dict(counted)).items())
    assert counted.lookups == known_count


@pytest.mark.fast
def test_live_dataset_writer_preserves_pv_suffix_work_bound(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """The real input writer must use suffix reuse, not merely an unused helper."""
    mappings: list[_CountingChildren] = []
    targets = dataset_family_targets.family_adjusted_targets

    def counted_targets(**kwargs: Any) -> pv.PvFamilyTargets:
        children = _CountingChildren(kwargs["selected_child_by_node"])
        mappings.append(children)
        return targets(**{**kwargs, "selected_child_by_node": children})

    def require_linear_work(children: _CountingChildren) -> None:
        known = set(children) | {
            child for child in children.values() if child is not None
        }
        assert children.lookups <= len(known), "PV suffix work bound exceeded"

    monkeypatch.setattr(
        dataset_family_targets, "family_adjusted_targets", counted_targets
    )
    actual = extract(
        PopulationRunner(population()), tmp_path / "memoized.jsonl", deferred=True
    )
    assert len(mappings) == 1, "The input writer bypassed the shared family consumer"
    require_linear_work(mappings[0])

    # Reconnect the historical, scientifically equivalent traversal through the
    # same real writer. Complete output stays equal; the same work guard fails.
    with monkeypatch.context() as patch:
        patch.setattr(
            pv, "principal_variation_families_from_selected_child", _legacy_families
        )
        previous = extract(
            PopulationRunner(population()), tmp_path / "legacy.jsonl", deferred=True
        )
    assert previous == actual
    assert len(mappings) == 2
    with pytest.raises(AssertionError, match="PV suffix work bound exceeded"):
        require_linear_work(mappings[1])


@pytest.mark.parametrize(
    "children",
    [
        {"a": "a"},
        {"a": "b", "b": "a"},
        {"a": "b", "b": "c", "c": "d", "d": "c"},
        {"a": "missing-terminal", "b": "c", "c": "b", "z": "a"},
    ],
    ids=["self", "two-nodes", "prefix", "after-resolved-family"],
)
def test_pv_cycles_keep_the_legacy_refusal(children: dict[str, str | None]) -> None:
    """Only completed suffixes are cached; cycles retain the same ValueError."""
    counted = _CountingChildren(children)
    with pytest.raises(ValueError) as expected:
        _legacy_families(children)
    with pytest.raises(
        ValueError, match=r"^Principal-variation family traversal found a cycle\.$"
    ) as actual:
        pv.principal_variation_families_from_selected_child(counted)
    assert str(actual.value) == str(expected.value)
    assert counted.lookups <= len(children) + len(
        {child for child in children.values() if child is not None} - children.keys()
    )


@pytest.mark.parametrize("policy", get_args(pv.PvFamilyTargetPolicy))
@pytest.mark.parametrize("blend", [0.0, 0.25, 1.0])
def test_pv_targets_match_legacy_ordered_output(
    policy: pv.PvFamilyTargetPolicy, blend: float, monkeypatch: MonkeyPatch
) -> None:
    """Keep every field, float reduction and insertion order across all policies."""
    children = {
        "z-last": "x-leaf",
        "a-root": "c-junction",
        "d-left": "c-junction",
        "c-junction": "q-terminal",
        "b-single": None,
        "w-empty": "x-leaf",
        "g-0": "g-1",
        "g-1": "g-2",
        "g-2": "g-3",
        "g-3": None,
    }
    raw_targets = dict.fromkeys(reversed(tuple(children)), 11.0)
    raw_targets.update({
        "q-terminal": 7.0,
        "x-leaf": 2.0,
        "d-left": 3.0,
        "b-single": -0.0,
        "outside-z": 9.0,
        "outside-a": -0.0,
    })
    predictions = {
        "g-3": 0.1,
        "g-1": 1.0,
        "g-2": -1e16,
        "g-0": 1e16,
        "d-left": -0.0,
        "a-root": 0.3,
    }

    def targets() -> pv.PvFamilyTargets:
        return pv.family_adjusted_targets(
            raw_targets=raw_targets,
            prediction_values=predictions,
            exact_or_terminal_node_ids={"q-terminal", "d-left", "b-single"},
            selected_child_by_node=children,
            family_target_policy=policy,
            family_prediction_blend=blend,
        )

    actual = targets()
    with monkeypatch.context() as patch:
        patch.setattr(
            pv, "principal_variation_families_from_selected_child", _legacy_families
        )
        expected = targets()

    assert actual == expected
    assert json.dumps(asdict(actual), allow_nan=False) == json.dumps(
        asdict(expected), allow_nan=False
    )
