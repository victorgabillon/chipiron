"""Bounded v1 winners preserve the independent original stable-sort consumer."""

import builtins
import sys
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import dataset_sampling
from chipiron.utils import position_sampling as sampling
from chipiron.utils.position_sampling import SamplingPosition
from tests.environments.test_python_population_sampling import (
    PopulationRunner,
    extract,
    population,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


def old_select_positions(
    positions: Sequence[SamplingPosition],
    *,
    count: int,
    seed: int,
    generation: int,
    uniform_depths: bool,
    terminal_fraction: float | None,
) -> list[SamplingPosition]:
    """Sample without replacement, optionally composing a distinct-terminal quota.

    Depths receive equal allocations until exhausted; unused capacity is
    redistributed. Seeded depth order decides remainder slots, never depth value.
    A missing terminal fraction means sample the entire population uniformly.
    """

    def priority(item: SamplingPosition) -> tuple[bytes, str]:
        return sampling.hash_priority(seed, generation, item.identity), item.identity

    def sample(
        pool: Sequence[SamplingPosition], n: int, depths: bool
    ) -> list[SamplingPosition]:
        ordered = sorted(pool, key=priority)
        if not depths:
            return ordered[:n]
        groups: dict[int, list[SamplingPosition]] = defaultdict(list)
        for item in ordered:
            groups[item.depth].append(item)
        # Round-robin ranks implement capped equal quotas without repeated scans.
        ranked = [
            (rank, sampling.hash_priority(seed, generation, f"depth:{depth}"), item)
            for depth, items in groups.items()
            for rank, item in enumerate(items)
        ]
        return [
            item
            for _, _, item in sorted(ranked, key=lambda x: (x[0], x[1], x[2].depth))[:n]
        ]

    count = min(count, len(positions))
    if terminal_fraction is None:
        return sorted(sample(positions, count, uniform_depths), key=priority)
    terminals = [p for p in positions if p.category == "TERMINAL"]
    nonterminals = [p for p in positions if p.category != "TERMINAL"]
    wanted = int(count * terminal_fraction + 0.5)
    terminal_n = min(len(terminals), max(wanted, count - len(nonterminals)))
    selected = sample(terminals, terminal_n, False)
    selected.extend(sample(nonterminals, count - terminal_n, uniform_depths))
    return sorted(selected, key=priority)


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("depths", [False, True])
@pytest.mark.parametrize("fraction", [None, -1.0, 0.0, 0.2, 1.0, 2.0])
def test_exact_old_order_and_slice_semantics(
    monkeypatch: pytest.MonkeyPatch, ties: bool, depths: bool, fraction: float | None
) -> None:
    """Duplicates retain rank/depth/stratum tie order, not global encounter order."""
    if ties:
        monkeypatch.setattr(sampling, "hash_priority", lambda *_: b"tie")
    positions = [
        SamplingPosition(
            str(i % 5),
            str(i),
            (i * 3) % 7,
            "TERMINAL" if i % 3 == 0 else "ESTIMATE",
            False,
        )
        for i in range(31)
    ]
    for pool in ([], positions[:1], positions, list(reversed(positions))):
        for count in (-40, -7, -1, 0, 1, 7, 23, 100):
            args = dict(
                count=count,
                seed=4,
                generation=3,
                uniform_depths=depths,
                terminal_fraction=fraction,
            )
            assert sampling.select_positions(pool, **args) == old_select_positions(
                pool, **args
            )


def test_cross_depth_and_terminal_ties_are_not_encounter_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A specific adversary rejects the tempting global-encounter tie breaker."""
    monkeypatch.setattr(sampling, "hash_priority", lambda *_: b"tie")
    positions = [
        SamplingPosition("same", str(i), depth, category, False)
        for i, (depth, category) in enumerate([
            (9, "ESTIMATE"),
            (1, "ESTIMATE"),
            (1, "ESTIMATE"),
            (9, "ESTIMATE"),
            (9, "TERMINAL"),
            (1, "TERMINAL"),
        ])
    ]
    args = dict(
        count=6, seed=0, generation=0, uniform_depths=True, terminal_fraction=0.3
    )
    actual = sampling.select_positions(positions, **args)
    assert actual == old_select_positions(positions, **args)
    assert [p.source_id for p in actual] == ["4", "5", "1", "0", "2", "3"]
    assert actual != positions


@pytest.mark.parametrize(
    "count,fraction", [(1.5, None), (2, float("nan")), (2, float("inf"))]
)
def test_helper_failure_parity(count: Any, fraction: float | None) -> None:
    """Invalid numeric quotas keep the original exception type and message."""
    positions = [
        SamplingPosition(str(i), str(i), i, "ESTIMATE", False) for i in range(4)
    ]
    failures = []
    for selector in (old_select_positions, sampling.select_positions):
        with pytest.raises((TypeError, ValueError, OverflowError)) as error:
            selector(
                positions,
                count=count,
                seed=0,
                generation=0,
                uniform_depths=True,
                terminal_fraction=fraction,
            )
        failures.append((type(error.value), str(error.value)))
    assert failures[0] == failures[1]


def guard_work(monkeypatch: pytest.MonkeyPatch, count: int) -> dict[str, int]:
    """Observe retained winner heaps and reject a full-population payload sort."""
    counts = dict(retained=0, hashes=0, payload_sort_peak=0)
    heaps: dict[int, int] = {}
    original_push = sampling.heapq.heappush_max
    original_priority = sampling.hash_priority

    def push(heap: list[Any], entry: Any) -> None:
        original_push(heap, entry)
        heaps[id(heap)] = len(heap)
        counts["retained"] = max(counts["retained"], sum(heaps.values()))
        assert counts["retained"] <= count, "retained winners exceeded quota"

    def priority(*args: Any) -> bytes:
        counts["hashes"] += 1
        return original_priority(*args)

    def bounded_sort(values: Iterable[Any], **kwargs: Any) -> list[Any]:
        items = list(values)
        if items and (
            isinstance(items[0], SamplingPosition)
            or (
                isinstance(items[0], tuple)
                and isinstance(items[0][-1], SamplingPosition)
            )
        ):
            counts["payload_sort_peak"] = max(counts["payload_sort_peak"], len(items))
            assert len(items) <= count, "full population payload sort"
        return builtins.sorted(items, **kwargs)

    monkeypatch.setattr(sampling.heapq, "heappush_max", push)
    monkeypatch.setattr(sampling, "hash_priority", priority)
    monkeypatch.setattr(sampling, "sorted", bounded_sort, raising=False)
    monkeypatch.setattr(sys.modules[__name__], "sorted", bounded_sort, raising=False)
    return counts


@pytest.mark.parametrize("size", [127, 1021])
@pytest.mark.parametrize("depths", [False, True])
def test_retained_winner_and_hash_bounds_reject_old_path(
    monkeypatch: pytest.MonkeyPatch, size: int, depths: bool
) -> None:
    """N grows while winner retention/sorts stay K and hashing stays linear."""
    positions = [
        SamplingPosition(
            str(i), str(i), i % 7, "TERMINAL" if i % 5 == 0 else "FORCED", False
        )
        for i in range(size)
    ]
    args = dict(
        count=17, seed=4, generation=3, uniform_depths=depths, terminal_fraction=0.2
    )
    expected = old_select_positions(positions, **args)
    counts = guard_work(monkeypatch, 17)
    assert sampling.select_positions(positions, **args) == expected
    assert counts["retained"] == 17
    assert counts["payload_sort_peak"] == 17
    assert counts["hashes"] <= size + 17 + 2 * 8
    with pytest.raises(AssertionError, match="full population payload sort"):
        old_select_positions(positions, **args)


def test_real_consumer_bytes_and_old_path_detection(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real capture, split, quotas and ordered JSONL preserve cold/repeated bytes."""
    runner = PopulationRunner(population())
    observed: list[dict[str, int]] = []

    def guarded(
        pool: Sequence[SamplingPosition], **kwargs: Any
    ) -> list[SamplingPosition]:
        with monkeypatch.context() as patch:
            observed.append(guard_work(patch, kwargs["count"]))
            return sampling.select_positions(pool, **kwargs)

    for generation in (1, 2):
        runner.tracker.generation = generation
        runner.tracker.revision = generation
        with monkeypatch.context() as patch:
            patch.setattr(dataset_sampling, "select_positions", old_select_positions)
            expected = extract(
                runner, tmp_path / f"old-{generation}.jsonl", deferred=True
            )
        observed.clear()

        with monkeypatch.context() as patch:
            patch.setattr(dataset_sampling, "select_positions", guarded)
            actual = extract(
                runner, tmp_path / f"new-{generation}.jsonl", deferred=True
            )
        assert actual == expected
        assert len(observed) == 2 and sum(c["retained"] for c in observed) == 12
        cold = PopulationRunner(population())
        cold.tracker.generation = generation
        cold.tracker.revision = generation
        assert (
            extract(cold, tmp_path / f"cold-{generation}.jsonl", deferred=True)
            == expected
        )

    def bypass(
        pool: Sequence[SamplingPosition], **kwargs: Any
    ) -> list[SamplingPosition]:
        with monkeypatch.context() as patch:
            guard_work(patch, kwargs["count"])
            return old_select_positions(pool, **kwargs)

    monkeypatch.setattr(dataset_sampling, "select_positions", bypass)
    with pytest.raises(AssertionError, match="full population payload sort"):
        extract(runner, tmp_path / "bypass.jsonl", deferred=True)


@pytest.mark.parametrize("damage", ["moves", "certainty"])
def test_excluded_corruption_refusal_precedes_selection(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    """An excluded invalid node still fails before either selector is called."""
    from dataclasses import replace

    nodes = population()
    if damage == "moves":
        nodes[-1] = replace(nodes[-1], state=replace(nodes[-1].state, moves=999))
    else:
        nodes[-1].tree_evaluation.direct_value = None
    failures = []
    for label, selector in (
        ("old", old_select_positions),
        ("new", sampling.select_positions),
    ):
        calls = []

        def unexpected(
            *args: Any,
            _calls: list[bool] = calls,
            _selector: Any = selector,
            **kwargs: Any,
        ) -> Any:
            _calls.append(True)
            return _selector(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(dataset_sampling, "select_positions", unexpected)
            with pytest.raises((TypeError, ValueError, AttributeError)) as error:
                extract(
                    PopulationRunner(nodes),
                    tmp_path / f"{label}.jsonl",
                    deferred=True,
                    min_depth=1000,
                )
            failures.append((type(error.value), str(error.value)))
            assert not calls, "selection reached before excluded-node refusal"
    assert failures[0] == failures[1]
