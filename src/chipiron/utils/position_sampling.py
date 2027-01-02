"""Deterministic selection over compact distinct-position inventories."""

import hashlib
import heapq
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


@dataclass(frozen=True, slots=True)
class SamplingPosition:
    """Scalar scientific identity; no state, tensor or payload is retained."""

    identity: str
    source_id: str
    depth: int
    category: str
    validation: bool
    creation_generation: int | None = None


def hash_priority(seed: int, generation: int, identity: str) -> bytes:
    """Rotate by scientific generation, independently of attempts and scheduling."""
    return hashlib.sha256(
        f"representative_v1:{seed}:{generation}:{identity}".encode()
    ).digest()


def _depth_counts(
    sizes: Mapping[int, int], count: int, *, seed: int, generation: int
) -> dict[int, int]:
    """Allocate capped round-robin quotas using only depth capacities."""
    remaining = count
    active = len(sizes)
    level = 0
    for capacity in sorted(sizes.values()):
        cost = (capacity - level) * active
        if remaining < cost:
            level += remaining // active
            remaining %= active
            break
        remaining -= cost
        level = capacity
        active -= 1
    counts = {depth: min(size, level) for depth, size in sizes.items()}
    if not remaining:
        return counts
    extra = sorted(
        (depth for depth, size in sizes.items() if size > level),
        key=lambda depth: (hash_priority(seed, generation, f"depth:{depth}"), depth),
    )
    for depth in extra[:remaining]:
        counts[depth] += 1
    return counts


def select_positions(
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
    Two population passes retain only the winners and depth counts. Equal keys
    preserve the original stable depth-round-robin and terminal-first ordering.
    """

    def priority(item: SamplingPosition) -> tuple[bytes, str]:
        return hash_priority(seed, generation, item.identity), item.identity

    def group(item: SamplingPosition) -> tuple[bool, int]:
        terminal = terminal_fraction is not None and item.category == "TERMINAL"
        return terminal, item.depth if uniform_depths and not terminal else 0

    sizes = Counter(group(item) for item in positions)
    # Preserve the helper's historical Python-slice behavior, including negative
    # counts. The Dataset caller itself supplies nonnegative, validated quotas.
    count = min(count, len(positions))
    slice(None, count).indices(len(positions))
    if terminal_fraction is None:
        requests = {False: count}
    else:
        terminals = sizes.get((True, 0), 0)
        wanted = int(count * terminal_fraction + 0.5)
        terminal_n = min(terminals, max(wanted, count - (len(positions) - terminals)))
        requests = {True: terminal_n, False: count - terminal_n}
    quotas: dict[tuple[bool, int], int] = {}
    for terminal, requested in requests.items():
        depths = {
            depth: size for (kind, depth), size in sizes.items() if kind == terminal
        }
        size = sum(depths.values())
        n = max(0, size + requested) if requested < 0 else min(size, requested)
        quotas.update(
            ((terminal, depth), quota)
            for depth, quota in _depth_counts(
                depths, n, seed=seed, generation=generation
            ).items()
        )
    heaps: dict[tuple[bool, int], list[tuple[bytes, str, int, SamplingPosition]]] = {
        key: [] for key, quota in quotas.items() if quota
    }
    for encounter, item in enumerate(positions):
        key = group(item)
        heap = heaps.get(key)
        if heap is None:
            continue
        entry = (*priority(item), encounter, item)
        if len(heap) < quotas[key]:
            heapq.heappush_max(heap, entry)
        elif entry < heap[0]:
            heapq.heapreplace_max(heap, entry)

    selected: list[SamplingPosition] = []
    for terminal in requests:
        ranked: list[tuple[int, bytes, int, SamplingPosition]] = []
        for (kind, depth), heap in heaps.items():
            if kind != terminal:
                continue
            depth_key = hash_priority(seed, generation, f"depth:{depth}")
            ranked.extend(
                (rank, depth_key, depth, entry[3])
                for rank, entry in enumerate(sorted(heap))
            )
        # This intermediate order is observable when final priorities tie, even
        # across depths or between terminal/nonterminal copies of one identity.
        selected.extend(
            entry[3] for entry in sorted(ranked, key=lambda entry: entry[:3])
        )
    return sorted(selected, key=priority)
