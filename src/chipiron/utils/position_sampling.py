"""Deterministic selection over compact distinct-position inventories."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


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
    """

    def priority(item: SamplingPosition) -> tuple[bytes, str]:
        return hash_priority(seed, generation, item.identity), item.identity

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
            (rank, hash_priority(seed, generation, f"depth:{depth}"), item)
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
