"""Compose native Dataset extraction with canonical split-first sampling.

The E20 compact D4 identity is reused, without its combined TERMINAL/FORCED
quota. One scalar inventory and the selected rows are retained. The sharded
producer has authenticated references already; no game state is reconstructed
here and no second durable cache is introduced.
"""

# ruff: noqa: TRY003
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.observation import observed
from chipiron.environments.morpion.learning.state_identity import (
    canonical_key,
    is_validation_identity,
)
from chipiron.environments.morpion.learning.target_confidence import (
    finalize_confidence_metadata,
)
from chipiron.utils.position_sampling import (
    SamplingPosition,
    hash_priority,
    select_positions,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from chipiron.environments.morpion.learning import MorpionSupervisedRow

from chipiron.environments.morpion.learning.value_supervision import (
    validate_sampling_policy,
)


@observed("dataset.sampling")
def sample_dataset(
    rows: Callable[[], Iterable[MorpionSupervisedRow]],
    metadata: dict[str, Any],
    *,
    policy: dict[str, Any],
    generation: int,
    budget: int,
    fraction: float,
    split_seed: int,
    creation_generation: Callable[[str], int] | None = None,
    selected_rows: Callable[[tuple[str, ...]], Iterable[MorpionSupervisedRow]]
    | None = None,
    canonical_identity: Callable[[MorpionSupervisedRow], str] | None = None,
) -> tuple[tuple[MorpionSupervisedRow, ...], dict[str, Any]]:
    """Inventory the complete eligible graph, split, then sample each population."""
    validate_sampling_policy(policy)
    if budget <= 0 or not 0 < fraction < 1:
        raise ValueError(
            "Representative sampling needs a positive budget and held-out fraction."
        )
    inventory: dict[str, SamplingPosition] = {}
    duplicates = 0
    certainty_rank = {"TERMINAL": 0, "FORCED": 1, "ESTIMATE": 2}
    for row in rows():
        key = (
            canonical_key(row.state_ref_payload)
            if canonical_identity is None
            else canonical_identity(row)
        )
        certainty = row.metadata["target_confidence"]["training_target_certainty"]
        category = (
            "TERMINAL"
            if row.is_terminal and certainty == "TERMINAL"
            else "FORCED"
            if row.is_exact
            else "ESTIMATE"
        )
        item = SamplingPosition(
            key,
            row.node_id,
            row.depth,
            category,
            is_validation_identity(key, fraction=fraction, seed=split_seed),
            creation_generation(row.node_id) if creation_generation else None,
        )
        old = inventory.get(key)
        if old is not None:
            duplicates += 1
        # Prefer authoritative exact evidence, then a stable source ID. This is
        # independent of export order, including for symmetry/transposition copies.
        if old is None or (certainty_rank[category], item.source_id) < (
            certainty_rank[old.category],
            old.source_id,
        ):
            inventory[key] = item
    populations = {
        name: [p for p in inventory.values() if p.validation == held]
        for name, held in (("train", False), ("validation", True))
    }
    total = min(budget, len(inventory))
    validation_n = min(len(populations["validation"]), int(total * fraction + 0.5))
    train_n = min(len(populations["train"]), total - validation_n)
    counts = {"train": train_n, "validation": total - train_n}
    chosen = [
        p
        for name, pool in populations.items()
        for p in select_positions(
            pool,
            count=counts[name],
            seed=policy["seed"],
            generation=generation,
            uniform_depths=policy["nonterminal_sampling"] == "uniform_over_depths",
            terminal_fraction=policy["terminal_fraction"],
        )
    ]
    chosen.sort(
        key=lambda p: (
            hash_priority(policy["seed"], generation, p.identity),
            p.identity,
        )
    )
    selected_ids = {p.source_id for p in chosen}
    emitted = (
        rows()
        if selected_rows is None
        else selected_rows(tuple(p.source_id for p in chosen))
    )
    selected = {row.node_id: row for row in emitted if row.node_id in selected_ids}
    output = tuple(
        replace(
            selected[p.source_id],
            metadata={
                **selected[p.source_id].metadata,
                "dataset_sampling_policy": policy,
            },
        )
        for p in chosen
    )
    receipt: dict[str, Any] = {
        "generation": generation,
        "requested_total": budget,
        "realized_total": len(output),
        "distinct_eligible": len(inventory),
        "duplicate_canonical_rows": duplicates,
        "split_policy": "canonical_state_sha256_v1",
        "split_seed": split_seed,
        "validation_fraction": fraction,
        "populations": {},
        "positions": [
            {
                "canonical_sha256": p.identity,
                "node_id": p.source_id,
                "depth": p.depth,
                "category": p.category,
                "split": "validation" if p.validation else "train",
                "creation_generation": p.creation_generation,
                "age_generations": generation - p.creation_generation
                if p.creation_generation is not None
                else None,
            }
            for p in chosen
        ],
    }
    for name, pool in populations.items():
        taken = [p for p in chosen if p.validation == (name == "validation")]
        terminal_count = sum(p.category == "TERMINAL" for p in taken)
        receipt["populations"][name] = {
            "available": len(pool),
            "selected": len(taken),
            "coverage": len(taken) / len(pool) if pool else None,
            "requested_terminal_fraction": policy["terminal_fraction"],
            "requested_terminal_count": int(
                len(taken) * policy["terminal_fraction"] + 0.5
            )
            if policy["terminal_fraction"] is not None
            else None,
            "realized_terminal_fraction": terminal_count / len(taken)
            if taken
            else None,
            "available_categories": dict(Counter(p.category for p in pool)),
            "selected_categories": dict(Counter(p.category for p in taken)),
            "available_depths": dict(
                sorted(Counter(str(p.depth) for p in pool).items())
            ),
            "selected_depths": dict(
                sorted(Counter(str(p.depth) for p in taken).items())
            ),
        }
    result = dict(
        metadata,
        max_rows=budget,
        num_rows=len(output),
        target_source_counts=dict(Counter(r.metadata["target_source"] for r in output)),
        dataset_sampling_policy=policy,
        canonical_sampling=receipt,
    )
    # Family statistics from the uncapped stream are explicitly population-wide.
    result["family_statistics_scope"] = "complete_eligible_graph"
    return output, finalize_confidence_metadata(result)
