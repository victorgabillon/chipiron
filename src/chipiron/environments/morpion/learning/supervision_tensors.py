"""Translate authenticated Morpion row evidence into generic interval tensors."""

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
)
from chipiron.environments.morpion.learning.tree_to_dataset import (
    MorpionSupervisedRow,
    _iter_morpion_jsonl_row_records,
    _supervised_row_from_dict,
    iter_morpion_supervised_rows_from_path,
    load_morpion_supervised_rows_metadata,
)
from chipiron.environments.morpion.learning.value_supervision import (
    SUPERVISION_KEY,
    state_reference_digest,
    validate_supervision_evidence,
    validate_supervision_metadata,
)
from chipiron.learning.supervised.value_supervision import ValueSupervision

if TYPE_CHECKING:
    import os


def row_value_supervision(row: MorpionSupervisedRow) -> ValueSupervision | None:
    """Specialize H=[B,infinity), S=[B,E], w=.25; exact H=[Y,Y]."""
    policy = validate_supervision_metadata(row.metadata)
    if policy is None:
        return None
    evidence = row.metadata[f"{SUPERVISION_KEY}_evidence"]
    validate_supervision_evidence(
        evidence, node_id=row.node_id, target=row.target_value, exact=row.is_exact
    )
    if evidence["state_reference_sha256"] != state_reference_digest(
        row.state_ref_payload
    ):
        raise ValueError("Value supervision belongs to another state reference.")  # noqa: TRY003
    if policy == "A":
        return None
    bound = evidence["certified_lower"]
    upper = row.target_value if row.is_exact else float("nan")
    return ValueSupervision(
        torch.tensor(
            [[bound, upper, float("nan"), row.target_value]], dtype=torch.float32
        )
    )


def load_cached_value_supervision(
    path: str | os.PathLike[str], *, targets: torch.Tensor, max_rows: int | None
) -> ValueSupervision | None:
    """Read compact scalars in the cached row order, without replaying states.

    Called only after the native cache loader validates its source binding.
    Accepted Dataset authentication and cache validation remain with the native
    caller. No input tensors or durable caches are rebuilt or rewritten here.
    """
    source = Path(path)
    policy = validate_supervision_metadata(
        load_morpion_supervised_rows_metadata(source)
    )
    if policy is None:
        return None
    digest = file_digest(source)
    rows = (
        (
            _supervised_row_from_dict(data, version=version, dataset_metadata=metadata)
            for data, version, metadata in _iter_morpion_jsonl_row_records(
                source, max_rows=max_rows
            )
        )
        if source.suffix == ".jsonl"
        else iter_morpion_supervised_rows_from_path(source, max_rows=max_rows)
    )
    bounds = (
        torch.empty((*targets.shape, 4), dtype=targets.dtype) if policy == "D" else None
    )
    count = 0
    for index, row in enumerate(rows):
        if index >= len(targets) or not torch.equal(
            targets[index], torch.tensor([row.target_value], dtype=targets.dtype)
        ):
            raise ValueError("Cached targets and supervision row order disagree.")  # noqa: TRY003
        item = row_value_supervision(row)
        if bounds is not None:
            if item is None:
                raise ValueError("Missing D supervision in cached row.")  # noqa: TRY003
            bounds[index] = item.bounds
        count += 1
    if count != len(targets) or file_digest(source) != digest:
        raise ValueError("Supervision source changed or cache row count differs.")  # noqa: TRY003
    return None if bounds is None else ValueSupervision(bounds)
