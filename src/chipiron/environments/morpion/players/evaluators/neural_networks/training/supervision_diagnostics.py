"""Bounded observations for explicit A/D recipes, outside training objectives."""

import heapq
import math
import statistics
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from chipiron.environments.morpion.learning.tree_to_dataset import (
    _iter_morpion_jsonl_row_records,
)
from chipiron.learning.optimization import forward_tensors
from chipiron.learning.supervised.batches import (
    TensorSupervisedBatch,
    move_supervised_batch_to_device,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def diagnostic_rows(
    path: str | Path, max_rows: int | None, limit: int = 1024
) -> list[tuple[int, dict[str, Any]]]:
    """Select a deterministic bounded cohort by authenticated reference hash."""
    if Path(path).suffix != ".jsonl":
        return []
    return heapq.nsmallest(
        limit,
        (
            (index, cast("dict[str, Any]", row))
            for index, (row, _, _) in enumerate(
                _iter_morpion_jsonl_row_records(Path(path), max_rows=max_rows)
            )
        ),
        key=lambda item: item[1]["metadata"]["value_supervision_evidence"][
            "state_reference_sha256"
        ],
    )


def observe_supervision(
    model: torch.nn.Module,
    batch_builder: Callable[[tuple[int, ...]], TensorSupervisedBatch],
    rows: list[tuple[int, dict[str, Any]]],
    validation_indices: frozenset[int] | None,
    device: torch.device,
    policy: str,
    *,
    before: list[float] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    """Observe direct NN predictions and corrections without changing RNG or mode."""
    mode = model.training
    predictions: list[float] = []
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(rows), 64):
                batch = move_supervised_batch_to_device(
                    batch_builder(tuple(i for i, _ in rows[start : start + 64])), device
                )
                predictions.extend(
                    forward_tensors(model, batch.get_model_input_tensors())
                    .reshape(-1)
                    .cpu()
                    .tolist()
                )
    finally:
        model.train(mode)
    groups: dict[str, list[int]] = {"all": list(range(len(rows)))}
    for name in (
        "train",
        "validation",
        "exact",
        "estimated",
        "terminal",
        "forced",
        "train_estimated",
        "validation_estimated",
    ):
        groups[name] = []
    for local, (index, row) in enumerate(rows):
        groups[
            "validation"
            if validation_indices is not None and index in validation_indices
            else "train"
        ].append(local)
        groups["exact" if row["is_exact"] else "estimated"].append(local)
        if not row["is_exact"]:
            groups[
                "validation_estimated"
                if validation_indices is not None and index in validation_indices
                else "train_estimated"
            ].append(local)
        elif not row["is_terminal"]:
            groups["forced"].append(local)
        if row["is_terminal"]:
            groups["terminal"].append(local)
    result: dict[str, Any] = {
        "selection": "smallest_reference_sha256",
        "limit": 1024,
        "groups": {},
    }
    for name, indices in groups.items():
        values = [predictions[i] for i in indices]
        deficits = []
        derivatives = []
        depths: dict[int, list[float]] = {}
        for i in indices:
            row = rows[i][1]
            evidence = row["metadata"]["value_supervision_evidence"]
            prediction = predictions[i]
            bound, effective = evidence["certified_lower"], evidence["effective"]
            deficits.append(max(0.0, bound - prediction))
            derivatives.append(
                2 * (prediction - effective)
                if row["is_exact"] or policy == "A"
                else -2 * max(0.0, bound - prediction)
                + 0.5 * max(0.0, prediction - max(bound, effective))
            )
            depths.setdefault(row["depth"], []).append(prediction)
        n = len(values)
        result["groups"][name] = {
            "count": n,
            "prediction_mean": statistics.fmean(values) if n else None,
            "prediction_sd": statistics.pstdev(values) if n else None,
            "prediction_min": min(values, default=None),
            "prediction_max": max(values, default=None),
            "prediction_median": statistics.median(values) if n else None,
            "within_depth_rms": math.sqrt(
                sum(
                    sum((x - statistics.fmean(v)) ** 2 for x in v)
                    for v in depths.values()
                )
                / n
            )
            if n
            else None,
            "upward": sum(d < 0 for d in derivatives),
            "downward": sum(d > 0 for d in derivatives),
            "inactive": sum(d == 0 for d in derivatives),
            "bound_violations": sum(d > 0 for d in deficits),
            "bound_deficit_mean_all": statistics.fmean(deficits) if n else None,
            "bound_deficit_max": max(deficits, default=None),
            "mean_prediction_drift": statistics.fmean(
                predictions[i] - before[i] for i in indices
            )
            if before is not None and n
            else None,
        }
    return result, predictions
