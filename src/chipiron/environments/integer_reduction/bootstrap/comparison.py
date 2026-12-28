"""Read-only comparison evidence; never a source of training or search values."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.bounded_contract import Ref, require
from chipiron.bootstrap.identity import object_digest

from .artifacts import read_bytes, read_json

if TYPE_CHECKING:
    from .cycle import IntegerBootstrap


def canonical_observations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace backend IDs by game identities, preserving every observed order."""
    states = {row["node_id"]: list(row["state_ref_payload"]) for row in rows}
    result = []
    for row in rows:
        detail = row["metadata"]["search_observation_v1"]
        result.append({
            "state": states[row["node_id"]],
            "depth": row["depth"],
            "parents": [states[key] for key in row["parent_ids"]],
            "children": [states[key] for key in row["child_ids"]],
            "edges": [[action, states[key]] for action, key in detail["edges"]],
            "complete": detail["complete"],
            "terminal": row["is_terminal"],
            "exact": row["is_exact"],
            "source": row["effective_value_source"],
            "certainty": [
                detail[f"{slot}_certainty"] for slot in ("direct", "tree", "effective")
            ],
            "direct_generation": detail["direct_generation"],
            "values": {
                slot: row[f"{slot}_value_scalar"]
                for slot in ("direct", "tree", "effective", "backed_up", "target")
            },
        })
    return result


def _row_without_id(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key != "node_id"}


def comparison_observations(run: IntegerBootstrap) -> dict[str, Any]:
    """Expose actual ordered inputs and candidate continuation independently of codecs."""
    observed = [asdict(row) for row in run.search.observe(limit=512)]
    states = {row["node_id"]: list(row["state_ref_payload"]) for row in observed}
    updates: dict[str, list[dict[str, Any]]] = {}
    for kind, references in (("pending", run.pending), ("applied", run.applied)):
        updates[kind] = []
        for ref in references:
            payload = read_json(run.root, ref)
            updates[kind].append({
                "epoch": payload["epoch"],
                "sequence": payload["sequence"],
                "rows": [
                    {**_row_without_id(row), "state": states[row["node_id"]]}
                    for row in payload["updates"]
                ],
            })
    datasets = []
    for entry in run.history:
        dataset = read_json(run.root, Ref.from_metadata(entry["dataset"]))
        source = read_json(run.root, Ref.from_metadata(dataset["source"]))
        rows = [
            _row_without_id(json.loads(line))
            for line in read_bytes(
                run.root, Ref.from_metadata(dataset["rows"])
            ).splitlines()
        ]
        validation = [
            _row_without_id(row)
            for row in read_json(run.root, Ref.from_metadata(dataset["validation"]))[
                "rows"
            ]
        ]
        held_out = {(row["value"], row["steps"]) for row in validation}
        datasets.append({
            "observations": canonical_observations(source["observations"]),
            "exported_rows": rows,
            "training": [
                row for row in rows if (row["value"], row["steps"]) not in held_out
            ],
            "validation": validation,
        })
    candidate_keys = (
        "candidate",
        "before",
        "weights",
        "adam",
        "steps",
        "rng_before",
        "rng_after",
        "training_count",
        "validation_count",
        "before_validation_loss",
        "validation_loss",
    )
    candidates = {}
    for name, parent_ref in run.parents.items():
        if parent_ref is not None:
            manifest = read_json(run.root, parent_ref)
            candidates[name] = {key: manifest[key] for key in candidate_keys}
    return {
        "graph": canonical_observations(observed),
        "datasets": datasets,
        "candidates": candidates,
        "comparisons": [entry["comparison"] for entry in run.history],
        "updates": updates,
        "generation": run.search.generation,
        "recommendation_rng": object_digest(run.recommendation_rng.getstate()),
        "recommendations": [
            [
                entry[key]
                for key in (
                    "recommendation_before",
                    "recommendation_after_activation",
                    "recommendation_after_reevaluation",
                )
            ]
            for entry in run.history
        ],
    }


def compare(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Separate semantic/order, numerical and exact application continuation claims."""
    require(
        left["profile"] == right["profile"] == "deterministic-best-v1",
        "Cross-backend comparison requires the explicit deterministic-best-v1 profile.",
    )
    semantic = exact_numeric = close_numeric = exact_learning = True
    maximum_error = 0.0
    for stage in ("first", "second", "next"):
        a = left[stage] if stage != "next" else left[stage]["report"]
        b = right[stage] if stage != "next" else right[stage]["report"]
        a, b = a["comparison_observations"], b["comparison_observations"]
        left_graphs = [a["graph"], *(d["observations"] for d in a["datasets"])]
        right_graphs = [b["graph"], *(d["observations"] for d in b["datasets"])]
        semantic &= len(left_graphs) == len(right_graphs)
        exact_numeric &= len(left_graphs) == len(right_graphs)
        close_numeric &= len(left_graphs) == len(right_graphs)
        for lhs, rhs in zip(left_graphs, right_graphs, strict=False):
            semantic &= [
                {key: value for key, value in row.items() if key != "values"}
                for row in lhs
            ] == [
                {key: value for key, value in row.items() if key != "values"}
                for row in rhs
            ]
            exact_numeric &= len(lhs) == len(rhs)
            close_numeric &= len(lhs) == len(rhs)
            for x, y in zip(lhs, rhs, strict=False):
                for key, value in x["values"].items():
                    other = y["values"][key]
                    exact_numeric &= value == other
                    if value is None or other is None:
                        close_numeric &= value == other
                    else:
                        maximum_error = max(maximum_error, abs(value - other))
                        close_numeric &= math.isclose(
                            value, other, rel_tol=1e-12, abs_tol=1e-12
                        )
        exact_learning &= a["candidates"] == b["candidates"]
        exact_learning &= a["comparisons"] == b["comparisons"]
        exact_learning &= a["updates"] == b["updates"]
        exact_learning &= [
            {key: value for key, value in d.items() if key != "observations"}
            for d in a["datasets"]
        ] == [
            {key: value for key, value in d.items() if key != "observations"}
            for d in b["datasets"]
        ]
        semantic &= a["generation"] == b["generation"]
        semantic &= a["recommendations"] == b["recommendations"]
        exact_learning &= a["recommendation_rng"] == b["recommendation_rng"]
    return {
        "left_backend": left["backend"],
        "right_backend": right["backend"],
        "semantic_and_order_equivalence": semantic,
        "numeric_exact": exact_numeric,
        "numeric_within_1e_12": close_numeric,
        "maximum_absolute_error": maximum_error,
        "exact_rows_weights_adam_rng": exact_learning,
        "left_exact_cold_continuation": left["complete_roots_equal"],
        "right_exact_cold_continuation": right["complete_roots_equal"],
        "next_recommendation_equal": left["next"]["recommendation"]
        == right["next"]["recommendation"],
        "checkpoint_encoding": "backend-specific; no cross-language migration claim",
    }


def main() -> None:
    """Compare two completed demonstration receipts without rerunning training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    result = compare(
        json.loads(args.left.read_text()), json.loads(args.right.read_text())
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if not all(value for value in result.values() if isinstance(value, bool)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
