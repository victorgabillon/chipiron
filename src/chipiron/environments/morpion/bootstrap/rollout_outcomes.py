"""Compact value-only observations under the existing capsule commit authority."""

import copy
import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from .generation_publication_io import (
    ROLLOUT_OUTCOMES_CONTRACT,
    ROLLOUT_OUTCOMES_KEY,
    ROLLOUT_OUTCOMES_PATH,
    capsule_path,
    file_digest,
    object_digest,
    publication_records,
    read_committed_descriptor,
    require,
    validate_rollout_reference,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    from .prediction_origin_tracking import GrowthPredictionOrigins


KEY = ROLLOUT_OUTCOMES_KEY
CONTRACT = ROLLOUT_OUTCOMES_CONTRACT
PATH = ROLLOUT_OUTCOMES_PATH
validate_reference = validate_rollout_reference


def _integer(value: object, minimum: int = 0) -> bool:
    """Keep counters strict, including rejection of booleans."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


class RolloutOutcomes:
    """One private batch of scalars; no actor anchors, replay or trajectory copies."""

    def __init__(
        self,
        *,
        run_id: str,
        source_identity: Mapping[str, str],
        generation: int,
        policy: Mapping[str, Any],
        root_moves: int,
        active_model_sha256: str | None,
    ) -> None:
        """Bind immutable source/policy context before native decisions."""
        require(_integer(root_moves), "Invalid absolute root move count.")
        self.payload: dict[str, Any] = {
            "contract": CONTRACT,
            "run_id": run_id,
            "source_identity": dict(source_identity),
            "generation": generation,
            "policy": copy.deepcopy(dict(policy)),
            "root_moves": root_moves,
            "active_model_sha256": active_model_sha256,
            "accepted_patch_sha256": None,
            "selections": [],
        }

    def capture(
        self, runtime: Any, step_report: Any, origins: GrowthPredictionOrigins | None
    ) -> None:
        """Copy only native scalar reports before eviction, without new inference."""
        selection = step_report.selector_report
        report = runtime.tree_manager.latest_rollout_report
        require(
            selection is not None and report is not None,
            "Missing native outcome reports.",
        )
        assert selection is not None and report is not None
        parent = str(selection.selected_node_id)
        origin = None if origins is None else origins.current.get(parent)
        pending = None if origins is None else origins.writes.get(parent)
        event = {
            "run_id": self.payload["run_id"],
            "source": self.payload["source_identity"],
            "ordinal": selection.depth_selection_step,
            "parent": parent,
        }
        row: dict[str, Any] = {
            "event_id": object_digest(event),
            "ordinal": selection.depth_selection_step,
            "parity": selection.depth_selection_step_parity,
            "parent_id": parent,
            "parent_depth": selection.selected_depth,
            "rank": selection.selected_node_rank,
            "frontier_count": selection.ranked_candidate_count,
            "direct_value": selection.selected_node_direct_value,
            "effective_value": selection.selected_node_candidate_value,
            "value_source": selection.selected_node_candidate_source,
            "direct_prediction_origin": None if origin is None else asdict(origin),
            "pending_direct_write": pending,
            "prediction_freshness": None,
            "freshness_note": "Use authenticated direct origin/receipt; backed-up value may have other ancestors.",
            "requested_initial_count": sum(
                a.requested_initial_count for a in report.allocation_reports
            ),
            "executed_initial_count": report.initial_edge_count,
            "created_node_count": report.created_node_count,
            "extra_edge_count": report.extra_edge_count,
            "traversal_count": report.traversal_count,
            "paths": [],
        }
        for path_index, path in enumerate(report.path_reports):
            require(
                path.allocation_index is not None, "Missing allocated outcome identity."
            )
            allocation = report.allocation_reports[path.allocation_index]
            candidates = len(allocation.candidate_actions)
            terminal = path.end_is_terminal is True
            require(path.end_depth is not None, "Missing endpoint depth.")
            moves = self.payload["root_moves"] + path.end_depth if terminal else None
            row["paths"].append({
                "event_id": object_digest({
                    "selection": row["event_id"],
                    "index": path_index,
                    "action": path.initial_action,
                }),
                "candidate_count": candidates,
                "allocation_count": len(allocation.selected_actions),
                "inclusion_probability": len(allocation.selected_actions) / candidates,
                "initial_action": path.initial_action,
                "initial_child_id": path.start_node_id,
                "extra_decisions": path.extra_edge_count + path.traversal_count,
                "created_node_count": path.created_node_count,
                "extra_edge_count": path.extra_edge_count,
                "traversal_count": path.traversal_count,
                "endpoint_id": path.end_node_id,
                "endpoint_depth": path.end_depth,
                "is_terminal": terminal,
                "terminal_moves": moves,
                "terminal_total_points": None if moves is None else moves + 36,
                "stop_reason": path.stop_reason,
                "resource_stop_reason": path.resource_stop_reason,
                "k64": None
                if path.k64_observation is None
                else asdict(path.k64_observation),
            })
        self.payload["selections"].append(row)

    def capture_native(
        self, report: Mapping[str, Any], origins: GrowthPredictionOrigins | None
    ) -> None:
        """Accept detached Rust scalars through the existing outcome authority.

        This is a report projection, never a reconstructed Python search graph.
        Native selection values were captured before opening and backup.
        """
        selection = report["selection"]
        require(isinstance(selection, dict), "Missing native Linoo selection.")
        row = dict(selection)
        parent = row["parent_id"]
        origin = None if origins is None else origins.current.get(parent)
        row.update(
            event_id=object_digest({
                "run_id": self.payload["run_id"],
                "source": self.payload["source_identity"],
                "ordinal": row["ordinal"],
                "parent": parent,
            }),
            direct_prediction_origin=None if origin is None else asdict(origin),
            pending_direct_write=None
            if origins is None
            else origins.writes.get(parent),
            prediction_freshness=None,
            freshness_note="Use authenticated direct origin/receipt; backed-up value may have other ancestors.",
        )
        for key in (
            "requested_initial_count",
            "executed_initial_count",
            "created_node_count",
            "extra_edge_count",
            "traversal_count",
        ):
            row[key] = report[key]
        row["paths"] = []
        for index, observed in enumerate(report["paths"]):
            path = dict(observed)
            allocation = report["allocations"][path.pop("allocation_index")]
            count, selected = (
                len(allocation["candidate_actions"]),
                len(allocation["selected_actions"]),
            )
            moves = (
                self.payload["root_moves"] + path["endpoint_depth"]
                if path["is_terminal"]
                else None
            )
            path.update(
                event_id=object_digest({
                    "selection": row["event_id"],
                    "index": index,
                    "action": path["initial_action"],
                }),
                candidate_count=count,
                allocation_count=selected,
                inclusion_probability=selected / count,
                terminal_moves=moves,
                terminal_total_points=None if moves is None else moves + 36,
            )
            row["paths"].append(path)
        self.payload["selections"].append(row)

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-shaped values isolated from the live private attempt."""
        result: dict[str, Any] = json.loads(json.dumps(self.payload, allow_nan=False))
        return result


def validate_outcomes(payload: Mapping[str, Any]) -> None:
    """Reject duplicate/inconsistent scalar evidence before accepting its capsule."""
    require(
        payload.get("contract") == CONTRACT, "Unsupported rollout outcome contract."
    )
    require(_integer(payload.get("generation"), 1), "Invalid outcome generation.")
    require(_integer(payload.get("root_moves")), "Invalid root moves.")
    require(
        isinstance(payload.get("run_id"), str) and bool(payload["run_id"]),
        "Missing outcome run identity.",
    )
    policy = payload.get("policy")
    require(
        isinstance(policy, dict) and policy.get("evidence_mode") == "value_only",
        "Missing value-only policy.",
    )
    require(isinstance(payload.get("source_identity"), dict), "Missing outcome source.")
    rows = payload.get("selections")
    require(isinstance(rows, list), "Missing native selection outcomes.")
    assert isinstance(rows, list)
    previous = 0
    identities: set[str] = set()
    for row in rows:
        require(
            _integer(row["ordinal"], 1) and row["ordinal"] > previous,
            "Repeated or unordered native selection.",
        )
        previous = row["ordinal"]
        require(
            row["parity"] == ("odd" if previous % 2 else "even"),
            "Selection parity changed.",
        )
        event = {
            "run_id": payload["run_id"],
            "source": payload["source_identity"],
            "ordinal": previous,
            "parent": row["parent_id"],
        }
        require(
            row["event_id"] == object_digest(event),
            "Outcome selection identity changed.",
        )
        require(
            row["requested_initial_count"] == row["executed_initial_count"]
            and _integer(row["executed_initial_count"], 1),
            "Partial initial expansion in value-only evidence.",
        )
        count = row["executed_initial_count"]
        assert isinstance(policy, dict)
        require(
            len(row["paths"]) == min(count, policy["rollout"]["allocation"]["count"]),
            "Allocated outcomes dropped or duplicated.",
        )
        actions: set[str] = set()
        for index, path in enumerate(row["paths"]):
            require(
                isinstance(path["initial_action"], (tuple, list))
                and len(path["initial_action"]) == 4
                and all(
                    isinstance(v, int) and not isinstance(v, bool)
                    for v in path["initial_action"]
                ),
                "Full native representative action required.",
            )
            action = object_digest(path["initial_action"])
            require(action not in actions, "Repeated allocated action.")
            actions.add(action)
            expected = object_digest({
                "selection": row["event_id"],
                "index": index,
                "action": path["initial_action"],
            })
            require(
                path["event_id"] == expected and expected not in identities,
                "Duplicate or changed outcome identity.",
            )
            identities.add(expected)
            require(
                path["candidate_count"] == count
                and path["allocation_count"] == len(row["paths"])
                and path["inclusion_probability"] == len(row["paths"]) / count,
                "Allocation propensity changed.",
            )
            require(
                all(
                    _integer(path[key])
                    for key in (
                        "extra_decisions",
                        "extra_edge_count",
                        "traversal_count",
                        "created_node_count",
                        "endpoint_depth",
                    )
                ),
                "Invalid outcome counters.",
            )
            require(
                path["extra_decisions"]
                == path["extra_edge_count"] + path["traversal_count"],
                "Decision/edge/traversal mismatch.",
            )
            require(
                isinstance(path["is_terminal"], bool),
                "Unknown terminality cannot be a return.",
            )
            moves = (
                payload["root_moves"] + path["endpoint_depth"]
                if path["is_terminal"]
                else None
            )
            require(
                path["terminal_moves"] == moves
                and path["terminal_total_points"]
                == (None if moves is None else moves + 36),
                "Incomplete or relative score labelled as achieved terminal return.",
            )
            require(
                path["endpoint_depth"]
                == row["parent_depth"] + 1 + path["extra_decisions"],
                "Endpoint depth differs from actual decisions.",
            )
            require(
                path["created_node_count"] <= path["extra_edge_count"] + 1,
                "Creation count exceeds opened edges.",
            )
            marker = path["k64"]
            require(
                (marker is not None) == (path["extra_decisions"] >= 64),
                "Missing or premature K64 observation.",
            )
            if marker is not None:
                require(
                    marker["depth"] == row["parent_depth"] + 65,
                    "K64 depth differs from actual decisions.",
                )
                require(
                    _integer(marker["depth"])
                    and isinstance(marker["is_terminal"], bool),
                    "Invalid K64 state observation.",
                )
            require(
                (path["stop_reason"] == "resource_interrupted")
                == (path["resource_stop_reason"] is not None),
                "Resource outcome reason changed.",
            )
            require(
                not path["is_terminal"] or path["stop_reason"] == "terminal",
                "Terminal boundary lost precedence.",
            )


def stage_outcomes(
    staging: Path, payload: Mapping[str, Any], *, generation: int, parent: str | None
) -> dict[str, Any]:
    """Stage a compact metrics file; the existing capsule/run-state switch commits it."""
    validate_outcomes(payload)
    require(
        payload["generation"] == generation
        and payload["source_identity"].get("parent_descriptor_sha256") == parent,
        "Outcome source or generation changed.",
    )
    path = staging / PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists(), "Rollout outcomes already staged.")
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    return {
        "contract": CONTRACT,
        "path": PATH,
        "sha256": file_digest(path),
        "size": path.stat().st_size,
        "generation": generation,
        "parent_descriptor_sha256": parent,
        "run_id": payload["run_id"],
        "policy": payload["policy"],
        "selections": len(payload["selections"]),
    }


def iter_committed_rollout_outcomes(
    work_dir: Path, state: Any
) -> Iterator[dict[str, Any]]:
    """Inspect committed compact evidence; never restore scientific graphs."""
    previous = None
    identity = None
    seen: set[str] = set()
    for record in publication_records(state.metadata):
        descriptor = read_committed_descriptor(work_dir, record)
        validate_reference(descriptor, record)
        reference = descriptor.get(KEY)
        if reference is None:
            require(identity is None, "Committed publication dropped rollout outcomes.")
        else:
            current = (reference["run_id"], object_digest(reference["policy"]))
            require(
                identity in (None, current)
                and reference["parent_descriptor_sha256"] == previous,
                "Outcome lineage or policy changed.",
            )
            identity = current
            path = (
                capsule_path(
                    work_dir, record["id"], record.get("publication_version", 1)
                )
                / PATH
            )
            require(
                path.is_file()
                and not path.is_symlink()
                and path.stat().st_size == reference["size"]
                and file_digest(path) == reference["sha256"],
                "Committed outcome metrics missing or changed.",
            )
            payload = json.loads(path.read_bytes())
            validate_outcomes(payload)
            require(
                payload["generation"] == record["generation"]
                and payload["source_identity"].get("parent_descriptor_sha256")
                == previous
                and payload["run_id"] == reference["run_id"]
                and payload["policy"] == reference["policy"]
                and len(payload["selections"]) == reference["selections"],
                "Outcome context differs from its publication.",
            )
            for row in payload["selections"]:
                require(row["event_id"] not in seen, "Duplicate committed selection.")
                seen.add(row["event_id"])
            yield payload
        previous = record["descriptor_sha256"]
