"""Selective policy binding and report access at the native runtime boundary."""

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from anemone.node_selector.composed.args import ComposedNodeSelectorArgs
from anemone.node_selector.linoo import LinooArgs
from anemone.node_selector.opening_instructions import OpeningType
from anemone.node_selector.priority_check.noop_args import NoPriorityCheckArgs

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
    object_digest,
    require,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

POLICY_CONTRACT = "morpion_selective_rollouts_v1"


def selective_policy(args: Any) -> dict[str, Any] | None:
    """Describe all checkpoint-sensitive settings; legacy has no new envelope."""
    expansion = args.search_args.opening_expansion
    rollout = expansion.rollout
    mode = args.rollout_evidence_mode
    require(mode in (None, "value_only"), "Unsupported rollout evidence mode.")
    if rollout.allocation is None:
        require(mode is None, "Value-only evidence requires selective allocation.")
        return None
    require(
        str(expansion.kind.value) == "rollout",
        "Selective allocation requires rollout expansion.",
    )
    require(
        rollout.max_extra_steps is not None or mode == "value_only",
        "Selective Morpion requires bounded rollouts.",
    )
    require(
        rollout.allocation.random_seed is not None,
        "Selective allocation requires an explicit RNG seed.",
    )
    require(
        rollout.allocation.random_seed != rollout.random_seed,
        "Allocation RNG seed must differ from the continuation seed.",
    )
    selector = args.search_args.node_selector
    require(
        isinstance(selector, ComposedNodeSelectorArgs)
        and isinstance(selector.base, LinooArgs)
        and isinstance(selector.priority, NoPriorityCheckArgs)
        and args.search_args.opening_type == OpeningType.ALL_CHILDREN,
        "Selective Morpion admits only no-priority Linoo with ALL_CHILDREN.",
    )
    if mode == "value_only":
        require(
            str(rollout.action_selector_kind.value) == "random_legal_prefer_openable"
            and not rollout.stop_on_existing_node
            and args.rollout_allocator is None
            and args.rollout_action_selector is None,
            "Value-only mode requires the native uniform/prefer-openable policies.",
        )
    return {
        "contract": POLICY_CONTRACT
        if mode is None
        else "morpion_value_only_rollouts_v1",
        **(
            {
                "evidence_mode": mode,
                "complete_initial_admission": True,
                "k64_observation": True,
            }
            if mode is not None
            else {}
        ),
        "search": asdict(selector),
        "opening_type": str(args.search_args.opening_type.value),
        "rollout": asdict(rollout),
        "allocation_policy": args.allocation_policy_identity,
        "continuation_policy": args.continuation_policy_identity
        or str(rollout.action_selector_kind.value) + "_v1",
    }


def policy_identity(policy: Mapping[str, Any]) -> dict[str, str]:
    """Bind independent allocation and continuation snapshots without values."""
    rollout = policy["rollout"]
    return {
        "configuration": object_digest(policy),
        "allocation": str(policy["allocation_policy"]),
        "continuation": str(policy["continuation_policy"]),
        "continuation_snapshot": object_digest({
            "policy": policy["continuation_policy"],
            **{key: value for key, value in rollout.items() if key != "allocation"},
        }),
    }


def checkpoint_policy_path(checkpoint: Path) -> Path:
    """Keep policy bytes in the same checkpoint retention domain."""
    return (
        checkpoint / "selective_policy.json"
        if checkpoint.is_dir()
        else checkpoint.with_name(checkpoint.name + ".selective.json")
    )


def save_checkpoint_policy(checkpoint: Path, policy: dict[str, Any] | None) -> None:
    """Bind the checkpoint manifest/file and policy without changing Anemone bytes."""
    if policy is None:
        return
    payload = checkpoint / "manifest.json" if checkpoint.is_dir() else checkpoint
    envelope = {"policy": policy, "checkpoint_sha256": file_digest(payload)}
    path = checkpoint_policy_path(checkpoint)
    require(not path.exists(), "Selective checkpoint policy already exists.")
    path.write_text(json.dumps(envelope, sort_keys=True, separators=(",", ":")) + "\n")


def validate_checkpoint_policy(checkpoint: Path, policy: dict[str, Any] | None) -> None:
    """Reject policy substitution, missing selective envelopes and silent adoption."""
    path = checkpoint_policy_path(checkpoint)
    if policy is None and not path.exists():
        return
    require(
        policy is not None and path.is_file(),
        "Selective checkpoint/configuration mismatch.",
    )
    envelope = json.loads(path.read_bytes())
    payload = checkpoint / "manifest.json" if checkpoint.is_dir() else checkpoint
    require(
        envelope == {"policy": policy, "checkpoint_sha256": file_digest(payload)},
        "Selective checkpoint policy or payload changed.",
    )


def report_nodes(runtime: Any, step_report: Any) -> dict[str, Any]:
    """Index just touched edges and linked paths, avoiding a full-tree scan."""
    report = runtime.tree_manager.latest_rollout_report
    nodes: dict[str, Any] = {}
    for expansion in runtime.latest_tree_expansions:
        for node in (expansion.parent_node, expansion.child_node):
            if node is not None:
                nodes[str(node.id)] = node
    parent_ids = {event.parent_node_id for event in report.allocation_reports}
    if parent_ids - nodes.keys():
        depth = step_report.selected_depth
        require(depth is not None, "Allocation parent lacks a selected depth.")
        for node in runtime.tree.descendants[depth].values():
            if str(node.id) in parent_ids:
                nodes[str(node.id)] = node
    for event in report.allocation_reports:
        parent = nodes[event.parent_node_id]
        for child in parent.branches_children.values():
            if child is not None:
                nodes[str(child.id)] = child
    for path in report.path_reports:
        for edge in path.continuation_edges:
            parent = nodes[edge.parent_node_id]
            child = parent.branches_children[edge.action]
            require(
                child is not None and str(child.id) == edge.child_node_id,
                "Reported continuation is not an actual tree edge.",
            )
            assert child is not None
            nodes[str(child.id)] = child
    return nodes
