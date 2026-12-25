"""Native evidence, replay, canonical partitioning and rollback contracts."""

import hashlib
import json
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from anemone.rollouts.report import (
    RolloutAllocationReport,
    RolloutEdgeReport,
    RolloutExpansionReport,
    RolloutPathReport,
)
from atomheart.games.morpion.state import initial_state

from chipiron.environments.morpion.action_geometry import morpion_action_new_point
from chipiron.environments.morpion.bootstrap.action_comparisons import (
    ActionComparisonCollector,
    ActionComparisonError,
    EvidenceNode,
    iter_action_pairs,
    read_action_comparison_chunk,
    sample_action_pairs,
)
from chipiron.environments.morpion.symmetry import transform_morpion_state
from chipiron.environments.morpion.types import MorpionDynamics, MorpionState

if TYPE_CHECKING:
    from chipiron.environments.morpion.bootstrap.action_comparisons import (
        ActionComparisonChunk,
    )

SOURCE = {
    "chipiron_commit": "a" * 40,
    "chipiron_tree": "b" * 40,
    "anemone_commit": "089da034d818a0866c2f2fc7926154c7046b8083",
    "anemone_wheel_sha256": "2193925eaee4108c4d745fcef77929463f4f9fb2e0e75a101aec666810530060",
}
POLICY = {
    "allocation": "uniform_v1",
    "continuation": "random_legal_prefer_openable_v1",
    "continuation_snapshot": "e" * 64,
}
EXECUTION = {"source_checkpoint": "c" * 64, "config": "d" * 64, "epoch": "test_epoch"}


def _collector() -> ActionComparisonCollector:
    return ActionComparisonCollector(
        run_id="scientific_run", source_identity=SOURCE, policy_identity=POLICY
    )


def _root() -> MorpionState:
    return MorpionDynamics().wrap_atomheart_state(initial_state())


def _report(
    *,
    state: MorpionState | None = None,
    limit: int = 256,
    count: int = 2,
    orient_children: bool = False,
) -> tuple[RolloutExpansionReport, dict[str, EvidenceNode]]:
    """Build native report types from real legal transitions without evaluator values."""
    dynamics = MorpionDynamics()
    state = _root() if state is None else state
    actions = tuple(dynamics.legal_actions(state).get_all())
    nodes: dict[str, EvidenceNode] = {"root": EvidenceNode(state, 0, {})}
    initial_ids = {}
    for index, action in enumerate(actions):
        child = dynamics.step(state, action).next_state
        if orient_children:
            child = transform_morpion_state(child, 3)
        child_id = f"initial_{index}"
        nodes[child_id] = EvidenceNode(child, 1, {})
        initial_ids[action] = child_id
    nodes["root"] = EvidenceNode(state, 0, initial_ids)
    selected = actions[:count]
    paths = []
    for index, action in enumerate(selected):
        current_id = initial_ids[action]
        edges = []
        for extra in range(limit):
            current = nodes[current_id]
            legal = tuple(dynamics.legal_actions(current.state).get_all())
            if not legal:
                break
            next_action = legal[0]
            successor = dynamics.step(current.state, next_action).next_state
            # Existing-node traversal and new materialization use the same legal
            # witness. Alternating flags exercises both native report counters.
            if orient_children and extra % 3 == 0:
                successor = transform_morpion_state(successor, 5)
            successor_id = f"path_{index}_{extra}"
            nodes[current_id] = EvidenceNode(
                current.state, current.depth, {next_action: successor_id}
            )
            nodes[successor_id] = EvidenceNode(successor, current.depth + 1, {})
            materialized = extra % 2 == 0
            edges.append(
                RolloutEdgeReport(
                    current_id, next_action, successor_id, materialized, materialized
                )
            )
            current_id = successor_id
        endpoint = nodes[current_id]
        terminal = dynamics.is_terminal_state(endpoint.state)
        materialized_count = sum(edge.materialized for edge in edges)
        paths.append(
            RolloutPathReport(
                start_node_id=initial_ids[action],
                start_depth=1,
                end_node_id=current_id,
                end_depth=endpoint.depth,
                initial_edge_count=1,
                extra_edge_count=materialized_count,
                traversal_count=len(edges) - materialized_count,
                total_edge_count=materialized_count + 1,
                stop_reason="terminal" if terminal else "max_extra_steps",
                end_is_terminal=terminal,
                end_is_exact=terminal,
                end_legal_action_count=dynamics.legal_action_count(endpoint.state),
                parent_node_id="root",
                initial_action=action,
                allocation_index=0,
                continuation_executed=bool(edges),
                continuation_edges=tuple(edges),
            )
        )
    return RolloutExpansionReport(
        path_count=len(paths),
        initial_edge_count=len(actions),
        path_reports=tuple(paths),
        allocation_reports=(
            RolloutAllocationReport("root", actions, selected, len(actions), False),
        ),
    ), nodes


def _capture(
    collector: ActionComparisonCollector,
    report: RolloutExpansionReport,
    nodes: dict[str, EvidenceNode],
    *,
    generation: int = 2,
    step: int = 10,
) -> ActionComparisonChunk:
    collector.capture(
        report,
        generation=generation,
        step=step,
        resolve_node=nodes.__getitem__,
        execution_identity=EXECUTION,
    )
    chunk = collector.pending_chunk()
    restored = read_action_comparison_chunk(
        chunk.to_bytes(), expected_sha256=chunk.sha256
    )
    assert restored == chunk
    return restored


@pytest.fixture(scope="module")
def completed() -> tuple[RolloutExpansionReport, dict[str, EvidenceNode]]:
    """Two bounded legal native trajectories, completed in ordinary 5T dynamics."""
    report, nodes = _report(orient_children=True)
    assert all(path.end_is_terminal for path in report.path_reports)
    return report, nodes


def test_completed_returns_and_retention_reconstruction(
    completed: tuple[RolloutExpansionReport, dict[str, EvidenceNode]],
) -> None:
    """Self-contained chunks survive removal of all live tree references."""
    report, nodes = completed
    collector = _collector()
    chunk = _capture(collector, report, nodes)
    (pair,) = iter_action_pairs((chunk,))
    assert pair.return_a == nodes[report.path_reports[0].end_node_id].state.moves
    assert pair.return_b == nodes[report.path_reports[1].end_node_id].state.moves
    assert pair.parent.state() == _root()
    assert set(pair.canonical_actions) <= set(
        MorpionDynamics().all_legal_actions(pair.parent.state(canonical=True))
    )
    assert all(o.endpoint_legal_action_count == 0 for o in pair.observation.outcomes)
    # The retained bytes, not a tree snapshot or current evaluator, suffice.
    raw = chunk.to_bytes()
    collector.acknowledge_pending()
    restored = read_action_comparison_chunk(
        raw, expected_sha256=hashlib.sha256(raw).hexdigest()
    )
    assert tuple(iter_action_pairs((restored,))) == (pair,)


def test_terminal_initial_child_has_zero_continuation(
    completed: tuple[RolloutExpansionReport, dict[str, EvidenceNode]],
) -> None:
    """Already terminal initial children are real completed outcomes."""
    report, nodes = completed
    last = report.path_reports[0].continuation_edges[-1]
    parent = nodes[last.parent_node_id].state
    short, short_nodes = _report(state=parent, count=1, limit=0)
    # Select the actual last move if this predecessor has other initial branches.
    target = next(
        action
        for action in short.allocation_reports[0].candidate_actions
        if MorpionDynamics().is_terminal_state(
            MorpionDynamics().step(parent, action).next_state
        )
    )
    child_id = short_nodes["root"].children[target]
    child = short_nodes[child_id]
    path = replace(
        short.path_reports[0],
        initial_action=target,
        start_node_id=child_id,
        end_node_id=child_id,
        end_is_terminal=True,
        end_is_exact=True,
        end_legal_action_count=0,
        stop_reason="terminal",
    )
    short = replace(
        short,
        path_reports=(path,),
        allocation_reports=(
            replace(short.allocation_reports[0], selected_actions=(target,)),
        ),
    )
    chunk = _capture(_collector(), short, short_nodes)
    (observation,) = chunk.observations
    (outcome,) = observation.outcomes
    assert outcome.completed and not outcome.continuation_executed
    assert outcome.terminal_return == child.state.moves == parent.moves + 1
    assert observation.status == "insufficient_actions"
    assert not tuple(iter_action_pairs((chunk,)))


def test_interruptions_and_initial_budget_retained() -> None:
    """Allocated but truncated paths remain raw evidence, never training pairs."""
    report, nodes = _report(limit=0)
    chunk = _capture(_collector(), report, nodes)
    (observation,) = chunk.observations
    assert observation.status == "incomplete"
    assert all(o.terminal_return is None for o in observation.outcomes)
    assert not tuple(iter_action_pairs((chunk,)))
    interrupted = replace(
        report,
        allocation_reports=(
            replace(
                report.allocation_reports[0],
                requested_initial_count=len(
                    report.allocation_reports[0].candidate_actions
                )
                + 1,
                initial_budget_exhausted=True,
            ),
        ),
    )
    chunk = _capture(_collector(), interrupted, nodes)
    assert chunk.observations[0].status == "initial_budget_exhausted"


def test_full_action_identity_preserves_same_dot() -> None:
    """Two candidate MOVE tokens sharing a dot do not collapse into one action."""
    dynamics = MorpionDynamics()
    state = _root()
    for _ in range(32):
        legal = dynamics.all_legal_actions(state)
        dots = [morpion_action_new_point(action) for action in legal]
        if len(set(dots)) < len(dots):
            break
        state = dynamics.step(
            state, dynamics.legal_actions(state).get_all()[0]
        ).next_state
    report, nodes = _report(state=state, limit=0)
    chunk = _capture(_collector(), report, nodes)
    (parent,) = chunk.parents
    by_dot: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
    for action in parent.legal_actions:
        by_dot.setdefault(morpion_action_new_point(action), []).append(action)
    assert any(len(actions) > 1 for actions in by_dot.values())
    assert len(parent.legal_actions) == len(set(parent.legal_actions))


def test_transposed_frames_are_legally_replayed(
    completed: tuple[RolloutExpansionReport, dict[str, EvidenceNode]],
) -> None:
    """Stored child orientations support real paths through differently framed nodes."""
    report, nodes = completed
    chunk = _capture(_collector(), report, nodes)
    (observation,) = chunk.observations
    assert any(child.child_symmetry for child in observation.initial_children)
    assert any(
        edge.child_symmetry
        for outcome in observation.outcomes
        for edge in outcome.continuation_edges
    )
    assert any(
        not edge.materialized
        for outcome in observation.outcomes
        for edge in outcome.continuation_edges
    )
    assert observation.status == "complete"


@pytest.mark.parametrize(
    "corruption",
    ["endpoint_return", "native_terminal", "action", "edge", "initial_child"],
)
def test_native_and_serialized_contradictions_fail_closed(
    completed: tuple[RolloutExpansionReport, dict[str, EvidenceNode]], corruption: str
) -> None:
    """Value forgery, illegal moves and invented native graph edges are refused."""
    report, nodes = completed
    collector = _collector()
    if corruption == "endpoint_return":
        chunk = _capture(collector, report, nodes)
        payload = json.loads(chunk.to_bytes())
        payload["observations"][0]["outcomes"][0]["endpoint_moves"] += 1
        data = (
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
        with pytest.raises(ActionComparisonError, match="fails replay"):
            read_action_comparison_chunk(
                data, expected_sha256=hashlib.sha256(data).hexdigest()
            )
        return
    if corruption == "native_terminal":
        report, nodes = _report(limit=0)
        bad = replace(report.path_reports[0], end_is_terminal=True)
    elif corruption == "action":
        bad = replace(report.path_reports[0], initial_action=(0, 1000, 1000, 0))
    elif corruption == "edge":
        path = report.path_reports[0]
        bad = replace(
            path,
            continuation_edges=(
                replace(path.continuation_edges[0], child_node_id="invented"),
                *path.continuation_edges[1:],
            ),
        )
    else:
        bad = replace(report.path_reports[0], start_node_id="invented")
    report = replace(report, path_reports=(bad, *report.path_reports[1:]))
    with pytest.raises(ActionComparisonError):
        _capture(collector, report, nodes)
    assert not collector.pending_chunk().observations


def test_snapshot_rollback_and_safe_prefix_replay() -> None:
    """Rejected steps disappear; accepted replay retains one stable event each."""
    report, nodes = _report(limit=0)
    collector = _collector()
    _capture(collector, report, nodes, step=1)
    checkpoint = collector.snapshot()
    _capture(collector, report, nodes, step=2)
    collector.restore(checkpoint)
    assert len(collector.pending_chunk().observations) == 1
    first = collector.pending_chunk().observations[0].observation_id
    _capture(collector, report, nodes, step=1)
    _capture(collector, report, nodes, step=2)
    assert len(collector.pending_chunk().observations) == 2
    assert collector.pending_chunk().observations[0].observation_id == first
    assert collector.diagnostics()["linoo_selections"] == 2
    fork = collector.fork()
    fork.acknowledge_pending()
    assert len(collector.pending_chunk().observations) == 2


def test_repeated_policy_observations_and_duplicate_publication(
    completed: tuple[RolloutExpansionReport, dict[str, EvidenceNode]],
) -> None:
    """New events/policy snapshots coexist; publishing an event twice is invalid."""
    report, nodes = completed
    collector = _collector()
    _capture(collector, report, nodes, generation=2, step=10)
    collector.capture(
        report,
        generation=3,
        step=11,
        resolve_node=nodes.__getitem__,
        execution_identity=EXECUTION,
        policy_identity={**POLICY, "continuation_snapshot": "future_actor_7"},
    )
    chunk = collector.pending_chunk()
    assert len(tuple(iter_action_pairs((chunk,)))) == 2
    assert len({o.observation_id for o in chunk.observations}) == 2
    with pytest.raises(ActionComparisonError, match="repeated across"):
        tuple(iter_action_pairs((chunk, chunk)))


def test_tied_raw_returns_remain_available(
    completed: tuple[RolloutExpansionReport, dict[str, EvidenceNode]],
) -> None:
    """Pair construction preserves ties; it supplies no loss or training weights."""
    report, nodes = completed
    chunk = _capture(_collector(), report, nodes)
    (observation,) = chunk.observations
    # This unit fixture isolates pair consumption. Replay authentication of
    # altered return values is separately required and tested above.
    first, second = observation.outcomes
    tied = replace(
        observation,
        outcomes=(first, replace(second, endpoint_moves=first.endpoint_moves)),
    )
    (pair,) = iter_action_pairs((replace(chunk, observations=(tied,)),))
    assert pair.return_a == pair.return_b


def test_deterministic_sampling_groups_symmetry_equivalent_parents() -> None:
    """Canonical parent IDs, not event/action IDs, exclusively determine the split."""
    dynamics = MorpionDynamics()
    asymmetric = _root()
    for _ in range(4):
        asymmetric = dynamics.step(
            asymmetric, dynamics.legal_actions(asymmetric).get_all()[0]
        ).next_state
    chunks = []
    for symmetry in range(8):
        report, nodes = _report(
            state=transform_morpion_state(asymmetric, symmetry), limit=0
        )
        chunks.append(_capture(_collector(), report, nodes, generation=symmetry))
    assert len({chunk.parents[0].canonical_parent_id for chunk in chunks}) == 1
    # Partition/sampling must also be deterministic on completed observations.
    report, nodes = _report()
    collector = _collector()
    _capture(collector, report, nodes, generation=1)
    chunk = _capture(collector, report, nodes, generation=2)
    options = dict(validation_fraction=0.25, split_seed=21, sample_seed=19)
    train = sample_action_pairs((chunk,), partition="train", **options)
    validation = sample_action_pairs((chunk,), partition="validation", **options)
    assert bool(train) != bool(validation)
    assert train == sample_action_pairs((chunk,), partition="train", **options)
    assert {p.parent.canonical_parent_id for p in train}.isdisjoint(
        p.parent.canonical_parent_id for p in validation
    )
    assert (
        len(
            sample_action_pairs(
                (chunk,),
                partition="train" if train else "validation",
                limit=1,
                **options,
            )
        )
        == 1
    )


def test_digest_binding_is_required(
    completed: tuple[RolloutExpansionReport, dict[str, EvidenceNode]],
) -> None:
    """A self-consistent uncommitted file cannot supply its own authoritative digest."""
    report, nodes = completed
    chunk = _capture(_collector(), report, nodes)
    with pytest.raises(ActionComparisonError, match="digest mismatch"):
        read_action_comparison_chunk(chunk.to_bytes(), expected_sha256="0" * 64)


def test_distinct_initial_actions_survive_a_shared_descendant() -> None:
    """Two independent branches merging after their second move remain separate."""
    dynamics = MorpionDynamics()
    state = _root()
    actions = tuple(dynamics.legal_actions(state).get_all())
    pair = next(
        (a, b)
        for a in actions
        for b in actions
        if a != b
        and b in dynamics.legal_actions(dynamics.step(state, a).next_state).get_all()
        and a in dynamics.legal_actions(dynamics.step(state, b).next_state).get_all()
        and dynamics.step(dynamics.step(state, a).next_state, b).next_state
        == dynamics.step(dynamics.step(state, b).next_state, a).next_state
    )
    a, b = pair
    first_a = dynamics.step(state, a).next_state
    first_b = dynamics.step(state, b).next_state
    joined = dynamics.step(first_a, b).next_state
    nodes = {
        "root": EvidenceNode(state, 0, {a: "a", b: "b"}),
        "a": EvidenceNode(first_a, 1, {b: "joined"}),
        "b": EvidenceNode(first_b, 1, {a: "joined"}),
        "joined": EvidenceNode(joined, 2, {}),
    }
    paths = tuple(
        RolloutPathReport(
            start_node_id=initial_id,
            start_depth=1,
            end_node_id="joined",
            end_depth=2,
            initial_edge_count=1,
            extra_edge_count=1,
            traversal_count=0,
            total_edge_count=2,
            stop_reason="max_extra_steps",
            end_is_terminal=False,
            end_is_exact=False,
            end_legal_action_count=dynamics.legal_action_count(joined),
            parent_node_id="root",
            initial_action=first,
            allocation_index=0,
            continuation_executed=True,
            continuation_edges=(
                RolloutEdgeReport(
                    initial_id, second, "joined", True, initial_id == "a"
                ),
            ),
        )
        for first, second, initial_id in ((a, b, "a"), (b, a, "b"))
    )
    report = RolloutExpansionReport(
        path_count=2,
        initial_edge_count=2,
        path_reports=paths,
        allocation_reports=(RolloutAllocationReport("root", pair, pair, 2, False),),
    )
    (observation,) = _capture(_collector(), report, nodes).observations
    assert (
        observation.outcomes[0].initial_action != observation.outcomes[1].initial_action
    )
    assert {outcome.endpoint_node_id for outcome in observation.outcomes} == {"joined"}
