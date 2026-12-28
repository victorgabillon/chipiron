"""Compact live inputs retain the exact finite rolling transaction contract.

These are input/transaction fixtures. Real neural inference, EMA application and
checkpoint recovery remain distinct native integration witnesses.
"""

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from anemone.training_export import TrainingNodeSnapshot

from chipiron.environments.morpion.bootstrap import live_source, live_state
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionReevaluationCursor,
    MorpionReevaluationPatch,
    MorpionReevaluationPatchRow,
    reevaluation_cursor_to_dict,
)
from chipiron.environments.morpion.bootstrap.reevaluation_reader_source import (
    LIVE_INPUT,
    live_node_window,
    prepare_live_nodes,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    GROWTH_NUMERIC_POLICY,
    TRANSACTION_KEY,
    initial_transaction,
    proposal_patch,
    source_identity,
    validate_proposal,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def compact(tmp_path: Path) -> Any:
    """Owner-accepted logical input contains no snapshot/capsule or recovery root."""
    from types import SimpleNamespace

    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    paths.ensure_directories()
    model = {"generation": 0, "name": "fixture", "path": "model", "sha256": "a" * 64}
    producer = {"revision": "fixture", "config_sha256": "b" * 64, "evaluator": "a" * 64}
    nodes = tuple(
        TrainingNodeSnapshot(
            node_id=f"node-{i}",
            parent_ids=(),
            child_ids=(),
            depth=i,
            state_ref_payload={"fixture": i},
            direct_value_scalar=4.0 if i == 3 else None,
            backed_up_value_scalar=4.0 if i == 3 else None,
            tree_value_scalar=None,
            effective_value_scalar=None,
            effective_value_source="fixture",
            target_value_scalar=None,
            is_terminal=i == 3,
            is_exact=i == 3,
        )
        for i in range(4)
    )
    ref = prepare_live_nodes(paths, iter(nodes), node_count=len(nodes))
    state = replace(
        initialize_bootstrap_run_state(),
        metadata={
            "bootstrap_config_hash": "b" * 64,
            live_state.KEY: {"mode": "live", "incarnation": "fixture"},
            TRANSACTION_KEY: initial_transaction(growth_scoring=True, rolling=True),
        },
    )
    record = live_source.prepare_source(
        paths,
        state,
        incarnation="fixture",
        producer=producer,
        model=model,
        inputs={LIVE_INPUT: ref},
        cycle=1,
        incumbent_epoch=0,
    )
    state = replace(
        state,
        generation=1,
        cycle_index=0,
        metadata={
            **state.metadata,
            live_state.KEY: {**state.metadata[live_state.KEY], "sources": [record]},
        },
    )
    return SimpleNamespace(paths=paths, state=state, model=model, ref=ref, nodes=nodes)


def _proposal(f: Any, state: Any) -> Any:
    tx = state.metadata[TRANSACTION_KEY]
    start = (
        None
        if tx["accepted_cursor"] is None
        else tx["accepted_cursor"]["next_node_cursor"]
    )
    nodes, continuation, finished = live_node_window(f.paths, state, 1, start, 2)
    patch = MorpionReevaluationPatch(
        patch_id=f"patch-{nodes[0].node_id}",
        created_at_utc="2026-12-27T00:00:00Z",
        evaluator_generation=0,
        evaluator_name="fixture",
        model_bundle_path="model",
        rows=tuple(
            MorpionReevaluationPatchRow(
                node_id=node.node_id,
                direct_value=node.backed_up_value_scalar if node.is_terminal else 0.1,
                is_terminal=node.is_terminal,
                is_exact=node.is_terminal,
                metadata={
                    "source": "terminal_existing_value"
                    if node.is_terminal
                    else "active_model_reevaluation",
                    "tree_depth": node.depth,
                    "numeric_policy": GROWTH_NUMERIC_POLICY,
                },
            )
            for node in nodes
        ),
        tree_generation=1,
        start_cursor=nodes[0].node_id,
        end_cursor=nodes[-1].node_id,
        metadata={
            "completed_full_pass": finished,
            "max_nodes_per_patch": 2,
            "next_node_cursor": continuation,
        },
    )
    cursor = MorpionReevaluationCursor(
        evaluator_generation=0,
        evaluator_name="fixture",
        model_bundle_path="model",
        next_node_cursor=continuation,
        updated_at_utc=patch.created_at_utc,
        tree_generation=1,
        completed_full_pass_count=int(finished),
        last_patch_id=patch.patch_id,
        metadata={
            "source": "reevaluation_worker",
            "rolling_source": source_identity(state, 1),
        },
    )
    return proposal_patch(patch, tx, source_identity(state, 1), f.model, cursor), cursor


def test_live_finite_prefix_and_continuation_use_accepted_input(compact: Any) -> None:
    """Cover the authenticated finite inventory exactly once through two windows."""
    f = compact
    first, cursor = _proposal(f, f.state)
    validate_proposal(f.state, first, work_dir=f.paths.work_dir)
    state = replace(
        f.state,
        metadata={
            **f.state.metadata,
            TRANSACTION_KEY: {
                **f.state.metadata[TRANSACTION_KEY],
                "accepted_cursor": reevaluation_cursor_to_dict(cursor),
            },
        },
    )
    second, last = _proposal(f, state)
    validate_proposal(state, second, work_dir=f.paths.work_dir)
    assert tuple(row.node_id for row in first.rows + second.rows) == tuple(
        n.node_id for n in f.nodes
    )
    assert last.next_node_cursor is None and last.completed_full_pass_count == 1
    assert not f.paths.run_state_path.exists()


@pytest.mark.parametrize("damage", ["skip", "depth", "terminal", "continuation"])
def test_live_prefix_rejects_rewritten_semantics(compact: Any, damage: str) -> None:
    """Reject altered ordering, terminal values, depths and continuation cursors."""
    f = compact
    _first, cursor = _proposal(f, f.state)
    state = replace(
        f.state,
        metadata={
            **f.state.metadata,
            TRANSACTION_KEY: {
                **f.state.metadata[TRANSACTION_KEY],
                "accepted_cursor": reevaluation_cursor_to_dict(cursor),
            },
        },
    )
    patch, _ = _proposal(f, state)
    if damage == "skip":
        patch = replace(patch, rows=patch.rows[1:])
    elif damage == "depth":
        row = patch.rows[0]
        patch = replace(
            patch,
            rows=(
                replace(row, metadata={**row.metadata, "tree_depth": 999}),
                *patch.rows[1:],
            ),
        )
    elif damage == "terminal":
        patch = replace(
            patch, rows=(*patch.rows[:-1], replace(patch.rows[-1], direct_value=99.0))
        )
    else:
        patch = replace(
            patch, metadata={**patch.metadata, "next_node_cursor": "node-0"}
        )
    with pytest.raises(ValueError):
        validate_proposal(state, patch, work_dir=f.paths.work_dir)


def test_live_input_change_or_missing_cursor_refuses_without_fallback(
    compact: Any,
) -> None:
    """Reject missing cursors and changed source bytes without disk fallback."""
    f = compact
    with pytest.raises(ValueError, match="cursor is absent"):
        live_node_window(f.paths, f.state, 1, "missing", 2)
    path = f.paths.work_dir / f.ref.path
    path.write_text(path.read_text().replace('"depth":1', '"depth":9'))
    with pytest.raises(ValueError, match="input bytes changed"):
        live_node_window(f.paths, f.state, 1, None, 2)
