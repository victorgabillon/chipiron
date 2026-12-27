"""Actual native cut, immutable dependencies and post-cut spool rollback."""

import copy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import live_prediction_origins as origins
from chipiron.environments.morpion.bootstrap import live_recovery as recovery
from chipiron.environments.morpion.bootstrap import live_source
from chipiron.environments.morpion.bootstrap.continuous_contract import Source
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    committed_evaluator,
    publication_records,
    read_object,
)
from chipiron.environments.morpion.bootstrap.model_activation import _runner
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
)
from chipiron.environments.morpion.bootstrap.worker_result_io import put_proof
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_live_origins import apply_scope
from tests.environments.test_morpion_unique_node_budget import payload

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


@pytest.fixture
def native_cut(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Use a genuine authenticated native graph/model, then one logical EMA scope."""
    local_leaderboard(monkeypatch, tmp_path)
    _, paths, _ = setup_activation(
        tmp_path / "work", model_only_activation=True, blend_alpha=0.1
    )
    state = load_bootstrap_run_state(paths.run_state_path)
    runner, effective = _runner(paths, state)
    assert isinstance(runner, AnemoneMorpionSearchRunner)
    current, model_path = committed_evaluator(paths.work_dir, state)
    assert current is not None and model_path is not None
    runner.load_or_create(
        paths.work_dir / state.latest_runtime_checkpoint_path, model_path, effective
    )
    tracker = runner.prediction_origins()
    assert tracker is not None
    inherited = tracker.fork()
    inherited.evidence = copy.deepcopy(tracker.evidence)
    head = publication_records(state.metadata)[-1]
    producer = head["scientific_identity"]["producer"]["identity"]
    model = current
    state = replace(
        state,
        metadata={
            **state.metadata,
            recovery.KEY: {
                "mode": "live",
                "incarnation": "bounded-native-test",
                "sources": [],
            },
        },
    )
    inputs = {
        "fixture": recovery.reference(paths, paths.bootstrap_config_path),
        "model_bundle": put_proof(
            paths,
            {
                "path": paths.relative_to_work_dir(model_path),
                "sha256": model["sha256"],
            },
        ),
    }
    initial = live_source.prepare_source(
        paths,
        replace(state, generation=state.generation - 1),
        incarnation="bounded-native-test",
        producer=producer,
        model=model,
        inputs=inputs,
        cycle=state.cycle_index + 1,
        incumbent_epoch=0,
    )
    state.metadata[recovery.KEY]["sources"] = [initial]
    node = runner._require_runtime().tree.root_node
    apply_scope(
        runner,
        Source.from_metadata(initial["source"]),
        model,
        producer,
        node.tree_evaluation.direct_value.score + 20,
        index=1,
    )
    newest = live_source.prepare_source(
        paths,
        state,
        incarnation="bounded-native-test",
        producer=producer,
        model=model,
        inputs=inputs,
        cycle=state.cycle_index + 2,
        incumbent_epoch=0,
    )
    state = replace(
        state, generation=state.generation + 1, cycle_index=state.cycle_index + 1
    )
    state.metadata[recovery.KEY]["sources"].append(newest)
    paths.pipeline_reevaluation_cursor_path.write_text('{"cut": 1}\n')
    before = paths.run_state_path.read_bytes()
    prepared = recovery.prepare_runtime_cut(paths, state, runner, tracker)
    assert paths.run_state_path.read_bytes() == before
    try:
        yield paths, runner, tracker, inherited, prepared, before
    finally:
        runner.discard_uncommitted_runtime()


def test_native_cut_restores_rng_ema_and_retains_future_spool(native_cut: Any) -> None:
    """Real restoration preserves next native step and exact origins, without root writes."""
    paths, runner, tracker, inherited, prepared, before = native_cut
    paths.pipeline_reevaluation_cursor_path.write_text('{"future": 2}\n')
    future = paths.pipeline_reevaluation_cursor_path.read_bytes()
    cold = AnemoneMorpionSearchRunner(
        replace(runner._args, prediction_origin_tracking=True)
    )
    try:
        restored = recovery.restore_runtime_cut(
            paths, prepared, cold, inherited=inherited
        )
        assert paths.run_state_path.read_bytes() == before
        assert paths.pipeline_reevaluation_cursor_path.read_bytes() == b'{"cut": 1}\n'
        retained = list(
            (paths.pipeline_dir / recovery.KEY / "retained-recovery").rglob(
                "reevaluation_cursor.json"
            )
        )
        assert len(retained) == 1 and retained[0].read_bytes() == future
        assert restored.current == tracker.current
        assert restored.evidence == tracker.evidence
        assert payload(runner) == payload(cold)
        checkpoint = paths.work_dir / prepared.latest_runtime_checkpoint_path
        binding = read_object(checkpoint.parent / recovery.ORIGINS)["origins"]
        origins.accept_checkpoint_binding(tracker, checkpoint, binding)
        runner.grow(1)
        cold.grow(1)
        assert payload(runner) == payload(cold)
    finally:
        cold.discard_uncommitted_runtime()
    # Repeating cold recovery is identity-preserving and retains no duplicate.
    again = AnemoneMorpionSearchRunner(
        replace(runner._args, prediction_origin_tracking=True)
    )
    try:
        recovery.restore_runtime_cut(paths, prepared, again, inherited=inherited)
        assert retained[0].read_bytes() == future
        assert paths.run_state_path.read_bytes() == before
    finally:
        again.discard_uncommitted_runtime()


def test_native_cut_refuses_omitted_immutable_source_input(native_cut: Any) -> None:
    """Root payload coverage alone cannot excuse omission of a logical descriptor."""
    paths, runner, _tracker, inherited, prepared, before = native_cut
    broken = copy.deepcopy(prepared)
    descriptor = broken.metadata[recovery.KEY]["sources"][-1]["descriptor"]["path"]
    broken.metadata[recovery.KEY]["closure"] = [
        item
        for item in broken.metadata[recovery.KEY]["closure"]
        if item["path"] != descriptor
    ]
    cold = AnemoneMorpionSearchRunner(
        replace(runner._args, prediction_origin_tracking=True)
    )
    try:
        with pytest.raises(ValueError, match="omits a semantic dependency"):
            recovery.restore_runtime_cut(paths, broken, cold, inherited=inherited)
        assert cold._runtime is None
        assert paths.run_state_path.read_bytes() == before
    finally:
        cold.discard_uncommitted_runtime()
