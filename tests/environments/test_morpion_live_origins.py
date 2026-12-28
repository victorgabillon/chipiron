"""Explicit logical EMA scopes retain real checkpoint identity and cold recovery."""

import copy
import hashlib
import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

import pytest
from anemone.node_evaluation.common.canonical_value import make_estimate_value

from chipiron.environments.morpion.bootstrap import live_prediction_origins as live
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    PendingPatch,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import Source
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    committed_evaluator,
    object_digest,
    publication_records,
)
from chipiron.environments.morpion.bootstrap.model_activation import _runner
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionReevaluationPatch,
    MorpionReevaluationPatchRow,
    reevaluation_patch_to_dict,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    GROWTH_NUMERIC_POLICY,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.runtime.runner import (
    AnemoneMorpionSearchRunner,
)
from chipiron.environments.morpion.bootstrap.training_publication import (
    accepted_selected_model,
)
from tests.environments.morpion_activation_helpers import setup_activation
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_unique_node_budget import payload

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.fast


def apply_scope(
    runner: AnemoneMorpionSearchRunner,
    source: Source,
    model: dict[str, Any],
    producer: dict[str, str],
    prediction: float,
    *,
    index: int,
) -> live.ObservationAcceptance:
    """Use actual native patch/EMA application and exact original patch bytes."""
    native = runner._require_runtime()
    tracker = runner.prediction_origins()
    assert tracker is not None
    live.begin_observations(tracker, incarnation="bounded-native-test", source=source)
    node = native.tree.root_node
    patch = MorpionReevaluationPatch(
        f"logical-patch-{index}",
        "now",
        model["generation"],
        model["name"],
        model["path"],
        (
            MorpionReevaluationPatchRow(
                str(node.id),
                prediction,
                is_exact=False,
                is_terminal=False,
                metadata={
                    "source": "active_model_reevaluation",
                    "numeric_policy": GROWTH_NUMERIC_POLICY,
                    "tree_depth": node.tree_depth,
                },
            ),
        ),
        tree_generation=source.generation,
        metadata={"atomic_reevaluation": {"model": model}},
    )
    data = json.dumps(reevaluation_patch_to_dict(patch), sort_keys=True).encode()
    applied = runner.apply_reevaluation_patch(patch)
    application = live.LiveApplication(
        patch.patch_id,
        hashlib.sha256(data).hexdigest(),
        source.generation,
        model["generation"],
        model["name"],
        model["path"],
        model["sha256"],
        1,
        applied,
        0.1,
        "bounded-native-test",
        source,
        source.generation + 1,
    )
    assert "checkpoint_sha256" not in asdict(application)
    result = live.finalize_observations(
        tracker,
        native,
        producer_identity=producer,
        model_pins=[{"sha256": model["sha256"]}],
        pending=PendingPatch(patch, application.content_sha256),
        application=application,
        patch_bytes=data,
    )
    live.accept_observations(tracker, native, result)
    return result


def test_two_logical_patch_scopes_actual_cut_and_cold_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native EMA, duplicate exclusion, true save binding and next-step RNG parity."""
    local_leaderboard(monkeypatch, tmp_path)
    _, paths, state = setup_activation(
        tmp_path / "work",
        model_only_activation=True,
        blend_alpha=0.1,
        queued_reevaluation=True,
    )
    state = load_bootstrap_run_state(paths.run_state_path)
    head = publication_records(state.metadata)[-1]
    runner, effective = _runner(paths, state)
    assert isinstance(runner, AnemoneMorpionSearchRunner)
    _, old_model = committed_evaluator(paths.work_dir, state)
    assert old_model is not None
    runner.load_or_create(
        paths.work_dir / state.latest_runtime_checkpoint_path, old_model, effective
    )
    tracker = runner.prediction_origins()
    assert tracker is not None
    inherited = tracker.fork()
    inherited.evidence = copy.deepcopy(tracker.evidence)
    original_checkpoint = tracker.parent_checkpoint
    before_state = paths.run_state_path.read_bytes()
    current, _ = committed_evaluator(paths.work_dir, state)
    assert current is not None
    _, model = accepted_selected_model(paths, state, 1)
    bundle = paths.work_dir / model["path"]
    runner._set_runtime_evaluator_from_bundle(bundle, reevaluate_tree=False)
    producer = {
        **head["scientific_identity"]["producer"]["identity"],
        "evaluator": model["sha256"],
    }
    first_source = Source(
        head["id"],
        state.generation,
        head["descriptor_sha256"],
        state.cycle_index + 1,
        0,
    )
    root = runner._require_runtime().tree.root_node
    previous = root.tree_evaluation.direct_value.score
    first = apply_scope(runner, first_source, model, producer, previous + 20, index=1)
    assert root.tree_evaluation.direct_value.score == 0.9 * previous + 0.1 * (
        previous + 20
    )
    assert first.application is not None
    assert first.application["disposition"]["applied"] == (str(root.id),)
    assert tracker.parent_checkpoint == original_checkpoint
    first_origin = tracker.current[str(root.id)]
    first_value = root.tree_evaluation.direct_value
    second_descriptor = {
        "accepted_generation": first.generation,
        "first_scope": first.fingerprint,
    }
    second_source = Source(
        "logical-source-2", 2, object_digest(second_descriptor), 1, 0
    )
    second = apply_scope(
        runner, second_source, model, producer, previous + 100, index=2
    )
    assert second.application is not None
    assert second.application["disposition"]["applied"] == ()
    assert second.application["disposition"]["repeated"] == (str(root.id),)
    assert root.tree_evaluation.direct_value is first_value
    assert tracker.current[str(root.id)] == first_origin
    assert tracker.parent_checkpoint == original_checkpoint
    assert tracker.generation == state.generation + 3
    assert paths.run_state_path.read_bytes() == before_state
    with pytest.raises(ValueError, match="Accepted logical observations changed"):
        live.accept_observations(tracker, runner._require_runtime(), second)

    checkpoint = paths.work_dir / "logical-cut"
    runner.save_checkpoint(checkpoint)
    cut = live.bind_checkpoint(tracker, runner._require_runtime(), checkpoint)
    assert tracker.parent_checkpoint == original_checkpoint
    assert cut["checkpoint_sha256"] == artifact_digest(checkpoint)
    cold = AnemoneMorpionSearchRunner(
        replace(runner._args, prediction_origin_tracking=True)
    )
    arguments = {
        "expected_generation": tracker.generation,
        "expected_model_sha256": tracker.model_sha256,
        "expected_inference_sha256": tracker.inference_sha256,
        "expected_creation": dict(tracker.creation),
        "source_bindings": copy.deepcopy(tracker.live_bindings),
        "model_pins": {current["sha256"]: old_model, model["sha256"]: bundle},
        "inherited": inherited,
    }
    try:
        cold.load_live_checkpoint(
            checkpoint,
            bundle,
            effective,
            checkpoint_sha256=artifact_digest(checkpoint),
            model_sha256=model["sha256"],
            restore_origins=lambda runtime: live.restore_checkpoint(
                cut, checkpoint, runtime, **arguments
            ),
        )
        for field in ("sources", "creation"):
            broken = copy.deepcopy(cut)
            broken[field] = {}
            with pytest.raises(ValueError, match="binding differs"):
                live.restore_checkpoint(
                    broken, checkpoint, cold._require_runtime(), **arguments
                )
        changed_node = cold._require_runtime().tree.root_node
        saved_value = changed_node.tree_evaluation.direct_value
        changed_node.tree_evaluation.direct_value = make_estimate_value(
            score=saved_value.score + 1
        )
        with pytest.raises(ValueError, match="EMA evidence differs"):
            live.restore_checkpoint(
                cut, checkpoint, cold._require_runtime(), **arguments
            )
        changed_node.tree_evaluation.direct_value = saved_value
        restored = live.restore_checkpoint(
            cut, checkpoint, cold._require_runtime(), **arguments
        )
        cold._prediction_origins = restored
        live.accept_checkpoint_binding(tracker, checkpoint, cut)
        assert (
            tracker.parent_checkpoint
            == restored.parent_checkpoint
            == artifact_digest(checkpoint)
        )
        assert tracker.current == restored.current
        assert tracker.creation == restored.creation
        assert tracker.evidence == restored.evidence
        assert payload(runner) == payload(cold)
        runner.grow(1)
        cold.grow(1)
        assert payload(runner) == payload(cold)
    finally:
        cold.discard_uncommitted_runtime()
        runner.discard_uncommitted_runtime()


def test_application_wire_cannot_claim_a_checkpoint() -> None:
    """Explicit live metadata accepts no synthetic checkpoint identity fields."""
    source = Source("immutable-input", 1, "a" * 64, 0, 0)
    application = live.LiveApplication(
        "actual-patch",
        "b" * 64,
        1,
        1,
        "linear",
        "model",
        "c" * 64,
        1,
        1,
        0.1,
        "incarnation",
        source,
        2,
    )
    assert live.LiveApplication.from_metadata(asdict(application)) == application
    with pytest.raises(ValueError, match="Malformed live application fields"):
        live.LiveApplication.from_metadata({
            **asdict(application),
            "checkpoint_sha256": "d" * 64,
        })
