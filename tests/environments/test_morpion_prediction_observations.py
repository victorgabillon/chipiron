"""Detached native write receipts preserve the existing application EMA policy."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from anemone.value_updates import NodeValueUpdateResult
from valanga.evaluations import Certainty, Value

from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionReevaluationPatch,
    MorpionReevaluationPatchRow,
)
from chipiron.environments.morpion.bootstrap.prediction_lineage import PredictionOrigin
from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    DirectObservation,
    GrowthPredictionOrigins,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    GROWTH_NUMERIC_POLICY,
)


def established() -> tuple[GrowthPredictionOrigins, DirectObservation]:
    """Represent externally authenticated genesis, without granting new acceptance."""
    row = DirectObservation("1", 7, Value(80.0, Certainty.ESTIMATE), False, 1)
    tracker = GrowthPredictionOrigins(ema_alpha=0.1, model_sha256="a" * 64)
    tracker.bind_direct_observations({"1": row}, epoch="session:1")
    origin = PredictionOrigin(
        "genesis",
        "a" * 64,
        "b" * 64,
        "c" * 64,
        tracker.native_recipe(),
        "d" * 64,
    )
    tracker.creation = {"1": 1}
    tracker.current = {"1": origin}
    tracker.evidence = {
        origin.evidence_sha256: {"kind": "genesis", "inference_sha256": "a" * 64}
    }
    tracker.parent_checkpoint = "f" * 64
    tracker.finish_accepted_observations()
    tracker.model_sha256 = "e" * 64
    tracker.inference_sha256 = "e" * 64
    return tracker, row


def proposed(prediction: float = 120.0) -> MorpionReevaluationPatch:
    """Use exactly the existing admitted model/numeric envelope."""
    return MorpionReevaluationPatch(
        "patch",
        "now",
        2,
        "model",
        "bundle",
        (
            MorpionReevaluationPatchRow(
                "1",
                prediction,
                is_exact=False,
                is_terminal=False,
                metadata={
                    "source": "active_model_reevaluation",
                    "numeric_policy": GROWTH_NUMERIC_POLICY,
                    "tree_depth": 7,
                },
            ),
        ),
        metadata={
            "atomic_reevaluation": {"model": {"sha256": "e" * 64, "generation": 2}}
        },
    )


def test_receipt_inventory_epoch_and_equal_score_write() -> None:
    """Equal Value objects cannot hide an unobserved native store."""
    tracker, row = established()
    tracker.audit_direct(
        {"1": replace(row, direct_value=Value(80.0, Certainty.ESTIMATE))},
        epoch="session:1",
    )
    for inventory, epoch, message in (
        ({"1": replace(row, revision=2)}, "session:1", "predecessor"),
        ({}, "session:1", "birth or removal"),
        ({"1": row}, "session:2", "epoch"),
    ):
        with pytest.raises(ValueError, match=message):
            tracker.audit_direct(inventory, epoch=epoch)
    tracker.operation = "full_refresh"
    tracker.observe_direct(replace(row, revision=2), epoch="session:1")
    tracker.audit_direct({"1": replace(row, revision=2)}, epoch="session:1")
    assert tracker.revision == 2
    with pytest.raises(ValueError, match="Unobserved native direct write"):
        tracker.observe_direct(replace(row, revision=4), epoch="session:1")


@pytest.mark.parametrize("prediction", [120.0, 80.0, -20.0])
def test_detached_patch_matches_python_policy_and_preserves_receipt(
    prediction: float,
) -> None:
    """Same EMA evidence, including equal scores and decreases; no Python graph."""
    native, before = established()
    python = native.fork()
    patch = proposed(prediction)
    node = SimpleNamespace(
        tree_depth=7,
        tree_evaluation=SimpleNamespace(
            direct_value=before.direct_value,
            direct_evaluation_version=9,
        ),
    )
    python.preflight_patch(None, patch, 0.1, nodes={"1": node})
    native.preflight_patch(
        None, patch, 0.1, observations={"1": before}, epoch="session:1"
    )
    assert native.blend_evidence == python.blend_evidence
    expected = 0.9 * 80.0 + 0.1 * prediction
    after = replace(
        before, direct_value=Value(expected, Certainty.ESTIMATE), revision=2
    )
    result = NodeValueUpdateResult(1, 1, (), recomputed_count=0)
    node.tree_evaluation.direct_value = after.direct_value
    python.apply_patch(None, patch, (), result, nodes={"1": node})
    native.apply_patch(
        None, patch, (), result, observations={"1": after}, epoch="session:1"
    )
    native.audit_direct({"1": after}, epoch="session:1")
    assert native.disposition == python.disposition
    assert native.writes == python.writes
    assert node.tree_evaluation.direct_evaluation_version is None
    assert native.direct_revisions == {"1": 2}


@pytest.mark.parametrize("damage", ["revision", "score", "epoch", "no-preflight"])
def test_patch_requires_actual_planned_write(damage: str) -> None:
    """No receipt, wrong score or stale epoch may qualify a successful mutation."""
    tracker, before = established()
    patch = proposed()
    if damage != "no-preflight":
        tracker.preflight_patch(
            None, patch, 0.1, observations={"1": before}, epoch="session:1"
        )
    after = replace(before, direct_value=Value(84.0, Certainty.ESTIMATE), revision=2)
    if damage == "revision":
        after = replace(after, revision=1)
    if damage == "score":
        after = replace(after, direct_value=Value(85.0, Certainty.ESTIMATE))
    saved = dict(tracker.expected_values)
    with pytest.raises(ValueError):
        tracker.apply_patch(
            None,
            patch,
            (),
            NodeValueUpdateResult(1, 1, (), recomputed_count=0),
            observations={"1": after},
            epoch="session:2" if damage == "epoch" else "session:1",
        )
    assert tracker.expected_values == saved and tracker.patch is None


def test_authenticated_cold_rebind_and_repeated_observation() -> None:
    """Cold epoch is fresh while values, revisions and current origin survive."""
    tracker, before = established()
    tracker.inference_sha256 = "a" * 64
    tracker.model_sha256 = "a" * 64
    tracker.bind_direct_observations({"1": before}, epoch="session:2", restored=True)
    with pytest.raises(ValueError, match="epoch"):
        tracker.audit_direct({"1": before}, epoch="session:1")
    with pytest.raises(ValueError, match="fresh graph epoch"):
        tracker.bind_direct_observations(
            {"1": before}, epoch="session:2", restored=True
        )
    patch = proposed()
    patch.metadata["atomic_reevaluation"]["model"]["sha256"] = "a" * 64
    tracker.preflight_patch(
        None, patch, 0.1, observations={"1": before}, epoch="session:2"
    )
    assert tracker.repeated == ("1",) and not tracker.blend_evidence["updates"]
    tracker.apply_patch(
        None,
        patch,
        (),
        NodeValueUpdateResult(0, 0, (), recomputed_count=0),
        observations={"1": before},
        epoch="session:2",
    )
    assert tracker.direct_revisions == {"1": 1}


def test_python_audit_still_requires_exact_value_object() -> None:
    """Detached value equality must not weaken the existing Python store observer."""
    tracker, row = established()
    node = SimpleNamespace(
        tree_evaluation=SimpleNamespace(
            direct_value=Value(80.0, Certainty.ESTIMATE),
        )
    )
    runtime = SimpleNamespace(_nodes_by_public_id=lambda: {"1": node})
    assert node.tree_evaluation.direct_value == row.direct_value
    assert node.tree_evaluation.direct_value is not row.direct_value
    with pytest.raises(ValueError, match="outside observed"):
        tracker.audit(runtime)


def test_terminal_birth_and_certified_reuse_keep_revision_zero() -> None:
    """The native terminal constructor does not call the estimate store."""
    terminal = DirectObservation("1", 0, Value(7.0, Certainty.TERMINAL), True, 0)
    tracker = GrowthPredictionOrigins()
    tracker.bind_direct_observations({"1": terminal}, epoch="session:1")
    with pytest.raises(ValueError, match="Repeated native birth"):
        tracker.observe_direct(terminal, epoch="session:1")
    patch = MorpionReevaluationPatch(
        "terminal",
        "now",
        2,
        "model",
        "bundle",
        (
            MorpionReevaluationPatchRow(
                "1",
                7.0,
                is_exact=True,
                is_terminal=True,
                metadata={"source": "terminal_existing_value"},
            ),
        ),
    )
    tracker.preflight_patch(
        None, patch, 1.0, observations={"1": terminal}, epoch="session:1"
    )
    tracker.apply_patch(
        None,
        patch,
        (),
        NodeValueUpdateResult(1, 1, (), recomputed_count=0),
        observations={"1": terminal},
        epoch="session:1",
    )
    assert tracker.disposition.certified_reuse == ("1",)
    tracker.audit_direct({"1": terminal}, epoch="session:1")


def test_cold_rebind_refuses_changed_tokens_or_missing_origin() -> None:
    """Restore binds the authenticated complete source rather than adopting it."""
    tracker, row = established()
    with pytest.raises(ValueError, match="revisions differ"):
        tracker.bind_direct_observations(
            {"1": replace(row, revision=2)}, epoch="session:2", restored=True
        )
    assert tracker.direct_epoch == "session:1"
    tracker.current.clear()
    with pytest.raises(ValueError, match="origin coverage"):
        tracker.bind_direct_observations({"1": row}, epoch="session:2", restored=True)


@pytest.mark.parametrize("epoch", ["", 1, None])
def test_native_epoch_requires_nonempty_bridge_string(epoch: object) -> None:
    """Never coerce or hash the bridge's opaque public graph epoch."""
    row = DirectObservation("1", 0, Value(7.0, Certainty.TERMINAL), True, 0)
    tracker = GrowthPredictionOrigins()
    with pytest.raises(ValueError, match="Invalid native graph epoch"):
        tracker.bind_direct_observations({"1": row}, epoch=epoch)  # type: ignore[arg-type]
    assert tracker.direct_epoch is None


def test_event_builder_keeps_producer_validation_at_public_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Share event logic while the ordinary wrapper still validates its producer."""
    from chipiron.environments.morpion.bootstrap import (
        prediction_origin_publication as publication,
    )

    identity = {"revision": "unit", "config_sha256": "b" * 64, "evaluator": "a" * 64}
    producer = {"identity": identity, "contract": "unit-test-only"}
    calls = []

    def validate(value: dict) -> dict:
        calls.append(value)
        return producer

    monkeypatch.setattr(publication, "_producer", validate)
    trackers = [GrowthPredictionOrigins(model_sha256="a" * 64) for _ in range(2)]
    for tracker in trackers:
        tracker.observe(SimpleNamespace(id="new"), Value(2.0, Certainty.ESTIMATE))
    arguments = {"model_pins": [{"sha256": "a" * 64}]}
    publication.finalize_observed_origins(
        trackers[0], producer_identity=identity, **arguments
    )
    publication._finalize_observed_origins(trackers[1], producer=producer, **arguments)
    assert calls == [identity]
    assert trackers[0].current == trackers[1].current
    assert trackers[0].evidence == trackers[1].evidence
    assert trackers[0].writes and trackers[1].writes
    assert trackers[0].saved is None and trackers[1].saved is None
