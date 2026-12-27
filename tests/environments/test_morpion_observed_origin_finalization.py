"""Observed-event finalization is independent of checkpoint acceptance authority."""

from types import SimpleNamespace

import pytest
from anemone.node_evaluation.common.canonical_value import make_estimate_value

from chipiron.environments.morpion.bootstrap.prediction_origin_publication import (
    finalize_observed_origins,
)
from chipiron.environments.morpion.bootstrap.prediction_origin_tracking import (
    GrowthPredictionOrigins,
)

pytestmark = pytest.mark.fast

MODEL = "a" * 64
PRODUCER: dict[str, str] = {
    "revision": "observed-origin-regression",
    "evaluator": MODEL,
    "config_sha256": "b" * 64,
}


@pytest.fixture
def observed() -> GrowthPredictionOrigins:
    """Record an actual native value through the existing successful-write hook."""
    tracker = GrowthPredictionOrigins(model_sha256=MODEL)
    tracker.observe(SimpleNamespace(id="new"), make_estimate_value(score=0.25))
    return tracker


def finalize(tracker: GrowthPredictionOrigins) -> frozenset[str]:
    """Use explicit admitted producer and model inputs without checkpoint metadata."""
    return finalize_observed_origins(
        tracker, producer_identity=PRODUCER, model_pins=[{"sha256": MODEL}]
    )


def test_finalization_assigns_events_without_checkpoint_acceptance(
    observed: GrowthPredictionOrigins,
) -> None:
    """Finalized actual observations keep their writes and acquire no authority."""
    value = observed.expected_values["new"]
    assert finalize(observed) == frozenset({"new"})
    origin = observed.current["new"]
    event = observed.evidence[origin.evidence_sha256]
    assert event["kind"] == "growth_birth"
    assert event["model_sha256"] == MODEL
    assert event["producer"]["identity"] == PRODUCER
    assert event["written"] == ["new"]
    assert event["parent_checkpoint"] is None
    assert observed.creation == {"new": 1}
    assert observed.expected_values["new"] is value
    assert observed.writes == {"new": ("growth_birth", MODEL)}
    assert observed.generation == 1
    assert observed.parent_checkpoint is None and observed.saved is None


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("model", "Observed model has no frozen publication pin"),
        ("patch", "Applied predictions lack a model receipt"),
        ("coverage", "Sealed direct origin coverage differs"),
        ("invalid", "Invalidated prediction transaction"),
        ("blend", "EMA application evidence changed"),
    ],
)
def test_finalization_preserves_refusal_checks(
    observed: GrowthPredictionOrigins, damage: str, message: str
) -> None:
    """Moving event construction does not relax its producer/write prerequisites."""
    pins = [{"sha256": MODEL}]
    if damage == "model":
        pins = []
    elif damage == "patch":
        observed.writes["new"] = ("accepted_patch", "")
    elif damage == "coverage":
        observed.expected_values["unobserved"] = make_estimate_value(score=0.5)
    elif damage == "invalid":
        observed.valid = False
    else:
        observed.blend_evidence = {"changed": True}
    with pytest.raises(ValueError, match=message):
        finalize_observed_origins(observed, producer_identity=PRODUCER, model_pins=pins)


def test_scope_cleanup_does_not_rebase_checkpoint(
    observed: GrowthPredictionOrigins,
) -> None:
    """Cleanup preserves origins/native objects and cannot invent checkpoint identity."""
    finalize(observed)
    current = dict(observed.current)
    value = observed.expected_values["new"]
    observed.finish_accepted_observations()
    assert observed.current == current
    assert observed.expected_values["new"] is value
    assert observed.creation == {"new": 1}
    assert observed.generation == 1
    assert observed.parent_checkpoint is None and observed.saved is None
    assert observed.writes == {} and observed.patch is None
    assert observed.evidence.keys() == {
        origin.evidence_sha256 for origin in current.values()
    }


def test_checkpoint_acceptance_still_requires_exact_saved_revision(
    observed: GrowthPredictionOrigins,
) -> None:
    """The durable entrypoint retains its generation, digest and revision fences."""
    finalize(observed)
    checkpoint = "c" * 64
    for saved in (
        None,
        (checkpoint, observed.revision + 1),
        ("d" * 64, observed.revision),
    ):
        observed.saved = saved
        with pytest.raises(ValueError, match="Retained observations differ"):
            observed.accept_checkpoint(1, checkpoint)
    observed.saved = (checkpoint, observed.revision)
    with pytest.raises(ValueError, match="Retained observations differ"):
        observed.accept_checkpoint(2, checkpoint)
    observed.accept_checkpoint(1, checkpoint)
    assert observed.generation == 2 and observed.parent_checkpoint == checkpoint
    assert observed.saved is None and observed.writes == {}
    assert observed.current["new"].evidence_sha256 in observed.evidence
