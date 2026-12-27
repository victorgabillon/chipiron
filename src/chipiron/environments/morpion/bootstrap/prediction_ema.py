"""Bounded, checkpoint-local evidence for progressive direct-value EMA writes.

The predecessor is a commitment, not a dependency on an older checkpoint or
network. The owning Growth transaction verifies it before mutation. Readers can
recompute the last arithmetic step from the sealed operands and original patch.
Only the most recent observation per position is needed for duplicate exclusion:
the existing admission protocol fences proposals from inactive evaluators.
"""

import math
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from .generation_publication_io import object_digest, require

if TYPE_CHECKING:
    from pathlib import Path

    from .prediction_lineage import PredictionOrigin

CONTRACT = "morpion-direct-ema-1"
ORIGIN_KIND = "ema_patch_v1"


def finite(value: object) -> bool:
    """JSON scalar numbers, excluding bool, NaN and infinity."""
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def blend_value(previous: float | None, prediction: float, alpha: float) -> float:
    """Blend direct scores in the already-applied Growth numeric convention."""
    require(finite(alpha) and 0 <= alpha <= 1, "Invalid EMA coefficient.")
    require(finite(prediction), "Nonfinite EMA prediction.")
    require(previous is None or finite(previous), "Nonfinite previous EMA value.")
    if previous is None or alpha == 1:
        return prediction
    if alpha == 0:
        return previous
    result = (1 - alpha) * previous + alpha * prediction
    require(math.isfinite(result), "Nonfinite EMA result.")
    return result


def inference_identity(evaluator: object, bundle: Path) -> str:
    """Identify loaded tensors and inference configuration, not packaging metadata.

    Reuse Training's canonical tensor hash at binding, never per position. The
    caller still authenticates the complete bundle independently. No model is
    loaded here, no RNG is consumed, and no predictions are sampled.
    """
    from chipiron.environments.morpion.players.evaluators.neural_evaluator import (
        MorpionRegressorMasterEvaluator,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
        MORPION_MANIFEST_FILE_NAME,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
        MorpionRegressor,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
        weights_digest,
    )
    from chipiron.learning.torch_runtime import TORCH_EXECUTION_PROFILE_KEY

    from .generation_publication_io import read_object

    require(
        isinstance(evaluator, MorpionRegressorMasterEvaluator),
        "Missing loaded neural evaluator.",
    )
    assert isinstance(evaluator, MorpionRegressorMasterEvaluator)
    regressor = evaluator.regressor
    require(isinstance(regressor, MorpionRegressor), "Missing loaded regressor.")
    assert isinstance(regressor, MorpionRegressor)
    args = asdict(regressor.args)
    # The converter uses the resolved ordered feature names, not their label.
    args.pop("feature_subset_name")
    return object_digest({
        "contract": "morpion-inference-identity-1",
        "weights": weights_digest(regressor),
        "args": args,
        "execution_profile": read_object(bundle / MORPION_MANIFEST_FILE_NAME)[
            "metadata"
        ].get(TORCH_EXECUTION_PROFILE_KEY),
    })


def observation(inference: str, numeric_recipe: str) -> str:
    """Numerical inference identity under Growth's scoring recipe."""
    return object_digest({"inference": inference, "numeric_recipe": numeric_recipe})


def predecessor(
    node: str,
    checkpoint: str,
    origin: PredictionOrigin | dict[str, Any] | None,
    value: float | None,
    observations: int,
    *,
    live_source: dict[str, Any] | None = None,
) -> str:
    """Bind the actual committed predecessor without retaining a recursive chain."""
    return object_digest({
        "node": node,
        "checkpoint": checkpoint,
        "origin": None
        if origin is None
        else origin
        if isinstance(origin, dict)
        else asdict(origin),
        "value": value,
        "observations": observations,
        **({"live_source": live_source} if live_source is not None else {}),
    })


def validate_blend(
    evidence: dict[str, Any],
    *,
    alpha: float,
    model: str,
    numeric_recipe: str,
    predictions: dict[str, float],
    applied: tuple[str, ...],
    repeated: tuple[str, ...],
    live_source: dict[str, Any] | None = None,
) -> None:
    """Validate complete outcomes and independently recompute the last EMA step."""
    require(finite(alpha) and 0 < alpha < 1, "EMA evidence requires 0 < alpha < 1.")
    require(
        isinstance(evidence, dict)
        and set(evidence)
        == {
            "contract",
            "parent_checkpoint",
            "predecessors",
            "models",
            "updates",
            "repeated",
        }
        | ({"live_source"} if live_source is not None else set())
        and evidence["contract"] == CONTRACT,
        "Invalid EMA evidence contract.",
    )
    _digest(evidence["parent_checkpoint"])
    if live_source is not None:
        from .continuous_contract import Source

        require(
            isinstance(live_source, dict)
            and set(live_source) == {"incarnation", "source"}
            and isinstance(live_source["incarnation"], str)
            and bool(live_source["incarnation"])
            and evidence["live_source"] == live_source,
            "EMA logical predecessor source differs.",
        )
        Source.from_metadata(live_source["source"])
    require(
        isinstance(evidence["updates"], dict)
        and set(evidence["updates"]) == set(applied)
        and isinstance(evidence["repeated"], dict)
        and set(evidence["repeated"]) == set(repeated),
        "EMA evidence differs from actual application disposition.",
    )
    require(
        isinstance(evidence["predecessors"], dict), "Invalid EMA predecessor table."
    )
    for key, origin in evidence["predecessors"].items():
        require(
            isinstance(origin, dict)
            and set(origin)
            == {
                "kind",
                "evaluator_sha256",
                "producer_sha256",
                "config_sha256",
                "numeric_recipe_sha256",
                "evidence_sha256",
            }
            and object_digest(origin) == key,
            "EMA predecessor origin commitment differs.",
        )
        for name, value in origin.items():
            if name != "kind":
                _digest(value)
        require(
            origin["kind"]
            in {
                "genesis",
                "growth_birth",
                "full_refresh",
                "accepted_patch",
                ORIGIN_KIND,
            },
            "Invalid EMA predecessor kind.",
        )
    models = evidence["models"]
    require(
        isinstance(models, dict)
        and set(models)
        == {model}
        | {origin["evaluator_sha256"] for origin in evidence["predecessors"].values()},
        "EMA inference identities differ from observed artifacts.",
    )
    for artifact, inference in models.items():
        _digest(artifact)
        _digest(inference)
    identity = observation(models[model], numeric_recipe)
    for node, entry in evidence["updates"].items():
        require(
            isinstance(entry, dict)
            and set(entry)
            == {
                "predecessor",
                "previous_origin",
                "previous",
                "prediction",
                "value",
                "observations",
            },
            "Invalid EMA update evidence.",
        )
        _digest(entry["predecessor"])
        count = entry["observations"]
        require(
            isinstance(count, int) and not isinstance(count, bool) and count >= 1,
            "Invalid EMA observation count.",
        )
        if entry["previous"] is None:
            require(
                count == 1 and entry["previous_origin"] is None,
                "Invalid first EMA observation.",
            )
        else:
            previous_origin = evidence["predecessors"].get(entry["previous_origin"])
            require(previous_origin is not None, "Missing EMA predecessor origin.")
            previous_observation = observation(
                models[previous_origin["evaluator_sha256"]],
                previous_origin["numeric_recipe_sha256"],
            )
            require(
                count >= 2 and previous_observation != identity,
                "Repeated EMA observation was applied.",
            )
        require(
            entry["predecessor"]
            == predecessor(
                node,
                evidence["parent_checkpoint"],
                evidence["predecessors"].get(entry["previous_origin"]),
                entry["previous"],
                count - 1,
                live_source=live_source,
            ),
            "EMA predecessor binding differs.",
        )
        require(
            entry["prediction"] == predictions[node]
            and finite(entry["value"])
            and entry["value"]
            == blend_value(entry["previous"], entry["prediction"], alpha),
            "EMA operands/result disagree with accepted prediction.",
        )
    for node, entry in evidence["repeated"].items():
        require(
            isinstance(entry, dict)
            and set(entry)
            == {
                "predecessor",
                "previous_origin",
                "observation",
                "value",
                "observations",
            }
            and entry["observation"] == identity
            and finite(entry["value"]),
            "Invalid repeated EMA observation evidence.",
        )
        _digest(entry["predecessor"])
        origin = evidence["predecessors"].get(entry["previous_origin"])
        count = entry["observations"]
        require(
            origin is not None
            and isinstance(count, int)
            and not isinstance(count, bool)
            and count >= 1,
            "Repeated observation has no prior accepted origin.",
        )
        assert origin is not None
        require(
            observation(
                models[origin["evaluator_sha256"]], origin["numeric_recipe_sha256"]
            )
            == identity
            and entry["predecessor"]
            == predecessor(
                node,
                evidence["parent_checkpoint"],
                origin,
                entry["value"],
                count,
                live_source=live_source,
            ),
            "Repeated observation differs from its predecessor.",
        )


def _digest(value: object) -> None:
    """Check wire commitments without importing the lineage owner back here."""
    require(
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value),
        "Invalid EMA SHA256 commitment.",
    )
