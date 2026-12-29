"""Explicit logical observation scopes and real-checkpoint origin bindings.

These helpers do not select authority, accept jobs, write roots or acknowledge a
mailbox. The owner calls accept_observations only after its live authority accepts
that exact result, and accepts a checkpoint binding only after the complete cut.
Historical checkpoint-bound receipts and readers are deliberately unchanged.
"""

import copy
import hashlib
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, cast

from valanga.evaluations import Certainty

from chipiron.bootstrap.observation import observed

from .continuous_contract import Source
from .generation_publication_io import artifact_digest, object_digest, require
from .pipeline_artifacts import reevaluation_patch_from_dict
from .prediction_lineage import (
    LIVE_EVENT_CONTRACT,
    LiveApplication,
    PatchDisposition,
    PredictionOrigin,
    _digest,
    _integer,
    read_prediction_lineage,
)
from .prediction_origin_publication import (
    _compact,
    _origin,
    _validate_current_blends,
    _validate_written_membership,
    finalize_observed_origins,
    resolve,
)
from .prediction_origin_tracking import GrowthPredictionOrigins
from .sharded_training_v2 import _producer

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from .checkpoint_patch_receipts import PendingPatch
    from .prediction_origin_tracking import DirectObservation

CONTRACT = "morpion-live-prediction-checkpoint-1"


@dataclass(frozen=True, slots=True)
class ObservationAcceptance:
    """A frozen candidate acceptance; possession never establishes live authority."""

    generation: int
    revision: int
    runtime_identity: int
    fingerprint: str
    binding: dict[str, Any]
    application: dict[str, Any] | None


def begin_observations(
    tracker: GrowthPredictionOrigins,
    *,
    incarnation: str,
    source: Source,
) -> None:
    """Admit the next logical scope without rebasing the actual recovery checkpoint."""
    require(
        tracker.valid
        and isinstance(incarnation, str)
        and bool(incarnation)
        and isinstance(source, Source)
        and tracker.generation == source.generation + 1
        and tracker.live_source is None
        and not tracker.writes
        and tracker.patch is None,
        "Live observation scope is active, unsealed or uses another logical generation.",
    )
    _digest(tracker.parent_checkpoint)
    tracker.live_source = {"incarnation": incarnation, "source": source.to_metadata()}


def _scope_fingerprint(
    tracker: GrowthPredictionOrigins,
    application: dict[str, Any] | None,
    binding: dict[str, Any],
) -> str:
    """Fence only this observed write scope under the single native mutation owner."""
    origins = {
        node: tracker.current[node]
        for node in tracker.writes
        if node in tracker.current
    }
    events = {origin.evidence_sha256 for origin in origins.values()}
    content = (
        None if application is None else application["application"]["content_sha256"]
    )
    return object_digest({
        "generation": tracker.generation,
        "revision": tracker.revision,
        "source": tracker.live_source,
        "checkpoint": tracker.parent_checkpoint,
        "scope_nodes": sorted(tracker.scope_nodes),
        "origins": {node: asdict(origin) for node, origin in origins.items()},
        "events": {sha: tracker.evidence[sha] for sha in events},
        "writes": tracker.writes,
        "application": application,
        "binding": binding,
        "patch_object": None if tracker.patch is None else id(tracker.patch),
        "patch_bytes_object": None
        if content is None
        else id(tracker.patch_bytes[content]),
        "blend": tracker.blend_evidence,
        "model": tracker.model_sha256,
        "inference": tracker.inference_sha256,
    })


def _checkpoint_fingerprint(tracker: GrowthPredictionOrigins) -> str:
    """Full evidence traversal is reserved for a real complete-cut boundary."""
    return object_digest({
        "generation": tracker.generation,
        "revision": tracker.revision,
        **(
            {"direct_revisions": tracker.direct_revisions}
            if tracker.direct_epoch is not None
            else {}
        ),
        "checkpoint": tracker.parent_checkpoint,
        "creation": tracker.creation,
        "current": {node: asdict(origin) for node, origin in tracker.current.items()},
        "evidence": tracker.evidence,
        "patches": {
            sha: hashlib.sha256(data).hexdigest()
            for sha, data in tracker.patch_bytes.items()
        },
        "bindings": tracker.live_bindings,
        "applications": tracker.live_applications,
        "model": tracker.model_sha256,
        "inference": tracker.inference_sha256,
    })


def finalize_observations(
    tracker: GrowthPredictionOrigins,
    runtime: Any,
    *,
    producer_identity: Mapping[str, str],
    model_pins: Sequence[Mapping[str, Any]],
    pending: PendingPatch | None = None,
    application: LiveApplication | None = None,
    patch_bytes: bytes | None = None,
) -> ObservationAcceptance:
    """Audit actual native writes and freeze origins before owner-side acceptance."""
    require(
        tracker.live_source is not None and runtime is not None,
        "Missing explicit live observation source/runtime.",
    )
    require(tracker.valid, "Invalidated live observation transaction.")
    require(
        (pending is None) == (application is None) == (patch_bytes is None),
        "A live patch requires its actual application and exact original bytes.",
    )
    accepted = None
    if application is not None:
        assert pending is not None and patch_bytes is not None
        require(
            application.accepted_generation == tracker.generation
            and application.live_source() == tracker.live_source
            and hashlib.sha256(patch_bytes).hexdigest() == pending.content_sha256
            and reevaluation_patch_from_dict(json.loads(patch_bytes)) == pending.patch
            and tracker.patch == pending.patch
            and tracker.disposition is not None,
            "Live application differs from actual admitted patch/source/bytes.",
        )
        tracker.patch_bytes[pending.content_sha256] = patch_bytes
    finalize_observed_origins(
        tracker,
        producer_identity=producer_identity,
        model_pins=model_pins,
        pending=pending,
        application=application,
        full_inventory=False,
    )
    producer = _producer(producer_identity)
    if application is not None:
        assert pending is not None and tracker.disposition is not None
        origin = PredictionOrigin(
            "accepted_patch" if application.blend_alpha == 1 else "ema_patch_v1",
            application.model_sha256,
            object_digest(producer),
            producer["identity"]["config_sha256"],
            tracker.native_recipe(),
            tracker.disposition.evidence_sha256(application, tracker.blend_evidence),
        )
        tracker.disposition.validate_application(
            pending, application, origin, tracker.blend_evidence
        )
        accepted = {
            "application": asdict(application),
            "disposition": tracker.disposition.to_metadata(),
            **(
                {"blend": tracker.blend_evidence}
                if tracker.blend_evidence is not None
                else {}
            ),
        }
    binding = {
        "live_source": copy.deepcopy(tracker.live_source),
        "generation": tracker.generation,
        "parent_checkpoint": tracker.parent_checkpoint,
        "producer": producer,
    }
    return ObservationAcceptance(
        tracker.generation,
        tracker.revision,
        id(runtime),
        _scope_fingerprint(tracker, accepted, binding),
        copy.deepcopy(binding),
        copy.deepcopy(accepted),
    )


def accept_observations(
    tracker: GrowthPredictionOrigins, runtime: Any, acceptance: ObservationAcceptance
) -> None:
    """Finish only after the owning caller accepts this exact logical result."""
    require(
        tracker.valid
        and tracker.live_source is not None
        and tracker.generation == acceptance.generation
        and tracker.revision == acceptance.revision
        and id(runtime) == acceptance.runtime_identity
        and _scope_fingerprint(tracker, acceptance.application, acceptance.binding)
        == acceptance.fingerprint
        and acceptance.binding["live_source"] == tracker.live_source,
        "Accepted logical observations changed after finalization.",
    )
    key = object_digest(tracker.live_source)
    existing = tracker.live_bindings.get(key)
    require(
        existing is None or existing == acceptance.binding,
        "Logical source was rebound.",
    )
    tracker.live_bindings[key] = copy.deepcopy(acceptance.binding)
    if acceptance.application is not None:
        sha = acceptance.application["application"]["content_sha256"]
        require(
            sha not in tracker.live_applications
            and all(
                value["application"]["patch_id"]
                != acceptance.application["application"]["patch_id"]
                for value in tracker.live_applications.values()
            ),
            "Logical application ID or content was already accepted.",
        )
        tracker.live_applications[sha] = copy.deepcopy(acceptance.application)
    tracker.finish_accepted_observations(prune=False)
    tracker.generation += 1


@observed("checkpoint.bind_origins")
def bind_checkpoint(
    tracker: GrowthPredictionOrigins, runtime: Any, checkpoint: Path
) -> dict[str, Any]:
    """Bind accepted origins to real saved bytes without accepting a recovery root."""
    tracker.audit(runtime)
    digest = artifact_digest(checkpoint)
    require(
        tracker.live_source is None
        and not tracker.writes
        and tracker.patch is None
        and tracker.saved == (digest, tracker.revision),
        "Complete cut requires exact saved, accepted logical observations.",
    )
    lineage = _compact(tracker, digest)
    estimates = frozenset(tracker.current)
    lineage.validate(
        checkpoint_sha256=digest,
        creation_generations=tracker.creation,
        estimate_node_ids=estimates,
        qualified_origins=frozenset(tracker.current.values()),
    )
    _validate_written_membership(
        tracker,
        {sha: set(event["written"]) for sha, event in tracker.evidence.items()},
        "Live checkpoint origin differs from observed write IDs.",
    )
    return {
        "contract": CONTRACT,
        "checkpoint_sha256": digest,
        "observations_sha256": _checkpoint_fingerprint(tracker),
        "next_generation": tracker.generation,
        **(
            {"direct_revisions": dict(tracker.direct_revisions)}
            if tracker.direct_epoch is not None
            else {}
        ),
        "ema_alpha": tracker.ema_alpha,
        "model_sha256": tracker.model_sha256,
        "inference_sha256": tracker.inference_sha256,
        "lineage": json.loads(lineage.to_bytes()),
        "creation": dict(tracker.creation),
        "events": copy.deepcopy(tracker.evidence),
        "patches": {
            sha: data.decode("utf-8") for sha, data in tracker.patch_bytes.items()
        },
        "sources": copy.deepcopy(tracker.live_bindings),
        "applications": copy.deepcopy(tracker.live_applications),
    }


@observed("checkpoint.accept_binding")
def accept_checkpoint_binding(
    tracker: GrowthPredictionOrigins, checkpoint: Path, payload: Mapping[str, Any]
) -> None:
    """Rebase only after the owner commits the complete real recovery closure."""
    digest = artifact_digest(checkpoint)
    require(
        payload["contract"] == CONTRACT
        and payload["checkpoint_sha256"] == digest
        and payload["next_generation"] == tracker.generation
        and payload["observations_sha256"] == _checkpoint_fingerprint(tracker)
        and tracker.saved == (digest, tracker.revision)
        and tracker.live_source is None,
        "Accepted checkpoint binding differs from the actual saved graph.",
    )
    tracker.parent_checkpoint = digest
    tracker.saved = None


def _application(
    value: Mapping[str, Any],
    patches: Mapping[str, bytes],
    producer: Mapping[str, Any],
    numeric_recipe: str,
) -> tuple[LiveApplication, PatchDisposition, PredictionOrigin]:
    from .checkpoint_patch_receipts import PendingPatch

    require(
        set(value)
        == {"application", "disposition"} | ({"blend"} if "blend" in value else set()),
        "Malformed accepted live application.",
    )
    application = LiveApplication.from_metadata(value["application"])
    data = patches[application.content_sha256]
    require(
        hashlib.sha256(data).hexdigest() == application.content_sha256,
        "Live patch bytes changed.",
    )
    pending = PendingPatch(
        reevaluation_patch_from_dict(json.loads(data)), application.content_sha256
    )
    disposition = PatchDisposition(**{
        key: tuple(nodes) for key, nodes in value["disposition"].items()
    })
    origin = PredictionOrigin(
        "accepted_patch" if application.blend_alpha == 1 else "ema_patch_v1",
        application.model_sha256,
        object_digest(producer),
        producer["identity"]["config_sha256"],
        numeric_recipe,
        disposition.evidence_sha256(application, value.get("blend")),
    )
    disposition.validate_application(pending, application, origin, value.get("blend"))
    return application, disposition, origin


def restore_checkpoint(
    payload: Mapping[str, Any],
    checkpoint: Path,
    runtime: Any,
    *,
    expected_generation: int,
    expected_model_sha256: str,
    expected_inference_sha256: str | None,
    expected_creation: Mapping[str, int],
    source_bindings: Mapping[str, Mapping[str, Any]],
    model_pins: Mapping[str, Path],
    inherited: GrowthPredictionOrigins,
) -> GrowthPredictionOrigins:
    """Verify a cut against caller-authenticated sources, models and native graph.

    The complete-root owner authenticates payload bytes, source descriptors and
    inherited durable evidence first. This reader discovers no files or roots.
    """
    require(
        set(payload) - {"direct_revisions"}
        == {
            "contract",
            "checkpoint_sha256",
            "observations_sha256",
            "next_generation",
            "ema_alpha",
            "model_sha256",
            "inference_sha256",
            "lineage",
            "creation",
            "events",
            "patches",
            "sources",
            "applications",
        }
        and payload["contract"] == CONTRACT
        and payload["checkpoint_sha256"] == artifact_digest(checkpoint)
        and payload["creation"] == dict(expected_creation)
        and payload["next_generation"] == expected_generation
        and payload["model_sha256"] == expected_model_sha256
        and payload["inference_sha256"] == expected_inference_sha256
        and payload["sources"] == dict(source_bindings),
        "Live checkpoint payload/source/inventory binding differs.",
    )
    _integer(payload["next_generation"], minimum=1)
    _digest(payload["observations_sha256"])
    tracker = GrowthPredictionOrigins(
        generation=payload["next_generation"],
        ema_alpha=payload["ema_alpha"],
        parent_checkpoint=payload["checkpoint_sha256"],
        model_sha256=payload["model_sha256"],
        inference_sha256=payload["inference_sha256"],
        creation=dict(payload["creation"]),
        direct_revisions=dict(payload.get("direct_revisions", {})),
        evidence=copy.deepcopy(payload["events"]),
        patch_bytes={
            sha: data.encode("utf-8") for sha, data in payload["patches"].items()
        },
        live_bindings=copy.deepcopy(payload["sources"]),
        live_applications=copy.deepcopy(payload["applications"]),
    )
    require(
        tracker.ema_alpha == inherited.ema_alpha,
        "Live cut changed the immutable EMA coefficient.",
    )
    require(
        all(artifact_digest(path) == sha for sha, path in model_pins.items())
        and expected_model_sha256 in model_pins,
        "Live checkpoint model inventory changed.",
    )
    qualified = set()
    written: dict[str, set[str]] = {}
    for sha, event in tracker.evidence.items():
        origin = _origin(event)
        require(
            origin.evidence_sha256 == sha, "Fabricated live prediction event digest."
        )
        if event.get("contract") != LIVE_EVENT_CONTRACT:
            require(
                inherited.evidence.get(sha) == event,
                "Unqualified inherited prediction event.",
            )
        else:
            context = event["live_source"]
            require(
                isinstance(context, dict)
                and set(context) == {"incarnation", "source"}
                and isinstance(context["incarnation"], str)
                and bool(context["incarnation"]),
                "Invalid live event incarnation/source.",
            )
            source = Source.from_metadata(context["source"])
            _integer(event["generation"], minimum=1)
            require(
                event["generation"] == source.generation + 1,
                "Live event generation differs from source.",
            )
            binding = source_bindings.get(object_digest(context))
            require(
                binding is not None
                and binding["live_source"] == context
                and binding["generation"] == event["generation"]
                and binding["parent_checkpoint"] == event["parent_checkpoint"]
                and binding["producer"] == event["producer"]
                and event["generation"] < tracker.generation,
                "Live event differs from its authenticated logical source.",
            )
            require(
                origin.evaluator_sha256 in model_pins
                and event["producer"]["identity"]["evaluator"]
                == origin.evaluator_sha256
                and origin.numeric_recipe_sha256 == tracker.native_recipe(),
                "Live event has no authentic model/producer binding.",
            )
            if tracker.ema_alpha is not None:
                _digest(event.get("inference_sha256"))
                if origin.kind == "ema_patch_v1":
                    require(
                        event["blend"]["models"].get(origin.evaluator_sha256)
                        == event["inference_sha256"]
                        and event["blend"]["parent_checkpoint"]
                        == event["parent_checkpoint"],
                        "Live EMA inference/predecessor checkpoint differs.",
                    )
            if origin.kind in {"accepted_patch", "ema_patch_v1"}:
                value = {
                    "application": event["application"],
                    "disposition": event["disposition"],
                    **({"blend": event["blend"]} if "blend" in event else {}),
                }
                application, disposition, checked = _application(
                    value,
                    tracker.patch_bytes,
                    event["producer"],
                    tracker.native_recipe(),
                )
                require(
                    checked == origin
                    and application.live_source() == context
                    and application.accepted_generation == event["generation"]
                    and application.blend_alpha == (tracker.ema_alpha or 1.0)
                    and set(event["written"]) == set(disposition.applied),
                    "Live event differs from its actual patch disposition.",
                )
            else:
                require(
                    origin.kind in {"growth_birth", "full_refresh"}
                    and (
                        origin.kind == "full_refresh"
                        or all(
                            tracker.creation[node] == event["generation"]
                            for node in event["written"]
                        )
                    ),
                    "Live birth evidence describes an existing node.",
                )
        ids = event["written"]
        require(
            isinstance(ids, list)
            and all(isinstance(node, str) and node in tracker.creation for node in ids)
            and len(ids) == len(set(ids)),
            "Invalid live observed write IDs.",
        )
        written[sha] = set(ids)
        qualified.add(origin)
    for sha, value in tracker.live_applications.items():
        application = LiveApplication.from_metadata(value["application"])
        binding = source_bindings.get(object_digest(application.live_source()))
        require(
            binding is not None
            and sha == application.content_sha256
            and application.model_sha256 in model_pins
            and application.blend_alpha == (tracker.ema_alpha or 1.0)
            and application.accepted_generation == binding["generation"],
            "Unqualified live application source.",
        )
        assert binding is not None
        _application(
            value, tracker.patch_bytes, binding["producer"], tracker.native_recipe()
        )
    data = json.dumps(
        payload["lineage"], sort_keys=True, separators=(",", ":")
    ).encode()
    sha = hashlib.sha256(data).hexdigest()
    lineage = read_prediction_lineage(data, sidecar_sha256=sha, capsule_file_sha256=sha)
    direct = getattr(runtime, "direct_observations", None)
    if callable(direct):
        nodes, _epoch = cast(
            "Callable[[], tuple[Mapping[str, DirectObservation], str]]", direct
        )()
        recorded = payload.get("direct_revisions")
        require(isinstance(recorded, dict), "Missing native direct revisions.")
        assert isinstance(recorded, dict)
        for revision in recorded.values():
            _integer(revision)
        require(
            payload.get("direct_revisions")
            == {key: row.revision for key, row in nodes.items()},
            "Restored native write revisions differ from the accepted cut.",
        )
        direct_values = {key: row.direct_value for key, row in nodes.items()}
    else:
        require(
            "direct_revisions" not in payload,
            "Python cut carries incompatible native revisions.",
        )
        nodes = runtime._nodes_by_public_id()  # pylint: disable=protected-access
        direct_values = {
            key: item.tree_evaluation.direct_value for key, item in nodes.items()
        }
    require(
        set(nodes) == set(tracker.creation),
        "Live origin inventory differs from restored native nodes.",
    )
    estimates = frozenset(
        node
        for node, value in direct_values.items()
        if value is not None and value.certainty == Certainty.ESTIMATE
    )
    lineage.validate(
        checkpoint_sha256=payload["checkpoint_sha256"],
        creation_generations=tracker.creation,
        estimate_node_ids=estimates,
        qualified_origins=frozenset(qualified),
    )
    tracker.current = resolve(lineage, tracker.creation, estimates)
    values = {
        node: value.score for node, value in direct_values.items() if value is not None
    }
    for node, origin in tracker.current.items():
        if (
            tracker.evidence[origin.evidence_sha256].get("contract")
            != LIVE_EVENT_CONTRACT
        ):
            old: Any = inherited.expected_values.get(node)
            previous = inherited.source_values.get(node) if old is None else old.score
            require(
                inherited.current.get(node) == origin and values.get(node) == previous,
                "Inherited live-checkpoint origin/value differs from its authenticated source.",
            )
    _validate_written_membership(
        tracker, written, "Live node origin differs from its observed event."
    )
    if tracker.ema_alpha is not None:
        _validate_current_blends(tracker, values)
    tracker.source_values = values
    tracker.attach(runtime)
    return tracker
