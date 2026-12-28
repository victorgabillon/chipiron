"""Seal observed current origins inside the existing Growth capsule transaction."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from .derived.provenance import atomic_json, inside
from .generation_publication_io import (
    artifact_digest,
    capsule_path,
    file_digest,
    object_digest,
    read_object,
    require,
)
from .prediction_lineage import (
    LIVE_EVENT_CONTRACT,
    LiveApplication,
    PatchDisposition,
    PredictionLineage,
    PredictionOrigin,
    read_prediction_lineage,
)
from .prediction_origin_tracking import GrowthPredictionOrigins
from .sharded_training_v2 import _producer
from .sharded_training_v2_contract import LINEAGE_CONTRACT

if TYPE_CHECKING:
    from pathlib import Path

    from .checkpoint_patch_receipts import CheckpointPatchReceipt, PendingPatch
    from .generation_publication import DurableGenerationPublication

MAP = "prediction_lineage.json"
EVIDENCE = "prediction_evidence.json"


@dataclass(frozen=True)
class CommittedPredictionOrigins:
    """Immutable C5 input authenticated by the existing committed capsule."""

    lineage: PredictionLineage
    creation_generations: Mapping[str, int]
    current_origins: Mapping[str, PredictionOrigin]


def _snapshot_inventory(
    path: Path, *, direct_values: dict[str, Any] | None = None
) -> tuple[dict[str, int], frozenset[str]]:
    """Reuse the bounded scientific parser, without a recursive capsule/index reader."""
    from .sharded_training_reader import iter_shard_rows

    header = read_object(path)
    creation = {}
    estimates = set()
    for role, key in (("records", "record_shard"), ("updates", "update_shard")):
        shard = header[key]
        for parsed in iter_shard_rows(
            path.parent / shard["path"],
            role,
            scientific_generation=header["generation"],
            closed=True,
            descriptor=shard,
        ):
            row = cast("dict[str, Any]", parsed)
            if role == "records":
                creation[row["node_id"]] = row["creation_generation"]
            elif row["value_contract"]["certainties"]["direct"] == "ESTIMATE":
                estimates.add(row["node_id"])
                if direct_values is not None:
                    direct_values[row["node_id"]] = row["value_contract"]["values"][
                        "direct"
                    ]["score"]
    return creation, frozenset(estimates)


def _origin(event: dict[str, Any]) -> PredictionOrigin:
    """Derive identities from sealed evidence, never from a caller's qualified set."""
    digest = (
        object_digest({
            "contract": LIVE_EVENT_CONTRACT
            if event.get("contract") == LIVE_EVENT_CONTRACT
            else LINEAGE_CONTRACT,
            "application"
            if event.get("contract") == LIVE_EVENT_CONTRACT
            else "receipt": event["application"]
            if event.get("contract") == LIVE_EVENT_CONTRACT
            else event["receipt"],
            "disposition": event["disposition"],
            **({"blend": event["blend"]} if "blend" in event else {}),
        })
        if event["kind"] in {"accepted_patch", "ema_patch_v1"}
        else object_digest(event)
    )
    return PredictionOrigin(
        event["kind"],
        event["model_sha256"],
        object_digest(event["producer"]),
        event["producer"]["identity"]["config_sha256"],
        event["numeric_recipe_sha256"],
        digest,
    )


def resolve(
    lineage: PredictionLineage, creation: dict[str, int], estimates: frozenset[str]
) -> dict[str, PredictionOrigin]:
    """Resolve C2's compact map after its structural validator has succeeded."""
    births, overrides = dict(lineage.births), dict(lineage.overrides)
    result = {}
    for node in estimates:
        index = overrides.get(node, births.get(creation[node]))
        if index is None:
            require(lineage.default is not None, "Missing default origin.")
            assert lineage.default is not None
            index = lineage.default[1]
        result[node] = lineage.origins[index]
    return result


def _compact(tracker: GrowthPredictionOrigins, checkpoint: str) -> PredictionLineage:
    origins = tuple(
        sorted(
            set(tracker.current.values()),
            key=lambda origin: (
                origin.kind,
                origin.evidence_sha256,
                origin.evaluator_sha256,
            ),
        )
    )
    indices = {origin: index for index, origin in enumerate(origins)}
    default = None
    births = {}
    for index, origin in enumerate(origins):
        if origin.evidence_sha256 in tracker.imported_origins:
            # Imported writes keep their original generation/provenance. Their
            # local node assignments are explicit, not new genesis/birth events.
            continue
        if origin.kind == "genesis":
            require(default is None, "Conflicting genesis evidence.")
            default = (1, index)
        elif origin.kind == "full_refresh" and len(origins) == 1:
            default = (max(tracker.creation.values()), index)
        elif origin.kind == "growth_birth":
            generation = tracker.evidence[origin.evidence_sha256]["generation"]
            require(generation not in births, "Conflicting birth events.")
            births[generation] = index
    overrides = []
    for node, origin in sorted(tracker.current.items()):
        generation = tracker.creation[node]
        inherited = births.get(generation)
        if inherited is None and default is not None and generation <= default[0]:
            inherited = default[1]
        if inherited != indices[origin]:
            overrides.append((node, indices[origin]))
    return PredictionLineage(
        checkpoint, origins, default, tuple(sorted(births.items())), tuple(overrides)
    )


def _validate_written_membership(
    tracker: GrowthPredictionOrigins,
    written_ids: Mapping[str, set[str]],
    message: str,
) -> None:
    """Check each current assignment against its own event's operation-local index."""
    for node, origin in tracker.current.items():
        require(node in written_ids[origin.evidence_sha256], message)


def finalize_observed_origins(
    tracker: GrowthPredictionOrigins,
    *,
    producer_identity: Mapping[str, str],
    model_pins: Sequence[Mapping[str, Any]],
    pending: PendingPatch | None = None,
    receipt: CheckpointPatchReceipt | None = None,
    application: LiveApplication | None = None,
    full_inventory: bool = True,
) -> frozenset[str]:
    """Assign observed events without asserting checkpoint or acceptance authority.

    Callers supply the actual admitted producer, frozen models and patch evidence.
    The durable caller separately authenticates the saved checkpoint and full
    scientific inventory; this function never clears writes or accepts a result.
    """
    return _finalize_observed_origins(
        tracker,
        producer=_producer(producer_identity),
        model_pins=model_pins,
        pending=pending,
        receipt=receipt,
        application=application,
        full_inventory=full_inventory,
    )


def _finalize_observed_origins(
    tracker: GrowthPredictionOrigins,
    *,
    producer: Mapping[str, Any],
    model_pins: Sequence[Mapping[str, Any]],
    pending: PendingPatch | None = None,
    receipt: CheckpointPatchReceipt | None = None,
    application: LiveApplication | None = None,
    full_inventory: bool = True,
) -> frozenset[str]:
    """Shared event construction after the caller validates its producer contract.

    Production callers use the public wrapper and its exact installed dependency
    guard. The isolated native demonstration supplies its own explicitly
    experimental source/binary identity; these events cannot qualify a production
    capsule, whose reader independently requires the installed producer contract.
    """
    require(tracker.valid, "Invalidated prediction transaction.")
    require(
        tracker.blend_evidence is None
        or object_digest(tracker.blend_evidence) == tracker.blend_sha256,
        "EMA application evidence changed.",
    )
    require(
        full_inventory or tracker.live_source is not None,
        "Scoped origin finalization requires an explicit live source.",
    )
    require(
        application is None or (receipt is None and tracker.live_source is not None),
        "Live application requires an explicit observation source, never a checkpoint receipt.",
    )
    require(
        application is None or application.live_source() == tracker.live_source,
        "Live application differs from the admitted observation source.",
    )
    accepted = application if application is not None else receipt
    grouped: dict[tuple[str, str], list[str]] = {}
    for node, write in tracker.writes.items():
        grouped.setdefault(write, []).append(node)
    for (kind, model_sha), nodes in grouped.items():
        if kind in {"accepted_patch", "ema_patch_v1"}:
            require(accepted is not None, "Applied predictions lack a model receipt.")
            assert accepted is not None
            model_sha = accepted.model_sha256
        require(
            any(pin["sha256"] == model_sha for pin in model_pins),
            "Observed model has no frozen publication pin.",
        )
        event: dict[str, Any] = {
            "kind": kind,
            "model_sha256": model_sha,
            "producer": {
                **producer,
                "identity": {**producer["identity"], "evaluator": model_sha},
            },
            "numeric_recipe_sha256": tracker.native_recipe(),
            "generation": tracker.generation,
            "parent_checkpoint": tracker.parent_checkpoint,
            "written": sorted(nodes),
        }
        if tracker.live_source is not None:
            event.update(contract=LIVE_EVENT_CONTRACT, live_source=tracker.live_source)
        if tracker.ema_alpha is not None:
            require(
                model_sha == tracker.model_sha256
                and tracker.inference_sha256 is not None,
                "EMA write has no loaded inference identity.",
            )
            event["inference_sha256"] = tracker.inference_sha256
        if kind in {"accepted_patch", "ema_patch_v1"}:
            require(
                pending is not None
                and accepted is not None
                and tracker.disposition is not None,
                "Applied predictions have no accepted receipt evidence.",
            )
            assert (
                pending is not None
                and accepted is not None
                and tracker.disposition is not None
            )
            require(
                tracker.patch == pending.patch,
                "Observed patch differs from pending bytes.",
            )
            event.update(
                **(
                    {"application": asdict(accepted)}
                    if application is not None
                    else {"receipt": asdict(accepted)}
                ),
                disposition=tracker.disposition.to_metadata(),
                **(
                    {"blend": tracker.blend_evidence}
                    if tracker.blend_evidence is not None
                    else {}
                ),
            )
        origin = _origin(event)
        if kind in {"accepted_patch", "ema_patch_v1"}:
            assert (
                tracker.disposition is not None
                and pending is not None
                and accepted is not None
            )
            if application is not None:
                tracker.disposition.validate_application(
                    pending, application, origin, tracker.blend_evidence
                )
            else:
                assert receipt is not None
                tracker.disposition.validate_receipt(
                    pending, receipt, origin, tracker.blend_evidence
                )
        tracker.evidence[origin.evidence_sha256] = event
        for node in nodes:
            tracker.current[node] = origin
    inventory = tracker.expected_values if full_inventory else tracker.scope_nodes
    for node in inventory:
        tracker.creation.setdefault(node, tracker.generation)
    # Exact/null writes never inherit an old neural origin.
    from valanga.evaluations import Certainty

    estimates = frozenset(
        node
        for node in inventory
        if (value := tracker.expected_values[node]) is not None
        and getattr(value, "certainty", None) == Certainty.ESTIMATE
    )
    require(
        (
            frozenset(tracker.current)
            if full_inventory
            else frozenset(node for node in inventory if node in tracker.current)
        )
        == estimates,
        "Sealed direct origin coverage differs.",
    )
    return estimates


def seal_prediction_origins(
    tracker: GrowthPredictionOrigins,
    publication: DurableGenerationPublication,
    checkpoint: Path,
    *,
    pending: PendingPatch | None = None,
    receipt: CheckpointPatchReceipt | None = None,
) -> dict[str, Any]:
    """Prepare bytes before capsule sealing; this function never commits run state."""
    require(tracker.valid, "Invalidated prediction transaction.")
    require(
        tracker.live_source is None
        and all(
            event.get("contract") != LIVE_EVENT_CONTRACT
            for event in tracker.evidence.values()
        ),
        "Live prediction evidence requires an explicit complete-cut binding.",
    )
    require(
        tracker.blend_evidence is None
        or object_digest(tracker.blend_evidence) == tracker.blend_sha256,
        "EMA application evidence changed.",
    )
    digest = artifact_digest(checkpoint)
    require(
        tracker.saved == (digest, tracker.revision),
        "Prediction observations differ from the saved checkpoint.",
    )
    require(
        publication.version == 3 and publication.producer is not None,
        "Prediction origins require the existing closed publication.",
    )
    assert publication.producer is not None and publication.staging is not None
    require(
        tracker.generation
        == (1 if publication.state is None else publication.state.generation + 1),
        "Prediction origin generation mismatch.",
    )
    estimates = finalize_observed_origins(
        tracker,
        producer_identity=publication.producer,
        model_pins=publication.model_pins,
        pending=pending,
        receipt=receipt,
    )
    assert publication.sharded_path is not None
    direct_values: dict[str, Any] = {}
    actual_creation, actual_estimates = _snapshot_inventory(
        publication.sharded_path,
        direct_values=direct_values if tracker.ema_alpha is not None else None,
    )
    if tracker.ema_alpha is not None:
        _validate_current_blends(tracker, direct_values)
    require(
        actual_creation == tracker.creation and actual_estimates == estimates,
        "Observed origins differ from the sealed scientific inventory.",
    )
    _validate_written_membership(
        tracker,
        {
            sha: set(tracker.evidence[sha]["written"])
            for sha in {origin.evidence_sha256 for origin in tracker.current.values()}
        },
        "Current origin differs from actual observed write IDs.",
    )
    lineage = _compact(tracker, digest)
    lineage.validate(
        checkpoint_sha256=digest,
        creation_generations=tracker.creation,
        estimate_node_ids=estimates,
        qualified_origins=frozenset(tracker.current.values()),
    )
    events = {
        origin.evidence_sha256: tracker.evidence[origin.evidence_sha256]
        for origin in lineage.origins
    }
    stage = publication.staging
    (stage / MAP).write_bytes(lineage.to_bytes())
    patches = {}
    if receipt is not None:
        require(
            pending is not None and tracker.disposition is not None,
            "Receipt has no actual patch disposition.",
        )
        assert pending is not None and tracker.disposition is not None
        producer = _producer(publication.producer)
        origin = PredictionOrigin(
            "accepted_patch" if receipt.blend_alpha == 1.0 else "ema_patch_v1",
            receipt.model_sha256,
            object_digest(producer),
            producer["identity"]["config_sha256"],
            tracker.native_recipe(),
            tracker.disposition.evidence_sha256(receipt, tracker.blend_evidence),
        )
        tracker.disposition.validate_receipt(
            pending, receipt, origin, tracker.blend_evidence
        )
        sha = receipt.content_sha256
        relative = f"prediction_patches/{sha}.json"
        (stage / relative).parent.mkdir(exist_ok=True)
        (stage / relative).write_bytes(tracker.patch_bytes[sha])
        require(
            file_digest(stage / relative) == sha,
            "Pending patch changed before sealing.",
        )
        patches[sha] = relative
    for event in events.values():
        if event["kind"] in {"accepted_patch", "ema_patch_v1"}:
            sha = event["receipt"]["content_sha256"]
            data = tracker.patch_bytes[sha]
            relative = f"prediction_patches/{sha}.json"
            path = stage / relative
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
            require(file_digest(path) == sha, "Preserved patch bytes changed.")
            patches[sha] = relative
    accepted_patch: dict[str, Any] | None = None
    if receipt is not None:
        assert tracker.disposition is not None
        accepted_patch = {
            "receipt": asdict(receipt),
            "disposition": tracker.disposition.to_metadata(),
        }
        if tracker.blend_evidence is not None:
            event_id = tracker.disposition.evidence_sha256(
                receipt, tracker.blend_evidence
            )
            # Only reference an event retained in this very capsule. A repeated-only
            # patch has no write event and must keep its own complete evidence.
            accepted_patch.update(
                {"blend_event": event_id}
                if event_id in events
                else {"blend": tracker.blend_evidence}
            )
    atomic_json(
        stage / EVIDENCE,
        {
            "contract": LINEAGE_CONTRACT,
            **(
                {"ema_alpha": tracker.ema_alpha}
                if tracker.ema_alpha is not None
                else {}
            ),
            "creation": tracker.creation,
            "estimates": sorted(estimates),
            "events": events,
            **(
                {"imported_source": tracker.imported_source}
                if tracker.imported_origins.intersection(events)
                else {}
            ),
            "patches": patches,
            # Even a proof-only/zero-applied patch keeps its actual disposition.
            "accepted_patch": accepted_patch,
        },
    )
    return {
        "contract": LINEAGE_CONTRACT,
        "path": MAP,
        "sha256": file_digest(stage / MAP),
        "evidence_path": EVIDENCE,
        "evidence_sha256": file_digest(stage / EVIDENCE),
    }


def _accepted_blend(
    accepted: dict[str, Any], events: dict[str, Any]
) -> dict[str, Any] | None:
    """Resolve a local reference after event authentication; accept historical inline data."""
    if "blend_event" not in accepted:
        return cast("dict[str, Any] | None", accepted.get("blend"))
    reference = accepted["blend_event"]
    require(
        "blend" not in accepted and isinstance(reference, str) and reference in events,
        "Missing or ambiguous accepted EMA event.",
    )
    event = events[reference]
    require(
        event["kind"] == "ema_patch_v1"
        and event["receipt"] == accepted["receipt"]
        and event["disposition"] == accepted["disposition"],
        "Accepted EMA event belongs to a different patch.",
    )
    return cast("dict[str, Any]", event["blend"])


def read_committed_prediction_origins(
    work_dir: Path,
    record: dict[str, Any],
) -> CommittedPredictionOrigins | None:
    """Authenticate existing capsule bytes and qualify each node from actual write evidence.

    The returned state is private input to the next Growth transaction, not a new
    scientific admission. C5 still owns the mixed-source Dataset boundary.
    """
    from .bootstrap_paths import MorpionBootstrapPaths
    from .generation_publication_io import publication_records, validate_capsule
    from .run_state import load_bootstrap_run_state

    state = load_bootstrap_run_state(
        MorpionBootstrapPaths.from_work_dir(work_dir).run_state_path
    )
    matches = [
        candidate
        for candidate in publication_records(state.metadata)
        if candidate["id"] == record["id"]
    ]
    require(
        len(matches) == 1
        and all(
            matches[0].get(key) == record.get(key)
            for key in (
                "id",
                "descriptor_path",
                "descriptor_sha256",
                "checkpoint_path",
                "tree_snapshot_path",
                "parent_id",
                "generation",
                "publication_version",
                "scientific_identity",
                "prediction_lineage",
            )
        ),
        "Prediction source is not a committed publication.",
    )
    record = matches[0]
    descriptor = validate_capsule(work_dir, record)
    tracker = read_prediction_evidence(work_dir, record, descriptor)
    if tracker is None:
        return None
    root = capsule_path(work_dir, record["id"], record["publication_version"])
    ref = descriptor["prediction_lineage"]
    lineage = read_prediction_lineage(
        (root / MAP).read_bytes(),
        sidecar_sha256=ref["sha256"],
        capsule_file_sha256=ref["sha256"],
    )
    return CommittedPredictionOrigins(
        lineage, MappingProxyType(tracker.creation), MappingProxyType(tracker.current)
    )


def read_prediction_evidence(
    work_dir: Path,
    record: dict[str, Any],
    descriptor: dict[str, Any],
    *,
    import_depth: int = 0,
) -> GrowthPredictionOrigins | None:
    """Validate the focused extension after the existing inventory/seal checks."""
    ref = descriptor.get("prediction_lineage")
    require(
        record.get("prediction_lineage") == ref,
        "Prediction reference differs from committed root.",
    )
    if ref is None:
        return None
    require(
        set(ref) == {"contract", "path", "sha256", "evidence_path", "evidence_sha256"}
        and ref["contract"] == LINEAGE_CONTRACT
        and ref["path"] == MAP
        and ref["evidence_path"] == EVIDENCE,
        "Malformed prediction reference.",
    )
    root = capsule_path(work_dir, record["id"], record["publication_version"])
    inventory = {entry["path"]: entry["sha256"] for entry in descriptor["files"]}
    require(
        inventory.get(EVIDENCE)
        == ref["evidence_sha256"]
        == file_digest(root / EVIDENCE),
        "Prediction evidence binding differs.",
    )
    lineage = read_prediction_lineage(
        (root / MAP).read_bytes(),
        sidecar_sha256=ref["sha256"],
        capsule_file_sha256=inventory[MAP],
    )
    evidence = read_object(root / EVIDENCE)
    require(
        set(evidence)
        == {"contract", "creation", "estimates", "events", "patches", "accepted_patch"}
        | ({"ema_alpha"} if "ema_alpha" in evidence else set())
        | ({"imported_source"} if "imported_source" in evidence else set())
        and evidence["contract"] == LINEAGE_CONTRACT,
        "Malformed prediction evidence.",
    )
    tracker = GrowthPredictionOrigins(
        generation=record["generation"] + 1,
        ema_alpha=evidence.get("ema_alpha"),
        parent_checkpoint=lineage.checkpoint_sha256,
        creation=evidence["creation"],
        evidence=evidence["events"],
    )
    if tracker.ema_alpha is not None:
        from .prediction_ema import finite

        require(
            finite(tracker.ema_alpha) and 0 < tracker.ema_alpha < 1,
            "Invalid immutable EMA coefficient.",
        )
        require(
            read_object(root / "bootstrap_config.json")["runtime"][
                "reevaluation_blend_alpha"
            ]
            == tracker.ema_alpha,
            "EMA evidence coefficient differs from frozen configuration.",
        )
    for sha, path in evidence["patches"].items():
        require(
            path == f"prediction_patches/{sha}.json" and inventory.get(path) == sha,
            "Unsealed prediction patch.",
        )
        data = inside(root, path).read_bytes()
        require(
            file_digest(inside(root, path)) == sha, "Prediction patch bytes changed."
        )
        tracker.patch_bytes[sha] = data
    from .bootstrap_paths import MorpionBootstrapPaths
    from .generation_publication_io import (
        publication_records,
        read_committed_descriptor,
    )
    from .run_state import load_bootstrap_run_state

    paths = MorpionBootstrapPaths.from_work_dir(work_dir)
    committed = (
        load_bootstrap_run_state(paths.run_state_path)
        if paths.run_state_path.exists()
        else None
    )
    records = [] if committed is None else publication_records(committed.metadata)
    sources = [(record, descriptor)]
    sources.extend(
        (previous, read_committed_descriptor(work_dir, previous))
        for previous in records
        if previous["generation"] < record["generation"]
    )
    model_pins: dict[str, Path] = {}
    for source_record, source_descriptor in sources:
        source_root = capsule_path(
            work_dir, source_record["id"], source_record["publication_version"]
        )
        for pin in source_descriptor["model_pins"]:
            model_pins.setdefault(pin["sha256"], inside(source_root, pin["path"]))
    qualified = set()
    imported = None
    if "imported_source" in evidence:
        imported = read_imported_origins(
            work_dir, evidence["imported_source"], depth=import_depth
        )
        tracker.imported_source = evidence["imported_source"]
        tracker.imported_origins = frozenset(
            origin.evidence_sha256 for origin in imported.current.values()
        )
    written_ids: dict[str, set[str]] = {}
    for sha, event in tracker.evidence.items():
        require(
            "live_source" not in event and "application" not in event,
            "Live prediction evidence requires its explicit recovery contract.",
        )
        origin = _origin(event)
        require(origin.evidence_sha256 == sha, "Fabricated prediction event digest.")
        if sha in tracker.imported_origins:
            assert imported is not None
            require(
                event == imported.evidence[sha],
                "Imported prediction event was rewritten.",
            )
            # The ancestor reader authenticated this list; this branch skips the
            # local event checks below but still needs event-specific membership.
            written_ids[sha] = set(event["written"])
            qualified.add(origin)
            continue
        if tracker.ema_alpha is not None:
            inference = event.get("inference_sha256")
            require(
                isinstance(inference, str)
                and len(inference) == 64
                and all(c in "0123456789abcdef" for c in inference),
                "EMA write lacks its sealed inference identity.",
            )
            if origin.kind == "ema_patch_v1":
                require(
                    event["blend"]["models"].get(origin.evaluator_sha256) == inference,
                    "EMA write and observation inference identities differ.",
                )
        require(
            event["producer"]["identity"]["evaluator"] == origin.evaluator_sha256,
            "Prediction event model differs from producer.",
        )
        require(
            origin.evaluator_sha256 in model_pins
            and artifact_digest(model_pins[origin.evaluator_sha256])
            == origin.evaluator_sha256,
            "Prediction origin has no authentic retained model pin.",
        )
        require(
            isinstance(event["generation"], int)
            and not isinstance(event["generation"], bool)
            and 1 <= event["generation"] <= record["generation"],
            "Invalid write-event generation.",
        )
        parent_sources = [
            source_record
            for source_record, _ in sources
            if source_record["generation"] == event["generation"] - 1
        ]
        parent_digest = (
            None
            if event["generation"] == 1
            else (
                parent_sources[0]["scientific_identity"]["checkpoint_sha256"]
                if len(parent_sources) == 1
                else "missing"
            )
        )
        require(
            event["parent_checkpoint"] == parent_digest,
            "Write event has a different parent checkpoint.",
        )
        event_sources = [
            source
            for source_record, source in sources
            if source_record["generation"] == event["generation"]
        ]
        require(
            len(event_sources) == 1
            and event["producer"]
            == event_sources[0]["scientific_identity"]["producer"],
            "Prediction event producer differs from its committed write boundary.",
        )
        written = event["written"]
        require(isinstance(written, list), "Invalid observed write IDs.")
        written_ids[sha] = set(written)
        require(
            len(written) == len(written_ids[sha])
            and all(
                isinstance(node, str) and node in tracker.creation for node in written
            ),
            "Invalid observed write IDs.",
        )
        if origin.kind in {"accepted_patch", "ema_patch_v1"}:
            from .checkpoint_patch_receipts import CheckpointPatchReceipt, PendingPatch
            from .pipeline_artifacts import load_reevaluation_patch

            receipt = CheckpointPatchReceipt(**event["receipt"])
            if origin.kind == "ema_patch_v1":
                require(
                    receipt.blend_alpha == tracker.ema_alpha,
                    "EMA receipt coefficient differs from genesis.",
                )
            disposition = PatchDisposition(**{
                key: tuple(value) for key, value in event["disposition"].items()
            })
            path = inside(root, evidence["patches"][receipt.content_sha256])
            pending = PendingPatch(
                load_reevaluation_patch(path), receipt.content_sha256
            )
            disposition.validate_receipt(pending, receipt, origin, event.get("blend"))
            if origin.kind == "ema_patch_v1":
                require(
                    event["blend"]["parent_checkpoint"] == event["parent_checkpoint"],
                    "EMA predecessor checkpoint differs.",
                )
            require(
                written_ids[sha] == set(disposition.applied),
                "Proposed IDs differ from actual applied IDs.",
            )
        else:
            require(
                origin.kind in {"genesis", "growth_birth", "full_refresh"},
                "Unknown native write event.",
            )
            if origin.kind != "full_refresh":
                require(
                    all(
                        tracker.creation[node] == event["generation"]
                        for node in written
                    ),
                    "Birth evidence describes an existing node.",
                )
        qualified.add(origin)
    accepted = evidence["accepted_patch"]
    if accepted is not None:
        from .checkpoint_patch_receipts import (
            CheckpointPatchReceipt,
            PendingPatch,
            receipt_ledger,
        )
        from .pipeline_artifacts import load_reevaluation_patch

        receipt = CheckpointPatchReceipt(**accepted["receipt"])
        require(
            receipt.blend_alpha == (tracker.ema_alpha or 1.0),
            "Accepted coefficient differs from genesis.",
        )
        disposition = PatchDisposition(**{
            key: tuple(value) for key, value in accepted["disposition"].items()
        })
        pending = PendingPatch(
            load_reevaluation_patch(
                inside(root, evidence["patches"][receipt.content_sha256])
            ),
            receipt.content_sha256,
        )
        producer = descriptor["scientific_identity"]["producer"]
        blend = _accepted_blend(accepted, tracker.evidence)
        origin = PredictionOrigin(
            "accepted_patch" if receipt.blend_alpha == 1.0 else "ema_patch_v1",
            receipt.model_sha256,
            object_digest(producer),
            producer["identity"]["config_sha256"],
            tracker.native_recipe(),
            disposition.evidence_sha256(receipt, blend),
        )
        disposition.validate_receipt(pending, receipt, origin, blend)
        require(
            receipt.checkpoint_path == record["checkpoint_path"]
            and receipt.checkpoint_sha256 == lineage.checkpoint_sha256
            and receipt.committed_generation == record["generation"],
            "Prediction disposition is not bound to this checkpoint commit.",
        )
        if committed is not None and any(r["id"] == record["id"] for r in records):
            require(
                receipt_ledger(committed).get(receipt.patch_id) == receipt,
                "Sealed disposition differs from the accepted receipt ledger.",
            )
    # The sealed current map is not its own origin qualification: every assignment
    # must occur in its separately bound actual-write disposition/event.
    require(
        isinstance(evidence["estimates"], list)
        and all(isinstance(node, str) for node in evidence["estimates"])
        and len(evidence["estimates"]) == len(set(evidence["estimates"])),
        "Malformed current estimate inventory.",
    )
    estimates = frozenset(evidence["estimates"])
    from .generation_publication_io import RETIRED_PAYLOAD_KEY

    direct_values: dict[str, Any] = {}
    if RETIRED_PAYLOAD_KEY not in record:
        creation, actual_estimates = _snapshot_inventory(
            inside(work_dir, record["tree_snapshot_path"]),
            direct_values=direct_values,
        )
        require(
            creation == tracker.creation and actual_estimates == estimates,
            "Prediction evidence differs from the actual scientific inventory.",
        )
    lineage.validate(
        checkpoint_sha256=record["scientific_identity"]["checkpoint_sha256"],
        creation_generations=tracker.creation,
        estimate_node_ids=estimates,
        qualified_origins=frozenset(qualified),
    )
    tracker.current = resolve(lineage, tracker.creation, estimates)
    tracker.source_values = direct_values
    if imported is not None:
        for node, origin in tracker.current.items():
            if origin.evidence_sha256 in tracker.imported_origins:
                require(
                    imported.current.get(node) == origin
                    and (
                        RETIRED_PAYLOAD_KEY in record
                        or direct_values.get(node) == imported.source_values.get(node)
                    ),
                    "Imported node origin/value differs from its committed predecessor.",
                )
    if RETIRED_PAYLOAD_KEY not in record and tracker.ema_alpha is not None:
        _validate_current_blends(tracker, direct_values)
    _validate_written_membership(
        tracker,
        written_ids,
        "Node origin was fabricated from a proposed or unrelated write.",
    )
    return tracker


def _validate_current_blends(
    tracker: GrowthPredictionOrigins, values: dict[str, Any]
) -> None:
    """Verify serialized arithmetic against the actual current direct slots."""
    for node, origin in tracker.current.items():
        if origin.kind == "ema_patch_v1":
            entry = tracker.evidence[origin.evidence_sha256]["blend"]["updates"].get(
                node
            )
            require(
                entry is not None and values.get(node) == entry["value"],
                "EMA evidence differs from checkpoint direct value.",
            )


def restore_prediction_origins(checkpoint: Path) -> GrowthPredictionOrigins | None:
    """Restore only from an existing committed capsule, never a loose sidecar."""
    from .bootstrap_paths import MorpionBootstrapPaths
    from .generation_publication_io import locate_capsule, publication_records
    from .run_state import load_bootstrap_run_state

    location = locate_capsule(checkpoint)
    if location is None or location[2] != 3:
        return None
    work_dir, identifier, _ = location
    paths = MorpionBootstrapPaths.from_work_dir(work_dir)
    state = load_bootstrap_run_state(paths.run_state_path)
    records = publication_records(state.metadata)
    require(
        identifier == records[-1]["id"],
        "Prediction restore requires the committed head.",
    )
    require(
        inside(work_dir, records[-1]["checkpoint_path"]) == checkpoint,
        "Prediction restore checkpoint differs.",
    )
    from .generation_publication_io import validate_capsule

    descriptor = validate_capsule(work_dir, records[-1])
    return read_prediction_evidence(work_dir, records[-1], descriptor)


def read_imported_origins(
    work_dir: Path, reference: dict[str, Any], *, depth: int = 0
) -> GrowthPredictionOrigins:
    """Qualify a bounded ancestor through the same immutable origin reader."""
    from .fork_upgrade import imported_source

    source, head, descriptor = imported_source(work_dir, reference, depth=depth)
    tracker = read_prediction_evidence(source, head, descriptor, import_depth=depth + 1)
    require(tracker is not None, "Missing committed prediction-origin proof.")
    assert tracker is not None
    return tracker


def prepare_imported_origins(root: Path, checkpoint: Path) -> GrowthPredictionOrigins:
    """Rebase local creation coordinates while retaining each original write event."""
    from .fork_origin import KEY
    from .fork_upgrade import transition
    from .lifecycle_metadata import Metadata

    config = read_object(root / "bootstrap_config.json")
    reference = config["metadata"][KEY]
    origin = read_object(root / reference["path"])
    source_state = read_object(root / "genesis/fork/evidence/run_state.json")
    from .generation_publication_io import publication_records

    head = publication_records(source_state["metadata"])[-1]
    from .recipe_transition import CONTRACT as RECIPE_CONTRACT

    if origin["upgrade"]["contract"] == RECIPE_CONTRACT:
        from .recipe_transition import verify_installed_transition, verify_transition

        verify_installed_transition(root, origin, head)
        verify_transition(root, origin, head, checkpoint=checkpoint)
    else:
        require(
            transition(head, Metadata()) == origin["upgrade"],
            "Installed upgrade target differs from the reviewed transition.",
        )
        require(
            artifact_digest(checkpoint)
            == head["scientific_identity"]["checkpoint_sha256"],
            "Imported tree differs from the prediction-origin checkpoint.",
        )
        require(
            origin["upgrade"]["scientific_recipe"] == "inherit_exactly",
            "Prediction import cannot change the scientific recipe.",
        )
    tracker = read_imported_origins(root, reference)
    tracker.generation = 1
    tracker.creation = {node: 1 for node in tracker.creation}
    tracker.imported_origins = frozenset(
        o.evidence_sha256 for o in tracker.current.values()
    )
    tracker.imported_source = reference
    return tracker
