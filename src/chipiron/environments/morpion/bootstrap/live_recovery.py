"""Authenticate a declared hourly recovery closure and original remaining credit.

Only run_state.json is recovery authority. The caller owns Growth, has fenced all
old participants, and supplies domain validation of COMPLETE scientific state.
File hashes alone do not prove graph/model/Adam/queue/RNG coherence. Native cut
helpers below share the actual domain readers; they never publish a recovery
root, restore one participant in isolation or repair managed credit.
"""

import json
import os
import shutil
import time
import uuid
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.observation import count, observed, phase

from . import live_prediction_origins, live_source, worker_result_io
from .config import bootstrap_config_sha256, load_bootstrap_config
from .continuous_contract import Ref, Source
from .continuous_publication import reference
from .derived.provenance import atomic_json, inside
from .generation_publication_io import (
    artifact_digest,
    artifact_stat_identity,
    capsule_path,
    object_digest,
    publication_records,
    read_committed_descriptor,
    read_object,
    require,
    sync_artifact,
    sync_directory,
)
from .worker_result_io import (
    DATASET_NAMESPACE,
    TRAINING_NAMESPACE,
    attempt_directory,
    read_proposal,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from .bootstrap_paths import MorpionBootstrapPaths
    from .prediction_origin_tracking import GrowthPredictionOrigins
    from .run_state import MorpionBootstrapRunState
    from .runtime.runner import AnemoneMorpionSearchRunner

KEY = live_source.KEY
CUT = worker_result_io.CUT
ORIGINS = worker_result_io.ORIGINS
_check_declared_closure = worker_result_io.check_declared_closure
_scientific_identity = worker_result_io.scientific_identity


@observed("checkpoint.closure_validation")
def validate_recovery_closure(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    *,
    validate_scientific: Callable[[MorpionBootstrapRunState], None],
) -> None:
    """Authenticate a prepared cut before C synchronizes and commits its root.

    C builds the inline closure using existing ``continuous_publication.reference``
    over the COMPLETE materialized dependency set. This function never discovers
    that set, writes a manifest, commits authority or requires an inactive session.
    Caller holds the frozen barrier and immutable artifact ownership through commit.
    """
    identity = object_digest(asdict(state))
    fences = _check_declared_closure(paths, state)
    validate_scientific(state)
    require(
        object_digest(asdict(state)) == identity,
        "Scientific validator mutated selected recovery state.",
    )
    require(
        all(artifact_stat_identity(path) == before for path, before in fences.items()),
        "Recovery dependency changed during validation.",
    )


@observed("checkpoint.mutable_inventory")
def _mutable_paths(paths: MorpionBootstrapPaths) -> list[Path]:
    """Collect the bounded existing mailbox, cursor and advisory projections."""
    from . import reevaluation_queue

    spool = reevaluation_queue.directory(paths)
    require(not spool.is_symlink(), "Symlinked recovery spool.")
    return sorted({
        *(spool.glob("*.json") if spool.exists() else ()),
        *paths.pipeline_dir.glob("generation_[0-9]*/dataset_claim.json"),
        *paths.pipeline_dir.glob("generation_[0-9]*/training_claim.json"),
        *(
            path
            for path in (
                paths.pipeline_reevaluation_patch_path,
                paths.pipeline_reevaluation_cursor_path,
                paths.pipeline_training_cursor_path,
                paths.pipeline_active_model_path,
            )
            if path.exists() or path.is_symlink()
        ),
    })


def _retired_input_files(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> set[str]:
    """Authenticate existing disposal proofs without forgetting checkpoint donors."""
    from .continuous_contract import ControlRecord, ReadyRecord, Retirement
    from .continuous_publication import load_frame, prepared_roots, read_record

    records = [
        record
        for record in state.metadata[KEY].get("sources", [])
        if "continuous_retirement" in record
    ]
    if not records:
        return set()
    context = load_frame(paths, state).context
    roots = prepared_roots(paths, state)
    result: set[str] = set()
    for record in records:
        proof = read_record(
            paths, Ref.from_metadata(record["continuous_retirement"]), context
        )
        ready_ref = Ref.from_metadata(record["continuous_ready"])
        ready = read_record(paths, ready_ref, context)
        require(
            isinstance(proof, ControlRecord)
            and isinstance(proof.payload, Retirement)
            and isinstance(ready, ReadyRecord)
            and proof.payload.ready == ready_ref
            and ready.payload.accepted_dataset.to_metadata()
            == record["accepted_dataset"]
            and ready.payload.source.to_metadata() == record["source"]
            and ready.payload.accepted_dataset.descriptor_sha256 not in roots,
            "Recovery retirement has no unrooted accepted Dataset/Ready.",
        )
        assert isinstance(proof, ControlRecord) and isinstance(
            proof.payload, Retirement
        )
        assert isinstance(ready, ReadyRecord)
        files = dict(ready.payload.files)
        require(
            set(proof.payload.files)
            == {
                ready.payload.rows.path,
                files["flat.pt"].path,
                files["relational.pt"].path,
            },
            "Recovery retirement names files outside its disposable Ready inputs.",
        )
        result.update(proof.payload.files)
    return result


@observed("checkpoint.dependencies")
def _runtime_dependencies(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    *,
    recovering: bool = False,
) -> tuple[dict[str, Ref], dict[str, Path]]:
    """Derive dependencies from actual authority and existing domain readers.

    This is deliberately a cut/cold operation. It follows immutable Ref/proposal
    links and verifies current candidate continuation through the existing reader;
    it is never called for an ordinary logical acceptance.

    Hot callers own the frozen all-participant barrier and tree/publication locks.
    Only within that invocation may an unchanged file reuse its first full hash
    or Training borrow the same fully validated accepted Dataset identity.
    Cold restoration retains independent full reads, without that ownership premise.
    """
    from . import continuous_publication as continuous
    from . import dataset_publication, training_publication
    from .record_archive import NAMESPACE, read_record_witness

    state_identity = None if recovering else object_digest(asdict(state))
    config = load_bootstrap_config(paths.bootstrap_config_path)
    require(
        bootstrap_config_sha256(config) == state.metadata["bootstrap_config_hash"],
        "Recovery scientific configuration changed.",
    )
    require(state.metadata.get(KEY, {}).get("mode") == "live", "Not live science.")
    retired = _retired_input_files(paths, state)
    refs: dict[str, Ref] = {}
    models: dict[str, Path] = {}
    visited: set[str] = set()
    verified: dict[Path, Ref] = {}
    fences: dict[Path, dict[str, tuple[int, ...]]] = {}

    def checked_reference(path: Path) -> Ref:
        if recovering:
            return reference(paths, path)
        checked = inside(paths.work_dir, paths.relative_to_work_dir(path))
        if checked not in fences:
            # Keep the original pre-hash identity, including on the first read.
            fences[checked] = artifact_stat_identity(checked)
        if checked not in verified:
            verified[checked] = reference(paths, checked)
        require(
            artifact_stat_identity(checked) == fences[checked],
            "Recovery dependency changed during inventory.",
        )
        return verified[checked]

    def add(path: Path) -> None:
        checked = inside(paths.work_dir, paths.relative_to_work_dir(path))
        if not recovering and checked not in fences:
            # Fence directory membership before hashing any of its children.
            fences[checked] = artifact_stat_identity(checked)
        files = sorted(checked.rglob("*")) if checked.is_dir() else [checked]
        count("inventory.entries", len(files))
        for item in files:
            require(not item.is_symlink(), "Symlinked recovery dependency.")
            if item.is_file():
                ref = checked_reference(item)
                require(refs.get(ref.path, ref) == ref, "Recovery dependency changed.")
                refs[ref.path] = ref

    def visit(value: Any, context: str = "") -> None:
        if isinstance(value, list):
            for item in value:
                visit(item, context)
            return
        if not isinstance(value, dict):
            return
        if set(value) == {"path", "sha256", "bytes"}:
            ref = Ref.from_metadata(value)
            if ref.path in retired:
                # Historical Ready proofs remain authentic without their disposable
                # rows/tensors. Previously committed closure pins are kept below.
                return
            target = inside(paths.work_dir, ref.path)
            require(checked_reference(target) == ref, "Recovery input Ref changed.")
            add(target)
            if (
                ref.path not in visited
                and target.suffix == ".json"
                and ref.bytes <= 2**20
            ):
                visited.add(ref.path)
                # Compact rows may be JSONL. Only immutable metadata objects
                # contain further references; native graph files are never parsed.
                try:
                    body = json.loads(target.read_bytes())
                except json.JSONDecodeError:
                    return
                visit(body, context)
            return
        if set(value) == {"attempt_id", "descriptor_sha256"}:
            require(
                "training" in context or "dataset" in context,
                "Unclassified accepted worker dependency.",
            )
            role = next(
                part
                for part in reversed(context.split("/"))
                if part
                in {"training", "dataset", "accepted_training", "accepted_dataset"}
            )
            namespace = TRAINING_NAMESPACE if "training" in role else DATASET_NAMESPACE
            directory = attempt_directory(
                paths, value["attempt_id"], namespace=namespace
            )
            proposal = read_proposal(paths, value, namespace=namespace)
            add(directory)
            key = namespace + "/" + value["attempt_id"]
            if key not in visited:
                visited.add(key)
                visit(proposal, context)
            return
        if "path" in value and "sha256" in value and isinstance(value["path"], str):
            target = paths.work_dir / value["path"]
            if target.exists() or target.is_symlink():
                target = inside(paths.work_dir, value["path"])
                require(
                    artifact_digest(target) == value["sha256"],
                    "Recovery model/input changed.",
                )
                add(target)
                if target.is_dir():
                    models[value["sha256"]] = target
            else:
                require(value["sha256"] in models, "Missing recovery model dependency.")
        for key, item in value.items():
            visit(item, context + "/" + key)

    add(paths.bootstrap_config_path)
    from .live_continuation_origin import KEY as CONTINUATION
    from .live_continuation_origin import MANAGED, read_origin

    origin = read_origin(paths, state)
    if origin is not None:
        add(inside(paths.work_dir, state.metadata[MANAGED][CONTINUATION]["path"]))
        for evidence in origin["evidence"]:
            add(inside(paths.work_dir, evidence["path"]))
    for name in (
        state.latest_runtime_checkpoint_path,
        state.latest_tree_snapshot_path,
        state.latest_rows_path,
        *(state.latest_model_bundle_paths or {}).values(),
    ):
        if name is not None:
            add(inside(paths.work_dir, name))
    # Native lazy states can still reference their original committed donor.
    # Keep it and historical model pins in place, rather than copying graph data.
    records = publication_records(state.metadata)
    for record in records:
        descriptor = read_committed_descriptor(paths.work_dir, record)
        capsule = capsule_path(
            paths.work_dir, record["id"], record["publication_version"]
        )
        if record is records[-1]:
            add(capsule)
        for pin in descriptor.get("model_pins", []):
            target = inside(capsule, pin["path"])
            require(
                artifact_digest(target) == pin["sha256"], "Inherited model pin changed."
            )
            add(target)
            models[pin["sha256"]] = target
    for record in state.metadata[KEY].get("sources", []):
        source = Source.from_metadata(record["source"])
        descriptor = live_source.read_source(paths, state, source)
        # Physical model locations are explicit proof inputs; model.path remains
        # the historical scientific identity even if its donor was relocated.
        for ref in descriptor["inputs"].values():
            visit(ref, "source/inputs")
        visit(descriptor, "source")
        visit(record, "source")
        dataset_identity_json = None
        if "accepted_dataset" in record:
            identity = dataset_publication.accepted_dataset_identity(
                paths, state, source.generation
            )
            if not recovering:
                # All source/result files above are already in this inventory's
                # fences. Keep a value, never an alias into mutable run metadata.
                dataset_identity_json = json.dumps(identity, sort_keys=True)
        if "accepted_training" in record:
            if dataset_identity_json is None:
                training_publication.accepted_selected_model(
                    paths, state, source.generation
                )
            else:
                # Private frozen-inventory bridge; public readers fully revalidate.
                # pylint: disable-next=protected-access
                training_publication._accepted_selected_model(
                    paths,
                    state,
                    source.generation,
                    dataset_identity_json=dataset_identity_json,
                )
    if continuous.enabled(state):
        frame = continuous.load_frame(paths, state)
        for ref, slot_record in continuous.slot_records(paths, frame).items():
            visit(ref.to_metadata(), "continuous")
            visit(slot_record.to_metadata(), "continuous")
    from .prepared_dataset_storage import entries

    # Promotion still borrows a consumed Ready through this operational binding.
    # The immutable Ready proof names its tensors, but not this descriptor itself.
    for prepared in entries(state).values():
        if prepared.get("ready") is not None:
            visit(prepared["ready"], "dataset/prepared")
    parents = training_publication.latest_candidate_parents(
        paths, state, list(config.evaluators.evaluators)
    )
    for parent in parents.values():
        if parent is not None:
            visit(parent, "candidate/training")
    archive = paths.work_dir / NAMESPACE
    if archive.exists():
        declared = {item["path"] for item in state.metadata[KEY].get("closure", [])}
        for path in sorted(archive.glob("*.json")):
            if recovering and paths.relative_to_work_dir(path) not in declared:
                # Immediate records survive progress rolled back to this cut.
                continue
            body = read_object(path)
            read_record_witness(path, run_id=body["record"]["run_id"])
            add(path)
    # Previous cuts remain immutable donors for already retained lazy graph
    # objects and authenticated predecessor checkpoint identities.
    for value in state.metadata[KEY].get("closure", []):
        ref = Ref.from_metadata(value)
        target = inside(paths.work_dir, ref.path)
        require(checked_reference(target) == ref, "Previous cut dependency changed.")
        add(target)
    for path, before in fences.items():
        checked = inside(paths.work_dir, paths.relative_to_work_dir(path))
        require(
            artifact_stat_identity(checked) == before,
            "Recovery dependency changed during inventory.",
        )
    require(
        state_identity is None or object_digest(asdict(state)) == state_identity,
        "Recovery state changed during inventory.",
    )
    return refs, models


@observed("checkpoint.source_bindings")
def _source_bindings(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    values: dict[str, Any],
) -> dict[str, Any]:
    """Authenticate each observation scope against its actual accepted Source."""
    for digest, binding in values.items():
        context = binding["live_source"]
        source = Source.from_metadata(context["source"])
        live_source.read_source(paths, state, source)
        accepted = live_source.record_at(state, binding["generation"])
        descriptor = live_source.read_source(
            paths, state, Source.from_metadata(accepted["source"])
        )
        require(
            digest == object_digest(context)
            and isinstance(context["incarnation"], str)
            and bool(context["incarnation"])
            and binding["generation"] == source.generation + 1 <= state.generation
            and context["incarnation"] == descriptor["incarnation"]
            and binding["producer"]["identity"] == descriptor["producer"],
            "Recovery observation scope differs from accepted source/producer.",
        )
    return values


@observed("checkpoint.prepare")
def prepare_runtime_cut(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    runner: AnemoneMorpionSearchRunner,
    tracker: GrowthPredictionOrigins,
) -> MorpionBootstrapRunState:
    """Save one complete native cut; caller alone commits its recovery root.

    Caller owns the frozen all-participant barrier, tree and publication locks.
    Immutable models, consumer inputs and original lazy-state donors stay in
    place. Only bounded mutable operational files are copied. Source-owned
    compact inputs already serve consumers, so no additional full export is
    needed merely to make the native graph recoverable.
    """
    from . import reevaluation_queue
    from .continuous_resources import require_reader_disk_headroom

    require_reader_disk_headroom(state=state)
    require(
        tracker.generation == state.generation + 1
        and runner.prediction_origins() is tracker,
        "Cut runtime/origin logical generation differs from accepted science.",
    )
    refs, models = _runtime_dependencies(paths, state)
    require(tracker.model_sha256 in models, "Cut has no actual incumbent model pin.")
    _source_bindings(paths, state, tracker.live_bindings)
    if reevaluation_queue.policy(state) is not None:
        reevaluation_queue.plan(paths, state)
    directory = paths.pipeline_dir / KEY / "cuts" / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint = directory / "checkpoint"
    with phase("checkpoint.graph_save"):
        runner.save_checkpoint(checkpoint)
    origins = live_prediction_origins.bind_checkpoint(
        tracker, runner.scientific_runtime(), checkpoint
    )
    mutable = []
    for index, original in enumerate(_mutable_paths(paths)):
        before = reference(paths, original)
        target = directory / "operational" / f"{index:04d}.json"
        target.parent.mkdir(exist_ok=True)
        with target.open("xb") as output, original.open("rb") as source:
            shutil.copyfileobj(source, output)
            count("copy.logical_bytes", output.tell())
            output.flush()
            os.fsync(output.fileno())
        require(
            reference(paths, original) == before,
            "Operational input changed during cut.",
        )
        require(
            reference(paths, target).sha256 == before.sha256,
            "Operational snapshot differs.",
        )
        mutable.append({
            "original": before.to_metadata(),
            "saved": reference(paths, target).to_metadata(),
        })
    sidecar = directory / ORIGINS
    atomic_json(
        sidecar,
        {
            "contract": CUT,
            "scientific_sha256": _scientific_identity(state),
            "origins": origins,
            "mutable": mutable,
        },
    )
    sync_artifact(directory, paths.work_dir)
    for item in sorted(directory.rglob("*")):
        if item.is_file():
            ref = reference(paths, item)
            refs[ref.path] = ref
    result = replace(
        state,
        latest_runtime_checkpoint_path=paths.relative_to_work_dir(checkpoint),
        tree_size_at_last_save=len(tracker.creation),
        last_save_unix_s=time.time(),
        metadata={
            **state.metadata,
            KEY: {
                **state.metadata[KEY],
                "closure": [refs[name].to_metadata() for name in sorted(refs)],
            },
        },
    )
    _check_declared_closure(paths, result)
    return result


@observed("checkpoint.validate")
def validate_runtime_cut(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    runner: AnemoneMorpionSearchRunner,
    tracker: GrowthPredictionOrigins,
) -> None:
    """Verify the frozen saved graph binding without constructing a second graph.

    Native cold restoration remains independent recovery acceptance. The hot cut
    rechecks its exact bytes, all semantic dependencies and unchanged observed RAM.
    """
    _check_declared_closure(paths, state)
    assert state.latest_runtime_checkpoint_path is not None
    checkpoint = inside(paths.work_dir, state.latest_runtime_checkpoint_path)
    sidecar = read_object(checkpoint.parent / ORIGINS)
    require(
        sidecar["contract"] == CUT
        and sidecar["scientific_sha256"] == _scientific_identity(state)
        # Native dispositions use tuples; the authenticated JSON wire uses
        # arrays. Compare complete canonical payloads, retaining every field.
        and object_digest(sidecar["origins"])
        == object_digest(
            live_prediction_origins.bind_checkpoint(
                tracker, runner.scientific_runtime(), checkpoint
            )
        ),
        "Frozen checkpoint bytes or scientific observations changed before commit.",
    )
    refs, _models = _runtime_dependencies(paths, state)
    declared = {Ref.from_metadata(item) for item in state.metadata[KEY]["closure"]}
    require(set(refs.values()) <= declared, "Cut omitted a semantic dependency.")


def _restore_operational(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    mutable: list[dict[str, Any]],
) -> None:
    """Retain post-cut bytes by identity before restoring exact bounded spool.

    Caller has fenced all old participants. Hard-link preservation is no-replace;
    a repeated recovery verifies existing retained bytes and never renews credit.
    The independent immediate record archive is never moved or rolled back.
    """
    expected: dict[str, Ref] = {}
    saved: dict[str, Ref] = {}
    fixed = {
        paths.pipeline_reevaluation_patch_path,
        paths.pipeline_reevaluation_cursor_path,
        paths.pipeline_training_cursor_path,
        paths.pipeline_active_model_path,
    }
    from . import reevaluation_queue

    for item in mutable:
        original, snapshot = (
            Ref.from_metadata(item["original"]),
            Ref.from_metadata(item["saved"]),
        )
        target = paths.work_dir / original.path
        require(
            target in fixed
            or (
                target.parent == reevaluation_queue.directory(paths)
                and target.suffix == ".json"
            )
            or (
                target.parent.parent == paths.pipeline_dir
                and target.parent.name.startswith("generation_")
                and target.parent.name.removeprefix("generation_").isdecimal()
                and target.name in {"dataset_claim.json", "training_claim.json"}
            ),
            "Cut contains an unrelated mutable recovery path.",
        )
        require(original.path not in expected, "Duplicate operational cut dependency.")
        require(
            original.sha256 == snapshot.sha256
            and original.bytes == snapshot.bytes
            and reference(paths, inside(paths.work_dir, snapshot.path)) == snapshot,
            "Operational cut snapshot changed.",
        )
        expected[original.path], saved[original.path] = original, snapshot
    incarnation = state.metadata[KEY]["incarnation"]
    require(
        isinstance(incarnation, str)
        and bool(incarnation)
        and all(character.isalnum() or character in "-_" for character in incarnation),
        "Unsafe cut incarnation.",
    )
    retained = paths.pipeline_dir / KEY / "retained-recovery" / incarnation
    for current in _mutable_paths(paths):
        ref = reference(paths, current)
        if expected.get(ref.path) == ref:
            continue
        target = retained / ref.sha256 / ref.path
        require(
            not any(parent.is_symlink() for parent in (target, *target.parents)),
            "Symlinked retained recovery path.",
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        require(not target.is_symlink(), "Symlinked retained recovery file.")
        if target.exists():
            require(
                reference(paths, target).sha256 == ref.sha256,
                "Uncertain retained recovery bytes.",
            )
        else:
            os.link(current, target, follow_symlinks=False)
            sync_artifact(target, paths.work_dir)
        require(
            reference(paths, current) == ref,
            "Operational input changed during recovery.",
        )
        current.unlink()
        sync_directory(current.parent)
    for name, ref in expected.items():
        target = paths.work_dir / name
        if target.exists():
            require(
                reference(paths, target) == ref, "Uncertain restored operational input."
            )
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        source = inside(paths.work_dir, saved[name].path)
        with target.open("xb") as output, source.open("rb") as stream:
            shutil.copyfileobj(stream, output)
            output.flush()
            os.fsync(output.fileno())
        sync_directory(target.parent)
        require(reference(paths, target) == ref, "Restored operational bytes differ.")
    if reevaluation_queue.policy(state) is not None:
        reevaluation_queue.plan(paths, state)


def restore_runtime_cut(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    runner: AnemoneMorpionSearchRunner,
    *,
    inherited: GrowthPredictionOrigins,
) -> GrowthPredictionOrigins:
    """Restore the selected complete cut after whole-incarnation fencing.

    ``inherited`` is the already authenticated original durable-origin donor,
    retained by the caller's lifetime pins. This helper never invents historical
    evidence, saves run_state, repairs managed accounting or activates a model.
    """
    from .control import (
        BOOTSTRAP_EFFECTIVE_RUNTIME_METADATA_KEY,
        MorpionBootstrapEffectiveRuntimeConfig,
    )

    fences = _check_declared_closure(paths, state)
    require(state.latest_runtime_checkpoint_path is not None, "Missing cut checkpoint.")
    assert state.latest_runtime_checkpoint_path is not None
    checkpoint = inside(paths.work_dir, state.latest_runtime_checkpoint_path)
    sidecar_path = inside(
        paths.work_dir, paths.relative_to_work_dir(checkpoint.parent / ORIGINS)
    )
    declared = {Ref.from_metadata(item).path for item in state.metadata[KEY]["closure"]}
    require(
        paths.relative_to_work_dir(sidecar_path) in declared,
        "Recovery closure omits the native origin sidecar.",
    )
    sidecar = read_object(sidecar_path)
    require(
        set(sidecar) == {"contract", "scientific_sha256", "origins", "mutable"}
        and sidecar["contract"] == CUT
        and sidecar["scientific_sha256"] == _scientific_identity(state),
        "Native cut differs from accepted scientific authority.",
    )
    refs, models = _runtime_dependencies(paths, state, recovering=True)
    require(set(refs) <= declared, "Recovery closure omits a semantic dependency.")
    payload = sidecar["origins"]
    latest = live_source.record_at(state, state.generation)
    current_source = live_source.read_source(
        paths, state, Source.from_metadata(latest["source"])
    )
    require(
        payload["model_sha256"] == current_source["model"]["sha256"],
        "Native cut incumbent differs from the accepted scientific source.",
    )
    require(
        all(
            Ref.from_metadata(item["saved"]).path in declared
            for item in sidecar["mutable"]
        ),
        "Recovery closure omits a saved operational dependency.",
    )
    require(
        all(
            payload["creation"].get(node) == generation
            for node, generation in inherited.creation.items()
        ),
        "Native cut changed an inherited node's creation generation.",
    )
    bindings = _source_bindings(paths, state, payload["sources"])
    model = models.get(payload["model_sha256"])
    require(model is not None, "Recovery has no authenticated incumbent model.")
    assert model is not None
    effective = MorpionBootstrapEffectiveRuntimeConfig(
        **state.metadata[BOOTSTRAP_EFFECTIVE_RUNTIME_METADATA_KEY]
    )
    from .prediction_ema import inference_identity

    def restore_origins(runtime: Any) -> GrowthPredictionOrigins:
        current_evaluator = getattr(runtime, "current_evaluator", None)
        evaluator = (
            current_evaluator()
            if callable(current_evaluator)
            else runtime.tree_manager.node_evaluator.master_state_value_evaluator
        )
        inference = (
            None
            if payload["ema_alpha"] is None
            else inference_identity(evaluator, model)
        )
        return live_prediction_origins.restore_checkpoint(
            payload,
            checkpoint,
            runtime,
            expected_generation=state.generation + 1,
            expected_model_sha256=payload["model_sha256"],
            expected_inference_sha256=inference,
            expected_creation=payload["creation"],
            source_bindings=bindings,
            model_pins=models,
            inherited=inherited,
        )

    runner.load_live_checkpoint(
        checkpoint,
        model,
        effective,
        checkpoint_sha256=artifact_digest(checkpoint),
        model_sha256=payload["model_sha256"],
        restore_origins=restore_origins,
    )
    try:
        require(
            all(
                artifact_stat_identity(path) == before
                for path, before in fences.items()
            ),
            "Recovery dependency changed during native restoration.",
        )
        _restore_operational(paths, state, sidecar["mutable"])
        restored = runner.prediction_origins()
        assert restored is not None
    except BaseException:
        runner.discard_uncommitted_runtime()
        raise
    return restored
