"""The existing native Growth owner accepts RAM; recovery is a separate barrier.

All scientific algorithms remain native. One tree owner admits and accepts each
bounded job under the ordinary publication lock, allowing consumers to progress
between those short boundaries. Any uncertain mutation fences the incarnation.
"""

import time
import uuid
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from chipiron.bootstrap.observation import count, event, observed, phase
from chipiron.environments.morpion.bootstrap.performance_trace import observed_job
from chipiron.environments.morpion.learning.mixed_source import LIVE_CONTEXT_FIELDS

from . import continuous_publication as continuous
from . import continuous_transitions as transitions
from . import live_prediction_origins, live_source, live_state, reevaluation_queue
from .checkpoint_patch_receipts import PendingPatch, observe_pending_patch
from .config import load_bootstrap_config
from .continuous_contract import (
    Comparison,
    ControlRecord,
    Source,
)
from .continuous_dataset import boundary
from .control import (
    effective_runtime_config_from_config_and_control,
    load_bootstrap_control,
)
from .derived.provenance import atomic_json, inside
from .generation_publication_io import (
    artifact_digest,
    capsule_lease,
    committed_evaluator,
    generation_read_pin,
    growth_receipt_ownership,
    growth_tree_ownership,
    locate_capsule,
    object_digest,
    publication_records,
    read_committed_descriptor,
    require,
    sync_artifact,
    sync_directory,
)
from .learning_schedule import wait_reason
from .live_inputs import prepare_native_dataset_input
from .performance import StageMeasurement, persist_stage_measurement
from .pipeline.growth_budget import (
    grow_runtime_batch,
    growth_batch_feedback,
    growth_budget_runtime_config,
)
from .pipeline.observability import (
    build_observability_metadata_for_dashboard,
    configure_linoo_selection_artifact_for_growth,
)
from .prediction_lineage import LiveApplication
from .promotion import resolve_owned, verified
from .record_archive import RecordArchive, RecordOrigin
from .reevaluation_patch_consumer import apply_pending_reevaluation_patch_to_runner
from .reevaluation_reader_source import prepare_live_nodes
from .reevaluation_transaction import (
    TRANSACTION_KEY,
    transaction_state,
    validate_proposal,
)
from .rollout_outcomes import validate_outcomes
from .runtime.rollout_resources import managed_rollout_resources
from .worker_result_io import file_reference, put_proof

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from pathlib import Path

    from .accepted_growth_runtime import AcceptedGrowthRuntime
    from .bootstrap_paths import MorpionBootstrapPaths
    from .launcher import MorpionBootstrapLauncherArgs
    from .prediction_origin_tracking import GrowthPredictionOrigins
    from .run_state import MorpionBootstrapRunState
    from .runtime.observations import NativeObservations
    from .runtime.runner import AnemoneMorpionSearchRunner


@observed("growth.initialize_restore")
def initialize_live_growth(
    launcher: MorpionBootstrapLauncherArgs,
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
) -> tuple[AnemoneMorpionSearchRunner, MorpionBootstrapRunState, ExitStack, ExitStack]:
    """Restore exactly genesis or a complete cut before admitting any live role."""
    from .launcher import build_search_runner
    from .live_recovery import restore_runtime_cut
    from .prediction_origin_publication import restore_prediction_origins

    config = load_bootstrap_config(paths.bootstrap_config_path)
    control = load_bootstrap_control(paths.control_path)
    effective = effective_runtime_config_from_config_and_control(config, control)
    runner = build_search_runner(
        launcher.bootstrap_args, config, control, prediction_origin_tracking=True
    )
    assert launcher.bootstrap_args.continual_learning is not None
    runner.set_unique_node_budget(
        launcher.bootstrap_args.continual_learning.max_tree_nodes
    )
    sources, models = ExitStack(), ExitStack()
    try:
        require(
            state.metadata.get(live_state.KEY, {}).get("mode") == "live",
            "Explicit fresh live recipe required.",
        )
        head = publication_records(state.metadata)[-1]
        genesis = inside(paths.work_dir, head["checkpoint_path"])
        # This is the committed origin/lazy-state donor, not the current live
        # recovery head. The existing origin reader verifies its complete sealed
        # capsule against run_state's retained publication record below.
        genesis_location = locate_capsule(genesis)
        require(genesis_location is not None, "Live genesis is not a capsule.")
        assert genesis_location is not None
        work_dir, identifier, version = genesis_location
        sources.enter_context(capsule_lease(work_dir, identifier, version=version))
        inherited = restore_prediction_origins(genesis)
        require(inherited is not None, "Live genesis lacks authenticated origins.")
        model, physical = committed_evaluator(paths.work_dir, state)
        require(
            model is not None and physical is not None, "Live genesis lacks incumbent."
        )
        assert model is not None and physical is not None and inherited is not None
        if locate_capsule(physical) != genesis_location:
            models.enter_context(generation_read_pin(physical))
        if state.metadata[live_state.KEY].get("closure"):
            assert state.latest_runtime_checkpoint_path is not None
            sources.enter_context(
                generation_read_pin(
                    inside(paths.work_dir, state.latest_runtime_checkpoint_path)
                )
            )
            restore_runtime_cut(paths, state, runner, inherited=inherited)
        else:
            require(
                state.generation == 1 and state.cycle_index == -1,
                "Live mode cannot adopt historical progress.",
            )
            runner.load_or_create(genesis, physical, effective)
            descriptor = read_committed_descriptor(paths.work_dir, head)
            producer = descriptor["scientific_identity"]["producer"]["identity"]
            context_id = uuid.uuid4().hex
            initial = replace(state, generation=0)
            record = prepare_inputs(
                paths,
                initial,
                incarnation=context_id,
                producer=producer,
                model=model,
                physical=physical,
                cycle=0,
                incumbent_epoch=continuous.load_frame(
                    paths, state
                ).state.incumbent_epoch,
            )
            state = replace(
                state,
                metadata={
                    **state.metadata,
                    live_state.KEY: {
                        **state.metadata[live_state.KEY],
                        "sources": [record],
                    },
                },
            )
    except BaseException:
        runner.discard_uncommitted_runtime()
        models.close()
        sources.close()
        raise
    return runner, state, sources, models


@observed("growth.consumer_inputs")
def prepare_inputs(
    paths: MorpionBootstrapPaths,
    previous: MorpionBootstrapRunState,
    *,
    incarnation: str,
    producer: dict[str, str],
    model: dict[str, Any],
    physical: Path,
    cycle: int,
    incumbent_epoch: int,
    outcomes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze lightweight model/outcome identity; prepare consumer payloads on demand."""
    from .continuous_resources import require_reader_disk_headroom

    require_reader_disk_headroom(state=previous)
    inputs = {
        "model_bundle": put_proof(
            paths,
            {"path": paths.relative_to_work_dir(physical), "sha256": model["sha256"]},
        ),
    }
    target = (
        paths.pipeline_dir
        / live_state.KEY
        / "inputs"
        / uuid.uuid4().hex
        / "dataset.jsonl"
    )
    target.parent.mkdir(parents=True, exist_ok=False)
    if outcomes is not None:
        validate_outcomes(outcomes)
        outcome_path = target.parent / "rollout_outcomes.json"
        atomic_json(outcome_path, outcomes)
        inputs["rollout_outcomes"] = file_reference(paths, outcome_path)
    sync_artifact(target.parent, paths.work_dir)
    return live_source.prepare_source(
        paths,
        previous,
        incarnation=incarnation,
        producer=producer,
        model=model,
        inputs=inputs,
        cycle=cycle,
        incumbent_epoch=incumbent_epoch,
    )


def _pending(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    runner: AnemoneMorpionSearchRunner,
    tracker: GrowthPredictionOrigins,
    model: dict[str, Any],
    incarnation: str,
    source: Source,
    alpha: float,
    owner: AcceptedGrowthRuntime,
) -> tuple[
    PendingPatch | None, LiveApplication | None, bytes | None, dict[str, Any] | None
]:
    """Consume the existing queue once; keep its exact bytes until live acceptance."""
    with owner.reevaluation_reader_owned(runner, incarnation):
        reevaluation_queue.promote(paths, state)
        pending = observe_pending_patch(paths.pipeline_reevaluation_patch_path)
        if pending is None:
            return None, None, None, None
        require(
            not any(
                item["application"]["patch_id"] == pending.patch.patch_id
                for item in tracker.live_applications.values()
            ),
            "Already accepted live patch remained pending.",
        )
        envelope = validate_proposal(state, pending.patch, work_dir=paths.work_dir)
        require(
            envelope["model"] == model, "Reevaluation belongs to another incumbent."
        )
        sync_artifact(paths.pipeline_reevaluation_patch_path, paths.work_dir)
        raw = paths.pipeline_reevaluation_patch_path.read_bytes()
        require(
            observe_pending_patch(paths.pipeline_reevaluation_patch_path) == pending,
            "Patch changed before application.",
        )
        result = apply_pending_reevaluation_patch_to_runner(
            paths=paths,
            runner=runner,
            delete_after_apply=False,
            patch_snapshot=pending.patch,
        )
        patch = pending.patch
        assert patch.tree_generation is not None
        application = LiveApplication(
            patch.patch_id,
            pending.content_sha256,
            patch.tree_generation,
            model["generation"],
            model["name"],
            model["path"],
            model["sha256"],
            len(patch.rows),
            result.num_rows,
            alpha,
            incarnation,
            source,
            state.generation + 1,
        )
        return pending, application, raw, envelope["next_cursor"]


@observed("growth.requested_inputs")
def prepare_requested_inputs(
    launcher: MorpionBootstrapLauncherArgs,
    paths: MorpionBootstrapPaths,
    incarnation: str,
    identity: dict[str, Any],
    owner: AcceptedGrowthRuntime,
    *,
    before_mutation: bool = False,
) -> bool:
    """Materialize requested accepted inputs once while their exact graph is owned.

    Requests are idle-worker hints, never admissions. Coalescing remains the native
    continuous policy. Admitted readers keep immutable inputs even after Growth
    advances; no old graph is reconstructed or mislabeled as a current source.
    """
    with growth_tree_ownership(paths):
        with growth_receipt_ownership(paths, wait=True):
            root = live_state.read_owned(paths, incarnation)
            if root["phase"] != "RUNNING" or live_state.checkpoint_due(root):
                return False
            state = live_state.scientific_state(root)
            requests = {
                role: (worker["identity"], worker["input_request"])
                for role, worker in root["workers"].items()
                if worker.get("input_request") is not None
            }
            names: set[str] = set()
            for role, (_, request) in requests.items():
                if role == "dataset_worker":
                    generation = continuous.dispatch_generation(
                        paths, state, training=False
                    )
                else:
                    from .reevaluation_transaction import rolling_source_generation

                    plan = reevaluation_queue.plan(paths, state)
                    generation = rolling_source_generation(
                        reevaluation_queue.virtual_state(state, plan)
                    )
                    if generation is None:
                        generation = state.generation
                if generation is not None:
                    source = Source.from_metadata(
                        live_source.record_at(state, generation)["source"]
                    )
                    if (
                        live_source.input_reference(
                            paths, state, source, request["name"]
                        )
                        is None
                    ):
                        require(
                            generation == state.generation,
                            "Cannot prepare an older source from newer live RAM.",
                        )
                        names.add(request["name"])
            # A source retained by the existing cadence/growth-debt policy must
            # not lose its only graph before a consumer has actually claimed it.
            if before_mutation:
                frame = continuous.load_frame(paths, state)
                pending = frame.state.pending_source
                if (
                    pending is not None
                    and live_source.input_reference(
                        paths, state, pending, "dataset_rows"
                    )
                    is None
                ):
                    assert launcher.bootstrap_args.continual_learning is not None
                    cadence = launcher.bootstrap_args.continual_learning.dataset_every_generations
                    preserve = (
                        verified(paths, state) is not None
                        or (state.generation + 1) % cadence != 0
                        or wait_reason(
                            replace(state, cycle_index=state.cycle_index + 1), paths
                        )
                        is not None
                    )
                    if preserve:
                        require(
                            pending.generation == state.generation,
                            "Unprepared retained Dataset source is older than RAM.",
                        )
                        names.add("dataset_rows")
            if not names:
                return False
            job = uuid.uuid4().hex
            admitted = live_state.admit_owned(
                paths, incarnation, "growth", identity, job
            )
            runner = owner.runner
            require(
                runner is not None,
                "Missing authoritative live graph for requested inputs.",
            )
            assert runner is not None
            owner.begin_live_owned(
                paths, runner, state, job_id=job, revision=admitted["revision"]
            )
        try:
            record = live_source.record_at(state, state.generation)
            source = Source.from_metadata(record["source"])
            descriptor = live_source.read_source(paths, state, source)
            prepared = {}
            if names:
                from .runtime.observations import PythonObservations

                observe = getattr(runner, "observations", None)
                population: NativeObservations | PythonObservations = (
                    cast("Callable[[], NativeObservations]", observe)()
                    if callable(observe)
                    else PythonObservations(runner)
                )
                if "dataset_rows" in names:
                    target = (
                        paths.pipeline_dir
                        / live_state.KEY
                        / "inputs"
                        / uuid.uuid4().hex
                        / "dataset.jsonl"
                    )
                    target.parent.mkdir(parents=True, exist_ok=False)
                    prepared["dataset_rows"] = prepare_native_dataset_input(
                        paths,
                        launcher.bootstrap_args,
                        runner,
                        {key: descriptor[key] for key in LIVE_CONTEXT_FIELDS},
                        target,
                        population=population,
                    ).to_metadata()
                if "reevaluation_nodes" in names:
                    ordered = tuple(sorted(population.ids))
                    prepared["reevaluation_nodes"] = prepare_live_nodes(
                        paths,
                        population.reevaluation(ordered),
                        node_count=len(ordered),
                    ).to_metadata()
                population.validate()
            with growth_receipt_ownership(paths, wait=True):
                current = live_state.read_owned(paths, incarnation)
                latest = live_state.scientific_state(current)
                require(
                    latest.generation == state.generation,
                    "Requested input source changed during preparation.",
                )
                records = [
                    {**item, **prepared} if item["source"] == record["source"] else item
                    for item in latest.metadata[live_state.KEY]["sources"]
                ]
                proposed = replace(
                    latest,
                    metadata={
                        **latest.metadata,
                        live_state.KEY: {
                            **latest.metadata[live_state.KEY],
                            "sources": records,
                        },
                    },
                )
                live_state.accept_owned(
                    paths,
                    incarnation,
                    "growth",
                    identity,
                    job,
                    current["revision"],
                    proposed,
                    finish=False,
                )
                finished = live_state.finish_job_owned(
                    paths, incarnation, "growth", identity, job
                )
                owner.accept_live_owned(
                    paths, runner, proposed, job_id=job, revision=finished["revision"]
                )
            return bool(prepared)
        except BaseException:
            with growth_receipt_ownership(paths, wait=True):
                live_state.fail_owned(
                    paths,
                    incarnation,
                    "Live input preparation failed; restore complete cut",
                )
            raise


def _configure_outcomes(
    paths: MorpionBootstrapPaths,
    runner: AnemoneMorpionSearchRunner,
    state: MorpionBootstrapRunState,
    descriptor: dict[str, Any],
    source: Source,
) -> str:
    """Retain the native outcome contract with an honest logical parent identity."""
    from .rollout_outcomes import KEY as OUTCOMES

    genesis = read_committed_descriptor(
        paths.work_dir, publication_records(state.metadata)[0]
    )
    reference = genesis.get(OUTCOMES)
    if reference is None and descriptor["producer"].get("search_backend") == "rust":
        require(
            runner.rollout_outcome_policy() is None,
            "Native all-child profile cannot claim selective outcomes.",
        )
        runner.bind_rollout_resources(managed_rollout_resources())
        return object_digest(genesis)
    require(
        isinstance(reference, dict)
        and reference["policy"] == runner.rollout_outcome_policy(),
        "Live mode requires the unchanged fresh value-only policy.",
    )
    assert isinstance(reference, dict)
    from .live_continuation_origin import effective_producer

    runner.configure_rollout_outcomes(
        run_id=reference["run_id"],
        source_identity={
            **effective_producer(paths, state, descriptor["producer"]),
            "live_source_sha256": source.descriptor_sha256,
            "incarnation": state.metadata[live_state.KEY]["incarnation"],
        },
        generation=state.generation + 1,
    )
    runner.bind_rollout_resources(managed_rollout_resources())
    return str(reference["run_id"])


@observed_job("growth")
def run_live_growth(
    launcher: MorpionBootstrapLauncherArgs,
    paths: MorpionBootstrapPaths,
    incarnation: str,
    identity: dict[str, Any],
    owner: AcceptedGrowthRuntime,
) -> bool:
    """Run one bounded scientific interaction without serializing its live graph."""
    with growth_receipt_ownership(paths, admission=True):
        initial = live_state.read_owned(paths, incarnation)
        if initial["phase"] != "RUNNING":
            return False
        state = live_state.scientific_state(initial)
        activation = verified(paths, state)
        if activation is None and wait_reason(state, paths) is not None:
            return False
    prepare_requested_inputs(
        launcher, paths, incarnation, identity, owner, before_mutation=True
    )
    with ExitStack() as locks, ExitStack() as model_pins:
        # Same order as ordinary activation: producer -> tree -> publication.
        if activation is not None:
            with phase("promotion.producer_wait"):
                locks.enter_context(
                    reevaluation_queue.producer_ownership(paths, enabled=True)
                )
        locks.enter_context(growth_tree_ownership(paths))
        with growth_receipt_ownership(paths, admission=True):
            current = live_state.read_owned(paths, incarnation)
            if current["phase"] != "RUNNING":
                return False
            state = live_state.scientific_state(current)
            activation = verified(paths, state) if activation is not None else None
            job = uuid.uuid4().hex
            admitted = live_state.admit_owned(
                paths, incarnation, "growth", identity, job
            )
            runner = owner.runner
            require(runner is not None, "Live Growth lost its native owner.")
            assert runner is not None
            owner.begin_live_owned(
                paths, runner, state, job_id=job, revision=admitted["revision"]
            )
        try:
            with phase(
                "promotion.interaction"
                if activation is not None
                else "growth.interaction"
            ):
                return _execute(
                    launcher,
                    paths,
                    incarnation,
                    identity,
                    owner,
                    runner,
                    state,
                    job,
                    activation,
                    model_pins,
                )
        except BaseException:
            with growth_receipt_ownership(paths, wait=True):
                live_state.fail_owned(
                    paths,
                    incarnation,
                    "Growth mutation or acceptance failed; restore complete cut",
                )
            raise


def _execute(
    launcher: MorpionBootstrapLauncherArgs,
    paths: MorpionBootstrapPaths,
    incarnation: str,
    identity: dict[str, Any],
    owner: AcceptedGrowthRuntime,
    runner: AnemoneMorpionSearchRunner,
    state: MorpionBootstrapRunState,
    job: str,
    activation: tuple[ControlRecord, ControlRecord, dict[str, Any]] | None,
    model_pins: ExitStack,
) -> bool:
    args = launcher.bootstrap_args
    decision = None
    if activation is not None:
        assert isinstance(activation[1].payload, Comparison)
        decision = activation[1].payload.decision
    if activation is not None and decision == "retain":
        # Retention is coordination only: no synthetic generation, sampling seed,
        # graph mutation or checkpoint is introduced by this decision.
        with growth_receipt_ownership(paths, wait=True):
            root = live_state.read_owned(paths, incarnation)
            latest = live_state.scientific_state(root)
            proposed = resolve_owned(paths, latest, promoted=False)
            accepted = live_state.accept_owned(
                paths, incarnation, "growth", identity, job, root["revision"], proposed
            )
            owner.accept_live_owned(
                paths, runner, proposed, job_id=job, revision=accepted["revision"]
            )
        return True
    record = live_source.record_at(state, state.generation)
    source = Source.from_metadata(record["source"])
    descriptor = live_source.read_source(paths, state, source)
    model, physical = committed_evaluator(paths.work_dir, state)
    assert model is not None and physical is not None
    from .live_continuation_origin import effective_producer

    producer = effective_producer(paths, state, dict(descriptor["producer"]))
    tracker = runner.prediction_origins()
    require(tracker is not None, "Live Growth has no native origin observer.")
    assert tracker is not None
    config = load_bootstrap_config(paths.bootstrap_config_path)
    effective = effective_runtime_config_from_config_and_control(
        config, load_bootstrap_control(paths.control_path)
    )
    runner.apply_effective_runtime_config(effective)
    live_prediction_origins.begin_observations(
        tracker, incarnation=incarnation, source=source
    )
    with (
        growth_receipt_ownership(paths, wait=True),
        phase(
            "promotion.patch_apply" if activation is not None else "growth.reevaluation"
        ),
    ):
        pending, application, raw, next_cursor = _pending(
            paths,
            state,
            runner,
            tracker,
            model,
            incarnation,
            source,
            effective.reevaluation_blend_alpha,
            owner,
        )
    # Drain already produced old-model work before any cutover, with no new search
    # during this activation interaction. A later interaction performs the switch.
    switch = activation is not None and pending is None
    promoted = switch and decision == "promote"
    cycle = state.cycle_index
    epoch = continuous.load_frame(paths, state).state.incumbent_epoch
    measurement = StageMeasurement()
    started = time.monotonic()
    nodes_before = runner.current_tree_size()
    branches_before = runner.current_tree_branch_count()
    growth_metadata: dict[str, object] = {}
    if promoted:
        assert activation is not None
        model = activation[2]
        physical = inside(paths.work_dir, model["path"])
        model_pins.enter_context(generation_read_pin(physical))
        require(
            artifact_digest(physical) == model["sha256"], "Promotion candidate changed."
        )
        with phase("activation.live_model_switch"):
            runner.switch_model_evaluator(physical)
        producer["evaluator"] = model["sha256"]
        epoch += 1
    elif activation is None:
        run_id = _configure_outcomes(paths, runner, state, descriptor, source)
        archive = RecordArchive(paths.work_dir, run_id=run_id)

        def preserve_state(node_id: str, physical_state: Any) -> None:
            archive.observe(
                physical_state,
                origin=RecordOrigin(
                    incarnation,
                    state.generation + 1,
                    node_id,
                    source.descriptor_sha256,
                    model["sha256"],
                    object_digest(producer),
                    state.metadata["bootstrap_config_hash"],
                ),
            )

        def read_current() -> MorpionBootstrapRunState:
            with growth_receipt_ownership(paths, wait=True):
                return live_state.scientific_state(
                    live_state.read_owned(paths, incarnation)
                )

        feedback = growth_batch_feedback(
            paths, state, args.min_available_ram_mb, read_current=read_current
        )

        def stop() -> str | None:
            with growth_receipt_ownership(paths, wait=True):
                root = live_state.read_owned(paths, incarnation)
                if root["phase"] != "RUNNING" or live_state.checkpoint_due(root):
                    return "live_checkpoint_barrier"
            return feedback()

        effective, growth_metadata = growth_budget_runtime_config(
            args=args,
            runner=runner,
            current_branch_count=runner.current_tree_branch_count(),
            effective_runtime_config=effective,
        )
        configure_linoo_selection_artifact_for_growth(
            runner=runner,
            paths=paths,
            cycle_index=cycle + 1,
            generation=state.generation,
        )

        def preserve(node: Any) -> None:
            preserve_state(str(node.id), node.state.to_atomheart_state())

        observe_states = getattr(runner, "observe_state_creation", None)
        birth_scope: AbstractContextManager[None] = (
            cast(
                "Callable[[Callable[[str, Any], None]], AbstractContextManager[None]]",
                observe_states,
            )(preserve_state)
            if callable(observe_states)
            else runner.observe_node_creation(preserve)
        )
        with birth_scope:
            grow_runtime_batch(runner, args, stop)
        if (
            pending is None
            and runner.last_growth_steps == 0
            and runner.last_node_budget_stop_reason is None
        ):
            require(
                not tracker.writes
                and not tracker.scope_nodes
                and tracker.patch is None
                and runner.current_tree_size() == nodes_before,
                "A no-work Growth interaction changed observed science.",
            )
            tracker.live_source = None
            with growth_receipt_ownership(paths, wait=True):
                root = live_state.read_owned(paths, incarnation)
                latest = live_state.scientific_state(root)
                accepted = live_state.accept_owned(
                    paths,
                    incarnation,
                    "growth",
                    identity,
                    job,
                    root["revision"],
                    latest,
                )
                owner.accept_live_owned(
                    paths, runner, latest, job_id=job, revision=accepted["revision"]
                )
            runner.finish_accepted_job()
            return False
        cycle += 1
    acceptance = live_prediction_origins.finalize_observations(
        tracker,
        runner.scientific_runtime(),
        producer_identity=producer,
        model_pins=[model],
        pending=pending,
        application=application,
        patch_bytes=raw,
    )
    outcomes = runner.rollout_outcome_batch() if activation is None else None
    if outcomes is not None:
        outcomes["accepted_patch_sha256"] = (
            None if pending is None else pending.content_sha256
        )
    prepared = prepare_inputs(
        paths,
        state,
        incarnation=incarnation,
        producer=producer,
        model=model,
        physical=physical,
        cycle=cycle + 1,
        incumbent_epoch=epoch,
        outcomes=outcomes,
    )
    elapsed = time.monotonic() - started
    node_count = runner.current_tree_size()
    observation = build_observability_metadata_for_dashboard(
        runner=runner,
        generation=state.generation + 1,
        node_count=node_count,
        branch_count=runner.current_tree_branch_count(),
        branch_count_before_growth=branches_before,
        growth_budget_metadata=growth_metadata,
        nodes_added=node_count - nodes_before,
        growth_duration_s=elapsed if activation is None else 0.0,
        cycle_duration_s=elapsed,
    )
    if activation is None and runner.last_node_budget_stop_reason is not None:
        assert args.continual_learning is not None
        observation.update({
            "growth_status": "growth_budget_already_exhausted",
            "experiment_termination": {
                "reason": runner.last_node_budget_stop_reason,
                "maximum_unique_nodes": args.continual_learning.max_tree_nodes,
                "committed_unique_nodes": node_count,
                "timestamp_utc": datetime.now(UTC).isoformat(),
            },
        })
    with growth_receipt_ownership(paths, wait=True):
        root = live_state.read_owned(paths, incarnation)
        latest = live_state.scientific_state(root)
        require(
            latest.generation == state.generation,
            "Live Growth source advanced outside its owner.",
        )
        continuous.validate_growth_authority(paths, state, latest)
        proposed = replace(
            latest,
            generation=state.generation + 1,
            cycle_index=cycle,
            active_evaluator_name=model["name"],
            metadata={
                **latest.metadata,
                **observation,
                live_state.KEY: {
                    **latest.metadata[live_state.KEY],
                    "sources": [*latest.metadata[live_state.KEY]["sources"], prepared],
                },
            },
        )
        if next_cursor is not None:
            transaction = transaction_state(latest)
            assert transaction is not None
            proposed = replace(
                proposed,
                metadata={
                    **proposed.metadata,
                    TRANSACTION_KEY: {**transaction, "accepted_cursor": next_cursor},
                },
            )
        if switch:
            assert activation is not None
            updated = continuous.apply_owned(
                paths,
                proposed,
                boundary(paths, proposed),
                transitions.ResolvePromotion(activation[0], activation[1], promoted),
            )
            require(
                not isinstance(updated, transitions.NoWork),
                "Verified promotion resolution refused.",
            )
            assert not isinstance(updated, transitions.NoWork)
            proposed = updated
        # Reuse the ordinary publication's exact cycle/cadence/displacement
        # transition on the proposed state. It neither saves a recovery head nor
        # requires exposing a partially accepted live logical clock.
        proposed = continuous.on_publication_owned(paths, latest, proposed)
        accepted = live_state.accept_owned(
            paths, incarnation, "growth", identity, job, root["revision"], proposed
        )
        live_prediction_origins.accept_observations(
            tracker, runner.scientific_runtime(), acceptance
        )
        owner.accept_live_owned(
            paths,
            runner,
            proposed,
            job_id=job,
            revision=accepted["revision"],
            model_pins=model_pins if promoted else None,
        )
        if pending is not None:
            require(
                observe_pending_patch(paths.pipeline_reevaluation_patch_path)
                == pending,
                "Accepted mailbox changed before acknowledgement.",
            )
            reevaluation_queue.acknowledge(paths, pending.patch)
            paths.pipeline_reevaluation_patch_path.unlink()
            sync_directory(paths.pipeline_dir)
    if activation is not None:
        assert isinstance(activation[1].payload, Comparison)
        packets = 0
        if pending is not None:
            group = pending.patch.metadata.get(reevaluation_queue.GROUP_KEY)
            packets = len(group) if isinstance(group, list) else 1
        count("promotion.activations" if promoted else "promotion.drains")
        count("promotion.drained_packets", packets)
        event(
            "promotion.accepted",
            reservation=activation[1].payload.reservation_id,
            generation=proposed.generation,
            cycle=proposed.cycle_index,
            epoch=epoch,
            activated=promoted,
            packets=packets,
            rows=0 if application is None else application.rows_requested,
        )
    else:
        event(
            "growth.accepted",
            generation=proposed.generation,
            cycle=proposed.cycle_index,
            epoch=epoch,
            nodes=node_count,
        )
    runner.finish_accepted_job()
    persist_stage_measurement(
        paths.work_dir,
        proposed.generation,
        "live_activation" if activation is not None else "live_growth",
        measurement.finish(),
    )
    return True
