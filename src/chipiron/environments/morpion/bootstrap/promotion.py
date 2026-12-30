"""Service the oldest reservation on the existing serial learner and Growth owner."""

import logging
import math
import sys
import time
import uuid
from contextlib import ExitStack
from dataclasses import fields, replace
from typing import TYPE_CHECKING, Any

from chipiron.bootstrap.observation import event, observed
from chipiron.environments.morpion.learning import load_morpion_supervised_rows_metadata
from chipiron.environments.morpion.learning.target_policy import (
    training_target_metadata,
    validate_model_target_provenance,
)

from . import continuous_publication as publication
from . import continuous_transitions as transitions
from .continuous_contract import (
    Comparison,
    ControlRecord,
    Disposition,
    JobRecord,
    Opportunity,
    Population,
    ReadyRecord,
    Ref,
    Reservation,
    record_ref,
)
from .continuous_dataset import boundary
from .generation_publication_io import (
    PUBLICATION_KEY,
    GrowthAdmissionContendedError,
    GrowthOwnershipBlockingIOError,
    artifact_digest,
    committed_evaluator,
    growth_receipt_ownership,
    require,
)
from .performance_trace import observed_job
from .run_state import load_bootstrap_run_state, save_bootstrap_run_state

LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from .bootstrap_args import MorpionBootstrapArgs
    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState


def reservation(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> ControlRecord | None:
    """Resolve the bounded reservation, never the latest accepted training round."""
    frame = publication.load_frame(paths, state)
    if frame.state.reserved_promotion is None:
        return None
    record = publication.read_record(
        paths, frame.state.reserved_promotion, frame.context
    )
    require(
        isinstance(record, ControlRecord) and isinstance(record.payload, Reservation),
        "Invalid promotion reservation.",
    )
    assert isinstance(record, ControlRecord)
    return record


@observed("promotion.verified_binding")
def verified(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> tuple[ControlRecord, ControlRecord, dict[str, Any]] | None:
    """Resolve only the existing verified common-population comparison."""
    reserved = reservation(paths, state)
    if reserved is None:
        return None
    value = reserved.payload
    assert isinstance(value, Reservation)
    if value.phase != "VERIFIED":
        return None
    assert value.comparison is not None
    comparison = publication.read_record(paths, value.comparison, reserved.context)
    opportunity = publication.read_record(paths, value.opportunity, reserved.context)
    assert isinstance(comparison, ControlRecord) and isinstance(
        comparison.payload, Comparison
    )
    assert isinstance(opportunity, ControlRecord) and isinstance(
        opportunity.payload, Opportunity
    )
    model, _ = committed_evaluator(paths.work_dir, state)
    require(
        publication.read_ref(paths, value.incumbent) == model,
        "Comparison incumbent changed before live activation.",
    )
    return (
        reserved,
        comparison,
        publication.read_ref(paths, opportunity.payload.candidate),
    )


def _apply(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    action: transitions.Transition,
) -> MorpionBootstrapRunState:
    updated = publication.apply_owned(paths, state, boundary(paths, state), action)
    require(
        not isinstance(updated, transitions.NoWork), "Promotion transition refused."
    )
    assert not isinstance(updated, transitions.NoWork)
    return updated


def reserve_owned(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> MorpionBootstrapRunState:
    """Pin the pending opportunity before any later cohort can replace it."""
    from .training_publication import _proposal

    frame = publication.load_frame(paths, state)
    if (
        frame.state.reserved_promotion is not None
        or frame.state.pending_promotion is None
    ):
        return state
    record = publication.read_record(
        paths, frame.state.pending_promotion, frame.context
    )
    assert isinstance(record, ControlRecord) and isinstance(record.payload, Opportunity)
    opportunity = record.payload
    proposal = _proposal(paths, opportunity.accepted_training.to_metadata())
    pop = Ref.from_metadata(
        proposal["status"]["metadata"]["learned_cohort_v1"]["population"]
    )
    model = committed_evaluator(paths.work_dir, state)[0]
    require(model is not None, "Continuous comparison requires an incumbent.")
    assert model is not None
    incumbent = publication.put_proof(paths, model)
    reserved = ControlRecord(
        frame.context,
        Reservation(
            frame.state.pending_promotion,
            incumbent,
            pop,
            None,
            None,
            None,
            None,
            "RESERVED",
        ),
    )
    return _apply(paths, state, transitions.ReservePromotion(reserved))


def _evaluate(
    paths: MorpionBootstrapPaths,
    args: MorpionBootstrapArgs,
    rows: Path,
    model_ref: Ref,
    expected_population: dict[str, Any],
    *,
    physical_bundle: Path | None = None,
) -> float:
    """Run both frozen models with the same explicit evaluation recipe and population."""
    import torch

    from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
        load_morpion_model_bundle,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.args import (
        MorpionTrainingArgs,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.evaluation import (
        evaluate_streaming_metrics,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.state_split import (
        prepare_state_split,
    )
    from chipiron.learning.torch_runtime import resolve_torch_device

    model = publication.read_ref(paths, model_ref)
    bundle = physical_bundle or paths.resolve_work_dir_path(model["path"])
    require(
        bundle is not None and artifact_digest(bundle) == model["sha256"],
        "Comparison model bytes changed.",
    )
    assert bundle is not None
    with torch.random.fork_rng(devices=[]):
        network, model_args, manifest = load_morpion_model_bundle(bundle)
    # Comparison measures both predictions against the same current Dataset;
    # it does not change either model's historical learning policy.
    current_targets = training_target_metadata(
        load_morpion_supervised_rows_metadata(rows)
    )
    validate_model_target_provenance(
        manifest.target_kind,
        manifest.metadata,
        declared=manifest.target_kind_declared,
        allow_implicit_legacy=not current_targets,
    )
    keywords = {
        f.name: getattr(model_args, f.name)
        for f in fields(MorpionTrainingArgs)
        if hasattr(model_args, f.name)
    }
    evaluation = MorpionTrainingArgs(
        **keywords,
        dataset_file=rows,
        output_dir=rows.parent / "unused-comparison",
        batch_size=64 if model_args.model_kind in {"linear", "mlp"} else 8,
        validation_fraction=args.validation_fraction,
        validation_seed=args.validation_seed,
        stable_validation_split=True,
        device=args.training_device,
    )
    evaluation, actual = prepare_state_split(evaluation, args.training_max_rows)
    require(actual == expected_population, "Comparison population differs.")
    device = resolve_torch_device(args.training_device)
    stats = evaluate_streaming_metrics(
        model=network.to(device),
        args=evaluation,
        row_chunk_size=args.training_row_chunk_size,
        max_rows=args.training_max_rows,
        split="validation",
        device=device,
    )
    require(
        stats.sample_count == actual["validation_count"] and math.isfinite(stats.loss),
        "Invalid common-population loss.",
    )
    return float(stats.loss)


class PromotionAdmissionContendedError(GrowthOwnershipBlockingIOError):
    """Initial promotion ownership was not acquired; no work was admitted."""


def service(
    paths: MorpionBootstrapPaths,
    args: MorpionBootstrapArgs,
    *,
    ttl_seconds: float,
    owner: str | None,
    read_current: Callable[[], MorpionBootstrapRunState] | None = None,
    publish_owned: Callable[[MorpionBootstrapRunState], None] | None = None,
    live_job_id: str | None = None,
    ownership_deadline: float | None = None,
) -> int | None:
    """Run one reserved comparison before admitting any new Training cohort."""
    from .continuous_training import (
        admitted,
        population,
        reader_job,
        validate_configuration,
    )
    from .learning_worker import claim_metadata
    from .pipeline_claims import (
        claim_pipeline_stage,
        release_owned_pipeline_stage_claim,
    )
    from .prepared_dataset import (
        _continuous_reader_deadline,
        _continuous_reader_state,
        _state_access,
        borrow_continuous,
    )
    from .training_publication import _proposal

    explicit_authority = read_current is not None
    read_current, publish_owned = _state_access(paths, read_current, publish_owned)
    with ExitStack() as admission_stack:
        try:
            admission_stack.enter_context(
                growth_receipt_ownership(
                    paths, wait=True, wait_until=ownership_deadline
                )
            )
        except GrowthOwnershipBlockingIOError as exc:
            # Only __enter__ is deferred. Errors in owned work, comparison,
            # acceptance or claim cleanup retain their existing fatal behavior.
            raise PromotionAdmissionContendedError(*exc.args) from exc
        state = read_current()
        frame = publication.load_frame(paths, state)
        if not frame.state.admission_open or frame.state.cohort is not None:
            return None
        previous = state
        state = reserve_owned(paths, state)
        if state != previous:
            publish_owned(state)
        record = reservation(paths, state)
        if record is None:
            return None
        assert isinstance(record.payload, Reservation)
        value = record.payload
        if value.phase in {"VERIFIED", "CUTOVER"}:
            return None
        require(value.phase in {"RESERVED", "COMPARING"}, "Invalid comparison phase.")
        opportunity_record = publication.read_record(
            paths, value.opportunity, record.context
        )
        assert isinstance(opportunity_record, ControlRecord) and isinstance(
            opportunity_record.payload, Opportunity
        )
        opportunity = opportunity_record.payload
        proposal = _proposal(paths, opportunity.accepted_training.to_metadata())
        admission = proposal["admission"]
        validate_configuration(paths, state, admission["configuration"])
        learned_job = admitted(paths, state, admission)
        assert learned_job.payload.ready is not None
        ready = publication.read_record(
            paths, learned_job.payload.ready, record.context
        )
        assert isinstance(ready, ReadyRecord)
        pop, expected = population(paths, ready, admission["configuration"])
        require(record_ref(pop) == value.population, "Reserved population differs.")
        assert isinstance(pop.payload, Population)
        recipe = publication.read_ref(paths, pop.payload.evaluation_recipe)
        require(
            (
                recipe["validation_fraction"],
                recipe["validation_seed"],
                recipe["max_rows"],
                recipe["row_chunk_size"],
                recipe["device"],
            )
            == (
                args.validation_fraction,
                args.validation_seed,
                args.training_max_rows,
                args.training_row_chunk_size,
                args.training_device,
            ),
            "Comparison execution recipe changed.",
        )
        generation = opportunity.generation
        claim_path = paths.pipeline_training_claim_path_for_generation(generation)
        from .continuous_lifecycle import release_dead_claim, remaining, retry_owned

        prior_job = None
        if value.phase == "COMPARING":
            assert value.comparison_job is not None
            prior_job = publication.read_record(
                paths, value.comparison_job, record.context
            )
            assert isinstance(prior_job, JobRecord)
            remaining(paths, prior_job)
            release_dead_claim(paths, prior_job)
        metadata = claim_metadata(paths, state, generation, claim_path)
        claim = claim_pipeline_stage(
            generation=generation,
            stage="training",
            claim_path=claim_path,
            ttl_seconds=ttl_seconds,
            owner=owner,
            metadata=metadata,
        )
        if prior_job is not None:
            assert isinstance(prior_job, JobRecord)
            state, job = retry_owned(paths, state, prior_job, claim)
        else:
            job = reader_job(
                paths,
                state,
                {**admission, "attempt_id": live_job_id or uuid.uuid4().hex},
                claim,
                ready,
                reserved_id=value.opportunity.sha256,
            )
            if value.previous is not None:
                predecessor = publication.read_record(
                    paths, value.previous, record.context
                )
                assert isinstance(predecessor, ControlRecord) and isinstance(
                    predecessor.payload, Reservation
                )
                assert predecessor.payload.comparison_job is not None
                original = publication.read_record(
                    paths, predecessor.payload.comparison_job, record.context
                )
                assert isinstance(original, JobRecord)
                old_budget = remaining(paths, original)
                from .continuous_contract import Budget

                fresh = publication.read_record(
                    paths, job.payload.budget, record.context
                )
                assert isinstance(fresh, ControlRecord) and isinstance(
                    fresh.payload, Budget
                )
                inherited = publication.put_record(
                    paths,
                    ControlRecord(
                        record.context, replace(old_budget, launch=fresh.payload.launch)
                    ),
                )
                job = JobRecord(job.context, replace(job.payload, budget=inherited))
            state = _apply(paths, state, transitions.StartComparison(record, job))
        publish_owned(state)
        incumbent_bundle = None
        if explicit_authority:
            incumbent, incumbent_bundle = committed_evaluator(paths.work_dir, state)
            require(
                incumbent == publication.read_ref(paths, value.incumbent)
                and incumbent_bundle is not None,
                "Live comparison incumbent binding changed.",
            )
    deadline = None
    try:
        deadline = _continuous_reader_deadline(paths, job)
        with borrow_continuous(
            paths,
            args,
            job,
            ready,
            read_current=read_current,
            publish_owned=publish_owned,
        ) as (rows, _prepared):
            candidate_loss = _evaluate(
                paths, args, rows, opportunity.candidate, expected
            )
            incumbent_loss = _evaluate(
                paths,
                args,
                rows,
                value.incumbent,
                expected,
                physical_bundle=incumbent_bundle,
            )
        comparison = ControlRecord(
            record.context,
            Comparison(
                value.opportunity.sha256,
                job.payload.claim,
                opportunity.candidate,
                value.incumbent,
                value.population,
                candidate_loss,
                incumbent_loss,
                "promote" if candidate_loss < incumbent_loss else "retain",
                "incumbent_on_equal_else_candidate_name",
            ),
        )
        with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
            state = _continuous_reader_state(
                paths, job, ready, deadline=deadline, state=read_current()
            )
            current = reservation(paths, state)
            assert current is not None
            state = _apply(
                paths, state, transitions.VerifyComparison(current, comparison)
            )
            publish_owned(state)
            assert isinstance(comparison.payload, Comparison)
            event(
                "promotion.verified",
                reservation=comparison.payload.reservation_id,
                decision=comparison.payload.decision,
                generation=state.generation,
                cycle=state.cycle_index,
            )
        return generation
    finally:
        primary = sys.exc_info()[1]
        # Cleanup cannot renew the admitted allowance, or delay an interrupt.
        # After expiry/interrupt, try only a nonblocking release. An unreleased
        # claim stays fenced for the existing proven-dead-owner recovery.
        wait_until = (
            deadline
            if deadline is not None
            and time.monotonic() < deadline
            and not isinstance(primary, (SystemExit, KeyboardInterrupt))
            else None
        )
        try:
            with growth_receipt_ownership(
                paths, wait=wait_until is not None, wait_until=wait_until
            ):
                release_owned_pipeline_stage_claim(
                    claim_path=claim_path, claim_id=claim.claim_id
                )
        except Exception:  # pylint: disable=broad-exception-caught
            if primary is None:
                raise
            LOGGER.exception(
                "Comparison claim cleanup failed; preserving primary failure"
            )


def request_bindings(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState, generation: int
) -> dict[str, Any]:
    """Allow activation only for this verified reservation and current incumbent."""
    record = reservation(paths, state)
    require(record is not None, "No reserved promotion.")
    assert record is not None and isinstance(record.payload, Reservation)
    value = record.payload
    require(
        value.phase in {"VERIFIED", "CUTOVER"} and value.comparison is not None,
        "Unverified promotion.",
    )
    assert value.comparison is not None
    comparison = publication.read_record(paths, value.comparison, record.context)
    assert isinstance(comparison, ControlRecord) and isinstance(
        comparison.payload, Comparison
    )
    opportunity = publication.read_record(paths, value.opportunity, record.context)
    assert isinstance(opportunity, ControlRecord) and isinstance(
        opportunity.payload, Opportunity
    )
    require(
        generation == opportunity.payload.generation
        and comparison.payload.decision == "promote"
        and publication.read_ref(paths, value.incumbent)
        == committed_evaluator(paths.work_dir, state)[0],
        "Reserved comparison no longer authorizes cutover.",
    )
    root = value.previous if value.phase == "CUTOVER" else record_ref(record)
    require(root is not None, "Missing verified cutover predecessor.")
    assert root is not None
    from .model_activation import MODEL_ONLY_POLICY, activation_policy  # pylint: disable=cyclic-import

    return {
        "schema_version": 4
        if activation_policy(paths, state) == MODEL_ONLY_POLICY
        else 2,
        "reserved_promotion": root.to_metadata(),
        "promotion_comparison": value.comparison.to_metadata(),
    }


def resolution(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    *,
    promoted: bool,
    request: dict[str, Any] | None = None,
) -> transitions.ResolvePromotion:
    """Authenticate the immutable reservation and construct its pure transition."""
    record = reservation(paths, state)
    assert record is not None and isinstance(record.payload, Reservation)
    value = record.payload
    assert value.comparison is not None
    comparison = publication.read_record(paths, value.comparison, record.context)
    assert isinstance(comparison, ControlRecord)
    if promoted:
        require(
            value.phase == "CUTOVER" and value.activation_request is not None,
            "Cold cutover was not reserved.",
        )
        assert value.activation_request is not None
        require(
            publication.read_ref(paths, value.activation_request) == request,
            "Cold request differs from reservation.",
        )
    else:
        require(
            publication.read_ref(paths, value.incumbent)
            == committed_evaluator(paths.work_dir, state)[0],
            "Retention comparison needs revalidation.",
        )
    return transitions.ResolvePromotion(record, comparison, promoted)


def resolve_owned(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    *,
    promoted: bool,
    request: dict[str, Any] | None = None,
) -> MorpionBootstrapRunState:
    """Join retention or the cold publication's epoch increment to one durable save."""
    action = resolution(paths, state, promoted=promoted, request=request)
    value = action.reservation.payload
    assert isinstance(value, Reservation)

    updated = _apply(paths, state, action)
    if not promoted:
        updated = publication.attach_disposition(
            paths, updated, Disposition(value.opportunity, "retained", None, None)
        )
    return updated


def activate_at_boundary(paths: MorpionBootstrapPaths) -> None:
    """Use the existing Growth transaction with the sealed genesis activation mode."""
    from .model_activation import (
        _renew_automatic_request_after_drain,
        _request,
        activate_model,
    )

    with ExitStack() as admission:
        try:
            admission.enter_context(growth_receipt_ownership(paths))
        except GrowthOwnershipBlockingIOError as exc:
            # Only initial acquisition may yield to the normal Growth poll.
            # Reading, resolving or persisting a reservation must still fail closed.
            raise GrowthAdmissionContendedError(*exc.args) from exc
        state = load_bootstrap_run_state(paths.run_state_path)
        record = reservation(paths, state)
        if record is None:
            return
        assert isinstance(record.payload, Reservation)
        value = record.payload
        if value.phase not in {"VERIFIED", "CUTOVER"}:
            return
        assert value.comparison is not None
        comparison = publication.read_record(paths, value.comparison, record.context)
        assert isinstance(comparison, ControlRecord) and isinstance(
            comparison.payload, Comparison
        )
        model = committed_evaluator(paths.work_dir, state)[0]
        require(model is not None, "Missing continuous incumbent.")
        assert model is not None
        current_incumbent = publication.put_proof(paths, model)
        if value.phase == "VERIFIED" and current_incumbent != value.incumbent:
            state = _apply(
                paths, state, transitions.Recompare(record, current_incumbent)
            )
            save_bootstrap_run_state(state, paths.run_state_path, durable=True)
            return
        if comparison.payload.decision == "retain":
            state = resolve_owned(paths, state, promoted=False)
            save_bootstrap_run_state(state, paths.run_state_path, durable=True)
            return
        opportunity = publication.read_record(paths, value.opportunity, record.context)
        assert isinstance(opportunity, ControlRecord) and isinstance(
            opportunity.payload, Opportunity
        )
        if value.activation_request is None:
            request = _request(paths, state, opportunity.payload.generation)
        else:
            request = publication.read_ref(paths, value.activation_request)
            if request["expected_head"] != state.metadata[PUBLICATION_KEY]["head_id"]:
                request = _renew_automatic_request_after_drain(paths, state, request)
        state = _apply(
            paths,
            state,
            transitions.BeginCutover(record, publication.put_proof(paths, request)),
        )
        save_bootstrap_run_state(state, paths.run_state_path, durable=True)
    activate_model(paths, request)


def validate_completion(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    record: dict[str, Any],
    parent: dict[str, Any],
    request: dict[str, Any],
) -> None:
    """Audit schema2 reservation/common-population proof even after caches retire."""
    frame = publication.load_frame(paths, state)
    reserved = publication.read_record(
        paths, Ref.from_metadata(request["reserved_promotion"]), frame.context
    )
    require(
        isinstance(reserved, ControlRecord)
        and isinstance(reserved.payload, Reservation),
        "Missing completed reservation.",
    )
    assert isinstance(reserved, ControlRecord) and isinstance(
        reserved.payload, Reservation
    )
    value = reserved.payload
    require(
        value.phase == "VERIFIED"
        and value.comparison == Ref.from_metadata(request["promotion_comparison"]),
        "Completed comparison binding differs.",
    )
    assert value.comparison is not None
    compared = publication.read_record(paths, value.comparison, frame.context)
    opportunity = publication.read_record(paths, value.opportunity, frame.context)
    assert isinstance(compared, ControlRecord) and isinstance(
        compared.payload, Comparison
    )
    assert isinstance(opportunity, ControlRecord) and isinstance(
        opportunity.payload, Opportunity
    )
    require(
        compared.payload.population == value.population
        and compared.payload.incumbent == value.incumbent
        and compared.payload.candidate == opportunity.payload.candidate
        and compared.payload.decision == "promote"
        and publication.read_ref(paths, value.incumbent) == request["previous_model"]
        and publication.read_ref(paths, opportunity.payload.candidate)
        == request["candidate"]
        and opportunity.payload.accepted_training.to_metadata()
        == request["accepted_training"],
        "Completed activation lost its comparison authority.",
    )
    require(
        record["continuous_source"]
        == {
            "cycle": parent["continuous_source"]["cycle"],
            "incumbent_epoch": parent["continuous_source"]["incumbent_epoch"] + 1,
        },
        "Activation cycle/epoch changed more than once.",
    )


def current_model_reevaluated(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> bool:
    """Use accepted or queued cursor evidence, never require Growth past a debt gate.

    Call under publication ownership. A queued batch is sufficient: the next
    verified promotion must drain it before changing the incumbent. No new flag,
    pass completion, numeric EMA change or current-source freshness is required.
    """
    from . import reevaluation_queue
    from .reevaluation_transaction import (
        complete_cursor,
        proposal_identity,
        transaction_state,
    )

    model, _ = committed_evaluator(paths.work_dir, state)
    require(model is not None, "Missing incumbent for Reevaluation progress.")
    assert model is not None
    transaction = transaction_state(state)
    require(transaction is not None, "Missing live Reevaluation transaction.")
    assert transaction is not None

    def matches(value: object) -> bool:
        if value is None:
            return False
        cursor = complete_cursor(value)
        return (
            cursor.evaluator_generation,
            cursor.evaluator_name,
            cursor.model_bundle_path,
        ) == (model["generation"], model["name"], model["path"])

    if matches(transaction["accepted_cursor"]):
        return True
    # The existing bounded queue planner validates the exact cursor chain. This
    # does not accept a speculative cursor or bypass native apply/ACK validation.
    queued = reevaluation_queue.plan(paths, state)
    patches = [chunk.patch for chunk in queued.chunks]
    if paths.pipeline_reevaluation_patch_path.exists():
        from .pipeline_artifacts import load_reevaluation_patch

        patches.append(load_reevaluation_patch(paths.pipeline_reevaluation_patch_path))
    for patch in patches:
        envelope, cursor = proposal_identity(state, patch)
        require(
            envelope["model"] == model
            and (
                cursor.evaluator_generation,
                cursor.evaluator_name,
                cursor.model_bundle_path,
            )
            == (model["generation"], model["name"], model["path"]),
            "Reevaluation progress packet is not bound to the current incumbent.",
        )
    return matches(queued.transaction["accepted_cursor"])


@observed_job("comparison")
def run_live_service(
    args: MorpionBootstrapArgs,
    paths: MorpionBootstrapPaths,
    incarnation: str,
    identity: dict[str, Any],
) -> bool:
    """Use the existing comparison service before admitting another live cohort."""
    from . import live_state

    with growth_receipt_ownership(paths, admission=True):
        root = live_state.read_owned(paths, incarnation)
        worker = root["workers"]["training_worker"]
        require(worker["identity"] == identity, "Comparison worker identity changed.")
        require(worker["job"] is None, "Training worker already has a live job.")
        if root["phase"] != "RUNNING":
            return False
        state = live_state.scientific_state(root)
        frame = publication.load_frame(paths, state)
        if not frame.state.admission_open or frame.state.cohort is not None:
            return False
        reserved = reservation(paths, state)
        if reserved is None:
            if frame.state.pending_promotion is None:
                return False
            job_id = uuid.uuid4().hex
        else:
            assert isinstance(reserved.payload, Reservation)
            if reserved.payload.phase in {"VERIFIED", "CUTOVER"}:
                return False
            if reserved.payload.comparison_job is not None:
                prior = publication.read_record(
                    paths, reserved.payload.comparison_job, reserved.context
                )
                assert isinstance(prior, JobRecord)
                job_id = prior.payload.id
            else:
                job_id = uuid.uuid4().hex
        # A fresh incumbent must get an actual Reevaluation turn before another
        # comparison can close admission. A packet suffices even when promotion
        # debt currently prevents ordinary Growth from accepting that packet.
        if frame.state.incumbent_epoch > 0 and not current_model_reevaluated(
            paths, state
        ):
            event(
                "promotion.wait_current_model_packet",
                generation=state.generation,
                cycle=state.cycle_index,
                epoch=frame.state.incumbent_epoch,
            )
            return False
        require(args.continual_learning is not None, "Missing continuous budgets.")
        assert args.continual_learning is not None
        root = live_state.admit_owned(
            paths, incarnation, "training_worker", identity, job_id
        )
        deadline = live_state.acceptance_deadline(root)

    def read_current() -> MorpionBootstrapRunState:
        return live_state.scientific_state(live_state.read_owned(paths, incarnation))

    def publish_owned(proposed: MorpionBootstrapRunState) -> None:
        latest = live_state.read_owned(paths, incarnation)
        live_state.accept_owned(
            paths,
            incarnation,
            "training_worker",
            identity,
            job_id,
            latest["revision"],
            proposed,
            finish=False,
        )

    generation = service(
        paths,
        args,
        ttl_seconds=args.continual_learning.job_budget_seconds,
        owner=None,
        read_current=read_current,
        publish_owned=publish_owned,
        live_job_id=job_id,
        ownership_deadline=deadline,
    )
    with growth_receipt_ownership(paths, wait=True, wait_until=deadline):
        live_state.finish_job_owned(
            paths, incarnation, "training_worker", identity, job_id
        )
    return generation is not None
