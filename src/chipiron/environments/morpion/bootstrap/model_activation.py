"""Explicit accepted-model activation under the existing Growth commit authority.

Only fresh format-3/default-max/Linoo workspaces opt in at genesis. The request is
an optimistic binding, not a journal. Pending M1 work commits first; activation
then owns one private runtime and publishes through the ordinary capsule/receipt
session. Failure discards RAM. Recovery reads the existing authoritative head.
"""

import copy
import logging
import sys
import time
from contextlib import ExitStack, suppress
from dataclasses import asdict, replace
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import torch

from chipiron.environments.morpion.bootstrap.performance_trace import observed_job
from chipiron.environments.morpion.learning.target_confidence import (
    validate_confidence_policy,
)

from .accepted_growth_runtime import active_growth_runtime
from .checkpoint_patch_receipts import (
    RECEIPTS_METADATA_KEY,
    GrowthPatchReceiptSession,
    current_model_identity,
    observe_pending_patch,
    receipt_ledger,
)
from .config import bootstrap_config_sha256, load_bootstrap_config
from .control import (
    BOOTSTRAP_EFFECTIVE_RUNTIME_METADATA_KEY,
    MorpionBootstrapEffectiveRuntimeConfig,
)
from .derived.provenance import inside
from .generation_publication_io import (
    PUBLICATION_KEY,
    GrowthAdmissionContendedError,
    GrowthOwnershipBlockingIOError,
    artifact_digest,
    capsule_lease,
    capsule_path,
    committed_evaluator,
    growth_receipt_ownership,
    object_digest,
    publication_records,
    read_committed_descriptor,
    read_object,
    require,
)
from .performance import (
    ActivationPhaseTiming,
    optional_finish,
    optional_measurement,
    persist_stage_measurement,
)
from .reevaluation_transaction import (
    GROWTH_NUMERIC_POLICY,
    cursor_digest,
    transaction_state,
    validate_proposal,
)
from .run_state import load_bootstrap_run_state
from .runtime.runner import (
    AnemoneMorpionSearchRunnerArgs,
    default_search_args,
)
from .runtime_capabilities import (
    EvaluatorRefreshRuntime,
    EvaluatorSwitchRuntime,
    ModelActivationRuntime,
    supports_runtime_capability,
)
from .training_publication import accepted_selected_model
from .worker_result_io import workspace_epoch

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .bootstrap_paths import MorpionBootstrapPaths
    from .run_state import MorpionBootstrapRunState

POLICY = {
    "checkpoint_format": 3,
    "search": "morpion_default_max_linoo_alternating_all_children_v1",
    "confidence": "selected_value_v2",
    "numeric": GROWTH_NUMERIC_POLICY,
    "refresh_scope": "all",
    "batch_size": 64,
}
MODEL_ONLY_MODE = "owned_cold_model_only_v1"
MODEL_ONLY_POLICY = {
    "schema_version": 1,
    "mode": MODEL_ONLY_MODE,
    "checkpoint_format": 3,
    "search": POLICY["search"],
    "confidence": POLICY["confidence"],
    "numeric": GROWTH_NUMERIC_POLICY,
    "refresh_scope": "future_direct_predictions",
}
LOGGER = logging.getLogger(__name__)


def activation_policy(
    paths: MorpionBootstrapPaths, state: MorpionBootstrapRunState
) -> dict[str, Any]:
    """Authenticate mode from the original sealed genesis, never a mutable flag."""
    records = publication_records(state.metadata)
    genesis = read_committed_descriptor(paths.work_dir, records[0])
    declared = genesis.get("activation_policy")
    if declared is None:
        return dict(POLICY)
    require(declared == MODEL_ONLY_POLICY, "Unsupported genesis activation policy.")
    transaction = transaction_state(state)
    require(
        transaction is not None
        and transaction["schema_version"] == 3
        and all("prediction_lineage" in record for record in (records[0], records[-1]))
        and all(
            record["scientific_identity"].get("source_policy")
            == "mixed_search_targets_v1"
            for record in (records[0], records[-1])
        ),
        "Model-only activation requires fresh tracked rolling mixed publication.",
    )
    return dict(MODEL_ONLY_POLICY)


def _runner(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    *,
    retained: Any = None,
) -> tuple[ModelActivationRuntime, MorpionBootstrapEffectiveRuntimeConfig]:
    config = load_bootstrap_config(paths.bootstrap_config_path)
    validate_confidence_policy("selected_value_v2", config.dataset.family_target_policy)
    require(
        config.search.rollout.max_extra_steps is not None
        or not config.search.rollout.enabled
        or config.search.rollout.evidence_mode == "value_only",
        "Activation admits bounded rollout only.",
    )
    effective = state.metadata.get(BOOTSTRAP_EFFECTIVE_RUNTIME_METADATA_KEY)
    runtime_config = (
        MorpionBootstrapEffectiveRuntimeConfig(config.runtime.tree_branch_limit)
        if effective is None
        else MorpionBootstrapEffectiveRuntimeConfig(**effective)
    )
    from .backend_selection import construct_search_runner

    return retained if retained is not None else construct_search_runner(
        config,
        AnemoneMorpionSearchRunnerArgs(
            search_args=default_search_args(rollout=config.search.rollout),
            rollout_evidence_mode=config.search.rollout.evidence_mode,
            runtime_checkpoint_format=config.runtime.runtime_checkpoint_format,
        ),
    ), runtime_config


def validate_activation_genesis(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    producer: Mapping[str, str],
    *,
    retained: Any = None,
) -> dict[str, Any]:
    """Cold-check the explicitly new workspace; no historical adoption or rewriting."""
    model = current_model_identity(paths)
    require(
        producer["evaluator"] == model["sha256"],
        "Genesis producer must bind the full model digest.",
    )
    runner, effective = _runner(paths, state, retained=retained)
    require(
        supports_runtime_capability(runner, ModelActivationRuntime),
        "Activation requires a complete model activation runtime.",
    )
    assert state.latest_runtime_checkpoint_path is not None
    try:
        if retained is not None:
            tracker = retained.prediction_origins()
            require(
                tracker is not None
                and tracker.saved
                == (
                    artifact_digest(
                        inside(paths.work_dir, state.latest_runtime_checkpoint_path)
                    ),
                    tracker.revision,
                )
                and tracker.model_sha256 == model["sha256"],
                "Fresh retained graph differs from its saved checkpoint/model.",
            )
        else:
            with torch.random.fork_rng(devices=[]):
                runner.load_or_create(
                    inside(paths.work_dir, state.latest_runtime_checkpoint_path),
                    inside(paths.work_dir, model["path"]),
                    effective,
                )
        runner.validate_model_refresh_certificates()
    finally:
        if retained is None:
            runner.discard_uncommitted_runtime()
    return model


def _request(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    training_generation: int,
) -> dict[str, Any]:
    require(
        isinstance(training_generation, int)
        and not isinstance(training_generation, bool)
        and training_generation >= 1,
        "Explicit integer Training generation required.",
    )
    require(
        state.metadata.get(PUBLICATION_KEY, {}).get("evaluator_contract") == 1,
        "Activation requires an explicitly initialized format-3 workspace.",
    )
    from .continuous_publication import enabled as continuous_enabled
    from .learning_schedule import validate_resolution

    continuous = continuous_enabled(state)
    bindings: dict[str, Any] = {}
    if continuous:
        # Deferred runtime import: both modules are initialized before this call.
        from .promotion import request_bindings  # pylint: disable=cyclic-import

        bindings = request_bindings(paths, state, training_generation)
    else:
        validate_resolution(paths, state, training_generation)
    transaction = transaction_state(state)
    require(
        transaction is not None and transaction["schema_version"] in (2, 3),
        "Activation requires Growth-compatible atomic numeric schema 2 or 3.",
    )
    assert transaction is not None
    receipt_ledger(state)
    model, _ = committed_evaluator(paths.work_dir, state)
    accepted, candidate = accepted_selected_model(paths, state, training_generation)
    from .learning_schedule import window

    if not continuous and window(state) is not None:
        from .training_publication import _proposal

        decision = _proposal(paths, accepted)["status"]["metadata"][
            "continual_selection"
        ]
        require(
            decision["activation_eligible"],
            "Learning selection is not activation eligible.",
        )
    require(model != candidate, "Selected model is already active.")
    policy = activation_policy(paths, state)
    model_only = policy == MODEL_ONLY_POLICY
    return {
        **bindings,
        "schema_version": (4 if continuous else 3)
        if model_only
        else (2 if continuous else 1),
        "identity": workspace_epoch(state),
        "expected_head": state.metadata[PUBLICATION_KEY]["head_id"],
        "previous_model": model,
        "training_generation": training_generation,
        "accepted_training": accepted,
        "candidate": candidate,
        "config_sha256": state.metadata["bootstrap_config_hash"],
        "effective_runtime": state.metadata.get(
            BOOTSTRAP_EFFECTIVE_RUNTIME_METADATA_KEY
        ),
        "policy": policy,
        "expected_cursor_sha256": cursor_digest(transaction["accepted_cursor"]),
        "receipt_ledger_sha256": object_digest(state.metadata[RECEIPTS_METADATA_KEY]),
    }


def prepare_model_activation_request(
    paths: MorpionBootstrapPaths, *, training_generation: int
) -> dict[str, Any]:
    """Read-only capture for an explicit caller decision; Training never invokes this."""
    from .execution_profile import require_workspace_profile

    require_workspace_profile(paths)
    from .managed_sessions import require_managed_execution

    require_managed_execution(paths)
    with growth_receipt_ownership(paths):
        return _request(
            paths, load_bootstrap_run_state(paths.run_state_path), training_generation
        )


class _LateReevaluationError(Exception):
    """One newly published old-model proposal invalidated the private refresh."""

    def __init__(self, state: MorpionBootstrapRunState) -> None:
        """Retain the validated authority; the proposal remains in its mailbox."""
        super().__init__(
            "Old-model proposal requires a durable drain before activation."
        )
        self.state = state


def _latest_activation_state(
    paths: MorpionBootstrapPaths,
    source: MorpionBootstrapRunState,
    request: dict[str, Any],
) -> MorpionBootstrapRunState:
    """Recheck the captured source and promotion under publication ownership."""
    from .continuous_publication import validate_growth_authority
    from .managed_sessions import require_managed_execution
    from .ordinary_growth import validate_worker_progress

    latest = load_bootstrap_run_state(paths.run_state_path)
    validate_worker_progress(paths, source, latest)
    validate_growth_authority(paths, source, latest)
    require_managed_execution(paths, latest)
    require(
        bootstrap_config_sha256(load_bootstrap_config(paths.bootstrap_config_path))
        == request["config_sha256"],
        "Activation configuration changed during private computation.",
    )
    transaction = transaction_state(source)
    require(transaction is not None, "Missing activation cursor authority.")
    assert transaction is not None
    # Only this tree owner's receipt-only drain may have advanced these fields.
    # The original request remains the committed identity, including its head.
    expected = {
        **request,
        "expected_head": source.metadata[PUBLICATION_KEY]["head_id"],
        "expected_cursor_sha256": cursor_digest(transaction["accepted_cursor"]),
        "receipt_ledger_sha256": object_digest(source.metadata[RECEIPTS_METADATA_KEY]),
    }
    require(
        _request(paths, latest, request["training_generation"]) == expected,
        "Activation source or promotion changed during private computation.",
    )
    return latest


def _save(
    session: GrowthPatchReceiptSession,
    runner: ModelActivationRuntime,
    state: MorpionBootstrapRunState,
    timing: ActivationPhaseTiming,
    role: str,
    *,
    request: dict[str, Any],
) -> MorpionBootstrapRunState:
    generation = state.generation + 1
    assert session.publication is not None
    output_id = session.publication.identifier
    assert state.latest_runtime_checkpoint_path is not None
    checkpoint = session.checkpoint_path(
        generation,
        "sharded"
        if inside(session.paths.work_dir, state.latest_runtime_checkpoint_path).is_dir()
        else "json-zst",
    )
    with timing.phase(
        f"{role}.checkpoint",
        parent=role,
        output_generation=generation,
        output_publication_id=output_id,
    ):
        runner.save_checkpoint(checkpoint)
    with timing.phase(
        f"{role}.export",
        parent=role,
        output_generation=generation,
        output_publication_id=output_id,
    ):
        science = session.export_scientific(generation)
    assert session.publication is not None
    model = session.publication.active_evaluator
    assert model is not None
    prepared = replace(
        state,
        generation=generation,
        last_save_unix_s=time.time(),
        tree_size_at_last_save=runner.current_tree_size(),
        latest_runtime_checkpoint_path=session.paths.relative_to_work_dir(checkpoint),
        latest_tree_snapshot_path=session.paths.relative_to_work_dir(science),
        active_evaluator_name=model["name"],
    )
    with timing.phase(f"{role}.prepare", parent=role):
        session.prepare_activation(state, prepared)
    with timing.phase(f"{role}.commit", parent=role), ExitStack() as ownership:
        with timing.phase(f"{role}.wait", parent=f"{role}.commit"):
            ownership.enter_context(growth_receipt_ownership(session.paths, wait=True))
        with timing.phase(f"{role}.revalidate", parent=f"{role}.commit"):
            latest = _latest_activation_state(session.paths, state, request)
            if role == "activation.save":
                pending = observe_pending_patch(
                    session.paths.pipeline_reevaluation_patch_path
                )
                if pending is not None:
                    receipt = receipt_ledger(latest).get(pending.patch.patch_id)
                    if receipt is None:
                        # Never apply old-model work to M2 RAM or fabricate its receipt.
                        envelope = validate_proposal(
                            latest, pending.patch, work_dir=session.paths.work_dir
                        )
                        require(
                            envelope["model"] == request["previous_model"],
                            "Late proposal belongs to another activation model.",
                        )
                        raise _LateReevaluationError(latest)
                    require(
                        receipt.content_sha256 == pending.content_sha256,
                        "Conflicting retained activation drain proposal.",
                    )
        with timing.phase(f"{role}.accept", parent=f"{role}.commit"):
            return session.commit_activation(
                latest,
                replace(
                    latest,
                    generation=prepared.generation,
                    last_save_unix_s=prepared.last_save_unix_s,
                    tree_size_at_last_save=prepared.tree_size_at_last_save,
                    latest_runtime_checkpoint_path=prepared.latest_runtime_checkpoint_path,
                    latest_tree_snapshot_path=prepared.latest_tree_snapshot_path,
                    active_evaluator_name=prepared.active_evaluator_name,
                ),
                retain_pending=role == "drain.save",
            )


def activation_completion(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Verify publication-v3/request-v1 completion, not historical scientific data.

    The atomic authority binds the exact sealed descriptor and request digest.
    Its retained metadata proves the committed transition even when old payloads
    are unavailable. It does not authorize reading, restoring or deleting them.
    A coherent malicious rewrite of the authority is outside its existing trust
    boundary; this is a hash commitment, not a cryptographic signature.
    """
    records = publication_records(state.metadata)
    require(record in records, "Activation completion is not committed.")
    index = records.index(record)
    require(
        index > 0
        and record.get("publication_version") == 3
        and state.metadata[PUBLICATION_KEY].get("evaluator_contract") == 1,
        "Unsupported activation completion contract.",
    )
    descriptor = read_committed_descriptor(paths.work_dir, record)
    root = capsule_path(paths.work_dir, record["id"], 3).relative_to(paths.work_dir)
    checkpoint_roots = {
        "/".join(entry["path"].split("/")[:2])
        for entry in descriptor["files"]
        if entry["path"].startswith("checkpoint/")
    }
    require(
        len(checkpoint_roots) == 1
        and record["checkpoint_path"]
        == f"{root.as_posix()}/{next(iter(checkpoint_roots))}"
        and record["tree_snapshot_path"]
        == f"{root.as_posix()}/{descriptor['sharded_snapshot_path']}",
        "Activation completion payload pointer mismatch.",
    )
    completion = descriptor.get("model_activation")
    require(isinstance(completion, dict), "Missing activation completion evidence.")
    assert isinstance(completion, dict)
    request = completion.get("request")
    require(isinstance(request, dict), "Missing completed activation request.")
    assert isinstance(request, dict)
    policy = activation_policy(paths, state)
    model_only = policy == MODEL_ONLY_POLICY
    require(
        isinstance(request.get("schema_version"), int)
        and not isinstance(request["schema_version"], bool)
        and request["schema_version"]
        == (
            (4 if "continuous_source" in record else 3)
            if model_only
            else (2 if "continuous_source" in record else 1)
        )
        and completion.get("request_sha256")
        == record.get("activation_request_sha256")
        == object_digest(request)
        and request.get("identity") == workspace_epoch(state)
        and object_digest(request.get("policy")) == object_digest(policy)
        and request.get("config_sha256")
        == descriptor["bootstrap_config_hash"]
        == state.metadata.get("bootstrap_config_hash"),
        "Activation completion request binding mismatch.",
    )
    parent = records[index - 1]
    producer = parent["scientific_identity"]["producer"]["identity"]
    require(
        completion.get("previous_head") == record["parent_id"] == parent["id"]
        and completion.get("previous_producer") == producer
        and request["previous_model"]["sha256"] == producer["evaluator"]
        and descriptor.get("active_evaluator") == request["candidate"]
        and descriptor["scientific_identity"]["producer"]["identity"]
        == {**producer, "evaluator": request["candidate"]["sha256"]}
        and request["expected_head"]
        in {r["id"] for r in records[max(0, index - 2) : index]}
        and any(
            r["generation"] == request["training_generation"]
            and r.get("accepted_training") == request["accepted_training"]
            for r in records[:index]
        )
        and (
            completion.get("schema_version") == 2
            and completion.get("mode") == MODEL_ONLY_MODE
            and completion.get("switch")
            == {"scope": "future_direct_predictions", "rewritten_nodes": 0}
            and "refresh" not in completion
            if model_only
            else isinstance(completion.get("refresh"), dict)
        ),
        "Activation completion transition mismatch.",
    )
    if request["schema_version"] in (2, 4):
        # Deferred runtime import: both modules are initialized before this call.
        from .promotion import validate_completion  # pylint: disable=cyclic-import

        validate_completion(paths, state, record, parent, request)
    return completion


@observed_job("activation")
def activate_model(
    paths: MorpionBootstrapPaths, request: dict[str, Any]
) -> MorpionBootstrapRunState:
    """Explicit M1→M2 transition; old state remains authoritative until ordinary commit."""
    from .execution_profile import require_workspace_profile

    require_workspace_profile(paths)
    from .managed_sessions import require_managed_execution

    require_managed_execution(paths)
    request = copy.deepcopy(request)
    from .generation_publication_io import growth_tree_ownership

    # Capability admission is read-only, including when the stable tree lease
    # does not exist yet. Never create then unlink a lock to undo a rejection.
    captured = load_bootstrap_run_state(paths.run_state_path)
    digest = object_digest(request)
    runtime = None
    measurement = optional_measurement()
    if not any(
        record.get("activation_request_sha256") == digest
        for record in publication_records(captured.metadata)
    ):
        cache = active_growth_runtime()
        runtime = (
            _runner(paths, captured)
            if cache is None
            else _runner(paths, captured, retained=cache.select(paths))
        )
        require(
            supports_runtime_capability(runtime[0], ModelActivationRuntime),
            "Activation requires a complete model activation runtime.",
        )
        if activation_policy(paths, captured) == MODEL_ONLY_POLICY:
            require(
                supports_runtime_capability(runtime[0], EvaluatorSwitchRuntime),
                "Activation runtime requires the evaluator switch capability.",
            )
        else:
            require(
                supports_runtime_capability(runtime[0], EvaluatorRefreshRuntime),
                "Activation runtime requires the evaluator refresh capability.",
            )
    from . import reevaluation_queue as queue

    # Fence production before taking Growth ownership; never wait for the
    # producer while holding a lock that its publication needs.
    with (
        queue.producer_ownership(paths, enabled=queue.policy(captured) is not None),
        ExitStack() as tree_ownership,
        ExitStack() as ownership,
        ExitStack() as runtime_pins,
    ):
        try:
            tree_ownership.enter_context(growth_tree_ownership(paths))
            ownership.enter_context(growth_receipt_ownership(paths))
        except GrowthOwnershipBlockingIOError as exc:
            # Release every acquired fence before retrying this exact request.
            # Later failures during owned activation or cleanup are not admission.
            raise GrowthAdmissionContendedError(*exc.args) from exc
        state = load_bootstrap_run_state(paths.run_state_path)
        records = publication_records(state.metadata)
        matching = [r for r in records if r.get("activation_request_sha256") == digest]
        require(len(matching) <= 1, "Duplicate committed activation request.")
        if matching:
            completion = activation_completion(paths, state, matching[0])
            require(
                completion["request"] == request,
                "Activation receipt mismatch.",
            )
            # Exact retry repairs only projections; it never reactivates an old M2.
            producer = publication_records(state.metadata)[-1]["scientific_identity"][
                "producer"
            ]["identity"]
            repair = GrowthPatchReceiptSession(
                paths,
                object(),
                durable_generation_publication=True,
                scientific_v2_producer=producer,
                closed_scientific_snapshot=True,
            )
            assert repair.publication is not None
            try:
                repair.publication.prepare(state)
                repair.publish_manifest(state)
                repair.acknowledge_pending(state)
            finally:
                repair.publication.close()
            return state
        require(
            digest
            == object_digest(_request(paths, state, request["training_generation"])),
            "Stale or conflicting model activation request.",
        )
        require(
            runtime is not None
            and captured.metadata.get(BOOTSTRAP_EFFECTIVE_RUNTIME_METADATA_KEY)
            == state.metadata.get(BOOTSTRAP_EFFECTIVE_RUNTIME_METADATA_KEY),
            "Activation runtime admission changed before ownership.",
        )
        assert runtime is not None
        runner, effective = runtime
        from .continuous_publication import enabled as continuous_enabled
        from .learning_schedule import window

        if continuous_enabled(state) or window(state) is not None:
            from .learning_worker import monitored_identity

            monitored_identity()
        timing = ActivationPhaseTiming({
            "activation_request_sha256": digest,
            "attempt_id": request["accepted_training"]["attempt_id"],
            "training_descriptor_sha256": request["accepted_training"][
                "descriptor_sha256"
            ],
            "training_generation": request["training_generation"],
            "model_generation": request["candidate"]["generation"],
            "model_sha256": request["candidate"]["sha256"],
            "previous_model_generation": request["previous_model"]["generation"],
            "previous_model_sha256": request["previous_model"]["sha256"],
            "source_tree_generation": state.generation,
            "source_publication_id": request["expected_head"],
            "source_dataset_generation": None,
        })
        committed = False
        total: dict[str, object] = {}
        with timing.phase("setup"):
            head = publication_records(state.metadata)[-1]
            producer = dict(head["scientific_identity"]["producer"]["identity"])
            session = GrowthPatchReceiptSession(
                paths,
                runner,
                durable_generation_publication=True,
                scientific_v2_producer=producer,
                closed_scientific_snapshot=True,
            )
            publication = session.publication
            assert publication is not None
        try:
            attempt = 0
            while True:
                attempt_measurement = optional_measurement()
                with timing.phase("prepare"):
                    publication.prepare(state)
                with timing.phase("validate_state"):
                    session.validate_state(state)
                ownership.close()
                with timing.phase("initial.begin"):
                    retained = session.begin_cycle(None)
                assert state.latest_runtime_checkpoint_path is not None
                # The graph can keep lazy payloads from this original head after
                # publication closes its own predecessor/attempt pins at a drain.
                if active_growth_runtime() is None:
                    runtime_pins.enter_context(
                        capsule_lease(
                            paths.work_dir,
                            state.metadata[PUBLICATION_KEY]["head_id"],
                            version=publication.version,
                        )
                    )
                if not retained:
                    with (
                        timing.phase("initial.restore"),
                        torch.random.fork_rng(devices=[]),
                    ):
                        runner.load_or_create(
                            inside(
                                paths.work_dir, state.latest_runtime_checkpoint_path
                            ),
                            session.runtime_model_path(None),
                            effective,
                        )
                with timing.phase("initial.preflight"):
                    runner.validate_model_refresh_certificates()
                # No nested lease: the existing session methods require caller ownership.
                with (
                    timing.phase("patch.apply"),
                    growth_receipt_ownership(paths, wait=True),
                ):
                    state = _latest_activation_state(paths, state, request)
                    result = session.apply(state, effective)
                while result.patch_applied:
                    with timing.phase("drain.save"):
                        state = _save(
                            session,
                            runner,
                            state,
                            timing,
                            "drain.save",
                            request=request,
                        )
                    if queue.policy(state) is not None:
                        # Production is fenced for this entire activation. It is
                        # safe to acknowledge the old singleton before draining
                        # any queued continuation; no new old-model work appears.
                        with growth_receipt_ownership(paths, wait=True):
                            session.acknowledge_pending(state)
                    publication.prepare(state)
                    timing.set_source(
                        state.generation, state.metadata[PUBLICATION_KEY]["head_id"]
                    )
                    with timing.phase("post_drain.begin"):
                        retained = session.continue_activation_drain(state)
                        if not retained:
                            session.begin_cycle(None)
                    assert state.latest_runtime_checkpoint_path is not None
                    if not retained:
                        with (
                            timing.phase("post_drain.restore"),
                            torch.random.fork_rng(devices=[]),
                        ):
                            runner.load_or_create(
                                inside(
                                    paths.work_dir, state.latest_runtime_checkpoint_path
                                ),
                                session.runtime_model_path(None),
                                effective,
                            )
                    # The model-only switch validates this tree itself,
                    # before binding the evaluator. Full refresh needs this gate.
                    if request["policy"] != MODEL_ONLY_POLICY:
                        with timing.phase("post_drain.preflight"):
                            runner.validate_model_refresh_certificates()
                    if queue.policy(state) is None:
                        break
                    with growth_receipt_ownership(paths, wait=True):
                        state = _latest_activation_state(paths, state, request)
                        result = session.apply(state, effective)
                model = request["candidate"]
                with timing.phase("candidate.freeze"):
                    model_path = publication.freeze_model(model)
                refresh_measurement = optional_measurement()
                from chipiron.environments.morpion.players.evaluators.evaluator_input_cache import (
                    activation_inputs,
                )

                cache_source = (
                    state.generation,
                    state.metadata[PUBLICATION_KEY]["head_id"],
                )
                cache_observation: dict[str, Any] | None = None
                operation: dict[str, Any]
                if request["policy"] == MODEL_ONLY_POLICY:
                    switch_runtime = runner
                    require(
                        supports_runtime_capability(
                            switch_runtime, EvaluatorSwitchRuntime
                        ),
                        "Model-only activation requires the supported evaluator switch capability.",
                    )
                    assert supports_runtime_capability(
                        switch_runtime, EvaluatorSwitchRuntime
                    )
                    switch_runtime.switch_model_evaluator(model_path)
                    operation = {
                        "schema_version": 2,
                        "mode": MODEL_ONLY_MODE,
                        "switch": {
                            "scope": "future_direct_predictions",
                            "rewritten_nodes": 0,
                        },
                        "switch_performance": optional_finish(refresh_measurement),
                    }
                else:
                    refresh_runtime = runner
                    require(
                        supports_runtime_capability(
                            refresh_runtime, EvaluatorRefreshRuntime
                        ),
                        "Runtime capability does not support full-refresh activation.",
                    )
                    assert supports_runtime_capability(
                        refresh_runtime, EvaluatorRefreshRuntime
                    )
                    with activation_inputs(paths.work_dir) as cache_observation:
                        refresh = refresh_runtime.refresh_model_estimates(model_path)
                    operation = {
                        "refresh": asdict(refresh),
                        "refresh_performance": optional_finish(refresh_measurement),
                    }
                publication.activation = {
                    "request_sha256": digest,
                    "request": request,
                    "previous_head": state.metadata[PUBLICATION_KEY]["head_id"],
                    "previous_producer": producer,
                    **operation,
                }
                publication.active_evaluator = model
                publication.producer = {**producer, "evaluator": model["sha256"]}
                try:
                    with timing.phase("activation.save"):
                        state = _save(
                            session,
                            runner,
                            state,
                            timing,
                            "activation.save",
                            request=request,
                        )
                except _LateReevaluationError as late:
                    require(
                        attempt == 0 and not result.patch_applied,
                        "Another proposal replaced the retained activation drain.",
                    )
                    with suppress(Exception):
                        persist_stage_measurement(
                            paths.work_dir,
                            state.generation,
                            "activation.discarded",
                            {
                                **optional_finish(attempt_measurement),
                                "reason": "old_model_proposal_arrived",
                                "committed": False,
                            },
                        )
                    attempt += 1
                    state = late.state
                    publication.activation = None
                    # The sole create-only mailbox stays occupied. The next pass
                    # restores M1, drains these exact bytes once, and retains them
                    # through cutover. Thus there can be at most one discarded pass.
                    continue
                break
            committed = True
            timing.set_source(
                state.generation, state.metadata[PUBLICATION_KEY]["head_id"]
            )
            total = optional_finish(measurement)
            with suppress(Exception):  # Only the sink/logger, never computation.
                observation = total
                if cache_observation is not None:
                    observation = {
                        **total,
                        "evaluator_inputs": {
                            **cache_observation,
                            "activation_request_sha256": digest,
                            "source_tree_generation": cache_source[0],
                            "source_publication_id": cache_source[1],
                            "requested_source_publication_id": request["expected_head"],
                            "attempt_id": request["accepted_training"]["attempt_id"],
                            "training_generation": request["training_generation"],
                            "model_generation": model["generation"],
                            "model_sha256": model["sha256"],
                        },
                    }
                persist_stage_measurement(
                    paths.work_dir, state.generation, "activation", observation
                )
            return state
        finally:
            try:
                with timing.phase("cleanup.discard", outside=True):
                    session.finish_runtime(failed=sys.exc_info()[0] is not None)
                with timing.phase("cleanup.close", outside=True):
                    publication.close()
            finally:
                # Publication.committed updates this volatile state only AFTER the
                # durable run-state replace, even if its own cleanup then fails.
                # Read no authority again; unknown/precommit outcomes emit nothing.
                with suppress(Exception):
                    observed_state = state if committed else publication.state
                    if observed_state is not None:
                        observed_head = observed_state.metadata[PUBLICATION_KEY][
                            "generations"
                        ][-1]
                        if observed_head.get("activation_request_sha256") == digest:
                            timing.publish(
                                paths.work_dir,
                                observed_state.generation,
                                observed_head["id"],
                                total,
                                function_failed=sys.exc_info()[0] is not None,
                            )


def activate_selected_round_automatically(paths: MorpionBootstrapPaths) -> None:
    """Opt-in Growth boundary: persist and retry the ordinary atomic request exactly."""
    from .execution_profile import require_workspace_profile

    require_workspace_profile(paths)
    from .managed_sessions import require_managed_execution

    require_managed_execution(paths)
    from .derived.provenance import atomic_json
    from .learning_policy import policy_from_metadata
    from .training_publication import ACCEPTED, _proposal

    config = load_bootstrap_config(paths.bootstrap_config_path)
    policy = policy_from_metadata(config.metadata)
    require(
        policy is not None and policy.automatic_activation,
        "Automatic activation requires explicit persisted experiment authorization.",
    )
    state = load_bootstrap_run_state(paths.run_state_path)
    if state.metadata.get("experiment_termination") is not None:
        return
    from .continuous_publication import enabled as continuous_enabled

    if continuous_enabled(state):
        # Deferred runtime import: both modules are initialized before this call.
        from .promotion import activate_at_boundary  # pylint: disable=cyclic-import

        activate_at_boundary(paths)
        return
    from .learning_schedule import wait_reason, window

    if window(state) is not None and wait_reason(state) != "await_learning_resolution":
        return
    directory = paths.pipeline_dir / "automatic_activation"
    # Preserve original requests and any explicit M1-drain renewals. A committed
    # member finishes its entire chain; no old request is reactivated afterward.
    chains: dict[int, list[dict[str, Any]]] = {}
    for path in sorted(directory.glob("generation_*.json")):
        request = read_object(path)
        chains.setdefault(request["training_generation"], []).append(request)
    positions = {r["id"]: i for i, r in enumerate(publication_records(state.metadata))}
    for requests in chains.values():
        committed = {
            r.get("activation_request_sha256")
            for r in publication_records(state.metadata)
        }
        if any(object_digest(r) in committed for r in requests):
            continue
        require(
            all(r["expected_head"] in positions for r in requests),
            "Unknown automatic request head.",
        )
        request = max(requests, key=lambda r: positions[r["expected_head"]])
        if request["expected_head"] != state.metadata[PUBLICATION_KEY]["head_id"]:
            with growth_receipt_ownership(paths):
                state = load_bootstrap_run_state(paths.run_state_path)
                request = _renew_automatic_request_after_drain(paths, state, request)
                renewed_path = directory / (
                    f"generation_{request['training_generation']:06d}"
                    f".recovery_{request['expected_head']}.json"
                )
                if renewed_path.exists():
                    require(
                        read_object(renewed_path) == request,
                        "Conflicting automatic renewal.",
                    )
                else:
                    atomic_json(renewed_path, request)
        state = activate_model(paths, request)
    accepted = [r for r in publication_records(state.metadata) if ACCEPTED in r]
    if not accepted:
        return
    latest = accepted[-1]
    proposal = _proposal(paths, latest[ACCEPTED])
    decision = proposal["status"]["metadata"].get("continual_selection")
    require(
        isinstance(decision, dict),
        "Automatic activation requires a continual selection decision.",
    )
    if not decision["activation_eligible"]:
        if window(state) is not None:
            from .learning_schedule import close_window, validate_resolution
            from .run_state import save_bootstrap_run_state

            with growth_receipt_ownership(paths):
                state = load_bootstrap_run_state(paths.run_state_path)
                # A concurrent resolver may already have closed this slot.
                data = window(state)
                if (
                    data is not None
                    and data["active"] is not None
                    and data["active"]["source"]["generation"] == latest["generation"]
                ):
                    from .learning_worker import monitored_identity

                    monitored_identity()
                    validate_resolution(paths, state, latest["generation"])
                    state = close_window(
                        state, outcome={"outcome": "retained", "decision": decision}
                    )
                    save_bootstrap_run_state(state, paths.run_state_path, durable=True)
        return
    path = directory / f"generation_{latest['generation']:06d}.json"
    if path.exists():
        return  # The exact request above was already committed or recovered.
    if committed_evaluator(paths.work_dir, state)[0] != decision["incumbent"]["model"]:
        # A learner may finish on the M1 receipt-drain head while an interrupted
        # M1->M2 request is recovered. Its old-incumbent comparison cannot justify
        # another activation. Keep M2 and let ordinary Growth/Dataset continue.
        LOGGER.info(
            "[activation] selection_superseded generation=%s reason=incumbent_changed",
            latest["generation"],
        )
        return
    with growth_receipt_ownership(paths):
        state = load_bootstrap_run_state(paths.run_state_path)
        accepted_now = [r for r in publication_records(state.metadata) if ACCEPTED in r]
        require(
            accepted_now[-1][ACCEPTED] == latest[ACCEPTED],
            "A newer selection superseded this round.",
        )
        if path.exists():
            return
        request = _request(paths, state, latest["generation"])
        directory.mkdir(parents=True, exist_ok=True)
        atomic_json(path, request)
    activate_model(paths, request)


def _renew_automatic_request_after_drain(
    paths: MorpionBootstrapPaths,
    state: MorpionBootstrapRunState,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Use the existing new-request contract only after one unchanged M1 drain.

    Caller owns Growth. No candidate, selection, policy or runtime is retargeted;
    the original file remains evidence. Arbitrary stale requests still fail.
    """
    from .sharded_training_reader import ShardedTrainingGenerationView

    records = publication_records(state.metadata)
    require(
        len(records) >= 2
        and records[-2]["id"] == request["expected_head"]
        and records[-1]["parent_id"] == request["expected_head"]
        and "activation_request_sha256" not in records[-1]
        and records[-1]["scientific_identity"]["producer"]
        == records[-2]["scientific_identity"]["producer"]
        and any(
            r.committed_generation == state.generation
            for r in receipt_ledger(state).values()
        ),
        "Stale automatic request is not an adjacent M1 receipt drain.",
    )
    renewed = _request(paths, state, request["training_generation"])
    changed = {"expected_head", "expected_cursor_sha256", "receipt_ledger_sha256"}
    require(
        {k: v for k, v in renewed.items() if k not in changed}
        == {k: v for k, v in request.items() if k not in changed},
        "Automatic renewal would retarget the accepted candidate or policy.",
    )
    # A Growth publication can also accept a numeric receipt. Compare all static
    # scientific fields and visit counts, so such a head cannot masquerade as a
    # receipt-only boundary. Owned disposable indices keep this rare audit bounded.
    with (
        TemporaryDirectory(prefix="morpion-activation-recovery-") as scratch,
        ShardedTrainingGenerationView(
            inside(paths.work_dir, records[-2]["tree_snapshot_path"]),
            cache_dir=Path(scratch) / "old",
            allow_closed_snapshot=True,
        ) as old,
        ShardedTrainingGenerationView(
            inside(paths.work_dir, records[-1]["tree_snapshot_path"]),
            cache_dir=Path(scratch) / "new",
            allow_closed_snapshot=True,
        ) as new,
    ):
        for left, right in zip_longest(
            old.iter_nodes_in_export_order(), new.iter_nodes_in_export_order()
        ):
            require(
                left is not None and right is not None,
                "Growth changed the activation tree.",
            )
            assert left is not None and right is not None
            static = (
                "node_id",
                "parent_ids",
                "child_ids",
                "depth",
                "state_ref_payload",
                "is_terminal",
                "visit_count",
            )
            require(
                all(getattr(left, field) == getattr(right, field) for field in static),
                "Growth changed the activation tree.",
            )
    return renewed
