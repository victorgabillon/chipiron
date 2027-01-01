"""Real continuous Dataset authority never falls back to the recovery head.

The four-node domain fixture supplies legal rows and observed-origin examples.
Only kernel participant registration is replaced: process-registration behavior
has independent tests. Source lookup, managed execution, claims, original clocks,
resource admission, continuous transitions and result attachment remain real.
"""

import copy
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import continuous_dataset as dataset
from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import (
    continuous_transitions as transitions,
)
from chipiron.environments.morpion.bootstrap import (
    dataset_publication as fenced_dataset,
)
from chipiron.environments.morpion.bootstrap import (
    live_inputs,
    live_source,
    live_state,
    managed_sessions,
    prepared_dataset,
    run_state,
)
from chipiron.environments.morpion.bootstrap import prepared_dataset_storage as storage
from chipiron.environments.morpion.bootstrap import training_publication as training
from chipiron.environments.morpion.bootstrap import worker_result_io as results
from chipiron.environments.morpion.bootstrap.checkpoint_patch_receipts import (
    RECEIPTS_METADATA_KEY,
)
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    bootstrap_config_sha256,
    save_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import (
    Budget,
    ControlRecord,
    JobRecord,
    Policy,
    Source,
)
from chipiron.environments.morpion.bootstrap.control import MorpionBootstrapControl
from chipiron.environments.morpion.bootstrap.dataset_publication import dataset_options
from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    PUBLICATION_KEY,
    growth_receipt_ownership,
    object_digest,
)
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.managed_sessions import (
    KEY as MANAGED,
)
from chipiron.environments.morpion.bootstrap.managed_sessions import (
    begin_owned,
    capability,
    enroll,
)
from chipiron.environments.morpion.bootstrap.persistent_worker_state import (
    monitored_identity,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionPipelineDatasetStatusArtifact,
    MorpionPipelineGenerationManifest,
)
from chipiron.environments.morpion.bootstrap.pipeline_claims import claim_pipeline_stage
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
    initial_transaction,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
    load_bootstrap_run_state,
    save_bootstrap_run_state,
)
from chipiron.environments.morpion.learning.tree_to_dataset import (
    load_morpion_supervised_rows_metadata,
)
from tests.environments.test_morpion_continuous_runtime import candidate_family
from tests.environments.test_morpion_learning_schedule import monitored as monitored
from tests.environments.test_morpion_live_input_authentication import _prepare
from tests.environments.test_morpion_live_input_authentication import (
    live_fixture as live_fixture,
)

if TYPE_CHECKING:
    from types import SimpleNamespace

    from chipiron.environments.morpion.bootstrap.run_state import (
        MorpionBootstrapRunState,
    )


def _commit(
    fixture: SimpleNamespace, proposed: MorpionBootstrapRunState, *, role: str
) -> MorpionBootstrapRunState:
    """Publish through the actual owner without saving recovery state."""
    root = live_state.admit_owned(
        fixture.paths,
        fixture.incarnation,
        role,
        fixture.identity,
        f"{role}-{time.monotonic_ns()}",
    )
    accepted = live_state.accept_owned(
        fixture.paths,
        fixture.incarnation,
        role,
        fixture.identity,
        root["workers"][role]["job"],
        root["revision"],
        proposed,
    )
    return live_state.scientific_state(accepted)


@pytest.fixture
def consumer(
    live_fixture: SimpleNamespace,
    monitored: None,
    monkeypatch: pytest.MonkeyPatch,
) -> SimpleNamespace:
    """Small real context4 launch plus a newly admitted immutable live source."""
    del monitored  # The fixture establishes actual monitor ancestry in this process.
    f = live_fixture
    monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
    monkeypatch.delenv("CHIPIRON_SHARED_PREPARATION_REUSE", raising=False)
    monkeypatch.setenv("MORPION_RESOURCE_MONITOR_SESSION", "4242")
    monkeypatch.setattr(live_state, "require_live_participants", lambda _workers: None)
    limits = MorpionContinualLearningPolicy(
        automatic_activation=True,
        max_elapsed_seconds=600,
        min_available_ram_mb=1,
        min_free_disk_mb=1,
        max_workspace_mb=1024,
        max_scratch_mb=256,
    )
    policy = Policy()
    f.args = replace(
        f.args,
        continual_learning=limits,
        learning_schedule=policy,
        pipeline_mode="artifact_pipeline",
        runtime_checkpoint_format="sharded",
        training_export_mode="sharded",
        save_after_seconds=0.0,
        evaluators_config=candidate_family(),
    )
    config = bootstrap_config_from_args(f.args)
    config = replace(
        config, metadata={**config.metadata, MANAGED: capability(f.paths.work_dir)}
    )
    save_bootstrap_config(config, f.paths.bootstrap_config_path)
    digest = bootstrap_config_sha256(config)
    # Managed launch accounting needs a previous root identity, but this test
    # deliberately provides no readable capsule. Consumer authority must use the
    # subsequently accepted live descriptor, never this recovery-only anchor.
    anchor = {
        "id": "0" * 32,
        "generation": 1,
        "parent_id": None,
        "publication_version": 3,
        "descriptor_sha256": "0" * 64,
    }
    initial = replace(
        initialize_bootstrap_run_state(),
        generation=1,
        metadata={
            live_state.KEY: {"mode": "live"},
            "bootstrap_config_hash": digest,
            TRANSACTION_KEY: initial_transaction(),
            RECEIPTS_METADATA_KEY: {"schema_version": 2, "receipts": []},
            fenced_dataset.KEY: fenced_dataset.CONTRACT,
            training.KEY: training.CONTRACT,
            PUBLICATION_KEY: {
                "schema_version": 3,
                "head_id": anchor["id"],
                "generations": [anchor],
            },
            "continual_learning": {
                "schema_version": 4,
                "learning_schedule_sha256": policy.digest(),
            },
        },
    )
    frame = transitions.initialize(
        object_digest(results.workspace_epoch(initial)), digest, policy=policy
    )
    initial = replace(
        initial,
        metadata={**initial.metadata, publication.KEY: frame.state.to_metadata()},
    )
    save_bootstrap_run_state(
        enroll(config, initial), f.paths.run_state_path, durable=True
    )
    with growth_receipt_ownership(f.paths):
        pass  # Establish the existing ownership file before managed begin.
    begin_owned(f.paths, config, "4242", time.monotonic(), 600)
    f.identity = monitored_identity()
    now = time.monotonic()
    with growth_receipt_ownership(f.paths):
        root = live_state.create_owned(
            f.paths,
            load_bootstrap_run_state(f.paths.run_state_path),
            {role: f.identity for role in live_state.ROLES},
            deadline=now + 600,
            last_cut_started=now,
            max_loss_seconds=300,
            reserve_seconds=30,
        )
        f.incarnation = root["incarnation"]
        state = live_state.scientific_state(root)
        f.context = {
            **f.context,
            "incarnation": f.incarnation,
            "generation": 2,
            "cycle": 1,
            "incumbent_epoch": 0,
            "bootstrap_config_hash": digest,
            "producer": {
                "revision": "fixture",
                "config_sha256": digest,
                "evaluator": "a" * 64,
            },
            "model": {"sha256": "a" * 64},
        }
        f.mixed = live_inputs.live_dataset_source(
            f.context,
            f.args,
            current_origins=f.durable.current,
            origins=f.durable.origins,
            creation_generations=f.source.creation_generations,
        )
        f.rows_ref = _prepare(f)
        record = live_source.prepare_source(
            f.paths,
            state,
            incarnation=f.incarnation,
            producer=f.context["producer"],
            model=f.context["model"],
            inputs={live_inputs.INPUT_NAME: f.rows_ref},
            cycle=1,
            incumbent_epoch=0,
        )
        proposed = replace(
            state,
            generation=2,
            cycle_index=0,
            metadata={
                **state.metadata,
                live_state.KEY: {**state.metadata[live_state.KEY], "sources": [record]},
            },
        )
        state = _commit(f, proposed, role="growth")
        f.source_record = copy.deepcopy(record)
        f.source_identity = Source.from_metadata(record["source"])
        offered = publication.apply_owned(
            f.paths,
            state,
            dataset.boundary(f.paths, state),
            transitions.Offer(f.source_identity),
        )
        assert not isinstance(offered, transitions.NoWork)
        f.state = _commit(f, offered, role="growth")
    f.recovery = f.paths.run_state_path.read_bytes()
    return f


def _admit(f: SimpleNamespace) -> tuple[MorpionBootstrapRunState, dict[str, Any]]:
    """Use actual monitored claim, budget and admission checks under ownership."""
    generation = f.source_identity.generation
    status = f.paths.pipeline_dir / "worker_processes/dataset_worker.json"
    atomic_json(
        status,
        {
            "identity": f.identity,
            "phase": "running",
            "job_started_monotonic_s": time.monotonic(),
        },
    )
    claim = claim_pipeline_stage(
        generation=generation,
        stage="dataset",
        claim_path=f.paths.pipeline_dataset_claim_path_for_generation(generation),
        ttl_seconds=600,
        metadata={"learning_worker": f.identity},
    )
    f.manifest = MorpionPipelineGenerationManifest(
        generation=generation,
        created_at_utc="2026-12-27T00:00:00Z",
    )
    state, f.attempt = fenced_dataset.admit_dataset_owned(
        f.paths,
        f.state,
        f.args,
        f.manifest,
        claim,
    )
    admission = f.attempt.admission
    previous = live_state.read_owned(f.paths, f.incarnation)
    root = live_state.admit_owned(
        f.paths,
        f.incarnation,
        "dataset_worker",
        f.identity,
        admission["attempt_id"],
        proposed=state,
        expected_revision=previous["revision"],
    )
    return live_state.scientific_state(root), admission


def _prepare_live_dataset(f: SimpleNamespace) -> None:
    """Prepare real native inputs from live rows without advancing the recovery head."""
    with growth_receipt_ownership(f.paths):
        state, admission = _admit(f)
        job = dataset.admitted(f.paths, state, admission)
        assert publication.previous_admission(f.paths, state, job) == admission
        assert (
            live_inputs.accepted_dataset_input(
                f.paths, state, f.source_identity, dataset_options(f.args)
            )
            == f.target
        )
        assert admission["schema_version"] == 3
        output = f.attempt.rows_path
        output.write_bytes(f.target.read_bytes())
        live_inputs.authenticate_dataset_rows(
            f.paths, state, f.source_identity, output, dataset_options(f.args)
        )
        metadata = {
            "dataset_rows": load_morpion_supervised_rows_metadata(output)["num_rows"],
            "dataset_rows_bytes": output.stat().st_size,
        }
        completed = replace(f.manifest, dataset_status="done", metadata=metadata)
        status = MorpionPipelineDatasetStatusArtifact(
            generation=f.source_identity.generation,
            status="done",
            updated_at_utc="2026-12-27T00:00:01Z",
            metadata=metadata,
        )
        accepted = fenced_dataset.publish_dataset(
            f.paths, f.attempt, completed, status, state=state
        )
        proposal = results.read_proposal(
            f.paths, accepted, namespace=results.DATASET_NAMESPACE
        )
        assert proposal["admission"] == admission
        assert set(proposal) == {
            "admission",
            "rows_sha256",
            "rows_bytes",
            "manifest",
            "status",
        }
        assert not output.exists()  # The private directory was atomically published.
        # Admission preserves the original resource reservation and clock through
        # the later native preparation outside publication ownership.
        proposed = fenced_dataset.accept_dataset_owned(
            f.paths, state, accepted, preparation_args=f.args
        )
        previous = live_state.read_owned(f.paths, f.incarnation)
        root = live_state.accept_owned(
            f.paths,
            f.incarnation,
            "dataset_worker",
            f.identity,
            admission["attempt_id"],
            previous["revision"],
            proposed,
            finish=False,
        )
        state = live_state.scientific_state(root)
        assert root["workers"]["dataset_worker"]["job"] == admission["attempt_id"]
        assert (
            fenced_dataset.accept_dataset_owned(
                f.paths, state, accepted, preparation_args=f.args
            )
            == state
        )
        frame = publication.load_frame(f.paths, state)
        assert frame.state.dataset_job is not None
        prepared = publication.read_record(
            f.paths, frame.state.dataset_job, frame.context
        )
        assert isinstance(prepared, JobRecord) and prepared.payload.stage == "PREPARE"
        assert prepared.payload.accepted_dataset is not None
        assert prepared.payload.accepted_dataset.to_metadata() == accepted
        record = results.publication_record(state, f.source_identity.generation)
        assert record["source"] == f.source_record["source"]
        assert record["descriptor"] == f.source_record["descriptor"]
        assert record["accepted_dataset"] == accepted
        budget = publication.read_record(f.paths, job.payload.budget, frame.context)
        assert isinstance(budget, ControlRecord) and isinstance(budget.payload, Budget)
        clock = publication.read_ref(f.paths, budget.payload.clock_evidence)
        operational = storage.entries(state)[accepted["descriptor_sha256"]]
        assert operational["deadline"] == clock["deadline"]
        assert operational["utc_deadline"] == clock["utc_deadline"]

    def read_current() -> MorpionBootstrapRunState:
        return live_state.scientific_state(
            live_state.read_owned(f.paths, f.incarnation)
        )

    def publish_owned(proposed: MorpionBootstrapRunState) -> None:
        current = live_state.read_owned(f.paths, f.incarnation)
        live_state.accept_owned(
            f.paths,
            f.incarnation,
            "dataset_worker",
            f.identity,
            admission["attempt_id"],
            current["revision"],
            proposed,
            finish=False,
        )

    ready = prepared_dataset.prepare_continuous(
        f.paths,
        f.args,
        prepared,
        read_current=read_current,
        publish_owned=publish_owned,
    )
    with growth_receipt_ownership(f.paths):
        current = live_state.read_owned(f.paths, f.incarnation)
        actual = live_state.scientific_state(current)
        frame = publication.load_frame(f.paths, actual)
        assert frame.state.dataset_job is None and frame.state.ready is not None
        assert (
            publication.read_record(f.paths, frame.state.ready, frame.context) == ready
        )
        inputs = storage.entries(actual)[accepted["descriptor_sha256"]]
        assert inputs["phase"] == "COMPLETE"
        assert inputs["deadline"] == operational["deadline"]
        assert inputs["utc_deadline"] == operational["utc_deadline"]
        assert current["workers"]["dataset_worker"]["job"] == admission["attempt_id"]
        live_state.finish_job_owned(
            f.paths,
            f.incarnation,
            "dataset_worker",
            f.identity,
            admission["attempt_id"],
        )
    assert f.paths.run_state_path.read_bytes() == f.recovery


def test_real_live_dataset_admission_and_acceptance_share_one_authority(
    consumer: SimpleNamespace,
) -> None:
    """Native preparation follows the admitted live Dataset and original clock."""
    _prepare_live_dataset(consumer)


def _prepare_live_training(
    f: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> MorpionBootstrapRunState:
    """Share the actual tiny accepted cohort and all its authority assertions."""
    from chipiron.environments.morpion.bootstrap.continuous_resources import (
        output_remaining,
    )
    from chipiron.utils.bounded_output import output_allowance

    _prepare_live_dataset(f)

    def no_recovery(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("Live consumer read the older recovery head")

    for module in (
        training,
        prepared_dataset,
        managed_sessions,
        run_state,
        publication,
    ):
        monkeypatch.setattr(module, "load_bootstrap_run_state", no_recovery)
    control = MorpionBootstrapControl()
    evaluators = f.args.resolved_evaluators_config()
    config = training.configuration(f.args, evaluators, control)
    atomic_json(
        f.paths.pipeline_dir / "worker_processes/training_worker.json",
        {
            "identity": f.identity,
            "phase": "running",
            "job_started_monotonic_s": time.monotonic(),
        },
    )

    def read_current() -> MorpionBootstrapRunState:
        return live_state.scientific_state(
            live_state.read_owned(f.paths, f.incarnation)
        )

    def publish_owned(proposed: MorpionBootstrapRunState) -> None:
        current = live_state.read_owned(f.paths, f.incarnation)
        live_state.accept_owned(
            f.paths,
            f.incarnation,
            "training_worker",
            f.identity,
            attempt.admission["attempt_id"],
            current["revision"],
            proposed,
            finish=False,
        )

    with growth_receipt_ownership(f.paths):
        previous = live_state.read_owned(f.paths, f.incarnation)
        state = live_state.scientific_state(previous)
        manifest = fenced_dataset.project_dataset(
            f.paths, state, f.source_identity.generation, f.manifest, verify_rows=True
        )
        claim = claim_pipeline_stage(
            generation=manifest.generation,
            stage="training",
            claim_path=f.paths.pipeline_training_claim_path_for_generation(
                manifest.generation
            ),
            ttl_seconds=600,
            metadata={"learning_worker": f.identity},
        )
        admitted, attempt = training.admit_training_owned(
            f.paths, state, manifest, config, claim
        )
        root = live_state.admit_owned(
            f.paths,
            f.incarnation,
            "training_worker",
            f.identity,
            attempt.admission["attempt_id"],
            proposed=admitted,
            expected_revision=previous["revision"],
        )
        admitted = live_state.scientific_state(root)
        output_bytes = output_remaining(f.paths, attempt.admission, state=admitted)

    with (
        output_allowance(attempt.directory, output_bytes),
        prepared_dataset.borrow(
            f.paths,
            f.args,
            attempt.admission,
            read_current=read_current,
            publish_owned=publish_owned,
        ) as borrowed,
    ):
        assert borrowed is not None
        status = training.compute_training_status(
            f.args,
            f.paths,
            manifest,
            attempt,
            admitted_state=admitted,
            borrowed_inputs=borrowed,
            evaluators=evaluators,
            control=control,
        )
        reference = training.publish_training(f.paths, attempt, status, state=admitted)
    with growth_receipt_ownership(f.paths):
        current = live_state.read_owned(f.paths, f.incarnation)
        proposed = training.accept_training_owned(
            f.paths, live_state.scientific_state(current), reference
        )
        accepted = live_state.accept_owned(
            f.paths,
            f.incarnation,
            "training_worker",
            f.identity,
            attempt.admission["attempt_id"],
            current["revision"],
            proposed,
        )
        actual = live_state.scientific_state(accepted)
        assert training.accept_training_owned(f.paths, actual, reference) == actual
        assert accepted["workers"]["training_worker"]["job"] is None
        record = results.publication_record(actual, manifest.generation)
        assert record["accepted_training"] == reference
        assert len(record["continuous_consumed"]) == 1
        parents = training.latest_candidate_parents(
            f.paths, actual, list(evaluators.evaluators)
        )
        assert set(parents) == set(evaluators.evaluators)
        for parent in parents.values():
            assert parent is not None and parent["accepted_training"] == reference
            bundle = f.paths.work_dir / parent["model"]["path"]
            assert (bundle / "param.pt").is_file()
            assert (bundle / "optimizer.pt").is_file()
        assert actual.active_evaluator_name == admitted.active_evaluator_name
        assert actual.generation == admitted.generation
    assert f.paths.run_state_path.read_bytes() == f.recovery
    return actual


def test_live_training_consumes_and_accepts_without_reading_recovery(
    consumer: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real two-candidate cohort uses Ready, own parents and one live acceptance."""
    _prepare_live_training(consumer, monkeypatch)


@pytest.mark.parametrize("damage", ["stale", "incarnation", "descriptor"])
def test_live_consumer_refuses_stale_or_replaced_authority(
    consumer: SimpleNamespace, damage: str
) -> None:
    """A valid old context cannot recover authority from the unchanged disk root."""
    f = consumer
    stale = f.state
    with growth_receipt_ownership(f.paths):
        if damage == "stale":
            _admit(f)
        elif damage == "incarnation":
            stale = replace(
                stale,
                metadata={
                    **stale.metadata,
                    live_state.KEY: {
                        **stale.metadata[live_state.KEY],
                        "incarnation": "retired-incarnation",
                    },
                },
            )
        else:
            descriptor = f.paths.work_dir / f.source_record["descriptor"]["path"]
            descriptor.write_text("{}", encoding="utf-8")
        before = live_state.root_path(f.paths).read_bytes()
        with pytest.raises(ValueError):
            if damage == "descriptor":
                publication.authenticate_source(f.paths, stale, f.source_identity)
            else:
                publication.apply_owned(
                    f.paths,
                    stale,
                    dataset.boundary(f.paths, stale),
                    transitions.Admission(False),
                )
        assert live_state.root_path(f.paths).read_bytes() == before
    assert f.paths.run_state_path.read_bytes() == f.recovery


@pytest.mark.parametrize("key", ["source", "descriptor", "unrelated"])
def test_live_consumer_annotations_cannot_replace_source_identity(
    consumer: SimpleNamespace, key: str
) -> None:
    """Generic result attachment cannot rewrite the actual input or add new wires."""
    f = consumer
    with pytest.raises(ValueError):
        results.with_accepted_result(
            f.state,
            f.source_identity.generation,
            key,
            {"attempt_id": "c" * 32, "descriptor_sha256": "d" * 64},
        )
    assert (
        live_source.record_at(f.state, f.source_identity.generation) == f.source_record
    )
