"""Logical input bytes need accepted authority and never claim checkpoint identity."""

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import live_source, live_state
from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    bootstrap_config_sha256,
    save_bootstrap_config,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import Policy, Source
from chipiron.environments.morpion.bootstrap.continuous_publication import put_proof
from chipiron.environments.morpion.bootstrap.continuous_transitions import initialize
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    object_digest,
)
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.live_state import KEY
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
    initial_transaction,
)
from chipiron.environments.morpion.bootstrap.run_state import (
    initialize_bootstrap_run_state,
)
from chipiron.environments.morpion.bootstrap.worker_result_io import workspace_epoch
from tests.environments.test_morpion_continuous_runtime import candidate_family

if TYPE_CHECKING:
    from pathlib import Path


def test_orphan_or_changed_input_descriptor_cannot_become_authority(
    tmp_path: Path,
) -> None:
    """Only the exact record accepted by the scientific owner grants consumer input."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    config, model = "a" * 64, "b" * 64
    state = replace(
        initialize_bootstrap_run_state(),
        metadata={KEY: {"mode": "live"}, "bootstrap_config_hash": config},
    )
    input_ref = put_proof(paths, {"fixture": "owner-created selected facts"})
    record = live_source.prepare_source(
        paths,
        state,
        incarnation="run-1",
        producer={"config_sha256": config, "evaluator": model},
        model={"sha256": model},
        inputs={"selected": input_ref},
        cycle=1,
        incumbent_epoch=0,
    )
    source = Source.from_metadata(record["source"])
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        live_source.read_source(paths, state, source)
    accepted = replace(
        state,
        generation=1,
        cycle_index=0,
        metadata={**state.metadata, KEY: {"mode": "live", "sources": [record]}},
    )
    descriptor = live_source.read_source(paths, accepted, source)
    assert descriptor["inputs"]["selected"] == input_ref.to_metadata()
    assert "checkpoint_sha256" not in descriptor
    assert descriptor["contract"] == "live_scientific_v1"
    with pytest.raises(ValueError, match="identity differs"):
        live_source.read_source(paths, accepted, replace(source, incumbent_epoch=1))
    path = paths.work_dir / record["descriptor"]["path"]
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="bytes changed"):
        live_source.read_source(paths, accepted, source)


def test_continuous_source_uses_live_identity_and_actual_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing continuous scheduling binds a logical source without a fake capsule."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    policy = Policy()
    monkeypatch.setenv("CHIPIRON_SHARED_PREPARATION", "1")
    config = bootstrap_config_from_args(
        MorpionBootstrapArgs(
            work_dir=tmp_path,
            learning_schedule=policy,
            continual_learning=MorpionContinualLearningPolicy(
                automatic_activation=True
            ),
            pipeline_mode="artifact_pipeline",
            runtime_checkpoint_format="sharded",
            training_export_mode="sharded",
            save_after_seconds=0.0,
            evaluators_config=candidate_family(),
        )
    )
    save_bootstrap_config(config, paths.bootstrap_config_path)
    digest, model = bootstrap_config_sha256(config), "b" * 64
    previous = replace(
        initialize_bootstrap_run_state(),
        metadata={
            KEY: {"mode": "live"},
            "bootstrap_config_hash": digest,
            TRANSACTION_KEY: initial_transaction(),
            "continual_learning": {
                "schema_version": 4,
                "learning_schedule_sha256": policy.digest(),
            },
        },
    )
    frame = initialize(object_digest(workspace_epoch(previous)), digest, policy=policy)
    previous = replace(
        previous,
        metadata={**previous.metadata, publication.KEY: frame.state.to_metadata()},
    )
    record = live_source.prepare_source(
        paths,
        previous,
        incarnation="actual-policy",
        producer={"config_sha256": digest, "evaluator": model},
        model={"sha256": model},
        inputs={"selected": put_proof(paths, {"facts": []})},
        cycle=1,
        incumbent_epoch=0,
    )
    accepted = replace(
        previous,
        generation=1,
        cycle_index=0,
        metadata={**previous.metadata, KEY: {"mode": "live", "sources": [record]}},
    )
    source = publication.source(paths, accepted, 1)
    assert source == Source.from_metadata(record["source"])
    assert publication.authenticate_source(paths, accepted, source) == record
    assert "generation_publication" not in accepted.metadata
    with pytest.raises(ValueError, match="scientific clocks"):
        publication.source(paths, replace(accepted, cycle_index=-1), 1)


def _input_source(tmp_path: Path, *, legacy: str | None = None) -> tuple[Any, ...]:
    """Accept one small source; bytes alone never stand in for source authority."""
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path)
    digest, model = "a" * 64, "b" * 64
    previous = replace(
        initialize_bootstrap_run_state(),
        metadata={KEY: {"mode": "live"}, "bootstrap_config_hash": digest},
    )
    rows = put_proof(paths, {"fixture": "immutable selected rows"})
    inputs = {"model_bundle": put_proof(paths, {"fixture": "model binding"})}
    if legacy is not None:
        inputs[legacy] = rows
    record = live_source.prepare_source(
        paths,
        previous,
        incarnation="input-fixture",
        producer={"config_sha256": digest, "evaluator": model},
        model={"sha256": model},
        inputs=inputs,
        cycle=1,
        incumbent_epoch=0,
    )
    state = replace(
        previous,
        generation=1,
        cycle_index=0,
        metadata={**previous.metadata, KEY: {"mode": "live", "sources": [record]}},
    )
    return paths, state, Source.from_metadata(record["source"]), record, rows


@pytest.mark.parametrize("name", ["dataset_rows", "reevaluation_nodes"])
def test_growth_input_annotation_keeps_original_descriptor_and_source(
    tmp_path: Path, name: str
) -> None:
    """Deferred bytes are single-write Growth observations of the original Source."""
    paths, state, source, record, rows = _input_source(tmp_path)
    descriptor_path = paths.work_dir / record["descriptor"]["path"]
    original_bytes = descriptor_path.read_bytes()
    original = live_source.read_source(paths, state, source)
    assert live_source.input_reference(paths, state, source, name) is None
    annotated = {**record, name: rows.to_metadata()}
    live_state._validate_sources([record], [annotated], "growth", 1, 1)
    accepted = replace(
        state,
        metadata={**state.metadata, KEY: {"mode": "live", "sources": [annotated]}},
    )
    assert live_source.input_reference(paths, accepted, source, name) == rows
    assert live_source.read_source(paths, accepted, source) == original
    assert descriptor_path.read_bytes() == original_bytes
    assert annotated["source"] == record["source"] == source.to_metadata()
    for role in ("dataset_worker", "training_worker", "reevaluation"):
        with pytest.raises(ValueError, match="reassigned"):
            live_state._validate_sources([record], [annotated], role, 1, 1)
    changed = put_proof(paths, {"fixture": "different input"})
    with pytest.raises(ValueError, match="reassigned"):
        live_state._validate_sources(
            [annotated], [{**annotated, name: changed.to_metadata()}], "growth", 1, 1
        )


@pytest.mark.parametrize("name", ["dataset_rows", "reevaluation_nodes"])
def test_legacy_and_deferred_input_cannot_conflict(tmp_path: Path, name: str) -> None:
    """A new annotation cannot override bytes already bound by the descriptor."""
    paths, state, source, record, rows = _input_source(tmp_path, legacy=name)
    assert live_source.input_reference(paths, state, source, name) == rows
    record[name] = rows.to_metadata()
    assert live_source.input_reference(paths, state, source, name) == rows
    record[name] = put_proof(paths, {"fixture": "substitution"}).to_metadata()
    with pytest.raises(ValueError, match="Conflicting"):
        live_source.input_reference(paths, state, source, name)


@pytest.mark.parametrize("damage", ["type", "bytes", "symlink"])
def test_deferred_input_requires_exact_regular_file(
    tmp_path: Path, damage: str
) -> None:
    """Accepted annotation names cannot bless malformed or replaced file evidence."""
    paths, state, source, record, rows = _input_source(tmp_path)
    record["dataset_rows"] = rows.to_metadata()
    if damage == "type":
        record["dataset_rows"] = None
    elif damage == "bytes":
        (paths.work_dir / rows.path).write_text("changed")
    else:
        target = paths.work_dir / rows.path
        donor = tmp_path / "donor"
        donor.write_bytes(target.read_bytes())
        target.unlink()
        target.symlink_to(donor)
    with pytest.raises(ValueError):
        live_source.input_reference(paths, state, source, "dataset_rows")


@pytest.mark.parametrize(
    "role,name",
    [("dataset_worker", "dataset_rows"), ("reevaluation", "reevaluation_nodes")],
)
def test_input_request_is_idempotent_and_requires_matching_growth_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, name: str
) -> None:
    """Operational demand changes neither scientific state nor its original clocks."""
    paths, state, source, _, _ = _input_source(tmp_path)
    descriptor = live_source.read_source(paths, state, source)
    next_record = live_source.prepare_source(
        paths,
        state,
        incarnation="input-fixture",
        producer=descriptor["producer"],
        model=descriptor["model"],
        inputs={"model_bundle": put_proof(paths, {"fixture": "next model binding"})},
        cycle=2,
        incumbent_epoch=0,
    )
    state = replace(
        state,
        generation=2,
        cycle_index=1,
        metadata={
            **state.metadata,
            KEY: {
                **state.metadata[KEY],
                "sources": [*state.metadata[KEY]["sources"], next_record],
            },
        },
    )
    next_source = Source.from_metadata(next_record["source"])
    monkeypatch.setattr(live_state.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(live_state, "require_live_participants", lambda _: None)
    workers = {member: {"fixture_role": member} for member in live_state.ROLES}
    root = live_state.create_owned(
        paths,
        state,
        workers,
        deadline=1000.0,
        last_cut_started=100.0,
        max_loss_seconds=300.0,
        reserve_seconds=40.0,
    )
    incarnation = root["incarnation"]
    scientific = root["state"]
    requested = live_state.request_input_owned(
        paths, incarnation, role, workers[role], source, name
    )
    assert requested["state"] == scientific
    assert requested["deadline"] == root["deadline"]
    assert requested["workers"][role]["job"] is None
    before = live_state.root_path(paths).read_bytes()
    assert (
        live_state.request_input_owned(
            paths, incarnation, role, workers[role], source, name
        )
        == requested
    )
    assert live_state.root_path(paths).read_bytes() == before
    live_state.admit_owned(paths, incarnation, "growth", workers["growth"], "input-job")
    # A consumer retry can see a newer eligible source while Growth prepares the
    # captured request outside publication ownership. It cannot replace that hint.
    before = live_state.root_path(paths).read_bytes()
    live_state.request_input_owned(
        paths, incarnation, role, workers[role], next_source, name
    )
    assert live_state.root_path(paths).read_bytes() == before
    with pytest.raises(ValueError, match="request changed"):
        live_state.clear_input_request_owned(
            paths,
            incarnation,
            role,
            workers[role],
            replace(source, publication_id="other"),
            name,
            growth_identity=workers["growth"],
        )
    cleared = live_state.clear_input_request_owned(
        paths,
        incarnation,
        role,
        workers[role],
        source,
        name,
        growth_identity=workers["growth"],
    )
    assert cleared["state"] == scientific
    assert cleared["workers"][role].get("input_request") is None
    live_state.finish_job_owned(
        paths, incarnation, "growth", workers["growth"], "input-job"
    )
    renewed = live_state.request_input_owned(
        paths, incarnation, role, workers[role], next_source, name
    )
    assert (
        renewed["workers"][role]["input_request"]["source"] == next_source.to_metadata()
    )
    live_state.request_barrier_owned(paths, incarnation, reason="periodic")
    before = live_state.root_path(paths).read_bytes()
    with pytest.raises(ValueError, match="request is closed"):
        live_state.request_input_owned(
            paths, incarnation, role, workers[role], source, name
        )
    assert live_state.root_path(paths).read_bytes() == before
