"""Consumer-owned primitives use explicit state; durable wrappers keep their guards.

Live domain checks use real immutable descriptors and rows. Shared annotation and
continuous dispatch integration remain C-owned and are not simulated as acceptance.
"""

import shutil
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from chipiron.environments.morpion.bootstrap import continuous_publication, live_source
from chipiron.environments.morpion.bootstrap import dataset_publication as dataset
from chipiron.environments.morpion.bootstrap import training_publication as training
from chipiron.environments.morpion.bootstrap.continuous_contract import Source
from chipiron.environments.morpion.bootstrap.control import load_bootstrap_control
from chipiron.environments.morpion.bootstrap.live_state import KEY as LIVE
from chipiron.environments.morpion.bootstrap.pipeline.stages import (
    run_pipeline_training_stage,
)
from chipiron.environments.morpion.bootstrap.pipeline_artifacts import (
    MorpionPipelineStageClaim,
    load_pipeline_manifest,
    save_pipeline_stage_claim,
)
from chipiron.environments.morpion.bootstrap.reevaluation_transaction import (
    TRANSACTION_KEY,
    initial_transaction,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.bootstrap.worker_result_io import publication_record
from tests.environments import test_morpion_live_input_authentication as input_helpers
from tests.environments.morpion_durable_training_helpers import setup_training
from tests.environments.morpion_fenced_dataset_helpers import local_leaderboard
from tests.environments.test_morpion_live_input_authentication import _accepted

if TYPE_CHECKING:
    from pathlib import Path
    from types import SimpleNamespace


live_fixture = input_helpers.live_fixture


def _refuse(*_args: Any, **_kwargs: Any) -> Any:
    pytest.fail(
        "Explicit consumer operation used durable load/save or Growth ownership"
    )


def _claim(stage: str, identifier: str) -> MorpionPipelineStageClaim:
    return MorpionPipelineStageClaim(
        1, stage, identifier, "2026-01-01T00:00:00+00:00", "2099-01-01T00:00:00+00:00"
    )


def test_owned_consumers_preserve_durable_state_and_exact_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use actual two-row results to test admission/acceptance without implicit saves."""
    local_leaderboard(monkeypatch, tmp_path)
    args, paths, before_dataset = setup_training(tmp_path / "run")
    before_training = load_bootstrap_run_state(paths.run_state_path)
    dataset_ref = publication_record(before_training, 1)[dataset.ACCEPTED]
    dataset_proposal = dataset._proposal(paths, dataset_ref)
    config = training.configuration(
        args,
        args.resolved_evaluators_config(),
        load_bootstrap_control(paths.control_path),
    )
    manifest = load_pipeline_manifest(paths.pipeline_manifest_path_for_generation(1))
    training_claim = _claim("training", "owned-training")
    dataset_claim = _claim("dataset", dataset_proposal["admission"]["claim_id"])
    save_pipeline_stage_claim(
        dataset_claim, paths.pipeline_dataset_claim_path_for_generation(1)
    )
    before_bytes = paths.run_state_path.read_bytes()
    with monkeypatch.context() as guards:
        for module in (dataset, training):
            guards.setattr(module, "load_bootstrap_run_state", _refuse)
            guards.setattr(module, "save_bootstrap_run_state", _refuse)
        guards.setattr(training, "growth_receipt_ownership", _refuse)
        proposed, attempt = dataset.admit_dataset_owned(
            paths, before_dataset, args, manifest, dataset_claim
        )
        assert (
            proposed is before_dataset
            and attempt.admission["source"] == dataset_proposal["admission"]["source"]
        )
        proposed = dataset.accept_dataset_owned(paths, before_dataset, dataset_ref)
        assert publication_record(proposed, 1)[dataset.ACCEPTED] == dataset_ref
        assert dataset.accept_dataset_owned(paths, proposed, dataset_ref) is proposed
        proposed, attempt = training.admit_training_owned(
            paths, before_training, manifest, config, training_claim
        )
        assert proposed is before_training
        assert attempt.admission["dataset"] == dataset.accepted_dataset_identity(
            paths, before_training, 1
        )
        assert paths.run_state_path.read_bytes() == before_bytes
    # Existing tiny fixture training supplies authentic models; no scientific run.
    result = run_pipeline_training_stage(args, generation=1)
    assert result.training_status == "done"
    accepted = load_bootstrap_run_state(paths.run_state_path)
    reference = publication_record(accepted, 1)[training.ACCEPTED]
    proposal = training._proposal(paths, reference)
    save_pipeline_stage_claim(
        _claim("training", proposal["admission"]["claim_id"]),
        paths.pipeline_training_claim_path_for_generation(1),
    )
    before_bytes = paths.run_state_path.read_bytes()
    with monkeypatch.context() as guards:
        guards.setattr(training, "load_bootstrap_run_state", _refuse)
        guards.setattr(training, "save_bootstrap_run_state", _refuse)
        guards.setattr(training, "growth_receipt_ownership", _refuse)
        guards.setattr(dataset, "load_bootstrap_run_state", _refuse)
        proposed = training.accept_training_owned(paths, before_training, reference)
        assert publication_record(proposed, 1)[training.ACCEPTED] == reference
        assert training.accept_training_owned(paths, proposed, reference) is proposed
        assert paths.run_state_path.read_bytes() == before_bytes
        wrong_claim = _claim("training", "replaced")
        save_pipeline_stage_claim(
            wrong_claim, paths.pipeline_training_claim_path_for_generation(1)
        )
        with pytest.raises(ValueError, match="Stale Training claim"):
            training.accept_training_owned(paths, before_training, reference)


@pytest.mark.parametrize(
    "damage", [None, "rows", "descriptor", "model", "config", "source"]
)
def test_live_consumer_binding_uses_admitted_descriptor_and_explicit_state(
    live_fixture: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, damage: str | None
) -> None:
    """Exercise real descriptor/row authentication, without a fake closed capsule."""
    f = live_fixture
    _, state, source, record = _accepted(f)
    state = replace(
        state,
        metadata={
            **state.metadata,
            TRANSACTION_KEY: initial_transaction(),
            dataset.KEY: dataset.CONTRACT,
            "continual_learning": {"schema_version": 4},
            continuous_publication.KEY: {},
        },
    )
    # C's shared lookup and scheduling facade are separate integration boundaries.
    # Descriptor identity/bytes, row identity/context and historical schema are real.
    monkeypatch.setattr(dataset, "_record", live_source.record_at)
    monkeypatch.setattr(
        continuous_publication,
        "source",
        lambda _paths, current, generation: Source.from_metadata(
            live_source.record_at(current, generation)["source"]
        ),
    )
    monkeypatch.setattr(dataset, "load_bootstrap_run_state", _refuse)
    monkeypatch.setattr(dataset, "validate_capsule", _refuse)
    binding = dataset.source_binding(f.paths, state, 1)
    assert binding == {
        "source_model": f.context["model"],
        "source_config_sha256": f.context["bootstrap_config_hash"],
    }
    admission = {
        "schema_version": 3,
        "attempt_id": "a" * 32,
        "identity": dataset._identity(state),
        "source": source.to_metadata(),
        "generation": 1,
        "options": dataset.dataset_options(f.args),
        "claim_id": "fixture",
        "continuous_admission": {},
        **binding,
    }
    dataset._validate_binding(state, admission, record)
    rows = f.paths.work_dir / "copied.jsonl"
    shutil.copyfile(f.target, rows)
    if damage == "rows":
        rows.write_text(rows.read_text().replace('"generation":1', '"generation":2'))
        # Always change bytes even when metadata spacing differs.
        with rows.open("a") as stream:
            stream.write("\n")
    elif damage == "descriptor":
        (f.paths.work_dir / record["descriptor"]["path"]).write_text("{}")
    elif damage in {"model", "config"}:
        key = "source_model" if damage == "model" else "source_config_sha256"
        admission[key] = {"sha256": "0" * 64} if damage == "model" else "0" * 64
    elif damage == "source":
        admission["source"] = replace(
            source, incumbent_epoch=source.incumbent_epoch + 1
        ).to_metadata()
    if damage is None:
        dataset._validate_mixed_rows(f.paths, rows, admission, state)
        with pytest.raises(ValueError, match="explicit current state"):
            dataset._validate_mixed_rows(f.paths, rows, admission)
        with pytest.raises(ValueError, match="Incomplete Dataset admission"):
            dataset._validate_binding(
                state, {**admission, "source_model_pins": []}, record
            )
    else:
        with pytest.raises(ValueError):
            dataset._validate_mixed_rows(f.paths, rows, admission, state)
    assert state.metadata[LIVE]["sources"] == [record]


def test_live_continuation_preserves_actual_model_and_candidate_parents(
    live_fixture: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Admission uses accepted logical candidate history, not the last recovery model."""
    from chipiron.environments.morpion.bootstrap import generation_publication_io
    from chipiron.environments.morpion.bootstrap.continuous_contract import Ref
    from chipiron.environments.morpion.bootstrap.derived.provenance import atomic_json

    f = live_fixture
    _, state, source, record = _accepted(f)
    identifier = "a" * 32
    directory = training._directory(f.paths, identifier)
    bundle = directory / "models" / "linear"
    bundle.mkdir(parents=True)
    (bundle / "param.pt").write_bytes(b"opaque authenticated parent weights")
    model = {
        "path": f.paths.relative_to_work_dir(bundle),
        "sha256": generation_publication_io.artifact_digest(bundle),
    }
    atomic_json(
        directory / "proposal.json",
        {"admission": {"attempt_id": identifier}, "models": {"linear": model}},
    )
    accepted_training = {
        "attempt_id": identifier,
        "descriptor_sha256": generation_publication_io.file_digest(
            directory / "proposal.json"
        ),
    }
    record = {
        **record,
        training.ACCEPTED: accepted_training,
        dataset.ACCEPTED: {"attempt_id": "b" * 32, "descriptor_sha256": "c" * 64},
    }
    state = replace(
        state, metadata={**state.metadata, LIVE: {"mode": "live", "sources": [record]}}
    )
    next_record = live_source.prepare_source(
        f.paths,
        state,
        incarnation=f.context["incarnation"],
        producer=f.context["producer"],
        model=f.context["model"],
        inputs={
            "dataset_rows": Ref.from_metadata(
                live_source.read_source(f.paths, state, source)["inputs"][
                    "dataset_rows"
                ]
            )
        },
        cycle=2,
        incumbent_epoch=3,
    )
    state = replace(
        state,
        generation=2,
        metadata={
            **state.metadata,
            LIVE: {"mode": "live", "sources": [record, next_record]},
        },
    )
    monkeypatch.setattr(dataset, "_record", live_source.record_at)
    monkeypatch.setattr(
        continuous_publication,
        "source",
        lambda _paths, current, generation: Source.from_metadata(
            live_source.record_at(current, generation)["source"]
        ),
    )
    monkeypatch.setattr(generation_publication_io, "committed_evaluator", _refuse)
    monkeypatch.setattr(training, "load_bootstrap_run_state", _refuse)
    config = {
        "continual_learning": {},
        "candidates": [{"name": "linear"}, {"name": "small_mlp"}],
    }
    admission = training._continuation_admission(f.paths, state, config, 2)
    assert admission["round_number"] == 2
    assert admission["incumbent"] == f.context["model"]
    assert admission["parents"]["small_mlp"] is None
    assert admission["parents"]["linear"]["model"] == model
    assert admission["parents"]["linear"]["accepted_training"] == accepted_training
    assert admission["parents"]["linear"]["generation"] == 1
    assert admission["skipped_scientific_generations"] == []
    assert admission["skipped_accepted_dataset_generations"] == []
    with pytest.raises(ValueError, match="newer accepted candidate"):
        training._continuation_admission(f.paths, state, config, 1)
    (bundle / "param.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="missing or changed"):
        training._continuation_admission(f.paths, state, config, 2)
