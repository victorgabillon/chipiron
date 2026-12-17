"""Current-row A/D evaluation through both native promotion decision contracts."""

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.environments.morpion.bootstrap.continuous_contract import Ref

import pytest
import torch
from anemone.node_evaluation.common import canonical_value

from chipiron.environments.morpion.bootstrap import (
    continuous_publication as publication,
)
from chipiron.environments.morpion.bootstrap import promotion
from chipiron.environments.morpion.bootstrap import training_publication as training
from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
    MorpionBootstrapPaths,
)
from chipiron.environments.morpion.bootstrap.continuous_contract import (
    Comparison,
    ControlRecord,
    Opportunity,
    Population,
    Reservation,
    record_ref,
)
from chipiron.environments.morpion.bootstrap.continuous_transitions import (
    Frame,
    ReservePromotion,
    StartComparison,
    VerifyComparison,
    transition,
)
from chipiron.environments.morpion.bootstrap.cycle_training import (
    select_or_force_active_evaluator_name,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
)
from chipiron.environments.morpion.bootstrap.history import MorpionEvaluatorMetrics
from chipiron.environments.morpion.bootstrap.learning_policy import (
    MorpionContinualLearningPolicy,
)
from chipiron.environments.morpion.bootstrap.streaming_dataset import (
    IndexedDatasetSource,
    disk_dataset_context,
)
from chipiron.environments.morpion.learning import (
    load_morpion_supervised_rows_metadata,
    save_morpion_supervised_rows_streaming,
)
from chipiron.environments.morpion.learning.target_policy import (
    training_target_metadata,
)
from chipiron.environments.morpion.learning.value_supervision import objective_name
from chipiron.environments.morpion.players.evaluators.neural_networks import (
    MorpionRegressorArgs,
    build_morpion_regressor,
    save_morpion_model_bundle,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
    MorpionTrainingArgs,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.evaluation import (
    evaluate_streaming_metrics,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.state_split import (
    prepare_state_split,
)
from tests.environments.test_morpion_closed_scientific_snapshot import closed, view
from tests.environments.test_morpion_continuous_contract import (
    boundary,
    changed,
    ready_frame,
    ref,
    train_job,
)
from tests.environments.test_morpion_continuous_publication import opportunity
from tests.environments.test_morpion_representative_sampling import evidence
from tests.environments.test_morpion_sharded_training_v2 import (
    Evaluation,
    nodes_fixture,
)
from tests.environments.test_morpion_value_supervision import args_for


def continuous_receipt(
    paths: MorpionBootstrapPaths,
    candidate: Ref,
    incumbent: Ref,
    population: dict[str, Any],
    candidate_loss: float,
    incumbent_loss: float,
    decision: Literal["promote", "retain"],
) -> dict[str, Any]:
    """Use native reservation transitions and authenticated receipt IO, no training mocks."""
    frame, ready = ready_frame()
    pending = opportunity(frame)
    assert isinstance(pending.payload, Opportunity)
    pending = replace(
        pending,
        payload=replace(
            pending.payload,
            candidate=candidate,
            accepted_dataset=ready.payload.accepted_dataset,
            generation=ready.payload.source.generation,
        ),
    )
    population_record = ControlRecord(
        frame.context,
        Population(
            ready.payload.accepted_dataset,
            ready.payload.rows.sha256,
            ready.payload.split.sha256,
            population["validation_count"],
            publication.put_proof(paths, population),
        ),
    )
    frame = Frame(
        frame.context,
        replace(
            frame.state,
            pending_promotion=record_ref(pending),
            promotion_debt=pending.payload.debt,
        ),
    )
    reserved = ControlRecord(
        frame.context,
        Reservation(
            record_ref(pending),
            incumbent,
            record_ref(population_record),
            None,
            None,
            None,
            None,
            "RESERVED",
        ),
    )
    records = {record_ref(r): r for r in (ready, pending, population_record)}
    frame = changed(
        transition(frame, boundary(frame), ReservePromotion(reserved), records)
    ).frame
    records[record_ref(reserved)] = reserved
    job = train_job(frame, ready)
    job = replace(
        job,
        payload=replace(
            job.payload, stage="COMPARE", reserved_id=record_ref(pending).sha256
        ),
    )
    update = changed(
        transition(frame, boundary(frame), StartComparison(reserved, job), records)
    )
    frame = update.frame
    records.update((record_ref(r), r) for r in update.records)
    comparing = records[frame.state.reserved_promotion]
    receipt = ControlRecord(
        frame.context,
        Comparison(
            record_ref(pending).sha256,
            job.payload.claim,
            candidate,
            incumbent,
            record_ref(population_record),
            candidate_loss,
            incumbent_loss,
            decision,
            "incumbent_on_equal_else_candidate_name",
        ),
    )
    saved = publication.put_record(paths, receipt)
    loaded = publication.read_record(paths, saved, frame.context)
    update = changed(
        transition(frame, boundary(frame), VerifyComparison(comparing, loaded), records)
    )
    assert update.frame.state.reserved_promotion is not None
    with pytest.raises(ValueError):
        replace(
            receipt.payload, decision="retain" if decision == "promote" else "promote"
        )
    with pytest.raises(ValueError):
        wrong = replace(
            receipt, payload=replace(receipt.payload, population=ref("other"))
        )
        transition(frame, boundary(frame), VerifyComparison(comparing, wrong), records)
    return loaded.to_metadata()


@pytest.mark.parametrize("policy", ["A", "D"])
def test_native_current_population_promotion_and_receipts(
    tmp_path: Path, policy: str
) -> None:
    """The two native decision/receipt paths must reverse their decision under D."""
    nodes = nodes_fixture()
    nodes[0].tree_evaluation = Evaluation(
        canonical_value.make_estimate_value(score=40), None
    )
    nodes[3].tree_evaluation = Evaluation(
        canonical_value.make_estimate_value(score=5),
        canonical_value.make_forced_value(score=60),
    )
    source = closed(tmp_path / "graph", nodes)
    paths = MorpionBootstrapPaths.from_work_dir(tmp_path / "work")
    paths.work_dir.mkdir()
    args = replace(
        args_for(paths.work_dir, policy),
        max_rows=1,
        validation_fraction=0.99,
        continual_learning=MorpionContinualLearningPolicy(),
    )
    with (
        view(source) as reader,
        disk_dataset_context(IndexedDatasetSource(reader), args) as context,
    ):
        stream = context.stream(1)
        rows = tuple(stream.rows)
        assert len(rows) == 1 and rows[0].target_value == 40
        assert rows[0].metadata["value_supervision_evidence"]["certified_lower"] == 60
        rows_path = paths.work_dir / "rows.jsonl"
        save_morpion_supervised_rows_streaming(
            rows=rows, metadata=stream.metadata, path=rows_path
        )
    from chipiron.environments.morpion.learning.state_identity import (
        canonical_key,
        is_validation_identity,
    )

    seed = next(
        i
        for i in range(100)
        if is_validation_identity(
            canonical_key(rows[0].state_ref_payload), fraction=0.99, seed=i
        )
    )
    args = replace(args, validation_seed=seed)
    evaluation = MorpionTrainingArgs(
        rows_path,
        tmp_path / "unused",
        model_kind="linear",
        feature_subset_name="moves_only",
        feature_names=("moves",),
        validation_fraction=0.99,
        stable_validation_split=True,
        validation_seed=seed,
        device="cpu",
    )
    evaluation, population = prepare_state_split(evaluation)
    assert population["validation_count"] == 1
    targets = training_target_metadata(load_morpion_supervised_rows_metadata(rows_path))
    specs = MorpionRegressorArgs(
        model_kind="linear", feature_subset_name="moves_only", feature_names=("moves",)
    )
    models, losses = {}, {}
    for name, value in (("incumbent", 40), ("candidate", 60)):
        model = build_morpion_regressor(specs)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            list(model.parameters())[-1].fill_(value)
        stats = evaluate_streaming_metrics(
            model=model,
            args=evaluation,
            row_chunk_size=3,
            max_rows=None,
            split="validation",
            device=torch.device("cpu"),
        )
        losses[name] = stats.loss
        bundle = paths.work_dir / name
        # Incumbent deliberately carries older A provenance; evaluation must use
        # the current D evidence/objective, not the bundle's historical score.
        metadata = {
            **targets,
            "state_split": population,
            "loss_name": objective_name(targets),
            "validation_loss": -999 if name == "incumbent" else stats.loss,
        }
        if name == "incumbent":
            from chipiron.environments.morpion.learning.value_supervision import (
                supervision_metadata,
            )

            metadata.update(supervision_metadata("A"))
            metadata["loss_name"] = "mse"
        save_morpion_model_bundle(model, bundle, model_args=specs, metadata=metadata)
        models[name] = {"path": name, "sha256": artifact_digest(bundle)}
    expected = (
        {"incumbent": 0, "candidate": 400}
        if policy == "A"
        else {"incumbent": 400, "candidate": 0}
    )
    assert losses == expected
    metrics = {
        "candidate": MorpionEvaluatorMetrics(
            losses["candidate"],
            0,
            1,
            validation_loss=losses["candidate"],
            num_train_samples=0,
            num_validation_samples=1,
            loss_name=objective_name(targets),
        )
    }
    winner = select_or_force_active_evaluator_name(
        evaluator_metrics=metrics, force_evaluator=None, validation_only=True
    )
    result = SimpleNamespace(
        model_bundle_paths={"candidate": "candidate"},
        evaluator_metrics=metrics,
        selected_evaluator_name=winner,
    )
    admission = {
        "incumbent": models["incumbent"],
        "round_number": 1,
        "configuration": {
            "continual_learning": {
                "selection_every_rounds": 1,
                "activation_every_rounds": 1,
            }
        },
    }
    attempt = training.TrainingAttempt(admission, tmp_path / "attempt")
    decision = training._compare_incumbent(
        paths, paths, args, attempt, result, rows_path
    )
    assert decision["activation_eligible"] == (policy == "D")
    status = SimpleNamespace(
        metadata={"continual_selection": decision},
        evaluator_results=metrics,
        selected_evaluator_name=winner,
    )
    training._validate_continual_selection(admission, status)
    with pytest.raises(ValueError):
        training._validate_continual_selection(
            admission,
            SimpleNamespace(**{
                **vars(status),
                "metadata": {
                    "continual_selection": {
                        **decision,
                        "activation_eligible": policy != "D",
                    }
                },
            }),
        )
    refs = {name: publication.put_proof(paths, value) for name, value in models.items()}
    actual = {
        name: promotion._evaluate(paths, args, rows_path, reference, population)
        for name, reference in refs.items()
    }
    assert actual == expected
    receipt = continuous_receipt(
        paths,
        refs["candidate"],
        refs["incumbent"],
        population,
        actual["candidate"],
        actual["incumbent"],
        "promote" if policy == "D" else "retain",
    )
    evidence(
        "promotion-" + policy,
        dict(
            losses=actual,
            current_population=population,
            continual_decision=decision,
            continuous_receipt=receipt,
            stale_incumbent_metric_ignored=True,
            negative_receipt_checks=True,
        ),
    )
