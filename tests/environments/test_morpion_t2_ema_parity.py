"""One fixed qualified-T2 oracle, runnable on both installed source identities."""

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from chipiron.environments.morpion.bootstrap.streaming_dataset import (
    IndexedDatasetSource,
    disk_dataset_context,
)
from chipiron.environments.morpion.learning import (
    save_morpion_supervised_rows_streaming,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
    load_morpion_model_bundle,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
    MorpionStreamingTrainingArgs,
    MorpionTrainingArgs,
    train_morpion_regressor_streaming,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    MorpionTrainingContinuation,
    candidate_training_seed,
    weights_digest,
)
from tests.environments.test_morpion_closed_scientific_snapshot import closed, view
from tests.environments.test_morpion_representative_sampling import (
    evidence,
    graph,
    policy,
)
from tests.environments.test_morpion_value_supervision import args_for


if TYPE_CHECKING:
    from pathlib import Path


def test_mlp_d_alpha1_fixed_oracle(tmp_path: Path) -> None:
    """Native indexed sampler -> D trainer/validation, with identical initialized tensors."""
    source = closed(tmp_path / "graph", graph(12))
    args = replace(
        args_for(tmp_path, "D"),
        dataset_sampling_policy=policy(),
        max_rows=24,
        validation_seed=1729,
    )
    with (
        view(source) as reader,
        disk_dataset_context(IndexedDatasetSource(reader), args) as context,
    ):
        stream = context.stream(1)
        rows = tuple(stream.rows)
        output = tmp_path / "rows.jsonl"
        save_morpion_supervised_rows_streaming(
            rows=rows, metadata=stream.metadata, path=output
        )
    seed = candidate_training_seed(1729, "mlp_10", 1, paired_initial=True)
    training = MorpionTrainingArgs(
        output,
        tmp_path / "model",
        model_kind="mlp",
        hidden_sizes=(10, 10, 10),
        feature_subset_name="handcrafted_10_core",
        num_epochs=1,
        batch_size=64,
        learning_rate=0.001,
        device="cpu",
        validation_seed=1729,
        validation_fraction=0.2,
        stable_validation_split=True,
        continuation=MorpionTrainingContinuation("mlp_10", seed),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1729)
        model, metrics = train_morpion_regressor_streaming(
            MorpionStreamingTrainingArgs(training, row_chunk_size=8)
        )
    _, _, manifest = load_morpion_model_bundle(tmp_path / "model")
    continuation = manifest.metadata["continuation"]
    assert metrics["loss_name"] == "asymmetric_d"
    assert metrics["num_train_samples"] + metrics["num_validation_samples"] == len(rows)
    oracle = dict(
        rows=[
            dict(
                node=r.node_id,
                target=r.target_value,
                exact=r.is_exact,
                confidence=r.metadata["target_confidence"],
                supervision=r.metadata["value_supervision_evidence"],
            )
            for r in rows
        ],
        sampling=stream.metadata["canonical_sampling"],
        weights=weights_digest(model),
        continuation={
            k: continuation[k]
            for k in (
                "starting_weights_sha256",
                "final_weights_sha256",
                "starting_optimizer_step_count",
                "final_optimizer_step_count",
                "optimizer_steps",
                "training_examples_seen",
                "optimizer_state_loaded",
            )
        },
        metrics={
            k: metrics[k]
            for k in (
                "loss_name",
                "train_loss",
                "validation_loss",
                "train_mae",
                "validation_mae",
                "num_samples",
                "num_train_samples",
                "num_validation_samples",
            )
        },
    )
    evidence("mlp-d-alpha1-oracle", oracle)
    (tmp_path / "oracle.json").write_text(json.dumps(oracle, sort_keys=True))
