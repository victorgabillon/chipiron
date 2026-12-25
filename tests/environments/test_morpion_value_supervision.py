"""Graph-to-optimizer, alignment, cache and continuation contracts for T2."""

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch

from chipiron.environments.morpion.bootstrap.bootstrap_args import MorpionBootstrapArgs
from chipiron.environments.morpion.bootstrap.closed_scientific_snapshot import (
    load_closed_scientific_snapshot,
)
from chipiron.environments.morpion.bootstrap.config import (
    bootstrap_config_from_args,
    bootstrap_config_from_dict,
    bootstrap_config_to_dict,
)
from chipiron.environments.morpion.bootstrap.cycle_dataset import (
    extract_rows_from_training_snapshot,
)
from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    artifact_digest,
    file_digest,
)
from chipiron.environments.morpion.bootstrap.streaming_dataset import (
    IndexedDatasetSource,
    disk_dataset_context,
)
from chipiron.environments.morpion.learning import (
    save_morpion_supervised_rows_streaming,
)
from chipiron.environments.morpion.learning.supervision_tensors import (
    load_cached_value_supervision,
)
from chipiron.environments.morpion.learning.value_supervision import SUPERVISION_KEY
from chipiron.environments.morpion.players.evaluators.neural_networks.bundle import (
    load_morpion_model_bundle,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
    MorpionStreamingTrainingArgs,
    MorpionTrainingArgs,
    train_morpion_regressor,
    train_morpion_regressor_streaming,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
    MorpionTrainingContinuation,
)
from chipiron.environments.morpion.players.evaluators.neural_networks.training.flat_tensor_cache import (
    flat_cache_batch,
    load_or_materialize_flat_tensor_cache,
)
from chipiron.learning.supervised import value_supervision as numerical_supervision
from tests.environments.test_morpion_closed_scientific_snapshot import closed, view

if TYPE_CHECKING:
    from pathlib import Path

    from chipiron.learning.supervised.value_supervision import ValueSupervision


def args_for(root: Path, policy: str | None) -> MorpionBootstrapArgs:
    """Use explicit effective-slot semantics for each new arm."""
    return MorpionBootstrapArgs(
        root,
        dataset_confidence_policy="selected_value_v2",
        dataset_target_source="effective",
        use_backed_up_value=None,
        value_supervision_policy=policy,
    )


def rows_file(
    root: Path, policy: str | None = "D", max_rows: int | None = None
) -> Path:
    """Extract a real authenticated small graph with the native indexed Dataset."""
    path = closed(root / "source")
    with (
        view(path) as reader,
        disk_dataset_context(
            IndexedDatasetSource(reader),
            replace(args_for(root, policy), max_rows=max_rows),
        ) as context,
    ):
        rows = context.stream(1)
        target = root / "rows.jsonl"
        save_morpion_supervised_rows_streaming(
            rows=rows.rows, metadata=rows.metadata, path=target
        )
    return target


def test_complete_graph_precedes_sampling_and_index_matches_reference(
    tmp_path: Path,
) -> None:
    """A descendant excluded by max_rows still supplies the root's bound."""
    path = closed(tmp_path / "source")
    generation = load_closed_scientific_snapshot(path)
    args = replace(args_for(tmp_path, "D"), max_rows=1)
    full = extract_rows_from_training_snapshot(
        args=args,
        snapshot=generation.snapshot,
        generation=1,
        value_contracts=generation.value_contracts,
        source_provenance=generation.provenance,
    )
    with (
        view(path) as reader,
        disk_dataset_context(IndexedDatasetSource(reader), args) as context,
    ):
        indexed = tuple(context.stream(1).rows)
    assert indexed == full.rows
    assert len(indexed) == 1
    evidence = indexed[0].metadata[f"{SUPERVISION_KEY}_evidence"]
    assert evidence["played_moves"] == 0
    assert evidence["certified_lower"] == 4
    assert evidence["bound_source"] == "3"


def test_cached_supervision_does_not_decode_or_rebuild_and_follows_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scalar evidence follows shuffled/repeated indices and leaves cache bytes intact."""
    rows = rows_file(tmp_path)
    cache = load_or_materialize_flat_tensor_cache(
        rows_path=rows, row_chunk_size=2, max_rows=None
    )
    digest = file_digest(cache.paths.tensor_path)
    from chipiron.environments.morpion.learning import tree_to_dataset

    def forbidden(*_args: object) -> None:
        raise AssertionError("Cached supervision must not replay canonical states")  # noqa: TRY003

    monkeypatch.setattr(tree_to_dataset, "_decode_validated_payload", forbidden)
    supervision = load_cached_value_supervision(
        rows, targets=cache.target_tensor, max_rows=None
    )
    assert supervision is not None
    cache = replace(cache, value_supervision=supervision)
    order = (3, 0, 2, 0)
    batch = flat_cache_batch(
        cache=cache,
        row_indices=order,
        requested_feature_names=cache.manifest.feature_names,
    )
    assert batch.value_supervision is not None
    torch.testing.assert_close(
        batch.value_supervision.bounds, supervision.bounds[list(order)], equal_nan=True
    )
    assert file_digest(cache.paths.tensor_path) == digest
    with pytest.raises(ValueError, match="row count"):
        load_cached_value_supervision(rows, targets=cache.target_tensor[:2], max_rows=1)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("policy", ["A", "D"])
def test_actual_trainer_loss_parent_weights_and_adam_survive_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streaming: bool, policy: str
) -> None:
    """Observe the shared loss used before Adam and continue the saved bundle."""
    rows = rows_file(tmp_path, policy)
    consumed = []
    original = numerical_supervision.interval_squared_loss

    def checked(
        predictions: torch.Tensor, supervision: ValueSupervision
    ) -> torch.Tensor:
        actual = original(predictions, supervision)
        bound = supervision.bounds[..., 0]
        upper = torch.maximum(bound, supervision.bounds[..., 3])
        exact = ~torch.isnan(supervision.bounds[..., 1])
        manual = torch.where(
            exact,
            (predictions - bound).square(),
            torch.relu(bound - predictions).square()
            + 0.25 * torch.relu(predictions - upper).square(),
        ).mean()
        torch.testing.assert_close(actual, manual)
        # Diagnostics differentiate a detached prediction leaf using the same
        # loss. Count only forwards connected to the actual model parameters.
        if torch.is_grad_enabled() and predictions.grad_fn is not None:
            consumed.append(predictions.numel())
        return actual

    monkeypatch.setattr(numerical_supervision, "interval_squared_loss", checked)
    previous = None
    for index in range(2):
        output = tmp_path / f"round-{index}"
        continuation = MorpionTrainingContinuation(
            "mlp_10",
            1729,
            parent_bundle=None if previous is None else str(previous),
            parent_bundle_sha256=None
            if previous is None
            else artifact_digest(previous),
            parent_weights_sha256=None
            if previous is None
            else file_digest(previous / "param.pt"),
        )
        args = MorpionTrainingArgs(
            rows,
            output,
            model_kind="mlp",
            hidden_sizes=(10, 10, 10),
            feature_subset_name="handcrafted_10_core",
            batch_size=2,
            num_epochs=1,
            validation_fraction=0,
            device="cpu",
            continuation=continuation,
        )
        if streaming:
            train_morpion_regressor_streaming(
                MorpionStreamingTrainingArgs(args, row_chunk_size=2)
            )
        else:
            train_morpion_regressor(args)
        _, _, manifest = load_morpion_model_bundle(output)
        assert manifest.metadata[SUPERVISION_KEY]["policy"] == policy
        provenance = manifest.metadata["continuation"]
        assert provenance["optimizer_state_loaded"] == (index == 1)
        if previous is not None:
            _, _, parent = load_morpion_model_bundle(previous)
            assert (
                provenance["starting_weights_sha256"]
                == parent.metadata["continuation"]["final_weights_sha256"]
            )
            assert (
                provenance["starting_optimizer_step_count"]
                == parent.metadata["continuation"]["final_optimizer_step_count"]
            )
        previous = output
    assert bool(consumed) == (policy == "D")
    if policy == "D":
        assert sum(consumed) == 8


def test_historical_config_identity_and_explicit_policy_round_trip(
    tmp_path: Path,
) -> None:
    """Omission preserves historical JSON; new policies are immutable config fields."""
    legacy = bootstrap_config_to_dict(
        bootstrap_config_from_args(args_for(tmp_path, None))
    )
    assert "value_supervision_policy" not in legacy["dataset"]
    for policy in ("A", "D"):
        config = bootstrap_config_from_args(args_for(tmp_path, policy))
        assert bootstrap_config_from_dict(bootstrap_config_to_dict(config)) == config
    with pytest.raises(ValueError):
        MorpionBootstrapArgs(tmp_path, value_supervision_policy="D")


@pytest.mark.parametrize("kind", ["entity", "relational"])
def test_token_cache_supervision_uses_the_same_shuffled_indices(
    tmp_path: Path, kind: str
) -> None:
    """Both packed token paths preserve evidence alongside padded input rows."""
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.entity_token_cache import (
        entity_token_cache_batch,
        load_or_materialize_entity_token_cache,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.relational_entity_token_cache import (
        load_or_materialize_relational_entity_token_cache,
        relational_entity_token_cache_batch,
    )

    rows = rows_file(tmp_path)
    if kind == "entity":
        cache = load_or_materialize_entity_token_cache(
            rows_path=rows, row_chunk_size=2, max_rows=None, entity_max_tokens=128
        )
        supervision = load_cached_value_supervision(
            rows, targets=cache.target_tensor, max_rows=None
        )
        batch = entity_token_cache_batch(
            cache=replace(cache, value_supervision=supervision), row_indices=(3, 0, 2)
        )
    else:
        relational = load_or_materialize_relational_entity_token_cache(
            rows_path=rows, row_chunk_size=2, max_rows=None, entity_max_tokens=128
        )
        supervision = load_cached_value_supervision(
            rows, targets=relational.target_tensor, max_rows=None
        )
        batch = relational_entity_token_cache_batch(
            cache=replace(relational, value_supervision=supervision),
            row_indices=(3, 0, 2),
        )
    assert supervision is not None and batch.value_supervision is not None
    torch.testing.assert_close(
        batch.value_supervision.bounds, supervision.bounds[[3, 0, 2]], equal_nan=True
    )


@pytest.mark.parametrize("kind", ["flat", "entity", "relational"])
def test_native_cache_evaluation_uses_interval_evidence(
    tmp_path: Path, kind: str
) -> None:
    """All native cache builders feed the common objective accumulator on uneven batches."""
    from functools import partial

    from chipiron.environments.morpion.players.evaluators.neural_networks.training.entity_token_cache import (
        entity_token_cache_batch,
        load_or_materialize_entity_token_cache,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.relational_entity_token_cache import (
        load_or_materialize_relational_entity_token_cache,
        relational_entity_token_cache_batch,
    )
    from chipiron.learning.supervised.cached import evaluate_cached_metrics

    source = rows_file(tmp_path)
    if kind == "flat":
        cache = load_or_materialize_flat_tensor_cache(
            rows_path=source, row_chunk_size=3, max_rows=None
        )
        builder = partial(
            flat_cache_batch, requested_feature_names=cache.manifest.feature_names
        )
    elif kind == "entity":
        cache = load_or_materialize_entity_token_cache(
            rows_path=source, row_chunk_size=3, max_rows=None, entity_max_tokens=128
        )
        builder = entity_token_cache_batch
    else:
        cache = load_or_materialize_relational_entity_token_cache(
            rows_path=source, row_chunk_size=3, max_rows=None, entity_max_tokens=128
        )
        builder = relational_entity_token_cache_batch
    supervision = load_cached_value_supervision(
        source, targets=cache.target_tensor, max_rows=None
    )
    assert supervision is not None
    cache = replace(cache, value_supervision=supervision)
    build = partial(builder, cache=cache)

    class Constant(torch.nn.Module):
        """Direct predictions independent of token padding, for a numerical oracle."""

        def forward(self, inputs: torch.Tensor, *_unused: torch.Tensor) -> torch.Tensor:
            """Return the same scalar for each native input row."""
            return torch.full((len(inputs), 1), 60.0)

    stats = evaluate_cached_metrics(
        model=Constant(),
        batch_size=3,
        validation_fraction=0.2,
        validation_indices=frozenset(range(len(cache.target_tensor))),
        row_count=len(cache.target_tensor),
        batch_builder=lambda indices: build(row_indices=indices),
        max_rows=None,
        split="validation",
        device=torch.device("cpu"),
    )
    bound, exact_upper, _, e = supervision.bounds.unbind(-1)
    expected = torch.where(
        torch.isnan(exact_upper),
        torch.relu(bound - 60).square()
        + 0.25 * torch.relu(60 - torch.maximum(bound, e)).square(),
        (60 - e).square(),
    ).mean()
    assert stats.loss == pytest.approx(expected.item())
    assert stats.diagnostics["mse_against_e"] != stats.loss


def test_explicit_a_preserves_legacy_mse_weights_and_complete_adam(
    tmp_path: Path,
) -> None:
    """Evidence and diagnostic observations do not perturb historical point training."""
    outputs = []
    for name, policy in (("legacy", None), ("A", "A")):
        root = tmp_path / name
        root.mkdir()
        rows = rows_file(root, policy)
        output = root / "model"
        train_morpion_regressor_streaming(
            MorpionStreamingTrainingArgs(
                MorpionTrainingArgs(
                    rows,
                    output,
                    model_kind="mlp",
                    hidden_sizes=(10, 10, 10),
                    feature_subset_name="handcrafted_10_core",
                    batch_size=2,
                    num_epochs=1,
                    validation_fraction=0,
                    device="cpu",
                    continuation=MorpionTrainingContinuation("mlp_10", 1729),
                ),
                row_chunk_size=2,
            )
        )
        outputs.append(output)
    first, _, _ = load_morpion_model_bundle(outputs[0])
    second, _, _ = load_morpion_model_bundle(outputs[1])
    torch.testing.assert_close(first.state_dict(), second.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        torch.load(outputs[0] / "optimizer.pt", weights_only=True),
        torch.load(outputs[1] / "optimizer.pt", weights_only=True),
        rtol=0,
        atol=0,
    )


def test_resume_policy_and_paired_initial_seed_are_explicit(tmp_path: Path) -> None:
    """New config restores D before dataclass validation; legacy seed recipe stays fixed."""
    from chipiron.environments.morpion.bootstrap.launcher import (
        _bootstrap_args_with_persisted_config,
        _scientific_args,
    )
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
        candidate_training_seed,
    )

    config = bootstrap_config_from_args(args_for(tmp_path, "D"))
    restored = _bootstrap_args_with_persisted_config(
        MorpionBootstrapArgs(tmp_path), persisted_config=config
    )
    assert (
        restored.value_supervision_policy == "D"
        and restored.dataset_confidence_policy == "selected_value_v2"
    )
    with pytest.raises(ValueError, match="supervision changed"):
        _scientific_args(args_for(tmp_path, "A"), config)
    assert candidate_training_seed(
        1729, "mlp_10", 2, paired_initial=True
    ) == candidate_training_seed(1729, "mlp_10", 7, paired_initial=True)
    assert candidate_training_seed(1729, "mlp_10", 2) != candidate_training_seed(
        1729, "mlp_10", 7
    )


def test_evidence_cannot_move_to_another_canonical_row(tmp_path: Path) -> None:
    """Same target scalars cannot disguise exchanged state evidence."""
    from chipiron.environments.morpion.learning import load_morpion_supervised_rows
    from chipiron.environments.morpion.learning.supervision_tensors import (
        row_value_supervision,
    )

    rows = load_morpion_supervised_rows(rows_file(tmp_path)).rows
    wrong = replace(rows[0], state_ref_payload=rows[1].state_ref_payload)
    with pytest.raises(ValueError, match="another state reference"):
        row_value_supervision(wrong)


def test_continuation_refuses_parent_from_another_policy(tmp_path: Path) -> None:
    """An arm cannot silently inherit another policy's learned weights or Adam history."""
    from chipiron.environments.morpion.players.evaluators.neural_networks.training.continuation import (
        initialize_training,
    )

    rows = rows_file(tmp_path, "D")
    output = tmp_path / "D-parent"
    train_morpion_regressor(
        MorpionTrainingArgs(
            rows,
            output,
            model_kind="mlp",
            hidden_sizes=(10, 10, 10),
            feature_subset_name="handcrafted_10_core",
            num_epochs=1,
            batch_size=2,
            validation_fraction=0,
            device="cpu",
            continuation=MorpionTrainingContinuation("mlp_10", 1729),
        )
    )
    _, model_args, manifest = load_morpion_model_bundle(output)
    continuation = MorpionTrainingContinuation(
        "mlp_10",
        1729,
        parent_bundle=str(output),
        parent_bundle_sha256=artifact_digest(output),
        parent_weights_sha256=file_digest(output / "param.pt"),
    )
    from chipiron.environments.morpion.learning.target_policy import (
        training_source_binding,
    )
    from chipiron.environments.morpion.learning.value_supervision import (
        supervision_metadata,
    )

    with pytest.raises(ValueError, match="parent supervision policy differs"):
        initialize_training(
            model_args,
            continuation,
            output_dir=tmp_path / "wrong-arm",
            device=torch.device("cpu"),
            learning_rate=0.001,
            dataset_target_policy=manifest.metadata["dataset_target_policy"],
            dataset_source_binding=training_source_binding(manifest.metadata),
            value_supervision=supervision_metadata("A")[SUPERVISION_KEY],
        )
