"""Tests for the Morpion neural-network training package API."""

from os import PathLike
from typing import get_args, get_type_hints


def test_training_package_exports_public_api() -> None:
    """The training package should expose the public trainer API."""
    from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
        MorpionStreamingTrainingArgs,
        MorpionTrainingArgs,
        train_morpion_regressor,
        train_morpion_regressor_streaming,
    )

    assert MorpionTrainingArgs is not None
    assert MorpionStreamingTrainingArgs is not None
    assert callable(train_morpion_regressor)
    assert callable(train_morpion_regressor_streaming)
    defaults = MorpionTrainingArgs(dataset_file="rows.jsonl", output_dir="model")
    assert defaults.batch_size == 8
    explicit = MorpionTrainingArgs(
        dataset_file="rows.jsonl", output_dir="model", batch_size=64
    )
    assert explicit.batch_size == 64


def test_old_train_module_is_thin_reexport() -> None:
    """The old train module should still expose the trainer entry points."""
    from chipiron.environments.morpion.players.evaluators.neural_networks import train

    assert train.train_morpion_regressor is not None
    assert train.train_morpion_regressor_streaming is not None


def test_training_args_type_hints_resolve_pathlike() -> None:
    """Training args annotations should support runtime type introspection."""
    from chipiron.environments.morpion.players.evaluators.neural_networks.training import (
        MorpionTrainingArgs,
    )

    hints = get_type_hints(MorpionTrainingArgs)

    assert PathLike[str] in get_args(hints["dataset_file"])
    assert PathLike[str] in get_args(hints["output_dir"])
