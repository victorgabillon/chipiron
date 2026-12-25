"""Compatibility tests for legacy chess trainer checkpoint helper paths."""

import importlib
from pathlib import Path
from typing import Any


def test_legacy_checkpoint_helpers_reexport_canonical_helpers() -> None:
    """Legacy checkpoint helpers should re-export canonical helpers exactly."""
    canonical = importlib.import_module(
        "chipiron.scripts.learn_nn_supervised.checkpoint_helpers"
    )
    restoration = importlib.import_module(
        "chipiron.scripts.learn_nn_supervised.trainer_restoration"
    )
    legacy = _import_legacy_checkpoint_helpers()

    assert legacy.ReadableWeightsModule is canonical.ReadableWeightsModule
    assert legacy.OptimizerSchedulerHolder is canonical.OptimizerSchedulerHolder
    assert legacy.safe_nn_architecture_save is canonical.safe_nn_architecture_save
    assert legacy.safe_nn_param_save is canonical.safe_nn_param_save
    assert legacy.safe_nn_trainer_save is canonical.safe_nn_trainer_save
    assert legacy.get_trainer_file_path_from is canonical.get_trainer_file_path_from
    assert (
        canonical.get_trainer_file_path_from is restoration.get_trainer_file_path_from
    )
    assert Path(legacy.get_trainer_file_path_from("model")) == Path("model/trainer.pt")
    assert (
        legacy.get_folder_training_copies_path_from
        is canonical.get_folder_training_copies_path_from
    )
    assert legacy.__all__ == canonical.__all__
    for module in (canonical, legacy):
        assert not hasattr(module, "get_optimizer_file_path_from")
        assert not hasattr(module, "get_scheduler_file_path_from")


def _import_legacy_checkpoint_helpers() -> Any:
    """Import the dependency-light legacy checkpoint helper module."""
    return importlib.import_module(
        "chipiron.learningprocesses.nn_trainer.checkpoint_helpers"
    )
