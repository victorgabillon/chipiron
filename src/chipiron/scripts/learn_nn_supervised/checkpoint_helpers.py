"""Canonical checkpoint helpers for supervised chess neural-network training.

Weights use native state dictionaries. Trainer state has one atomic, restricted
Torch archive; historical object-pickle trainers require their original runtime.
"""

import os.path
import sys
from dataclasses import asdict
from datetime import datetime
from typing import TYPE_CHECKING, Protocol, cast

import torch
import yaml
from torch import nn

from chipiron.learning import state_dict_on_cpu
from chipiron.scripts.learn_nn_supervised.trainer_restoration import (
    get_trainer_file_path_from,
    save_sgd_step_lr,
)
from chipiron.utils.dataclass import custom_asdict_factory
from chipiron.utils.logger import chipiron_logger

if TYPE_CHECKING:
    from chipiron.utils import MyPath
    from chipiron.utils.dataclass import IsDataclass

__all__ = [
    "OptimizerSchedulerHolder",
    "ReadableWeightsModule",
    "get_folder_training_copies_path_from",
    "get_trainer_file_path_from",
    "safe_nn_architecture_save",
    "safe_nn_param_save",
    "safe_nn_trainer_save",
]


class ReadableWeightsModule(Protocol):
    """Model protocol for legacy readable-weight logging."""

    def log_readable_model_weights_to_file(self, file_path: str) -> None:
        """Log model weights in the legacy readable YAML format."""


class OptimizerSchedulerHolder(Protocol):
    """Protocol for the paired live optimizer and scheduler."""

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        """Read the optimizer whose state is saved."""
        ...

    @property
    def scheduler(self) -> torch.optim.lr_scheduler.LRScheduler:
        """Read the scheduler whose state is saved."""
        ...


def get_folder_training_copies_path_from(folder_path: MyPath) -> str:
    """Return the folder path for legacy intermediate training copies."""
    return os.path.join(folder_path, "training_copies")


def _get_nn_param_file_path_from(
    folder_path: MyPath, file_name: str | None = None
) -> tuple[str, str]:
    """Return legacy parameter and readable-weight paths."""
    if file_name is None:
        nn_param_file_path = os.path.join(folder_path, "param")
    else:
        nn_param_file_path = os.path.join(folder_path, file_name)
    return nn_param_file_path + ".pt", nn_param_file_path + ".yaml"


def _get_nn_architecture_file_path_from(folder_path: MyPath) -> str:
    """Return the legacy architecture YAML path."""
    return os.path.join(folder_path, "architecture.yaml")


def safe_nn_architecture_save(
    nn_architecture_args: IsDataclass, nn_param_folder_name: MyPath
) -> None:
    """Save the architecture of a neural network to a legacy YAML file."""
    path_to_param_file = _get_nn_architecture_file_path_from(nn_param_folder_name)
    try:
        chipiron_logger.info("saving architecture to file: %s", path_to_param_file)
        with open(path_to_param_file, "w", encoding="utf-8") as file_architecture:
            yaml.dump(
                asdict(
                    nn_architecture_args,
                    dict_factory=custom_asdict_factory,
                ),
                file_architecture,
                default_flow_style=False,
            )
    except KeyboardInterrupt:
        sys.exit(-1)


def safe_nn_param_save(
    nn_module: nn.Module,
    nn_param_folder_name: MyPath,
    file_name: str | None = None,
    training_copy: bool = False,
) -> str:
    """Save portable CPU-normalized weights and return the primary archive path."""
    folder_path = nn_param_folder_name
    folder_path_training_copies = get_folder_training_copies_path_from(folder_path)

    nn_file_path_pt: str
    file_name_yaml: str
    nn_file_path_pt, file_name_yaml = _get_nn_param_file_path_from(
        folder_path=folder_path, file_name=file_name
    )
    path_to_param_file: MyPath
    if training_copy:
        now = datetime.now()
        path_to_param_file = os.path.join(
            folder_path_training_copies, now.strftime("%A-%m-%d-%Y--%H:%M:%S:%f")
        )
    else:
        path_to_param_file = nn_file_path_pt
    try:
        chipiron_logger.info("saving to file: %s", path_to_param_file)
        state_dict = state_dict_on_cpu(nn_module)
        with open(path_to_param_file, "wb") as file_nnw:
            torch.save(state_dict, file_nnw)
            cast("ReadableWeightsModule", nn_module).log_readable_model_weights_to_file(
                file_path=file_name_yaml
            )
        with open(path_to_param_file + "_save", "wb") as file_nnw:
            torch.save(state_dict, file_nnw)
    except KeyboardInterrupt:
        state_dict = state_dict_on_cpu(nn_module)
        with open(path_to_param_file + "_save", "wb") as file_nnw:
            torch.save(state_dict, file_nnw)
        sys.exit(-1)
    return str(path_to_param_file)


def safe_nn_trainer_save(
    training_state: OptimizerSchedulerHolder,
    nn_folder_path: MyPath,
) -> None:
    """Publish the paired native SGD/StepLR state through its existing owner."""
    save_sgd_step_lr(training_state.optimizer, training_state.scheduler, nn_folder_path)
