"""Publish and restore native chess SGD/StepLR state onto live parameters."""

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from chipiron.utils import MyPath

_FORMAT = "chipiron-chess-sgd-steplr-v1"


def get_trainer_file_path_from(folder_path: MyPath) -> str:
    """Return the authoritative native trainer-state archive path."""
    return os.path.join(folder_path, "trainer.pt")


def save_sgd_step_lr(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    folder: MyPath,
) -> None:
    """Atomically publish tensors and paired state dictionaries, never objects."""
    _validate_live_pair(optimizer, scheduler)
    payload = {
        "format": _FORMAT,
        "parameters": [p.detach().cpu() for p in optimizer.param_groups[0]["params"]],
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    _validate_payload(payload, optimizer, scheduler)
    target = Path(get_trainer_file_path_from(folder))
    with tempfile.NamedTemporaryFile(
        dir=target.parent, prefix=".trainer-", suffix=".pt", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def restore_sgd_step_lr(
    optimizer: torch.optim.SGD,
    scheduler: torch.optim.lr_scheduler.StepLR,
    folder: MyPath,
) -> None:
    """Restore one native archive; historical object pickles are never loaded.

    The caller first loads the model weights. Ordered parameter values bind the
    optimizer history to that model, including shape and dtype. This restores
    update state, not batch/RNG or scheduling decisions.
    """
    _validate_live_pair(optimizer, scheduler)
    path = Path(get_trainer_file_path_from(folder))
    if not path.is_file():
        message = "native trainer.pt is required; historical object-pickle checkpoints must use their original runtime"
        raise _restore_error(message)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _validate_payload(payload, optimizer, scheduler)
    # Keep both existing live objects and their parameter ownership. Scheduler
    # state precedes optimizer state so initialization cannot overwrite saved LR.
    scheduler.load_state_dict(payload["scheduler"])
    optimizer.load_state_dict(payload["optimizer"])


def _validate_live_pair(
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> None:
    """Keep the supported native recipe and actual live object graph explicit."""
    # Exact types intentionally exclude custom executable optimizer subclasses.
    if optimizer.__class__ is not torch.optim.SGD:
        message = "only SGD optimizer checkpoints are supported"
        raise _restore_error(message)
    if scheduler.__class__ is not torch.optim.lr_scheduler.StepLR:
        message = "only StepLR scheduler checkpoints are supported"
        raise _restore_error(message)
    if scheduler.optimizer is not optimizer:
        message = "scheduler must own the same live optimizer"
        raise _restore_error(message)
    if len(optimizer.param_groups) != 1:
        message = "only a single parameter group is supported"
        raise _restore_error(message)


def _validate_payload(
    payload: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> None:
    """Reject malformed/foreign state before changing either live object."""
    if (
        not isinstance(payload, dict)
        or set(payload) != {"format", "parameters", "optimizer", "scheduler"}
        or payload["format"] != _FORMAT
    ):
        message = "unsupported trainer checkpoint format"
        raise _restore_error(message)
    try:
        _validate_state(payload, optimizer, scheduler)
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        message = "malformed trainer checkpoint state"
        raise _restore_error(message) from error


def _validate_state(
    payload: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> None:
    """Validate complete layout, model ownership, momentum and scheduler pairing."""
    state = payload["optimizer"]
    schedule = payload["scheduler"]
    if set(state) != {"state", "param_groups"} or len(state["param_groups"]) != 1:
        message = "unsupported optimizer state or parameter groups"
        raise _restore_error(message)
    group = state["param_groups"][0]
    if group.keys() != optimizer.param_groups[0].keys():
        message = "unsupported optimizer options"
        raise _restore_error(message)
    ids = group["params"]
    current = optimizer.param_groups[0]["params"]
    saved = payload["parameters"]
    if (
        len(ids) != len(current)
        or len(saved) != len(current)
        or len(set(ids)) != len(ids)
    ):
        message = "checkpoint parameter count or identity differs"
        raise _restore_error(message)
    if set(state["state"]) - set(ids):
        message = "checkpoint contains unrelated optimizer state"
        raise _restore_error(message)
    for identifier, live, previous in zip(ids, current, saved, strict=True):
        if (
            not isinstance(previous, torch.Tensor)
            or previous.shape != live.shape
            or previous.dtype != live.dtype
            or not torch.equal(previous, live.detach().cpu())
        ):
            message = "checkpoint model parameters differ"
            raise _restore_error(message)
        values = state["state"].get(identifier, {})
        if values.keys() - {"momentum_buffer"}:
            message = "unsupported SGD checkpoint state"
            raise _restore_error(message)
        if "momentum_buffer" in values:
            momentum = values["momentum_buffer"]
            if (
                not isinstance(momentum, torch.Tensor)
                or momentum.shape != live.shape
                or momentum.dtype != live.dtype
            ):
                message = "incompatible checkpoint momentum buffer"
                raise _restore_error(message)
    if set(schedule) != set(scheduler.state_dict()) or "optimizer" in schedule:
        message = "unsupported scheduler checkpoint state"
        raise _restore_error(message)
    if schedule["_last_lr"] != [group["lr"]]:
        message = "scheduler and optimizer learning rates differ"
        raise _restore_error(message)


def _restore_error(reason: str) -> ValueError:
    """Describe a rejected restoration without resetting or retrying it."""
    return ValueError(f"Cannot restore chess trainer checkpoint: {reason}.")
