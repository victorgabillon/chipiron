"""Inspect authenticated actor data or explicitly train in a separate offline output."""

import argparse
import json
import math
import signal
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from chipiron.environments.morpion.bootstrap.generation_publication_io import (
    file_digest,
    require,
)
from chipiron.environments.morpion.bootstrap.run_state import load_bootstrap_run_state
from chipiron.environments.morpion.learning.actor_checkpoint import ActorTrainingPlan
from chipiron.environments.morpion.learning.actor_data import (
    ActorDataSelection,
    load_actor_dataset,
)
from chipiron.environments.morpion.learning.actor_training import train_actor_offline
from chipiron.environments.morpion.players.evaluators.neural_networks.model import (
    morpion_evaluator_v1_model_args,
)
from chipiron.learning.torch_runtime import (
    configure_torch_process_threads,
    torch_execution_profile,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import FrameType


def build_parser() -> argparse.ArgumentParser:
    """Require a pinned state cut and explicit bounds for every training invocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "train"):
        command = commands.add_parser(name)
        command.add_argument("--work-dir", type=Path, required=True)
        command.add_argument("--state-file", type=Path)
        command.add_argument("--state-sha256", required=True)
        command.add_argument("--validation-fraction", type=float, default=0.2)
        command.add_argument("--split-seed", type=int, default=0)
        command.add_argument("--sample-seed", type=int, default=0)
        command.add_argument("--train-limit", type=int)
        command.add_argument("--validation-limit", type=int)
        if name == "train":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--epochs", type=int, required=True)
            command.add_argument("--max-batches", type=int, required=True)
            command.add_argument("--max-seconds", type=float, required=True)
            command.add_argument("--checkpoint-batches", type=int, default=32)
            command.add_argument("--seed", type=int, default=0)
            command.add_argument("--batch-size", type=int, default=8)
            command.add_argument("--learning-rate", type=float, default=0.001)
            command.add_argument("--weighting", choices=("gap", "unit"), default="gap")
            command.add_argument("--max-tokens", type=int, default=1536)
            command.add_argument("--resume", action="store_true")
    return parser


def _output_path(output: Path, source: Path, state_file: Path) -> Path:
    root = output.absolute()
    require(root.resolve() == root, "Symlinked actor output path")
    require(
        not root.is_relative_to(source)
        and not source.is_relative_to(root)
        and not state_file.is_relative_to(root),
        "Actor output overlaps its evidence source",
    )
    # This also rejects outputs inside imported ancestor experiments, without
    # implementing a second ancestry traversal beside iter_action_history.
    require(
        not any(
            (parent / name).exists()
            for parent in (root, *root.parents)
            for name in ("bootstrap_config.json", "run_state.json")
        ),
        "Actor output is inside a scientific bootstrap workspace",
    )
    return root


@contextmanager
def _stop_on_signal() -> Iterator[Event]:
    stopped = Event()

    def request_stop(_signum: int, _frame: FrameType | None) -> None:
        stopped.set()

    previous = {}
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, request_stop)
        yield stopped
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _execute(args: argparse.Namespace) -> int:
    started = time.monotonic()
    source = args.work_dir.resolve(strict=True)
    state_file = (args.state_file or source / "run_state.json").resolve(strict=True)
    output = None
    if args.command == "train":
        require(
            math.isfinite(args.max_seconds) and args.max_seconds > 0,
            "Invalid actor time bound",
        )
        output = _output_path(args.output, source, state_file)
    require(
        file_digest(state_file) == args.state_sha256, "Actor source state pin changed"
    )
    state = load_bootstrap_run_state(state_file)
    dataset = load_actor_dataset(
        source,
        state,
        selection=ActorDataSelection(
            args.validation_fraction,
            args.split_seed,
            args.sample_seed,
            args.train_limit,
            args.validation_limit,
        ),
    )
    require(
        file_digest(state_file) == args.state_sha256,
        "Actor source state changed during admission",
    )
    if args.command == "inspect":
        print(
            json.dumps(
                {
                    "dataset_identity": dataset.identity,
                    "manifest": dataset.manifest(),
                    "diagnostics": dataset.diagnostics(),
                    "training_ready": bool(dataset.train and dataset.validation),
                    "state_sha256": args.state_sha256,
                },
                sort_keys=True,
                allow_nan=False,
            )
        )
        return 0
    assert output is not None
    plan = ActorTrainingPlan(
        args.seed, args.batch_size, args.learning_rate, args.weighting
    )
    model_args = replace(
        morpion_evaluator_v1_model_args(), entity_max_tokens=args.max_tokens
    )
    configure_torch_process_threads(intra_op=1, inter_op=1)
    with _stop_on_signal() as stopped, torch_execution_profile("strict_math"):
        remaining = args.max_seconds - (time.monotonic() - started)
        require(remaining > 0, "Actor time bound exhausted during admission")
        result = train_actor_offline(
            output,
            dataset,
            plan,
            model_args,
            epochs=args.epochs,
            max_batches=args.max_batches,
            max_seconds=remaining,
            checkpoint_batches=args.checkpoint_batches,
            resume=args.resume,
            stop_requested=stopped.is_set,
        )
    print(json.dumps(asdict(result), default=str, sort_keys=True, allow_nan=False))
    return 0 if result.complete else 3


def main(argv: list[str] | None = None) -> int:
    """Return 0 for completion, 3 for a resumable cut and 2 for refusal or failure."""
    args = build_parser().parse_args(argv)
    try:
        return _execute(args)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"Offline actor refused/stopped: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
