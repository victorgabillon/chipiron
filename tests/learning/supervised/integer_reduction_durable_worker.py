"""Fresh-process witness entry point; all output belongs to the test's temp root."""

import argparse
import os
import random
import sys
from pathlib import Path

import torch
from learning.supervised.integer_reduction_durable import (
    require,
    run_training,
    snapshot,
    update_once,
)
from learning.supervised.integer_reduction_support import check_search

from chipiron.bootstrap.artifact_io import atomic_json
from chipiron.learning.torch_runtime import (
    configure_torch_process_threads,
    torch_execution_profile,
)


def main() -> None:
    """Produce A's live control or B's cold continuation without another input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("produce", "resume"))
    parser.add_argument("artifact", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--interrupt", choices=("before_sync", "before_accept"))
    args = parser.parse_args()
    configure_torch_process_threads(intra_op=1, inter_op=1)

    def boundary(name: str) -> None:
        if name == args.interrupt:
            # Abrupt process termination: no context-manager cleanup or accept.
            os._exit(73)

    with torch_execution_profile("strict_math"):
        # B starts with unrelated generators; successful replay must replace them.
        torch.manual_seed(999)
        random.seed(999)
        events: list[str] = []
        result = run_training(
            args.artifact,
            mode="fresh" if args.phase == "produce" else "resume",
            events=events,
            boundary=boundary,
        )
        require(
            events
            == (["compute", "publish", "accept"] if args.phase == "produce" else []),
            "Unexpected compute/publication during replay",
        )
        accepted = snapshot(result)
        require(result.steps == 2, "Initial epoch must contain two optimizer updates")
        update_once(result)
        continued = snapshot(result)
        require(result.steps == 3, "Continuation must add exactly one update")
        if args.phase == "resume":
            check_search(result.model)
        require(
            not any(
                name.startswith("chipiron.environments.morpion.bootstrap")
                for name in sys.modules
            ),
            "Integer Training unexpectedly imported Morpion bootstrap",
        )
        with args.report.open("xb") as stream:
            torch.save({"accepted": accepted, "continued": continued}, stream)
        atomic_json(
            args.report.with_suffix(".json"),
            {
                "pid": os.getpid(),
                "phase": args.phase,
                "events": events,
                "accepted_steps": 2,
                "continued_steps": 3,
                "anemone_search_checked": args.phase == "resume",
                "morpion_bootstrap_imported": False,
            },
        )


if __name__ == "__main__":
    main()
