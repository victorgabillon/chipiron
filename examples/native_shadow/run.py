"""Run a bounded real-Chipiron shadow case with an explicitly built bridge."""

import argparse
import json
from pathlib import Path

from examples.native_shadow.support import reference_source


def main() -> None:
    """Produce comparison evidence only; never accept a scientific result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anemone-source", type=Path, required=True)
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("5T", "5D"), default="5T")
    parser.add_argument(
        "--model",
        choices=("linear", "mlp41", "transformer", "relational"),
        default="linear",
    )
    parser.add_argument(
        "--opening",
        choices=("all_children", "selective_natural"),
        default="selective_natural",
    )
    args = parser.parse_args()
    reference_source(args.anemone_source)
    from chipiron.learning.torch_runtime import (
        configure_torch_process_threads,
        torch_execution_profile,
    )
    from examples.native_shadow.adapter import compare_case

    configure_torch_process_threads(intra_op=1, inter_op=1)
    with torch_execution_profile("strict_math"):
        result = compare_case(
            args.output,
            args.extension,
            variant=args.variant,
            kind=args.model,
            opening=args.opening,
        )
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
