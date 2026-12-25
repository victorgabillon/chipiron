"""Tiny real fixtures executable by both the retained 0.6 and candidate runtimes."""

import json
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path


def main() -> None:
    """Use common native APIs; never synthesize producer/version stamps."""
    import coral
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from chipiron.environments.morpion.bootstrap.bootstrap_args import (
        MorpionBootstrapArgs,
    )
    from chipiron.environments.morpion.bootstrap.bootstrap_paths import (
        MorpionBootstrapPaths,
    )
    from chipiron.environments.morpion.bootstrap.config import load_bootstrap_config
    from chipiron.environments.morpion.bootstrap.derived.cli import package_fingerprint
    from chipiron.environments.morpion.bootstrap.execution_profile import (
        bootstrap_execution,
    )
    from chipiron.environments.morpion.bootstrap.launcher import _scientific_args
    from tests.environments.test_morpion_fork import script
    from tests.environments.test_morpion_fork_contracts import (
        initialize,
        invoke,
        semantic,
    )
    from tests.environments.test_morpion_prediction_origin_writes import tracked

    action, raw, output = sys.argv[1:]
    root = Path(raw)
    if action == "parent":
        initialize(root, tracked=True)
        invoke(root, script(root, "upgrade"))
    args = _scientific_args(
        MorpionBootstrapArgs(root),
        load_bootstrap_config(root / "bootstrap_config.json"),
    )
    with bootstrap_execution(args, process_start=True):
        origins = tracked(MorpionBootstrapPaths.from_work_dir(root))
        assert any(o.kind == "ema_patch_v1" for o in origins.current_origins.values())
        result = {
            "coral_runtime": {
                "version": version("algorhino-coral"),
                "source_sha256": package_fingerprint(Path(coral.__file__).parent),
            },
            "search": semantic(root),
            "origins": {
                node: asdict(origin) for node, origin in origins.current_origins.items()
            },
        }
    Path(output).write_text(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
